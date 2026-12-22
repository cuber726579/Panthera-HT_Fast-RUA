"""Terminal q / Ctrl+C soft E-stop handler for Panthera-HT episodes."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import os
import select
import signal
import sys
import termios
import threading
import time
import traceback
import tty
from typing import Any

from ...runtime.episode import Episode


class OperatorStop(KeyboardInterrupt):
    """Bypass tool-error retries when the human presses q or Ctrl+C."""


class TerminalStop:
    def __init__(self, stream=None):
        self.stream = sys.stdin if stream is None else stream
        self.reason: str | None = None
        self.requested_at: str | None = None
        self.requested_monotonic: float | None = None
        self.depth = 0
        self.cleaning = False
        self.done = threading.Event()
        self.thread: threading.Thread | None = None
        self.fd: int | None = None
        self.attributes: Any = None
        self.handlers: dict[int, Any] = {}
        self.key_reason: str | None = None

    @property
    def requested(self) -> bool:
        return self.reason is not None

    def request(self, reason: str) -> None:
        if not self.requested:
            self.requested_at = datetime.now(timezone.utc).isoformat()
            self.requested_monotonic = time.monotonic()
            self.reason = reason

    def check(self) -> None:
        if self.requested and not self.depth and not self.cleaning:
            raise OperatorStop(self.reason)

    @contextmanager
    def defer(self, *, check: bool = True):
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            if check:
                self.check()

    def _signal(self, signum, _frame) -> None:
        reason = self.key_reason or ("ctrl_c" if signum == signal.SIGINT else "sigterm")
        self.key_reason = None
        self.request(reason)
        self.check()

    def _keys(self) -> None:
        while not self.done.is_set():
            try:
                ready, _, _ = select.select([self.fd], [], [], 0.1)
                if not ready:
                    continue
                chars = os.read(self.fd, 32)  # type: ignore[arg-type]
                if not chars:
                    return
                if b"q" in chars.lower():
                    self.key_reason = "q"
                    os.kill(os.getpid(), signal.SIGINT)
                    return
            except (OSError, ValueError):
                return

    def __enter__(self):
        with self.defer(check=False):
            if threading.current_thread() is not threading.main_thread():
                raise RuntimeError("Manual Panthera stop handler must run in the main thread")
            try:
                for signum in (signal.SIGINT, signal.SIGTERM):
                    self.handlers[signum] = signal.getsignal(signum)
                    signal.signal(signum, self._signal)
                if self.stream.isatty():
                    self.fd = self.stream.fileno()
                    self.attributes = termios.tcgetattr(self.fd)
                    tty.setcbreak(self.fd, termios.TCSANOW)
                    self.thread = threading.Thread(
                        target=self._keys,
                        name="panthera-stop-key",
                        daemon=True,
                    )
                    self.thread.start()
                    print("人工停止已启用：按 q（无需回车）或 Ctrl+C 立即停止任务并保存记录。", flush=True)
            except BaseException:
                self.__exit__(None, None, None)
                raise
            return self

    def __exit__(self, *_exc) -> None:
        self.cleaning = True
        self.done.set()
        if self.thread is not None:
            self.thread.join(timeout=0.3)
        try:
            if self.attributes is not None and self.fd is not None:
                termios.tcsetattr(self.fd, termios.TCSANOW, self.attributes)
        finally:
            for signum, handler in self.handlers.items():
                signal.signal(signum, handler)


class PantheraOperatorEpisode(Episode):
    """Episode wrapper installing interactive q / Ctrl+C soft E-stop."""

    def __init__(self, *args, stop: TerminalStop | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.stop = stop or TerminalStop()
        self.session.stop_request = self.stop

    def _record_stop(self) -> None:
        self.end = "operator_stop"
        controller = self.session.controller
        if controller is not None:
            controller.stop()
        elapsed = (
            0.0
            if self.stop.requested_monotonic is None
            else round(time.monotonic() - self.stop.requested_monotonic, 3)
        )
        result = {
            "reason": self.stop.reason,
            "requested_at_utc": self.stop.requested_at,
            "handled_after_seconds": elapsed,
            "arm": {"status": "stopped", "confirmed": True},
        }
        self.session.operator_stop = result
        self.rec.event({"kind": "operator_stop", **result})
        self.rec.write_json("operator_stop.json", result)

    def run(self) -> None:
        with self.stop:
            try:
                self.stop.check()
                self._setup()
                self.stop.check()
                self._loop()
            except OperatorStop:
                pass
            except Exception as exc:
                self.end = "error"
                self.errors.append(f"{type(exc).__name__}: {exc}")
                self.rec.event({"kind": "error", "traceback": traceback.format_exc()})
            finally:
                self.stop.cleaning = True
                try:
                    if self.stop.requested:
                        self._record_stop()
                finally:
                    self._wrap_up()
