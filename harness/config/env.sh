#!/usr/bin/env bash
# Local environment paths for Fast-RUA + Panthera-HT on Deploy (RTX 5060 Ti 16 GB).
export RUA_HARNESS_PYTHON="${RUA_HARNESS_PYTHON:-/home/sunteng/miniconda/envs/fastrua/bin/python}"
export SAM3_PYTHON="${SAM3_PYTHON:-/home/sunteng/miniconda/envs/fastrua/bin/python}"
export VLLM_PYTHON="${VLLM_PYTHON:-/home/sunteng/miniconda/envs/fastrua-vllm/bin/python}"
export SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-/home/sunteng/modelscope/sam3/sam3.pt}"
export LOCAL_4B_MODEL_PATH="${LOCAL_4B_MODEL_PATH:-/home/sunteng/modelscope/Fast-RUA-4B-SFT}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}"
export no_proxy="${no_proxy:-localhost,127.0.0.1}"
