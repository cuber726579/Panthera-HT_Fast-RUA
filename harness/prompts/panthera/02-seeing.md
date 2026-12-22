Real RealSense camera frames and full resized intrinsics stay paired with their measured flange poses.
look/image refresh frames; depth/to_world/to_pixel use the matching cached frame.
Both views (over_shoulder/top and wrist) are 640x360; pixel coordinates are local to the named camera.
