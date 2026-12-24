"""What libwebp 1.6.0 (webp_reference.py) writes for a picture whose 4x4 prediction modes do not fit in the format's 512 KB.

Prints the rows of WebPLossyEncoderGpu_HugeNoisyPicture_KeepsTheModesBelow512KB (CodecsTestBase.WebPLossyOptionsTests.cs), which has the
same picture as a formula.

Usage: py -3.13 -P make_webp_partition0_fixtures.py
"""
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import webp_reference as ref  # noqa: E402

W = H = 4800
y, x = np.mgrid[0:H, 0:W].astype(np.uint32)
v = x * np.uint32(374761393) + y * np.uint32(668265263)
v = (v ^ (v >> np.uint32(13))) * np.uint32(1274126177)
v ^= v >> np.uint32(16)
planes = ((v & 255) * 40 // 256 + 60).astype(np.uint8).tobytes() + b"\x80" * (W // 2 * (H // 2) * 2)
print("picture", hashlib.sha256(planes).hexdigest())
for s in (dict(quality=95.0, method=3), dict(quality=95.0, method=3, low_memory=1, partitions=2), dict(quality=95.0, method=4, target_size=9000000, pass_=3),
          dict(quality=95.0, method=1)):
    text = ";".join(f"{k.rstrip('_')}={v}" for k, v in s.items())
    try:
        data, stats = ref.encode_yuv(planes, W, H, ref.config(**s))
        print(f'("{text}", {len(data)}, "{hashlib.sha256(data).hexdigest()}"),   // modes {stats.header_bytes[1]} bytes, blocks 4x4 {stats.block_count[0]}, 16x16 {stats.block_count[1]}')
    except RuntimeError as e:
        print(text, e)
