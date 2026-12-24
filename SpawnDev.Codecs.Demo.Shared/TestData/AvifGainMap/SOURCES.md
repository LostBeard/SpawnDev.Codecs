# Gain maps in AVIF files

- `*.avif`: from libavif 1.4.2, `tests/data`, unchanged. Its README there says of each: "License: same as libavif" (BSD 2-Clause; the notice is in NOTICE.md) and "generated with a modified
  libavif at https://github.com/maryla-uc/libavif/tree/weirdgainmaps".
- `cases.tsv`, `cases.gz`: written by `scripts/images/make_avif_gainmap_fixtures.py`, which checks libavif 1.4.2 against them. The pictures are made of numbers by the script.
