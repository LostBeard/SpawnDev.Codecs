# VP8 test data

libvpx's VP8 decoder test vectors (`vp80-00-comprehensive-*`, `vp80-01-intra-*`, `vp80-02-inter-*`,
`vp80-03-segmentation-*`, `vp80-04-partitions-*`, `vp80-05-sharpness-*`, `vp80-06-smallsize`), each with libvpx's `.md5`
of every decoded frame (I420, cropped; MD5 as libvpx `test/md5_helper.h`). From the WebM Project's test data,
`https://storage.googleapis.com/downloads.webmproject.org/test_data/libvpx/`, the list in libvpx v1.17.0
`test/test_vectors.cc` (kVP8TestVectors), every file SHA-1-checked against v1.17.0 `test/test-data.sha1` (2026-12-14:
124 of 124 match). libvpx is BSD-3-Clause (see NOTICE.md).
