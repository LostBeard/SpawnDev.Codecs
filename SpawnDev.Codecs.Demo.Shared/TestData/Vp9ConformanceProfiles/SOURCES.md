# VP9 profile 1..3 conformance vectors

libvpx's VP9 decoder test vectors beyond profile 0: profile 1 (`vp91-2-04-yuv422 / 440 / 444`, 8-bit), profile 2
(`vp92-2-20-10bit / 12bit-yuv420`) and profile 3 (`vp93-2-20-10bit / 12bit-yuv422 / 440 / 444`), each with libvpx's
`.md5` of every decoded frame (cropped planes; 16-bit little-endian samples above 8 bits, as libvpx `test/md5_helper.h`).
From the WebM Project's test data, `https://storage.googleapis.com/downloads.webmproject.org/test_data/libvpx/`, the
list in libvpx v1.17.0 `test/test_vectors.cc` (the profile 2 and 3 files under CONFIG_VP9_HIGHBITDEPTH), every file
SHA-1-checked against v1.17.0 `test/test-data.sha1`. libvpx is BSD-3-Clause (see NOTICE.md).
