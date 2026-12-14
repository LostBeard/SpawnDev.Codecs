# AV1 test data

libaom's AV1 decoder test vectors (`av1-1-b8-*`, `av1-1-b10-*`: quantizer 00..63 at 8 and 10 bits, frame sizes 16..66,
allintra, cdfupdate, mv, mfmv, intra_only-intrabc-extreme-dv, svc L1T2 / L2T1 / L2T2, film_grain-50, monochrome, and the
sizeup / sizedown MKV resize streams), each with libaom's `.md5` of every output frame. From
`https://storage.googleapis.com/aom-test-data/`, the list in libaom v3.15.3 `test/test_vectors.cc` (kAV1TestVectors), every
file SHA-1-checked against v3.15.3 `test/test-data.sha1` (2026-12-14: 484 of 484 match). libaom is BSD-2-Clause (see NOTICE.md).
