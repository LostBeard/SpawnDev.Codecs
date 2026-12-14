# SVT-AV1 clips as ComfyUI writes AV1 (Lore, 2026-12-14)

ComfyUI's SaveVideo writes AV1 with PyAV + `libsvtav1` at CRF 24 (or `svtav1-params lossless=1` at CRF 0) and sets no
screen-content option (comfy_api `video_types.py`), so SVT-AV1's own per-frame choice applies. These two clips reproduce that
on the flattest real content we have: 16 frames of a SpawnGen LTX-Video clip (a cartoon storybook library, TJ's 2026-12-13
prompt), resized to 512x384 (Pillow bilinear) from the 1024x768 frames 0-15.

- `cartoon_512x384_16f_crf24.mp4` (69 KB): `ffmpeg -framerate 24 -i f%02d.png -c:v libsvtav1 -crf 24 -pix_fmt yuv420p cartoon_512x384_16f_crf24.mp4`
- `cartoon_512x384_16f_lossless.mp4` (564 KB): `ffmpeg -framerate 24 -i f%02d.png -c:v libsvtav1 -crf 0 -svtav1-params lossless=1 -pix_fmt yuv420p cartoon_512x384_16f_lossless.mp4`

Encoder: ffmpeg 9.1 (gyan.dev full build), SVT-AV1 v4.3.0-139-gd0d5c7e01, preset 8 (default), tune PSNR, random access, GOP 161 /
mini-GOP 32. Both: AV1 Main, 8-bit 4:2:0, 512x384, 16 frames, 24 fps. Sequence header seq_choose_screen_content_tools = 1;
allow_screen_content_tools = 0 on every frame of the CRF 24 clip (checked with `-bsf:v trace_headers`), so no intrabc / palette.
Reference: decode with libaom's aomdec (or ffmpeg's libaom / libdav1d) for the expected MD5s.
