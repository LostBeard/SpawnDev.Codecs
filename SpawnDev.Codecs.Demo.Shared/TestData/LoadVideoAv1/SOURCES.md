# VideoLoaderGpu AV1 fixtures

Made by Lore with ComfyUI's own classes (comfy_api VideoFromComponents.save_to = SaveVideo / CreateVideo,
VideoFromFile.get_components = LoadVideo -> GetVideoComponents), ComfyUI commit bef11fc, PyAV 18.1.0 (libavcodec 62.28.102,
libswscale 9.5.102), 2026-12-15; packed by scripts/video/make_loadvideo_av1_fixtures.py.

| file | video | colour | audio |
|---|---|---|---|
| comfy_av1_webm_opus.webm | AV1 8-bit 512x384, 24 frames, 24 fps | studio range, BT.709 (ComfyUI's default "sRGB") | Opus 48 kHz stereo |
| comfy_av1_mp4_aac.mp4 | same | same | AAC 44.1 kHz stereo (handed over undecoded: SpawnDev.MultiMedia) |
| comfy_av1_mp4_10bit.mp4 | AV1 yuv420p10le, same | same | none |
| ../Av1Conformance/svt/cartoon_512x384_16f_{crf24,lossless}.mp4 (svt_*) | AV1 8-bit 512x384, 16 frames, 24 fps | studio range, untagged (swscale's default BT.601) | none |

`<name>.loadvideo-f32.md5`: one MD5 per frame of ComfyUI's IMAGE (float32 H x W x 3). `comfy_av1_webm_opus.audio-f32.gz`:
ComfyUI's AUDIO waveform (float32, channels x samples, planar), gzipped.
