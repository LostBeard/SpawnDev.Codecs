# PLAN - a Vorbis encoder with all of libvorbis

**Status (2026-12-23):** written, and on Velocity every packet of 88 sounds and settings is libvorbis's, byte for byte. The other backends, the demo pages and the documentation follow, and then
`VorbisAudioEncoderGpu` (mono, one block size, no psychoacoustics) goes.

**Goal:** the packets of libvorbis 1.3.7 for every setting it has: quality -1 to 10, held bitrates (average, highest, lowest, reservoir), 8 to 200 kHz, 1 to 255 channels, coupling, lowpass, impulse
noise. Equal byte for byte where the backend computes like a CPU (Velocity, CPU, and Wasm if it does not fuse), very near on the others: a GPU may fuse a multiplication with an addition, and then
a value on the edge of a decision falls on the other side.

## The parts

| File (`Audio/Vorbis/Encoder`) | libvorbis | What it is |
|---|---|---|
| `VorbisEncoderTables.cs`, `.bin.gz` | lib/modes, lib/books, masking.h | 824 codebooks, 17 setup templates, masking curves; `scripts/audio/make_vorbis_encoder_tables.py` |
| `VorbisEncoderSetup.cs` | vorbisenc.c, info.c | a setting -> floors, residues, mappings, psychoacoustics; the three header packets |
| `VorbisEncoderTab.cs` | *_look, _vp_psy_init, vorbis_book_init_encode | what follows from the setup, as one int and one float table for the kernels |
| `VorbisEncoderKernels*.cs` | block.c, envelope.c, psy.c, floor1.c, res0.c, mapping0.c, bitrate.c | the kernels |
| `VorbisEncoderGpu.cs` | vorbis_analysis_* | the buffers, the order of the kernels, packets in and out |
| `OggVorbisEncoder.cs`, `Container/Ogg/OggVorbisWriter.cs` | | sound -> an Ogg Vorbis file, with the pages of FFmpeg |

## A segment at a time

The input goes through in segments (about 6 s of stereo). What a segment leaves behind stays on the accelerator: the samples from the start of the next block on, the filters of the envelope, the
marks, the loudest value, the reservoir.

```
Extend (only at both ends of the sound)
EnvelopeSpectrum -> NearDc -> EnvelopeBands -> Triggers -> Cut            one read-back: the blocks
Transform -> Peaks -> Noise -> Tone -> Mix -> Fit                         per block and channel
Posts -> Quantize -> Classify -> Write                                    per block and variant
[Choose, then Posts to Write once more]                                   only for a held bitrate
Place -> Gather                                                                  one read-back: the packets
```

| Kernel | Threads | What it does |
|---|---|---|
| Extend | channels | _preextrapolate_helper and the end of vorbis_analysis_wrote: linear prediction, order 16 before the sound, 32 after it |
| EnvelopeSpectrum | 64-sample steps x channels | _ve_amp: window, MDCT of 128 samples, energies of the lines 2 to 29 |
| NearDc | channels | the running sum near DC, which starts anew every 15 steps |
| EnvelopeBands | steps x channels | the seven bands |
| Triggers | steps | attack and release of a step, for each of the 11 stretches it may be judged with |
| Cut | 1 | _ve_envelope_search, _ve_envelope_mark, vorbis_analysis_blockout: which stretch it is, the marks, long and short blocks, their kinds, granules |
| Transform | blocks x channels | window, MDCT, real FFT (FFTPACK's order of operations), dB, the loudest value |
| Peaks | 1 | _vp_ampmax_decay from block to block |
| Noise, Tone, Mix | blocks x channels | _vp_noisemask, _vp_tonemask, _vp_offset_and_mix |
| Fit | blocks x channels x curves | floor1_fit; one curve, or three for a held bitrate |
| Posts | blocks x channels | floor1_interpolate_fit, the numbers of floor1_encode, the rendered curve |
| Quantize | blocks | _vp_couple_quantize_normalize |
| Classify | blocks | _01class, _2class |
| Write | blocks | the packet: mode, floors, residues; or only its size |
| Choose | 1 | vorbis_bitrate_addblock |
| Place, Gather | 1, words | the packets of all blocks one after another |

- **A held bitrate** takes the 15 variants of a packet one after the other in the same memory, only to know their sizes. Choose takes one for each block, and this one is made again and written.
- **Bindings:** one float view with everything there is of a block, one int view, the tables, the samples: at most eight.
- **Doubles** where libvorbis computes in double and it matters (line fits, linear prediction, the mix): compiled with ILGPU's IEEE emulation for the browsers. Where a float operation gives provably
  the same (rint(sqrt(x)), the level of a tone curve), it is a float operation, with the reason beside it.
- **The caller's pieces do not matter.** In libvorbis they do once: it extrapolates before the start as soon as there is more than a long block, so from as many samples as the caller has given by then.
  Here it is as if the sound came in pieces of 1024, as in libvorbis's own example.

## Tests

- [x] `VorbisEncoderSetup_Headers_AreLibvorbiss`: 346 settings against ffmpeg's libvorbis 1.3.7
- [x] (Velocity, CPU, CUDA: every byte) Packets against a libvorbis 1.3.7 built with strict floating point (ffmpeg's build may not be) and a stable qsort, driven by ctypes: qualities, rates, channels, held bitrates, silence, clicks, very
  short sounds, one sample
- [x] Every stage against taps of that build (`VorbisEncoderGpu_Stages_AreLibvorbiss`, with `CODECS_VORBIS_TAP`)
- [x] Files read again by our loader: the length, the channels in their places, the noise of the quality (`OggVorbisEncoder_Files_LoadAgain`)
- [ ] The same files read by ffmpeg
- [ ] OpenCL, WebGPU, WebGL, Wasm: sizes and noise next to libvorbis's

## What the comparison has taught

- libvorbis's `psych_44.h` has a missing comma (`-7  -3` in the tone adjustments of the settings 4 and 5): C subtracts, and the values after it move up by one band. All its files sound that way, so
  ours do too.
- Microsoft's `math.h` has no `M_PI` unless it is asked for; libvorbis then takes `3.1415926536f`, and its MDCT differs in the last bits. A build for Windows is no reference without `_USE_MATH_DEFINES`.
