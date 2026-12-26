# PLAN - SILK and hybrid in the Opus encoder

**Status (2026-12-24):** every packet and final range is libopus's on Velocity, CUDA and WebGPU (runs y71_cuda and s4_sound: 118 `OpusEncoderGpu_` tests passed on each, none failed; the
stage tool below is skipped without its libopus). `OpusEncoderGpu.Mode` is `Auto` by default, as in libopus. Open: Wasm, and OpenCL, which waits for the RX 590's new driver.

**Goal:** every packet and final range of libopus 1.5.2 (fixed point, without intrinsics) at complexity 0 to 10, in all of its modes.

## The parts

| File | libopus | What it is |
|---|---|---|
| `Silk/SilkEncoderTables.cs`, `SilkEncoderTab.cs` | silk/tables_*.c | the tables, and one int view that has them all |
| `Silk/SilkFixed.cs` | silk/macros.h, Inlines.h, SigProc_FIX.h | the fixed-point operations |
| `Silk/SilkEncoderGpu*.cs` | silk/enc_API.c, silk/fixed/*, NSQ*.c, encode_*.c | the kernels, one thread each |
| `Silk/SilkEncoderStages.cs` | silk_Encode | the buffers and the order of the kernels |
| `Celt/CeltEncoderGpu.cs` | celt_encode_with_ec | goes on behind SILK's bits from band 17 |
| `OpusEncoderGpu.cs`, `.Speech.cs` | src/opus_encoder.c | mode, bandwidth, redundant frames, prefills, FEC, DTX |

## The stages of a call

```
Start -> per 20 ms: Input -> [Redundancy] -> Decide -> per channel: Pitch -> Shape -> Predict -> Filter -> Quantize | QuantizeDelayed -> End
```

- **Why stages:** one kernel with everything in it would be too large for the browsers' shader compilers. Each stage is one thread, for SILK's state goes from sample to sample.
- **Views:** at most eight, all of them ints but the input (int16) and the packet (bytes). The state view holds silk_encoder with two channels, the work view what lasts for a call.
- **Which stages run** follows from the call alone: its length, its channels, and whether it is a prefill. `Redundancy` runs only if the last packet was coded with FEC. The two quantizers
  are separate kernels, since a stream needs only one: complexity 0 and 1 take the plain one.
- **One read-back a frame:** `SilkEncoderGpu.Info`, 11 ints. The Opus layer needs them for the redundancy flags, CELT's budget, DTX and the next packet's bandwidth. CELT-only packets still
  read nothing back but the packet.
- **The host knows how full the packet is** after the redundancy flags without another read-back: what a flag costs follows from the range and the number of bits alone (`SpeechCoder`).

## Where this encoder differs from libopus on purpose

1. **The high band's gain in a hybrid frame.** libopus passes the CELT rate through a 16-bit variable, so that above 32768 b/s it overflows and the gain is arbitrary. Here the rate is
   clamped, which gives a gain of 1.
2. **Stereo to mono in a packet of several frames.** libopus then leaves its forced channel count at 1, and the stream never gets back to stereo. Here the setting stays what it was.

The fixtures leave (1) out, and for (2) set the channels anew before every packet.

## Tests

- `OpusEncoderGpu_Speech_*`: 14 tests with 136 cases of a real voice, in every bandwidth, duration, complexity and rate control, with FEC, DTX, stereo, resets and every change of modes. They
  compare each packet and final range, and name the first difference of each case. Fixtures: `scripts/audio/make_opus_speech_encoder_fixtures.py`.
- `OpusEncoderGpu_SpeechStages_MatchLibopus`: the tool for a packet that differs. It compares about sixty values after each stage with those of a libopus that writes them down, and names the
  first one that differs (`CODECS_SILK_TAP`).
- The CELT tests from before stay byte for byte what they were.

## Order

- [x] The kernels, CELT's hybrid entry, the Opus layer, the settings in `OpusMultistreamEncoderGpu` and `OggOpusEncoder`
- [x] Compiles; the CELT tests as before
- [x] The speech tests on Velocity, CUDA and WebGPU
- [ ] The speech tests on Wasm and OpenCL
- [ ] Pipeline build times of the new kernels on WebGPU, and the time for a 20 ms frame
- [x] `Mode` is `Auto` by default (the CELT tests then set `Celt`)
- [x] Complexity 10: `src/analysis.c` with its small neural net, which also tells voice from music for `Auto` (parts 64, 65); see below
- [x] A frame duration that differs from the packet's input (OPUS_SET_EXPERT_FRAME_DURATION, `PacketDurationMs`): the analysis hears up to 1.9 s ahead

## Complexity 10

- `Analysis/TonalityGpu.cs`: five kernels for every 20 ms of input: Input (one thread: mix down, to 24 kHz), Spectrum (one thread: window, the mode's 480-point FFT), Bins (240 threads), Bands
  (one thread: energies, bandwidth, the net's 25 features), Neurons (one thread for each, four launches). `TonalityAnalysis.cs` has the host's half: the last 100 results and what they
  say together (`tonality_get_info`). One read-back a packet, before the choice of the coder; one more for a quiet frame of a packet with several.
- libopus computes this in float, also in its fixed-point build, and its choices hang on it. `SoftFloat.cs` is binary32 in integers, so that every backend gets libopus's bits (WebGPU leaves the
  rounding of a division open; CUDA fuses products and sums). Checked in Python against numpy (150,000 numbers an operation, 40,000 logarithms) and by `SoftFloat_EveryOperation_` on each backend.
- `OpusEncoderGpu.Analysis.cs`: voice or music, the bandwidth, whether a frame has anything in it, DTX for CELT frames. CELT gets six things through its `Ctl` view.
- With a matrix (family 3) libopus's analysis hears the input before the matrix: `HeardInput`.
- The input of libopus's float build at complexity 7 to 9 is analysed too; the fixed-point build, which is our reference, does so at 10 only.
