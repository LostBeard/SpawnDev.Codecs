# Audio codecs

Namespaces `SpawnDev.Codecs.Audio` (sound files), `.Vorbis`, `.Flac`, `.Mp3`, `.Opus`, and `SpawnDev.Codecs.Container.Ogg`. `.Wav` and `.Aiff`
(host-side readers and writers) are in the `SpawnDev.Codecs.References` assembly.

## Sound files

`AudioLoaderGpu` turns a sound file into interleaved float samples, whatever its codec, as `VideoLoaderGpu` does with the sound of a video:

```csharp
using SpawnDev.Codecs.Audio;

using var loader = new AudioLoaderGpu(accelerator);      // keep it: it holds the kernels that it built
var file = await loader.LoadAsync(bytes);
if (file.Audio is { } sound) Play(sound.Samples, sound.Channels, sound.SampleRate);
```

| File | Sound |
|---|---|
| Ogg (`.opus`, `.ogg`, `.oga`) | Opus (1 to 255 channels), Vorbis (1 to 8), FLAC |
| MP3, MP2, MP1, FLAC | also behind ID3v2 tags |
| WAV (RIFF, RIFX, RF64, BW64), Wave64 | PCM of 8 to 32 and 64 bits, 32 and 64-bit floating point, A-law, mu-law, ADPCM (Microsoft's, IMA's, Yamaha's, Dialogic's, Creative's, the Xbox's, Duck's DK3 and DK4), G.722, G.726, GSM, MP3, MP2, MP1 |
| AIFF, AIFC, AU | PCM of 8 to 32 bits, 32 and 64-bit floating point, A-law, mu-law, G.722, G.726; AIFC also IMA's ADPCM and GSM |
| CAF | PCM, floating point, A-law, mu-law, ADPCM (Apple's packets, and Microsoft's and IMA's as in WAV), GSM, MP3, MP2, MP1, FLAC, Opus; AAC and ALAC come back in `UndecodedAudio` |
| WebM, Matroska, MP4 (`.m4a`) | the first sound track: Opus, Vorbis, MP3, MP2, MP1, FLAC, PCM, in Matroska also what WAV has; AAC comes back in `UndecodedAudio` |
| GSM (`.gsm`) | frames of GSM 06.10 without any header |
| AAC (ADTS, `.aac`) | its frames, in `UndecodedAudio` |

You get as many samples as the file says play, without the padding of a codec, and the channels in the order of a WAVE file. A chained Ogg
file (a recorded radio stream) gives its links in a row; if they differ in their rate or number of channels it is refused. Damaged or missing
pages of an Ogg file are left out, with the packets that lie partly in them (FLAC, whose frames are numbered, has silence there), and so is
other data between the pages. Integer samples become floats by 2^(bits - 1), so 8 to 24 bits are exact.

The codecs of telephones have no places to begin at, and still decode in parallel (`TelephoneDecoderGpu.cs`): their filters forget, so a segment that begins blindly ends in the same
state as if it had begun rightly. Segments whose start proves wrong are decoded again until all fit together, usually after two rounds. The samples are those of the ITU's
test sequences (G.726 at 16, 24, 32 and 40 kbit/s) and of libgsm; ffmpeg's G.726 differs from the ITU's in the last bits.

Not read: MACE, and the kinds of ADPCM that only the files of single games had. A `.vox` file has no header, so nothing in it says that it is Dialogic's ADPCM; in a WAV file it plays.

`WarmUpAsync(bytes)` builds the kernels that a file needs without decoding it. The sound is what ffmpeg 8.1 plays, measured as a black box on
the files of `scripts/audio/make_sound_file_fixtures.py`, except where ffmpeg departs from a format's own specification; the script and the
readers (`OggSoundReader.cs`, `PcmFileReader.cs`, `CafReader.cs`) say where.

`SoundFileEncoderGpu` writes files of samples as they are, or in ADPCM, from the host, the accelerator or a `Float32Array`:

```csharp
var files = new SoundFileEncoderGpu(accelerator);        // keep it too
byte[] wav = await files.EncodeAsync(samples, channels: 2, sampleRate: 48000);      // WAV, 16 bits
byte[] caf = await files.EncodeAsync(samples, 2, 48000, new SoundFileOptions { Kind = SoundFileKind.Caf, Samples = SoundFileSamples.Float32 });
```

`Kind`: `Wav`, `Wave64`, `Aiff` (AIFC where AIFF has no name for the samples), `Au`, `Caf`. `Samples`: `Int8`, `Int16`, `Int24`, `Int32`, `Float32`,
`Float64`, `ALaw`, `MuLaw`, and the three of ADPCM below. `Dither` adds triangular noise before rounding to 8, 16 or 24 bits. `ChannelMask` names the speakers, `BigEndian` the order of a
sample's bytes. Integers are the nearest to the sample, ties to even; G.711 uses the decision levels of ITU-T G.711.

| `Samples` | Bits | Files | Channels |
|---|---|---|---|
| `AdpcmMicrosoft` | 4 | WAV, Wave64 | 1, 2 |
| `AdpcmIma` | 4 | WAV, Wave64; AIFC and CAF (`ima4`) | 1, 2; in AIFC and CAF any number |
| `AdpcmIma3` | 3 | WAV, Wave64 | 1, 2 |

A code of ADPCM decides how the next ones can sound, so the encoder follows several ways through them at once and keeps the best: `AdpcmSearch`, 1 to 16, default 8. The
size does not change, every accelerator writes the same bytes, and ffmpeg decodes them to the samples that the search foresaw (AIFC and CAF with more than two channels it does not play). Four seconds each of a piano piece, a song and electronic music,
mono at 44.1 kHz, signal to noise in dB:

| | ffmpeg 8.1 | search 8 |
|---|---|---|
| Microsoft's | 39.9, 32.6, 28.6 | 44.6, 35.2, 35.2 |
| IMA's in WAV | 28.7, 31.9, 26.3 | 42.4, 34.3, 27.9 |
| IMA's in AIFC and CAF | 41.2, 32.8, 26.9 | 42.4, 34.3, 27.9 |

`AdpcmBlockBytes` sets the size of a block in WAV and Wave64. An AIFC file says how many packets of 64 samples it has, not where the sound ends in the last one; WAV and CAF do.

## Vorbis

`VorbisAudioDecoderGpu` decodes Vorbis audio packets on the accelerator: the bit-stream decode (floors, residues,
codebooks) is a resumable single-thread step kernel, then floor rendering, inverse channel coupling, the floor x residue
product, the IMDCT and the windowed overlap-add with block switching run as parallel kernels. Any channel count. It
matches libvorbis within 1e-4 per sample on six real libvorbis streams (two floors, block switching, coupled stereo with
residue type 2, several quality setups; the observed maximum is 7.5e-7). The files of Xiph's encoders of 2000 and 2001 (up to
1.0 beta 4) play too: their floors have type 0, a filter's line spectral frequencies. They are checked against libvorbis in
every form the format allows, on streams made for it and on six files of that time (largest difference 1.8e-5 of the peak).

```csharp
using SpawnDev.Codecs.Audio.Vorbis;

using var dec = new VorbisAudioDecoderGpu(accelerator, identificationHeader, setupHeader);
foreach (var packet in audioPackets)
{
    float[] samples = await dec.DecodePacketAsync(packet);   // interleaved; empty for the first packet
}
```

The three overloads:

| Overload | Returns |
|----------|---------|
| `DecodePacketAsync(ReadOnlyMemory<byte> packet)` | `float[]` (a terminal CPU sink) |
| `DecodePacketAsync(ArrayView1D<byte> packet, int packetLength, ArrayView1D<float> pcmOut)` | sample frames written into `pcmOut` (size it with `MaxSamplesPerPacket`); the packet is read where it is |
| `DecodePacketAsync(TypedArray packet)` (browser) | a JS `Float32Array`; nothing enters the .NET heap |

The first packet only primes the overlap; every later packet returns `previousBlockSize / 4 + blockSize / 4` frames,
as libvorbis does. Ogg parsing (`OggPageReader`, `OggPacketReader`) and the header parsers
(`VorbisIdentificationHeaderParser`, `VorbisSetupHeaderParser`) are in the library; `VorbisOggDecoder` (CPU, in
`SpawnDev.Codecs.References`) decodes a whole `.ogg` and is the reference the GPU decoder is checked against.

### Encoding

`OggVorbisEncoder` writes a whole `.ogg` file; `VorbisEncoderGpu` makes the packets, for a live stream or a container of your own. Both are libvorbis 1.3.7 on the accelerator, with all that it
does and decides: long and short blocks, noise and tone masking, floors, coupled channels, held bitrates. The packets are libvorbis's byte for byte on 88 sounds and settings (against a build
with strict floating point; other builds of libvorbis differ from each other in the same way).

```csharp
using SpawnDev.Codecs.Audio.Vorbis;

byte[] ogg = await OggVorbisEncoder.EncodeAsync(accelerator, pcm, sampleRate: 44100, channels: 2,      // interleaved float or int16
    new VorbisEncodeOptions { Quality = 0.5f, Comments = ["TITLE=A song"] });

using var encoder = new VorbisEncoderGpu(accelerator, 48000, 2, new VorbisEncodeOptions { Bitrate = 128000 });
// encoder.IdentificationHeader, CommentHeader, SetupHeader first; then, as the sound comes:
foreach (var packet in await encoder.EncodeAsync(samples)) Send(packet.Data, packet.GranulePosition);
foreach (var packet in await encoder.FinishAsync()) Send(packet.Data, packet.GranulePosition);
```

| Option | Meaning |
|--------|---------|
| `Quality` | -0.1 to 1.0, 0.3 by default (oggenc's `-q -1` to `10`) |
| `Bitrate`, `MaxBitrate`, `MinBitrate` | an average, a highest and a lowest rate, each alone or together; the encoder then chooses among 15 sizes of every packet. `ManageBitrate = false` only picks the quality that gives about the rate |
| `ReservoirBits`, `ReservoirBias`, `AverageDamping` | how a bitrate is held |
| `LowpassKHz`, `ImpulseNoiseTune`, `Coupling` | libvorbis's further settings |
| `Comments`, `Vendor`, `Serial`, `PageDurationUs` | what the file says, and its pages (one second each, as FFmpeg's) |

8 to 200 kHz, 1 to 255 channels. Files with 3 to 8 channels take their input in the order of a WAVE file, which is the one the loaders return (`waveOrder: false` for Vorbis's own);
`VorbisEncoderGpu` has Vorbis's order. The input can be managed memory, a JS typed array or a view on the accelerator. `VorbisAudioEncoderGpu` is the first encoder of this library (mono, one
block size); it is obsolete.

## FLAC

`FlacEncoderGpu.EncodeAsync` encodes interleaved integer PCM (any rate FLAC carries, 1..8 channels, 4..32 bits, any
length) to a complete FLAC file at compression levels 0..8. Levels 0..2 use the fixed polynomial predictors, 3..8 add LPC
(windowed autocorrelation, Levinson-Durbin, orders up to 12, the coefficients' precision chosen per predictor); every subframe
takes the cheapest of constant / verbatim / fixed / LPC with exact Rice parameters (escape-coded partitions included), every
stereo frame the cheapest of independent / left-side / right-side / mid-side. STREAMINFO carries the frame sizes and the MD5 of
the samples. All of it runs on the accelerator; the files are lossless (our decoder and libFLAC) and carry the same
metadata blocks as FFmpeg's and libFLAC's. Sizes of three pieces of music (20 s each, 16-bit stereo) together, in bytes:

| Level | This encoder | libFLAC 1.5.0 |
| --- | --- | --- |
| 5 | 3,215,355 | 3,258,044 |
| 8 | 3,141,057 | 3,161,744 (with `-e -p`: 3,141,877) |

`FlacEncodeOptions` sets one by one what a level stands for, and what else a file can hold:

| Options | |
| --- | --- |
| `BlockSize` | 16 to 65535 samples |
| `ChannelMode` | each stereo coding, or the best per frame |
| `MaxLpcOrder`, `OrdersPerWindow` | orders up to 32, and how many of each window are tried out |
| `Windows` | every window libFLAC knows (`FlacWindow`; `FlacWindow.Parse("subdivide_tukey(3);welch")` reads the notation of its `-A` option) |
| `CoefficientPrecision` | 5 to 15 bits, or the best |
| `MinPartitionOrder`, `MaxPartitionOrder` | 0 to 15 |
| `StreamableSubset` | refuses settings outside the format's streamable subset |
| `LimitMinBitrate` | at least 1 bit a sample also in silence, for players that stall otherwise |
| `Verify` | decodes the file and compares it before returning it |
| `SeekPointInterval`, `SeekPoints`, `SeekPlaceholders` | a seek table |
| `Vendor`, `Tags`, `ChannelMask`, `Pictures`, `CueSheet`, `Applications`, `Padding` | the other metadata blocks, checked by the rules of RFC 9639 |

```csharp
byte[] file = await encoder.EncodeAsync(pcm, channels: 2, sampleRateHz: 44100, bitsPerSample: 16, new FlacEncodeOptions
{
    CompressionLevel = 8,
    Tags = [new("TITLE", "Song"), new("ARTIST", "Band")],
    Pictures = [new FlacPicture { Type = FlacPictureType.FrontCover, MediaType = "image/jpeg", Data = jpeg }],
    SeekPointInterval = 441000,
});
FlacMetadata metadata = FlacMetadata.Read(file);     // rate, tags, pictures, cue sheet, seek points, ... of any FLAC file
```

The encoder is written from RFC 9639 and the linear prediction and Rice coding literature; the windows' shapes and names are
libFLAC's. Overloads: managed (integers, or floats that become integers of 4..32 bits), JS `Int32Array`, and
`ArrayView1D` in and out; `WarmUpAsync` compiles the kernels ahead of time. `EncodeOggAsync` writes the same frames into an
Ogg file (`.oga`; RFC 9639, section 10.1), with every metadata block but seek table and padding, which have no use there. The v1 `EncodeStreamAsync` (VERBATIM
subframes, 4096-sample blocks) is kept. The file does not depend on the backend: the analysis window is a series in
IEEE double arithmetic and the LPC kernels load with strict IEEE double emulation on WebGPU and WebGL (checked on the CPU
accelerator, CUDA and OpenCL by `FlacEncoderGpu_SameFileOnEveryBackend`).

`FlacDecoderGpu.DecodeAsync` decodes any conforming FLAC stream (RFC 9639) on the accelerator: fixed or variable block
size, 4..32 bits, 1..8 channels, every subframe type, Rice / Rice2 with escapes, wasted bits, every stereo mode, MD5
check; `DecodeFloatAsync` gives float32 planar samples as ComfyUI's Load Audio sees them. `FlacDecodeResult` carries the
rate, channels, bit depth, samples, every metadata block (`Metadata`) and the MD5 check; a damaged frame decodes to
silence of its length and the samples after it keep their time, as libFLAC does.

## Opus

`OpusDecoderGpu` decodes SILK, CELT and hybrid packets on the accelerator, with mode switches, redundancy frames, loss
concealment and DTX. On 21 real streams made by libopus 1.5.2 (fixed point, built from source) the PCM and the final range
are equal on every packet. `OpusEncoderGpu` makes SILK, CELT and hybrid packets (2.5 to 120 ms, CBR / VBR / constrained VBR,
complexity 0 to 10, 8 to 48 kHz); its packets and final range are byte-identical with libopus 1.5.2 on more than 250 streams.

```csharp
using var encoder = new OpusEncoderGpu(accelerator, 48000, 2, OpusEncoderApplication.Audio) { Bitrate = 96000 };
byte[] packet = await encoder.EncodePacketAsync(pcm16, frameSize: 960);        // 20 ms of interleaved int16

using var decoder = new OpusDecoderGpu(accelerator, 48000, 2);
float[] pcm = await decoder.DecodePacketAsync(packet);
```

Which coder a packet gets is libopus's choice, by the bitrate, the application, the stereo width and what the sound is: SILK for speech at low
rates, CELT for music and from about 64000 b/s on, hybrid (SILK below 8 kHz, CELT above) between them. `Mode` forces one. What helps the choice:

- `Application`: `Voip` expects speech, `Audio` (the usual one) music, `RestrictedLowDelay` is always CELT.
- `Signal`: `Voice` or `Music`, if you know it.
- `Complexity = 10`: the encoder listens itself (libopus's tonality analysis and its small neural network) and tells speech from music packet by packet. Give it more input than a
  packet holds, with `PacketDurationMs` for the packet's own length, and it hears up to 1.9 s ahead before it decides; `OggOpusEncoder` does so on its own.

```csharp
// speech over a network that loses packets
using var voice = new OpusEncoderGpu(accelerator, 48000, 1, OpusEncoderApplication.Voip) { Bitrate = 24000, InbandFec = OpusInbandFec.On, PacketLossPercent = 10, Dtx = true };
```

`InbandFec` puts a coarser copy of the last packet into each SILK packet, at rates and with a `PacketLossPercent` that make it worth it; `Dtx` sends packets of one or two bytes
during silence. SILK's kernels are loaded with the first packet that needs them.

`OpusMultistreamDecoderGpu` decodes sounds of up to 255 channels, whose packets hold several Opus streams: surround sound
(channel mapping family 1), ambisonics (2) and separate channels (255). It takes the numbers of streams and the channel
mapping of the OpusHead, and its output has the channels in that order (Vorbis's for surround sound: left, centre, right ...).
`VideoLoaderGpu` puts them into the order of a WAVE file, as ffmpeg does. For ambisonics with a matrix in place of the mapping
(family 3, RFC 8486) there is `OpusMultistreamDecoderGpu.CreateProjection`; the loader takes such Matroska and WebM files too.
`OutputGainQ8` of both decoders is the output gain of an OpusHead (libopus OPUS_SET_GAIN, with its clipping).

```csharp
// 5.1: four streams, the first two stereo
using var surround = new OpusMultistreamDecoderGpu(accelerator, 48000, 6, 4, 2, new byte[] { 0, 4, 1, 2, 3, 5 });
float[] pcm = await surround.DecodePacketAsync(packet);
```

`OpusMultistreamEncoderGpu` makes such packets, with the options of `OpusEncoderGpu` for all streams: `CreateSurround` for the channel mapping families
(1: 3 to 8 channels, whose bits follow how much the channels mask each other; 2: ambisonics; 255: separate channels), `CreateProjection`
for ambisonics with a matrix (family 3, first to fifth order), the constructor for any other layout. The packets are those of libopus
1.5.2 byte for byte, checked with 45 files of its own. As there, ambisonics (family 2) and the stereo streams of a surround sound are always CELT, which keeps
the place of a sound. Set a `Bitrate`: without one libopus codes surround sound narrowband, and so does this. `GetOpusHead` has the header for a container.

```csharp
using var encoder = OpusMultistreamEncoderGpu.CreateSurround(accelerator, 48000, 6, 1, OpusEncoderApplication.Audio);
encoder.Bitrate = 256000;                                            // all channels together
byte[] packet = await encoder.EncodePacketAsync(pcm16, frameSize: 960);   // left, centre, right, left and right behind, low frequencies
```

A lost packet: `DecodeLostAsync(samples)` conceals it. A SILK or hybrid packet can hold a copy of the packet before it at a lower rate
(in-band FEC; `OpusPacket.HasLbrr` tells), so once the next packet is there, `DecodeLostAsync(samples, nextPacket)` decodes the copy,
and conceals what it leaves out (libopus's `decode_fec`). Then decode the next packet as usual.

```csharp
float[] lost = await decoder.DecodeLostAsync(960, nextPacket);   // the 20 ms before nextPacket
float[] next = await decoder.DecodePacketAsync(nextPacket);
```

Both decoders also have `Reset` (another stream, or a seek), `PhaseInversionDisabled` (for stereo that is mixed down to mono later) and
`LastPacketSamples`; `OpusDecoderGpu` has `Bandwidth` and `GetPitchAsync` as well.

`OggOpusEncoder.EncodeAsync` encodes interleaved int16 or float PCM (8, 12, 16, 24 or 48 kHz, 1 to 255 channels) to a
whole Ogg Opus file or into a `Stream` (managed, JS typed array and `ArrayView1D` overloads): application Audio,
unconstrained VBR, 20 ms packets, 64000 b/s mono or 96000 b/s stereo unless `OggOpusEncodeOptions.Bitrate` says
otherwise, pre-skip equal to the encoder's lookahead. Three to eight channels are surround sound, in the order of a WAVE file
(5.1: left, right, centre, low frequencies, left and right behind; `OpusMultistreamEncoderGpu` itself has Vorbis's order unless
`CreateSurround` is given `waveOrder: true`), at 64000 b/s a stream and 32000 more for a stereo one, as ffmpeg does: 320000 for
5.1. `ChannelMappingFamily` chooses ambisonics (2, or 3 with a matrix) or separate channels (255) instead. `PacketDurationMs`
(2.5 to 120), `Bandwidth`, `Signal`, `ForceChannels`, `OutputGainQ8`, `PageDurationUs` and the rest are options too. `EncodePacketsAsync` returns the packets, the OpusHead and the
pre-skip for a container writer (`VideoFileEncoderGpu` uses it, with `VideoFileEncodeOptions.AudioOptions`); `WarmUpAsync` loads the kernels ahead of time.
`OggOpusWriter` frames already-encoded packets into Ogg pages (RFC 3533, RFC 7845 OpusHead / OpusTags). The Ogg Opus
writer and encoder are written from those specifications; the stream layout was worked out by running ffmpeg and reading
its output, and no FFmpeg code is used.

The CPU path (SILK, CELT and hybrid, encode and decode) is in `SpawnDev.Codecs.References` on top of
[Concentus](https://github.com/lostromb/concentus) (BSD-3); it is one of the references the GPU classes are checked against.

## MP3

`Mp3EncoderGpu.EncodeAsync` encodes float or int32 interleaved PCM (mono or stereo, every Layer III sample rate from 8 to
48 kHz: MPEG-1, 2 and 2.5) to an MP3 file. `Mp3EncodeOptions`: `BitrateKbps` (CBR, default 128), `VbrQuality` (0..9, VBR),
`AverageKbps` (VBR with this average), `FreeFormat` (any constant bit rate; few decoders play it), `MixedBlocks` (long windows for the bass under an attack), `IntensityStereoFrom` (one sound and a direction above this frequency),
`ChannelMode` (joint stereo by default, mid / side, stereo or dual channel), `ForceLongBlocks`, `BitReservoir` (default on), the header's
`Crc`, `Copyright`, `Original`, `PrivateBit` and `Emphasis`, ID3v2 tags (`WriteId3`, `Tags`, `Id3Encoder`) and the
Info frame (`WriteInfoFrame`, `InfoEncoder`), which carries the encoder delay and padding so decoders play the file
gaplessly. Everything that touches samples or bits runs on the accelerator: polyphase analysis, MDCT, an MDCT-domain
psychoacoustic model, the scalefactor and quantization loops, window switching (short blocks, pre-echo control), Huffman
coding, the bit reservoir, mid / side choice and frame assembly. It is written from ISO 11172-3 and 13818-3 and the public
literature; it contains no LAME code. FFmpeg decodes every test file without errors and gaplessly (exact input length).

`EncodeAsync` also takes an `ArrayView<float>`, for a sound that is already on the accelerator. A sound that comes in parts, such as
speech while it is being made, or one too long to be in memory at once, goes through a stream (constant bit rate):

```csharp
using var encoder = new Mp3EncoderGpu(accelerator);
using var stream = await encoder.OpenStreamAsync(channels: 1, sampleRate: 24000, new Mp3EncodeOptions { BitrateKbps = 96 });
file.SetLength(stream.OpeningLength);                       // kept free for the tag and the Info frame
file.Seek(0, SeekOrigin.End);
while (await NextPartAsync() is { } part)                   // an ArrayView<float> or host memory, of any length
    await file.WriteAsync(await stream.EncodeAsync(part));  // the frames that are finished
await file.WriteAsync(await stream.FinishAsync());
file.Position = 0;
await file.WriteAsync(stream.Opening);
```

The file does not depend on how the sound was divided. In a browser `EncodeToUint8ArrayAsync` and `FinishToUint8ArrayAsync` give the
frames as JS arrays that never enter the .NET heap: put `Opening` before them in a `Blob`, or leave it out where the frames are sent on.

`Mp3DecoderGpu` is a port of minimp3 (CC0) as kernels: `DecodeAsync` returns interleaved float32, `DecodeFloatAsync` planar
float32, `WarmUpAsync` loads the kernels. MPEG-1 / 2 / 2.5 Layer III, mono and stereo, mid / side and intensity stereo,
short and mixed blocks, free format, CRC frames and ID3v2 tags; gapless with the Info frame's delay and padding. Damaged
frames come out as silence and keep their time. Bit-exact with minimp3 on 21 fixtures.
It plays the other two layers of MPEG audio as well, MP2 (broadcasts, video CDs) and MP1 (`Mp3DecodeResult.Layer`): every table of bit
allocations, joint stereo, free format and CRC frames, bit-exact with minimp3 on 28 fixtures and on the conformance streams of ISO/IEC 11172-4.

## Audio containers and helpers

| | Read | Write |
|---|---|---|
| RIFF / WAVE | 8 to 32-bit PCM, 32-bit float, multi-channel, WAVE_FORMAT_EXTENSIBLE | yes |
| AIFF | 8 to 32-bit PCM, 80-bit extended sample rate | yes |
| Ogg | pages, packets, CRC-32, multiplexed streams | yes (`OggPageWriter`; `OggOpusWriter` for Opus files) |

Transforms: GPU MDCT / IMDCT kernels (the Vorbis decoder's IMDCT computes each output sample directly; a fast transform
is planned) and CPU references.
