// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// One call from RGB frames (ComfyUI's IMAGE layout: float32 H x W x 3 per frame, values in [0, 1]; or grey / RGBA, see
// VideoFileEncodeOptions.FrameChannels) + frame rate + optional audio to an MP4 or WebM file. Per frame on the
// accelerator: float RGB -> RGBA8 (ComfyUI's save: x * 255 clamped and truncated), RGBA8 -> YUV 4:2:0 (WebPRgbaToYuvGpu,
// BT.601 limited range), then the encoder (VP9 or AV1, any picture size). VP9 with another chroma format, bit depth or colour space:
// float RGB -> its planes in one kernel (RgbToYuvGpu). Audio: Opus, Vorbis, FLAC or MP3 packets (SoundTrackEncoder;
// 8, 12, 16, 24 or 48 kHz input). Muxing: Mp4Writer or WebMWriter.
//
// The picture never leaves the accelerator, in or out. Each encoded packet is copied into a payload store on the
// accelerator; only its length (and for AV1 the few bytes of its temporal delimiter and sequence header, which the
// container rewrites) is read back. The muxers lay the file out on the host with the payloads held by reference
// (DeviceFileLayout): framing bytes (box and element headers, sample tables, cues; the Opus packets) plus a segment list,
// and one kernel gathers framing and payloads into the file on the accelerator. The file comes back as a device view
// (EncodeToDeviceAsync), a JS Uint8Array (browser: EncodeToUint8ArrayAsync, never the .NET heap), or a byte[] (a
// terminal readback for desktop callers).
//
// Frames come from host arrays (one staged upload per frame), JS typed arrays (browser), one accelerator view of N
// frames, or several views each of whole frames (a clip larger than one buffer can hold: ML hands long clips back in
// parts).
//
// VP8 (Vp8InterFrameEncoderGpu): key and inter frames from one encoder, a key frame every KeyFrameInterval frames and at a scene cut.
// VP9 (Vp9EncoderGpu): a key frame every VideoFileEncodeOptions.KeyFrameInterval frames, the frames between predicted
// from the frame before (motion search); the containers mark only the key frames as sync samples. AV1 does the same
// (Av1InterFrameEncoderGpu: key frames with every intra mode, inter frames). Both have a key frame also where most of the picture is
// new or an inter frame would be larger than the last key frame (a scene cut).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.Codecs.Container;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Images.Yuv;
using SpawnDev.Codecs.Video.Av1;
using Av1FilmGrainParams = SpawnDev.Codecs.Video.Av1.Decoder.Av1FilmGrainParams;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using System.Runtime.Versioning;

namespace SpawnDev.Codecs.Video;

/// <summary>The file format <see cref="VideoFileEncoderGpu"/> writes.</summary>
public enum VideoContainer
{
    /// <summary>MP4 (ISO BMFF).</summary>
    Mp4,
    /// <summary>WebM (Matroska).</summary>
    WebM,
    /// <summary>Matroska (.mkv): the WebM layout with DocType "matroska".</summary>
    Mkv,
}

/// <summary>Options of <see cref="VideoFileEncoderGpu.EncodeAsync(IReadOnlyList{float[]}, int, int, int, int, LoadedAudio?, VideoFileEncodeOptions?)"/> and its overloads.</summary>
public sealed record VideoFileEncodeOptions
{
    /// <summary>The file format.</summary>
    public VideoContainer Container { get; init; } = VideoContainer.Mp4;
    /// <summary>The video codec: VP8, VP9 or AV1 (each: key frames + inter frames), any picture size.</summary>
    public VideoCodec Codec { get; init; } = VideoCodec.Vp9;
    /// <summary>
    /// Base quantizer index (VP9 and AV1 0..255, VP8 0..127; lower is better quality, bigger file). Null: 30 for VP8 and VP9, 32 for AV1. VP9's and AV1's 0 is lossless: the decoded
    /// YUV pictures are those the RGB frames were converted to, every sample; with <see cref="Vp9ColorSpace"/> Srgb, or <see cref="Av1Colors"/> <see cref="VideoColors.Srgb"/>, those are
    /// the RGB pictures themselves. It has no <see cref="VideoBitrate"/>. A key frame gets a finer one than the frames predicted from it, which makes the file smaller at the same quality.
    /// </summary>
    public int? QIndex { get; init; }
    /// <summary>
    /// The video's bitrate in bits per second, on average over the file: the encoder picks each frame's quantizer (in one pass, or two: <see cref="VideoTwoPass"/>). <see cref="QIndex"/> is then
    /// the finest one it may use, for pictures that need fewer bits than this; null: no limit. Null: <see cref="QIndex"/> for every frame, but for AV1's key frames.
    /// </summary>
    public long? VideoBitrate { get; init; }
    /// <summary>
    /// Streaming, with <see cref="VideoBitrate"/>: a player collects this many seconds of the video before it starts. No frame is then larger than what has
    /// arrived when it is due, so over a connection of exactly that bitrate the picture never waits; a frame that would be is coded again. Null: only the
    /// average over the file counts. Sound and the file's framing come on top.
    /// </summary>
    public double? VideoBufferSeconds { get; init; }
    /// <summary>
    /// With <see cref="VideoBitrate"/>: codes the video twice, the first time only to learn what each frame needs. The file then meets the bitrate closely, and
    /// its bytes go where they do the most: the quality is more even and, for clips whose content changes, better. Takes up to twice the time. A file that
    /// misses its bytes by more than a twentieth (short clips can) is coded once or twice more, with what the passes before have shown.
    /// </summary>
    public bool VideoTwoPass { get; init; }
    /// <summary>
    /// The codec of the sound: Opus (the default) goes into every container, Vorbis into WebM and MKV, FLAC (lossless, up to 8 channels) and MP3 (one or two channels, at the sample
    /// rates MP3 has) into MP4 and MKV.
    /// </summary>
    public AudioCodec AudioCodec { get; init; } = AudioCodec.Opus;

    /// <summary>
    /// The sound's bitrate in bits per second. Null: for Opus 64000 mono, 96000 stereo, and for more channels the sum over their streams (5.1: 320000); for Vorbis and MP3 what
    /// <see cref="VorbisOptions"/> and <see cref="Mp3Options"/> say. MP3 takes the nearest of its bitrates; FLAC has none.
    /// </summary>
    public int? AudioBitrate { get; init; }

    /// <summary>Vorbis: the settings of the sound. Its serial number and page duration are for Ogg files only. Null: quality 0.3.</summary>
    public VorbisEncodeOptions? VorbisOptions { get; init; }

    /// <summary>FLAC: the settings of the sound (level, block size, channel mode); the rest is for FLAC files only. Null: level 5.</summary>
    public FlacEncodeOptions? FlacOptions { get; init; }

    /// <summary>FLAC: the bits of a sample, 4 to 24. The float samples become the nearest of these integers: 24 keep every sample that came from 24 bits or fewer.</summary>
    public int FlacBitsPerSample { get; init; } = 16;

    /// <summary>MP3: the settings of the sound. Its tags and Info frame are for MP3 files only. Null: 128 kb/s.</summary>
    public Mp3EncodeOptions? Mp3Options { get; init; }

    /// <summary>The other settings of Opus sound (<see cref="OggOpusEncodeOptions"/>): packet duration, constant bitrate, bandwidth, channel mapping family and so on. Its tags, vendor and
    /// serial number are for Ogg files only. <see cref="AudioBitrate"/>, if there is one, goes before its bitrate.</summary>
    public OggOpusEncodeOptions? AudioOptions { get; init; }
    /// <summary>
    /// A key frame at least every this many frames; the frames between are predicted from the frame before them (much smaller
    /// files for moving pictures that change little from frame to frame). Null: 128. 1: every frame a key frame. A scene cut
    /// starts with a key frame too: where most of the picture is new or an inter frame would be larger than the last key frame.
    /// </summary>
    public int? KeyFrameInterval { get; init; }
    /// <summary>
    /// The size a player is to show the film at, 1 .. 65535 each way: for pictures whose pixels are not square, or that were made smaller than they are to be seen. It goes into the container,
    /// into VP9's frames (its render size), and into VP8's key frames when it is 5/4, 5/3 or 2 times the pictures' size. Null: their own size.
    /// </summary>
    public (int Width, int Height)? DisplaySize { get; init; }
    /// <summary>
    /// AV1: keeps the tile grid inside an AV1 level (a seq_level_idx such as <see cref="Av1.Av1Level.Level5_1"/>;
    /// <see cref="Av1.Av1KeyframeEncoderGpu.LevelLimit"/>): slower to encode, and a file every decoder of that level
    /// must decode. Null: no limit (<see cref="Av1TileSize"/> alone says how large the tiles are). Either way the file signals the level
    /// it really conforms to, which without a limit is a high one, or "maximum parameters", for most picture sizes.
    /// </summary>
    public int? Av1LevelLimit { get; init; }
    /// <summary>
    /// AV1: the most superblocks of 64x64 that a tile is wide and high, 1 .. 64 (aomenc's <c>--tile-columns</c> and <c>--tile-rows</c>). Every tile is coded by one thread and starts over with what
    /// it knows of its neighbours and of how often each symbol comes: larger tiles make smaller files that take longer to encode and to decode. The picture's size, the 256 tiles that players' chips
    /// decode at most and <see cref="Av1LevelLimit"/> may ask for larger ones. Null: 4.
    /// </summary>
    public int? Av1TileSize { get; init; }
    /// <summary>
    /// AV1: the bits of a sample, 8, 10 or 12. 10 keep smooth gradients free of bands, also at small sizes, and the frames' floats are then not cut to 8 bits first; every AV1
    /// decoder shows them (the Main profile). 12 are of the Professional profile, which hardware decoders do not have.
    /// </summary>
    public int Av1BitDepth { get; init; } = 8;
    /// <summary>
    /// AV1: the colours the file names and whose matrix the frames are converted with, such as <see cref="VideoColors.Bt709"/> or, for high dynamic range,
    /// <see cref="VideoColors.Bt2020Pq"/>. The frames' values count as R, G, B of those colours, by that curve: nothing but the matrix is applied. Null: BT.601's matrix, and the
    /// file names no colours.
    /// </summary>
    public VideoColors? Av1Colors { get; init; }
    /// <summary>AV1: a film without colour: only the frames' luma is coded.</summary>
    public bool Av1Monochrome { get; init; }
    /// <summary>
    /// AV1: how many colour samples the pictures have: 4:2:0, the default, which every player shows; 4:4:4, which keeps thin coloured lines and text sharp and which
    /// <see cref="VideoColors.Srgb"/> needs; or 4:2:2, half as many across, as cameras and editing programs have. Files with 4:4:4 are of the High profile (Professional with 12 bits),
    /// which few hardware decoders have, those with 4:2:2 of the Professional one.
    /// </summary>
    public ChromaSampling Av1Chroma { get; init; }
    /// <summary>
    /// AV1: players add the noise that a camera at this ISO sensitivity would have (<see cref="Av1FilmGrainTable.PhotonNoise"/>): 100 to 400 is hardly seen, 1600 plainly, 6400 and more is
    /// strong. It hides what coding smooths out and the steps in gradients, for a few bytes a picture; the coded pictures stay as they are. For frames without noise: that of noisy ones is
    /// coded as before. Null: none.
    /// </summary>
    public int? Av1FilmGrainIso { get; init; }
    /// <summary>AV1: the film grain that players add, as a table of libaom's tools or parameters of one's own have it, instead of <see cref="Av1FilmGrainIso"/>. Null: none.</summary>
    public Av1FilmGrainTable? Av1FilmGrain { get; init; }
    /// <summary>
    /// AV1: takes the film's own noise out of its pictures before they are coded, measures it, and has players add film grain that looks the same: noise takes most of a noisy film's bytes, for no
    /// frame can be predicted from the noise of another. 1 to 50, as aomenc's <c>--denoise-noise-level</c>: noise with a deviation of a fifth of it, in 8-bit samples, is taken out, weaker noise
    /// with some of the picture's finest detail. A decoder that leaves the grain out (<c>Av1DecoderGpu.ApplyFilmGrain</c> = false) shows the film without its noise. Not with <see cref="Av1FilmGrainIso"/>,
    /// <see cref="Av1FilmGrain"/> or lossless frames. Null: the noise is coded with the pictures.
    /// </summary>
    public int? Av1DenoiseLevel { get; init; }
    /// <summary>AV1: the loop filter's sharpness and deltas (its level the encoder chooses for each frame). Null: sharpness 0, no deltas.</summary>
    public Av1FilterOptions? Av1Filter { get; init; }
    /// <summary>AV1: what is added to <see cref="QIndex"/> for luma DC and for chroma, such as a finer chroma quantizer. The default: nothing.</summary>
    public Av1QuantizerDeltas Av1QuantizerDeltas { get; init; }
    /// <summary>AV1: coarser steps for the frequencies whose errors are seen less, as libaom's enable-qm: <c>new()</c> for its levels 5 to 9. Null: every frequency has the plane's step.</summary>
    public Av1QuantizerMatrices? Av1QuantizerMatrices { get; init; }
    /// <summary>
    /// AV1: up to eight segments of a picture's 16x16 positions, each with its own quantizer and loop filter levels: a region of interest
    /// (<see cref="Av1.Av1Segments.Map"/>: one map for the clip or one for each frame, on the encoder's accelerator), or
    /// <see cref="Av1.Av1Segments.AdaptiveQuantization"/>. Null: every block takes <see cref="QIndex"/>.
    /// </summary>
    public Av1Segments? Av1Segments { get; init; }
    /// <summary>
    /// AV1: a quantizer and loop filter levels for each superblock of 64x64 (libaom's <c>deltaq-mode</c>, <c>deltalf-mode</c>), by values on the encoder's accelerator: one picture's for
    /// the clip, or those of each frame. Null: every superblock has the frame's.
    /// </summary>
    public Av1SuperblockOptions? Av1Superblocks { get; init; }
    /// <summary>
    /// VP8: the token partitions of a frame, 1, 2, 4 or 8: a decoder can read each with its own thread; every one past the first costs a frame
    /// about seven bytes. The pictures are the same. Null: 1, from 640x480 on 4, from 1280x720 on 8.
    /// </summary>
    public int? Vp8TokenPartitions { get; init; }
    /// <summary>
    /// VP8: up to four segments of a picture's macroblocks, each with its own quantizer and loop filter level: a region of interest
    /// (<see cref="Vp8.Vp8Segments.Map"/>: one map for the clip or one for each frame, on the encoder's accelerator), or
    /// <see cref="Vp8.Vp8Segments.AdaptiveQuantization"/>. Null: every macroblock takes <see cref="QIndex"/>.
    /// </summary>
    public Vp8Segments? Vp8Segments { get; init; }
    /// <summary>
    /// VP8: the stream's version. The default predicts between pixels with a six-tap filter; versions 1 to 3 with a bilinear one, 3 also with chroma vectors at
    /// full pixels: faster to decode, larger files. 1 and 3 have the simple loop filter unless <see cref="Vp8Filter"/> is given.
    /// </summary>
    public Vp8Version Vp8Version { get; init; }
    /// <summary>VP8: the loop filter's type, sharpness and deltas (its level the encoder chooses for each frame). Null: the normal filter, sharpness 0, no deltas.</summary>
    public Vp8FilterOptions? Vp8Filter { get; init; }
    /// <summary>VP8: what is added to <see cref="QIndex"/> for each kind of coefficient, such as a finer chroma quantizer. The default: nothing.</summary>
    public Vp8QuantizerDeltas Vp8QuantizerDeltas { get; init; }
    /// <summary>VP9: the loop filter's sharpness and deltas (its level the encoder chooses for each frame). Null: sharpness 0, no deltas.</summary>
    public Vp9FilterOptions? Vp9Filter { get; init; }
    /// <summary>VP9: what is added to <see cref="QIndex"/> for luma DC and for chroma, such as a finer chroma quantizer. The default: nothing.</summary>
    public Vp9QuantizerDeltas Vp9QuantizerDeltas { get; init; }
    /// <summary>
    /// VP9: up to eight segments of a picture's 16x16 positions, each with its own quantizer, loop filter level or reference: a region of interest
    /// (<see cref="Vp9.Vp9Segments.Map"/>: one map for the clip or one for each frame, on the encoder's accelerator), or
    /// <see cref="Vp9.Vp9Segments.AdaptiveQuantization"/>. Null: every block takes <see cref="QIndex"/>.
    /// </summary>
    public Vp9Segments? Vp9Segments { get; init; }
    /// <summary>
    /// VP9: how many colour samples the pictures have. The default, 4:2:0, is what every player shows, often in hardware; 4:4:4 keeps thin coloured lines and text sharp. Files with
    /// the others are VP9 profile 1 (3 above 8 bits), which few hardware decoders and not every player show. MP4 has no code for 4:4:0, only WebM and MKV take it.
    /// </summary>
    public ChromaSampling Vp9Chroma { get; init; }
    /// <summary>
    /// VP9: the bits of a sample, 8, 10 or 12. 10 keep smooth gradients free of bands, and the frames' floats are then not cut to 8 bits first. Files with more than 8 are VP9
    /// profile 2 (3 without 4:2:0).
    /// </summary>
    public int Vp9BitDepth { get; init; } = 8;
    /// <summary>
    /// VP9: the colour space the frames are converted to and the file names: Bt601 (the default), Bt709, Smpte170, Smpte240, Bt2020, or Srgb: no conversion, the pictures are the
    /// frames' R, G and B in the full range, which needs <see cref="Vp9Chroma"/> 4:4:4. With <see cref="QIndex"/> 0 such a file is lossless RGB. Only the matrix changes: the
    /// frames' values count as R, G, B of that colour space.
    /// </summary>
    public Vp9ColorSpace Vp9ColorSpace { get; init; } = Vp9ColorSpace.Bt601;
    /// <summary>VP9: a lost frame costs the frames after it no more than its picture (<see cref="Vp9EncoderGpu.ErrorResilient"/>), for larger files.</summary>
    public bool Vp9ErrorResilient { get; init; }
    /// <summary>VP9: decoders can work on several frames at once (<see cref="Vp9EncoderGpu.FrameParallel"/>), for slightly larger files.</summary>
    public bool Vp9FrameParallel { get; init; }
    /// <summary>AV1: a lost frame costs the frames after it no more than its picture, as nothing else of it is needed to read them, for larger files.</summary>
    public bool Av1ErrorResilient { get; init; }
    /// <summary>AV1: decoders can read several frames at once, as none needs what another ends with, for larger files.</summary>
    public bool Av1FrameParallel { get; init; }
    /// <summary>
    /// AV1: temporal layers, 1 (none) to 6. With 2 every other frame, with 3 three of four, with 4 seven of eight are in the upper ones, which no frame of a lower one is predicted from: a server or a
    /// player (<see cref="Av1.Decoder.Av1DecoderGpu.OperatingPoint"/>) can leave them out, for half, a quarter or an eighth of the frame rate and fewer bits. Larger files. Not with hidden frames.
    /// </summary>
    public int Av1TemporalLayers { get; init; } = 1;

    /// <summary>
    /// AV1: super-resolution, 9 to 16. Only 8 / this of every frame's width is coded, down to half of it at 16, and every AV1 decoder makes the pictures as wide as they were, by a filter of the
    /// format, before it shows them and predicts from them. For low bitrates, where coarser quantizers show more than less detail across does. 0, the default: the whole width. Maps for
    /// <see cref="Av1Segments"/> and <see cref="Av1Superblocks"/> are of what is coded. Not with <see cref="QIndex"/> 0.
    /// </summary>
    public int Av1SuperResolution { get; init; }
    /// <summary>
    /// VP9 and AV1: frames of several sizes. Called with the number of a picture, it says how much of that one is coded: 9 to 16 for 8 / this of its width and height, down to half of them at 16; 0
    /// for all of it. For a film that must stay below a bitrate where much changes. A frame may be predicted from those of other sizes, and players show all of them as large as the pictures came;
    /// unlike with <see cref="Av1SuperResolution"/>, how they enlarge them is up to them. Together with that at least half of the width must be left. Not with <see cref="QIndex"/> 0, maps for
    /// <see cref="Vp9Segments"/>, <see cref="Av1Segments"/> and <see cref="Av1Superblocks"/>, or AV1's hidden frames (<see cref="AltRefInterval"/>). Null, the default: every frame is as large as
    /// its picture.
    /// </summary>
    public Func<int, int>? Resize { get; init; }
    /// <summary>
    /// AV1: every so many frames after a key frame there is one that is coded without the frames before it, and none after it is predicted from those (an intra-only frame): from there on a
    /// player that lost frames shows the right pictures again. Players cannot start or seek there, as at a key frame. Null: none.
    /// </summary>
    public int? Av1IntraOnlyInterval { get; init; }
    /// <summary>
    /// AV1: every so many frames after a key frame there is a switch frame (libaom's <c>sframe-dist</c>): it needs nothing of the frames before it but their pictures, and every later frame is
    /// predicted from it or later ones, so that a player can change there from another encoding of the same film to this one. Null: none.
    /// </summary>
    public int? Av1SwitchFrameInterval { get; init; }
    /// <summary>
    /// Every this many frames (at least 2) the picture that many frames ahead is coded first, as a hidden frame that no player shows; the frames up to
    /// it are predicted from it too (alt-ref), not only from those before them. Null: no hidden frames. In VP8 that picture is coded again when its time comes, and
    /// MP4 has no place for such a frame, only WebM and MKV; in VP9 and AV1 a byte or a few then show the hidden frame, and it travels in the packet of the next shown one.
    /// VP9 and AV1: where another scene begins before that picture, there is none, and the scene starts with a key frame. The hidden frame is that picture as it is, not a filtered one: in VP8 it costs bytes on ordinary clips (measured: 4 to 9 % more), so it is for special cases.
    /// </summary>
    public int? AltRefInterval { get; init; }
    /// <summary>
    /// AV1, with <see cref="AltRefInterval"/>: how many hidden frames can wait for their turn at once, 1 to 5. With 1 it is the last picture of each interval; with 2 also the one in the
    /// middle of what is left before it, and so on: with 3 levels and an interval of 8 only every second picture is not coded ahead. Each takes the memory of a picture, here and in a
    /// player.
    /// </summary>
    public int AltRefLevels { get; init; } = 1;
    /// <summary>
    /// Floats per pixel of the input frames: 3 (R, G, B: ComfyUI's IMAGE), 4 (R, G, B, A: alpha is not coded) or 1
    /// (grey: R = G = B). A frame is <c>height * width * FrameChannels</c> floats.
    /// </summary>
    public int FrameChannels { get; init; } = 3;

    /// <summary>
    /// The base quantizer index for a libvpx / libaom style quantizer (crf / cq-level, 0..63): their quantizer_to_qindex
    /// table (q * 4 for 0..61, 62 -> 249, 63 -> 255), at least 1 (not lossless, which VP9 and AV1 have as <see cref="QIndex"/> 0). A fixed quantizer for
    /// every frame: the same crf does not give the file size libvpx / libaom give (<see cref="VideoBitrate"/> gives a size).
    /// </summary>
    public static int QIndexFromCrf(int crf)
    {
        if (crf < 0 || crf > 63) throw new ArgumentOutOfRangeException(nameof(crf), "crf is 0..63.");
        int q = crf <= 61 ? crf * 4 : crf == 62 ? 249 : 255;
        return Math.Max(1, q);
    }
}

/// <summary>Encodes RGB frames (+ audio) into an MP4 or WebM file on the accelerator.</summary>
public sealed class VideoFileEncoderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly WebPRgbaToYuvGpu _toYuv;
    /// <summary>VP9 formats <see cref="_toYuv"/> does not have.</summary>
    private readonly RgbToYuvGpu _toPlanes;
    private Vp9EncoderGpu? _vp9;
    private Vp8InterFrameEncoderGpu? _vp8;
    private Av1InterFrameEncoderGpu? _av1Inter, _smoother;
    private VideoDependencyGpu? _dependency;
    private Action<Index1D, ArrayView<float>, ArrayView<byte>, int>? _toRgba;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int>? _copy;
    /// <summary>The bytes behind a packet of two VP9 frames, on their way to the payloads.</summary>
    private MemoryBuffer1D<byte, Stride1D.Dense>? _superframeIndex;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int>? _gather;
    private Task? _kernelsLoad;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _payloads;   // the encoded packets of the current file, back to back
    private readonly StageBuffer<byte> _framing, _file;
    private readonly StageBuffer<int> _segments;

    /// <summary>Measurements (DemoConsole vp9-encode-bench): called with the VP9 encoder before each file's first frame.</summary>
    internal Action<Vp9EncoderGpu>? Vp9Setup { get; set; }

    /// <summary>An encoder on <paramref name="accelerator"/>. Compiles nothing until the first encode.</summary>
    public VideoFileEncoderGpu(Accelerator accelerator)
    {
        _acc = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
        _toYuv = new WebPRgbaToYuvGpu(accelerator);
        _toPlanes = new RgbToYuvGpu(accelerator);
        _framing = new StageBuffer<byte>(accelerator);
        _file = new StageBuffer<byte>(accelerator);
        _segments = new StageBuffer<int>(accelerator);
    }

    /// <summary>Where frame k is: a view on the accelerator. With staging, it is handed a one-frame buffer to upload into (and return).</summary>
    private delegate ArrayView1D<float, Stride1D.Dense> FrameSource(int k, ArrayView1D<float, Stride1D.Dense> stage);

    // ------------------------------------------------------------------ public overloads

    /// <summary>
    /// Encode <paramref name="frames"/> (each <c>height * width * FrameChannels</c> floats, R, G, B in [0, 1]) at
    /// <paramref name="fpsNum"/> / <paramref name="fpsDen"/> frames per second, with <paramref name="audio"/> (optional,
    /// interleaved float) as a sound track (<see cref="VideoFileEncodeOptions.AudioCodec"/>). Returns the file.
    /// </summary>
    public async Task<byte[]> EncodeAsync(IReadOnlyList<float[]> frames, int width, int height, int fpsNum, int fpsDen,
        LoadedAudio? audio = null, VideoFileEncodeOptions? options = null)
    {
        options ??= new VideoFileEncodeOptions();
        var source = HostFrames(frames, width, height, fpsNum, fpsDen, options);
        return await DownloadAsync(await EncodeCoreAsync(frames.Count, true, source, width, height, fpsNum, fpsDen, audio, options));
    }

    /// <summary>
    /// As <see cref="EncodeAsync(IReadOnlyList{float[]}, int, int, int, int, LoadedAudio?, VideoFileEncodeOptions?)"/>
    /// for frames that are already on the accelerator: <paramref name="frames"/> holds
    /// <paramref name="frameCount"/> frames one after the other (ComfyUI's IMAGE batch layout, N x H x W x 3 floats).
    /// Nothing of the picture crosses to the host; the file is read back once, at the end.
    /// </summary>
    public async Task<byte[]> EncodeAsync(ArrayView1D<float, Stride1D.Dense> frames, int frameCount, int width, int height, int fpsNum, int fpsDen,
        LoadedAudio? audio = null, VideoFileEncodeOptions? options = null)
        => await DownloadAsync(await EncodeToDeviceAsync(frames, frameCount, width, height, fpsNum, fpsDen, audio, options));

    /// <summary>
    /// As <see cref="EncodeAsync(ArrayView1D{float, Stride1D.Dense}, int, int, int, int, int, LoadedAudio?, VideoFileEncodeOptions?)"/>
    /// for a clip held in several accelerator buffers: each of <paramref name="parts"/> holds whole frames one after
    /// the other (its length a multiple of <c>height * width * FrameChannels</c>); the clip is the parts in order.
    /// </summary>
    public async Task<byte[]> EncodeAsync(IReadOnlyList<ArrayView1D<float, Stride1D.Dense>> parts, int width, int height, int fpsNum, int fpsDen,
        LoadedAudio? audio = null, VideoFileEncodeOptions? options = null)
        => await DownloadAsync(await EncodeToDeviceAsync(parts, width, height, fpsNum, fpsDen, audio, options));

    /// <summary>
    /// Encode frames on the accelerator (as the ArrayView1D overload) and hand the file back where it was built: a view
    /// of exactly the file's length into a buffer this encoder owns, valid until its next encode or its disposal. The
    /// picture, the encoded video and the file never cross to the host.
    /// </summary>
    public Task<ArrayView1D<byte, Stride1D.Dense>> EncodeToDeviceAsync(ArrayView1D<float, Stride1D.Dense> frames, int frameCount, int width, int height,
        int fpsNum, int fpsDen, LoadedAudio? audio = null, VideoFileEncodeOptions? options = null)
    {
        options ??= new VideoFileEncodeOptions();
        long values = CheckArguments(frameCount, width, height, fpsNum, fpsDen, options);
        if (frames.Length < frameCount * values)
            throw new ArgumentException($"frames must hold frameCount * width * height * {options.FrameChannels} = {frameCount * values} floats; it holds {frames.Length}.", nameof(frames));
        return EncodeCoreAsync(frameCount, false, (k, _) => frames.SubView(k * values, values), width, height, fpsNum, fpsDen, audio, options);
    }

    /// <summary>
    /// As <see cref="EncodeToDeviceAsync(ArrayView1D{float, Stride1D.Dense}, int, int, int, int, int, LoadedAudio?, VideoFileEncodeOptions?)"/>
    /// for a clip held in several accelerator buffers (see
    /// <see cref="EncodeAsync(IReadOnlyList{ArrayView1D{float, Stride1D.Dense}}, int, int, int, int, LoadedAudio?, VideoFileEncodeOptions?)"/>).
    /// </summary>
    public Task<ArrayView1D<byte, Stride1D.Dense>> EncodeToDeviceAsync(IReadOnlyList<ArrayView1D<float, Stride1D.Dense>> parts, int width, int height,
        int fpsNum, int fpsDen, LoadedAudio? audio = null, VideoFileEncodeOptions? options = null)
    {
        options ??= new VideoFileEncodeOptions();
        var (count, source) = PartFrames(parts, width, height, fpsNum, fpsDen, options);
        return EncodeCoreAsync(count, false, source, width, height, fpsNum, fpsDen, audio, options);
    }

    /// <summary>
    /// As <see cref="EncodeAsync(IReadOnlyList{float[]}, int, int, int, int, LoadedAudio?, VideoFileEncodeOptions?)"/>
    /// in the browser, for frames held as JS typed arrays (each <c>height * width * FrameChannels</c> floats): every
    /// frame goes JS -> GPU and the file GPU -> JS, never through the .NET heap. The caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(IReadOnlyList<Float32Array> frames, int width, int height, int fpsNum, int fpsDen,
        LoadedAudio? audio = null, VideoFileEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(frames);
        options ??= new VideoFileEncodeOptions();
        long values = CheckArguments(frames.Count, width, height, fpsNum, fpsDen, options);
        if (frames.Any(f => f == null || f.Length != values)) throw new ArgumentException($"Every frame must hold width * height * {options.FrameChannels} = {values} floats.", nameof(frames));
        var file = await EncodeCoreAsync(frames.Count, true, (k, stage) => { DeviceTransfer.Upload(stage, frames[k]); return stage; },
            width, height, fpsNum, fpsDen, audio, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(file, file.Length);
    }

    /// <summary>
    /// <see cref="EncodeToDeviceAsync(ArrayView1D{float, Stride1D.Dense}, int, int, int, int, int, LoadedAudio?, VideoFileEncodeOptions?)"/>
    /// with the file as a JS Uint8Array of exactly its length (browser accelerators; the bytes never enter the .NET
    /// heap). The caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeToUint8ArrayAsync(ArrayView1D<float, Stride1D.Dense> frames, int frameCount, int width, int height,
        int fpsNum, int fpsDen, LoadedAudio? audio = null, VideoFileEncodeOptions? options = null)
    {
        var file = await EncodeToDeviceAsync(frames, frameCount, width, height, fpsNum, fpsDen, audio, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(file, file.Length);
    }

    /// <summary>
    /// <see cref="EncodeToDeviceAsync(IReadOnlyList{ArrayView1D{float, Stride1D.Dense}}, int, int, int, int, LoadedAudio?, VideoFileEncodeOptions?)"/>
    /// with the file as a JS Uint8Array of exactly its length (browser accelerators; the bytes never enter the .NET
    /// heap). The caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeToUint8ArrayAsync(IReadOnlyList<ArrayView1D<float, Stride1D.Dense>> parts, int width, int height,
        int fpsNum, int fpsDen, LoadedAudio? audio = null, VideoFileEncodeOptions? options = null)
    {
        var file = await EncodeToDeviceAsync(parts, width, height, fpsNum, fpsDen, audio, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(file, file.Length);
    }

    /// <summary>
    /// Tests: the same file built the way the muxers' public byte path builds it, each packet read back whole and
    /// handed to the muxer as bytes (no payloads by reference, no gather kernel). The device path must give it byte
    /// for byte.
    /// </summary>
    internal async Task<byte[]> EncodeWithHostPacketsAsync(IReadOnlyList<float[]> frames, int width, int height, int fpsNum, int fpsDen,
        LoadedAudio? audio = null, VideoFileEncodeOptions? options = null)
    {
        options ??= new VideoFileEncodeOptions();
        var source = HostFrames(frames, width, height, fpsNum, fpsDen, options);
        var layout = await LayoutAsync(frames.Count, true, source, width, height, fpsNum, fpsDen, audio, options, hostPackets: true);
        if (layout.Segments.Any(s => s.External)) throw new InvalidOperationException("Host packets: a payload by reference.");
        return layout.Framing.ToArray();
    }

    // ------------------------------------------------------------------ arguments

    /// <summary>The arguments every overload shares; returns the floats per frame.</summary>
    private static long CheckArguments(int frameCount, int width, int height, int fpsNum, int fpsDen, VideoFileEncodeOptions options)
    {
        if (frameCount <= 0) throw new ArgumentException("No frames.", "frames");
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        if (fpsNum <= 0) throw new ArgumentOutOfRangeException(nameof(fpsNum));
        if (fpsDen <= 0) throw new ArgumentOutOfRangeException(nameof(fpsDen));
        if (options.FrameChannels is not (1 or 3 or 4)) throw new ArgumentOutOfRangeException(nameof(options), "FrameChannels is 1, 3 or 4.");
        return (long)width * height * options.FrameChannels;
    }

    private static FrameSource HostFrames(IReadOnlyList<float[]> frames, int width, int height, int fpsNum, int fpsDen, VideoFileEncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(frames);
        long values = CheckArguments(frames.Count, width, height, fpsNum, fpsDen, options);
        if (frames.Any(f => f == null || f.LongLength != values)) throw new ArgumentException($"Every frame must hold width * height * {options.FrameChannels} = {values} floats.", nameof(frames));
        return (k, stage) => { stage.CopyFromCPU(frames[k]); return stage; };
    }

    private static (int Count, FrameSource Source) PartFrames(IReadOnlyList<ArrayView1D<float, Stride1D.Dense>> parts, int width, int height,
        int fpsNum, int fpsDen, VideoFileEncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(parts);
        long values = CheckArguments(1, width, height, fpsNum, fpsDen, options);
        var firstFrame = new int[parts.Count + 1];   // part p holds frames [firstFrame[p], firstFrame[p + 1])
        for (int p = 0; p < parts.Count; p++)
        {
            if (parts[p].Length % values != 0)
                throw new ArgumentException($"part {p}: {parts[p].Length} floats is not whole frames of width * height * {options.FrameChannels} = {values}.", nameof(parts));
            firstFrame[p + 1] = checked(firstFrame[p] + (int)(parts[p].Length / values));
        }
        int count = firstFrame[^1];
        if (count == 0) throw new ArgumentException("No frames.", nameof(parts));
        return (count, (k, _) =>
        {
            int p = System.Array.BinarySearch(firstFrame, k);
            p = p >= 0 ? p : ~p - 1;
            while (firstFrame[p + 1] == k) p++;   // skip empty parts
            return parts[p].SubView((k - firstFrame[p]) * values, values);
        });
    }

    // ------------------------------------------------------------------ the encode

    private Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.TogetherAsync(_acc,   // started together: the browser builds their pipelines side by side
                async () => _toRgba = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<byte>, int>(ToRgbaKernel),
                async () => _copy = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int>(CopyKernel),
                async () => _gather = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int>(GatherKernel));
        return _kernelsLoad;
    }

    /// <summary>The one encode behind every overload: the file on the accelerator.</summary>
    private async Task<ArrayView1D<byte, Stride1D.Dense>> EncodeCoreAsync(int frameCount, bool staged, FrameSource frame,
        int width, int height, int fpsNum, int fpsDen, LoadedAudio? audio, VideoFileEncodeOptions options)
    {
        var layout = await LayoutAsync(frameCount, staged, frame, width, height, fpsNum, fpsDen, audio, options, hostPackets: false);
        return await AssembleAsync(layout);
    }

    private static Task<byte[]> DownloadAsync(ArrayView1D<byte, Stride1D.Dense> file) => DeviceTransfer.DownloadAsync(file, file.Length);

    /// <summary>A packet for the muxer: <see cref="Prefix"/> on the host, then <see cref="Length"/> bytes at <see cref="Source"/> in the payload store.</summary>
    /// <remarks><see cref="Show"/> false: a hidden frame, which takes no time of its own.</remarks>
    private readonly record struct Packet(byte[] Prefix, long Source, int Length, bool Key, bool Show = true);

    /// <summary>What is added to the quantizer index of the hidden frames of <see cref="VideoFileEncodeOptions.AltRefInterval"/>.</summary>
    internal int AltRefQuantizerOffset;
    /// <summary>
    /// A hidden frame (AV1: the farthest of a group) is coded from its picture averaged with this many before and after it (0: from the picture as it is), as libvpx's and libaom's filters do. By
    /// AV1's filter (Av1InterFrameEncoderGpu.SmoothAsync) for every codec, for as long as this is measured. The picture itself is coded again when its time comes in VP8 and VP9; AV1 shows this one.
    /// </summary>
    internal int HiddenSmoothingReach;
    /// <summary>A key frame is coded from its picture averaged with this many after it: noise it does not have, no frame after it has to correct. 0: from the picture as it is.</summary>
    internal int KeySmoothingReach;
    /// <summary>With <see cref="HiddenSmoothingReach"/> and <see cref="KeySmoothingReach"/>: <see cref="Av1InterFrameEncoderGpu.SmoothingWidth"/>.</summary>
    internal double HiddenSmoothingWidth = 1, KeySmoothingWidth = 1;
    /// <summary>
    /// AV1 files without a bitrate: each frame's quantizer, and each superblock's, by what so many pictures to come repeat of it (<see cref="VideoDependencyGpu"/>); 0: one ratio for key frames, one
    /// for each level of hidden frames. Not with frames of other sizes, intra-only or switch frames, temporal layers or quantizers of the caller's own.
    /// </summary>
    internal int Av1LookAhead;
    /// <summary>With <see cref="Av1LookAhead"/>: <see cref="VideoDependencyGpu.Strength"/> and <see cref="VideoDependencyGpu.Reach"/>.</summary>
    internal double Av1LookAheadStrength = 1, Av1LookAheadReach = 1;
    /// <summary>
    /// AV1: the quantizer steps of the hidden frames of each level (<see cref="VideoFileEncodeOptions.AltRefLevels"/>), the farthest first, and of the frames between them, against those of
    /// frames without any ahead.
    /// </summary>
    internal double[] Av1AheadSteps = { 1, 1, 1, 1, 1 };
    internal double Av1BetweenSteps = 1;
    /// <summary>Tests: the last word on the AV1 encoder's options, before a file's first frame.</summary>
    internal Action<Av1InterFrameEncoderGpu>? Av1Setup;
    /// <summary>Tests: the pictures of the last AV1 file (its last pass) that were coded ahead, in coding order.</summary>
    internal readonly List<int> LastFramesAhead = new();

    /// <summary>Tests: the last file's video packets in coding order: their bytes, and whether they are shown; how many frames were coded again to fit the player's buffer.</summary>
    internal (int Bytes, bool Show)[] LastVideoPackets = System.Array.Empty<(int, bool)>();
    internal int LastFramesAgain;
    /// <summary>Tests: the frames of every pass over the last file's video that had a bitrate, the last pass at the end.</summary>
    internal readonly List<IReadOnlyList<CodedFrame>> LastVideoPasses = new();

    /// <summary><see cref="VideoFileEncodeOptions.VideoTwoPass"/>: how far the file's bytes may be from the bitrate's, and how many passes may follow the second for that.</summary>
    private const double LargestMiss = 0.05;
    private const int MorePasses = 2;

    /// <summary>Encode the video and audio and lay the file out (framing on the host, payloads by reference).</summary>
    private async Task<DeviceFileLayout> LayoutAsync(int frameCount, bool staged, FrameSource frame,
        int width, int height, int fpsNum, int fpsDen, LoadedAudio? audio, VideoFileEncodeOptions options, bool hostPackets)
    {
        var codec = options.Codec;
        if (codec is not (VideoCodec.Vp8 or VideoCodec.Vp9 or VideoCodec.Av1)) throw new NotSupportedException($"{codec}: VP8, VP9 or AV1.");
        bool av1 = codec == VideoCodec.Av1;
        int q = options.QIndex ?? (av1 ? 32 : 30);
        if (codec == VideoCodec.Vp8 && (q < 0 || q > 127)) throw new ArgumentOutOfRangeException(nameof(options), "VP8 quantizer indices are 0 .. 127.");
        if (codec == VideoCodec.Vp9 && (q < 0 || q > 255)) throw new ArgumentOutOfRangeException(nameof(options), "VP9 quantizer indices are 0 (lossless) .. 255.");
        if (av1 && (q < 0 || q > 255)) throw new ArgumentOutOfRangeException(nameof(options), "AV1 quantizer indices are 0 (lossless) .. 255.");
        if (codec != VideoCodec.Vp8 && q == 0 && options.VideoBitrate != null)
            throw new ArgumentException("QIndex 0 is lossless, and the size follows from the pictures: no VideoBitrate with it.", nameof(options));
        int keyInterval = options.KeyFrameInterval ?? 128;
        if (keyInterval < 1) throw new ArgumentOutOfRangeException(nameof(options), "KeyFrameInterval must be at least 1.");
        if (options.VideoBitrate is < 1) throw new ArgumentOutOfRangeException(nameof(options), "VideoBitrate must be positive.");
        if (options.VideoBitrate != null && options.Vp8Segments is { Absolute: true })
            throw new NotSupportedException("VideoBitrate changes the frames' quantizer: segments with absolute quantizers (Vp8Segments.Absolute) do not follow it.");
        if (options.VideoBufferSeconds is { } buffer && (options.VideoBitrate == null || !(buffer > 0) || double.IsInfinity(buffer)))
            throw new ArgumentOutOfRangeException(nameof(options), "VideoBufferSeconds is a positive number of seconds of VideoBitrate, which it needs.");
        if (options.VideoTwoPass && options.VideoBitrate == null) throw new ArgumentException("VideoTwoPass divides the bytes of VideoBitrate, which it needs.", nameof(options));
        if (options.DisplaySize is { } show && (show.Width is < 1 or > 65535 || show.Height is < 1 or > 65535))
            throw new ArgumentOutOfRangeException(nameof(options), "A display size is 1 .. 65535 each way.");
        if (av1)
        {
            if (options.Av1BitDepth is not (8 or 10 or 12)) throw new ArgumentOutOfRangeException(nameof(options), "AV1 samples have 8, 10 or 12 bits.");
            options.Av1Colors?.Check(nameof(options));
            if (options.Av1Chroma is not (ChromaSampling.Yuv420 or ChromaSampling.Yuv422 or ChromaSampling.Yuv444)) throw new ArgumentOutOfRangeException(nameof(options), "Av1Chroma is 4:2:0, 4:2:2 or 4:4:4.");
            if (options.Av1Monochrome && options.Av1Chroma != ChromaSampling.Yuv420) throw new ArgumentException("A film without colour (Av1Monochrome) has no colour samples: leave Av1Chroma as it is.", nameof(options));
            if (options.Av1Colors is { Matrix: 0 } && options.Av1Chroma != ChromaSampling.Yuv444)
                throw new ArgumentException("AV1 has R, G and B (matrix 0) as 4:4:4 only: set Av1Chroma to Yuv444.", nameof(options));
            GrainOf(options, width, height, lossless: q == 0);   // (throws where the options do not go together)
            options.Av1Filter?.Check();
            options.Av1QuantizerDeltas.Check();
            options.Av1QuantizerMatrices?.Check();
            options.Av1Segments?.Check();
            if (options.Av1TileSize is < 1 or > 64) throw new ArgumentOutOfRangeException(nameof(options), "Av1TileSize is 1 .. 64 superblocks.");
            if (options.Av1SuperResolution is not 0 and (<= Av1SuperResolutionGpu.Eighths or > Av1SuperResolutionGpu.Most)) throw new ArgumentOutOfRangeException(nameof(options), "Av1SuperResolution is 0 (the whole width) or 9 to 16.");
            int codedWidth = Av1SuperResolutionGpu.CodedWidth(width, options.Av1SuperResolution);
            if (options.Av1SuperResolution != 0 & codedWidth < 16) throw new ArgumentOutOfRangeException(nameof(options), "Av1SuperResolution leaves 16 pixels of the width at least.");
            if (options.Av1SuperResolution != 0 & q == 0) throw new NotSupportedException("Lossless films (QIndex 0) are coded in their whole width: not with Av1SuperResolution.");
            CheckSegmentMap(options.Av1Segments?.Map, codedWidth, height, frameCount);
            options.Av1Superblocks?.Check();
            if (options.Av1IntraOnlyInterval < 1 | options.Av1SwitchFrameInterval < 1) throw new ArgumentOutOfRangeException(nameof(options), "Av1IntraOnlyInterval and Av1SwitchFrameInterval are 1 frame and more.");
            CheckSuperblocks(options.Av1Superblocks, codedWidth, height, frameCount);
            Av1GrainEstimatorGpu.Check(options.Av1DenoiseLevel, nameof(VideoFileEncodeOptions.Av1DenoiseLevel), options.Av1FilmGrainIso != null || options.Av1FilmGrain != null, lossless: q == 0);
        }
        if (codec == VideoCodec.Vp8) CheckVp8Options(options, width, height, frameCount);
        if (codec == VideoCodec.Vp9)
        {
            options.Vp9Filter?.Check();
            options.Vp9QuantizerDeltas.Check();
            options.Vp9Segments?.Check();
            CheckVp9Format(options);
            CheckSegmentMap(options.Vp9Segments?.Map, width, height, frameCount);
            if (options.VideoBitrate != null && options.Vp9Segments is { Absolute: true })
                throw new NotSupportedException("VideoBitrate changes the frames' quantizer: segments with absolute quantizers (Vp9Segments.Absolute) do not follow it.");
        }
        if (options.AltRefLevels is < 1 or > 5) throw new ArgumentOutOfRangeException(nameof(options), "AltRefLevels is 1 to 5.");
        if (options.AltRefLevels != 1 & !av1) throw new NotSupportedException("Several hidden frames at once (AltRefLevels) are for AV1 only.");
        if (options.Av1TemporalLayers is < 1 or > Av1InterFrameEncoderGpu.MostTemporalLayers) throw new ArgumentOutOfRangeException(nameof(options), $"Av1TemporalLayers is 1 to {Av1InterFrameEncoderGpu.MostTemporalLayers}.");
        if (options.Resize != null)
        {
            if (codec == VideoCodec.Vp8) throw new NotSupportedException("VP8 frames are predicted from frames of their own size only: Resize is for VP9 and AV1.");
            if (av1 & options.AltRefInterval != null) throw new NotSupportedException("AV1 frames of several sizes (Resize) are not coded while hidden frames (AltRefInterval) wait to be shown.");
            if (q == 0) throw new NotSupportedException("A smaller picture is no lossless one (QIndex 0): not with Resize.");
            if (av1 ? options.Av1Segments?.Map != null || options.Av1Superblocks is { } blocks && (blocks.Quantizer != null || blocks.FilterLevel != null) : options.Vp9Segments?.Map != null)
                throw new NotSupportedException("A map (Vp9Segments, Av1Segments, Av1Superblocks) is for one size of the frames: not with Resize.");
        }
        if (options.Av1TemporalLayers > 1 && av1 & options.AltRefInterval != null) throw new NotSupportedException("Hidden frames (AltRefInterval) are predicted from in both directions: not with Av1TemporalLayers.");
        if (options.AltRefInterval is { } interval)
        {
            if (interval < 2) throw new ArgumentOutOfRangeException(nameof(options), "AltRefInterval is at least 2 frames.");
            if (codec == VideoCodec.Vp8 && options.Container == VideoContainer.Mp4)
                throw new NotSupportedException("VP8 hidden frames (AltRefInterval) need WebM or MKV: MP4 has no place for a frame without a duration.");
        }

        bool hasSound = audio != null && audio.Samples.Length > 0;
        if (hasSound) SoundTrackEncoder.Check(options, audio!);

        // video packets (key frames keyInterval apart, inter frames between)
        Task<List<Packet>> VideoAsync(VideoRateControl? rate, bool measure) => EncodeVideoAsync(frameCount, staged, frame, width, height, fpsNum, fpsDen, codec, q, keyInterval,
            options.Av1LevelLimit ?? Av1Level.MaximumParameters, options.FrameChannels, hostPackets, options, rate, measure);
        VideoRateControl? rate = null;
        Func<IReadOnlyList<CodedFrame>, double, VideoTwoPassRateControl>? planFrom = null;   // two passes: the next one's plan, from the last one's frames
        LastVideoPasses.Clear();
        if (options.VideoBitrate is { } bitrate)
        {
            double fps = (double)fpsNum / fpsDen;
            // a guess of what a first frame takes starts from them: as many as a 4:2:0 picture of that many samples has
            long pixels = (long)width * height * PlaneFormat.Of(codec, options).Chroma.MacroblockSamples() / ChromaSampling.Yuv420.MacroblockSamples();
            var steps = QuantizerSteps(codec, PlaneFormat.Of(codec, options).BitDepth);
            int finest = options.QIndex ?? (codec == VideoCodec.Vp8 ? 0 : 1);
            double keyFiner = RateKeyStepRatio ?? KeyFiner(codec, Math.Min(keyInterval, frameCount), bitrate: true);
            if (options.VideoTwoPass)
            {
                // what each frame needs, at quantizers near the final ones: one pass for the average alone, its frames thrown away
                var first = new VideoRateControl(bitrate, fps, frameCount, keyInterval, pixels, steps, finest, keyFiner: keyFiner);
                await VideoAsync(first, measure: true);
                LastVideoPasses.Add(first.Log);
                planFrom = (log, exponent) => new VideoTwoPassRateControl(bitrate, fps, frameCount, keyInterval, pixels, steps, finest, options.VideoBufferSeconds, log, exponent, keyFiner);
                rate = planFrom(first.Log, VideoRateControl.UsualExponent);
            }
            else rate = new VideoRateControl(bitrate, fps, frameCount, keyInterval, pixels, steps, finest, options.VideoBufferSeconds, keyFiner: keyFiner);
        }
        var packets = await VideoAsync(rate, measure: false);
        if (rate != null) LastVideoPasses.Add(rate.Log);
        for (int more = 0; more < MorePasses && rate is VideoTwoPassRateControl last && Math.Abs(last.Miss) > LargestMiss; more++)
        {
            rate = planFrom!(last.Log, last.MeasuredExponent());
            packets = await VideoAsync(rate, measure: false);   // from the first frame, over the packets before
            LastVideoPasses.Add(rate.Log);
        }
        // audio packets
        var sound = hasSound ? await SoundTrackEncoder.EncodeAsync(_acc, audio!, options) : null;

        var layout = new DeviceFileLayout();
        var format = PlaneFormat.Of(codec, options);
        if (options.Container == VideoContainer.Mp4) WriteMp4(layout, packets, width, height, fpsNum, fpsDen, codec, sound, (int)options.Vp8Version, format, options.DisplaySize == (width, height) ? null : options.DisplaySize);
        else WriteWebM(layout, packets, width, height, fpsNum, fpsDen, codec, sound, options.Container == VideoContainer.Mkv ? "matroska" : "webm", format, options.DisplaySize == (width, height) ? null : options.DisplaySize);
        return layout;
    }

    /// <summary>
    /// The AV1 encoder with the tools files have: those that save bytes at the same quality on real video (Bench_Av1InterFrameEncoder_RateDistortionAgainstLibaom). Shapes and vectors by their real
    /// prices, blocks of 16x8 and 8x16 and trimmed levels came on 2026-12-25: 16.5, 13.6 and 12.9 % fewer bytes for foreman, news and mobile (17 frames), which are 39.8, 19.0 and 29.5 % more than
    /// libaom's after it (67.6, 38.0 and 48.1 % before). The same day smaller transforms, a second reference, transform types, vectors of earlier frames and the intra blocks' types and rectangles:
    /// 30.2 and 12.9 % more than libaom's for foreman and news. A filter for each direction is 0.2 % of it. Key frames whose levels are trimmed by their price, too (IntraTrim): 6.5, 5.4, 6.8 and 6.9 %
    /// fewer bytes at the same quality for the first pictures of foreman, mobile, news and Big Buck Bunny, which are 16.3, 5.6, 11.5 and 10.1 % more than libaom's. With them, block tools
    /// chosen by their real prices (ToolPrices) and key frames at half the step, foreman, news, mobile and Big Buck Bunny are 20.3, 5.1, 9.5 and 12.1 % larger than libaom's (17 frames, no frames ahead;
    /// 67.6, 38.0, 48.1 and 30.5 % in 1.1.21): 28.2, 23.8, 26.1 and 14.1 % fewer bytes at the same quality.
    /// Vectors chosen once more behind those tools (VectorsAgain): 18.8, 5.2, 9.6 and 11.5 % larger than libaom's. With frames ahead both vectors of a block of two references by their price (PairVectors).
    /// Key frames by themselves, at the quantizers they have in films: modes and levels by the real price of every symbol, blocks of 32x32 (LargeIntraBlocks) and transforms smaller than their intra
    /// block (IntraDepths) are 4.7, 5.8, 1.5 and about 3.7 % more than libaom's for foreman, news, mobile and Big Buck Bunny (14.8, 10.1 and 10.0 % before for foreman, news and Big Buck Bunny).
    /// </summary>
    internal static Av1InterFrameEncoderGpu NewAv1Encoder(Accelerator accelerator) => new(accelerator)
    {
        Cdef = true, FilterIntra = true, IntraEdgeFilter = true, Restoration = true, AdaptProbabilities = true, Palette = true, IntraPrices = true,
        SmallBlocks = true, LargeBlocks = true, LargeTransforms = true, Intra4x4 = true, RectangularBlocks = true, ShapePrices = true, VectorPrices = true, InterTrim = true,
        SplitTransforms = true, OlderReference = true, TransformTypes = true, EarlierVectors = true, IntraTypes = true, IntraRectangles = true, DualFilters = true, ToolPrices = true,
        VectorsAgain = true, PairVectors = true, LargeIntraBlocks = true, IntraDepths = true,
        InterDeadZone = Av1ForwardQuantizerGpu.DeadZone(80, 48), DropLambdaDivisor = 10, IntraTrim = true, IntraLambdaDivisor = Av1IntraLambdaDivisor, HighPrecisionVectors = true, InterpolationFilters = true,
    };

    /// <summary>
    /// The side of an AV1 file's tiles, in 64x64 superblocks. Prediction, contexts and probabilities start over at a tile's edge, and one thread codes a tile's
    /// symbols: larger is smaller files and slower coding. Two real clips of 320x240 and 352x288, against libaom's bytes at the same luma PSNR: 1 +68.3 and +37.6 %,
    /// 2 +62.6 and +29.4 %, 4 +59.6 and +24.4 %, one tile +58.1 and +22.8 %.
    /// </summary>
    internal const int Av1TileSuperblocks = 4;

    /// <summary>The AC quantizer step of each quantizer index, in steps of an 8-bit sample.</summary>
    private static double[] QuantizerSteps(VideoCodec codec, int bitDepth) => codec == VideoCodec.Vp8 ? System.Array.ConvertAll(Vp8Quantizer.AcQLookup, s => (double)s)
        : Enumerable.Range(0, 256).Select(q => (double)(codec == VideoCodec.Av1 ? Av1DequantTables.AcQuantQtx(q, 0, bitDepth) : Vp9Dequantizer.AcQuant(q, 0, bitDepth)) / (1 << (bitDepth - 8))).ToArray();

    /// <summary>
    /// Without a bitrate: how many times finer a key frame's quantizer step is than that of the frames predicted from it. 1: the same quantizer index for every
    /// frame, as <see cref="VideoFileEncodeOptions.QIndex"/> says. Null: as the codec has it (<see cref="KeyFiner"/>).
    /// </summary>
    internal double? KeyStepRatio;

    /// <summary>
    /// How many times finer the step of a key frame is by itself: for VP8 and VP9 with a bitrate <see cref="VideoRateControl.UsualKeyFiner"/>. What a key frame shows
    /// better, every frame predicted from it shows better too, and skips more of its blocks. AV1: half the step took 2.9 and 6.0 % off foreman's and news' bytes at the same quality (17 frames,
    /// 2026-12-25), a third of it is 3.5 and 4.1 % worse than half (30 frames: 2.1 and 2.9 %). VP9: half the step 7.6 and 8.6 % (30 frames), with golden frames of a finer step too no more. VP8: half the step
    /// 8.4 and 18.5 % (30 frames), with finer golden frames less. With few frames between the key frames there is less to win.
    /// </summary>
    private static double KeyFiner(VideoCodec codec, int keyInterval, bool bitrate)
        => codec != VideoCodec.Av1 && bitrate ? VideoRateControl.UsualKeyFiner : 1 + (FilmKeyFiner - 1) * Math.Min(1, (keyInterval - 1) / 16.0);

    /// <summary>AV1: <see cref="Av1InterFrameEncoderGpu.IntraLambdaDivisor"/> where the intra blocks' levels are trimmed by their price.</summary>
    internal const int Av1IntraLambdaDivisor = 16;

    /// <summary>How many times finer a key frame's step is than that of the 16 frames or more that follow it.</summary>
    private const double FilmKeyFiner = 2;

    /// <summary>AV1: the quantizer index of the first of <paramref name="frames"/> frames, where the others have <paramref name="index"/>.</summary>
    internal static int Av1KeyIndex(int index, int frames, int bitDepth)
        => Av1FramesAhead.AtRatio(QuantizerSteps(VideoCodec.Av1, bitDepth), index, 1 / KeyFiner(VideoCodec.Av1, frames, bitrate: false));

    /// <summary>AV1: about how long a key frame of <paramref name="bytes"/> at the quantizer <paramref name="keyIndex"/> would be at <paramref name="index"/>.</summary>
    internal static double Av1KeyBytesAt(int bytes, int keyIndex, int index, int bitDepth)
    {
        if (index == keyIndex) return bytes;
        var steps = QuantizerSteps(VideoCodec.Av1, bitDepth);
        return VideoRateControl.KeyBytesAt(bytes, steps[keyIndex], steps[index]);
    }

    /// <summary>
    /// VP8 and VP9: how many times finer the quantizer step of an inter frame is that becomes the golden frame, which the frames after it are predicted from, too. 1: as any other.
    /// libvpx's VP9 encoder takes 2 (and 4 for key frames) at every crf.
    /// </summary>
    internal double GoldenStepRatio = 1;

    /// <summary>With a bitrate: <see cref="KeyStepRatio"/>.</summary>
    internal double? RateKeyStepRatio;

    /// <summary>A later picture's hidden frame: alt-ref for the frames up to it, nothing else.</summary>
    private static readonly Vp8FrameOptions HiddenAltRef = new() { Show = false, RefreshLast = false, RefreshAltRef = true };
    /// <inheritdoc cref="HiddenAltRef"/>
    private static readonly Vp9FrameOptions HiddenVp9AltRef = new() { Show = false, RefreshLast = false, RefreshAltRef = true };

    /// <summary>The macroblocks of a VP8 picture, the 16x16 positions of a VP9 one: a segment map has a byte for each.</summary>
    private static int Vp8Macroblocks(int width, int height) => ((width + 15) >> 4) * ((height + 15) >> 4);

    private static void CheckVp8Options(VideoFileEncodeOptions options, int width, int height, int frameCount)
    {
        if (options.Vp8TokenPartitions is not (null or 1 or 2 or 4 or 8)) throw new ArgumentOutOfRangeException(nameof(options), "VP8 frames have 1, 2, 4 or 8 token partitions.");
        options.Vp8Segments?.Check();
        options.Vp8Filter?.Check();
        Vp8InterFrameEncoderGpu.CheckVersion(options.Vp8Version);
        options.Vp8QuantizerDeltas.Check();
        CheckSegmentMap(options.Vp8Segments?.Map, width, height, frameCount);
    }

    private static void CheckVp9Format(VideoFileEncodeOptions options)
    {
        if (options.Vp9Chroma is < ChromaSampling.Yuv420 or > ChromaSampling.Yuv444) throw new ArgumentOutOfRangeException(nameof(options), "Vp9Chroma is 4:2:0, 4:2:2, 4:4:0 or 4:4:4.");
        if (options.Vp9BitDepth is not (8 or 10 or 12)) throw new ArgumentOutOfRangeException(nameof(options), "VP9 samples have 8, 10 or 12 bits.");
        if (options.Vp9ColorSpace is not (>= Vp9ColorSpace.Bt601 and <= Vp9ColorSpace.Bt2020 or Vp9ColorSpace.Srgb))
            throw new ArgumentOutOfRangeException(nameof(options), "Vp9ColorSpace is one the frames can be converted to: Bt601, Bt709, Smpte170, Smpte240, Bt2020 or Srgb.");
        if (options.Vp9ColorSpace == Vp9ColorSpace.Srgb && options.Vp9Chroma != ChromaSampling.Yuv444)
            throw new ArgumentException("VP9 has R, G and B (Vp9ColorSpace Srgb) as 4:4:4 only: set Vp9Chroma to Yuv444.", nameof(options));
        if (options.Vp9Chroma == ChromaSampling.Yuv440 && options.Container == VideoContainer.Mp4)
            throw new NotSupportedException("MP4 has no code for VP9 with 4:4:0 chroma: use WebM or MKV.");
    }

    /// <summary>What the planes of a file's pictures are, and what it says of them. H.273's codes: 2 is unspecified.</summary>
    private readonly record struct PlaneFormat(ChromaSampling Chroma, int BitDepth, int Primaries, int Transfer, int Matrix, bool FullRange)
    {
        /// <summary>The planes <see cref="WebPRgbaToYuvGpu"/> makes, and what files without the format options had: the containers name no colours, the frames name BT.601.</summary>
        public static readonly PlaneFormat Usual = new(ChromaSampling.Yuv420, 8, 2, 2, 2, false);

        public static PlaneFormat Of(VideoCodec codec, VideoFileEncodeOptions options)
        {
            if (codec == VideoCodec.Vp8) return Usual;
            if (codec == VideoCodec.Av1)
            {
                var (p, t, m) = options.Av1Colors ?? new(2, 2, 2);
                return new(options.Av1Chroma, options.Av1BitDepth, p, t, m, m == 0);
            }
            var (primaries, transfer, matrix) = options.Vp9ColorSpace switch
            {
                Vp9ColorSpace.Bt709 => (1, 1, 1),
                Vp9ColorSpace.Smpte170 => (6, 6, 6),
                Vp9ColorSpace.Smpte240 => (7, 7, 7),
                Vp9ColorSpace.Bt2020 => (9, 2, 9),   // standard or high dynamic range: only the frames' maker knows
                Vp9ColorSpace.Srgb => (1, 13, 0),
                _ => (2, 2, 2),
            };
            return new(options.Vp9Chroma, options.Vp9BitDepth, primaries, transfer, matrix, options.Vp9ColorSpace == Vp9ColorSpace.Srgb);
        }

        /// <summary>VP9's profile.</summary>
        public int Profile => (Chroma == ChromaSampling.Yuv420 ? 0 : 1) + (BitDepth > 8 ? 2 : 0);
        /// <summary>The matrix the planes are made with.</summary>
        public int PlaneMatrix => Matrix == 2 ? 6 : Matrix;
        /// <summary>The containers' code for the chroma format, none for 4:4:0 (VP Codec ISO Media File Format Binding; the WebM guidelines have the same).</summary>
        public int? ChromaCode => Chroma switch { ChromaSampling.Yuv420 => 1, ChromaSampling.Yuv422 => 2, ChromaSampling.Yuv444 => 3, _ => null };

        /// <summary>WebM's CodecPrivate for VP9: profile, level, bit depth and chroma format, each as its number, a length of 1 and its value. Files with the usual format have none, as ffmpeg's.</summary>
        public byte[]? CodecPrivate(int width, int height, double framesPerSecond)
        {
            if (Profile == 0) return null;
            var features = new List<byte> { 1, 1, (byte)Profile, 2, 1, (byte)Mp4Writer.Vp9Level(width, height, framesPerSecond), 3, 1, (byte)BitDepth };
            if (ChromaCode is { } code) features.AddRange(new byte[] { 4, 1, (byte)code });
            return features.ToArray();
        }

        /// <summary>WebM's Colour element; null where nothing is known.</summary>
        public WebMColour? Colour => Matrix == 2 ? null
            : new() { MatrixCoefficients = Matrix, Range = FullRange ? 2 : 1, TransferCharacteristics = Transfer == 2 ? null : Transfer, Primaries = Primaries };
    }

    private static void CheckSegmentMap(ArrayView1D<byte, Stride1D.Dense>? segments, int width, int height, int frameCount)
    {
        long mbs = Vp8Macroblocks(width, height);
        if (segments is { } map && map.Length != mbs && map.Length != mbs * frameCount)
            throw new ArgumentException($"The segment map has {map.Length} bytes; a {width}x{height} picture has {mbs} macroblocks: one map, or one for each of the {frameCount} frames.", "options");
    }

    /// <summary>The superblocks' values are one picture's, or those of each frame, and in both lists the same.</summary>
    private static void CheckSuperblocks(Av1SuperblockOptions? superblocks, int width, int height, int frameCount)
    {
        if (superblocks == null) return;
        long count = Av1SuperblockOptions.Count(width, height), frames = EachFrame(superblocks, width, height) ? frameCount : 1;
        if (superblocks.Quantizer is { } q && q.Length != count * frames || superblocks.FilterLevel is { } f && f.Length != count * frames * (superblocks.FilterLevelsApart ? 4 : 1))
            throw new ArgumentException($"A {width}x{height} picture has {count} superblocks: Av1Superblocks has a quantizer and a filter level (or four) for each, of one picture, or of each of the {frameCount} frames.", "options");
    }

    private static bool EachFrame(Av1SuperblockOptions? superblocks, int width, int height) => superblocks != null
        && Math.Max(superblocks.Quantizer?.Length ?? 0, (superblocks.FilterLevel?.Length ?? 0) / (superblocks.FilterLevelsApart ? 4 : 1)) > Av1SuperblockOptions.Count(width, height);

    /// <summary>The film grain table of an AV1 film's options (null: none).</summary>
    private static Av1FilmGrainTable? GrainOf(VideoFileEncodeOptions options, int width, int height, bool lossless)
    {
        var format = PlaneFormat.Of(VideoCodec.Av1, options);
        return Av1FilmGrainTable.Of(options.Av1FilmGrainIso, options.Av1FilmGrain, nameof(VideoFileEncodeOptions.Av1FilmGrainIso), nameof(VideoFileEncodeOptions.Av1FilmGrain), lossless,
            width, height, format.Transfer, format.FullRange, format.Matrix == 0, options.Av1Monochrome, format.Chroma);
    }

    /// <summary>The video's frames, coded in order.</summary>
    /// <param name="rate">Chooses each frame's quantizer; null: <paramref name="q"/> for all.</param>
    /// <param name="measure">The first of two passes: no packets, only <paramref name="rate"/>'s log.</param>
    private async Task<List<Packet>> EncodeVideoAsync(int frameCount, bool staged, FrameSource frame, int width, int height,
        int fpsNum, int fpsDen, VideoCodec codec, int q, int keyInterval, int av1LevelLimit, int channels, bool hostPackets,
        VideoFileEncodeOptions vp8Options, VideoRateControl? rate, bool measure)
    {
        bool av1 = codec == VideoCodec.Av1, vp8 = codec == VideoCodec.Vp8;
        var format = PlaneFormat.Of(codec, vp8Options);
        bool usual = format == PlaneFormat.Usual;
        await EnsureKernelsAsync();
        await (usual ? _toYuv.EnsureKernelsAsync() : _toPlanes.EnsureKernelsAsync());
        int pixels = width * height;
        var (luma, chroma) = RgbToYuvGpu.PlaneBytes(width, height, format.Chroma, format.BitDepth);
        int max = av1 ? Av1KeyframeEncoderGpu.MaxEncodedSize(width, height, format.Chroma)
            : vp8 ? Vp8InterFrameEncoderGpu.GetMaxEncodedSize(width, height) : Vp9EncoderGpu.GetMaxEncodedSize(width, height, format.Chroma, format.BitDepth);
        Av1TileLayout av1Tiles = default;
        int codedWidth = av1 ? Av1SuperResolutionGpu.CodedWidth(width, vp8Options.Av1SuperResolution) : width;
        var resize = vp8Options.Resize;
        Av1TileLayout TilesOf(int codedWidth, int codedHeight)
            => Av1Level.TileLayout(codedWidth, codedHeight, vp8Options.Av1TileSize ?? Av1TileSuperblocks, Av1TileLayout.HardwareDecoderMaxTiles, fpsNum, fpsDen, av1LevelLimit);
        var grain = av1 ? GrainOf(vp8Options, width, height, lossless: false) : null;
        // AV1: takes the noise out of the pictures and finds the grain that looks like it
        using var denoiser = av1 && vp8Options.Av1DenoiseLevel != null ? new Av1GrainEstimatorGpu(_acc, width, height, format.Chroma, format.BitDepth, vp8Options.Av1Monochrome, format.FullRange) : null;
        if (av1)
        {
            // the level each frame signals depends on the rate it is shown at and on the tile grid (at most
            // Av1TileLayout.HardwareDecoderMaxTiles tiles). Key frames too come from the inter encoder: every
            // intra mode by rate-distortion, fewer bytes at a lower error than Av1KeyframeEncoderGpu's DC prediction
            av1Tiles = TilesOf(codedWidth, height);
            _av1Inter ??= NewAv1Encoder(_acc);
            _av1Inter.Restart();
            _av1Inter.Filter = vp8Options.Av1Filter;
            _av1Inter.QuantizerDeltas = vp8Options.Av1QuantizerDeltas;
            _av1Inter.Matrices = vp8Options.Av1QuantizerMatrices;
            _av1Inter.Segments = vp8Options.Av1Segments;
            _av1Inter.SegmentMapStart = 0;
            _av1Inter.Superblocks = vp8Options.Av1Superblocks;
            _av1Inter.SuperblockStart = 0;
            _av1Inter.ErrorResilient = vp8Options.Av1ErrorResilient;
            _av1Inter.FrameParallel = vp8Options.Av1FrameParallel;
            _av1Inter.RenderSize = vp8Options.DisplaySize ?? (resize != null ? (width, height) : null);
            _av1Inter.Resize = 0;
            _av1Inter.SwitchFrame = false;
            _av1Inter.TemporalLayer = 0;
            _av1Inter.FramesAhead = vp8Options.AltRefInterval == null ? 0 : vp8Options.AltRefLevels;
            _av1Inter.CompoundPrediction = vp8Options.AltRefInterval != null;
            _av1Inter.OrderHints = !(vp8Options.AltRefInterval >= Av1OrderHints.Reach);   // they cannot count farther
            _av1Inter.Format = new Av1StreamFormat(TemporalLayers: vp8Options.Av1TemporalLayers, SuperResolution: vp8Options.Av1SuperResolution, Resizes: resize != null, Monochrome: vp8Options.Av1Monochrome, FullRange: format.FullRange, Chroma: format.Chroma, Color: format.Matrix == 2 ? null : (format.Primaries, format.Transfer, format.Matrix), ExtraBits: format.BitDepth - 8,
                FilmGrain: grain != null || denoiser != null);
        }
        if (av1) Av1Setup?.Invoke(_av1Inter!);
        else
        {
            // one file = one sequence: it starts with a key frame
            if (vp8)
            {
                _vp8 ??= new Vp8InterFrameEncoderGpu(_acc);
                _vp8.TokenPartitions = vp8Options.Vp8TokenPartitions ?? 0;
                _vp8.Segments = vp8Options.Vp8Segments;
                _vp8.Version = vp8Options.Vp8Version;
                _vp8.Filter = vp8Options.Vp8Filter;
                _vp8.QuantizerDeltas = vp8Options.Vp8QuantizerDeltas;
                _vp8.KeyFrameHeader = Vp8KeyFrameHeader.For(width, height, vp8Options.DisplaySize);
                _vp8.SegmentMapStart = 0;
                _vp8.Frame = null;
            }
            else _vp9 ??= new Vp9EncoderGpu(_acc);
            if (!vp8)
            {
                _vp9!.Reset();
                _vp9.Chroma = format.Chroma;
                _vp9.BitDepth = format.BitDepth;
                _vp9.ColorSpace = vp8Options.Vp9ColorSpace;
                _vp9.KeyFrameInterval = 0;   // the key frames are chosen here
                _vp9.Filter = vp8Options.Vp9Filter;
                _vp9.QuantizerDeltas = vp8Options.Vp9QuantizerDeltas;
                _vp9.Segments = vp8Options.Vp9Segments;
                _vp9.SegmentMapStart = 0;
                _vp9.ErrorResilient = vp8Options.Vp9ErrorResilient;
                _vp9.FrameParallel = vp8Options.Vp9FrameParallel;
                _vp9.RenderSize = vp8Options.DisplaySize ?? (resize != null ? (width, height) : null);
                _vp9.Resize = 0;
                Vp9Setup?.Invoke(_vp9);
            }
        }
        // separate buffers: WebGPU rejects two read_write bindings of one buffer that share a 4-byte word
        // one frame of floats to upload into: only for sources that are not on the accelerator
        using var stage = staged ? _acc.Allocate1D<float>((long)pixels * channels) : null;
        using var rgba = usual ? _acc.Allocate1D<byte>((long)pixels * 4) : null;
        using var y = _acc.Allocate1D<byte>(luma);
        using var u = _acc.Allocate1D<byte>(chroma);
        using var v = _acc.Allocate1D<byte>(chroma);
        using var alpha = usual ? _acc.Allocate1D<byte>(pixels) : null;
        using var output = _acc.Allocate1D<byte>(max);
        var packets = new List<Packet>(frameCount);
        var sequenceHeaders = new List<byte[]>(av1 ? frameCount : 0);
        // AV1: frames since the last key frame, that key frame's bytes, the longest inter frame
        int sinceKey = 0, keyBytes = 0, longestInter = 0;
        // from one frame's segment map to the next (0: one map for all, or none)
        int mbs = Vp8Macroblocks(codedWidth, height), mapStep = (av1 ? vp8Options.Av1Segments?.Map : vp8 ? vp8Options.Vp8Segments?.Map : vp8Options.Vp9Segments?.Map) is { } map && map.Length > mbs ? mbs : 0;
        // AV1: the superblocks' values are those of each frame (one frame's for all: both views have them)
        bool superblocksEach = av1 && EachFrame(vp8Options.Av1Superblocks, codedWidth, height);
        // with hidden frames: the picture alt-ref holds ahead of time (none: -1), inter frames since golden was refreshed
        int layersFrom = 0;   // AV1: the frames after a key frame that the pattern of temporal layers starts at
        int altInterval = vp8Options.AltRefInterval ?? 0, altAt = -1, sinceGolden = 0;
        // no hidden frame is tried up to this picture: there is a scene cut before it
        int cutBefore = -1;
        // AV1: the pictures that were coded ahead and are not shown yet, the nearest last
        var coming = new List<int>();
        LastFramesAhead.Clear();
        // VP9 and AV1: the last hidden frames are not in a packet yet (they go into the next shown one's): their bytes, at the end of the payloads or in `heldBack`
        bool hiddenWaits = false;
        int waiting = 0;
        byte[]? heldBack = null;
        long used = 0;
        // with a bitrate: the last key frame's quantizer, to compare sizes at one quantizer
        int keyQ = q;
        // without one: the quantizer of the key frames and that of the others
        var steps = QuantizerSteps(codec, format.BitDepth);
        int interQ = q, fixedKeyQ = q;
        double keyFiner = KeyStepRatio ?? KeyFiner(codec, Math.Min(keyInterval, frameCount), bitrate: false);
        while (rate == null && fixedKeyQ > (vp8 ? 0 : 1) && steps[interQ] > steps[fixedKeyQ] * keyFiner) fixedKeyQ--;
        int InterQuantizer() => rate?.Next(key: false) ?? interQ;
        int InterQuantizerOf(bool golden) => Av1FramesAhead.AtRatio(steps, InterQuantizer(), golden ? 1 / GoldenStepRatio : 1);
        bool undo = (altInterval != 0 && !vp8) || (vp8Options.VideoBufferSeconds != null && !measure);   // VP9: a hidden frame behind a scene cut is taken back
        LastFramesAgain = 0;
        if (vp8) _vp8!.KeepUndo = undo;
        else if (!av1) _vp9!.KeepUndo = undo;
        if (!measure) await EnsurePayloadsAsync(Math.Min((long)frameCount * max / 8, 64L << 20), 0);

        // source picture k as Y, U, V
        async Task LoadAsync(int k)
        {
            var source = frame(k, stage != null ? stage.View : default);
            if (usual)
            {
                _toRgba!(pixels, source, rgba!.View, channels);
                _toYuv.Convert(rgba.View, width, height, y.View, u.View, v.View, alpha!.View);
            }
            else _toPlanes.Convert(source, channels, width, height, format.Chroma, format.BitDepth, format.PlaneMatrix, y.View, u.View, v.View);
            if (denoiser != null) await denoiser.CleanAsync(k, y.View, u.View, v.View, vp8Options.Av1DenoiseLevel!.Value);
            MapOf(k);
        }

        // AV1: quantizers by what later pictures need
        int? neededKeyQ = null;
        bool looksAhead = av1 && Av1LookAhead > 0 && rate == null && interQ > 0 && resize == null && vp8Options is { Av1Superblocks: null, Av1Segments: null, Av1SuperResolution: 0, Av1TemporalLayers: <= 1, Av1IntraOnlyInterval: null, Av1SwitchFrameInterval: null };
        if (looksAhead)
        {
            _dependency ??= new VideoDependencyGpu(_acc);
            (_dependency.Strength, _dependency.Reach) = (Av1LookAheadStrength, Av1LookAheadReach);
            await _dependency.StartAsync(width, height, format.BitDepth, Av1LookAhead + 2 * Math.Max(1, altInterval) + 2);
            _av1Inter!.Superblocks = new Av1SuperblockOptions { Quantizer = _dependency.Quantizers };
        }

        // the pictures that the quantizers of those from k on depend on, before the planes get one that is to be coded
        async Task HoldAsync(int k)
        {
            for (int n = k; n <= Math.Min(frameCount - 1, k + Av1LookAhead + altInterval); n++)
                if (!_dependency!.Holds(n))
                {
                    await _acc.SynchronizeAsync();
                    await LoadAsync(n);
                    _dependency.Load(n, y.View);
                }
        }

        // the quantizer of a picture that is coded while k is the next one to be shown; its superblocks' go to the encoder. The frames after it are taken as they come without scene cuts: over one, nothing is repeated anyway
        Task<int> NeededAsync(int picture, int k, bool key)
        {
            var waits = new List<int>(coming);
            var order = new List<(int Picture, int First, int Second)>();
            int Nearest() => waits.Count > 0 ? waits[^1] : -1;
            order.Add((picture, key ? -1 : k - 1, Nearest()));
            int f = k, since = key ? 0 : sinceKey, end = Math.Min(frameCount - 1, k + Av1LookAhead + altInterval);
            if (picture > k) waits.Add(picture);
            else { f++; since++; }
            for (; f <= end && since < keyInterval; f++, since++)
            {
                for (int next; altInterval != 0 && (next = Av1FramesAhead.Next(waits, f, vp8Options.AltRefLevels, Math.Min(Math.Min(f + altInterval, frameCount), f + keyInterval - since) - 1)) >= 0; waits.Add(next))
                    order.Add((next, f - 1, Nearest()));
                if (Nearest() == f) waits.RemoveAt(waits.Count - 1);
                else order.Add((f, f - 1, Nearest()));
            }
            return _dependency!.QuantizersAsync(order.TakeWhile(c => c.Picture <= end).ToList(), interQ, steps);
        }

        // the picture in the planes averaged with those around it, before it is coded at this quantizer
        async Task SmoothAsync(int picture, int at, double wide, IEnumerable<int> around)
        {
            var others = around.Where(n => n >= 0 && n < frameCount).ToList();
            if (others.Count == 0 || at == 0 & !vp8) return;
            int same = at;
            if (!av1)
            {
                // AV1's index of the same step; a step of VP8 is twice as large
                var fine = QuantizerSteps(VideoCodec.Av1, format.BitDepth);
                for (same = 1; same < fine.Length - 1 && fine[same] < steps[at] * (vp8 ? 2 : 1);) same++;
            }
            _smoother ??= new Av1InterFrameEncoderGpu(_acc);
            _smoother.Restart();
            _smoother.FramesAhead = 1;
            _smoother.SmoothingWidth = wide;
            _smoother.Format = new Av1StreamFormat(Chroma: format.Chroma, ExtraBits: format.BitDepth - 8, Monochrome: av1 && vp8Options.Av1Monochrome);
            await _smoother.SmoothAsync(y.View, u.View, v.View, width, height, same, Av1TileLayout.SingleTile(width, height), others, LoadAsync);
            MapOf(picture);
        }

        // a key frame's picture: with those after it, up to the next key frame
        Task SmoothKeyAsync(int k) => KeySmoothingReach == 0 ? Task.CompletedTask
            : SmoothAsync(k, InterQuantizer(), KeySmoothingWidth, Enumerable.Range(k + 1, Math.Min(KeySmoothingReach, keyInterval - 1)));

        // source picture k's segments, where each has its own
        void MapOf(int k)
        {
            if (superblocksEach) _av1Inter!.SuperblockStart = checked(k * Av1SuperblockOptions.Count(codedWidth, height));
            if (mapStep == 0) return;
            if (av1) _av1Inter!.SegmentMapStart = checked(k * mapStep);
            else if (vp8) _vp8!.SegmentMapStart = checked(k * mapStep);
            else _vp9!.SegmentMapStart = checked(k * mapStep);
        }
        for (int k = 0; k < frameCount; k++)
        {
            bool? plannedHidden = rate?.PlannedHidden;   // the second pass has the hidden frames of the first
            if (looksAhead) await HoldAsync(k);
            if (av1 && altInterval != 0) await CodeAheadAsync(k);
            else if (altInterval != 0 && (plannedHidden ?? (k > Math.Max(altAt, cutBefore) && k > 0 && sinceKey < keyInterval)))
            {
                // the frames up to the last hidden one are coded: the next hidden frame, not past the next key frame
                int ahead = Math.Min(Math.Min(k + altInterval, frameCount), k + keyInterval - sinceKey) - 1;
                if (ahead > k)
                {
                    await LoadAsync(ahead);
                    int hiddenQ = InterQuantizer();
                    if (vp8 || hiddenQ != 0) hiddenQ = Math.Clamp(hiddenQ + AltRefQuantizerOffset, vp8 ? 0 : 1, vp8 ? 127 : 255);   // VP9's 0 is lossless, and nothing else is
                    if (HiddenSmoothingReach > 0)
                        await SmoothAsync(ahead, hiddenQ, HiddenSmoothingWidth, Enumerable.Range(1, HiddenSmoothingReach).SelectMany(d => new[] { ahead - d, ahead + d }));
                    if (vp8) _vp8!.Frame = HiddenAltRef;
                    else
                    {
                        _vp9!.Frame = HiddenVp9AltRef;
                        if (resize != null) _vp9.Resize = resize(ahead);
                        _vp9.MaxIntraPercent = plannedHidden == null ? 50 : 100;
                    }
                    async Task<int> HiddenFrameAsync(int at) => vp8 ? await _vp8!.EncodeFrameAsync(y.View, u.View, v.View, width, height, at, output.View)
                        : (await _vp9!.EncodeFrameAsync(y.View, u.View, v.View, width, height, output.View, at)).Length;
                    int hidden = await HiddenFrameAsync(hiddenQ);
                    if (!vp8 && plannedHidden == null && hidden > KeyBytesAt(hiddenQ))
                    {
                        _vp9!.UndoFrame();
                        hidden = 0;
                    }
                    if (hidden > 0) (hidden, hiddenQ) = await FitAsync(hidden, hiddenQ, HiddenFrameAsync, vp8 ? _vp8!.UndoFrame : _vp9!.UndoFrame);
                    // VP9: another scene begins before that picture. It is of no use to those before the cut, and those after it would be predicted from it instead of starting with a key frame
                    if (hidden == 0) cutBefore = ahead;
                    else
                    {
                        rate?.Coded(key: false, hiddenQ, hidden, shown: false);
                        await StoreAsync(hidden, key: false, show: false);
                        hiddenWaits = !vp8;
                        altAt = ahead;
                    }
                }
            }
            bool again = av1 ? coming.Count > 0 && coming[^1] == k : !vp8 && k == altAt && HiddenSmoothingReach == 0;   // the hidden frame is this picture
            if (!again) await LoadAsync(k);
            int n;
            bool key = true;
            // a second pass: the first one found the scene cuts
            bool? planned = rate?.PlannedKey;
            if (again)
            {
                if (av1)
                {
                    byte[] shown = _av1Inter!.ShowAhead();
                    DeviceTransfer.Upload(output.View.SubView(0, shown.Length), shown);   // a few bytes of header
                    coming.RemoveAt(coming.Count - 1);
                    n = shown.Length;
                }
                else n = _vp9!.ShowReference(Vp9Reference.AltRef, output.View).Length;
                key = false;
                sinceKey++;
                sinceGolden++;
            }
            else if (av1)
            {
                var tiles = av1Tiles;
                if (resize != null)
                {
                    _av1Inter!.Resize = resize(k);
                    var coded = _av1Inter.CodedSize(width, height);
                    tiles = TilesOf(coded.Width, coded.Height);
                }
                var between = Av1Between(sinceKey);
                key = k == 0 || sinceKey >= keyInterval || between != Av1BetweenKind.IntraOnly && planned == true;
                // before a frame that waits for its turn there is no key frame, which would take its place
                bool settled = planned != null || coming.Count > 0;
                _av1Inter!.FilmGrain = GrainAt(k);
                int mostIntra = settled ? 100 : 50;
                if (!key & between == Av1BetweenKind.IntraOnly)
                {
                    // as a key frame, for the bitrate too; but it is none, and no player starts here
                    bool coded = false;
                    n = keyBytes = await KeyFrameAsync(() =>
                    {
                        if (coded) _av1Inter!.UndoFrame();
                        coded = true;
                        return _av1Inter!.EncodeIntraOnlyFrameAsync(y.View, u.View, v.View, width, height, q, tiles, output.View);
                    });
                    longestInter = Math.Max(longestInter, n);
                    layersFrom = sinceKey++;
                    rate?.Coded(true, q, n);
                    await StoreAsync(n, key: false, show: true);
                    continue;
                }
                _av1Inter!.SwitchFrame = between == Av1BetweenKind.Switch;
                if (between == Av1BetweenKind.Switch) layersFrom = sinceKey;
                _av1Inter.TemporalLayer = Av1FramesAhead.TemporalLayer(sinceKey - layersFrom, vp8Options.Av1TemporalLayers);
                if (!key) q = looksAhead ? await NeededAsync(k, k, key: false) : Av1FramesAhead.AtRatio(steps, InterQuantizer(), coming.Count > 0 ? Av1BetweenSteps : 1);
                n = key ? 0 : await _av1Inter!.EncodeFrameAsync(y.View, u.View, v.View, width, height, q, tiles, output.View, maxIntraPercent: mostIntra);
                if (!key && !settled && (n == 0 || n > KeyBytesAt(q))) key = true;   // a scene cut: the prediction is worth nothing
                if (!key)
                {
                    (n, q) = await FitAsync(n, q, at => _av1Inter!.EncodeFrameAsync(y.View, u.View, v.View, width, height, at, tiles, output.View, maxIntraPercent: mostIntra), _av1Inter!.UndoFrame);
                    key = n == 0;
                }
                if (key)
                {
                    if (looksAhead) neededKeyQ = await NeededAsync(k, k, key: true);
                    await SmoothKeyAsync(k);
                    // its reconstruction becomes the next inter frame's reference
                    n = keyBytes = await KeyFrameAsync(() => _av1Inter!.EncodeKeyFrameAsync(y.View, u.View, v.View, width, height, q, tiles, output.View, fpsNum, fpsDen));
                    sinceKey = layersFrom = 0;
                    cutBefore = -1;
                }
                else longestInter = Math.Max(longestInter, n);
                sinceKey++;
            }
            else
            {
                if (vp8)
                {
                    // VP8 (Vp8InterFrameEncoderGpu): key frames every keyInterval frames and at a scene cut (an inter frame larger
                    // than the last key frame), every intra mode, the loop filter; its frames reference the one before
                    key = planned ?? (k == 0 || sinceKey >= keyInterval);
                    // with hidden frames alt-ref is theirs; else the encoder's own scheme gives it golden's old frame
                    bool golden = ++sinceGolden >= _vp8!.GoldenInterval;
                    _vp8.Frame = altInterval == 0 ? null : new() { AltRefSignBias = k <= altAt, RefreshGolden = golden };
                    if (golden) sinceGolden = 0;
                    if (!key) q = InterQuantizerOf(golden);
                    n = key ? 0 : await _vp8.EncodeFrameAsync(y.View, u.View, v.View, width, height, q, output.View);
                    if (!key && planned == null && n > KeyBytesAt(q)) key = true;
                    if (!key) (n, q) = await FitAsync(n, q, at => _vp8.EncodeFrameAsync(y.View, u.View, v.View, width, height, at, output.View), _vp8.UndoFrame);
                    if (key)
                    {
                        await SmoothKeyAsync(k);
                        n = keyBytes = await KeyFrameAsync(() => _vp8.EncodeKeyFrameAsync(y.View, u.View, v.View, width, height, q, output.View));
                        sinceKey = sinceGolden = 0;
                        altAt = cutBefore = -1;   // a key frame is every reference
                    }
                    sinceKey++;
                }
                else
                {
                    key = planned ?? (k == 0 || sinceKey >= keyInterval);
                    _vp9!.MaxIntraPercent = planned == null ? 50 : 100;
                    if (resize != null) _vp9.Resize = resize(k);
                    bool golden = ++sinceGolden >= _vp9.GoldenInterval;   // as VP8's
                    _vp9.Frame = altInterval == 0 ? null : new() { AltRefSignBias = k < altAt, RefreshGolden = golden };
                    if (golden) sinceGolden = 0;
                    async Task<int> Vp9FrameAsync(bool asKey, int at) =>
                        (await _vp9!.EncodeFrameAsync(y.View, u.View, v.View, width, height, output.View, at, forceKeyFrame: asKey)).Length;
                    if (!key) q = InterQuantizerOf(golden);
                    n = key ? 0 : await Vp9FrameAsync(false, q);
                    if (!key && planned == null && (n == 0 || n > KeyBytesAt(q))) key = true;   // a scene cut
                    if (!key)
                    {
                        (n, q) = await FitAsync(n, q, at => Vp9FrameAsync(false, at), _vp9!.UndoFrame);
                        key = n == 0;
                    }
                    if (key)
                    {
                        if (hiddenWaits)
                        {
                            // no frame will use it, and a player cannot start at a packet with another frame before the key frame
                            rate?.Dropped();
                            used -= waiting;
                            waiting = 0;
                            heldBack = null;
                        }
                        await SmoothKeyAsync(k);
                        n = keyBytes = await KeyFrameAsync(() => Vp9FrameAsync(true, q));
                        sinceKey = sinceGolden = 0;
                        altAt = cutBefore = -1;   // a key frame is every reference
                    }
                    sinceKey++;
                }
            }
            rate?.Coded(key, q, n, again: again);
            await StoreAsync(n, key, show: true);
            hiddenWaits = false;
        }

        // AV1: the film grain of picture k, by its time
        Av1FilmGrainParams? GrainAt(int k) => denoiser != null ? denoiser.GrainOf(k) : grain?.At(TimeSpan.FromTicks((long)((decimal)k * TimeSpan.TicksPerSecond * fpsDen / fpsNum)), k);

        // AV1: the hidden frames that are due before picture k is shown, the farthest first
        async Task CodeAheadAsync(int k)
        {
            while (k > 0 && sinceKey < keyInterval)
            {
                bool? planned = rate?.PlannedHidden;   // the second pass has those of the first
                int due = NextBetween();   // frames until one that no hidden frame may wait at
                if (due == 0) return;
                // a group does not go past the next key frame
                int next = Av1FramesAhead.Next(coming, k, vp8Options.AltRefLevels, Math.Min(Math.Min(k + altInterval, frameCount), k + Math.Min(due, keyInterval - sinceKey)) - 1);
                if (next < 0 || !(planned ?? k > cutBefore)) return;
                await LoadAsync(next);
                int at = looksAhead ? await NeededAsync(next, k, key: false) : Av1FramesAhead.AtRatio(steps, InterQuantizer(), Av1AheadSteps[Math.Min(coming.Count, Av1AheadSteps.Length - 1)]);
                if (HiddenSmoothingReach > 0 & coming.Count == 0)
                    await SmoothAsync(next, at, HiddenSmoothingWidth, Enumerable.Range(1, HiddenSmoothingReach).SelectMany(d => new[] { next - d, next + d }));
                Task<int> HiddenFrameAsync(int index) => _av1Inter!.EncodeFrameAsync(y.View, u.View, v.View, width, height, index, av1Tiles, output.View, maxIntraPercent: planned == null ? 50 : 100);
                _av1Inter!.CodeAhead = next - k;
                _av1Inter.FilmGrain = GrainAt(next);
                int length = await HiddenFrameAsync(at);
                if (planned == null && length > KeyBytesAt(at))
                {
                    _av1Inter.UndoFrame();
                    length = 0;
                }
                if (length > 0) (length, at) = await FitAsync(length, at, HiddenFrameAsync, _av1Inter.UndoFrame);
                _av1Inter.CodeAhead = null;
                if (length == 0)
                {
                    // another scene begins before that picture: it is of no use to those before the cut, and those after it start with a key frame
                    cutBefore = next;
                    return;
                }
                rate?.Coded(key: false, at, length, shown: false);
                longestInter = Math.Max(longestInter, length);
                await StoreAsync(length, key: false, show: false);
                coming.Add(next);
                LastFramesAhead.Add(next);
            }
        }

        // AV1: what stands so many frames after a key frame
        Av1BetweenKind Av1Between(int after) => after > 0 && vp8Options.Av1IntraOnlyInterval is { } intra && after % intra == 0 ? Av1BetweenKind.IntraOnly
            : after > 0 && vp8Options.Av1SwitchFrameInterval is { } switches && after % switches == 0 ? Av1BetweenKind.Switch : Av1BetweenKind.Inter;

        // the frames until the next one that takes every reference
        int NextBetween() => Math.Min(Until(vp8Options.Av1IntraOnlyInterval), Until(vp8Options.Av1SwitchFrameInterval));
        int Until(int? interval) => interval is { } n ? (n - sinceKey % n) % n : int.MaxValue;

        // the last key frame's bytes, at the quantizer of the frame it is compared with
        double KeyBytesAt(int at) => at == keyQ ? keyBytes : VideoRateControl.KeyBytesAt(keyBytes, steps[keyQ], steps[at]);

        // an inter frame that is larger than what the player's buffer holds: undone and coded again, coarser, until it fits
        async Task<(int Length, int QIndex)> FitAsync(int length, int at, Func<int, Task<int>> encode, Action undoFrame)
        {
            while (rate != null && length > 0 && !rate.Fits(length))
            {
                at = Coarser(at, length);
                undoFrame();
                length = await encode(at);
            }
            return (length, at);
        }

        int Coarser(int at, int length)
        {
            LastFramesAgain++;
            return rate!.Coarser(at, length)
                ?? throw new InvalidOperationException($"A frame takes {length} bytes at the coarsest quantizer, more than has arrived when it is due: VideoBitrate or VideoBufferSeconds is too small.");
        }

        // a key frame at a quantizer for the bitrate, coarser when the player's buffer does not hold it
        async Task<int> KeyFrameAsync(Func<Task<int>> encode)
        {
            int length = await ChooseKeyFrameAsync(encode);
            while (rate != null && !rate.Fits(length))
            {
                keyQ = q = Coarser(q, length);
                length = keyBytes = await encode();
            }
            return length;
        }

        // the first one, whose quantizer is a guess, again when it misses by far
        async Task<int> ChooseKeyFrameAsync(Func<Task<int>> encode)
        {
            if (rate == null)
            {
                keyQ = q = neededKeyQ ?? fixedKeyQ;
                return await encode();
            }
            for (int tries = 0; ; tries++)
            {
                bool guess = tries == 0 ? rate.Guessing : tries < 2;   // at most three times
                int before = q;
                keyQ = q = rate.Next(key: true);
                if (tries > 0 && q == before) return keyBytes;
                int bytes = keyBytes = await encode();
                if (!guess || !rate.Missed(bytes)) return bytes;
                rate.Retry(q, bytes);
            }
        }

        // the frame in output to the packets
        async Task StoreAsync(int n, bool key, bool show)
        {
            if (measure) return;
            if (hostPackets)
            {
                var bytes = await output.View.SubView(0, n).CopyToHostAsync();
                if (!show && !vp8)
                {
                    heldBack = heldBack == null ? bytes : heldBack.Concat(bytes).ToArray();
                    return;
                }
                if (heldBack != null) bytes = heldBack.Concat(bytes).Concat(av1 ? System.Array.Empty<byte>() : Vp9.Decoder.Vp9Packets.SuperframeIndex(heldBack.Length, bytes.Length)).ToArray();
                heldBack = null;
                packets.Add(new Packet(av1 ? Av1Isobmff.ToSample(bytes) : bytes, 0, 0, key, show));
                return;
            }
            // AV1: the temporal delimiter goes, the sequence header is rewritten for the file (below): read those
            // few bytes; the rest of the packet stays on the accelerator
            int bodyStart = 0;
            if (av1)
            {
                var (start, sequenceHeader) = await SplitAv1HeadAsync(output.View, n);
                bodyStart = start;
                if (show) sequenceHeaders.Add(sequenceHeader);   // a hidden frame has none, and no packet of its own
            }
            int body = n - bodyStart;
            var index = waiting > 0 & !av1 ? Vp9.Decoder.Vp9Packets.SuperframeIndex(waiting, body) : System.Array.Empty<byte>();
            if (used + body + index.Length > int.MaxValue) throw new InvalidOperationException("The video is too large to encode (over 2 GB of encoded frames).");
            await EnsurePayloadsAsync(used + body + index.Length, used);
            if (body > 0) _copy!(body, _payloads!.View, output.View, (int)used, bodyStart);
            used += body;
            if (!show && !vp8)
            {
                waiting += body;
                return;
            }
            if (index.Length > 0)
            {
                _superframeIndex ??= _acc.Allocate1D<byte>(16);
                DeviceTransfer.Upload(_superframeIndex.View, index);   // a few bytes of container metadata
                _copy!(index.Length, _payloads!.View, _superframeIndex.View, (int)used, 0);
                used += index.Length;
            }
            int length = waiting + body + index.Length;
            waiting = 0;
            packets.Add(new Packet(System.Array.Empty<byte>(), used - length, length, key, show));
        }
        if (av1 && packets.Count > 0)
        {
            // one file = one sequence = one sequence header: each frame signalled the level a stream of frames of ITS
            // size conforms to; the file takes the highest of them (the level of its largest frame)
            var units = hostPackets ? packets.Select(p => p.Prefix).ToList() : sequenceHeaders;
            // inter frames carry no sequence header: the one the longest of them would need takes part in the choice
            if (longestInter > 0)
                units.Add(Av1Isobmff.ToSample(Av1KeyframeFraming.SelectLevelCandidate(
                    Av1KeyframeFraming.BuildLevelCandidates(width, height, av1Tiles, fpsNum, fpsDen, cdef: true, _av1Inter!.Tools, _av1Inter.Format), longestInter).Prefix));
            Av1Isobmff.UnifySequenceHeaders(units);
            for (int k = 0; k < packets.Count; k++) packets[k] = packets[k] with { Prefix = units[k] };
        }
        LastVideoPackets = packets.Select(p => (p.Prefix.Length + p.Length, p.Show)).ToArray();
        return packets;
    }

    /// <summary>The AV1 temporal unit's body start and its sequence header OBU, from as few of its first bytes as tell.</summary>
    private static async Task<(int BodyStart, byte[] SequenceHeader)> SplitAv1HeadAsync(ArrayView1D<byte, Stride1D.Dense> unit, int length)
    {
        for (int read = Math.Min(length, 64); ; read = Math.Min(length, read * 2))
        {
            var head = await unit.SubView(0, read).CopyToHostAsync();
            if (Av1Isobmff.SplitHead(head, length, out int bodyStart, out var sequenceHeader)) return (bodyStart, sequenceHeader);
            if (read == length) throw new InvalidDataException("AV1: the temporal unit ends inside its head.");
        }
    }

    /// <summary>
    /// The payload store holds at least <paramref name="length"/> bytes, its first <paramref name="used"/> kept. Growing
    /// drains the accelerator before the old buffer goes (queued copies still read it).
    /// </summary>
    private async Task EnsurePayloadsAsync(long length, long used)
    {
        length = Math.Max(length, 4);
        var cur = _payloads;
        if (cur != null && cur.Length >= length) return;
        long size = Math.Min(int.MaxValue, Math.Max(length, (cur?.Length ?? 0) * 2));
        var next = _acc.Allocate1D<byte>(size);
        if (cur != null)
        {
            if (used > 0) _copy!((int)used, next.View, cur.View, 0, 0);
            await _acc.SynchronizeAsync();
            cur.Dispose();
        }
        _payloads = next;
    }

    /// <summary>The file on the accelerator: framing and segment table up, one gather of framing and payloads.</summary>
    private async Task<ArrayView1D<byte, Stride1D.Dense>> AssembleAsync(DeviceFileLayout layout)
    {
        long total = layout.Length;
        if (total > int.MaxValue) throw new InvalidOperationException($"The file is too large to build on the accelerator ({total} bytes, over 2 GB).");
        var segments = layout.Segments;
        var table = new int[segments.Count * 3];
        for (int s = 0; s < segments.Count; s++)
        {
            table[s * 3] = (int)segments[s].FileStart;
            table[s * 3 + 1] = (int)segments[s].Source;
            table[s * 3 + 2] = segments[s].External ? 1 : 0;
        }
        var framing = await _framing.EnsureDrainedAsync(layout.Framing.Length);
        var segmentView = await _segments.EnsureDrainedAsync(table.Length);
        var file = await _file.EnsureDrainedAsync(total);
        DeviceTransfer.Upload(framing, layout.Framing);
        segmentView.SubView(0, table.Length).CopyFromCPU(table);
        _gather!((int)total, file, framing, _payloads!.View, segmentView, segments.Count);
        return file.SubView(0, total);
    }

    // ------------------------------------------------------------------ kernels

    /// <summary>
    /// ComfyUI's save: each channel x * 255, clamped to [0, 255], truncated to a byte; alpha 255. Input pixels of
    /// <paramref name="channels"/> floats: R, G, B (3), R, G, B, A (4; alpha not used) or grey (1).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void ToRgbaKernel(Index1D index, ArrayView<float> src, ArrayView<byte> rgba, int channels)
    {
        int i = index;
        for (int c = 0; c < 3; c++)
        {
            float x = src[i * channels + (channels == 1 ? 0 : c)] * 255f;
            x = x < 0f ? 0f : x > 255f ? 255f : x;
            rgba[i * 4 + c] = (byte)(int)x;
        }
        rgba[i * 4 + 3] = 255;
    }

    /// <summary>dst[dstOffset + i] = src[srcOffset + i] (any byte offsets: the payloads sit back to back).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void CopyKernel(Index1D index, ArrayView<byte> dst, ArrayView<byte> src, int dstOffset, int srcOffset)
    {
        int i = index;
        dst[dstOffset + i] = src[srcOffset + i];
    }

    /// <summary>
    /// Byte i of the file: the segment holding it (the last whose start is at or before i: <paramref name="segments"/>
    /// holds file start, source offset, 1 for a payload / 0 for framing, per segment in file order), then the byte from
    /// the framing or the payload store.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void GatherKernel(Index1D index, ArrayView<byte> file, ArrayView<byte> framing, ArrayView<byte> payloads,
        ArrayView<int> segments, int count)
    {
        int i = index;
        int lo = 0, hi = count - 1;
        while (lo < hi)
        {
            int mid = (lo + hi + 1) >> 1;
            if (segments[mid * 3] <= i) lo = mid; else hi = mid - 1;
        }
        int at = segments[lo * 3 + 1] + (i - segments[lo * 3]);
        if (segments[lo * 3 + 2] != 0) file[i] = payloads[at];
        else file[i] = framing[at];
    }

    // ------------------------------------------------------------------ muxing

    /// <summary>Round half away from zero (ffmpeg's default rescale rounding).</summary>
    private static long RoundDiv(long num, long den) => num >= 0 ? (num + den / 2) / den : -((-num + den / 2) / den);

    /// <summary>The first packet's whole sample, for the av1C record: AV1 packets carry the sequence header in their host prefix.</summary>
    private static byte[] Av1C(List<Packet> packets) => Av1Isobmff.BuildAv1C(packets[0].Prefix);

    /// <summary>The shape of a pixel (horizontal, vertical) that makes pictures of <paramref name="width"/> x <paramref name="height"/> look like <paramref name="display"/>.</summary>
    private static (int H, int V) PixelAspect(int width, int height, (int Width, int Height)? display)
    {
        if (display is not var (w, h)) return (1, 1);
        long a = (long)w * height, b = (long)h * width, gcd = (long)System.Numerics.BigInteger.GreatestCommonDivisor(a, b);
        a /= gcd;
        b /= gcd;
        for (; a > int.MaxValue || b > int.MaxValue; a = Math.Max(1, a >> 1)) b = Math.Max(1, b >> 1);
        return ((int)a, (int)b);
    }

    private static void WriteMp4(Stream s, List<Packet> packets, int width, int height, int fpsNum, int fpsDen, VideoCodec codec, SoundPacketStream? sound, int vp8Version, PlaneFormat format,
        (int Width, int Height)? display)
    {
        var aspect = PixelAspect(width, height, display);
        // the film's length in the sound's own samples: in milliseconds a player would leave out the last few
        int ticks = sound?.Codec switch { null => 1000, AudioCodec.Flac or AudioCodec.Mp3 => sound.SampleRate, _ => 48000 };
        using var w = new Mp4Writer(s, leaveOpen: true) { MovieTimescale = ticks };
        int ts = Mp4Writer.VideoTimescale(fpsNum, fpsDen);
        int video = codec == VideoCodec.Av1
            ? w.AddVideoTrack(new Mp4Av1Track { Av1C = Av1C(packets), Width = width, Height = height, Timescale = ts, PixelAspect = aspect, DisplaySize = display,
                Colors = format.Matrix == 2 ? null : new VideoColors(format.Primaries, format.Transfer, format.Matrix) })
            : w.AddVideoTrack(new Mp4Vp9Track { Width = width, Height = height, Timescale = ts, PixelAspect = aspect, DisplaySize = display, SampleEntry = codec == VideoCodec.Vp8 ? "vp08" : "vp09",
                Profile = codec == VideoCodec.Vp8 ? vp8Version : format.Profile, BitDepth = format.BitDepth, ChromaSubsampling = format.ChromaCode!.Value, FullRange = format.FullRange,
                ColourPrimaries = format.Primaries, TransferCharacteristics = format.Transfer, MatrixCoefficients = format.Matrix });
        int audio = sound?.Codec switch
        {
            null => 0,
            AudioCodec.Flac => w.AddAudioTrack(new Mp4FlacTrack { StreamInfo = sound.Config! }),
            AudioCodec.Mp3 => w.AddAudioTrack(new Mp4Mp3Track { SampleRate = sound.SampleRate, Channels = sound.Channels }),
            _ => w.AddAudioTrack(new Mp4OpusTrack { OpusHead = sound.Config! }),
        };
        for (int k = 0; k < packets.Count; k++)
        {
            long dts = (long)k * ts * fpsDen / fpsNum, next = (long)(k + 1) * ts * fpsDen / fpsNum;
            var p = packets[k];
            w.WriteFrameExternal(video, p.Prefix, p.Source, p.Length, dts, next - dts, p.Key);
        }
        if (sound != null)
            foreach (var p in sound.Packets) w.WriteFrame(audio, p.Data, p.Pts, p.Duration, true);
        w.Finish();
    }

    private static void WriteWebM(Stream s, List<Packet> packets, int width, int height, int fpsNum, int fpsDen, VideoCodec codec, SoundPacketStream? sound,
        string docType, PlaneFormat format, (int Width, int Height)? display)
    {
        using var w = new WebMWriter(s, new WebMWriterOptions { DocType = docType }, leaveOpen: true);
        long frameNs = 1_000_000_000L * fpsDen / fpsNum;
        int video = w.AddVideoTrack(new WebMVideoTrack
        {
            CodecId = codec == VideoCodec.Av1 ? "V_AV1" : codec == VideoCodec.Vp8 ? "V_VP8" : "V_VP9",
            CodecPrivate = codec == VideoCodec.Av1 ? Av1C(packets) : format.CodecPrivate(width, height, (double)fpsNum / fpsDen),
            Width = width, Height = height, DefaultDurationNs = frameNs, Colour = format.Colour, DisplaySize = display,
        });
        int rate = sound?.SampleRate ?? 0;
        int audio = sound != null ? w.AddAudioTrack(new WebMAudioTrack
        {
            CodecId = sound.Codec switch { AudioCodec.Vorbis => "A_VORBIS", AudioCodec.Flac => "A_FLAC", AudioCodec.Mp3 => "A_MPEG/L3", _ => "A_OPUS" },
            // FLAC: the start of a file, with its STREAMINFO as the only block
            CodecPrivate = sound.Codec == AudioCodec.Flac ? [.. "fLaC"u8, 0x80, 0, 0, 34, .. sound.Config!] : sound.Config,
            SampleRate = rate, Channels = sound.Channels, InitialPaddingSamples = sound.Delay, BitDepth = sound.BitDepth,
            DefaultDurationNs = sound.Codec == AudioCodec.Mp3 ? (rate < 32000 ? 576 : 1152) * 1_000_000_000L / rate : null,
        }) : 0;
        long frameMs = RoundDiv(1000L * fpsDen, fpsNum);
        long shown = 0;   // a hidden frame has the time of the one after it
        foreach (var p in packets)
        {
            w.WriteFrameExternal(video, p.Prefix, p.Source, p.Length, RoundDiv(1000L * shown * fpsDen, fpsNum), p.Key, p.Show ? frameMs : 0, hidden: !p.Show);
            if (p.Show) shown++;
        }
        if (sound != null)
            foreach (var p in sound.Packets)
                w.WriteFrame(audio, p.Data, RoundDiv(p.Pts * 1000, rate), true, RoundDiv(p.Duration * 1000L, rate), default, p.Discard * 1_000_000_000L / rate);
        w.Finish();
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _superframeIndex?.Dispose();
        _vp9?.Dispose();
        _vp8?.Dispose();
        _av1Inter?.Dispose();
        _smoother?.Dispose();
        _dependency?.Dispose();
        _toYuv.Dispose();
        _payloads?.Dispose();
        _payloads = null;
        _framing.Dispose();
        _file.Dispose();
        _segments.Dispose();
    }
}
