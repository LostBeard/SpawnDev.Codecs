// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// MP3 (MPEG-1 / 2 / 2.5 Layer III) encoder on the accelerator, written from ISO/IEC 11172-3 / 13818-3 (no LAME code;
// see Plans/PLAN-MP3.md): constant or variable bit rate, every Layer III sample rate (8000..48000 Hz), mono or stereo
// (joint stereo with mid / side per frame), an MDCT-domain psychoacoustic model shaping the quantization noise, window
// switching (short blocks on attacks, with start / stop blocks around them), the bit reservoir (main data reaching back
// into earlier frames' unused bytes), and scalefactors in the form with the fewest bits (scalefac_scale, preflag, scfsi and
// MPEG-2's three partitions). The files are valid MP3 that every decoder plays.
//
// Host work (pure coordinator): upload the PCM, compute the frame sizes of the bit rate (padding rule), dispatch
// Mp3EncodeKernels, read back the file.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using K = SpawnDev.Codecs.Audio.Mp3.Mp3EncodeKernels;

namespace SpawnDev.Codecs.Audio.Mp3;

/// <summary>How an MP3 file holds two channels.</summary>
public enum Mp3ChannelMode
{
    /// <summary>Left and right, or mid and side in the frames whose channels are alike.</summary>
    Joint = 0,
    /// <summary>Mid and side in every frame.</summary>
    MidSide = 1,
    /// <summary>Left and right in every frame.</summary>
    Stereo = 2,
    /// <summary>Two channels that have nothing to do with each other, such as two languages: left and right, and the files say so.</summary>
    DualChannel = 3,
}

/// <summary>The emphasis that an MP3 file says its sound has (the encoder does not apply it). Few players undo it.</summary>
public enum Mp3Emphasis
{
    /// <summary>None.</summary>
    None = 0,
    /// <summary>50/15 microseconds, as on some CDs.</summary>
    Microseconds50_15 = 1,
    /// <summary>CCITT J.17.</summary>
    CcittJ17 = 3,
}

/// <summary>Settings of <see cref="Mp3EncoderGpu"/>.</summary>
public sealed record Mp3EncodeOptions
{
    /// <summary>Constant bit rate in kbps: MPEG-1 (32 / 44.1 / 48 kHz) 32..320, MPEG-2 / 2.5 (8..24 kHz) 8..160. Ignored
    /// when <see cref="VbrQuality"/> or <see cref="AverageKbps"/> is set.</summary>
    public int BitrateKbps { get; init; } = 128;

    /// <summary>Variable bit rate at quality 0 (best, ComfyUI's "V0") .. 9 (smallest), or null for constant bit rate.
    /// Each granule gets the fewest bits that keep its quantization noise within the psychoacoustic masks, scaled from
    /// 6 dB below them (0) to 6 dB above (9); each frame takes the lowest bit rate that holds it, with the bytes that
    /// earlier frames left unused (<see cref="BitReservoir"/>).</summary>
    public int? VbrQuality { get; init; }

    /// <summary>Variable bit rate with this average in kbps (8..320, MPEG-2 / 2.5 to 160), or null: the encoder looks for the
    /// quality that gives it, in up to eight passes over the quantizer. A sound that needs less even at the finest quality,
    /// such as silence, gets less. Not together with <see cref="VbrQuality"/>.</summary>
    public int? AverageKbps { get; init; }

    /// <summary>Constant bit rate: free format, where <see cref="BitrateKbps"/> can be any number from 8 to 640 that a frame
    /// of up to 2300 bytes holds. Few decoders play such files (<see cref="Mp3DecoderGpu"/> and minimp3 do, FFmpeg does not).
    /// Frames too small for it have no Info frame before them. Default false.</summary>
    public bool FreeFormat { get; init; }

    /// <summary>Code every granule with long blocks (no window switching on attacks). Default false.</summary>
    public bool ForceLongBlocks { get; init; }

    /// <summary>
    /// Mixed blocks: where the encoder switches to short blocks for an attack, the two lowest of the 32 subbands (up to 1.4 kHz
    /// at 44.1 kHz) keep long ones, so a steady bass under a drum stays clean, but the attack's own low frequencies are heard
    /// a little early. Default false. Not at 8 kHz, where decoders do not agree about them.
    /// </summary>
    public bool MixedBlocks { get; init; }

    /// <summary>
    /// The bit reservoir. A frame's main data may start up to 511 bytes (MPEG-1; 255 MPEG-2 / 2.5) before its header, in the
    /// bytes earlier frames left unused. Constant bit rate: quiet frames save bits that busy frames and attacks spend.
    /// Variable: the same sound in a smaller file. Off: every frame can be decoded by itself. Default true.
    /// </summary>
    public bool BitReservoir { get; init; } = true;

    /// <summary>How two channels are held. Default <see cref="Mp3ChannelMode.Joint"/>.</summary>
    public Mp3ChannelMode ChannelMode { get; init; }

    /// <summary>
    /// Intensity stereo, for stereo at low bit rates: from this frequency (Hz) on both channels share one sound, and each band only has a direction. It leaves far more bits for
    /// everything else, but wide, out-of-phase or many separate sounds up there lose their place. null (the default): both channels are whole. Only with
    /// <see cref="ChannelMode"/> Joint or MidSide; frames too small for the directions (stereo below about 24 kbps) go without.
    /// </summary>
    public int? IntensityStereoFrom { get; init; }

    /// <summary>Joint stereo with mid / side coding of the frames whose channels are alike: short for <see cref="ChannelMode"/> = Joint (true) or Stereo (false). Default true.</summary>
    public bool MidSide
    {
        get => ChannelMode is Mp3ChannelMode.Joint or Mp3ChannelMode.MidSide;
        init => ChannelMode = value ? Mp3ChannelMode.Joint : Mp3ChannelMode.Stereo;
    }

    /// <summary>Protect each frame's header and side info with a CRC (2 bytes a frame), so a player can tell a damaged frame. Default false.</summary>
    public bool Crc { get; init; }

    /// <summary>The header's copyright bit. Default false.</summary>
    public bool Copyright { get; init; }

    /// <summary>The header's "original" bit; false: a copy. Default true.</summary>
    public bool Original { get; init; } = true;

    /// <summary>The header's private bit, for the application's own use. Default false.</summary>
    public bool PrivateBit { get; init; }

    /// <summary>The emphasis that the header names. Default none.</summary>
    public Mp3Emphasis Emphasis { get; init; }

    /// <summary>Write an ID3v2.4 tag first (the tags below as TXXX frames, then TSSE). Default true.</summary>
    public bool WriteId3 { get; init; } = true;

    /// <summary>User text fields written as ID3v2.4 TXXX frames, in order (ComfyUI: prompt, workflow).</summary>
    public IReadOnlyList<KeyValuePair<string, string>>? Tags { get; init; }

    /// <summary>The ID3v2.4 TSSE (encoder settings) text. Default "Lavf62.12.102", the value ComfyUI's PyAV writes.</summary>
    public string Id3Encoder { get; init; } = "Lavf62.12.102";

    /// <summary>Write the Info / Xing frame (frame count, seek table, encoder delay and padding for gapless decoding).
    /// Default true.</summary>
    public bool WriteInfoFrame { get; init; } = true;

    /// <summary>The 9-byte encoder string of the Info frame's LAME-format extension (padded with NULs). Default "Lavf",
    /// the value ComfyUI's PyAV files carry (Lore measured; the ffmpeg command-line tool writes "Lavc62.28").</summary>
    public string InfoEncoder { get; init; } = "Lavf";
}

/// <summary>MP3 encoder on the accelerator (see the file header).</summary>
public sealed partial class Mp3EncoderGpu : IDisposable
{
    private readonly Accelerator _accelerator;
    // Kernels load lazily, by group, each group when an encode first needs it (EnsureGroup; WarmUpAsync loads all): the
    // constructor compiles nothing, so creating an encoder never holds a browser page's thread, and each compile yields to
    // the event loop first.
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, long, int, long> _polyphase = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, long> _matrix = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, int, int, int, long> _mdct = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, long> _alias = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<int>, int, long, int> _attack = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int, int> _blockType = null!;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<float>, long, long, int, int, int, int, int, long, long> _layout = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int> _pe = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, long, long> _musicCrc = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _musicCrcJoin = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<long>> _infoFrame = null!;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _crcTable;
    private MemoryBuffer1D<int, Stride1D.Dense>? _crcShift;
    private Action<Index1D, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<float>, ArrayView<float>, ArrayView<float>, float, int> _psy = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, ArrayView<int>, int, int, int, int, int, int> _quantize = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, ArrayView<int>, int, int, int> _vbrQuantize = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, long> _threeQuarter = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int, int, int, int, int, int, int, long, int> _vbrLayout = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int> _writeGranule = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int, int> _writeFrame = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _pack = null!, _packLsf = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, float, long> _scaleMasks = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, int, int, int, int> _intensity = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<long>, ArrayView<long>, ArrayView<long>, int, int, int, int, int, int, int> _reservoir = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, int, int> _entropyTotal = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<long>, ArrayView<float>, ArrayView<long>, int, int, int> _frameExcess = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<int>, ArrayView<long>, int, int, int, int, int, int, long> _mainData = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<long>, ArrayView<long>, long, int, int, int, int, int, int, int> _streamBudget = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, long, long> _moveBytes = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, long> _crcAppend = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _midSide = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<float>, long> _toFloat = null!;
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _consts;

    /// <summary>
    /// Frames a launch of the passes that walk them with one thread does (tests set others): each frame depends on the one before, so these passes
    /// take as long as the music, and one launch must not.
    /// </summary>
    internal int FramesPerLaunch = 512;

    /// <summary>Iterations of the quantizer's outer loop a launch does (tests set others).</summary>
    internal int QuantizerIterations = 4;

    /// <summary>Segments (Mp3EncodeKernels.CrcSegment bytes) a launch of the audio's CRC does (tests set others).</summary>
    internal int CrcSegmentsPerLaunch = 4096;

    /// <summary>For tests: the passes that the last file with an average bit rate took.</summary>
    internal int LastAveragePasses { get; private set; }

    /// <summary>Tests: keep the scalefactors in the form that the quantizers leave them in.</summary>
    internal bool PlainScalefactors;

    /// <summary>Samples between an input sample and the same sample in a decoder's output (481 + 576).</summary>
    public const int CodecDelay = 1057;

    /// <summary>An encoder bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public Mp3EncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        var a = accelerator;
        var crc = new int[256];
        for (int i = 0; i < 256; i++)
        {
            int c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? (c >> 1) ^ 0xA001 : c >> 1;
            crc[i] = c;
        }
        _crcTable = a.Allocate1D<int>(256);
        _crcTable.View.CopyFromCPU(crc);

        // the constant tables (setup data, computed once per encoder)
        var f = new float[K.FloatConsts];
        for (int i = 0; i < 512; i++) f[K.FWin + i] = Mp3Tables.WindowQ16[i] / 65536f / 32f;
        for (int k = 0; k < 32; k++)
            for (int i = 0; i < 64; i++) f[K.FMat + k * 64 + i] = (float)Math.Cos((2 * k + 1) * (i - 16) * Math.PI / 64);
        for (int k = 0; k < 18; k++)
            // the MDCT / IMDCT pair of the standard (both unnormalised) gains n / 4 = 9 for the 36-point long block
            for (int i = 0; i < 36; i++) f[K.FCos + k * 36 + i] = (float)(Math.Cos(Math.PI / 72 * (2 * i + 19) * (2 * k + 1)) / 9.0);
        for (int i = 0; i < 36; i++) f[K.FSin + i] = (float)Math.Sin(Math.PI / 36 * (i + 0.5));
        // start window: long rise, flat, short fall, zero; stop window: its mirror; the short window and 12 -> 6 MDCT
        // (scaled by 12 / 4 = 3, like the long one by 36 / 4)
        for (int i = 0; i < 36; i++)
        {
            double longSine = Math.Sin(Math.PI / 36 * (i + 0.5));
            f[K.FStart + i] = (float)(i < 18 ? longSine : i < 24 ? 1 : i < 30 ? Math.Sin(Math.PI / 12 * (i - 18 + 0.5)) : 0);
            f[K.FStop + i] = (float)(i < 6 ? 0 : i < 12 ? Math.Sin(Math.PI / 12 * (i - 6 + 0.5)) : i < 18 ? 1 : longSine);
        }
        for (int i = 0; i < 12; i++) f[K.FShortWin + i] = (float)Math.Sin(Math.PI / 12 * (i + 0.5));
        for (int k = 0; k < 6; k++)
            for (int i = 0; i < 12; i++) f[K.FShortCos + k * 12 + i] = (float)(Math.Cos(Math.PI / 24 * (2 * i + 7) * (2 * k + 1)) / 3.0);
        for (int i = 0; i < 8; i++)
        {
            double c = Mp3Tables.AliasC[i], n = Math.Sqrt(1 + c * c);
            f[K.FCs + i] = (float)(1 / n);
            f[K.FCa + i] = (float)(c / n);
        }
        // the dequantizer's q ^ (4/3), q = 0..8206 (the escape range)
        for (int q = 0; q <= 8206; q++) f[K.FPow43 + q] = (float)Math.Pow(q, 4.0 / 3.0);
        _consts = a.Allocate1D<float>(K.FloatConsts);
        _consts.View.CopyFromCPU(f);
    }

    /// <summary>Tests: the frames of the last VBR encode that went over the highest bit rate and were re-quantized.</summary>
    internal long LastRequantFrames { get; private set; }

  // Kernels load by group, each when an encode first needs it (WebGPU compiles each shader on load: the budgeted
    // quantizer alone took 9 s in Chrome on an RTX 4070, and a VBR encode needs it only for frames over the highest rate).
    private readonly Dictionary<string, Task> _groupLoads = new();

    private Task EnsureGroup(string name, Func<Task> load)
    {
        if (!_groupLoads.TryGetValue(name, out var t) || t.IsFaulted || t.IsCanceled) _groupLoads[name] = t = KernelLoadBatch.RunAsync(_accelerator, load);
        return t;
    }

    /// <summary>Kernels of every encode: analysis, the psychoacoustic model, the bit writers.</summary>
    private Task EnsureCoreKernelsAsync() => EnsureGroup("Core", async () =>
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _polyphase = await KernelLoadTrace.Timed("PolyphaseKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, long, int, long>(K.PolyphaseKernel)),
            async () => _matrix = await KernelLoadTrace.Timed("MatrixKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, long>(K.MatrixKernel)),
            async () => _mdct = await KernelLoadTrace.Timed("MdctKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, int, int, int, long>(K.MdctKernel)),
            async () => _alias = await KernelLoadTrace.Timed("AliasReduceKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, long>(K.AliasReduceKernel)),
            async () => _psy = await KernelLoadTrace.Timed("PsyKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<float>, ArrayView<float>, ArrayView<float>, float, int>(K.PsyKernel)),
            async () => _threeQuarter = await KernelLoadTrace.Timed("ThreeQuarterPowerKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, long>(K.ThreeQuarterPowerKernel)),
            async () => _writeGranule = await KernelLoadTrace.Timed("WriteGranuleKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int>(K.WriteGranuleKernel)),
            async () => _writeFrame = await KernelLoadTrace.Timed("WriteFrameKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int, int, int, int, int, int>(K.WriteFrameKernel)),
            async () => _mainData = await KernelLoadTrace.Timed("MainDataKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<int>, ArrayView<long>, int, int, int, int, int, int, long>(K.MainDataKernel)));
    });

    /// <summary>The kernel that chooses the scalefactors' form: MPEG-1's.</summary>
    private Task EnsurePackKernelsAsync() => EnsureGroup("Pack", async () =>
    {
        _pack = await KernelLoadTrace.Timed("PackScalefactorsKernel", _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(K.PackScalefactorsKernel));
    });

    /// <summary>MPEG-2's and 2.5's.</summary>
    private Task EnsurePackLsfKernelsAsync() => EnsureGroup("PackLsf", async () =>
    {
        _packLsf = await KernelLoadTrace.Timed("PackScalefactorsLsfKernel", _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(K.PackScalefactorsLsfKernel));
    });

    /// <summary>Kernels of window switching (unless ForceLongBlocks).</summary>
    private Task EnsureSwitchKernelsAsync() => EnsureGroup("Switch", async () =>
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _attack = await KernelLoadTrace.Timed("AttackKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<int>, int, long, int>(K.AttackKernel)),
            async () => _blockType = await KernelLoadTrace.Timed("BlockTypeKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int, int>(K.BlockTypeKernel)));
    });

    /// <summary>Kernels of two channels: mid / side.</summary>
    private Task EnsureStereoKernelsAsync() => EnsureGroup("Stereo", async () =>
    {
        var a = _accelerator;
        _midSide = await KernelLoadTrace.Timed("MidSideKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(K.MidSideKernel));
    });

    /// <summary>Kernels of constant bit rate: perceptual entropy, frame layout, the bit reservoir.</summary>
    private Task EnsureCbrKernelsAsync() => EnsureGroup("Cbr", async () =>
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _pe = await KernelLoadTrace.Timed("PerceptualEntropyKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int>(K.PerceptualEntropyKernel)),
            async () => _layout = await KernelLoadTrace.Timed("FrameLayoutKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<float>, long, long, int, int, int, int, int, long, long>(K.FrameLayoutKernel)),
            async () => _reservoir = await KernelLoadTrace.Timed("ReservoirBudgetKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<long>, ArrayView<long>, ArrayView<long>, int, int, int, int, int, int, int>(K.ReservoirBudgetKernel)),
            async () => _entropyTotal = await KernelLoadTrace.Timed("EntropyTotalKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, int, int>(K.EntropyTotalKernel)),
            async () => _frameExcess = await KernelLoadTrace.Timed("FrameExcessKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<long>, ArrayView<float>, ArrayView<long>, int, int, int>(K.FrameExcessKernel)));
    });

    /// <summary>Kernels of the budgeted quantizer: every CBR granule, and VBR frames over the highest rate (rare).</summary>
    private Task EnsureQuantizeKernelsAsync() => EnsureGroup("Quantize", async () =>
    {
        var a = _accelerator;
        _quantize = await KernelLoadTrace.Timed("QuantizeKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, ArrayView<int>, int, int, int, int, int, int>(K.QuantizeKernel));
    });

    /// <summary>Kernels of variable bit rate.</summary>
    private Task EnsureVbrKernelsAsync() => EnsureGroup("Vbr", async () =>
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _vbrQuantize = await KernelLoadTrace.Timed("VbrQuantizeKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, ArrayView<int>, int, int, int>(K.VbrQuantizeKernel)),
            async () => _vbrLayout = await KernelLoadTrace.Timed("VbrLayoutKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int, int, int, int, int, int, int, long, int>(K.VbrLayoutKernel)));
    });

    /// <summary>The kernel of intensity stereo.</summary>
    private Task EnsureIntensityKernelsAsync() => EnsureGroup("Intensity", async () =>
    {
        _intensity = await KernelLoadTrace.Timed("IntensityKernel", _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, int, int, int, int>(K.IntensityKernel));
    });

    /// <summary>The kernel of an average bit rate, besides those of a variable one.</summary>
    private Task EnsureAverageKernelsAsync() => EnsureGroup("Average", async () =>
    {
        _scaleMasks = await KernelLoadTrace.Timed("ScaleMasksKernel", _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, float, long>(K.ScaleMasksKernel));
    });

    /// <summary>Kernels of the Info (Xing / LAME) frame.</summary>
    private Task EnsureInfoKernelsAsync() => EnsureGroup("Info", async () =>
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _musicCrc = await KernelLoadTrace.Timed("MusicCrcKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, long, long>(K.MusicCrcKernel)),
            async () => _musicCrcJoin = await KernelLoadTrace.Timed("MusicCrcJoinKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(K.MusicCrcJoinKernel)),
            async () => _infoFrame = await KernelLoadTrace.Timed("InfoFrameKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<long>>(K.InfoFrameKernel)));
    });

    /// <summary>Kernels of a sound that comes in parts, besides those of a constant bit rate.</summary>
    private Task EnsureStreamKernelsAsync() => EnsureGroup("Stream", async () =>
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _streamBudget = await KernelLoadTrace.Timed("StreamBudgetKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<long>, ArrayView<long>, long, int, int, int, int, int, int, int>(K.StreamBudgetKernel)),
            async () => _moveBytes = await KernelLoadTrace.Timed("MoveBytesKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, long, long>(K.MoveBytesKernel)),
            async () => _crcAppend = await KernelLoadTrace.Timed("MusicCrcAppendKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, long>(K.MusicCrcAppendKernel)));
    });

    /// <summary>Kernels of int32 input.</summary>
    private Task EnsureInt32KernelsAsync() => EnsureGroup("Int32", async () =>
    {
        var a = _accelerator;
        _toFloat = await KernelLoadTrace.Timed("Int32ToFloatKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, long>(Int32ToFloatKernel));
    });

    /// <summary>Every kernel (WarmUpAsync).</summary>
    private Task EnsureKernelsAsync() => KernelLoadBatch.TogetherAsync(_accelerator,
        EnsureCoreKernelsAsync, EnsurePackKernelsAsync, EnsurePackLsfKernelsAsync, EnsureSwitchKernelsAsync, EnsureStereoKernelsAsync, EnsureCbrKernelsAsync,
        EnsureQuantizeKernelsAsync, EnsureVbrKernelsAsync, EnsureAverageKernelsAsync, EnsureIntensityKernelsAsync, EnsureInfoKernelsAsync, EnsureInt32KernelsAsync, EnsureStreamKernelsAsync);

    /// <summary>
    /// Compile and load every kernel <see cref="EncodeAsync(ReadOnlyMemory{float}, int, int, Mp3EncodeOptions?)"/> uses, then
    /// encode a short built-in stereo signal (constant bit rate from float, variable bit rate from int32), so the first real
    /// encode does not wait for them. On browser backends the first compile of the shaders can take tens of seconds; call
    /// this early. The loads start together (a browser builds their pipelines side by side) and yield to the browser's event
    /// loop before each compile (WebGPU builds the pipelines asynchronously), so the page keeps painting and answering input
    /// meanwhile.
    /// </summary>
    public async Task WarmUpAsync()
    {
        await EnsureKernelsAsync();
        // two tones, 2304 samples per channel (two MPEG-1 frames)
        const int n = 2304;
        var pcm = new float[n * 2];
        var pcm32 = new int[n * 2];
        for (int i = 0; i < n; i++)
        {
            pcm[2 * i] = 0.25f * MathF.Sin(i * 0.0627f);
            pcm[2 * i + 1] = 0.2f * MathF.Sin(i * 0.0411f + 1);
            pcm32[2 * i] = (int)(pcm[2 * i] * 2147483648f);
            pcm32[2 * i + 1] = (int)(pcm[2 * i + 1] * 2147483648f);
        }
        await EncodeAsync(pcm, 2, 44100);
        await EncodeAsync(pcm32, 2, 44100, new Mp3EncodeOptions { VbrQuality = 2 });
    }

    /// <summary>int32 full scale (PyAV's s32 samples) to float in [-1, 1).</summary>
    private static void Int32ToFloatKernel(Index1D i, ArrayView<int> src, ArrayView<float> dst, long first)
    {
        long at = first + i;
        dst[at] = src[at] / 2147483648f;
    }

    internal static (int Version, int RateIndex, bool Lsf) RateInfo(int sampleRate) => sampleRate switch
    {
        44100 => (3, 0, false), 48000 => (3, 1, false), 32000 => (3, 2, false),
        22050 => (2, 0, true), 24000 => (2, 1, true), 16000 => (2, 2, true),
        11025 => (0, 0, true), 12000 => (0, 1, true), 8000 => (0, 2, true),
        _ => throw new ArgumentOutOfRangeException(nameof(sampleRate), "MP3 rates: 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000."),
    };

    /// <summary>Encode interleaved float PCM (full scale +-1) to an MP3 file.</summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<float> pcm, int channels, int sampleRate, Mp3EncodeOptions? options = null)
    {
        using var d = _accelerator.Allocate1D<float>(Math.Max(1, pcm.Length));
        if (pcm.Length > 0) d.View.SubView(0, pcm.Length).CopyFromCPU(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(pcm.Span), pcm.Length);
        return await EncodeDeviceAsync(d.View.SubView(0, Math.Max(1, pcm.Length)), pcm.Length / Math.Max(1, channels), channels, sampleRate, options);
    }

    /// <summary>Encode interleaved int32 PCM (full scale, as PyAV hands libmp3lame s32 samples) to an MP3 file.</summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<int> pcm, int channels, int sampleRate, Mp3EncodeOptions? options = null)
    {
        await EnsureInt32KernelsAsync();
        using var di = _accelerator.Allocate1D<int>(Math.Max(1, pcm.Length));
        if (pcm.Length > 0) di.View.SubView(0, pcm.Length).CopyFromCPU(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(pcm.Span), pcm.Length);
        using var d = _accelerator.Allocate1D<float>(Math.Max(1, pcm.Length));
        if (pcm.Length > 0) _toFloat(pcm.Length, di.View, d.View, 0);
        return await EncodeDeviceAsync(d.View.SubView(0, Math.Max(1, pcm.Length)), pcm.Length / Math.Max(1, channels), channels, sampleRate, options);
    }

    /// <summary>
    /// Encode interleaved float PCM (full scale +-1) that is on the accelerator to an MP3 file: a sound that was made there does not go through the host. A sound that comes in parts, or is too
    /// long to be there at once: <see cref="OpenStreamAsync"/>.
    /// </summary>
    public async Task<byte[]> EncodeAsync(ArrayView<float> pcm, int channels, int sampleRate, Mp3EncodeOptions? options = null)
    {
        if (pcm.Length == 0) return await EncodeAsync(ReadOnlyMemory<float>.Empty, channels, sampleRate, options);
        return await EncodeDeviceAsync(pcm, pcm.Length / Math.Max(1, channels), channels, sampleRate, options);
    }

    /// <summary>
    /// An MP3 file of a sound that comes in parts, with a constant bit rate: hand each part to the stream's <see cref="Mp3EncoderStream.EncodeAsync(ArrayView{float})"/> and get the frames that are
    /// finished. This encoder has to live as long as the stream. Several streams may be open together.
    /// </summary>
    /// <exception cref="NotSupportedException">The options ask for a variable or an average bit rate.</exception>
    public async Task<Mp3EncoderStream> OpenStreamAsync(int channels, int sampleRate, Mp3EncodeOptions? options = null)
    {
        var p = MakePlan(channels, sampleRate, options);
        if (p.Vbr) throw new NotSupportedException("A stream has a constant bit rate: set BitrateKbps, not VbrQuality or AverageKbps.");
        await EnsureKernelsAsync(p, true);
        return new Mp3EncoderStream(this, _accelerator, p);
    }

    private async Task<byte[]> EncodeDeviceAsync(ArrayView<float> pcm, long samples, int channels, int sampleRate, Mp3EncodeOptions? options)
    {
        var p = MakePlan(channels, sampleRate, options);
        var o = p.Options;
        int frames = checked((int)p.Frames(samples)), granulesPerFrame = p.GranulesPerFrame, sideBytes = p.SideBytes, infoBytes = p.InfoBytes, maxBack = p.MaxBack;
        await EnsureKernelsAsync(p, false);
        var a = _accelerator;
        using var w = new FrameWork(this, p, frames);
        using var state = a.Allocate1D<long>(1);     // what the passes over the frames carry from launch to launch
        LastRequantFrames = 0;
        await w.AnalyzeAsync(pcm, samples, frames, 0, 0);
        long totalBytes;
        if (!p.Vbr)
        {
            await w.LayOutAsync(0, infoBytes);
            // with the reservoir the budgets are planned across frames (one thread), replacing the per-frame split
            if (maxBack > 0 && frames > 0)
            {
                using var entropy = a.Allocate1D<float>(1);
                using var excess = a.Allocate1D<long>(frames);
                await w.LaunchFrames(nameof(_entropyTotal), 0, frames, (first, count) => _entropyTotal(1, w.Entropy.View, entropy.View, first * w.FrameUnits, count * w.FrameUnits));
                _frameExcess(frames, w.Entropy.View, w.FrameOffsets.View, entropy.View, excess.View, frames, w.FrameUnits, sideBytes);
                await w.LaunchFrames(nameof(_reservoir), 0, frames, (first, count) => _reservoir(1, w.Side.View, w.Entropy.View, w.FrameOffsets.View, excess.View, state.View, frames, first, count,
                    granulesPerFrame, channels, sideBytes, maxBack));
                await a.SynchronizeAsync();   // before these buffers go
            }
            await w.QuantizeAsync(0, frames, 0);
            await w.PackAsync(0, frames);
            totalBytes = infoBytes + p.Offset(frames);
        }
        else
        {
            using var bitrates = a.Allocate1D<int>(15);
            bitrates.View.CopyFromCPU(Mp3Tables.BitratesKbps.AsSpan(p.FirstBitrate, 15).ToArray());
            using var vmeta = a.Allocate1D<long>(K.VMeta);
            // the frames with what the masks ask for: their bytes, and how many have granules to quantize again
            async Task<(long Bytes, long Requant)> VbrAsync()
            {
                for (int first = 0; first < w.Units; first += UnitChunk)
                {
                    _vbrQuantize(Math.Min(UnitChunk, w.Units - first), w.Xr.View, w.Xr34.View, _consts.View, w.Ix.View, w.Side.View, w.Tables.View, w.Xmin.View, w.Work.View, p.Lsf ? 1 : 0, first, w.Units);
                    await w.Quantizers.LaunchedAsync(nameof(_vbrQuantize));
                }
                await w.PackAsync(0, frames);
                if (frames == 0) vmeta.MemSetToZero();
                await w.LaunchFrames(nameof(_vbrLayout), 0, frames, (first, count) => _vbrLayout(1, w.Side.View, w.FrameOffsets.View, w.FrameInfo.View, vmeta.View, bitrates.View, first, count, sampleRate,
                    p.Coeff, sideBytes, granulesPerFrame, channels, infoBytes, maxBack));
                await a.SynchronizeAsync();
                var vm = await vmeta.View.SubView(0, K.VMeta).CopyToHostAsync();
                return (vm[K.VAudioBytes], vm[K.VRequantFrames]);
            }
            (long Bytes, long Requant) coded;
            if (o.AverageKbps is not { } kbps) coded = await VbrAsync();
            else
            {
                // the masks' level (dB above the model's) that gives the average: the size falls with it, by half in about 10 dB; then by the line through the last two
                using var model = a.Allocate1D<float>((long)w.Units * K.XStride);
                model.View.CopyFrom(w.Xmin.View);
                double wanted = Math.Log2(Math.Max(1.0, 125.0 * kbps * frames * p.FrameSamples / sampleRate));
                async Task<(double Off, (long, long) Coded)> At(double level)
                {
                    await w.Launch(nameof(_scaleMasks), 0, (long)w.Units * K.XStride, (n, f) => _scaleMasks(n, model.View, w.Xmin.View, (float)Math.Pow(10, level / 10), f));
                    var c = await VbrAsync();
                    LastAveragePasses++;
                    return (Math.Log2(Math.Max(1.0, c.Bytes)) - wanted, c);
                }
                const double Near = 0.007, Finest = -40, Coarsest = 60;   // log2: 0.5 %
                LastAveragePasses = 0;
                double level = 0, slope = -0.1, bestLevel = 0, bestOff = double.MaxValue;
                double below = Finest, above = Coarsest;                 // levels whose files are too large and too small
                double off;
                (off, coded) = await At(level);
                while (true)
                {
                    if (Math.Abs(off) < Math.Abs(bestOff)) (bestLevel, bestOff) = (level, off);
                    if (Math.Abs(off) <= Near || LastAveragePasses == 7) break;
                    if (off > 0) below = level; else above = level;
                    double next = level - off / slope;
                    if (!(next > below && next < above)) next = below <= Finest && off < 0 ? Math.Max(Finest, next) : (above >= Coarsest && off > 0 ? Math.Min(Coarsest, next) : (below + above) / 2);
                    if (Math.Abs(next - level) < 0.01) break;
                    double before = off, from = level;
                    level = next;
                    (off, coded) = await At(level);
                    if (off == before) break;                            // no level changes it: silence
                    slope = Math.Min(-0.01, (off - before) / (level - from));
                }
                if (level != bestLevel) (_, coded) = await At(bestLevel);
            }
            totalBytes = infoBytes + coded.Bytes;
            LastRequantFrames = coded.Requant;
            if (coded.Requant > 0)
            {
                // frames over the highest rate: their granules re-quantized to its budget (rare: the quantizer's kernel
                // compiles only then)
                await EnsureQuantizeKernelsAsync();
                await w.QuantizeAsync(0, frames, 1);
                await w.PackAsync(0, frames);
            }
            await a.SynchronizeAsync();   // before these buffers go
        }
        using var output = a.Allocate1D<byte>(Math.Max(1, totalBytes));
        output.MemSetToZero();
        await w.WriteAsync(output.View, state.View, 0, frames, 0);
        if (infoBytes > 0)
        {
            using var crc = a.Allocate1D<int>(1);
            crc.MemSetToZero();
            await AudioCrcAsync(output.View, infoBytes, totalBytes, crc.View, w.Pacer);
            await InfoFrameAsync(p, output.View, w.FrameOffsets.View, frames, samples, totalBytes, crc.View);
        }
        await a.SynchronizeAsync();
        var audio = await output.View.SubView(0, totalBytes).CopyToHostAsync();
        if (!o.WriteId3) return audio;
        var id3 = Id3Tag(o);
        var file = new byte[id3.Length + audio.Length];
        id3.CopyTo(file, 0);
        audio.CopyTo(file, id3.Length);
        return file;
    }

    /// <summary>
    /// The ID3v2.4 tag (metadata, not codec data): header (version 4.0, flags 0, syncsafe size), a TXXX frame per tag
    /// (UTF-8, description NUL value NUL), TSSE (UTF-8, text NUL), 10 bytes of padding.
    /// </summary>
    internal static byte[] Id3Tag(Mp3EncodeOptions o)
    {
        var body = new MemoryStream();
        void Frame(string id, byte[] content)
        {
            body.Write(System.Text.Encoding.ASCII.GetBytes(id));
            body.Write(Syncsafe(content.Length));
            body.WriteByte(0);
            body.WriteByte(0);
            body.Write(content);
        }
        var utf8 = System.Text.Encoding.UTF8;
        foreach (var kv in o.Tags ?? Array.Empty<KeyValuePair<string, string>>())
        {
            var c = new MemoryStream();
            c.WriteByte(3);
            c.Write(utf8.GetBytes(kv.Key));
            c.WriteByte(0);
            c.Write(utf8.GetBytes(kv.Value));
            c.WriteByte(0);
            Frame("TXXX", c.ToArray());
        }
        {
            var c = new MemoryStream();
            c.WriteByte(3);
            c.Write(utf8.GetBytes(o.Id3Encoder ?? ""));
            c.WriteByte(0);
            Frame("TSSE", c.ToArray());
        }
        body.Write(new byte[10]);
        var tag = new MemoryStream();
        tag.Write("ID3"u8);
        tag.WriteByte(4);
        tag.WriteByte(0);
        tag.WriteByte(0);
        tag.Write(Syncsafe((int)body.Length));
        body.Position = 0;
        body.CopyTo(tag);
        return tag.ToArray();
    }

    private static byte[] Syncsafe(int v) => new[] { (byte)((v >> 21) & 0x7F), (byte)((v >> 14) & 0x7F), (byte)((v >> 7) & 0x7F), (byte)(v & 0x7F) };

    /// <summary>
    /// The psychoacoustic model's per-band constants for a rate: the Bark of each long band's centre (Zwicker:
    /// 13 atan(0.00076 f) + 3.5 atan((f / 7500)^2)) and the threshold of hearing (Terhardt: 3.64 f^-0.8 - 6.5
    /// e^(-0.6 (f - 3.3)^2) + 0.001 f^4 dB SPL, f in kHz; the lowest over the band's lines) as an MDCT energy, with a
    /// full-scale sine (MDCT energy about 1 per granule) at 96 dB SPL. The same per short band (lines of one 192-line
    /// window): a sine's energy in one short window's MDCT (scaled by 1 / 3) equals its energy in a long granule's
    /// (scaled by 1 / 9), and so does the energy of a given noise level, so the same scale applies.
    /// </summary>
    private static float[] PsyTables(int sampleRate)
    {
        var t = new float[K.PsyConsts];
        int r = Mp3Tables.BandRateIndex(sampleRate);
        void Bands(int count, int[] widths, int lines, int barkAt, int athAt)
        {
            int lo = 0;
            for (int b = 0; b < count; b++)
            {
                int hi = lo + widths[r * count + b];
                double fc = (lo + hi) / 2.0 * sampleRate / (2.0 * lines);
                t[barkAt + b] = (float)(13 * Math.Atan(0.00076 * fc) + 3.5 * Math.Atan(Math.Pow(fc / 7500, 2)));
                double athMin = double.MaxValue;
                for (int i = lo; i < hi; i++)
                {
                    double f = Math.Max((i + 0.5) * sampleRate / (2.0 * lines), 20) / 1000.0;
                    double ath = 3.64 * Math.Pow(f, -0.8) - 6.5 * Math.Exp(-0.6 * (f - 3.3) * (f - 3.3)) + 0.001 * Math.Pow(f, 4);
                    athMin = Math.Min(athMin, ath);
                }
                t[athAt + b] = (float)Math.Pow(10, (athMin - 96) / 10);
                lo = hi;
            }
        }
        Bands(22, Mp3Tables.LongBandWidths, 576, K.PBark, K.PAth);
        Bands(13, Mp3Tables.ShortBandWidths, 192, K.PSBark, K.PSAth);
        return t;
    }

    internal static int[] IntTables(int sampleRate)
    {
        var t = new int[K.IntConsts];
        for (int i = 0; i < 8192; i++)
        {
            t[K.IHCode + i] = (int)Mp3HuffmanTables.Codes[i];
            t[K.IHLen + i] = Mp3HuffmanTables.Lengths[i];
        }
        for (int i = 0; i < 32; i++)
        {
            t[K.ILinbits + i] = Mp3HuffmanTables.Linbits[i];
            t[K.IMax + i] = Mp3HuffmanTables.MaxValue[i];
            t[K.IC1Code + i] = (int)Mp3HuffmanTables.Count1Codes[i];
            t[K.IC1Len + i] = Mp3HuffmanTables.Count1Lengths[i];
        }
        int r = Mp3Tables.BandRateIndex(sampleRate);
        int b = 0;
        t[K.IBounds] = 0;
        for (int i = 0; i < 22; i++)
        {
            b += Mp3Tables.LongBandWidths[r * 22 + i];
            t[K.IBounds + i + 1] = b;
        }
        // short bands within a window, and the 39 groups (short band, window) of a short granule in the decoder's order
        int sl = 0, gl = 0;
        for (int sfb = 0; sfb < 13; sfb++)
        {
            int w = Mp3Tables.ShortBandWidths[r * 13 + sfb];
            t[K.IShort + sfb] = sl;
            sl += w;
            for (int win = 0; win < 3; win++)
            {
                t[K.IGroup + sfb * 3 + win] = gl;
                gl += w;
            }
        }
        t[K.IShort + 13] = sl;
        t[K.IGroup + 39] = gl;
        for (int i = 0; i < 22; i++) t[K.IPretab + i] = Mp3Tables.Pretab[i];
        // mixed blocks: the long bands of the first 36 lines, then the groups from short band 3 on (8 kHz has other bands there, and no mixed blocks)
        int longs = sampleRate < 32000 ? 6 : 8;
        t[K.IMixedLong] = longs;
        for (int i = 0; i < longs; i++) t[K.IMixed + i] = t[K.IBounds + i];
        for (int i = 9; i <= 39; i++) t[K.IMixed + longs + i - 9] = t[K.IGroup + i];
        return t;
    }

    /// <summary>Release accelerator-bound resources.</summary>
    public void Dispose()
    {
        _consts.Dispose();
        _crcTable.Dispose();
        _crcShift?.Dispose();
    }
}
