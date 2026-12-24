// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// FLAC stream encoder on the accelerator (RFC 9639): any sample rate FLAC can carry, 1..8 channels, 4..32 bits per
// sample, any length, compression levels 0..8 and every setting of libFLAC's encoder. Written from the RFC and the textbook linear prediction / Rice coding
// literature; the kernels are in FlacEncodeKernels (see its header for the stages).
//
// Levels: 0..2 code each subframe with the best fixed polynomial predictor (orders up to 3, 4, 4) in blocks of about
// 27 ms; 3..8 add LPC (windowed autocorrelation, Levinson-Durbin, coefficients of 5 to 15 bits; orders up to 6, 8, 8, 10,
// 12, 12) in blocks of about 105 ms: from the whole block up to level 5, also from its halves at 6 and 7, also from its
// thirds and from two thirds at 8; per window the best one to four orders by an estimate are tried out. More Rice partition
// orders are searched as the level rises. Every level picks per subframe the cheapest of constant / verbatim / fixed / LPC
// by bit count and, for stereo, the cheapest of independent / left-side / right-side / mid-side coding per frame. The block size is the largest of FLAC's header-coded sizes (192,
// 576 * 2^k, 256 * 2^k) not above that duration, at most 4608 up to 48 kHz and 16384 above (the streamable subset).
//
// The stream: "fLaC", STREAMINFO (block sizes, smallest / largest frame, rate, channels, bits, sample count, MD5 of the
// samples), SEEKTABLE when the options ask for seek points, VORBIS_COMMENT (vendor, the tags in order, then
// WAVEFORMATEXTENSIBLE_CHANNEL_MASK when the options give a channel mask other than FLAC's default layout for the channel
// count), PICTURE, CUESHEET and APPLICATION blocks from the options, PADDING (Options.Padding zero bytes; none when 0),
// then the frames (fixed block size, frame numbers).
//
// Host work (pure coordinator): validate, build the metadata blocks (strings and stream parameters; the frame sizes, the
// seek points and the MD5 are patched in by kernels), upload the samples, dispatch the kernels chunk by chunk (bounded launches through
// LaunchPacer), read back the length (and the file for the managed / TypedArray overloads).

using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using K = SpawnDev.Codecs.Audio.Flac.FlacEncodeKernels;

namespace SpawnDev.Codecs.Audio.Flac;

/// <summary>How <see cref="FlacEncoderGpu.EncodeAsync(ReadOnlyMemory{int}, int, int, int, FlacEncodeOptions?)"/> codes a stereo pair.</summary>
public enum FlacChannelMode
{
    /// <summary>Per frame, whichever of the four codings is smallest.</summary>
    Auto,
    /// <summary>Left and right coded as they are.</summary>
    Independent,
    /// <summary>Left and side (left - right).</summary>
    LeftSide,
    /// <summary>Side (left - right) and right.</summary>
    RightSide,
    /// <summary>Mid ((left + right) >> 1) and side (left - right).</summary>
    MidSide,
}

/// <summary>Settings of the FLAC stream encoder (<see cref="FlacEncoderGpu"/>.EncodeAsync).</summary>
public sealed record FlacEncodeOptions
{
    /// <summary>0 (fastest) .. 8 (smallest). See the file header of FlacEncoderGpu.Encode.cs.</summary>
    public int CompressionLevel { get; init; } = 5;
    /// <summary>Samples per channel per frame (16..65535); null: the level's duration at the sample rate.</summary>
    public int? BlockSize { get; init; }
    /// <summary>Highest order of linear prediction (0..32; 0: only the fixed predictors); null: the level's (0, 0, 0, 6, 8, 8, 10, 12, 12).</summary>
    public int? MaxLpcOrder { get; init; }
    /// <summary>Bits of a predictor's coefficients (5..15); null: for each predictor what takes the fewest bits by an estimate.</summary>
    public int? CoefficientPrecision { get; init; }
    /// <summary>
    /// The windows a block is analysed under, each of which gives predictors of its own to choose from; null: the level's (Tukey 0.5 up to level 5, subdivided into up to 2 parts at 6 and 7, 3 at 8).
    /// <see cref="FlacWindow.Parse"/> reads the flac tool's notation.
    /// </summary>
    public IReadOnlyList<FlacWindow>? Windows { get; init; }
    /// <summary>How many orders of each window are tried out, the best ones by an estimate (1..32; from the highest order on: all); null: the level's (1 at 3 and 4, 2 at 6, 3 at 7, 4 at 5 and 8).</summary>
    public int? OrdersPerWindow { get; init; }
    /// <summary>Least Rice partition order (0..15), as far as the block size and the predictor allow; null: 0.</summary>
    public int? MinPartitionOrder { get; init; }
    /// <summary>Highest Rice partition order (0..15), as far as the block size allows: up to 2^order parameters per channel and frame; null: the level's (4, 4, 6, 6, 6, 8, 8, 8, 8).</summary>
    public int? MaxPartitionOrder { get; init; }
    /// <summary>At least one bit a sample in every frame, also in silence, which else takes a few bytes: for streams whose players expect data all the time.</summary>
    public bool LimitMinBitrate { get; init; }
    /// <summary>
    /// Refuse settings outside FLAC's streamable subset (RFC 9639, section 7): blocks of at most 16384 samples, up to 48 kHz at most 4608 and orders up to 12, partition orders up to 8, a sample
    /// rate and bits per sample that a frame's header can state, no unusual channel layout. The levels stay inside it.
    /// </summary>
    public bool StreamableSubset { get; init; }
    /// <summary>Decode the file again and compare the MD5 of the samples; a difference throws <see cref="InvalidOperationException"/>.</summary>
    public bool Verify { get; init; }
    /// <summary>Stereo decorrelation (two channels only).</summary>
    public FlacChannelMode ChannelMode { get; init; } = FlacChannelMode.Auto;
    /// <summary>Bytes of the PADDING block (0: no PADDING block).</summary>
    public int Padding { get; init; } = 8192;
    /// <summary>The VORBIS_COMMENT vendor string.</summary>
    public string Vendor { get; init; } = "ffmpeg";
    /// <summary>VORBIS_COMMENT fields, written in order as "KEY=value".</summary>
    public IReadOnlyList<KeyValuePair<string, string>>? Tags { get; init; }
    /// <summary>
    /// WAVEFORMATEXTENSIBLE channel mask of the input. When it differs from FLAC's default layout for the channel count
    /// it is recorded as the WAVEFORMATEXTENSIBLE_CHANNEL_MASK tag (after <see cref="Tags"/>).
    /// </summary>
    public int? ChannelMask { get; init; }
    /// <summary>Samples (per channel) between the points of a seek table, from the start on; null: none. The points are the frames that hold these samples. The flac tool puts one every ten seconds.</summary>
    public long? SeekPointInterval { get; init; }
    /// <summary>Samples (per channel, from 0) that get a point in the seek table, in any order, together with <see cref="SeekPointInterval"/>'s.</summary>
    public IReadOnlyList<long>? SeekPoints { get; init; }
    /// <summary>Unused entries at the end of the seek table, room for points added later.</summary>
    public int SeekPlaceholders { get; init; }
    /// <summary>Pictures to put into the file.</summary>
    public IReadOnlyList<FlacPicture>? Pictures { get; init; }
    /// <summary>A cue sheet to put into the file.</summary>
    public FlacCueSheet? CueSheet { get; init; }
    /// <summary>Applications' own blocks to put into the file.</summary>
    public IReadOnlyList<FlacApplication>? Applications { get; init; }
}

public sealed partial class FlacEncoderGpu
{
    private StreamKernels? _stream;

    /// <summary>The stream encoder's kernels and tables, loaded on first use.</summary>
    private sealed class StreamKernels : IDisposable
    {
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> Window = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>> WindowEnergy = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int> Prep = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> Windowed = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int, int, int> Autocorr = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<long>, ArrayView<double>, ArrayView<double>, ArrayView<long>, int> Lpc = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<double>, ArrayView<double>, ArrayView<long>, ArrayView<int>, int> Quant = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int, int, int> PartSum = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<long>, ArrayView<int>, int, int, int> PredCost = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int> Choose = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> Residual = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int> Rice = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<long>, int> Subframe = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int> FrameSize = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<long>, int> Offsets = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, ArrayView<byte>, int> WriteFrame = null!;
        public Action<Index1D, ArrayView<long>, ArrayView<uint>, ArrayView<byte>, int> Patch = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<byte>, int, int, long> SeekPoints = null!;
        public Action<Index1D, ArrayView<byte>, ArrayView<byte>, long> Copy = null!;
        public FlacMd5Gpu Md5 = null!;
        public readonly MemoryBuffer1D<int, Stride1D.Dense> Crc;

        /// <summary>Tables only; <see cref="LoadAsync"/> loads the kernels.</summary>
        public StreamKernels(Accelerator a)
        {
            Crc = a.Allocate1D<int>(512);
            Crc.View.CopyFromCPU(K.BuildCrcTables());
        }

        /// <summary>Load every kernel (awaited loads: each compile yields to the browser's event loop first).</summary>
        public async Task LoadAsync(Accelerator a)
        {
            // The window and LPC analysis compute in double and must round as IEEE-754 binary64 to pick the same coefficients
            // (so the same file) on every backend. WebGPU / WebGL emulate f64: these kernels compile with ILGPU's bit-exact
            // Ieee emulation. The loads run together, so each opens the scope inside its own load (the scope follows the
            // async flow; the others never see it; native-f64 backends ignore it).
            await KernelLoadBatch.TogetherAsync(a,
                async () => { using (F64EmulationScope.Use(F64EmulationMode.Ieee)) Window = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(K.WindowKernel); },
                async () => { using (F64EmulationScope.Use(F64EmulationMode.Ieee)) Lpc = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<long>, ArrayView<double>, ArrayView<double>, ArrayView<long>, int>(K.LpcKernel); },
                async () => { using (F64EmulationScope.Use(F64EmulationMode.Ieee)) Quant = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<double>, ArrayView<double>, ArrayView<long>, ArrayView<int>, int>(K.QuantKernel); },
                async () => WindowEnergy = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>>(K.WindowEnergyKernel),
                async () => Prep = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int>(K.PrepKernel),
                async () => Windowed = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(K.WindowedKernel),
                async () => Autocorr = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int, int, int>(K.AutocorrKernel),
                async () => PartSum = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int, int, int>(K.PartSumKernel),
                async () => PredCost = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<long>, ArrayView<int>, int, int, int>(K.PredCostKernel),
                async () => Choose = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int>(K.ChooseKernel),
                async () => Residual = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(K.ResidualKernel),
                async () => Rice = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int>(K.RiceKernel),
                async () => Subframe = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<long>, int>(K.SubframeKernel),
                async () => FrameSize = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int>(K.FrameSizeKernel),
                async () => Offsets = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<long>, int>(K.OffsetsKernel),
                async () => WriteFrame = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, ArrayView<byte>, int>(K.WriteFrameKernel),
                async () => Patch = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<uint>, ArrayView<byte>, int>(K.PatchStreamInfoKernel),
                async () => SeekPoints = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<byte>, int, int, long>(K.SeekPointsKernel),
                async () => Copy = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, long>(K.CopyBytesKernel),
                async () => Md5 = await FlacMd5Gpu.CreateAsync(a));
        }

        public void Dispose()
        {
            Crc.Dispose();
        }
    }

    private Task<StreamKernels>? _streamLoad;

    /// <summary>The stream encoder's kernels, loaded once on first use (awaited, so a browser page keeps running).</summary>
    private Task<StreamKernels> KernelsAsync()
    {
        if (_streamLoad == null || _streamLoad.IsFaulted || _streamLoad.IsCanceled) _streamLoad = KernelLoadBatch.RunAsync(_accelerator, LoadStreamKernelsAsync);
        return _streamLoad;
    }

    private async Task<StreamKernels> LoadStreamKernelsAsync()
    {
        var k = new StreamKernels(_accelerator);
        try { await k.LoadAsync(_accelerator); }
        catch { k.Dispose(); throw; }
        return _stream = k;
    }

    /// <summary>Per level: block duration (ms), highest fixed order, highest LPC order (0: none), highest Rice partition order, parts of the subdivided window, orders tried out per window.</summary>
    private static readonly (int Ms, int Fixed, int Lpc, int Po, int Parts, int Orders)[] Levels =
    {
        (27, 3, 0, 4, 1, 1), (27, 4, 0, 4, 1, 1), (27, 4, 0, 6, 1, 1),
        (105, 4, 6, 6, 1, 1), (105, 4, 8, 6, 1, 1), (105, 4, 8, 8, 1, 4), (105, 4, 10, 8, 2, 2), (105, 4, 12, 8, 2, 3), (105, 4, 12, 8, 3, 4),
    };

    private static readonly int[] HeaderBlockSizes = { 192, 256, 512, 576, 1024, 1152, 2048, 2304, 4096, 4608, 8192, 16384, 32768 };

    /// <summary>The block size a level uses at a sample rate (see the file header).</summary>
    public static int LevelBlockSize(int compressionLevel, int sampleRate)
    {
        if (compressionLevel is < 0 or > 8) throw new ArgumentOutOfRangeException(nameof(compressionLevel), "FLAC compression levels are 0..8.");
        long target = (long)sampleRate * Levels[compressionLevel].Ms / 1000;
        int cap = sampleRate <= 48000 ? 4608 : 16384;
        int best = 192;
        foreach (int b in HeaderBlockSizes)
            if (b <= target && b <= cap && b > best) best = b;
        return best;
    }

    private static int RateCode(int rate) => rate switch
    {
        88200 => 1, 176400 => 2, 192000 => 3, 8000 => 4, 16000 => 5, 22050 => 6, 24000 => 7, 32000 => 8, 44100 => 9,
        48000 => 10, 96000 => 11,
        _ when rate % 1000 == 0 && rate / 1000 <= 255 => 12,
        _ when rate <= 65535 => 13,
        _ when rate % 10 == 0 && rate / 10 <= 65535 => 14,
        _ => 0,
    };

    private static int BpsCode(int bps) => bps switch { 8 => 1, 12 => 2, 16 => 4, 20 => 5, 24 => 6, 32 => 7, _ => 0 };

    /// <summary>The validated encode parameters, the metadata blocks and the frames of the seek table's points.</summary>
    private sealed record Plan(int Channels, int Rate, int Bps, long Samples, int Block, int Frames, int LastN, FlacEncodeOptions Options,
        int Stereo, int Cands, int MaxFixed, int MaxLpc, int MinPo, int MaxPo, List<FlacWindow.Row> Windows, int PerWindow,
        List<(int Type, byte[] Contents)> Blocks, byte[] Header, int[] SeekFrames, long Bound)
    {
        /// <summary>Where the seek table's points start in the file (it is the first block behind STREAMINFO).</summary>
        public const int SeekTableAt = 4 + 4 + 34 + 4;
    }

    private static Plan MakePlan(long interleavedLength, int channels, int sampleRate, int bitsPerSample, FlacEncodeOptions? options)
    {
        var o = options ?? new FlacEncodeOptions();
        ArgumentOutOfRangeException Out(string what) => new(nameof(options), what);
        if (channels is < 1 or > 8) throw new ArgumentOutOfRangeException(nameof(channels), "FLAC carries 1..8 channels.");
        if (sampleRate is < 1 or > 1048575) throw new ArgumentOutOfRangeException(nameof(sampleRate), "FLAC sample rates are 1..1048575 Hz.");
        if (bitsPerSample is < 4 or > 32) throw new ArgumentOutOfRangeException(nameof(bitsPerSample), "FLAC carries 4..32 bits per sample.");
        if (o.CompressionLevel is < 0 or > 8) throw Out("FLAC compression levels are 0..8.");
        if (o.BlockSize is < 16 or > 65535) throw Out("FLAC block sizes are 16..65535.");
        if (o.MaxLpcOrder is < 0 or > 32) throw Out("FLAC's orders of linear prediction are 0..32.");
        if (o.CoefficientPrecision is < 5 or > 15) throw Out("The coefficients' precision is 5..15 bits.");
        if (o.OrdersPerWindow is < 1 or > 32) throw Out("The orders to try out per window are 1..32.");
        if (o.MinPartitionOrder is < 0 or > 15 || o.MaxPartitionOrder is < 0 or > 15) throw Out("FLAC's Rice partition orders are 0..15.");
        if (o.Padding is < 0 or > FlacBlocks.MaxLength) throw Out("Padding is 0..16777215 bytes.");
        if (o.SeekPlaceholders is < 0 or > FlacBlocks.MaxLength / 18) throw Out($"A seek table holds up to {FlacBlocks.MaxLength / 18} points.");
        if (o.SeekPointInterval is < 1) throw Out("The distance between seek points is at least one sample.");
        if (interleavedLength % channels != 0)
            throw new ArgumentException($"{interleavedLength} interleaved samples is not a multiple of {channels} channels.");
        long samples = interleavedLength / channels;
        if (samples >= 1L << 36) throw new ArgumentException("FLAC streams hold fewer than 2^36 samples per channel.");
        var level = Levels[o.CompressionLevel];
        int block = o.BlockSize ?? LevelBlockSize(o.CompressionLevel, sampleRate);
        int maxLpc = o.MaxLpcOrder ?? level.Lpc;
        int maxPo = o.MaxPartitionOrder ?? Math.Max(level.Po, o.MinPartitionOrder ?? 0);
        int minPo = o.MinPartitionOrder ?? 0;
        if (minPo > maxPo) throw Out($"The least partition order ({minPo}) is above the highest ({maxPo}).");
        if (o.StreamableSubset)
        {
            string? outside = null;
            if (RateCode(sampleRate) == 0) outside = $"a frame's header cannot state {sampleRate} Hz";
            else if (BpsCode(bitsPerSample) == 0) outside = $"a frame's header cannot state {bitsPerSample} bits per sample";
            else if (block > (sampleRate <= 48000 ? 4608 : 16384)) outside = $"blocks of {block} samples at {sampleRate} Hz";
            else if (sampleRate <= 48000 && maxLpc > 12) outside = $"linear prediction of order {maxLpc} at {sampleRate} Hz";
            else if (maxPo > 8) outside = $"partition order {maxPo}";
            else if (FlacBlocks.NeedsMask(channels, o.ChannelMask)) outside = $"channel mask 0x{o.ChannelMask:x} for {channels} channels";
            if (outside != null) throw new ArgumentException($"Outside FLAC's streamable subset: {outside}.");
        }
        var windows = FlacWindow.Rows(o.Windows ?? [FlacWindow.SubdivideTukey(level.Parts)]);
        // where LPC comes in only by the option, the levels without it try the best order
        int perWindow = Math.Min(o.OrdersPerWindow ?? level.Orders, Math.Max(1, maxLpc));
        long frames64 = (samples + block - 1) / block;
        if (frames64 > int.MaxValue) throw new ArgumentException("Too many frames.");
        int frames = (int)frames64;
        int lastN = frames == 0 ? block : (int)(samples - (long)(frames - 1) * block);
        int stereo = -1;
        if (channels == 2)
            stereo = o.ChannelMode switch
            {
                FlacChannelMode.Auto => 0, FlacChannelMode.LeftSide => 1, FlacChannelMode.RightSide => 2, FlacChannelMode.MidSide => 3,
                _ => -1,
            };
        int cands = stereo >= 0 ? 4 : channels;

        // metadata blocks (RFC 9639 section 8)
        int[] seekFrames = SeekFrames(o, samples, block);
        var blocks = FlacBlocks.Of(o, channels, seekFrames.Length);
        // STREAMINFO: frame sizes (bytes 12..17 of the file) and MD5 (26..41) are patched by PatchStreamInfoKernel
        var info = new List<byte>(34) { (byte)(block >> 8), (byte)block, (byte)(block >> 8), (byte)block, 0, 0, 0, 0, 0, 0 };
        ulong packed = ((ulong)sampleRate << 44) | ((ulong)(channels - 1) << 41) | ((ulong)(bitsPerSample - 1) << 36) | (ulong)samples;
        for (int i = 7; i >= 0; i--) info.Add((byte)(packed >> (8 * i)));
        info.AddRange(new byte[16]);
        var header = new List<byte>("fLaC"u8.ToArray());
        FlacBlocks.Append(header, FlacBlocks.StreamInfo, last: false, info.ToArray());
        for (int b = 0; b < blocks.Count; b++) FlacBlocks.Append(header, blocks[b].Type, last: b == blocks.Count - 1, blocks[b].Contents);

        // the frames can never be larger than this: every subframe is at most its verbatim coding
        long FrameBound(long n) => 16 + 2 + 1 + (channels * (8 + n * (bitsPerSample + 1)) + 7) / 8;
        long bound = header.Count;
        // a constant subframe that has to take a bit a sample can be larger than its verbatim coding only below 4 samples
        if (frames > 0) bound += (frames - 1) * FrameBound(block) + FrameBound(lastN) + 8;
        return new Plan(channels, sampleRate, bitsPerSample, samples, block, frames, lastN, o, stereo, cands, level.Fixed, maxLpc, minPo, maxPo, windows, perWindow,
            blocks, header.ToArray(), seekFrames, bound);
    }

    /// <summary>The frames that get a seek point, ascending, each once.</summary>
    private static int[] SeekFrames(FlacEncodeOptions o, long samples, int block)
    {
        var frames = new SortedSet<int>();
        foreach (long s in o.SeekPoints ?? [])
        {
            if (s < 0) throw new ArgumentException($"A seek point at sample {s}.");
            if (s < samples) frames.Add((int)(s / block));    // points behind the end are left out, as in libFLAC
        }
        if (o.SeekPointInterval is { } step)
        {
            // an interval below the block size: every frame
            step = Math.Max(step, block);
            if (samples / step >= FlacBlocks.MaxLength / 18) throw new ArgumentException($"Seek points every {step} samples are more than a seek table holds.");
            for (long s = 0; s < samples; s += step) frames.Add((int)(s / block));
        }
        return frames.ToArray();
    }

    /// <summary>
    /// Compile and load every kernel the stream encoder uses (encodes a short built-in stereo signal at level 8), so the
    /// first real encode does not wait for them. On browser backends the first compile of the shaders can take tens of
    /// seconds; call this early.
    /// </summary>
    public async Task WarmUpAsync()
    {
        // a deterministic 2-channel test signal: two tones plus a little integer noise
        const int n = 6000;
        var pcm = new int[n * 2];
        uint seed = 12345;
        for (int i = 0; i < n; i++)
        {
            seed = seed * 1664525 + 1013904223;
            int noise = (int)(seed >> 26) - 32;
            pcm[2 * i] = (int)(8000 * Math.Sin(i * 0.0627)) + noise;
            pcm[2 * i + 1] = (int)(6000 * Math.Sin(i * 0.0411 + 1)) - noise;
        }
        await EncodeAsync(pcm, 2, 44100, 16, new FlacEncodeOptions { CompressionLevel = 8 });
    }

    /// <summary>
    /// Encode interleaved integer PCM (channel 0[0], channel 1[0], ...; each sample in the signed
    /// <paramref name="bitsPerSample"/>-bit range) to a complete FLAC file.
    /// </summary>
    /// <exception cref="ArgumentException">A sample is outside the bit range, or a parameter is invalid.</exception>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<int> interleaved, int channels, int sampleRate, int bitsPerSample,
        FlacEncodeOptions? options = null)
    {
        var plan = MakePlan(interleaved.Length, channels, sampleRate, bitsPerSample, options);
        using var input = _accelerator.Allocate1D<int>(Math.Max(1, interleaved.Length));
        if (interleaved.Length > 0)
            input.View.SubView(0, interleaved.Length).CopyFromCPU(ref MemoryMarshal.GetReference(interleaved.Span), interleaved.Length);
        using var output = _accelerator.Allocate1D<byte>(plan.Bound);
        long length = await EncodeCoreAsync(input.View, plan, output.View);
        return await DeviceTransfer.DownloadAsync(output.View, length);
    }

    /// <summary>
    /// Encode interleaved integer PCM held in a JS Int32Array to a FLAC file in a new Uint8Array (the samples and the file
    /// never enter the .NET heap); the caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(Int32Array interleaved, int channels, int sampleRate, int bitsPerSample,
        FlacEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(interleaved);
        long count = interleaved.ByteLength / sizeof(int);
        var plan = MakePlan(count, channels, sampleRate, bitsPerSample, options);
        using var input = _accelerator.Allocate1D<int>(Math.Max(1, count));
        if (count > 0) DeviceTransfer.Upload(input.View, interleaved);
        using var output = _accelerator.Allocate1D<byte>(plan.Bound);
        long length = await EncodeCoreAsync(input.View, plan, output.View);
        return await DeviceTransfer.DownloadUint8ArrayAsync(output.View, length);
    }

    /// <summary>
    /// Encode interleaved integer PCM already on the accelerator into <paramref name="output"/> (the file starts at its
    /// first byte; bytes past the file are not touched). Returns the file's length.
    /// </summary>
    /// <exception cref="ArgumentException"><paramref name="output"/> is smaller than the file (the message gives the size), a
    /// sample is outside the bit range, or a parameter is invalid.</exception>
    public async Task<int> EncodeAsync(ArrayView1D<int, Stride1D.Dense> interleaved, int channels, int sampleRate, int bitsPerSample,
        ArrayView1D<byte, Stride1D.Dense> output, FlacEncodeOptions? options = null)
    {
        var plan = MakePlan(interleaved.Length, channels, sampleRate, bitsPerSample, options);
        if (output.Length >= plan.Bound)
            return checked((int)await EncodeCoreAsync(interleaved, plan, output));
        // the file's size is known only once the frames are coded: code into a buffer that always fits, then copy
        using var work = _accelerator.Allocate1D<byte>(plan.Bound);
        long length = await EncodeCoreAsync(interleaved, plan, work.View);
        if (length > output.Length)
            throw new ArgumentException($"The FLAC file is {length} bytes; the output view holds {output.Length}.", nameof(output));
        var k = await KernelsAsync();
        var pacer = new LaunchPacer(_accelerator);
        const int CopyChunk = 1 << 22;
        for (long first = 0; first < length; first += CopyChunk)
        {
            k.Copy((int)Math.Min(CopyChunk, length - first), work.View, output, first);
            await pacer.LaunchedAsync();
        }
        await _accelerator.SynchronizeAsync();
        return (int)length;
    }

    /// <summary>Encode into <paramref name="target"/> (at least plan.Bound bytes); returns the file length. <paramref name="starts"/>: gets where each frame starts, counted from
    /// the first one.</summary>
    private async Task<long> EncodeCoreAsync(ArrayView1D<int, Stride1D.Dense> input, Plan plan,
        ArrayView1D<byte, Stride1D.Dense> target, ArrayView1D<long, Stride1D.Dense>? starts = null)
    {
        var a = _accelerator;
        var k = await KernelsAsync();
        int maxLpc = plan.Frames > 0 ? plan.MaxLpc : 0;
        int rowCount = maxLpc > 0 ? plan.Windows.Count : 0;
        int slots = rowCount * plan.PerWindow;
        int preds = K.Fixed + slots;
        int cands = plan.Cands, block = plan.Block;
        int lags = maxLpc + 1;
        int maxParts = 1 << Math.Max(FinestPo(block, plan.MaxPo), FinestPo(plan.LastN, plan.MaxPo));
        int subInts = K.SCoef + maxLpc + maxParts;
        // frames per chunk, so that no launch is long; with many predictors to try, fewer
        long perFrame = (long)cands * preds * (maxLpc + K.QExtra);
        int fc = (int)Math.Clamp(Math.Min((1 << 17) / block, WorkEntries / perFrame), 1, 1024);
        fc = Math.Max(1, Math.Min(fc, plan.Frames));

        var p = new int[K.PrmInts];
        p[K.PChannels] = plan.Channels; p[K.PBps] = plan.Bps; p[K.PCands] = cands; p[K.PBlock] = block;
        p[K.PLastN] = plan.LastN; p[K.PFrames] = plan.Frames; p[K.PMaxFixed] = plan.MaxFixed; p[K.PMaxLpc] = maxLpc;
        p[K.PMaxPo] = plan.MaxPo; p[K.PMinPo] = plan.MinPo; p[K.PRateCode] = RateCode(plan.Rate); p[K.PRate] = plan.Rate;
        p[K.PBpsCode] = BpsCode(plan.Bps); p[K.PStereo] = plan.Stereo; p[K.PHeaderLen] = plan.Header.Length; p[K.PPreds] = preds;
        p[K.PMinPrecision] = plan.Options.CoefficientPrecision ?? 5; p[K.PMaxPrecision] = plan.Options.CoefficientPrecision ?? 15;
        p[K.PRows] = rowCount; p[K.PPerRow] = plan.PerWindow; p[K.PParts] = maxParts; p[K.PLimit] = plan.Options.LimitMinBitrate ? 1 : 0;

        // windows and predictors are gone through in passes that fit the working memory
        int subsMax = fc * cands;
        var (rowInts, shapes, direct) = FlacWindow.Tables(plan.Windows, block, plan.LastN);
        int windowPass = (int)Math.Clamp(WorkEntries / ((long)subsMax * block), 1, direct);
        int predPass = (int)Math.Clamp(WorkEntries / ((long)subsMax * maxParts), 1, preds);

        using var prm = a.Allocate1D<int>(K.PrmInts);
        prm.View.CopyFromCPU(p);
        using var meta = a.Allocate1D<long>(K.MetaLongs);
        meta.View.CopyFromCPU(new long[] { 0, long.MaxValue, 0, 0 });
        using var sub = a.Allocate1D<int>((long)subsMax * subInts);
        using var lpcQ = a.Allocate1D<int>(Math.Max(1, (long)subsMax * slots * (maxLpc + K.QExtra)));
        using var sums = a.Allocate1D<long>((long)subsMax * predPass * maxParts);
        using var cost = a.Allocate1D<long>((long)subsMax * preds);
        using var costPo = a.Allocate1D<int>((long)subsMax * preds);
        using var residual = a.Allocate1D<int>((long)subsMax * block);
        using var partBits = a.Allocate1D<long>((long)subsMax * maxParts);
        using var subBits = a.Allocate1D<long>(subsMax);
        using var frameInfo = a.Allocate1D<int>((long)fc * K.FrameInts);
        using var offsets = a.Allocate1D<long>(fc);
        using var seekFrames = a.Allocate1D<int>(Math.Max(1, plan.SeekFrames.Length));
        if (plan.SeekFrames.Length > 0) seekFrames.View.CopyFromCPU(plan.SeekFrames);
        // of the linear prediction only
        using var rows = maxLpc > 0 ? a.Allocate1D<int>(rowInts.Length) : null;
        using var win = maxLpc > 0 ? a.Allocate1D<int>((long)rowCount * (block + plan.LastN)) : null;
        using var windowed = maxLpc > 0 ? a.Allocate1D<int>((long)subsMax * windowPass * block) : null;
        using var acf = maxLpc > 0 ? a.Allocate1D<long>((long)subsMax * rowCount * lags) : null;
        using var work = maxLpc > 0 ? a.Allocate1D<double>((long)subsMax * slots * 3 * lags) : null;
        using var reflection = maxLpc > 0 ? a.Allocate1D<double>((long)subsMax * rowCount * (maxLpc + 1)) : null;
        using var estimate = maxLpc > 0 ? a.Allocate1D<long>((long)subsMax * rowCount * maxLpc) : null;
        using var md5 = a.Allocate1D<uint>(FlacMd5Gpu.Size);

        DeviceTransfer.Upload(target, plan.Header);
        // an empty input still needs a bindable view (no kernel reads it: no frames, MD5 of zero bytes)
        using var empty = input.Length == 0 ? a.Allocate1D<int>(1) : null;
        var inView = empty != null ? empty.View : input;
        var pacer = new LaunchPacer(a);
        using var energy = maxLpc > 0 ? a.Allocate1D<long>(rowCount * 2) : null;
        using var shape = maxLpc > 0 && plan.Windows.Any(w => w.Kind == K.KShape) ? a.Allocate1D(shapes) : null;
        if (maxLpc > 0)
        {
            rows!.View.CopyFromCPU(rowInts);
            int values = rowCount * (block + plan.LastN);
            k.Window(values, win!.View, prm.View, rows.View);
            await pacer.LaunchedAsync();
            if (shape != null)
            {
                var formulas = KernelLoadBatch.Keep(a, "FlacEncoder.Shape", await KernelLoadBatch.RunAsync(a, async () =>
                {
                    using (F64EmulationScope.Use(F64EmulationMode.Ieee))
                        return await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<double>>(K.ShapeKernel);
                }));
                formulas(values, win.View, prm.View, rows.View, shape.View);
                await pacer.LaunchedAsync();
            }
            k.WindowEnergy(rowCount * 2, win.View, prm.View, energy!.View);
            await pacer.LaunchedAsync();
        }
        int seekDone = 0;
        for (int first = 0; first < plan.Frames; first += fc)
        {
            int count = Math.Min(fc, plan.Frames - first);
            int subs = count * cands;
            k.Prep(subs, inView, prm.View, sub.View, meta.View, first);
            await pacer.LaunchedAsync();
            if (maxLpc > 0)
            {
                for (int w = 0; w < direct; w += windowPass)
                {
                    int windows = Math.Min(windowPass, direct - w);
                    k.Windowed(subs * windows * block, inView, prm.View, sub.View, win!.View, rows!.View, windowed!.View, first, w, windows);
                    await pacer.LaunchedAsync();
                    k.Autocorr(subs * windows * lags, prm.View, rows.View, windowed.View, acf!.View, first, w, windows);
                    await pacer.LaunchedAsync();
                }
                k.Lpc(subs * rowCount, prm.View, sub.View, rows!.View, energy!.View, acf!.View, work!.View, reflection!.View, estimate!.View, first);
                await pacer.LaunchedAsync();
                k.Quant(subs * slots, prm.View, rows.View, acf.View, work.View, reflection.View, estimate.View, lpcQ.View, first);
                await pacer.LaunchedAsync();
            }
            // without LPC (levels 0..2) only the fixed predictors, which never read lpcQ
            for (int pred = 0; pred < preds; pred += predPass)
            {
                int tried = Math.Min(predPass, preds - pred);
                k.PartSum(subs * tried * maxParts, inView, prm.View, sub.View, lpcQ.View, sums.View, first, pred, tried);
                await pacer.LaunchedAsync();
                k.PredCost(subs * tried, prm.View, sub.View, lpcQ.View, sums.View, cost.View, costPo.View, first, pred, tried);
                await pacer.LaunchedAsync();
            }
            k.Choose(subs, prm.View, sub.View, lpcQ.View, cost.View, costPo.View, first);
            await pacer.LaunchedAsync();
            k.Residual(subs * block, inView, prm.View, sub.View, residual.View, first);
            await pacer.LaunchedAsync();
            k.Rice(subs * maxParts, prm.View, sub.View, residual.View, partBits.View, first);
            await pacer.LaunchedAsync();
            k.Subframe(subs, prm.View, sub.View, partBits.View, subBits.View, first);
            await pacer.LaunchedAsync();
            k.FrameSize(count, prm.View, sub.View, subBits.View, frameInfo.View, first);
            await pacer.LaunchedAsync();
            k.Offsets(1, frameInfo.View, offsets.View, meta.View, count);
            await pacer.LaunchedAsync();
            if (starts is { } all) all.SubView(first, count).CopyFrom(offsets.View.SubView(0, count));
            k.WriteFrame(count, inView, prm.View, sub.View, residual.View, frameInfo.View, offsets.View, k.Crc.View, target, first);
            await pacer.LaunchedAsync();
            int points = 0;
            while (seekDone + points < plan.SeekFrames.Length && plan.SeekFrames[seekDone + points] < first + count) points++;
            if (points > 0)
            {
                k.SeekPoints(points * 18, prm.View, seekFrames.View, offsets.View, target, first, seekDone, Plan.SeekTableAt);
                await pacer.LaunchedAsync();
                seekDone += points;
            }
        }

        // MD5 of the samples (little-endian, ceil(bits / 8) bytes each, interleaved)
        int bytesPerSample = (plan.Bps + 7) / 8;
        long totalBytes = plan.Samples * plan.Channels * bytesPerSample;
        await k.Md5.RunAsync(inView, md5.View, bytesPerSample, totalBytes, pacer);
        k.Patch(1, meta.View, md5.View, target, plan.Frames);
        await a.SynchronizeAsync();
        var m = await meta.CopyToHostAsync();
        if (m[K.MRangeError] != 0)
            throw new ArgumentException($"A sample is outside the signed {plan.Bps}-bit range.");
        long length = plan.Header.Length + m[K.MRun];
        if (plan.Options.Verify && plan.Samples > 0)
        {
            using var decoder = new FlacDecoderGpu(a);
            var back = await decoder.DecodeAsync(await DeviceTransfer.DownloadAsync(target, length));
            if (!back.Md5Matches || back.BadFrames != 0 || back.LostSamples != 0 || back.TotalSamplesPerChannel != plan.Samples)
                throw new InvalidOperationException($"The FLAC file does not decode to its source ({back.BadFrames} damaged frames, {back.LostSamples} samples lost, MD5 {(back.Md5Matches ? "right" : "wrong")}).");
        }
        return length;
    }

    /// <summary>Entries of the largest working buffers: the passes over windows and predictors are cut to it.</summary>
    private const long WorkEntries = 1 << 22;

    /// <summary>The finest Rice partition order for a block of <paramref name="n"/> samples (n divisible by 2^order).</summary>
    private static int FinestPo(int n, int maxPo) => Math.Min(maxPo, System.Numerics.BitOperations.TrailingZeroCount(n));
}
