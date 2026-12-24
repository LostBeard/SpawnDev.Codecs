// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// BC7 block encoder on the accelerator: a port of bc7enc (Richard Geldreich, Jr., MIT or public domain; bc7enc_rdo's version, whose defaults give the blocks of the copy that etcpak
// 0.9.15 builds) with all its settings (Bc7EncodeOptions): modes 6 and 1 for opaque blocks, 6 (RGBA), 5 (separate alpha) and 7 for blocks with alpha. Each mode is one launch, one
// thread per block, in bc7enc's order; it keeps its result as the block's best (40 packed bytes) when it is strictly better, comparing as bc7enc does (the error rounded through a
// float times the mode's weight), and is skipped once the best error is 0. A last launch packs the 16 bytes, one thread per output word. bc7enc stops a mode 1 / 7 search early once it
// cannot win; finishing it changes no choice.
// The arithmetic is bc7enc's float arithmetic step by step, each step rounded as IEEE 754 says on every backend (ExactFloat), so the blocks are bc7enc's everywhere.

using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using static SpawnDev.Codecs.ExactFloat;

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>The BC7 encode launches (used by <see cref="BcnEncoderGpu"/>).</summary>
internal sealed class Bc7EncoderGpu : IDisposable
{
    // ---- int tables ----
    private const int TP2 = 0;                          // 2-subset partitions [64][16]
    private const int TA2 = TP2 + 1024;                 // anchor of subset 1 [64]
    private const int TOrder = TA2 + 64;                // estimator partition order [64]
    private const int TPred = TOrder + 64;              // partition predictors [35] (as int bits)
    private const int TM1 = TPred + 35;                 // mode 1 optimal single colour [256][2]: err | lo << 16 | hi << 24
    private const int TM7 = TM1 + 512;                  // mode 7 optimal single colour [256][hp 2][lp 2]
    private const int TW2 = TM7 + 1024, TW3 = TW2 + 4, TW4 = TW3 + 8;
    private const int TReduced = TW4 + 16;              // mode 6 ends from fewer values [2048]: for the first end | for the second << 8
    private const int TableInts = TReduced + 2048;
    // ---- float tables ----
    private const int FW2 = 0, FW3 = FW2 + 16, FW4 = FW3 + 32;      // least-squares weights x4
    private const int FM1 = FW4 + 64;                   // mode 1 midpoints [64][2]
    private const int FM5 = FM1 + 128;                  // mode 5 midpoints [128]
    private const int FM7 = FM5 + 128;                  // mode 7 midpoints [32][2]
    private const int F255 = FM7 + 64;                  // i / 255 [256]
    private const int FInverse = F255 + 256;            // 1 / n [17]
    private const int FInverse255 = FInverse + 17;      // 1 / (255 n) [17]
    private const int FAxis = FInverse255 + 17;         // the axis of a block without one: perceptual or not, without or with alpha [2][2][4]
    private const int TableFloats = FAxis + 16;

    // ---- the settings (one small buffer for each Bc7EncodeOptions in use) ----
    private const int SFlags = 0, SUber = 1, SPartitions = 2, SWeights = 3, SLastBit = 7, SModes = 8, SSimple = 12, SettingInts = 13;
    private const int Perceptual = 1, TryLeastSquares = 2, Filter = 4, ForceAlpha = 8, Reduced6 = 16, Plain1 = 32, Simple = 64;

    // ---- a mode's candidate (thread-local, unpacked) ----
    private const int CLow0 = 0, CHigh0 = 4, CLow1 = 8, CHigh1 = 12, CPbits = 16, CSel = 20, CASel = 36, CandInts = 52;
    // ---- the block's best so far (scratch, packed) ----
    // 0, 1: its weighted error (low, high word); 2: mode | partition << 4 | p-bits << 10 (subset 0 low, high, subset 1
    // low, high); 3..6: low 0, high 0, low 1, high 1 (r | g << 8 | b << 16 | a << 24); 7, 8: colour selectors (4 bits
    // each); 9: alpha selectors (2 bits each).
    private const int BErrLo = 0, BErrHi = 1, BInfo = 2, BEnd = 3, BSel = 7, BASel = 9;
    internal const int BlockInts = 10;

    private readonly MemoryBuffer1D<int, Stride1D.Dense> _ti;
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _tf;
    // Loaded on first use: awaited by WarmUpAsync (each compile yields to the browser's event loop first); the synchronous
    // Encode loads synchronously when nothing has loaded them yet.
    private readonly Accelerator _accelerator;
    // one kernel per mode, in bc7enc's order (6, 1, 5, 7): one program for all four was too large for ANGLE's D3D11 compiler
    // (WebGL on an RTX 2060 PC: an empty link error after ~144 s; ~74 s to compile on an RTX 4070 PC)
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int, int, int, int, int>?[] _modes = new Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int, int, int, int, int>?[4];
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int>? _pack;
    private readonly Dictionary<Bc7EncodeOptions, MemoryBuffer1D<int, Stride1D.Dense>> _settings = new();
    private readonly StageBuffer<int> _scratchA, _scratchB;
    /// <summary>For tests: blocks a launch.</summary>
    internal int? Wave;
    // Threads per block in a mode launch: 1 (it stores the whole best), or BlockInts where a thread may store only its
    // own element (WebGL): thread j of a block computes the same candidate and stores int j.
    private readonly int _lanes;

    public Bc7EncoderGpu(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _lanes = accelerator.Device.Satisfies(new AcceleratorRequirements { RequiresScatterStores = true }) ? 1 : BlockInts;
        _ti = accelerator.Allocate1D<int>(TableInts);
        _tf = accelerator.Allocate1D<float>(TableFloats);
        BuildTables(out int[] ti, out float[] tf);
        _ti.View.CopyFromCPU(ti);
        _tf.View.CopyFromCPU(tf);
        _scratchA = new(accelerator);
        _scratchB = new(accelerator);
    }

    private const int Kinds = 4;
    /// <summary>The modes in bc7enc's order.</summary>
    private static readonly Bc7Modes[] Order = { Bc7Modes.Mode6, Bc7Modes.Mode1, Bc7Modes.Mode5, Bc7Modes.Mode7 };
    private static bool Uses(Bc7EncodeOptions options, int which)
        => options.Modes.HasFlag(Order[which]) && (which != 1 || (options.MaxPartitions > 0 && !options.ForceAlpha));

    /// <summary>Compile and load the kernels these settings need, awaited (call before the synchronous <see cref="Encode"/> in a browser).</summary>
    public Task WarmUpAsync(Bc7EncodeOptions options)
    {
        var loads = new List<Func<Task>>();
        for (int k = 0; k < Kinds; k++)
        {
            int which = k;
            // started together: a browser compiles the programs side by side
            if (Uses(options, which) && _modes[which] == null)
                loads.Add(async () => _modes[which] = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int, int, int, int, int>(KernelOf(which)));
        }
        if (_pack == null) loads.Add(async () => _pack = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int>(PackKernel));
        return loads.Count == 0 ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(_accelerator, loads.ToArray());
    }

    private static Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int, int, int, int, int> KernelOf(int which)
        => which switch { 0 => Mode6Kernel, 1 => Mode1Kernel, 2 => Mode5Kernel, _ => Mode7Kernel };

    private void Load(Bc7EncodeOptions options)
    {
        using var loads = KernelLoadBatch.Scope(_accelerator);
        for (int which = 0; which < Kinds; which++)
            if (Uses(options, which))
                _modes[which] ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int, int, int, int, int>(KernelOf(which));
        _pack ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int>(PackKernel);
    }

    /// <summary>The settings as the kernels read them. A buffer is never written again: launches that are still queued may read it.</summary>
    private ArrayView<int> SettingsOf(Bc7EncodeOptions o)
    {
        if (!_settings.TryGetValue(o, out var buffer))
        {
            var s = new int[SettingInts];
            s[SFlags] = (o.Perceptual ? Perceptual : 0) | (o.LeastSquares ? TryLeastSquares : 0) | (o.FilterPartitions ? Filter : 0) | (o.ForceAlpha ? ForceAlpha : 0)
                | (o.FewerMode6Ends ? Reduced6 : 0) | (o.PlainMode1LastBits ? Plain1 : 0) | (o.SimplePartitionWeight != 1 ? Simple : 0);
            s[SUber] = o.UberLevel;
            s[SPartitions] = o.MaxPartitions;
            var (first, second, third, alpha) = o.ScaledWeights();
            s[SWeights] = (int)first;
            s[SWeights + 1] = (int)second;
            s[SWeights + 2] = (int)third;
            s[SWeights + 3] = (int)alpha;
            s[SLastBit] = BitConverter.SingleToInt32Bits(o.LastBitWeight);
            var modes = new[] { o.Mode6Weight, o.Mode1Weight, o.Mode5Weight, o.Mode7Weight };
            for (int k = 0; k < Kinds; k++) s[SModes + k] = BitConverter.SingleToInt32Bits(modes[k]);
            s[SSimple] = BitConverter.SingleToInt32Bits(o.SimplePartitionWeight);
            _settings[o] = buffer = _accelerator.Allocate1D<int>(SettingInts);
            buffer.View.CopyFromCPU(s);
        }
        return buffer.View;
    }

    /// <summary>The tables bc7enc_compress_block_init builds, the static ones, and a few quotients.</summary>
    private static void BuildTables(out int[] ti, out float[] tf)
    {
        ti = new int[TableInts];
        tf = new float[TableFloats];
        for (int i = 0; i < 1024; i++) ti[TP2 + i] = Bc7Tables.Partition2[i];
        for (int i = 0; i < 64; i++) ti[TA2 + i] = Bc7Tables.Anchor2[i];
        for (int i = 0; i < 64; i++) ti[TOrder + i] = Bc7EncTables.SortedPartitionOrder[i];
        for (int i = 0; i < 35; i++) ti[TPred + i] = unchecked((int)Bc7EncTables.PartitionPredictors[i]);
        int[] w2 = { 0, 21, 43, 64 }, w3 = { 0, 9, 18, 27, 37, 46, 55, 64 }, w4 = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };
        w2.CopyTo(ti, TW2);
        w3.CopyTo(ti, TW3);
        w4.CopyTo(ti, TW4);
        Bc7EncTables.Weights2x.CopyTo(tf, FW2);
        Bc7EncTables.Weights3x.CopyTo(tf, FW3);
        Bc7EncTables.Weights4x.CopyTo(tf, FW4);

        // Mode 7 midpoints.
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < 32; i++)
            {
                int vl = ((i << 1) | p) << 2;
                vl |= vl >> 6;
                float lo = vl / 255.0f;
                int vh = ((Math.Min(31, i + 1) << 1) | p) << 2;
                vh |= vh >> 6;
                float hi = vh / 255.0f;
                tf[FM7 + i * 2 + p] = i == 31 ? 1.0f : (lo + hi) / 2.0f;
            }
        // Mode 1 midpoints.
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < 64; i++)
            {
                int vl = ((i << 1) | p) << 1;
                vl |= vl >> 7;
                float lo = vl / 255.0f;
                int vh = ((Math.Min(63, i + 1) << 1) | p) << 1;
                vh |= vh >> 7;
                float hi = vh / 255.0f;
                tf[FM1 + i * 2 + p] = i == 63 ? 1.0f : (lo + hi) / 2.0f;
            }
        // Mode 5 midpoints.
        for (int i = 0; i < 128; i++)
        {
            int vl = i << 1;
            vl |= vl >> 7;
            float lo = vl / 255.0f;
            int vh = Math.Min(127, i + 1) << 1;
            vh |= vh >> 7;
            float hi = vh / 255.0f;
            tf[FM5 + i] = i == 127 ? 1.0f : (lo + hi) / 2.0f;
        }
        // Mode 1 optimal single colour (index 2 of the 3-bit weights).
        for (int c = 0; c < 256; c++)
            for (int lp = 0; lp < 2; lp++)
            {
                int bestErr = ushort.MaxValue, bestLo = 0, bestHi = 0;
                for (int l = 0; l < 64; l++)
                {
                    int low = ((l << 1) | lp) << 1;
                    low |= low >> 7;
                    for (int h = 0; h < 64; h++)
                    {
                        int high = ((h << 1) | lp) << 1;
                        high |= high >> 7;
                        int k = (low * (64 - w3[2]) + high * w3[2] + 32) >> 6;
                        int err = (k - c) * (k - c);
                        if (err < bestErr) { bestErr = err; bestLo = l; bestHi = h; }
                    }
                }
                ti[TM1 + c * 2 + lp] = bestErr | (bestLo << 16) | (bestHi << 24);
            }
        // Mode 7 optimal single colour (index 1 of the 2-bit weights).
        for (int c = 0; c < 256; c++)
            for (int hp = 0; hp < 2; hp++)
                for (int lp = 0; lp < 2; lp++)
                {
                    int bestErr = ushort.MaxValue, bestLo = 0, bestHi = 0;
                    for (int l = 0; l < 32; l++)
                    {
                        int low = ((l << 1) | lp) << 2;
                        low |= low >> 6;
                        for (int h = 0; h < 32; h++)
                        {
                            int high = ((h << 1) | hp) << 2;
                            high |= high >> 6;
                            int k = (low * (64 - w2[1]) + high * w2[1] + 32) >> 6;
                            int err = (k - c) * (k - c);
                            if (err < bestErr) { bestErr = err; bestLo = l; bestHi = h; }
                        }
                    }
                    ti[TM7 + c * 4 + hp * 2 + lp] = bestErr | (bestLo << 16) | (bestHi << 24);
                }
        // Mode 6 ends from fewer values: the 64 that are nearly evenly spread, for a last bit of 0 and of 1.
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < 2048; i++)
            {
                float f = i / 2047.0f, bestErr = 1e+9f;
                int best = 0;
                for (int j = 0; j < 64; j++)
                {
                    int ik = (j * 127 + 31) / 63;
                    float k = ((ik << 1) + p) / 255.0f, e = Math.Abs(k - f);
                    if (e < bestErr)
                    {
                        bestErr = e;
                        best = ik;
                    }
                }
                ti[TReduced + i] |= best << (8 * p);
            }
        for (int i = 0; i < 256; i++) tf[F255 + i] = i / 255.0f;
        for (int n = 1; n <= 16; n++)
        {
            tf[FInverse + n] = 1.0f / (float)n;
            tf[FInverse255 + n] = 1.0f / (float)(n * 255.0f);
        }
        for (int k = 0; k < 4; k++)
        {
            var axis = k < 2 ? new[] { .213f, .715f, .072f, k == 1 ? .715f : 0 } : new[] { 1.0f, 1.0f, 1.0f, k == 3 ? 1.0f : 0 };
            float s = (float)((float)((float)((float)(axis[0] * axis[0]) + (float)(axis[1] * axis[1])) + (float)(axis[2] * axis[2])) + (float)(axis[3] * axis[3]));
            s = 1.0f / MathF.Sqrt(s);
            for (int c = 0; c < 4; c++) tf[FAxis + 4 * k + c] = (float)(axis[c] * s);
        }
    }

    /// <summary>Blocks a launch takes: about as much work at every level, so that none holds the GPU long.</summary>
    private int WaveOf(Bc7EncodeOptions options) => Wave ?? options.UberLevel switch { 0 => 1 << 18, 1 => 1 << 17, 4 => 1 << 15, _ => 1 << 16 };

    /// <summary>Queue the BC7 encode of rgba (width x height, edge pixels repeated) into blocks.</summary>
    public void Encode(ArrayView<byte> rgba, int width, int height, Bc7EncodeOptions options, ArrayView<byte> blocks)
    {
        Load(options);
        foreach (var _ in Launches(rgba, width, height, options, blocks)) { }
    }

    /// <summary><see cref="Encode"/> for a caller that can wait: never more than a few launches are under way.</summary>
    public async Task EncodeAsync(ArrayView<byte> rgba, int width, int height, Bc7EncodeOptions options, ArrayView<byte> blocks)
    {
        await WarmUpAsync(options);
        var pacer = new LaunchPacer(_accelerator);
        foreach (var _ in Launches(rgba, width, height, options, blocks)) await pacer.LaunchedAsync();
    }

    /// <summary>
    /// The launches one after the other: each step of the iterator has made one. The modes run in bc7enc's order, each reading the block's best from one scratch buffer and writing the new
    /// best (its candidate when strictly better, else the old best) to the other, so no launch reads what it writes.
    /// </summary>
    private IEnumerable<int> Launches(ArrayView<byte> rgba, int width, int height, Bc7EncodeOptions options, ArrayView<byte> blocks)
    {
        int all = (width + 3) / 4 * ((height + 3) / 4), wave = WaveOf(options), launches = 0;
        var settings = SettingsOf(options);
        var now = _scratchA.EnsureQueued((long)Math.Min(all, wave) * BlockInts);
        var next = _scratchB.EnsureQueued((long)Math.Min(all, wave) * BlockInts);
        for (int first = 0; first < all; first += wave)
        {
            int count = Math.Min(all - first, wave), nothing = 1;
            for (int which = 0; which < Kinds; which++)
            {
                if (!Uses(options, which)) continue;
                _modes[which]!(count * _lanes, rgba, now, next, settings, _ti.View, _tf.View, nothing, first, width, height, _lanes);
                (now, next) = (next, now);
                nothing = 0;
                yield return ++launches;
            }
            _pack!(count * 4, now, blocks, _ti.View, first);
            yield return ++launches;
        }
    }

    public void Dispose()
    {
        _ti.Dispose();
        _tf.Dispose();
        _scratchA.Dispose();
        _scratchB.Dispose();
        foreach (var settings in _settings.Values) settings.Dispose();
    }

    // ==================================================================
    // Kernels
    // ==================================================================

    /// <summary>A colour as distances are measured: luma and the two chroma differences, or red, green and blue; then alpha.</summary>
    private static void PutColour(ArrayView<int> to, int at, int r, int g, int b, int a, bool perceptual)
    {
        int y = r * 109 + g * 366 + b * 37;
        to[at] = perceptual ? y : r;
        to[at + 1] = perceptual ? (r << 9) - y : g;
        to[at + 2] = perceptual ? (b << 9) - y : b;
        to[at + 3] = a;
    }

    /// <summary>compute_color_distance_rgb(a) of a colour and a pixel, both from <see cref="PutColour"/>; <paramref name="shift"/> is 8 for luma and chroma, else 0.</summary>
    private static uint Distance(ArrayView<int> colours, int at, ArrayView<int> seen, int pixel, int shift, int w0, int w1, int w2, int w3)
    {
        int d0 = (colours[at] - seen[pixel]) >> shift, d1 = (colours[at + 1] - seen[pixel + 1]) >> shift, d2 = (colours[at + 2] - seen[pixel + 2]) >> shift, d3 = colours[at + 3] - seen[pixel + 3];
        return (uint)w0 * (uint)(d0 * d0) + (uint)w1 * (uint)(d1 * d1) + (uint)w2 * (uint)(d2 * d2) + (uint)w3 * (uint)(d3 * d3);
    }

    /// <summary>
    /// The block's pixels (edge pixels repeated) into <paramref name="px"/> (r, g, b, a per pixel), and as distances are measured into <paramref name="seen"/>; true when any alpha is
    /// below 255.
    /// </summary>
    private static bool LoadBlock(ArrayView<byte> rgba, int block, int width, int height, bool perceptual, ArrayView<int> px, ArrayView<int> seen)
    {
        int bw = (width + 3) >> 2;
        int x0 = (block % bw) * 4, y0 = (block / bw) * 4;
        bool alpha = false;
        for (int p = 0; p < 16; p++)
        {
            int x = x0 + (p & 3), y = y0 + (p >> 2);
            if (x >= width) x = width - 1;
            if (y >= height) y = height - 1;
            int o = (y * width + x) * 4, at = p * 4;
            for (int c = 0; c < 4; c++) px[at + c] = rgba[o + c];
            PutColour(seen, at, px[at], px[at + 1], px[at + 2], px[at + 3], perceptual);
            alpha |= px[at + 3] < 255;
        }
        return alpha;
    }

    /// <summary>
    /// <paramref name="lanes"/> threads per block (the launch begins at block <paramref name="first"/> of the picture): the candidate of one mode, which becomes the block's best when its
    /// weighted error is strictly lower than that of the best in <paramref name="prev"/> (bc7enc's choice; <paramref name="nothing"/>: this is the first mode, there is none yet); the
    /// new best goes to <paramref name="next"/>. Opaque blocks try modes 6 and 1, blocks with alpha 6, 5 and 7; once the best error is 0 the later modes are skipped. With one lane a
    /// thread stores the whole best, with BlockInts lanes thread j stores its int j (whose index is the thread's).
    /// </summary>
    private static void Mode6Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int nothing, int first, int width, int height, int lanes) => ModeBody(index, rgba, prev, next, settings, ti, tf, 0, nothing, first, width, height, lanes);

    private static void Mode1Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int nothing, int first, int width, int height, int lanes) => ModeBody(index, rgba, prev, next, settings, ti, tf, 1, nothing, first, width, height, lanes);

    private static void Mode5Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int nothing, int first, int width, int height, int lanes) => ModeBody(index, rgba, prev, next, settings, ti, tf, 2, nothing, first, width, height, lanes);

    private static void Mode7Kernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int nothing, int first, int width, int height, int lanes) => ModeBody(index, rgba, prev, next, settings, ti, tf, 3, nothing, first, width, height, lanes);

    /// <summary>One mode's launch (<paramref name="which"/> a constant in each entry point above, so the others' paths fold away).</summary>
    private static void ModeBody(Index1D index, ArrayView<byte> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> settings, ArrayView<int> ti,
        ArrayView<float> tf, int which, int nothing, int first, int width, int height, int lanes)
    {
        int block = index / lanes;
        int lane = index - block * lanes;
        var px = LocalMemory.Allocate<int>(64);
        var seen = LocalMemory.Allocate<int>(64);
        var idx = LocalMemory.Allocate<int>(16);
        var sel = LocalMemory.Allocate<int>(16);
        var selTemp = LocalMemory.Allocate<int>(16);
        var selBase = LocalMemory.Allocate<int>(16);
        var res = LocalMemory.Allocate<int>(32);     // low[4], high[4], pbits[2] of the best solution; 16..25 a one-colour candidate
        var colours = LocalMemory.Allocate<int>(64); // the colours between two ends, as distances are measured
        var limits = LocalMemory.Allocate<int>(8);   // the partition estimator's thresholds
        var cand = LocalMemory.Allocate<int>(CandInts);
        for (int i = 0; i < CandInts; i++) cand[i] = 0;
        uint z = (uint)(width >> 31);                // the zero that no compiler knows
        int flags = settings[SFlags], w0 = settings[SWeights], w1 = settings[SWeights + 1], w2 = settings[SWeights + 2], w3 = settings[SWeights + 3];
        bool alpha = LoadBlock(rgba, first + block, width, height, (flags & Perceptual) != 0, px, seen) | ((flags & ForceAlpha) != 0);

        // One call site per heavy helper (each is inlined where it is called).
        int mode = which == 0 ? 6 : (which == 1 ? 1 : (which == 2 ? 5 : 7));
        bool active = (which == 0) | ((which == 1) & !alpha) | ((which >= 2) & alpha);
        int b = block * BlockInts;
        ulong best = nothing != 0 ? ulong.MaxValue : BestErr(prev, b);
        bool take = false;
        ulong weighted = 0;
        int part = 0;
        if (active & (best != 0))
        {
            bool partitioned = (mode == 1) | (mode == 7);
            bool cellAlpha = (mode == 7) | ((mode == 6) & alpha);
            if (partitioned) part = EstimatePartition(mode, settings, px, seen, idx, colours, limits, ti, w0, w1, w2, w3);
            ulong total = 0;
            int subsets = partitioned ? 2 : 1;
            for (int subset = 0; subset < subsets; subset++)
            {
                int n = 0;
                for (int i = 0; i < 16; i++)
                    if ((!partitioned) | (ti[TP2 + part * 16 + i] == subset)) { idx[n] = i; n++; }
                total += CellCompression(mode, n, cellAlpha, flags, settings[SUber], Interop.IntAsFloat((uint)settings[SLastBit]), px, seen, idx, sel, selTemp, selBase, res, colours, ti, tf, w0, w1, w2, w3, z);
                StoreCand(cand, res, subset, sel, idx, n);
            }
            if (mode == 5) total += Mode5Alpha(cand, px, sel, tf, w3, settings[SUber] >= 1 ? 3 : 2, z);
            weighted = Weighted(total, Interop.IntAsFloat((uint)settings[SModes + which]), z);
            take = weighted < best;
        }
        for (int j = 0; j < BlockInts; j++)
        {
            if ((lanes == 1) | (j == lane))
            {
                int v;
                if (take) v = BestInt(j, weighted, mode, part, cand);
                else if (nothing != 0) v = j <= BErrHi ? -1 : 0;   // none yet: the largest error there is
                else v = prev[b + j];
                next[b + j] = v;
            }
        }
    }

    /// <summary>Subset <paramref name="subset"/>'s endpoints, p-bits and selectors (at the pixel indices) into the candidate.</summary>
    private static void StoreCand(ArrayView<int> cand, ArrayView<int> res, int subset, ArrayView<int> sel, ArrayView<int> idx, int n)
    {
        int lowAt = subset == 0 ? CLow0 : CLow1, highAt = subset == 0 ? CHigh0 : CHigh1;
        for (int c = 0; c < 4; c++)
        {
            cand[lowAt + c] = res[c];
            cand[highAt + c] = res[4 + c];
        }
        cand[CPbits + subset * 2] = res[8];
        cand[CPbits + subset * 2 + 1] = res[9];
        for (int i = 0; i < n; i++) cand[CSel + idx[i]] = sel[i];
    }

    private static ulong BestErr(ArrayView<int> scratch, int b) => (uint)scratch[b + BErrLo] | ((ulong)(uint)scratch[b + BErrHi] << 32);

    /// <summary>bc7enc's (uint64_t)(err * weight + .5f): the error through a float, and rounded at each step.</summary>
    private static ulong Weighted(ulong err, float weight, uint z) => ToLong(Add(Mul(FromLong(err), weight, z), .5f, z));

    /// <summary>Int j of the candidate packed as the block's best.</summary>
    private static int BestInt(int j, ulong err, int mode, int part, ArrayView<int> cand)
    {
        int v = 0;
        if (j == BErrLo) v = (int)(uint)err;
        else if (j == BErrHi) v = (int)(uint)(err >> 32);
        else if (j == BInfo)
            v = mode | (part << 4) | ((cand[CPbits] | (cand[CPbits + 1] << 1) | (cand[CPbits + 2] << 2) | (cand[CPbits + 3] << 3)) << 10);
        else if (j < BSel)
        {
            int at = (j - BEnd) * 4;
            v = cand[at] | (cand[at + 1] << 8) | (cand[at + 2] << 16) | (cand[at + 3] << 24);
        }
        else if (j < BASel)
        {
            int at = CSel + (j - BSel) * 8;
            for (int i = 0; i < 8; i++) v |= cand[at + i] << (i * 4);
        }
        else
            for (int i = 0; i < 16; i++) v |= cand[CASel + i] << (i * 2);
        return v;
    }

    /// <summary>
    /// handle_alpha_block_mode5's alpha part: the alpha endpoints and 2-bit selectors into the candidate; returns its error. The ends are improved by least squares after each of the
    /// <paramref name="passes"/> but the last.
    /// </summary>
    private static ulong Mode5Alpha(ArrayView<int> cand, ArrayView<int> px, ArrayView<int> trialSel, ArrayView<float> tf, int w3, int passes, uint z)
    {
        int loA = 255, hiA = 0;
        for (int i = 0; i < 16; i++)
        {
            int a = px[i * 4 + 3];
            loA = a < loA ? a : loA;
            hiA = a > hiA ? a : hiA;
        }
        ulong alphaErr = ulong.MaxValue;
        if (loA == hiA)
        {
            alphaErr = 0;
            passes = 0;
            cand[CLow0 + 3] = loA;
            cand[CHigh0 + 3] = hiA;
            for (int i = 0; i < 16; i++) cand[CASel + i] = 0;
        }
        for (int pass = 0; pass < passes; pass++)
        {
            int v0 = loA, v3 = hiA;
            int v1 = (v0 * (64 - 21) + v3 * 21 + 32) >> 6;
            int v2 = (v0 * (64 - 43) + v3 * 43 + 32) >> 6;
            ulong trialErr = 0;
            for (int i = 0; i < 16; i++)
            {
                int a = px[i * 4 + 3];
                int sv = 0;
                int be = Abs(a - v0);
                int e = Abs(a - v1); if (e < be) { be = e; sv = 1; }
                e = Abs(a - v2); if (e < be) { be = e; sv = 2; }
                e = Abs(a - v3); if (e < be) { be = e; sv = 3; }
                trialSel[i] = sv;
                trialErr += (uint)(be * be) * (uint)w3;
            }
            if (trialErr < alphaErr)
            {
                alphaErr = trialErr;
                cand[CLow0 + 3] = loA;
                cand[CHigh0 + 3] = hiA;
                for (int i = 0; i < 16; i++) cand[CASel + i] = trialSel[i];
            }
            if (pass < passes - 1)
            {
                // compute_least_squares_endpoints_a over the 2-bit weights
                float z00 = 0, z10 = 0, z11 = 0, q00 = 0;
                int t = 0;
                for (int i = 0; i < 16; i++)
                {
                    int at = FW2 + trialSel[i] * 4, a = px[i * 4 + 3];
                    z00 = Add(z00, tf[at], z);
                    z10 = Add(z10, tf[at + 1], z);
                    z11 = Add(z11, tf[at + 2], z);
                    q00 = Add(q00, Mul(tf[at + 3], a, z), z);
                    t += a;
                }
                float q10 = Sub(t, q00, z);
                float det = Sub(Mul(z00, z11, z), Mul(z10, z10, z), z);
                if (det != 0.0f) det = Div(1.0f, det);
                float iz00 = Mul(z11, det, z), iz01 = Mul(-z10, det, z), iz11 = Mul(z00, det, z);
                // (bc7enc's out-of-range fallback needs every alpha equal, which has been dealt with.)
                int newLo = ToAlpha(Add(Mul(iz00, q00, z), Mul(iz01, q10, z), z), z), newHi = ToAlpha(Add(Mul(iz01, q00, z), Mul(iz11, q10, z), z), z);
                if (newLo > newHi) { int tmp = newLo; newLo = newHi; newHi = tmp; }
                if ((newLo == loA) & (newHi == hiA)) passes = 0;
                loA = newLo;
                hiA = newHi;
            }
        }
        return alphaErr;
    }

    /// <summary>The nearest of 0 to 255 (and 0 for what an int cannot hold, as on x86).</summary>
    private static int ToAlpha(float v, uint z)
    {
        v = Add(v, .5f, z);
        if ((v < 0.0f) | (v >= 2147483648.0f)) return 0;
        return v >= 255.0f ? 255 : (int)v;
    }

    private static int Abs(int v) => v < 0 ? -v : v;
    private static int Clamp(int v, int lo, int hi) => v < lo ? lo : (v > hi ? hi : v);
    private static float Saturate(float v) => v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);

    /// <summary>vec4F_dot.</summary>
    private static float Dot(float a0, float a1, float a2, float a3, float b0, float b1, float b2, float b3, uint z)
        => Add(Add(Add(Mul(a0, b0, z), Mul(a1, b1, z), z), Mul(a2, b2, z), z), Mul(a3, b3, z), z);

    // ------------------------------------------------------------------
    // color_cell_compression
    // ------------------------------------------------------------------

    /// <summary>
    /// bc7enc's color_cell_compression for mode 1, 5, 6 or 7 over the n pixels px[idx[0 .. n - 1]]: returns the best error,
    /// the selectors in sel[0 .. n - 1] and low / high / p-bits in res[0..9].
    /// </summary>
    private static ulong CellCompression(int mode, int n, bool hasAlpha, int flags, int uber, float lastBit, ArrayView<int> px, ArrayView<int> seen, ArrayView<int> idx, ArrayView<int> sel,
        ArrayView<int> selTemp, ArrayView<int> selBase, ArrayView<int> res, ArrayView<int> colours, ArrayView<int> ti, ArrayView<float> tf, int w0, int w1, int w2, int w3, uint z)
    {
        int numW = mode == 6 ? 16 : (mode == 1 ? 8 : 4);
        bool perceptual = (flags & Perceptual) != 0;
        ulong best = ulong.MaxValue;
        for (int i = 0; i < 10; i++) res[i] = 0;

        // Mode 1 / 7 subsets of one colour take the single-colour tables only.
        bool partitioned = (mode == 1) | (mode == 7);
        bool oneOnly = partitioned;
        int p0 = idx[0] * 4;
        for (int i = 1; i < n; i++)
        {
            int pi = idx[i] * 4;
            bool same = (px[pi] == px[p0]) & (px[pi + 1] == px[p0 + 1]) & (px[pi + 2] == px[p0 + 2]);
            if (mode == 7) same &= px[pi + 3] == px[p0 + 3];
            oneOnly &= same;
        }

        // Mean colour and principal axis.
        int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        for (int i = 0; i < n; i++)
        {
            int pi = idx[i] * 4;
            m0 += px[pi]; m1 += px[pi + 1]; m2 += px[pi + 2]; m3 += px[pi + 3];
        }
        float invN = tf[FInverse + n], invN255 = tf[FInverse255 + n];
        float s0 = Mul(m0, invN, z), s1 = Mul(m1, invN, z), s2 = Mul(m2, invN, z), s3 = Mul(m3, invN, z);
        float mc0 = Saturate(Mul(m0, invN255, z)), mc1 = Saturate(Mul(m1, invN255, z)), mc2 = Saturate(Mul(m2, invN255, z)), mc3 = Saturate(Mul(m3, invN255, z));

        if (!oneOnly)
        {
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (!hasAlpha)
            {
                // the covariances, then three steps of the power method
                float c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
                for (int i = 0; i < n; i++)
                {
                    int pi = idx[i] * 4;
                    float r = Sub(px[pi], s0, z), g = Sub(px[pi + 1], s1, z), b = Sub(px[pi + 2], s2, z);
                    c00 = Add(c00, Mul(r, r, z), z); c01 = Add(c01, Mul(r, g, z), z); c02 = Add(c02, Mul(r, b, z), z);
                    c11 = Add(c11, Mul(g, g, z), z); c12 = Add(c12, Mul(g, b, z), z); c22 = Add(c22, Mul(b, b, z), z);
                }
                a0 = .9f; a1 = 1.0f; a2 = .7f;
                for (int iter = 0; iter < 3; iter++)
                {
                    float r = Add(Add(Mul(a0, c00, z), Mul(a1, c01, z), z), Mul(a2, c02, z), z);
                    float g = Add(Add(Mul(a0, c01, z), Mul(a1, c11, z), z), Mul(a2, c12, z), z);
                    float b = Add(Add(Mul(a0, c02, z), Mul(a1, c12, z), z), Mul(a2, c22, z), z);
                    float m = XMath.Max(XMath.Max(XMath.Abs(r), XMath.Abs(g)), XMath.Abs(b));
                    if (m > 1e-10f)
                    {
                        m = Div(1.0f, m);
                        r = Mul(r, m, z); g = Mul(g, m, z); b = Mul(b, m, z);
                    }
                    a0 = r; a1 = g; a2 = b;
                }
            }
            // With alpha: each pixel turns the axis a little (incremental PCA). The last round, and without alpha the only one, makes it a unit vector.
            for (int i = hasAlpha ? 0 : n; i <= n; i++)
            {
                float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                if (i < n)
                {
                    int pi = idx[i] * 4;
                    c0 = Sub(px[pi], s0, z); c1 = Sub(px[pi + 1], s1, z); c2 = Sub(px[pi + 2], s2, z); c3 = Sub(px[pi + 3], s3, z);
                }
                float n0 = i != 0 ? a0 : c0, n1 = i != 0 ? a1 : c1, n2 = i != 0 ? a2 : c2, n3 = i != 0 ? a3 : c3;
                float ss = Dot(n0, n1, n2, n3, n0, n1, n2, n3, z);
                if (hasAlpha ? ss != 0.0f : ss >= 1e-10f)
                {
                    ss = Div(1.0f, Sqrt(ss));
                    n0 = Mul(n0, ss, z); n1 = Mul(n1, ss, z); n2 = Mul(n2, ss, z); n3 = Mul(n3, ss, z);
                }
                else if (!hasAlpha) { n0 = 0; n1 = 0; n2 = 0; n3 = 0; }
                if (i < n)
                {
                    float c01 = Mul(c0, c1, z), c02 = Mul(c0, c2, z), c03 = Mul(c0, c3, z), c12 = Mul(c1, c2, z), c13 = Mul(c1, c3, z), c23 = Mul(c2, c3, z);
                    a0 = Add(a0, Dot(Mul(c0, c0, z), c01, c02, c03, n0, n1, n2, n3, z), z);
                    a1 = Add(a1, Dot(c01, Mul(c1, c1, z), c12, c13, n0, n1, n2, n3, z), z);
                    a2 = Add(a2, Dot(c02, c12, Mul(c2, c2, z), c23, n0, n1, n2, n3, z), z);
                    a3 = Add(a3, Dot(c03, c13, c23, Mul(c3, c3, z), n0, n1, n2, n3, z), z);
                }
                else { a0 = n0; a1 = n1; a2 = n2; a3 = n3; }
            }
            if (Dot(a0, a1, a2, a3, a0, a1, a2, a3, z) < .5f)
            {
                int at = FAxis + (perceptual ? 0 : 8) + (hasAlpha ? 4 : 0);
                a0 = tf[at]; a1 = tf[at + 1]; a2 = tf[at + 2]; a3 = tf[at + 3];
            }

            float l = 1e+9f, h = -1e+9f;
            for (int i = 0; i < n; i++)
            {
                int pi = idx[i] * 4;
                float d = Dot(Sub(px[pi], s0, z), Sub(px[pi + 1], s1, z), Sub(px[pi + 2], s2, z), Sub(px[pi + 3], s3, z), a0, a1, a2, a3, z);
                l = d < l ? d : l;
                h = d > h ? d : h;
            }
            l = Mul(l, 1.0f / 255.0f, z);
            h = Mul(h, 1.0f / 255.0f, z);
            float lo0 = Saturate(Add(mc0, Mul(a0, l, z), z)), lo1 = Saturate(Add(mc1, Mul(a1, l, z), z)), lo2 = Saturate(Add(mc2, Mul(a2, l, z), z)), lo3 = Saturate(Add(mc3, Mul(a3, l, z), z));
            float hi0 = Saturate(Add(mc0, Mul(a0, h, z), z)), hi1 = Saturate(Add(mc1, Mul(a1, h, z), z)), hi2 = Saturate(Add(mc2, Mul(a2, h, z), z)), hi3 = Saturate(Add(mc3, Mul(a3, h, z), z));
            if (Add(Add(Add(lo0, lo1, z), lo2, z), lo3, z) > Add(Add(Add(hi0, hi1, z), hi2, z), hi3, z))
            {
                float t0 = lo0, t1 = lo1, t2 = lo2, t3 = lo3;
                lo0 = hi0; lo1 = hi1; lo2 = hi2; lo3 = hi3;
                hi0 = t0; hi1 = t1; hi2 = t2; hi3 = t3;
            }

            // Attempt 0: the axis' ends. 1: least squares from the selectors found. 2 to 4 (uber levels): from those with the least one up, the greatest one down, or both. From 5 on:
            // from those stretched, as if they had begun at ly and ended at hy.
            int top = numW - 1, reach = uber >= 4 ? 2 : 1, least = 0, most = 0;
            int end = uber <= 0 ? 2 : (uber == 1 ? 5 : 5 + (reach + 2) * (reach + 2));
            for (int attempt = 0; attempt < end; attempt++)
            {
                bool go = true;
                if (attempt == 1)
                {
                    go = (flags & TryLeastSquares) != 0;
                    for (int i = 0; i < n; i++) selTemp[i] = sel[i];
                }
                else if (attempt >= 2)
                {
                    if (attempt == 2)
                    {
                        least = 16;
                        most = 0;
                        for (int i = 0; i < n; i++)
                        {
                            int s = sel[i];
                            selBase[i] = s;
                            least = s < least ? s : least;
                            most = s > most ? s : most;
                        }
                    }
                    int ly = 0, span = 1;
                    if (attempt >= 5)
                    {
                        int k = attempt - 5, row = k / (reach + 2), hy = k - row * (reach + 2) + top - 1;
                        ly = row - reach;
                        span = hy - ly;
                        go = (ly != 0) | (hy != top);
                        if ((attempt == 5) & (best <= (ulong)((n * 56) >> 4)))
                        {
                            go = false;
                            end = 0;
                        }
                    }
                    for (int i = 0; i < n; i++) selTemp[i] = Varied(selBase[i], attempt, least, most, top, ly, span);
                }
                if (go)
                {
                    if (attempt > 0)
                    {
                        LeastSquares(mode, n, hasAlpha, px, idx, selTemp, tf, z, out lo0, out lo1, out lo2, out lo3, out hi0, out hi1, out hi2, out hi3);
                        lo0 = Mul(lo0, 1.0f / 255.0f, z); lo1 = Mul(lo1, 1.0f / 255.0f, z); lo2 = Mul(lo2, 1.0f / 255.0f, z); lo3 = Mul(lo3, 1.0f / 255.0f, z);
                        hi0 = Mul(hi0, 1.0f / 255.0f, z); hi1 = Mul(hi1, 1.0f / 255.0f, z); hi2 = Mul(hi2, 1.0f / 255.0f, z); hi3 = Mul(hi3, 1.0f / 255.0f, z);
                    }
                    best = FindOptimal(mode, n, hasAlpha, numW, flags, lastBit, lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3,
                        px, seen, idx, sel, selTemp, res, colours, best, ti, tf, w0, w1, w2, w3, z);
                    if (best == 0) end = 0;
                }
            }
        }

        // Mode 1 / 7: the single colour (the subset's colour, or its mean, kept only when better).
        if (partitioned)
        {
            int r = (int)Add(.5f, Mul(mc0, 255.0f, z), z), g = (int)Add(.5f, Mul(mc1, 255.0f, z), z), b = (int)Add(.5f, Mul(mc2, 255.0f, z), z), a = (int)Add(.5f, Mul(mc3, 255.0f, z), z);
            if (oneOnly) { r = px[p0]; g = px[p0 + 1]; b = px[p0 + 2]; a = px[p0 + 3]; }
            ulong e = OneColour(mode, n, perceptual, seen, idx, colours, ti, r, g, b, a, w0, w1, w2, w3, res);
            if (oneOnly | (e < best))
            {
                best = e;
                for (int i = 0; i < 10; i++) res[i] = res[16 + i];
                for (int i = 0; i < n; i++) sel[i] = mode == 1 ? 2 : 1;
            }
        }
        return best;
    }

    /// <summary>A selector for the attempts from 2 on (see <see cref="CellCompression"/>); bc7enc's floats give what these integers do.</summary>
    private static int Varied(int s, int attempt, int least, int most, int top, int ly, int span)
    {
        int v = s;
        if (attempt >= 5)
        {
            int a = top * (s - ly);
            v = a <= 0 ? 0 : (2 * a + span) / (2 * span);
            v = v > top ? top : v;
        }
        else if ((attempt != 3) & (s == least) & (s < top)) v = s + 1;
        else if ((attempt != 2) & (s == most) & (s > 0)) v = s - 1;
        return v;
    }

    /// <summary>
    /// pack_mode1_to_one_color / pack_mode7_to_one_color: endpoints from the optimal single-colour tables into
    /// res[16 .. 25] (low[4], high[4], p-bits[2]); returns the error.
    /// </summary>
    private static ulong OneColour(int mode, int n, bool perceptual, ArrayView<int> seen, ArrayView<int> idx, ArrayView<int> colours, ArrayView<int> ti,
        int r, int g, int b, int a, int w0, int w1, int w2, int w3, ArrayView<int> res)
    {
        bool m7 = mode == 7;
        int bestErr = int.MaxValue, bestP = 0;
        int pCount = m7 ? 4 : 2;
        for (int p = 0; p < pCount; p++)
        {
            int err;
            if (m7)
            {
                int o = (p >> 1) * 2 + (p & 1);
                err = (ti[TM7 + r * 4 + o] & 0xFFFF) + (ti[TM7 + g * 4 + o] & 0xFFFF) + (ti[TM7 + b * 4 + o] & 0xFFFF) + (ti[TM7 + a * 4 + o] & 0xFFFF);
            }
            else err = (ti[TM1 + r * 2 + p] & 0xFFFF) + (ti[TM1 + g * 2 + p] & 0xFFFF) + (ti[TM1 + b * 2 + p] & 0xFFFF);
            if (err < bestErr)
            {
                bestErr = err;
                bestP = p;
                if (bestErr == 0) p = pCount;
            }
        }
        int er, eg, eb, ea;
        if (m7)
        {
            int bo = (bestP >> 1) * 2 + (bestP & 1);
            er = ti[TM7 + r * 4 + bo]; eg = ti[TM7 + g * 4 + bo]; eb = ti[TM7 + b * 4 + bo]; ea = ti[TM7 + a * 4 + bo];
            res[24] = bestP & 1;
            res[25] = bestP >> 1;
        }
        else
        {
            er = ti[TM1 + r * 2 + bestP]; eg = ti[TM1 + g * 2 + bestP]; eb = ti[TM1 + b * 2 + bestP]; ea = 0;
            res[24] = bestP;
            res[25] = 0;
        }
        res[16] = (er >> 16) & 0xFF; res[17] = (eg >> 16) & 0xFF; res[18] = (eb >> 16) & 0xFF; res[19] = (ea >> 16) & 0xFF;
        res[20] = (er >> 24) & 0xFF; res[21] = (eg >> 24) & 0xFF; res[22] = (eb >> 24) & 0xFF; res[23] = (ea >> 24) & 0xFF;
        int pr, pg, pb, pa = 255;
        if (m7)
        {
            pr = OneColourValue7(er, bestP); pg = OneColourValue7(eg, bestP); pb = OneColourValue7(eb, bestP); pa = OneColourValue7(ea, bestP);
        }
        else
        {
            pr = OneColourValue1(er, bestP); pg = OneColourValue1(eg, bestP); pb = OneColourValue1(eb, bestP);
        }
        PutColour(colours, 0, pr, pg, pb, pa, perceptual);
        ulong total = 0;
        for (int i = 0; i < n; i++) total += Distance(colours, 0, seen, idx[i] * 4, perceptual ? 8 : 0, w0, w1, w2, m7 ? w3 : 0);
        return total;
    }

    private static int OneColourValue1(int entry, int p)
    {
        int lo = (entry >> 16) & 0xFF, hi = (entry >> 24) & 0xFF;
        int low = ((lo << 1) | p) << 1;
        low |= low >> 7;
        int high = ((hi << 1) | p) << 1;
        high |= high >> 7;
        return (low * (64 - 18) + high * 18 + 32) >> 6;
    }

    private static int OneColourValue7(int entry, int p)
    {
        int lo = (entry >> 16) & 0xFF, hi = (entry >> 24) & 0xFF;
        int low = (lo << 1) | (p & 1);
        int high = (hi << 1) | (p >> 1);
        low = (low << 2) | (low >> 6);
        high = (high << 2) | (high >> 6);
        return (low * (64 - 21) + high * 21 + 32) >> 6;
    }

    /// <summary>compute_least_squares_endpoints_rgb / _rgba from the selectors sel[0 .. n - 1].</summary>
    private static void LeastSquares(int mode, int n, bool hasAlpha, ArrayView<int> px, ArrayView<int> idx, ArrayView<int> sel, ArrayView<float> tf, uint z,
        out float l0, out float l1, out float l2, out float l3, out float h0, out float h1, out float h2, out float h3)
    {
        int fw = mode == 6 ? FW4 : (mode == 1 ? FW3 : FW2);
        float z00 = 0, z10 = 0, z11 = 0;
        float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int i = 0; i < n; i++)
        {
            int at = fw + sel[i] * 4;
            z00 = Add(z00, tf[at], z);
            z10 = Add(z10, tf[at + 1], z);
            z11 = Add(z11, tf[at + 2], z);
            float w = tf[at + 3];
            int pi = idx[i] * 4;
            q0 = Add(q0, Mul(w, px[pi], z), z); t0 += px[pi];
            q1 = Add(q1, Mul(w, px[pi + 1], z), z); t1 += px[pi + 1];
            q2 = Add(q2, Mul(w, px[pi + 2], z), z); t2 += px[pi + 2];
            if (hasAlpha) { q3 = Add(q3, Mul(w, px[pi + 3], z), z); t3 += px[pi + 3]; }
        }
        float r0 = Sub(t0, q0, z), r1 = Sub(t1, q1, z), r2 = Sub(t2, q2, z), r3 = Sub(t3, q3, z);
        float det = Sub(Mul(z00, z11, z), Mul(z10, z10, z), z);
        if (det != 0.0f) det = Div(1.0f, det);
        float iz00 = Mul(z11, det, z), iz01 = Mul(-z10, det, z), iz11 = Mul(z00, det, z);
        l0 = Add(Mul(iz00, q0, z), Mul(iz01, r0, z), z); h0 = Add(Mul(iz01, q0, z), Mul(iz11, r0, z), z);
        l1 = Add(Mul(iz00, q1, z), Mul(iz01, r1, z), z); h1 = Add(Mul(iz01, q1, z), Mul(iz11, r1, z), z);
        l2 = Add(Mul(iz00, q2, z), Mul(iz01, r2, z), z); h2 = Add(Mul(iz01, q2, z), Mul(iz11, r2, z), z);
        l3 = 255.0f;
        h3 = 255.0f;
        if (hasAlpha) { l3 = Add(Mul(iz00, q3, z), Mul(iz01, r3, z), z); h3 = Add(Mul(iz01, q3, z), Mul(iz11, r3, z), z); }
        int channels = hasAlpha ? 4 : 3;
        for (int c = 0; c < channels; c++)
        {
            float lc = c == 0 ? l0 : (c == 1 ? l1 : (c == 2 ? l2 : l3));
            float hc = c == 0 ? h0 : (c == 1 ? h1 : (c == 2 ? h2 : h3));
            if ((lc < 0.0f) | (hc > 255.0f))
            {
                int loV = int.MaxValue, hiV = 0;
                for (int i = 0; i < n; i++)
                {
                    int v = px[idx[i] * 4 + c];
                    loV = v < loV ? v : loV;
                    hiV = v > hiV ? v : hiV;
                }
                if (loV == hiV)
                {
                    if (c == 0) { l0 = loV; h0 = hiV; }
                    else if (c == 1) { l1 = loV; h1 = hiV; }
                    else if (c == 2) { l2 = loV; h2 = hiV; }
                    else { l3 = loV; h3 = hiV; }
                }
            }
        }
    }

    /// <summary>
    /// find_optimal_solution: quantize the float endpoints (with the best p-bits), then evaluate them when they differ from
    /// the best so far. Returns the best error.
    /// </summary>
    private static ulong FindOptimal(int mode, int n, bool hasAlpha, int numW, int flags, float lastBit,
        float xl0, float xl1, float xl2, float xl3, float xh0, float xh1, float xh2, float xh3,
        ArrayView<int> px, ArrayView<int> seen, ArrayView<int> idx, ArrayView<int> sel, ArrayView<int> selTemp, ArrayView<int> res, ArrayView<int> colours, ulong best,
        ArrayView<int> ti, ArrayView<float> tf, int w0, int w1, int w2, int w3, uint z)
    {
        int compBits = mode == 1 ? 6 : (mode == 7 ? 5 : 7);
        bool hasPbits = mode != 5, sharePbit = mode == 1;
        xl0 = Saturate(xl0); xl1 = Saturate(xl1); xl2 = Saturate(xl2); xl3 = Saturate(xl3);
        xh0 = Saturate(xh0); xh1 = Saturate(xh1); xh2 = Saturate(xh2); xh3 = Saturate(xh3);
        int bl0 = 0, bl1 = 0, bl2 = 0, bl3 = 0, bh0 = 0, bh1 = 0, bh2 = 0, bh3 = 0, bp0 = 0, bp1 = 0;
        if (hasPbits)
        {
            bool reduced = (mode == 6) & ((flags & Reduced6) != 0);
            if (reduced)
            {
                bl0 = Reduced(xl0, 0, ti, z); bl1 = Reduced(xl1, 0, ti, z); bl2 = Reduced(xl2, 0, ti, z); bl3 = Reduced(xl3, 0, ti, z);
                bh0 = Reduced(xh0, 8, ti, z); bh1 = Reduced(xh1, 8, ti, z); bh2 = Reduced(xh2, 8, ti, z); bh3 = Reduced(xh3, 8, ti, z);
                bp1 = 1;
            }
            else
            {
                int from = 0, to = 1, sn = compBits + 1;
                if (mode == 1)
                {
                    if ((flags & Plain1) != 0)
                    {
                        // the last bit is 1 only for blocks with a channel that is nearly full
                        float x = XMath.Max(XMath.Max(XMath.Max(xl0, xh0), XMath.Max(xl1, xh1)), XMath.Max(xl2, xh2));
                        from = x > 253.0f / 255.0f ? 1 : 0;
                        to = from;
                    }
                }
                float bestErr0 = 1e+9f, bestErr1 = 1e+9f;
                for (int p = from; p <= to; p++)
                {
                    int ql0 = QuantP(compBits, xl0, p, tf, z), ql1 = QuantP(compBits, xl1, p, tf, z), ql2 = QuantP(compBits, xl2, p, tf, z), ql3 = QuantP(compBits, xl3, p, tf, z);
                    int qh0 = QuantP(compBits, xh0, p, tf, z), qh1 = QuantP(compBits, xh1, p, tf, z), qh2 = QuantP(compBits, xh2, p, tf, z), qh3 = QuantP(compBits, xh3, p, tf, z);
                    float el0 = EndError(ql0, sn, xl0, sharePbit, tf, z), el1 = EndError(ql1, sn, xl1, sharePbit, tf, z), el2 = EndError(ql2, sn, xl2, sharePbit, tf, z);
                    float eh0 = EndError(qh0, sn, xh0, sharePbit, tf, z), eh1 = EndError(qh1, sn, xh1, sharePbit, tf, z), eh2 = EndError(qh2, sn, xh2, sharePbit, tf, z);
                    float err0, err1;
                    if (sharePbit)
                    {
                        err0 = Add(Add(Add(el0, eh0, z), Add(el1, eh1, z), z), Add(el2, eh2, z), z);
                        err1 = err0;
                    }
                    else
                    {
                        err0 = Add(Add(el0, el1, z), el2, z);
                        err1 = Add(Add(eh0, eh1, z), eh2, z);
                        if (hasAlpha)
                        {
                            err0 = Add(err0, EndError(ql3, sn, xl3, false, tf, z), z);
                            err1 = Add(err1, EndError(qh3, sn, xh3, false, tf, z), z);
                        }
                    }
                    if (p == 1)
                    {
                        err0 = Mul(err0, lastBit, z);
                        err1 = Mul(err1, lastBit, z);
                    }
                    if (err0 < bestErr0)
                    {
                        bestErr0 = err0;
                        bp0 = p;
                        bl0 = ql0 >> 1; bl1 = ql1 >> 1; bl2 = ql2 >> 1; bl3 = ql3 >> 1;
                    }
                    if (err1 < bestErr1)
                    {
                        bestErr1 = err1;
                        bp1 = p;
                        bh0 = qh0 >> 1; bh1 = qh1 >> 1; bh2 = qh2 >> 1; bh3 = qh3 >> 1;
                    }
                }
            }
            if ((mode == 1) | reduced)
            {
                int iscale = (1 << compBits) - 1;
                FixDegenerate(ref bl0, ref bh0, xl0, xh0, iscale);
                FixDegenerate(ref bl1, ref bh1, xl1, xh1, iscale);
                FixDegenerate(ref bl2, ref bh2, xl2, xh2, iscale);
            }
        }
        else
        {
            // Mode 5 (7-bit, no p-bits): the mode 5 midpoints.
            bl0 = Quant5(xl0, tf, z); bl1 = Quant5(xl1, tf, z); bl2 = Quant5(xl2, tf, z); bl3 = Quant5(xl3, tf, z);
            bh0 = Quant5(xh0, tf, z); bh1 = Quant5(xh1, tf, z); bh2 = Quant5(xh2, tf, z); bh3 = Quant5(xh3, tf, z);
            bp0 = res[8]; bp1 = res[9];
        }

        bool differs = (best == ulong.MaxValue) | (bl0 != res[0]) | (bl1 != res[1]) | (bl2 != res[2]) | (bl3 != res[3])
            | (bh0 != res[4]) | (bh1 != res[5]) | (bh2 != res[6]) | (bh3 != res[7]);
        if (hasPbits) differs |= (bp0 != res[8]) | (bp1 != res[9]);
        if (differs)
        {
            ulong err = Evaluate(mode, n, hasAlpha, numW, compBits, hasPbits, (flags & Perceptual) != 0, bl0, bl1, bl2, bl3, bh0, bh1, bh2, bh3, bp0, bp1,
                px, seen, idx, selTemp, colours, ti, w0, w1, w2, hasAlpha ? w3 : 0, z);
            if (err < best)
            {
                best = err;
                res[0] = bl0; res[1] = bl1; res[2] = bl2; res[3] = bl3;
                res[4] = bh0; res[5] = bh1; res[6] = bh2; res[7] = bh3;
                res[8] = bp0; res[9] = bp1;
                for (int i = 0; i < n; i++) sel[i] = selTemp[i];
            }
        }
        return best;
    }

    /// <summary>How far a quantized end (last bit included) is from the wanted one, squared: of 255, or (<paramref name="ofOne"/>) of 1.</summary>
    private static float EndError(int q, int bits, float x, bool ofOne, ArrayView<float> tf, uint z)
    {
        int full = Scale(q, bits);
        float d = ofOne ? Sub(tf[F255 + full], x, z) : Sub(full, Mul(x, 255.0f, z), z);
        return Mul(d, d, z);
    }

    /// <summary>scale_color for one channel: an n-bit value (p-bit included) to 8 bits.</summary>
    private static int Scale(int v, int n)
    {
        int s = v << (8 - n);
        return s | (s >> n);
    }

    /// <summary>Mode 6 with fewer ends: the value for a low end (<paramref name="shift"/> 0) or a high one (8).</summary>
    private static int Reduced(float x, int shift, ArrayView<int> ti, uint z) => (ti[TReduced + (int)Add(Mul(x, 2047.0f, z), .5f, z)] >> shift) & 255;

    /// <summary>One channel with p-bit p, as find_optimal_solution quantizes it (mode 7: midpoints; mode 1: midpoints; mode 6: rounding).</summary>
    private static int QuantP(int compBits, float x, int p, ArrayView<float> tf, uint z)
    {
        if (compBits == 5)
        {
            int v = (int)Mul(x, 31.0f, z);
            if (x > tf[FM7 + v * 2 + p]) v++;
            return Clamp(v * 2 + p, p, 63 - 1 + p);
        }
        if (compBits == 6)
        {
            int v = (int)Mul(x, 63.0f, z);
            if (x > tf[FM1 + v * 2 + p]) v++;
            return Clamp(v * 2 + p, p, 127 - 1 + p);
        }
        return Clamp(((int)Add(Sub(Mul(x, 255.0f, z), p, z) * .5f, .5f, z)) * 2 + p, p, 255 - 1 + p);
    }

    private static int Quant5(float x, ArrayView<float> tf, uint z)
    {
        int v = (int)Mul(x, 127.0f, z);
        if (x > tf[FM5 + v]) v++;
        return Clamp(v, 0, 127);
    }

    /// <summary>fixDegenerateEndpoints: a channel collapsed to one value while the float endpoints differ.</summary>
    private static void FixDegenerate(ref int lo, ref int hi, float xl, float xh, int iscale)
    {
        if ((lo == hi) & (xl != xh))
        {
            if (lo > (iscale >> 1)) lo--;
            else hi++;
        }
    }

    /// <summary>
    /// evaluate_solution: the interpolated colours of the quantized endpoints and every pixel's nearest: of all of them (perceptual), or of the two that its place between the ends points
    /// at; selectors into selTemp, returns the error.
    /// </summary>
    private static ulong Evaluate(int mode, int n, bool hasAlpha, int numW, int compBits, bool hasPbits, bool perceptual,
        int l0, int l1, int l2, int l3, int h0, int h1, int h2, int h3, int p0, int p1,
        ArrayView<int> px, ArrayView<int> seen, ArrayView<int> idx, ArrayView<int> selTemp, ArrayView<int> colours, ArrayView<int> ti, int w0, int w1, int w2, int w3, uint z)
    {
        int sn = compBits;
        if (hasPbits)
        {
            // (mode 1's two ends share their bit: p1 is p0)
            l0 = (l0 << 1) | p0; l1 = (l1 << 1) | p0; l2 = (l2 << 1) | p0; l3 = (l3 << 1) | p0;
            h0 = (h0 << 1) | p1; h1 = (h1 << 1) | p1; h2 = (h2 << 1) | p1; h3 = (h3 << 1) | p1;
            sn++;
        }
        l0 = Scale(l0, sn); l1 = Scale(l1, sn); l2 = Scale(l2, sn); l3 = Scale(l3, sn);
        h0 = Scale(h0, sn); h1 = Scale(h1, sn); h2 = Scale(h2, sn); h3 = Scale(h3, sn);
        int wBase = numW == 16 ? TW4 : (numW == 8 ? TW3 : TW2);
        for (int j = 0; j < numW; j++)
        {
            // (weights 0 and 64 give the ends themselves)
            int w = ti[wBase + j], v = 64 - w;
            PutColour(colours, j * 4, (l0 * v + h0 * w + 32) >> 6, (l1 * v + h1 * w + 32) >> 6, (l2 * v + h2 * w + 32) >> 6, (l3 * v + h3 * w + 32) >> 6, perceptual);
        }
        int d0 = h0 - l0, d1 = h1 - l1, d2 = h2 - l2, d3 = hasAlpha ? h3 - l3 : 0;
        float perStep = 0;
        if (!perceptual) perStep = Div(numW, Add(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, .00000125f, z));
        ulong total = 0;
        for (int i = 0; i < n; i++)
        {
            int pi = idx[i] * 4, from = 0, to = numW - 1;
            if (!perceptual)
            {
                int dot = (px[pi] - l0) * d0 + (px[pi + 1] - l1) * d1 + (px[pi + 2] - l2) * d2 + (px[pi + 3] - l3) * d3;
                to = Clamp((int)Add(Mul(dot, perStep, z), .5f, z), 1, numW - 1);
                from = to - 1;
            }
            uint bestE = uint.MaxValue;
            int bestS = 0;
            for (int j = from; j <= to; j++)
            {
                uint e = Distance(colours, j * 4, seen, pi, perceptual ? 8 : 0, w0, w1, w2, w3);
                // of two that are equally near the first one, or without perceptual weights the second one
                if ((e < bestE) | (!perceptual & (e == bestE))) { bestE = e; bestS = j; }
            }
            total += bestE;
            selTemp[i] = bestS;
        }
        return total;
    }

    // ------------------------------------------------------------------
    // estimate_partition (modes 1 and 7)
    // ------------------------------------------------------------------

    private static int EstimatePartition(int mode, ArrayView<int> settings, ArrayView<int> px, ArrayView<int> seen, ArrayView<int> idx, ArrayView<int> colours, ArrayView<int> limits,
        ArrayView<int> ti, int w0, int w1, int w2, int w3)
    {
        int flags = settings[SFlags], count = settings[SPartitions];
        ulong bestErr = ulong.MaxValue;
        int bestPartition = 0, bestKey = 0;
        bool going = count > 1;
        for (int iter = 0; (iter < count) & going; iter++)
        {
            if (bestErr == 0) { going = false; }
            else
            {
                int partition = ti[TOrder + iter];
                bool skip = false;
                if ((iter >= 14) & (iter <= 34) & ((flags & Filter) != 0))
                {
                    uint mask = 1u << (bestKey + 1);
                    if (((uint)ti[TPred + partition] & mask) == 0)
                    {
                        if (iter == 34) going = false;
                        skip = true;
                    }
                }
                if (going & !skip)
                {
                    ulong total = 0;
                    for (int subset = 0; (subset < 2) & (total < bestErr); subset++)
                    {
                        int n = 0;
                        for (int i = 0; i < 16; i++)
                            if (ti[TP2 + partition * 16 + i] == subset) { idx[n] = i; n++; }
                        total += EstimateSubset(mode, n, (flags & Perceptual) != 0, px, seen, idx, colours, limits, ti, bestErr, w0, w1, w2, w3);
                    }
                    if ((partition < 16) & ((flags & Simple) != 0)) total = TimesRounded(total, Interop.IntAsFloat((uint)settings[SSimple]));
                    if (total < bestErr)
                    {
                        bestErr = total;
                        bestPartition = partition;
                    }
                    if ((partition == 34) & (bestPartition != 34)) going = false;
                    if (iter == 13) bestKey = bestPartition;
                }
            }
        }
        return bestPartition;
    }

    /// <summary>color_cell_compression_est_mode1 / _mode7: bounding-box endpoints, thresholded selectors.</summary>
    private static ulong EstimateSubset(int mode, int n, bool perceptual, ArrayView<int> px, ArrayView<int> seen, ArrayView<int> idx, ArrayView<int> colours, ArrayView<int> limits,
        ArrayView<int> ti, ulong bestSoFar, int w0, int w1, int w2, int w3)
    {
        int lr = 255, lg = 255, lb = 255, la = 255, hr = 0, hg = 0, hb = 0, ha = 0;
        for (int i = 0; i < n; i++)
        {
            int pi = idx[i] * 4;
            lr = px[pi] < lr ? px[pi] : lr; hr = px[pi] > hr ? px[pi] : hr;
            lg = px[pi + 1] < lg ? px[pi + 1] : lg; hg = px[pi + 1] > hg ? px[pi + 1] : hg;
            lb = px[pi + 2] < lb ? px[pi + 2] : lb; hb = px[pi + 2] > hb ? px[pi + 2] : hb;
            la = px[pi + 3] < la ? px[pi + 3] : la; ha = px[pi + 3] > ha ? px[pi + 3] : ha;
        }
        bool m7 = mode == 7;
        int numW = m7 ? 4 : 8;
        int wBase = m7 ? TW2 : TW3;
        if (!m7) { la = 0; ha = 0; }
        int ar = hr - lr, ag = hg - lg, ab = hb - lb, aa = ha - la;
        // limits[k]: the threshold between colours k and k + 1 (midway between neighbouring dots with the box diagonal)
        int prevDot = 0;
        for (int k = 0; k < numW; k++)
        {
            int w = ti[wBase + k], v = 64 - w;
            int cr = (lr * v + hr * w + 32) >> 6, cg = (lg * v + hg * w + 32) >> 6, cb = (lb * v + hb * w + 32) >> 6, ca = (la * v + ha * w + 32) >> 6;
            PutColour(colours, k * 4, cr, cg, cb, ca, perceptual);
            int dot = cr * ar + cg * ag + cb * ab + ca * aa;
            if (k > 0) limits[k - 1] = (prevDot + dot + 1) >> 1;
            prevDot = dot;
        }
        ulong total = 0;
        bool going = true;
        for (int i = 0; (i < n) & going; i++)
        {
            int pi = idx[i] * 4;
            int d = ar * px[pi] + ag * px[pi + 1] + ab * px[pi + 2] + (m7 ? aa * px[pi + 3] : 0);
            // The approximate selector: the highest whose threshold d reaches (the thresholds rise with k).
            int s = 0;
            for (int k = 0; k < numW - 1; k++)
                if (d >= limits[k]) s = k + 1;
            total += Distance(colours, s * 4, seen, pi, perceptual ? 8 : 0, w0, w1, w2, m7 ? w3 : 0);
            if (total > bestSoFar) going = false;
        }
        return total;
    }

    // ------------------------------------------------------------------
    // Choice and packing
    // ------------------------------------------------------------------

    /// <summary>One thread per output word: that 32-bit word of the block's best, as encode_bc7_block writes it.</summary>
    private static void PackKernel(Index1D word, ArrayView<int> scratch, [ExclusiveWordWrites] ArrayView<byte> blocks, ArrayView<int> ti, int firstBlock)
    {
        uint v = PackWord(scratch, (word >> 2) * BlockInts, ti, word & 3);
        int o = (firstBlock * 4 + word) * 4;
        blocks[o] = (byte)v;
        blocks[o + 1] = (byte)(v >> 8);
        blocks[o + 2] = (byte)(v >> 16);
        blocks[o + 3] = (byte)(v >> 24);
    }

    private static int BSelector(ArrayView<int> scratch, int b, int i) => (scratch[b + BSel + (i >> 3)] >> ((i & 7) * 4)) & 15;
    private static int BAlphaSelector(ArrayView<int> scratch, int b, int i) => (scratch[b + BASel] >> (i * 2)) & 3;
    /// <summary>Endpoint channel c of subset k (high: the high endpoint).</summary>
    private static int BEndpoint(ArrayView<int> scratch, int b, int k, bool high, int c) => (scratch[b + BEnd + k * 2 + (high ? 1 : 0)] >> (c * 8)) & 0xFF;
    private static int BPbit(ArrayView<int> scratch, int b, int k, int j) => (scratch[b + BInfo] >> (10 + k * 2 + j)) & 1;

    /// <summary>encode_bc7_block for modes 1, 5, 6, 7 (no rotation, index selector 0): word wi of the 128-bit block.</summary>
    private static uint PackWord(ArrayView<int> scratch, int s, ArrayView<int> ti, int wi)
    {
        int mode = scratch[s + BInfo] & 15;
        int subsets = (mode == 1) | (mode == 7) ? 2 : 1;
        int part = (scratch[s + BInfo] >> 4) & 63;
        int anchor1 = subsets == 2 ? ti[TA2 + part] : -1;
        int colourBits = mode == 6 ? 4 : (mode == 1 ? 3 : 2);
        int alphaBits = mode == 5 ? 2 : 0;
        int cPrec = mode == 1 ? 6 : (mode == 7 ? 5 : 7);
        int aPrec = mode == 5 ? 8 : (mode == 6 ? 7 : (mode == 7 ? 5 : 0));
        bool separateAlpha = mode == 5;
        bool sharedP = mode == 1;
        bool hasP = mode != 5;

        // Per subset: whether its anchor's selector MSB is set (then flip selectors and swap endpoints).
        bool flip0 = (BSelector(scratch, s, 0) & (1 << (colourBits - 1))) != 0;
        bool flip1 = (subsets == 2) && (BSelector(scratch, s, anchor1) & (1 << (colourBits - 1))) != 0;
        bool aflip = separateAlpha && (BAlphaSelector(scratch, s, 0) & 2) != 0;

        ulong lo = 0, hi = 0;
        int pos = 0;
        Put(ref lo, ref hi, ref pos, 1u << mode, mode + 1);
        if (mode == 5) Put(ref lo, ref hi, ref pos, 0, 2);     // rotation
        if (subsets == 2) Put(ref lo, ref hi, ref pos, (uint)part, 6);
        int comps = mode >= 4 ? 4 : 3;
        for (int c = 0; c < comps; c++)
        {
            int prec = c == 3 ? aPrec : cPrec;
            for (int k = 0; k < subsets; k++)
            {
                bool f = k == 0 ? flip0 : flip1;
                // Mode 5 swaps colour (c < 3) on the colour flip and alpha on the alpha flip; the others swap whole endpoints.
                bool swap = separateAlpha ? (c < 3 ? f : aflip) : f;
                int vl = BEndpoint(scratch, s, k, swap, c);
                int vh = BEndpoint(scratch, s, k, !swap, c);
                Put(ref lo, ref hi, ref pos, (uint)vl, prec);
                Put(ref lo, ref hi, ref pos, (uint)vh, prec);
            }
        }
        if (hasP)
        {
            for (int k = 0; k < subsets; k++)
            {
                bool f = k == 0 ? flip0 : flip1;
                int pa = BPbit(scratch, s, k, 0), pb = BPbit(scratch, s, k, 1);
                if (sharedP) Put(ref lo, ref hi, ref pos, (uint)pa, 1);
                else
                {
                    Put(ref lo, ref hi, ref pos, (uint)(f ? pb : pa), 1);
                    Put(ref lo, ref hi, ref pos, (uint)(f ? pa : pb), 1);
                }
            }
        }
        int maxC = (1 << colourBits) - 1;
        for (int i = 0; i < 16; i++)
        {
            int k = subsets == 2 ? ti[TP2 + part * 16 + i] : 0;
            bool f = k == 0 ? flip0 : flip1;
            int sv = BSelector(scratch, s, i);
            if (f) sv = maxC - sv;
            int nbits = colourBits - (((i == 0) | (i == anchor1)) ? 1 : 0);
            Put(ref lo, ref hi, ref pos, (uint)sv, nbits);
        }
        if (separateAlpha)
        {
            int maxA = (1 << alphaBits) - 1;
            for (int i = 0; i < 16; i++)
            {
                int sv = BAlphaSelector(scratch, s, i);
                if (aflip) sv = maxA - sv;
                Put(ref lo, ref hi, ref pos, (uint)sv, alphaBits - (i == 0 ? 1 : 0));
            }
        }
        return wi == 0 ? (uint)lo : (wi == 1 ? (uint)(lo >> 32) : (wi == 2 ? (uint)hi : (uint)(hi >> 32)));
    }

    /// <summary>Appends n bits of v (LSB first) to the 128-bit block (lo, hi).</summary>
    private static void Put(ref ulong lo, ref ulong hi, ref int pos, uint v, int n)
    {
        ulong val = v & ((n >= 32) ? 0xFFFFFFFFul : ((1ul << n) - 1));
        if (pos < 64)
        {
            lo |= val << pos;
            if (pos + n > 64) hi |= val >> (64 - pos);
        }
        else hi |= val << (pos - 64);
        pos += n;
    }
}
