// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// BC6H block encoder on the accelerator: 16-bit float pictures to blocks of one third of a byte a value. Its measure is
// DirectXTex's, the squared difference of the 16-bit floats' bit patterns taken as integers (near to a difference of
// logarithms); its search is our own and closer than DirectXTex's (0.4 to 1.6 dB, scripts/texture/make_bc6h_fixtures.py):
//   Shapes   for each of the 32 partitions, what is left of each region beside its principal axis and a 49th of what is on
//            it (8 steps); the best four are kept.
//   Mode     one launch for each of the 14 modes, the four with one region first. The endpoints begin at the ends of the
//            principal axis. Then, four times: the nearest step for every pixel, a straight line through the pixels of
//            each step (least squares), its ends rounded to what the mode can code, and each end moved by one while the
//            exact error falls. The indices then stay as they are, so a channel's error is the sum over its steps alone.
//   Polish   each end of the winner is moved by one with the indices chosen anew.
//   Pack     one thread per 32-bit word.
// The first pixel of each region has an index of a bit less: where it needs the bit, the region's endpoints change
// places. This happens before the ends are rounded, so an endpoint coded as a difference never leaves its range unseen.
// A picture's blocks go in launches of at most 65536, each a small fraction of a second.

using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using F = SpawnDev.Codecs.Images.Texture.Bc6hFormat;

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>The BC6H encode launches (used by <see cref="BcnEncoderGpu"/>).</summary>
internal sealed class Bc6hEncoderGpu : IDisposable
{
    private const int BlocksPerLaunch = 1 << 16;
    private const int Shapes = 4;       // partitions tried in each mode with two regions
    private const int Rounds = 4;
    private const int Moves = 4;        // passes over a channel's endpoints per round

    // ---- a block's best so far (scratch) ----
    // 0: its error, a float's bits; 1: mode | partition << 4; 2..7: endpoints [end * 3 + channel], 16 bits each; 8, 9: indices, 4 bits each.
    private const int BError = 0, BMode = 1, BEnds = 2, BSteps = 8;
    private const int BlockInts = 10;

    private readonly Accelerator _accelerator;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _table;
    // Threads per block in the launches that write a block's best: 1, or BlockInts where a thread may store only its own element (WebGL).
    private readonly int _lanes;
    private readonly StageBuffer<int> _shapesOut, _bestA, _bestB;
    private Action<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, int, int, int, int>? _shapes;
    private Action<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>? _mode;
    private Action<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>? _polish;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>>? _pack;
    private Task? _kernelsLoad;

    public Bc6hEncoderGpu(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _lanes = accelerator.Device.Satisfies(new AcceleratorRequirements { RequiresScatterStores = true }) ? 1 : BlockInts;
        _table = accelerator.Allocate1D<int>(F.TableInts);
        _table.View.CopyFromCPU(F.BuildTable());
        _shapesOut = new(accelerator);
        _bestA = new(accelerator);
        _bestB = new(accelerator);
    }

    /// <summary>Compile and load the kernels, awaited (call before the synchronous <see cref="Encode"/> in a browser).</summary>
    public Task WarmUpAsync()
    {
        if (_pack != null) return Task.CompletedTask;
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        // started together: a browser compiles the programs side by side
        var shapes = _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, int, int, int, int>(ShapesKernel);
        var mode = _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(ModeKernel);
        var polish = _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(PolishKernel);
        var pack = _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>>(PackKernel);
        (_shapes, _mode, _polish) = (await shapes, await mode, await polish);
        _pack = await pack;
    }

    private void LoadKernels() => KernelLoadBatch.Run(_accelerator, () =>
    {
        _shapes = _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, int, int, int, int>(ShapesKernel);
        _mode = _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(ModeKernel);
        _polish = _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(PolishKernel);
        return _pack = _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>>(PackKernel);
    });

    /// <summary>Make the scratch large enough for a picture; launches of earlier calls may still be queued.</summary>
    private void EnsureScratch(int width, int height)
    {
        long blocks = Math.Min(BlocksPerLaunch, (long)((width + 3) / 4) * ((height + 3) / 4));
        _shapesOut.EnsureQueued(blocks);
        _bestA.EnsureQueued(blocks * BlockInts);
        _bestB.EnsureQueued(blocks * BlockInts);
    }

    /// <summary>Queue the encode of a width x height RGBA16F picture (two words a pixel) into blocks of 16 bytes.</summary>
    public void Encode(ArrayView<uint> rgba, int width, int height, bool signed, ArrayView<byte> blocks)
    {
        if (_pack == null) LoadKernels();
        EnsureScratch(width, height);
        int count = ((width + 3) / 4) * ((height + 3) / 4), sign = signed ? 1 : 0;
        for (int first = 0; first < count; first += BlocksPerLaunch)
        {
            int n = Math.Min(BlocksPerLaunch, count - first);
            ArrayView<int> shapes = _shapesOut.View.SubView(0, n), a = _bestA.View.SubView(0, (long)n * BlockInts), b = _bestB.View.SubView(0, (long)n * BlockInts);
            _shapes!(n, rgba, shapes, _table.View, first, width, height, sign);
            for (int i = 0; i < 14; i++)
            {
                // Modes 10 to 13 have one region: they come first, and a block they code without loss is done.
                bool even = (i & 1) == 0;
                _mode!(n * _lanes, rgba, shapes, even ? b : a, even ? a : b, _table.View, i < 4 ? i + 10 : i - 4, first, width, height, sign | (i == 0 ? 2 : 0) | _lanes << 2);
            }
            _polish!(n * _lanes, rgba, b, a, _table.View, first, width, height, sign | _lanes << 2);
            _pack!(n * 4, a, blocks.SubView((long)first * 16, (long)n * 16), _table.View);
        }
    }

    public void Dispose()
    {
        _table.Dispose();
        _shapesOut.Dispose();
        _bestA.Dispose();
        _bestB.Dispose();
    }

    // ==================================================================
    // Kernels
    // ==================================================================

    /// <summary>The block's pixels, three integers each (edge pixels repeated). Infinity is the largest finite float, not-a-number 0, and in the unsigned format so is what is below 0.</summary>
    private static void LoadBlock(ArrayView<uint> rgba, int block, int width, int height, bool signed, ArrayView<int> px)
    {
        int across = (width + 3) >> 2;
        int x0 = (block % across) * 4, y0 = (block / across) * 4;
        for (int p = 0; p < 16; p++)
        {
            int x = x0 + (p & 3), y = y0 + (p >> 2);
            if (x >= width) x = width - 1;
            if (y >= height) y = height - 1;
            int at = (y * width + x) * 2;
            uint redGreen = rgba[at], blue = rgba[at + 1];
            for (int c = 0; c < 3; c++)
            {
                int half = (int)((c == 0 ? redGreen : c == 1 ? redGreen >> 16 : blue) & 0xFFFFu);
                int v = half & 0x7FFF;
                v = v > 0x7C00 ? 0 : v > F.Largest ? F.Largest : v;
                if (half > 0x7FFF) v = signed ? -v : 0;
                px[p * 3 + c] = v;
            }
        }
    }

    /// <summary>
    /// The principal axis of a symmetric matrix, by six steps of the power method from its longest row: the axis (its
    /// largest part 1) and what lies along it.
    /// </summary>
    private static float Axis(float rr, float rg, float rb, float gg, float gb, float bb, out float x, out float y, out float z)
    {
        x = rr; y = rg; z = rb;
        if (gg > rr) { x = rg; y = gg; z = gb; }
        if ((bb > rr) & (bb > gg)) { x = rb; y = gb; z = bb; }
        float along = 0;
        for (int i = 0; i < 7; i++)
        {
            float most = XMath.Max(XMath.Abs(x), XMath.Max(XMath.Abs(y), XMath.Abs(z)));
            float scale = most > 0 ? 1.0f / most : 0.0f;
            x *= scale; y *= scale; z *= scale;
            if (i < 6)
            {
                float a = rr * x + rg * y + rb * z, b = rg * x + gg * y + gb * z, c = rb * x + gb * y + bb * z;
                float length = x * x + y * y + z * z;
                along = length > 0 ? (a * x + b * y + c * z) / length : 0.0f;
                x = a; y = b; z = c;
            }
        }
        return along;
    }

    /// <summary>One thread per block: the <see cref="Shapes"/> partitions that leave the least, 5 bits each, the best lowest.</summary>
    private static void ShapesKernel(Index1D block, ArrayView<uint> rgba, ArrayView<int> shapes, ArrayView<int> t, int first, int width, int height, int signed)
    {
        var px = LocalMemory.Allocate<int>(48);
        var all = LocalMemory.Allocate<float>(9);      // sums of r g b rr rg rb gg gb bb, from the block's mean
        var second = LocalMemory.Allocate<float>(9);   // the same of the second region's pixels
        var errors = LocalMemory.Allocate<float>(Shapes);
        var best = LocalMemory.Allocate<int>(Shapes);
        LoadBlock(rgba, first + block, width, height, signed != 0, px);
        for (int c = 0; c < 3; c++)
        {
            int sum = 0;
            for (int p = 0; p < 16; p++) sum += px[p * 3 + c];
            int mean = sum / 16;
            for (int p = 0; p < 16; p++) px[p * 3 + c] -= mean;
        }
        for (int k = 0; k < Shapes; k++)
        {
            errors[k] = float.MaxValue;
            best[k] = k;
        }
        for (int shape = -1; shape < 32; shape++)
        {
            int mask = shape < 0 ? 0xFFFF : t[F.TMask + (shape < 0 ? 0 : shape)];
            for (int k = 0; k < 9; k++) second[k] = 0;
            int count = 0;
            for (int p = 0; p < 16; p++)
                if (((mask >> p) & 1) != 0)
                {
                    float r = px[p * 3], g = px[p * 3 + 1], b = px[p * 3 + 2];
                    count++;
                    second[0] += r; second[1] += g; second[2] += b;
                    second[3] += r * r; second[4] += r * g; second[5] += r * b;
                    second[6] += g * g; second[7] += g * b; second[8] += b * b;
                }
            if (shape < 0)
                for (int k = 0; k < 9; k++) all[k] = second[k];
            else
            {
                float error = 0;
                for (int region = 0; region < 2; region++)
                {
                    float n = 1.0f / (region == 1 ? count : 16 - count);
                    float r = region == 1 ? second[0] : all[0] - second[0], g = region == 1 ? second[1] : all[1] - second[1], b = region == 1 ? second[2] : all[2] - second[2];
                    float rr = (region == 1 ? second[3] : all[3] - second[3]) - r * r * n;
                    float rg = (region == 1 ? second[4] : all[4] - second[4]) - r * g * n;
                    float rb = (region == 1 ? second[5] : all[5] - second[5]) - r * b * n;
                    float gg = (region == 1 ? second[6] : all[6] - second[6]) - g * g * n;
                    float gb = (region == 1 ? second[7] : all[7] - second[7]) - g * b * n;
                    float bb = (region == 1 ? second[8] : all[8] - second[8]) - b * b * n;
                    float along = Axis(rr, rg, rb, gg, gb, bb, out _, out _, out _);
                    error += rr + gg + bb - along + along / 49.0f;
                }
                int at = Shapes;
                for (int k = Shapes - 1; k >= 0; k--)
                    if (error < errors[k]) at = k;
                for (int k = Shapes - 1; k > at; k--)
                {
                    errors[k] = errors[k - 1];
                    best[k] = best[k - 1];
                }
                if (at < Shapes)
                {
                    errors[at] = error;
                    best[at] = shape;
                }
            }
        }
        int packed = 0;
        for (int k = 0; k < Shapes; k++) packed |= best[k] << (5 * k);
        shapes[block] = packed;
    }

    /// <summary>
    /// <paramref name="flags"/>: 1 a signed format, 2 the first launch (nothing in <paramref name="prev"/> yet), the threads per
    /// block from bit 2. The best of the block's shapes in one mode; what is better than <paramref name="prev"/>'s goes to <paramref name="next"/>, else that.
    /// </summary>
    private static void ModeKernel(Index1D index, ArrayView<uint> rgba, ArrayView<int> shapes, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> t,
        int which, int first, int width, int height, int flags)
    {
        bool signed = (flags & 1) != 0;
        int lanes = flags >> 2, block = index / lanes, lane = index - block * lanes, b = block * BlockInts;
        var px = LocalMemory.Allocate<int>(48);
        var palette = LocalMemory.Allocate<int>(48);    // [region * 8 + step][channel], one region: 16 steps
        var ends = LocalMemory.Allocate<int>(12);       // [region * 2 + end][channel]
        var wanted = LocalMemory.Allocate<float>(12);   // the same before rounding, on the scale of the pixels
        var steps = LocalMemory.Allocate<int>(16);
        var count = LocalMemory.Allocate<int>(16);      // pixels of each step
        var mean = LocalMemory.Allocate<float>(48);     // and their mean
        var best = LocalMemory.Allocate<int>(BlockInts);

        float bestError = (flags & 2) != 0 ? float.MaxValue : Interop.IntAsFloat((uint)prev[b + BError]);
        bool better = false;
        if (bestError > 0)
        {
            LoadBlock(rgba, first + block, width, height, signed, px);
            int mode = t[F.TMode + which];
            bool two = F.HasTwoRegions(mode);
            int shapesHere = two ? Shapes : 1;
            for (int k = 0; k < 12; k++) ends[k] = 0;
            for (int k = 0; k < shapesHere; k++)
                if (bestError > 0)
                {
                    int shape = two ? (shapes[block] >> (5 * k)) & 31 : 0;
                    int mask = two ? t[F.TMask + shape] : 0;
                    int anchor = two ? t[F.TAnchor + shape] : 0;
                    Begin(px, mask, two, wanted);
                    float last = float.MaxValue;
                    bool going = true;
                    for (int round = 0; round <= Rounds; round++)
                        if (going)
                        {
                            Round(wanted, ends, mode, signed);
                            if (round > 0) Settle(ends, count, mean, t, mode, signed);
                            Palette(ends, palette, t, mode, signed);
                            if (round > 0)
                            {
                                float error = 0;
                                for (int p = 0; p < 16; p++)
                                {
                                    int at = (((mask >> p) & 1) * 8 + steps[p]) * 3;
                                    float r = px[p * 3] - palette[at], g = px[p * 3 + 1] - palette[at + 1], bl = px[p * 3 + 2] - palette[at + 2];
                                    error += r * r + g * g + bl * bl;
                                }
                                if (error < bestError)
                                {
                                    bestError = error;
                                    better = true;
                                    Keep(best, error, which, shape, ends, steps);
                                }
                                going = (error < last) & (error > 0) & (round < Rounds);
                                last = error;
                            }
                            if (going)
                            {
                                Choose(px, palette, mask, two, steps);
                                Gather(px, mask, anchor, two, steps, count, mean, wanted, t);
                            }
                        }
                }
        }
        for (int k = 0; k < BlockInts; k++)
            if ((lanes == 1) | (k == lane)) next[b + k] = better ? best[k] : prev[b + k];
    }

    /// <summary>One more search around the winner: each endpoint a step to either side, with the best indices for it.</summary>
    private static void PolishKernel(Index1D index, ArrayView<uint> rgba, ArrayView<int> prev, ArrayView<int> next, ArrayView<int> t, int first, int width, int height, int flags)
    {
        bool signed = (flags & 1) != 0;
        int lanes = flags >> 2, block = index / lanes, lane = index - block * lanes, b = block * BlockInts;
        var px = LocalMemory.Allocate<int>(48);
        var palette = LocalMemory.Allocate<int>(48);
        var ends = LocalMemory.Allocate<int>(12);
        var steps = LocalMemory.Allocate<int>(16);
        var best = LocalMemory.Allocate<int>(BlockInts);
        for (int k = 0; k < BlockInts; k++) best[k] = prev[b + k];
        float bestError = Interop.IntAsFloat((uint)best[BError]);
        if (bestError > 0)
        {
            LoadBlock(rgba, first + block, width, height, signed, px);
            int which = best[BMode] & 15, shape = best[BMode] >> 4;
            int mode = t[F.TMode + which];
            bool two = F.HasTwoRegions(mode);
            int mask = two ? t[F.TMask + shape] : 0, anchor = two ? t[F.TAnchor + shape] : 0;
            int half = two ? 4 : 8, top = two ? 7 : 15, count = two ? 4 : 2;
            int most = Most(mode, signed), least = signed ? -most : 0;
            for (int k = 0; k < 12; k++)
            {
                int v = (best[BEnds + (k >> 1)] >> ((k & 1) * 16)) & 0xFFFF;
                ends[k] = signed ? (short)v : v;
            }
            for (int k = 0; k < count * 6; k++)
            {
                int at = k >> 1, was = ends[at], v = was + (k & 1) * 2 - 1;
                bool legal = (v >= least) & (v <= most);
                if (legal)
                {
                    ends[at] = v;
                    Palette(ends, palette, t, mode, signed);
                    float error = Choose(px, palette, mask, two, steps);
                    if (error < bestError)
                    {
                        bool turn0 = steps[0] >= half, turn1 = two & (steps[anchor] >= half);
                        // With the first region's endpoints turned, the differences are to the other one.
                        if (F.HasDifferences(mode))
                            for (int c = 0; c < 3; c++)
                            {
                                int from = ends[(turn0 ? 3 : 0) + c], reach = 1 << (F.OtherBits(mode, c) - 1);
                                for (int e = 0; e < count; e++)
                                {
                                    int d = ends[e * 3 + c] - from;
                                    legal &= (d >= -reach) & (d < reach);
                                }
                            }
                        if (legal)
                        {
                            for (int p = 0; p < 16; p++)
                                if (((mask >> p) & 1) != 0 ? turn1 : turn0) steps[p] = top - steps[p];
                            for (int c = 0; c < 6; c++)
                                if (c < 3 ? turn0 : turn1)
                                {
                                    int low = c < 3 ? c : c + 3, swap = ends[low];
                                    ends[low] = ends[low + 3];
                                    ends[low + 3] = swap;
                                }
                            bestError = error;
                            Keep(best, error, which, shape, ends, steps);
                        }
                    }
                    else legal = false;
                    if (!legal) ends[at] = was;
                }
            }
        }
        for (int k = 0; k < BlockInts; k++)
            if ((lanes == 1) | (k == lane)) next[b + k] = best[k];
    }

    /// <summary>The largest endpoint a mode can code.</summary>
    private static int Most(int mode, bool signed) => (1 << (F.BaseBits(mode) - (signed ? 1 : 0))) - 1;

    /// <summary>The endpoints to begin with: where each region's pixels end along its principal axis.</summary>
    private static void Begin(ArrayView<int> px, int mask, bool two, ArrayView<float> wanted)
    {
        int regions = two ? 2 : 1;
        for (int region = 0; region < regions; region++)
        {
            int n = 0, sr = 0, sg = 0, sb = 0;
            for (int p = 0; p < 16; p++)
                if (((mask >> p) & 1) == region)
                {
                    n++;
                    sr += px[p * 3];
                    sg += px[p * 3 + 1];
                    sb += px[p * 3 + 2];
                }
            float mr = sr / (float)n, mg = sg / (float)n, mb = sb / (float)n;
            float rr = 0, rg = 0, rb = 0, gg = 0, gb = 0, bb = 0;
            for (int p = 0; p < 16; p++)
                if (((mask >> p) & 1) == region)
                {
                    float r = px[p * 3] - mr, g = px[p * 3 + 1] - mg, b = px[p * 3 + 2] - mb;
                    rr += r * r; rg += r * g; rb += r * b;
                    gg += g * g; gb += g * b; bb += b * b;
                }
            Axis(rr, rg, rb, gg, gb, bb, out float x, out float y, out float z);
            float length = x * x + y * y + z * z, scale = length > 0 ? 1.0f / length : 0.0f;
            float low = float.MaxValue, high = -float.MaxValue;
            for (int p = 0; p < 16; p++)
                if (((mask >> p) & 1) == region)
                {
                    float along = ((px[p * 3] - mr) * x + (px[p * 3 + 1] - mg) * y + (px[p * 3 + 2] - mb) * z) * scale;
                    low = XMath.Min(low, along);
                    high = XMath.Max(high, along);
                }
            for (int e = 0; e < 2; e++)
            {
                float along = e == 0 ? low : high;
                wanted[(region * 2 + e) * 3] = mr + x * along;
                wanted[(region * 2 + e) * 3 + 1] = mg + y * along;
                wanted[(region * 2 + e) * 3 + 2] = mb + z * along;
            }
        }
    }

    /// <summary>The endpoints as the mode can code them, the others within reach of the first.</summary>
    private static void Round(ArrayView<float> wanted, ArrayView<int> ends, int mode, bool signed)
    {
        int count = F.HasTwoRegions(mode) ? 4 : 2, most = Most(mode, signed), least = signed ? -most : 0;
        bool differences = F.HasDifferences(mode);
        float scale = (most + 1) / 31744.0f;
        for (int c = 0; c < 3; c++)
        {
            int reach = 1 << (F.OtherBits(mode, c) - 1);
            for (int e = 0; e < count; e++)
            {
                int q = (int)(wanted[e * 3 + c] * scale);
                q = XMath.Clamp(q, least, most);
                if (differences & (e > 0)) q = XMath.Clamp(q, ends[c] - reach, ends[c] + reach - 1);
                ends[e * 3 + c] = q;
            }
        }
    }

    /// <summary>Move each endpoint of each channel by one while the error with these indices falls: over a channel it is the steps' distances from the means of their pixels.</summary>
    private static void Settle(ArrayView<int> ends, ArrayView<int> count, ArrayView<float> mean, ArrayView<int> t, int mode, bool signed)
    {
        bool two = F.HasTwoRegions(mode), differences = F.HasDifferences(mode);
        int bits = F.BaseBits(mode), endCount = two ? 4 : 2, perRegion = two ? 8 : 16, weights = two ? F.TWeight3 : F.TWeight4;
        int most = Most(mode, signed), least = signed ? -most : 0;
        for (int c = 0; c < 3; c++)
        {
            int reach = 1 << (F.OtherBits(mode, c) - 1);
            bool moving = true;
            for (int pass = 0; pass < Moves; pass++)
                if (moving)
                {
                    moving = false;
                    for (int e = 0; e < endCount; e++)
                    {
                        int region = e >> 1;
                        float now = 0;
                        for (int turn = 0; turn < 3; turn++)
                        {
                            // As it is, one less, one more.
                            int was = ends[e * 3 + c], v = was + (turn == 0 ? 0 : turn * 2 - 3);
                            bool legal = (v >= least) & (v <= most);
                            if (differences & (turn > 0))
                                for (int o = 1; o < endCount; o++)
                                {
                                    int d = (o == e ? v : ends[o * 3 + c]) - (e == 0 ? v : ends[c]);
                                    legal &= (d >= -reach) & (d < reach);
                                }
                            if (legal)
                            {
                                ends[e * 3 + c] = v;
                                int a = F.Unquantize(ends[region * 6 + c], bits, signed), b = F.Unquantize(ends[region * 6 + 3 + c], bits, signed);
                                float error = 0;
                                for (int s = 0; s < perRegion; s++)
                                {
                                    float d = F.Between(a, b, t[weights + s], signed) - mean[(region * 8 + s) * 3 + c];
                                    error += count[region * 8 + s] * d * d;
                                }
                                if (turn == 0) now = error;
                                else if (error < now)
                                {
                                    now = error;
                                    moving = true;
                                }
                                else ends[e * 3 + c] = was;
                            }
                        }
                    }
                }
        }
    }

    /// <summary>What the decoder shows for each step of each region.</summary>
    private static void Palette(ArrayView<int> ends, ArrayView<int> palette, ArrayView<int> t, int mode, bool signed)
    {
        bool two = F.HasTwoRegions(mode);
        int bits = F.BaseBits(mode), regions = two ? 2 : 1, perRegion = two ? 8 : 16, weights = two ? F.TWeight3 : F.TWeight4;
        for (int region = 0; region < regions; region++)
            for (int c = 0; c < 3; c++)
            {
                int a = F.Unquantize(ends[region * 6 + c], bits, signed), b = F.Unquantize(ends[region * 6 + 3 + c], bits, signed);
                for (int s = 0; s < perRegion; s++) palette[(region * 8 + s) * 3 + c] = F.Between(a, b, t[weights + s], signed);
            }
    }

    /// <summary>The nearest step for every pixel; returns the error.</summary>
    private static float Choose(ArrayView<int> px, ArrayView<int> palette, int mask, bool two, ArrayView<int> steps)
    {
        float total = 0;
        int perRegion = two ? 8 : 16;
        for (int p = 0; p < 16; p++)
        {
            int from = ((mask >> p) & 1) * 8, step = 0;
            float least = float.MaxValue;
            for (int s = 0; s < perRegion; s++)
            {
                int at = (from + s) * 3;
                float r = px[p * 3] - palette[at], g = px[p * 3 + 1] - palette[at + 1], b = px[p * 3 + 2] - palette[at + 2];
                float error = r * r + g * g + b * b;
                if (error < least)
                {
                    least = error;
                    step = s;
                }
            }
            steps[p] = step;
            total += least;
        }
        return total;
    }

    /// <summary>
    /// Turn the regions whose first pixel needs the bit it does not have, count the pixels of each step and their means, and
    /// draw a straight line through each region's pixels over the steps' weights: its ends are the endpoints wanted next.
    /// </summary>
    private static void Gather(ArrayView<int> px, int mask, int anchor, bool two, ArrayView<int> steps, ArrayView<int> count, ArrayView<float> mean, ArrayView<float> wanted, ArrayView<int> t)
    {
        int half = two ? 4 : 8, top = two ? 7 : 15, regions = two ? 2 : 1, weights = two ? F.TWeight3 : F.TWeight4;
        bool turn0 = steps[0] >= half, turn1 = two & (steps[anchor] >= half);
        for (int s = 0; s < 16; s++) count[s] = 0;
        for (int s = 0; s < 48; s++) mean[s] = 0;
        for (int p = 0; p < 16; p++)
        {
            int region = (mask >> p) & 1;
            if (region != 0 ? turn1 : turn0) steps[p] = top - steps[p];
            int at = region * 8 + steps[p];
            count[at]++;
            for (int c = 0; c < 3; c++) mean[at * 3 + c] += px[p * 3 + c];   // a sum first: whole numbers below 2^24
        }
        for (int region = 0; region < regions; region++)
        {
            int n = 0, w1 = 0, w2 = 0;
            for (int s = 0; s <= top; s++)
            {
                int k = count[region * 8 + s], w = t[weights + s];
                n += k;
                w1 += k * w;
                w2 += k * w * w;
            }
            int spread = n * w2 - w1 * w1;
            for (int c = 0; c < 3; c++)
            {
                int sum = 0, weighted = 0;
                for (int s = 0; s <= top; s++)
                {
                    int at = region * 8 + s, v = (int)mean[at * 3 + c];
                    sum += v;
                    weighted += v * t[weights + s];
                    if (count[at] > 1) mean[at * 3 + c] = v / (float)count[at];
                }
                float slope = spread > 0 ? (n * weighted - w1 * sum) / (float)spread : 0.0f;
                float low = (sum - slope * w1) / n;
                wanted[region * 6 + c] = low;
                wanted[region * 6 + 3 + c] = low + 64.0f * slope;
            }
        }
    }

    private static void Keep(ArrayView<int> best, float error, int which, int shape, ArrayView<int> ends, ArrayView<int> steps)
    {
        best[BError] = (int)Interop.FloatAsInt(error);
        best[BMode] = which | shape << 4;
        for (int k = 0; k < 6; k++) best[BEnds + k] = (ends[k * 2] & 0xFFFF) | ends[k * 2 + 1] << 16;
        for (int k = 0; k < 2; k++)
        {
            int v = 0;
            for (int p = 0; p < 8; p++) v |= steps[k * 8 + p] << (4 * p);
            best[BSteps + k] = v;
        }
    }

    private static int End(ArrayView<int> best, int b, int at) => (best[b + BEnds + (at >> 1)] >> ((at & 1) * 16)) & 0xFFFF;

    /// <summary>The part of a field that begins <paramref name="at"/> bits after a word's first bit (or before it) which lies in the word.</summary>
    private static uint InWord(uint field, int at)
    {
        if (at >= 32 | at <= -32) return 0;
        return at >= 0 ? field << at : field >> -at;
    }

    /// <summary>One thread per word of a block: its mode's code, the endpoints, the partition and the indices.</summary>
    private static void PackKernel(Index1D index, ArrayView<int> best, ArrayView<byte> blocks, ArrayView<int> t)
    {
        int b = (index >> 2) * BlockInts, from = (index & 3) * 32;
        int which = best[b + BMode] & 15, shape = best[b + BMode] >> 4;
        int mode = t[F.TMode + which];
        bool two = F.HasTwoRegions(mode), differences = F.HasDifferences(mode);
        uint v = from == 0 ? (uint)mode & 31u : 0u;
        for (int c = 0; c < 3; c++)
        {
            int first = End(best, b, c);
            for (int r = 0; r < Bc6hTables.RunStride; r++)
            {
                int run = t[F.TRun + (which * 3 + c) * Bc6hTables.RunStride + r];
                int end = run & 3;
                int value = End(best, b, end * 3 + c);
                if (differences & (end > 0)) value -= first;
                v |= InWord((uint)(value >> (run >> 14)) & ((1u << ((run >> 9) & 31)) - 1u), ((run >> 2) & 127) - from);
            }
        }
        if (two) v |= InWord((uint)shape, 77 - from);
        int anchor = two ? t[F.TAnchor + shape] : 0, bits = two ? 3 : 4;
        for (int p = 0; p < 16; p++)
        {
            int at = (two ? 82 : 65) + p * bits - (p > 0 ? 1 : 0) - (two & (p > anchor) ? 1 : 0);
            v |= InWord((uint)(best[b + BSteps + (p >> 3)] >> (4 * (p & 7))) & 15u, at - from);
        }
        int o = index * 4;
        blocks[o] = (byte)v;
        blocks[o + 1] = (byte)(v >> 8);
        blocks[o + 2] = (byte)(v >> 16);
        blocks[o + 3] = (byte)(v >> 24);
    }
}
