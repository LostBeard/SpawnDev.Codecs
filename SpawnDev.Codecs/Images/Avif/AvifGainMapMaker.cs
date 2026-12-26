// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Makes a gain map (ISO 21496-1) from two pictures of the same thing, one for SDR displays and one for brighter ones, say: the reverse of AvifToneMapper.
//   gain = log2((alternate + its offset) / (base + its offset)), in linear light, for each colour or for the luminance alone;
//   the map holds (gain - smallest) / (largest - smallest).
//
// Which primaries the gain counts in, the offsets, the headrooms and which gains are left out as outliers follows libavif 1.4 (gainmap.c, BSD 2-Clause, see NOTICE.md). Three differences on
// purpose: a smaller map is the mean of the gains it stands for, before they are rounded (libavif scales the finished 8-bit planes); its samples lie in the middles of their areas, where
// AvifToneMapper looks for them; and no kernel computes a logarithm, because backends differ in them. A gain is the difference of two logarithms, each taken from a table the host
// makes, in integers that count in 2^-24: every backend makes the same map.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>What the kernels that make a gain map need to know.</summary>
public struct AvifGainArg
{
    /// <summary>The pictures' size and the map's; how many pixels across and down a sample of it stands for.</summary>
    public int Width, Height, MapWidth, MapHeight, Scale;
    /// <summary>1: 16 bits a colour.</summary>
    public int BaseWide, AlternateWide;
    /// <summary>1: the base picture, or 2: the alternate one goes through the matrix M first. 0: they have the same primaries.</summary>
    public int Converts;
    /// <summary>1 (the gain of the luminance) or 3.</summary>
    public int Channels;
    /// <summary>1: the gain counts the other way round, because the alternate picture is the darker one.</summary>
    public int Reversed;
    /// <summary>The matrix.</summary>
    public float Rr, Rg, Rb, Gr, Gg, Gb, Br, Bg, Bb;
    /// <summary>What the colours add to the luminance.</summary>
    public float LumaRed, LumaGreen, LumaBlue;
    /// <summary>The offsets.</summary>
    public float BaseRed, BaseGreen, BaseBlue, AlternateRed, AlternateGreen, AlternateBlue;
    /// <summary>The smallest and largest gain that counts.</summary>
    public int MinRed, MinGreen, MinBlue, MaxRed, MaxGreen, MaxBlue;
    /// <summary>The bits of a gain that are left out so that what is counted stays exact in a float, and the factors from there to a bucket of the histogram, or to a sample of the map.</summary>
    public int ShiftRed, ShiftGreen, ShiftBlue;
    /// <summary>See <see cref="ShiftRed"/>.</summary>
    public float FactorRed, FactorGreen, FactorBlue;
    /// <summary>The histogram's buckets.</summary>
    public int BucketsRed, BucketsGreen, BucketsBlue;
}

internal sealed class AvifGainMapMaker : IDisposable
{
    private const int Values = 65536, LogBits = 12, MostBuckets = 10000;
    /// <summary>A gain's unit is 2^-Fraction.</summary>
    internal const int Fraction = 24;
    /// <summary>The largest <see cref="AvifGainMapOptions.Scale"/>.</summary>
    internal const int MostScale = 8;
    // what the kernels find: the brightest light of both pictures and how far below 0 the converted one goes (floats that are not negative, whose bits are in the same order), the gains' range
    private const int BaseLight = 0, AlternateLight = 1, Below = 2, Least = 5, Most = 8, Facts = 11;

    private readonly Accelerator _accelerator;
    private readonly StageBuffer<float> _light;
    private readonly StageBuffer<int> _logs, _gains, _facts, _histogram;
    private readonly StageBuffer<byte> _map;
    private (int, int)? _lightOf;
    private bool _hasLogs;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<float>, ArrayView<int>, AvifGainArg> _look = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<int>, AvifGainArg> _gain = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, AvifGainArg> _count = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, AvifGainArg> _write = null!;
    private Task? _kernelsLoad;

    public AvifGainMapMaker(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _light = new StageBuffer<float>(accelerator);
        _logs = new StageBuffer<int>(accelerator);
        _gains = new StageBuffer<int>(accelerator);
        _facts = new StageBuffer<int>(accelerator);
        _histogram = new StageBuffer<int>(accelerator);
        _map = new StageBuffer<byte>(accelerator);
    }

    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, () => KernelLoadBatch.TogetherAsync(_accelerator,
                async () => _look = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<float>, ArrayView<int>, AvifGainArg>(LookKernel),
                async () => _gain = await _accelerator.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<float>, ArrayView<int>, ArrayView<int>, ArrayView<int>, AvifGainArg>(GainKernel),
                async () => _count = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, AvifGainArg>(CountKernel),
                async () => _write = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, AvifGainArg>(WriteKernel)));
        return _kernelsLoad;
    }

    // ------------------------------------------------------------------
    // What the host decides
    // ------------------------------------------------------------------

    /// <summary>
    /// The primaries the gain counts in: those in which the pure colours of the other set go the less below 0, so more or less the larger set. A gain of negative light does not exist, and
    /// large offsets against that are seen where a display is between the two pictures. True: the base's.
    /// </summary>
    internal static bool CountsInBase(int ofBase, int ofAlternate)
    {
        if (ofBase == ofAlternate) return true;
        double[] toAlternate = Matrix(ofBase, ofAlternate), toBase = Matrix(ofAlternate, ofBase);
        return Math.Min(0, toAlternate.Min()) <= Math.Min(0, toBase.Min());
    }

    private static double[] Matrix(int from, int to) => AvifCurves.Primaries(from, to) ?? throw new NotSupportedException($"AVIF: the primaries {from} or {to} of H.273 are not known here.");

    /// <summary>BT.709's for primaries nobody named.</summary>
    private static int Said(int primaries) => primaries == 2 ? 1 : primaries;

    /// <summary>What red, green and blue of these primaries add to the luminance.</summary>
    private static double[] Luminance(int primaries)
    {
        // (the green row of the way to XYZ, by way of BT.709, whose numbers H.273 gives; so the white point's adaption does not count)
        double[] own = Matrix(primaries, 1);
        const double r = 0.2126390058715104, g = 0.7151686787677559, b = 0.0721923153607337;
        return new[] { r * own[0] + g * own[3] + b * own[6], r * own[1] + g * own[4] + b * own[7], r * own[2] + g * own[5] + b * own[8] };
    }

    /// <summary>
    /// The gains that count: without the outliers, a thousandth of all pixels at most, that lie apart from the others. <paramref name="counts"/>: the histogram, whose buckets divide the range from
    /// <paramref name="least"/> to <paramref name="most"/>.
    /// </summary>
    internal static (int Least, int Most) WithoutOutliers(ReadOnlySpan<int> counts, int least, int most, long pixels)
    {
        long allowed = (long)Math.Round(pixels * 0.001 / 2, MidpointRounding.AwayFromZero);
        double bucket = ((double)most - least) / counts.Length;
        int Bound(int k) => (int)Math.Round(least + k * bucket);
        (int from, int to) = (least, most);
        long left = 0, right = 0;
        for (int k = 0; k < counts.Length; k++)
        {
            left += counts[k];
            if (left > allowed) break;
            if (counts[k] == 0) from = Bound(k + 1);
        }
        for (int k = counts.Length - 1; k >= 0; k--)
        {
            right += counts[k];
            if (right > allowed) break;
            if (counts[k] == 0) to = Bound(k);
        }
        return (from, to);
    }

    /// <summary>The shift that keeps <paramref name="count"/> times a number up to <paramref name="range"/> below 2^24, where a float is exact.</summary>
    private static int Shift(long range, int count)
    {
        int shift = 0;
        while ((range >> shift) * count >= 1 << 24) shift++;
        return shift;
    }

    private void MakeTables(int ofBase, int ofAlternate)
    {
        if (!_hasLogs)
        {
            var logs = new int[(1 << LogBits) + 1];
            for (int k = 0; k < logs.Length; k++) logs[k] = (int)Math.Round(Math.Log2(1 + k / (double)(1 << LogBits)) * (1 << Fraction));
            _logs.Ensure(logs.Length).CopyFromCPU(logs);
            _hasLogs = true;
        }
        if (_lightOf == (ofBase, ofAlternate)) return;
        _lightOf = null;
        var light = new float[2 * Values];
        for (int k = 0; k < Values; k++)
        {
            light[k] = (float)AvifCurves.Light(ofBase, k / 65535.0)!.Value;
            light[Values + k] = (float)AvifCurves.Light(ofAlternate, k / 65535.0)!.Value;
        }
        _light.Ensure(light.Length).SubView(0, light.Length).CopyFromCPU(light);
        _lightOf = (ofBase, ofAlternate);
    }

    /// <summary>
    /// Makes the map: RGBA with 16 bits a colour, opaque, in a buffer that the next call writes again. The options are checked, the kernels loaded.
    /// </summary>
    public async Task<(ArrayView1D<byte, Stride1D.Dense> Map, AvifGainMapInfo Info)> MakeAsync(
        ArrayView1D<byte, Stride1D.Dense> picture, ArrayView1D<byte, Stride1D.Dense> alternate, int width, int height, AvifEncodeOptions o, AvifGainMapOptions g)
    {
        int ofBase = Said(o.ColorPrimaries), ofAlternate = Said(g.AlternatePrimaries), pixels = checked(width * height);
        bool countsInBase = CountsInBase(ofBase, ofAlternate);
        double[] matrix = ofBase == ofAlternate ? new double[9] : countsInBase ? Matrix(ofAlternate, ofBase) : Matrix(ofBase, ofAlternate), luma = Luminance(countsInBase ? ofBase : ofAlternate);
        MakeTables(o.TransferCharacteristics, g.AlternateTransfer);

        var a = new AvifGainArg
        {
            Width = width, Height = height, Scale = g.Scale, MapWidth = (width + g.Scale - 1) / g.Scale, MapHeight = (height + g.Scale - 1) / g.Scale,
            BaseWide = o.InputFormat == PixelFormat.Rgba16 ? 1 : 0, AlternateWide = g.AlternateFormat == PixelFormat.Rgba16 ? 1 : 0,
            Converts = ofBase == ofAlternate ? 0 : countsInBase ? 2 : 1, Channels = g.Monochrome ? 1 : 3,
            Rr = (float)matrix[0], Rg = (float)matrix[1], Rb = (float)matrix[2], Gr = (float)matrix[3], Gg = (float)matrix[4], Gb = (float)matrix[5],
            Br = (float)matrix[6], Bg = (float)matrix[7], Bb = (float)matrix[8], LumaRed = (float)luma[0], LumaGreen = (float)luma[1], LumaBlue = (float)luma[2],
        };

        // how bright the pictures are, and whether the converted one has negative light
        var facts = _facts.Ensure(Facts).SubView(0, Facts);
        var start = new int[Facts];
        for (int c = 0; c < 3; c++) (start[Least + c], start[Most + c]) = (int.MaxValue, int.MinValue);
        facts.CopyFromCPU(start);
        _look(pixels, picture, alternate, _light.View, facts, a);
        await _accelerator.SynchronizeAsync();
        int[] found = await facts.CopyToHostAsync();
        double Light(int k) => BitConverter.Int32BitsToSingle(found[k]);
        // (a picture that nowhere reaches SDR white is still one for SDR displays)
        static double Headroom(double brightest) => Math.Round(Math.Log2(Math.Max(1, brightest)) * 65536) / 65536;
        double low = g.BaseHeadroom ?? Headroom(Light(BaseLight)), high = g.AlternateHeadroom ?? Headroom(Light(AlternateLight));
        if (low == high)
            throw new ArgumentException($"Both pictures are for displays with a headroom of {low:0.###}: a gain map between them would never count. Set {nameof(AvifGainMapOptions.BaseHeadroom)} and {nameof(AvifGainMapOptions.AlternateHeadroom)} if they are not.", nameof(g));

        const double offset = 1 / 64.0, mostOffset = 0.1;
        double[] baseOffset = { offset, offset, offset }, alternateOffset = { offset, offset, offset };
        for (int c = 0; c < 3 && !g.Monochrome; c++)
        {
            double below = Light(Below + c);
            if (below <= 1e-10) continue;
            // (counted in 2^-16 upwards, so that what the file says is what is used here)
            double more = Math.Min(Math.Ceiling((offset + below) * 65536) / 65536, Math.Round(mostOffset * 65536) / 65536);
            if (countsInBase) alternateOffset[c] = more; else baseOffset[c] = more;
        }
        (a.BaseRed, a.BaseGreen, a.BaseBlue) = ((float)baseOffset[0], (float)baseOffset[1], (float)baseOffset[2]);
        (a.AlternateRed, a.AlternateGreen, a.AlternateBlue) = ((float)alternateOffset[0], (float)alternateOffset[1], (float)alternateOffset[2]);
        a.Reversed = high < low ? 1 : 0;

        // the gains, and their range
        _gain(pixels, picture, alternate, _light.View, _logs.View, _gains.Ensure((long)pixels * a.Channels), facts, a);
        await _accelerator.SynchronizeAsync();
        found = await facts.CopyToHostAsync();
        int[] least = found.AsSpan(Least, 3).ToArray(), most = found.AsSpan(Most, 3).ToArray();
        if (g.Monochrome) (least[1], least[2], most[1], most[2]) = (least[0], least[0], most[0], most[0]);

        // without outliers
        const double width100 = (1 << Fraction) / 100.0;   // a bucket: a hundredth
        var buckets = new int[3];
        for (int c = 0; c < a.Channels; c++)
        {
            double range = (double)most[c] - least[c];
            if (range > 2 * width100 && Math.Round(pixels * 0.001 / 2, MidpointRounding.AwayFromZero) > 0) buckets[c] = (int)Math.Min(Math.Ceiling(range / width100), MostBuckets);
        }
        if (buckets.Max() > 0)
        {
            SetRange(ref a, least, most, 1, buckets);
            (a.BucketsRed, a.BucketsGreen, a.BucketsBlue) = (buckets[0], buckets[1], buckets[2]);
            var histogram = _histogram.Ensure(3 * MostBuckets).SubView(0, 3 * MostBuckets);
            histogram.MemSetToZero();
            _count(pixels, _gains.View, histogram, a);
            await _accelerator.SynchronizeAsync();
            int[] counts = await histogram.CopyToHostAsync();
            for (int c = 0; c < a.Channels; c++)
                if (buckets[c] > 0) (least[c], most[c]) = WithoutOutliers(counts.AsSpan(c * MostBuckets, buckets[c]), least[c], most[c], pixels);
            if (g.Monochrome) (least[1], least[2], most[1], most[2]) = (least[0], least[0], most[0], most[0]);
        }

        // the map
        SetRange(ref a, least, most, g.Scale * g.Scale, new[] { 65535, 65535, 65535 });
        int samples = a.MapWidth * a.MapHeight;
        var map = _map.Ensure(8L * samples).SubView(0, 8L * samples);
        _write(samples, _gains.View, map, a);
        await _accelerator.SynchronizeAsync();

        static (double, double, double) Three(double[] v) => (v[0], v[1], v[2]);
        double[] Gains(int[] v) => v.Select(x => x / (double)(1 << Fraction)).ToArray();
        return (map, new AvifGainMapInfo(a.MapWidth, a.MapHeight, g.BitDepth, g.Chroma, g.Monochrome, 1, 1, low, high, Three(Gains(least)), Three(Gains(most)), (1, 1, 1), Three(baseOffset),
            Three(alternateOffset), countsInBase, g.AlternatePrimaries, g.AlternateTransfer, g.AlternateIccProfile));
    }

    /// <summary>The range that counts, and the factors that bring <paramref name="count"/> gains together from it to <paramref name="top"/>.</summary>
    private static void SetRange(ref AvifGainArg a, int[] least, int[] most, int count, int[] top)
    {
        var shift = new int[3];
        var factor = new float[3];
        for (int c = 0; c < 3; c++)
        {
            long range = Math.Max(0L, (long)most[c] - least[c]);
            shift[c] = Shift(range, count);
            range = (range >> shift[c]) * count;
            factor[c] = range == 0 ? 0 : (float)(top[c] / (double)range);
        }
        (a.MinRed, a.MinGreen, a.MinBlue) = (least[0], least[1], least[2]);
        (a.MaxRed, a.MaxGreen, a.MaxBlue) = (most[0], most[1], most[2]);
        (a.ShiftRed, a.ShiftGreen, a.ShiftBlue) = (shift[0], shift[1], shift[2]);
        (a.FactorRed, a.FactorGreen, a.FactorBlue) = (factor[0], factor[1], factor[2]);
    }

    // ------------------------------------------------------------------
    // Kernels
    // ------------------------------------------------------------------

    /// <summary>A colour as one of 65536 values.</summary>
    private static int Value(ArrayView<byte> pixels, int at, int wide) => wide != 0 ? pixels[2 * at] | pixels[2 * at + 1] << 8 : pixels[at] * 257;

    private static int Positive(float x) => x > 0 ? (int)Interop.FloatAsInt(x) : 0;

    /// <summary>The brightest light of both pictures, and the deepest below 0 of the one that is converted.</summary>
    private static void LookKernel(Index1D index, ArrayView<byte> picture, ArrayView<byte> alternate, ArrayView<float> light, ArrayView<int> facts, AvifGainArg a)
    {
        uint zero = (uint)(a.Width >> 31);
        int p = 4 * index.X, q = p;
        float r0 = light[Value(picture, p, a.BaseWide)], g0 = light[Value(picture, p + 1, a.BaseWide)], b0 = light[Value(picture, p + 2, a.BaseWide)];
        float r1 = light[Values + Value(alternate, q, a.AlternateWide)], g1 = light[Values + Value(alternate, q + 1, a.AlternateWide)], b1 = light[Values + Value(alternate, q + 2, a.AlternateWide)];
        if (a.Converts != 0)
        {
            float r = a.Converts == 1 ? r0 : r1, g = a.Converts == 1 ? g0 : g1, b = a.Converts == 1 ? b0 : b1;
            float red = AvifToneMapper.Row(a.Rr, a.Rg, a.Rb, r, g, b, zero), green = AvifToneMapper.Row(a.Gr, a.Gg, a.Gb, r, g, b, zero), blue = AvifToneMapper.Row(a.Br, a.Bg, a.Bb, r, g, b, zero);
            Atomic.Max(ref facts[Below], Positive(-red));
            Atomic.Max(ref facts[Below + 1], Positive(-green));
            Atomic.Max(ref facts[Below + 2], Positive(-blue));
            if (a.Converts == 1)
            {
                r0 = red;
                g0 = green;
                b0 = blue;
            }
            else
            {
                r1 = red;
                g1 = green;
                b1 = blue;
            }
        }
        if (a.Channels == 1)
        {
            r0 = AvifToneMapper.Row(a.LumaRed, a.LumaGreen, a.LumaBlue, r0, g0, b0, zero);
            r1 = AvifToneMapper.Row(a.LumaRed, a.LumaGreen, a.LumaBlue, r1, g1, b1, zero);
            g0 = r0;
            b0 = r0;
            g1 = r1;
            b1 = r1;
        }
        Atomic.Max(ref facts[BaseLight], IntrinsicMath.Max(Positive(r0), IntrinsicMath.Max(Positive(g0), Positive(b0))));
        Atomic.Max(ref facts[AlternateLight], IntrinsicMath.Max(Positive(r1), IntrinsicMath.Max(Positive(g1), Positive(b1))));
    }

    /// <summary>log2 of a light and its offset, in 2^-24; of no more than 2^-33 (libavif has 10^-10 there) that of 2^-33.</summary>
    private static int Log(ArrayView<int> logs, float light, float offset, uint zero)
    {
        int bits = IntrinsicMath.Max(Positive(ExactFloat.Add(light, offset, zero)), (127 - 33) << 23);
        int mantissa = bits & 0x7FFFFF, k = mantissa >> (23 - LogBits), rest = mantissa & ((1 << (23 - LogBits)) - 1);
        return ((bits >> 23) - 127) * (1 << Fraction) + logs[k] + (((logs[k + 1] - logs[k]) * rest + (1 << (22 - LogBits))) >> (23 - LogBits));
    }

    private static void GainKernel(Index1D index, ArrayView<byte> picture, ArrayView<byte> alternate, ArrayView<float> light, ArrayView<int> logs, ArrayView<int> gains, ArrayView<int> facts, AvifGainArg a)
    {
        uint zero = (uint)(a.Width >> 31);
        int i = index.X, p = 4 * i, q = p;
        float r0 = light[Value(picture, p, a.BaseWide)], g0 = light[Value(picture, p + 1, a.BaseWide)], b0 = light[Value(picture, p + 2, a.BaseWide)];
        float r1 = light[Values + Value(alternate, q, a.AlternateWide)], g1 = light[Values + Value(alternate, q + 1, a.AlternateWide)], b1 = light[Values + Value(alternate, q + 2, a.AlternateWide)];
        if (a.Converts != 0)
        {
            float r = a.Converts == 1 ? r0 : r1, g = a.Converts == 1 ? g0 : g1, b = a.Converts == 1 ? b0 : b1;
            float red = AvifToneMapper.Row(a.Rr, a.Rg, a.Rb, r, g, b, zero), green = AvifToneMapper.Row(a.Gr, a.Gg, a.Gb, r, g, b, zero), blue = AvifToneMapper.Row(a.Br, a.Bg, a.Bb, r, g, b, zero);
            if (a.Converts == 1)
            {
                r0 = red;
                g0 = green;
                b0 = blue;
            }
            else
            {
                r1 = red;
                g1 = green;
                b1 = blue;
            }
        }
        int sign = 1 - 2 * a.Reversed;
        if (a.Channels == 1)
        {
            float y0 = AvifToneMapper.Row(a.LumaRed, a.LumaGreen, a.LumaBlue, r0, g0, b0, zero), y1 = AvifToneMapper.Row(a.LumaRed, a.LumaGreen, a.LumaBlue, r1, g1, b1, zero);
            int gain = sign * (Log(logs, y1, a.AlternateRed, zero) - Log(logs, y0, a.BaseRed, zero));
            gains[i] = gain;
            Atomic.Min(ref facts[Least], gain);
            Atomic.Max(ref facts[Most], gain);
        }
        else
        {
            int red = sign * (Log(logs, r1, a.AlternateRed, zero) - Log(logs, r0, a.BaseRed, zero));
            int green = sign * (Log(logs, g1, a.AlternateGreen, zero) - Log(logs, g0, a.BaseGreen, zero));
            int blue = sign * (Log(logs, b1, a.AlternateBlue, zero) - Log(logs, b0, a.BaseBlue, zero));
            gains[3 * i] = red;
            gains[3 * i + 1] = green;
            gains[3 * i + 2] = blue;
            Atomic.Min(ref facts[Least], red);
            Atomic.Max(ref facts[Most], red);
            Atomic.Min(ref facts[Least + 1], green);
            Atomic.Max(ref facts[Most + 1], green);
            Atomic.Min(ref facts[Least + 2], blue);
            Atomic.Max(ref facts[Most + 2], blue);
        }
    }

    /// <summary>To the nearest whole number of a product, but no more than <paramref name="most"/>.</summary>
    private static int Scaled(int value, float factor, int most, uint zero) => IntrinsicMath.Min((int)ExactFloat.Add(ExactFloat.Mul(value, factor, zero), 0.5f, zero), most);

    private static void CountKernel(Index1D index, ArrayView<int> gains, ArrayView<int> histogram, AvifGainArg a)
    {
        uint zero = (uint)(a.Width >> 31);
        int at = index.X * a.Channels;
        if (a.BucketsRed > 0) Atomic.Add(ref histogram[Scaled((gains[at] - a.MinRed) >> a.ShiftRed, a.FactorRed, a.BucketsRed - 1, zero)], 1);
        if (a.BucketsGreen > 0) Atomic.Add(ref histogram[MostBuckets + Scaled((gains[at + 1] - a.MinGreen) >> a.ShiftGreen, a.FactorGreen, a.BucketsGreen - 1, zero)], 1);
        if (a.BucketsBlue > 0) Atomic.Add(ref histogram[2 * MostBuckets + Scaled((gains[at + 2] - a.MinBlue) >> a.ShiftBlue, a.FactorBlue, a.BucketsBlue - 1, zero)], 1);
    }

    /// <summary>The first pixel of a sample's area: sample * size / samples, without numbers above 31 bits.</summary>
    private static int First(int sample, int size, int samples, int scale)
        => sample * scale - (sample * (samples * scale - size) + samples - 1) / samples;

    private static void WriteKernel(Index1D index, ArrayView<int> gains, [ExclusiveWordWrites] ArrayView<byte> map, AvifGainArg a)
    {
        uint zero = (uint)(a.Width >> 31);
        int i = index.X, y = i / a.MapWidth, x = i - y * a.MapWidth, second = a.Channels == 1 ? 0 : 1, third = 2 * second;
        int left = First(x, a.Width, a.MapWidth, a.Scale), top = First(y, a.Height, a.MapHeight, a.Scale), count = a.Scale * a.Scale;
        int red = 0, green = 0, blue = 0;
        for (int k = 0; k < count; k++)
        {
            int down = k / a.Scale, across = k - down * a.Scale;
            int at = (IntrinsicMath.Min(top + down, a.Height - 1) * a.Width + IntrinsicMath.Min(left + across, a.Width - 1)) * a.Channels;
            red += (IntrinsicMath.Clamp(gains[at], a.MinRed, a.MaxRed) - a.MinRed) >> a.ShiftRed;
            green += (IntrinsicMath.Clamp(gains[at + second], a.MinGreen, a.MaxGreen) - a.MinGreen) >> a.ShiftGreen;
            blue += (IntrinsicMath.Clamp(gains[at + third], a.MinBlue, a.MaxBlue) - a.MinBlue) >> a.ShiftBlue;
        }
        red = Scaled(red, a.FactorRed, 65535, zero);
        green = Scaled(green, a.FactorGreen, 65535, zero);
        blue = Scaled(blue, a.FactorBlue, 65535, zero);
        int o = 8 * i;
        map[o] = (byte)red;
        map[o + 1] = (byte)(red >> 8);
        map[o + 2] = (byte)green;
        map[o + 3] = (byte)(green >> 8);
        map[o + 4] = (byte)blue;
        map[o + 5] = (byte)(blue >> 8);
        map[o + 6] = 255;
        map[o + 7] = 255;
    }

    public void Dispose()
    {
        _light.Dispose();
        _logs.Dispose();
        _gains.Dispose();
        _facts.Dispose();
        _histogram.Dispose();
        _map.Dispose();
    }
}
