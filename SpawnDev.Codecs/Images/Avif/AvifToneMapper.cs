// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Applies a gain map (ISO 21496-1) to a picture:
//   alternate = (base + base offset) * 2^(w * lerp(minimum, maximum, map ^ (1 / gamma))) - alternate offset, in linear light, for each colour.
//
// No kernel here computes a power or a logarithm: backends differ in them, and WGSL promises little. The host works out three tables in double precision:
//   - Light: the linear light of each of the 65536 values a colour of the base picture can have;
//   - Factor: 2^(w * ...) for each of the 65536 values of the map, for each colour (between two of them, where a small map is enlarged, on the line that joins them);
//   - Begin: for the way back, the light at which each output value begins. The kernel finds the value by halving, so the curve is right to the nearest output step.
// What is left are products and sums that are rounded one by one (ExactFloat), so that every backend writes the same picture.
//
// White of an SDR picture is 1 (203 nits, ITU-R BT.2408), as in libavif, whose results this follows (gainmap.c, BSD 2-Clause, see NOTICE.md). Two differences on
// purpose: a map that is smaller than the picture is interpolated between the middles of the areas its samples cover, as chroma is (libavif's filter pins the corner samples
// to the corner pixels), and the base picture goes in with 16 bits a colour instead of its own 8, 10 or 12.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>What the Tone kernel needs to know.</summary>
public struct AvifToneArg
{
    /// <summary>The picture's size and the map's.</summary>
    public int Width, Height, MapWidth, MapHeight;
    /// <summary>Where the tables begin: the factors of red, green and blue, and the light the output values begin at.</summary>
    public int RedAt, GreenAt, BlueAt, BeginAt;
    /// <summary>The largest output value: 255, or 65535 (then 8 bytes a pixel).</summary>
    public int Max;
    /// <summary>1: the base picture goes through the matrix In first, the result through Out.</summary>
    public int UsesIn, UsesOut;
    /// <summary>Added before the gain, and taken away behind it.</summary>
    public float AddRed, AddGreen, AddBlue, TakeRed, TakeGreen, TakeBlue;
    /// <summary>The base's primaries to those the gain counts in.</summary>
    public float InRr, InRg, InRb, InGr, InGg, InGb, InBr, InBg, InBb;
    /// <summary>Those to the output's.</summary>
    public float OutRr, OutRg, OutRb, OutGr, OutGg, OutGb, OutBr, OutBg, OutBb;
}

/// <summary>What a gain map is applied for.</summary>
/// <param name="Headroom">The display's, inside what the file has.</param>
/// <param name="Weight">How much the map counts: 0 the base picture, 1 or -1 the alternate one.</param>
/// <param name="Primaries">H.273's primaries of the result.</param>
/// <param name="Transfer">H.273's transfer curve of the result.</param>
internal readonly record struct AvifToneGoal(double Headroom, double Weight, int Primaries, int Transfer);

internal sealed class AvifToneMapper : IDisposable
{
    private const int Values = 65536;
    private readonly Accelerator _accelerator;
    private readonly StageBuffer<float> _tables;
    private readonly StageBuffer<int> _places;
    private readonly float[] _host = new float[5 * Values];
    /// <summary>What the tables were made for: every frame of a sequence needs the same.</summary>
    private object? _tablesOf, _placesOf;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<float>, ArrayView<int>, ArrayView<byte>, AvifToneArg> _tone = null!;
    private Task? _kernelsLoad;

    public AvifToneMapper(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _tables = new StageBuffer<float>(accelerator);
        _places = new StageBuffer<int>(accelerator);
    }

    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, async () => _tone = await _accelerator.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<float>, ArrayView<int>, ArrayView<byte>, AvifToneArg>(ToneKernel));
        return _kernelsLoad;
    }

    // ------------------------------------------------------------------
    // Apply
    // ------------------------------------------------------------------

    /// <summary>
    /// How much of the map a display wants, and what the result is: the base's curve and primaries while the base picture is what it wants, else the alternate's, unless the caller says.
    /// </summary>
    public static AvifToneGoal Goal(in AvifToneMap map, double display, (int Primaries, int Transfer) ofBase, (int Primaries, int Transfer) ofAlternate, int? primaries, int? transfer)
    {
        double low = Math.Min(map.BaseHeadroom, map.AlternateHeadroom), high = Math.Max(map.BaseHeadroom, map.AlternateHeadroom), headroom = Math.Clamp(display, low, high);
        double weight = low == high ? 0 : Math.Abs(headroom - map.BaseHeadroom) / (high - low);
        if (map.AlternateHeadroom < map.BaseHeadroom) weight = -weight;
        var own = weight == 0 ? ofBase : (ofAlternate.Primaries == 2 ? ofBase.Primaries : ofAlternate.Primaries, ofAlternate.Transfer == 2 ? ofBase.Transfer : ofAlternate.Transfer);
        return new AvifToneGoal(headroom, weight, primaries ?? own.Item1, transfer ?? own.Item2);
    }

    /// <summary>
    /// Queue the gain map's application. Both pictures are RGBA with 16 bits a colour; <paramref name="output"/> gets 8 or 16 bits. The kernels are loaded.
    /// </summary>
    public void Apply(ArrayView<byte> picture, int width, int height, (int Primaries, int Transfer) ofBase, ArrayView<byte> map, int mapWidth, int mapHeight, in AvifToneMap tone, int alternatePrimaries,
        AvifToneGoal goal, ArrayView<byte> output, PixelFormat format)
    {
        int max = format == PixelFormat.Rgba16 ? 65535 : 255;
        ofBase.Primaries = Said(ofBase.Primaries);
        int target = Said(goal.Primaries);
        if (AvifCurves.Light(ofBase.Transfer, 1) is null) throw new NotSupportedException($"AVIF: the transfer curve {ofBase.Transfer} of H.273 is not known here.");
        if (AvifCurves.Light(goal.Transfer, 1) is null) throw new NotSupportedException($"AVIF: the transfer curve {goal.Transfer} of H.273 is not known here.");
        int counts = tone.UsesBasePrimaries || alternatePrimaries == 2 || goal.Weight == 0 ? ofBase.Primaries : alternatePrimaries;   // the primaries the gain counts in
        double[] matrixIn = Matrix(ofBase.Primaries, counts), matrixOut = Matrix(counts, target);

        MakeTables(ofBase.Transfer, goal, tone, max);
        MakePlaces(width, height, mapWidth, mapHeight);

        bool on = goal.Weight != 0;   // (the offsets belong to the gain: without it the base picture stays what it is)
        _tone(width * height, picture, map, _tables.View, _places.View, output, new AvifToneArg
        {
            Width = width, Height = height, MapWidth = mapWidth, MapHeight = mapHeight, RedAt = Values, GreenAt = 2 * Values, BlueAt = 3 * Values, BeginAt = 4 * Values, Max = max,
            UsesIn = ofBase.Primaries != counts ? 1 : 0, UsesOut = counts != target ? 1 : 0,
            AddRed = on ? (float)tone.BaseOffset[0] : 0, AddGreen = on ? (float)tone.BaseOffset[1] : 0, AddBlue = on ? (float)tone.BaseOffset[2] : 0,
            TakeRed = on ? (float)tone.AlternateOffset[0] : 0, TakeGreen = on ? (float)tone.AlternateOffset[1] : 0, TakeBlue = on ? (float)tone.AlternateOffset[2] : 0,
            InRr = (float)matrixIn[0], InRg = (float)matrixIn[1], InRb = (float)matrixIn[2], InGr = (float)matrixIn[3], InGg = (float)matrixIn[4], InGb = (float)matrixIn[5],
            InBr = (float)matrixIn[6], InBg = (float)matrixIn[7], InBb = (float)matrixIn[8],
            OutRr = (float)matrixOut[0], OutRg = (float)matrixOut[1], OutRb = (float)matrixOut[2], OutGr = (float)matrixOut[3], OutGg = (float)matrixOut[4], OutGb = (float)matrixOut[5],
            OutBr = (float)matrixOut[6], OutBg = (float)matrixOut[7], OutBb = (float)matrixOut[8],
        });
    }

    private void MakeTables(int ofBase, in AvifToneGoal goal, in AvifToneMap tone, int max)
    {
        var made = (ofBase, goal, tone.Minimum[0], tone.Minimum[1], tone.Minimum[2], (tone.Maximum[0], tone.Maximum[1], tone.Maximum[2]), (tone.Gamma[0], tone.Gamma[1], tone.Gamma[2]), max);
        if (made.Equals(_tablesOf)) return;
        _tablesOf = null;
        for (int k = 0; k < Values; k++) _host[k] = (float)AvifCurves.Light(ofBase, k / 65535.0)!.Value;
        for (int c = 0; c < 3; c++)
            for (int k = 0; k < Values; k++)
            {
                double gain = tone.Minimum[c] + (tone.Maximum[c] - tone.Minimum[c]) * Math.Pow(k / 65535.0, 1 / tone.Gamma[c]);
                double factor = Math.Pow(2, gain * goal.Weight);
                _host[(1 + c) * Values + k] = factor < 1e-30 ? 0 : (float)Math.Min(factor, 1e19);   // (beyond any light a curve has, and no sum below becomes infinite or too small)
            }
        _host[4 * Values] = 0;   // (never asked: what is below the second one is black)
        for (int k = 1; k <= max; k++) _host[4 * Values + k] = (float)AvifCurves.Light(goal.Transfer, (k - 0.5) / max)!.Value;
        _tables.Ensure(5 * Values);
        _tables.View.CopyFromCPU(_host);
        _tablesOf = made;
    }

    private void MakePlaces(int width, int height, int mapWidth, int mapHeight)
    {
        var made = (width, height, mapWidth, mapHeight);
        if (made.Equals(_placesOf)) return;
        _placesOf = null;
        var places = new int[2 * (width + height)];
        for (int k = 0; k < width; k++) (places[2 * k], places[2 * k + 1]) = Place(k, width, mapWidth);
        for (int k = 0; k < height; k++) (places[2 * (width + k)], places[2 * (width + k) + 1]) = Place(k, height, mapHeight);
        _places.Ensure(places.Length);
        _places.View.SubView(0, places.Length).CopyFromCPU(places);
        _placesOf = made;
    }

    /// <summary>BT.709's for primaries the file does not name.</summary>
    private static int Said(int primaries) => primaries == 2 ? 1 : primaries;

    private static double[] Matrix(int from, int to) => from == to ? new double[] { 1, 0, 0, 0, 1, 0, 0, 0, 1 }
        : AvifCurves.Primaries(from, to) ?? throw new NotSupportedException($"AVIF: the primaries {from} or {to} of H.273 are not known here.");

    private static int Value(ArrayView<byte> rgba, int at) => rgba[at] | rgba[at + 1] << 8;

    /// <summary>Where a pixel's middle lies among the map's samples: the sample before it (-1: before the first), and how far it is on the way to the next, as a float's bits.</summary>
    private static (int Before, int Way) Place(int pixel, int pixels, int samples)
    {
        // (pixel + 1/2) * samples / pixels - 1/2, over 2 * pixels
        long at = (2L * pixel + 1) * samples - pixels, whole = 2L * pixels, before = at < 0 ? -1 : at / whole;
        return ((int)before, BitConverter.SingleToInt32Bits((float)((at - before * whole) / (double)whole)));
    }

    internal static float Between(float a, float b, float way, uint zero) => ExactFloat.Add(a, ExactFloat.Mul(ExactFloat.Sub(b, a, zero), way, zero), zero);

    /// <summary>The factor for a colour of the map between four samples.</summary>
    private static float Factor(ArrayView<float> tables, int tableAt, ArrayView<byte> map, int a, int b, int c, int d, float across, float down, uint zero)
    {
        float value = Between(Between(Value(map, a), Value(map, b), across, zero), Between(Value(map, c), Value(map, d), across, zero), down, zero);
        int whole = IntrinsicMath.Min((int)value, 65534);
        return Between(tables[tableAt + whole], tables[tableAt + whole + 1], ExactFloat.Sub(value, whole, zero), zero);
    }

    internal static float Row(float a, float b, float c, float x, float y, float z, uint zero)
        => ExactFloat.Add(ExactFloat.Add(ExactFloat.Mul(a, x, zero), ExactFloat.Mul(b, y, zero), zero), ExactFloat.Mul(c, z, zero), zero);

    private static float Gained(float light, float add, float factor, float take, uint zero)
        => ExactFloat.Sub(ExactFloat.Mul(ExactFloat.Add(light, add, zero), factor, zero), take, zero);

    /// <summary>The output value whose light this is: the last that begins at it or below.</summary>
    internal static int Stored(ArrayView<float> tables, int beginAt, float light, int max)
    {
        int value = 0;
        for (int step = (max + 1) >> 1; step > 0; step >>= 1)
            if (tables[beginAt + value + step] <= light) value += step;
        return value;
    }

    private static void ToneKernel(Index1D index, ArrayView<byte> picture, ArrayView<byte> map, ArrayView<float> tables, ArrayView<int> places, ArrayView<byte> output, AvifToneArg a)
    {
        int i = index.X, y = i / a.Width, x = i - y * a.Width, p = 8 * i;
        uint zero = (uint)(a.Width >> 31);
        float r = tables[Value(picture, p)], g = tables[Value(picture, p + 2)], b = tables[Value(picture, p + 4)];
        if (a.UsesIn != 0)
        {
            float r1 = Row(a.InRr, a.InRg, a.InRb, r, g, b, zero), g1 = Row(a.InGr, a.InGg, a.InGb, r, g, b, zero);
            b = Row(a.InBr, a.InBg, a.InBb, r, g, b, zero);
            r = r1;
            g = g1;
        }

        int left = places[2 * x], top = places[2 * (a.Width + y)];
        float across = Interop.IntAsFloat((uint)places[2 * x + 1]), down = Interop.IntAsFloat((uint)places[2 * (a.Width + y) + 1]);
        int x0 = IntrinsicMath.Max(left, 0), x1 = IntrinsicMath.Min(left + 1, a.MapWidth - 1), y0 = IntrinsicMath.Max(top, 0) * a.MapWidth, y1 = IntrinsicMath.Min(top + 1, a.MapHeight - 1) * a.MapWidth;
        int m00 = 8 * (y0 + x0), m01 = 8 * (y0 + x1), m10 = 8 * (y1 + x0), m11 = 8 * (y1 + x1);
        r = Gained(r, a.AddRed, Factor(tables, a.RedAt, map, m00, m01, m10, m11, across, down, zero), a.TakeRed, zero);
        g = Gained(g, a.AddGreen, Factor(tables, a.GreenAt, map, m00 + 2, m01 + 2, m10 + 2, m11 + 2, across, down, zero), a.TakeGreen, zero);
        b = Gained(b, a.AddBlue, Factor(tables, a.BlueAt, map, m00 + 4, m01 + 4, m10 + 4, m11 + 4, across, down, zero), a.TakeBlue, zero);

        if (a.UsesOut != 0)
        {
            float r1 = Row(a.OutRr, a.OutRg, a.OutRb, r, g, b, zero), g1 = Row(a.OutGr, a.OutGg, a.OutGb, r, g, b, zero);
            b = Row(a.OutBr, a.OutBg, a.OutBb, r, g, b, zero);
            r = r1;
            g = g1;
        }
        int red = Stored(tables, a.BeginAt, r, a.Max), green = Stored(tables, a.BeginAt, g, a.Max), blue = Stored(tables, a.BeginAt, b, a.Max), alpha = Value(picture, p + 6);
        if (a.Max == 255)
        {
            int o = 4 * i;
            output[o] = (byte)red;
            output[o + 1] = (byte)green;
            output[o + 2] = (byte)blue;
            output[o + 3] = (byte)((alpha + 128) / 257);
        }
        else
        {
            output[p] = (byte)red;
            output[p + 1] = (byte)(red >> 8);
            output[p + 2] = (byte)green;
            output[p + 3] = (byte)(green >> 8);
            output[p + 4] = (byte)blue;
            output[p + 5] = (byte)(blue >> 8);
            output[p + 6] = (byte)alpha;
            output[p + 7] = (byte)(alpha >> 8);
        }
    }

    public void Dispose()
    {
        _tables.Dispose();
        _places.Dispose();
    }
}
