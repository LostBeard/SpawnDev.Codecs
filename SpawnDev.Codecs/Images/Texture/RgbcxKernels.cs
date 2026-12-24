// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The kernels of RgbcxEncoderGpu: BC1 colour blocks and BC4 blocks as rgbcx (bc7enc_rdo, Richard Geldreich, Jr., MIT or public domain; see NOTICE.md) writes them, bit for bit.
//
// A colour block goes through these launches, one thread each (a level uses some of them):
//   Start    two pixels, or two points near the pixels' box or line, as the ends of the block's four colours.
//   Improve  each pixel takes the nearest colour, then the ends move to where the squared error is least for that choice, once or twice.
//   Order    the pixels lie in some order along the line between the ends. Which ones take which colour is then given by three numbers: where the second, third and fourth
//            colour begin. A trained table names the ways that are worth trying where the block's own way is known; for each of them the best ends are computed and judged.
//   Search   the ends one step up or down in one or two channels, as long as that helps.
// Three colours (the ends and the one half way) go the same way, with or without black as the fourth.
//
// Exact everywhere: the choice between two ends hangs on the last bit of a float. Products and sums are rounded correctly by every backend, but compilers may fuse or regroup them:
// each result passes through an exclusive or with a zero that no compiler knows (Keep). Divisions are not correctly rounded on GPUs: SoftFloat, or a table made by the host.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.ILGPU;
using System.Runtime.CompilerServices;

namespace SpawnDev.Codecs.Images.Texture;

internal static class RgbcxKernels
{
    // The tables: RgbcxTables.bin (scripts/texture/extract_rgbcx_tables.py) ...
    public const int Ways4 = 969, Ways3 = 153, Ranked4 = 128, Ranked3 = 32;
    public const int Starts4 = 0, Best4 = Starts4 + Ways4, Starts3 = Best4 + Ways4 * Ranked4 * 10 / 32, Best3 = Starts3 + Ways3, Midpoints5 = Best3 + Ways3 * Ranked3 / 4;
    public const int Midpoints6 = Midpoints5 + 32, Steps = Midpoints6 + 64, FileInts = Steps + 16;
    // ... and what the host makes: a way's number from how many pixels take the first colours; 3 / 255 (three colours: 2 / 255) through the determinants there are.
    public const int Number4 = FileInts, Number3 = Number4 + 4096, Inverse4 = Number3 + 256, Inverse3 = Inverse4 + 577, TableInts = Inverse3 + 257;

    // A block's state: the best ends (first | second << 16, 5:6:5), its pixels' colours (2 bits each, in order from the first end to the second; three colours: 0, 1 the ends, 2 half
    // way, 3 black or transparent) and squared error; the ends that the best began with; the ends, colours and error being worked on; the ends and colours the orderings start from.
    private const int Ends = 0, Colours = 1, Error = 2, First = 3, TrialEnds = 4, TrialColours = 5, TrialError = 6, BaseEnds = 7, BaseColours = 8, Flags = 9;
    public const int StateInts = 10;
    // Flags: the best has three colours; one colour only (Ends holds it: r | g << 8 | b << 16); some pixels are transparent; the last pass of orderings has found something.
    private const int Three = 1, Solid = 2, Clear = 4, Improved = 8;

    /// <summary>
    /// How a pixel finds its colour. Quiet and Fast: by where it lies along the line (Quiet takes new ends without asking whether they are better); Two: the two colours around that
    /// place; Full: all four; ThreeColours, WithBlack: all three, and black.
    /// </summary>
    public const int Quiet = 0, Fast = 1, Two = 2, Full = 3, ThreeColours = 4, WithBlack = 5;
    /// <summary>The ends a block starts with: the pixels' box, their line, the two outermost along the main axis; the box in floats; the outermost two of some of the pixels.</summary>
    public const int Box = 0, Line = 1, Axis = 2, BoxFloat = 3, AxisOfSome = 4;
    /// <summary>What <see cref="ImproveKernel"/> does with its result: it is the best; it is if it is as good; the same with three colours; and with some of the pixels.</summary>
    public const int FirstStart = 0, SecondStart = 1, ThreeColourStart = 2, SomePixels = 3;
    /// <summary>Which pixels stay out of <see cref="AxisOfSome"/> and <see cref="SomePixels"/>: none, those next to black, those with an alpha below 128.</summary>
    public const int NoPixels = 0, BlackPixels = 1, ClearPixels = 2;

    /// <summary>The settings of a launch in one int.</summary>
    public static int Job(int rule, int interpolation, int leaveOut, int step = 0, int passes = 0, bool last = false)
        => rule | interpolation << 3 | leaveOut << 5 | step << 7 | passes << 10 | (last ? 1 << 12 : 0);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Keep(float value, uint zero) => Interop.IntAsFloat(Interop.FloatAsInt(value) ^ zero);

    private static float Constant(ArrayView<int> tables, int at) => Interop.IntAsFloat((uint)tables[at]);

    private static int To5(int v)
    {
        v = v * 31 + 128;
        return (v + (v >> 8)) >> 8;
    }

    private static int To6(int v)
    {
        v = v * 63 + 128;
        return (v + (v >> 8)) >> 8;
    }

    private static int Clamp(int v, int low, int high) => v < low ? low : v > high ? high : v;

    private static int Shift(int channel) => channel == 0 ? 11 : channel == 1 ? 5 : 0;

    /// <summary>A channel of a 5:6:5 colour with 8 bits.</summary>
    private static int Expand(int v, bool six) => six ? (v << 2) | (v >> 4) : (v << 3) | (v >> 2);

    /// <summary>
    /// The value a third of the way (<paramref name="half"/>: half way) from one end to the other, as decoders compute it: exactly (0), as NVIDIA (1) and AMD (2) GPUs, exactly
    /// and rounded (3; half way as 0). u: the ends' 5 or 6 bits, c: the same with 8 bits.
    /// </summary>
    private static int Between(int u0, int u1, int c0, int c1, bool six, bool half, int interpolation)
    {
        int v;
        if (interpolation == 1)
        {
            // C divides towards zero, and so does this
            if (six) v = (256 * c0 + (c1 - c0) / 4 + 128 + (c1 - c0) * (half ? 128 : 80)) / 256;
            else v = half ? ((u0 + u1) * 33) / 8 : ((2 * u0 + u1) * 22) / 8;
        }
        else if (interpolation == 2) v = half ? (c0 + c1 + 1) >> 1 : (c0 * 43 + c1 * 21 + 32) >> 6;
        else v = half ? (c0 + c1) >> 1 : (2 * c0 + c1 + (interpolation == 3 ? 1 : 0)) / 3;
        return v;
    }

    /// <summary>
    /// A thread for each of 1024 cases: the pair of ends whose value half way (from 512 on; before that: a third of the way from the second to the first) is nearest to a value;
    /// 256 for 5 bits, 256 for 6. The first end, the second &lt;&lt; 8, the error &lt;&lt; 16.
    /// </summary>
    public static void MatchKernel(Index1D i, ArrayView<int> match, int interpolation)
    {
        int value = i.X & 255;
        bool six = (i.X & 256) != 0, half = i.X >= 512;
        int count = six ? 64 : 32, best = 256, found = 0;
        for (int first = 0; first < count; first++)
        {
            int firstValue = Expand(first, six);
            for (int second = 0; second < count; second++)
            {
                int secondValue = Expand(second, six);
                int error = Math.Abs(Between(second, first, secondValue, firstValue, six, half, interpolation) - value);
                // decoders that are not exact are up to 3 % of the ends' distance off
                if ((interpolation == 0) | (interpolation == 3)) error += Math.Abs(secondValue - firstValue) * 3 / 100;
                if ((error < best) | ((error == best) & (first == second)))
                {
                    best = error;
                    found = first | (second << 8) | (error << 16);
                }
            }
        }
        match[i] = found;
    }

    // ------------------------------------------------------------------ a block's pixels

    /// <summary>The block's pixels (edge pixels repeated), three ints each. Returns a bit for each one that <paramref name="leaveOut"/> means.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Load(ArrayView<byte> rgba, int block, int width, int height, int leaveOut, ArrayView<int> px)
    {
        int across = (width + 3) >> 2, x0 = block % across * 4, y0 = block / across * 4, some = 0;
        for (int p = 0; p < 16; p++)
        {
            int at = (Math.Min(y0 + (p >> 2), height - 1) * width + Math.Min(x0 + (p & 3), width - 1)) * 4;
            int r = rgba[at], g = rgba[at + 1], b = rgba[at + 2], a = rgba[at + 3];
            px[3 * p] = r;
            px[3 * p + 1] = g;
            px[3 * p + 2] = b;
            bool one = leaveOut == ClearPixels ? a < 128 : (leaveOut == BlackPixels) & ((r | g | b) < 4);
            if (one) some |= 1 << p;
        }
        return some;
    }

    private const int Least = 0, Most = 3, Sum = 6, Average = 9, StatInts = 12;

    /// <summary>Least, greatest, sum and average of the three channels over the pixels that are not left out. Returns how many there are.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Measure(ArrayView<int> px, int leftOut, ArrayView<int> stats)
    {
        int count = 0;
        for (int p = 0; p < 16; p++) count += ((leftOut >> p) & 1) ^ 1;
        for (int c = 0; c < 3; c++)
        {
            int least = 255, most = 0, sum = 0;
            for (int p = 0; p < 16; p++)
            {
                if (((leftOut >> p) & 1) == 0)
                {
                    int v = px[3 * p + c];
                    least = Math.Min(least, v);
                    most = Math.Max(most, v);
                    sum += v;
                }
            }
            stats[Least + c] = least;
            stats[Most + c] = most;
            stats[Sum + c] = sum;
            stats[Average + c] = (sum + (count >> 1)) / Math.Max(count, 1);
        }
        return count;
    }

    // ------------------------------------------------------------------ the parts of a trial

    /// <summary>The block's four colours for these ends, three ints each: in order along the line, or the two ends, half way and black.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Palette(ArrayView<int> colours, int ends, bool three, int interpolation)
    {
        for (int c = 0; c < 3; c++)
        {
            bool six = c == 1;
            int mask = six ? 63 : 31, u0 = (ends >> Shift(c)) & mask, u1 = (int)((uint)ends >> (16 + Shift(c))) & mask;
            int c0 = Expand(u0, six), c1 = Expand(u1, six);
            int near = Between(u0, u1, c0, c1, six, three, interpolation), far = three ? 0 : Between(u1, u0, c1, c0, six, false, interpolation);
            colours[c] = c0;
            colours[3 + c] = three ? c1 : near;
            colours[6 + c] = three ? near : far;
            colours[9 + c] = three ? 0 : c1;
        }
    }

    /// <summary>
    /// The pixels' colours (2 bits each) and their squared error for a pair of ends. The transparent pixels (<paramref name="hidden"/>) take the fourth, without an error.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Choose(ArrayView<int> px, ArrayView<int> colours, int ends, int rule, int hidden, int interpolation, uint zero, out int error)
    {
        bool three = rule >= ThreeColours;
        Palette(colours, ends, three, interpolation);
        int dr = colours[9] - colours[0], dg = colours[10] - colours[1], db = colours[11] - colours[2];
        int before = 0, t0 = 0, t1 = 0, t2 = 0;
        for (int k = 0; k < 4; k++)
        {
            int dot = colours[3 * k] * dr + colours[3 * k + 1] * dg + colours[3 * k + 2] * db;
            if (k == 1) t0 = before + dot;
            if (k == 2) t1 = before + dot;
            if (k == 3) t2 = before + dot;
            before = dot;
        }
        float scale = 0;
        if (rule == Two)
        {
            float length = Keep((float)(dr * dr + dg * dg + db * db) + .00000125f, zero);
            scale = Interop.IntAsFloat((uint)((SoftFloat)4f / new SoftFloat((int)Interop.FloatAsInt(length))).Bits);
        }
        int all = 0, total = 0;
        for (int p = 0; p < 16; p++)
        {
            int r = px[3 * p], g = px[3 * p + 1], b = px[3 * p + 2];
            // the colours to look at: from ... to, and the one that is taken when two are equal
            int from = 0, to = rule == ThreeColours ? 2 : 3;
            if (rule <= Fast)
            {
                int d = 2 * (r * dr + g * dg + b * db);
                from = 3 - (d <= t0 ? 1 : 0) - (d < t1 ? 1 : 0) - (d < t2 ? 1 : 0);
                to = from;
            }
            else if (rule == Two)
            {
                float along = (r - colours[0]) * dr + (g - colours[1]) * dg + (b - colours[2]) * db;
                to = Clamp((int)Keep(Keep(along * scale, zero) + .5f, zero), 1, 3);
                from = to - 1;
            }
            int best = 0, taken = 0;
            for (int k = from; k <= to; k++)
            {
                int er = r - colours[3 * k], eg = g - colours[3 * k + 1], eb = b - colours[3 * k + 2];
                int e = er * er + eg * eg + eb * eb;
                bool equal = rule == Full ? (k == 3) & (e > 0) : (rule == Two) & (k > 1);
                if ((k == from) | (e < best) | ((e == best) & equal))
                {
                    best = e;
                    taken = k;
                }
            }
            if (((hidden >> p) & 1) != 0)
            {
                best = 0;
                taken = 3;
            }
            all |= taken << (2 * p);
            total += best;
        }
        error = total;
        return all;
    }

    /// <summary>A channel's value (0 to 1) with 5 or 6 bits, rounded as rgbcx does.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Quantized(float value, bool six, ArrayView<int> tables, uint zero)
    {
        int most = six ? 63 : 31;
        int v = Clamp((int)Keep(value * (six ? 63f : 31f), zero), 0, most);
        if (value > Constant(tables, (six ? Midpoints6 : Midpoints5) + v)) v++;
        return v & most;
    }

    /// <summary>
    /// The ends with the least squared error if each pixel's colour is given: how many thirds (<paramref name="three"/>: halves) of the way it lies, 2 bits each in
    /// <paramref name="places"/>. If all are the same, the ends that give the average.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BestEnds(ArrayView<int> px, ArrayView<int> stats, int places, int leftOut, bool three, ArrayView<int> tables, ArrayView<int> match, uint zero)
    {
        int top = three ? 2 : 3, near = 0, mixed = 0, far = 0;
        for (int p = 0; p < 16; p++)
        {
            if (((leftOut >> p) & 1) == 0)
            {
                int w = (places >> (2 * p)) & 3, v = top - w;
                far += w * w;
                mixed += w * v;
                near += v * v;
            }
        }
        int determinant = far * near - mixed * mixed;
        float inverse = Constant(tables, three ? Inverse3 + determinant / 4 : Inverse4 + determinant / 9);
        float a = Keep(near * inverse, zero), b = Keep(-mixed * inverse, zero), d = Keep(far * inverse, zero);
        int first = 0, second = 0;
        for (int c = 0; c < 3; c++)
        {
            bool six = c == 1;
            int e0, e1;
            if (determinant == 0)
            {
                int m = match[(three ? 512 : 0) + (six ? 256 : 0) + stats[Average + c]];
                e0 = (m >> 8) & 255;
                e1 = m & 255;
            }
            else
            {
                int sumFar = 0, sumNear = 0;
                for (int p = 0; p < 16; p++)
                {
                    if (((leftOut >> p) & 1) == 0)
                    {
                        int w = (places >> (2 * p)) & 3, v = px[3 * p + c];
                        sumFar += w * v;
                        sumNear += (top - w) * v;
                    }
                }
                float x1 = Keep(Keep(a * sumFar, zero) + Keep(b * sumNear, zero), zero), x0 = Keep(Keep(b * sumFar, zero) + Keep(d * sumNear, zero), zero);
                e0 = Quantized(x0, six, tables, zero);
                e1 = Quantized(x1, six, tables, zero);
            }
            first |= e0 << Shift(c);
            second |= e1 << Shift(c);
        }
        return first | (second << 16);
    }

    /// <summary>Writes a block's state: all of it, or where a thread may store only its own element the one int that is this thread's.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(ArrayView<int> next, int at, int lane, int lanes, ArrayView<int> state)
    {
        for (int k = 0; k < StateInts; k++)
        {
            if ((lanes == 1) | (k == lane)) next[at + k] = state[k];
        }
    }

    // ------------------------------------------------------------------ Start

    /// <summary>
    /// A thread for each block (<paramref name="lanes"/> of them where a thread may store only its own element): the ends it starts with, from the pixels' box or line. The first
    /// launch for a block (<paramref name="job"/>: last) also says whether it has only one colour or transparent pixels.
    /// </summary>
    public static void StartKernel(Index1D i, ArrayView<byte> rgba, ArrayView<int> previous, ArrayView<int> next, ArrayView<int> tables, int job, int firstBlock, int width, int height, int lanes)
        => Start(i, rgba, previous, next, tables, job, firstBlock, width, height, lanes, false);

    /// <summary><inheritdoc cref="StartKernel"/> These are the two outermost pixels along the main axis.</summary>
    public static void AxisKernel(Index1D i, ArrayView<byte> rgba, ArrayView<int> previous, ArrayView<int> next, ArrayView<int> tables, int job, int firstBlock, int width, int height, int lanes)
        => Start(i, rgba, previous, next, tables, job, firstBlock, width, height, lanes, true);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Start(Index1D i, ArrayView<byte> rgba, ArrayView<int> previous, ArrayView<int> next, ArrayView<int> tables, int job, int firstBlock, int width, int height,
        int lanes, bool axis)
    {
        var px = LocalMemory.Allocate<int>(48);
        var stats = LocalMemory.Allocate<int>(StatInts);
        var state = LocalMemory.Allocate<int>(StateInts);
        int block = i.X / lanes, lane = i.X - block * lanes, at = block * StateInts;
        int leaveOut = (job >> 5) & 3, kind = (job >> 7) & 7;
        bool first = ((job >> 12) & 1) != 0;
        uint zero = (uint)(width >> 31);
        int some = Load(rgba, firstBlock + block, width, height, leaveOut, px);
        int leftOut = kind == AxisOfSome ? some : 0;
        int count = Measure(px, leftOut, stats);
        for (int k = 0; k < StateInts; k++) state[k] = first ? 0 : previous[at + k];
        bool same = true, gray = true;
        for (int p = 0; p < 16; p++)
        {
            int r = px[3 * p], g = px[3 * p + 1], b = px[3 * p + 2];
            same &= (r == px[0]) & (g == px[1]) & (b == px[2]);
            gray &= (r == g) & (r == b);
        }
        if (first)
        {
            if ((leaveOut == ClearPixels) & (some != 0))
            {
                // all of them: three equal colours and the transparent one
                state[Flags] = Clear | Three;
                state[Colours] = -1;
                state[Error] = some == 0xFFFF ? 0 : int.MaxValue;
            }
            else if (same)
            {
                state[Flags] = Solid;
                state[Ends] = px[0] | (px[1] << 8) | (px[2] << 16);
            }
        }
        int ends = 0;
        if (gray & (kind != AxisOfSome))
        {
            int low = stats[Least], high = stats[Most];
            if (high - low < 2)
            {
                low = px[0];
                high = low;
            }
            ends = (To5(low) * 0x801) | (To6(low) << 5) | (((To5(high) * 0x801) | (To6(high) << 5)) << 16);
        }
        else if (count > 0)
        {
            if (axis) ends = Outermost(px, stats, leftOut, kind == AxisOfSome, ((job >> 10) & 3) != 0 ? 6 : 4, zero);
            else if (kind == Line) ends = AlongTheLine(px, stats, tables, zero);
            else ends = NearTheBox(px, stats, kind == BoxFloat, tables, zero);
        }
        state[TrialEnds] = ends;
        Store(next, at, lane, lanes, state);
    }

    /// <summary>The two pixels that are farthest apart along the main axis of the pixels' colours.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Outermost(ArrayView<int> px, ArrayView<int> stats, int leftOut, bool some, int iterations, uint zero)
    {
        int rr = 0, rg = 0, rb = 0, gg = 0, gb = 0, bb = 0;
        for (int p = 0; p < 16; p++)
        {
            if (((leftOut >> p) & 1) == 0)
            {
                int r = px[3 * p] - stats[Average], g = px[3 * p + 1] - stats[Average + 1], b = px[3 * p + 2] - stats[Average + 2];
                rr += r * r;
                rg += r * g;
                rb += r * b;
                gg += g * g;
                gb += g * b;
                bb += b * b;
            }
        }
        const float Part = 1f / 255f;
        float frr = Keep(rr * Part, zero), frg = Keep(rg * Part, zero), frb = Keep(rb * Part, zero), fgg = Keep(gg * Part, zero), fgb = Keep(gb * Part, zero), fbb = Keep(bb * Part, zero);
        float x = stats[Most] - stats[Least], y = stats[Most + 1] - stats[Least + 1], z = stats[Most + 2] - stats[Least + 2];
        if (rb < 0) x = -x;
        if (gb < 0) y = -y;
        for (int k = 0; k < iterations; k++)
        {
            float r = Keep(Keep(Keep(x * frr, zero) + Keep(y * frg, zero), zero) + Keep(z * frb, zero), zero);
            float g = Keep(Keep(Keep(x * frg, zero) + Keep(y * fgg, zero), zero) + Keep(z * fgb, zero), zero);
            float b = Keep(Keep(Keep(x * frb, zero) + Keep(y * fgb, zero), zero) + Keep(z * fbb, zero), zero);
            x = r;
            y = g;
            z = b;
        }
        int ax = 306, ay = 601, az = 117;
        float longest = Math.Max(Math.Max(Math.Abs(x), Math.Abs(y)), Math.Abs(z));
        if (longest >= 2)
        {
            SoftFloat most = some ? 1024f : 2048f;
            float scale = Interop.IntAsFloat((uint)(most / new SoftFloat((int)Interop.FloatAsInt(longest))).Bits);
            ax = (int)Keep(x * scale, zero);
            ay = (int)Keep(y * scale, zero);
            az = (int)Keep(z * scale, zero);
        }
        int low = int.MaxValue, high = int.MinValue, lowAt = 0, highAt = 0;
        for (int p = 0; p < 16; p++)
        {
            if (((leftOut >> p) & 1) == 0)
            {
                int dot = px[3 * p] * ax + px[3 * p + 1] * ay + px[3 * p + 2] * az;
                if (dot < low)
                {
                    low = dot;
                    lowAt = p;
                }
                // of equal ones the last, or among some of the pixels the first
                if ((dot > high) | ((dot == high) & !some))
                {
                    high = dot;
                    highAt = p;
                }
            }
        }
        int ends = 0;
        for (int c = 0; c < 3; c++)
        {
            int v0 = px[3 * lowAt + c], v1 = px[3 * highAt + c];
            ends |= ((c == 1 ? To6(v0) : To5(v0)) | ((c == 1 ? To6(v1) : To5(v1)) << 16)) << Shift(c);
        }
        return ends;
    }

    /// <summary>The corners of the pixels' box, a sixteenth further in, on the diagonal that the colours lie along: in integers, or in floats with other rounding.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int NearTheBox(ArrayView<int> px, ArrayView<int> stats, bool floats, ArrayView<int> tables, uint zero)
    {
        int rb = 0, gb = 0;
        for (int p = 0; p < 16; p++)
        {
            int b = px[3 * p + 2] - stats[Average + 2];
            rb += (px[3 * p] - stats[Average]) * b;
            gb += (px[3 * p + 1] - stats[Average + 1]) * b;
        }
        const float Part = 1f / 255f, Bias = 8f / 255f;
        int first = 0, second = 0;
        for (int c = 0; c < 3; c++)
        {
            bool six = c == 1;
            int low = stats[Least + c], high = stats[Most + c], e0, e1;
            if (floats)
            {
                float a = Keep(low * Part, zero), b = Keep(high * Part, zero);
                float inset = Keep(Keep(Keep(b - a, zero) - Bias, zero) * 0.0625f, zero);
                a = Keep(a + inset, zero);
                b = Keep(b - inset, zero);
                a = a < 0 ? 0 : a > 1 ? 1 : a;
                b = b < 0 ? 0 : b > 1 ? 1 : b;
                e0 = Quantized(a, six, tables, zero);
                e1 = Quantized(b, six, tables, zero);
            }
            else
            {
                int inset = (high - low - 8) >> 4;
                low = Clamp(low + inset, 0, 255);
                high = Clamp(high - inset, 0, 255);
                e0 = six ? To6(low) : To5(low);
                e1 = six ? To6(high) : To5(high);
            }
            bool swap = ((c == 0) & (rb < 0)) | ((c == 1) & (gb < 0));
            first |= (swap ? e1 : e0) << Shift(c);
            second |= (swap ? e0 : e1) << Shift(c);
        }
        return first | (second << 16);
    }

    /// <summary>Points near the ends of the line through the colours: the two other channels as functions of the one with the widest range.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int AlongTheLine(ArrayView<int> px, ArrayView<int> stats, ArrayView<int> tables, uint zero)
    {
        int wide = 0;
        for (int c = 1; c < 3; c++)
        {
            if (stats[Most + c] - stats[Least + c] > stats[Most + wide] - stats[Least + wide]) wide = c;
        }
        int sum = stats[Sum + wide], low = stats[Least + wide], high = stats[Most + wide], squares = 0;
        for (int p = 0; p < 16; p++) squares += px[3 * p + wide] * px[3 * p + wide];
        // not 0, for the channel has a range
        float divisor = 16 * squares - sum * sum;
        float inverse = Interop.IntAsFloat((uint)((SoftFloat)1f / new SoftFloat((int)Interop.FloatAsInt(divisor))).Bits);
        const float Part = 1f / 255f;
        int first = 0, second = 0;
        for (int c = 0; c < 3; c++)
        {
            float a = low, b = high;
            if (c != wide)
            {
                int products = 0, other = stats[Sum + c];
                for (int p = 0; p < 16; p++) products += px[3 * p + wide] * px[3 * p + c];
                float slope = Keep((float)(16 * products - sum * other) * inverse, zero);
                float start = Keep(Keep(other - Keep(slope * sum, zero), zero) * 0.0625f, zero);
                a = Keep(start + Keep(slope * low, zero), zero);
                b = Keep(start + Keep(slope * high, zero), zero);
            }
            float range = Keep(b - a, zero);
            b = Keep(a + Keep(range * 0.9375f, zero), zero);
            a = Keep(a + Keep(range * 0.0625f, zero), zero);
            bool six = c == 1;
            first |= Quantized(Keep(a * Part, zero), six, tables, zero) << Shift(c);
            second |= Quantized(Keep(b * Part, zero), six, tables, zero) << Shift(c);
        }
        return first | (second << 16);
    }

    // ------------------------------------------------------------------ Improve

    /// <summary>
    /// A thread for each block: the pixels' colours for the ends it starts with, then <c>passes</c> times the best ends for these colours and the colours for them, as long as that is
    /// better.
    /// </summary>
    public static void ImproveKernel(Index1D i, ArrayView<byte> rgba, ArrayView<int> previous, ArrayView<int> next, ArrayView<int> tables, ArrayView<int> match, int job, int firstBlock,
        int width, int height, int lanes)
    {
        var px = LocalMemory.Allocate<int>(48);
        var stats = LocalMemory.Allocate<int>(StatInts);
        var state = LocalMemory.Allocate<int>(StateInts);
        var colours = LocalMemory.Allocate<int>(12);
        int block = i.X / lanes, lane = i.X - block * lanes, at = block * StateInts;
        int rule = job & 7, interpolation = (job >> 3) & 3, leaveOut = (job >> 5) & 3, step = (job >> 7) & 7, passes = (job >> 10) & 3;
        bool last = ((job >> 12) & 1) != 0;
        uint zero = (uint)(width >> 31);
        int some = Load(rgba, firstBlock + block, width, height, leaveOut, px);
        int leftOut = step == SomePixels ? some : 0, hidden = leaveOut == ClearPixels ? leftOut : 0;
        int count = Measure(px, leftOut, stats);
        for (int k = 0; k < StateInts; k++) state[k] = previous[at + k];
        int flags = state[Flags];
        bool active = (flags & (Solid | Clear)) == 0;
        if (step == SomePixels) active = ((flags & Solid) == 0) & (some != 0) & (count > 0);
        if (step >= ThreeColourStart) active &= state[Error] != 0;
        // the quiet way knows no errors, but black as a fourth colour is only taken if it is better
        if ((rule == Quiet) & (leaveOut == BlackPixels) & (some != 0)) rule = Fast;
        bool three = rule >= ThreeColours;

        int start = step == ThreeColourStart ? state[First] : state[TrialEnds];
        int ends = start, taken = 0, error = 0;
        bool going = active;
        int pass = 0;
        while (going)
        {
            int trial = ends;
            if (pass > 0)
            {
                int places = 0, without = leftOut;
                for (int p = 0; p < 16; p++)
                {
                    int s = (taken >> (2 * p)) & 3;
                    if (three)
                    {
                        // the ends are 0 and 1, half way is 2
                        if (s == 3) without |= 1 << p;
                        s = s == 0 ? 0 : 3 - s;
                    }
                    places |= s << (2 * p);
                }
                trial = BestEnds(px, stats, places, without, three, tables, match, zero);
                if (trial == ends) going = false;
            }
            if (going)
            {
                int e;
                int s = Choose(px, colours, trial, rule, hidden, interpolation, zero, out e);
                if ((pass == 0) | (rule == Quiet) | (e < error))
                {
                    ends = trial;
                    taken = s;
                    error = e;
                    if ((e == 0) & (rule != Quiet)) going = false;
                }
                else going = false;
            }
            pass++;
            if (pass > passes) going = false;
        }
        if (active)
        {
            state[TrialEnds] = ends;
            state[TrialColours] = taken;
            state[TrialError] = error;
            if (last)
            {
                bool better = (step == FirstStart) | (error < state[Error]) | ((step == SecondStart) & (error == state[Error]));
                if (better)
                {
                    state[Ends] = ends;
                    state[Colours] = taken;
                    state[Error] = error;
                    state[First] = start;
                    if (three) state[Flags] = flags | Three;
                }
            }
        }
        Store(next, at, lane, lanes, state);
    }

    // ------------------------------------------------------------------ Order

    /// <summary>
    /// A thread for each block: <paramref name="count"/> of the trained ways to spread the pixels over the colours, from number <paramref name="from"/> on. <paramref name="job"/>'s
    /// step 1: only if the pass before has found something.
    /// </summary>
    public static void OrderKernel(Index1D i, ArrayView<byte> rgba, ArrayView<int> previous, ArrayView<int> next, ArrayView<int> tables, ArrayView<int> match, int job, int from, int count,
        int firstBlock, int width, int height, int lanes)
    {
        var px = LocalMemory.Allocate<int>(48);
        var stats = LocalMemory.Allocate<int>(StatInts);
        var state = LocalMemory.Allocate<int>(StateInts);
        var colours = LocalMemory.Allocate<int>(12);
        var ranks = LocalMemory.Allocate<int>(16);
        int block = i.X / lanes, lane = i.X - block * lanes, at = block * StateInts;
        int rule = job & 7, interpolation = (job >> 3) & 3;
        bool again = ((job >> 7) & 7) != 0, last = ((job >> 12) & 1) != 0, three = rule >= ThreeColours;
        uint zero = (uint)(width >> 31);
        Load(rgba, firstBlock + block, width, height, NoPixels, px);
        Measure(px, 0, stats);
        for (int k = 0; k < StateInts; k++) state[k] = previous[at + k];
        int flags = state[Flags];
        bool active = ((flags & (Solid | Clear)) == 0) & (state[Error] != 0) & (!again | ((flags & Improved) != 0));
        if (active)
        {
            if (from == 0)
            {
                if (!three)
                {
                    state[TrialEnds] = state[Ends];
                    state[TrialColours] = state[Colours];
                    state[TrialError] = state[Error];
                }
                state[BaseEnds] = state[TrialEnds];
                state[BaseColours] = state[TrialColours];
            }
            // which way the pixels are spread now
            int n0 = 0, n1 = 0, n2 = 0, chosen = state[BaseColours];
            for (int p = 0; p < 16; p++)
            {
                int s = (chosen >> (2 * p)) & 3;
                if (s == 0) n0++;
                if (s == 1) n1++;
                if (s == 2) n2++;
            }
            int way;
            if (three)
            {
                if (n0 == 16) way = 12;
                else if (n1 == 16) way = 15;
                else if (n2 == 16) way = 89;
                else way = tables[Number3 + n0 + (n1 << 4)];
            }
            else if (n0 == 16) way = 15;
            else if (n1 == 16) way = 700;
            else if (n2 == 16) way = 753;
            else if (n0 + n1 + n2 == 0) way = 515;
            else way = tables[Number4 + n0 + (n1 << 4) + (n2 << 8)];
            // and their order along the line
            int based = state[BaseEnds], ax = 0, ay = 0, az = 0;
            for (int c = 0; c < 3; c++)
            {
                bool six = c == 1;
                int mask = six ? 63 : 31;
                int d = Expand((int)((uint)based >> (16 + Shift(c))) & mask, six) - Expand((based >> Shift(c)) & mask, six);
                if (c == 0) ax = d;
                if (c == 1) ay = d;
                if (c == 2) az = d;
            }
            for (int p = 0; p < 16; p++)
            {
                int dot = px[3 * p] * ax + px[3 * p + 1] * ay + px[3 * p + 2] * az, rank = 0;
                for (int q = 0; q < 16; q++)
                {
                    int other = px[3 * q] * ax + px[3 * q + 1] * ay + px[3 * q + 2] * az;
                    if ((other < dot) | ((other == dot) & (q < p))) rank++;
                }
                ranks[p] = rank;
            }
            int bestEnds = state[TrialEnds], bestColours = state[TrialColours], best = state[TrialError];
            for (int k = from; k < from + count; k++)
            {
                int entry = way * (three ? Ranked3 : Ranked4) + k, starts;
                if (three) starts = tables[Starts3 + ((tables[Best3 + (entry >> 2)] >> (8 * (entry & 3))) & 255)] | (31 << 10);
                else
                {
                    int bit = entry * 10, word = Best4 + (bit >> 5), shift = bit & 31;
                    uint v = (uint)tables[word] >> shift;
                    if (shift > 22) v |= (uint)tables[word + 1] << (32 - shift);
                    starts = tables[Starts4 + (int)(v & 1023)];
                }
                int places = 0;
                for (int p = 0; p < 16; p++)
                {
                    int rank = ranks[p];
                    int place = (rank >= (starts & 31) ? 1 : 0) + (rank >= ((starts >> 5) & 31) ? 1 : 0) + (rank >= (starts >> 10) ? 1 : 0);
                    places |= place << (2 * p);
                }
                int trial = BestEnds(px, stats, places, 0, three, tables, match, zero);
                int e;
                int s = Choose(px, colours, trial, rule, 0, interpolation, zero, out e);
                if (e < best)
                {
                    best = e;
                    bestEnds = trial;
                    bestColours = s;
                }
            }
            state[TrialEnds] = bestEnds;
            state[TrialColours] = bestColours;
            state[TrialError] = best;
            if (last)
            {
                flags &= ~Improved;
                if (best < state[Error])
                {
                    state[Ends] = bestEnds;
                    state[Colours] = bestColours;
                    state[Error] = best;
                    flags |= Improved;
                    if (three) flags |= Three;
                }
                state[Flags] = flags;
            }
        }
        Store(next, at, lane, lanes, state);
    }

    // ------------------------------------------------------------------ Search

    /// <summary>A thread for each block: up to <paramref name="rounds"/> steps of one end into a neighbouring colour, until 32 of them in a row have not helped.</summary>
    public static void SearchKernel(Index1D i, ArrayView<byte> rgba, ArrayView<int> previous, ArrayView<int> next, ArrayView<int> tables, int job, int rounds, int firstBlock, int width,
        int height, int lanes)
    {
        var px = LocalMemory.Allocate<int>(48);
        var state = LocalMemory.Allocate<int>(StateInts);
        var colours = LocalMemory.Allocate<int>(12);
        int block = i.X / lanes, lane = i.X - block * lanes, at = block * StateInts;
        int rule = job & 7, interpolation = (job >> 3) & 3, leaveOut = (job >> 5) & 3;
        uint zero = (uint)(width >> 31);
        int some = Load(rgba, firstBlock + block, width, height, leaveOut, px);
        for (int k = 0; k < StateInts; k++) state[k] = previous[at + k];
        int flags = state[Flags], ends = state[Ends], taken = state[Colours], error = state[Error];
        int hidden = leaveOut == ClearPixels ? some : 0;
        if ((flags & Three) != 0) rule = (leaveOut == BlackPixels) & (some != 0) ? WithBlack : ThreeColours;
        bool going = ((flags & Solid) == 0) & (error != 0);
        int round = 0, helped = 0, back = -1;
        while (going)
        {
            if (back != (round & 31))
            {
                int move = tables[Steps + (round & 15)], side = ((round >> 4) & 1) != 0 ? 0 : 16;
                int end = (int)((uint)ends >> side) & 0xFFFF, moved = 0;
                for (int c = 0; c < 3; c++)
                {
                    int mask = c == 1 ? 63 : 31;
                    moved |= Clamp(((end >> Shift(c)) & mask) + ((move >> (2 * c)) & 3) - 1, 0, mask) << Shift(c);
                }
                int trial = (ends & ~(0xFFFF << side)) | (moved << side);
                int e;
                int s = Choose(px, colours, trial, rule, hidden, interpolation, zero, out e);
                if (e < error)
                {
                    error = e;
                    ends = trial;
                    taken = s;
                    back = (move >> 6) | (round & 16);
                    helped = round;
                }
                if (round - helped > 32) going = false;
            }
            round++;
            if (round >= rounds) going = false;
        }
        state[Ends] = ends;
        state[Colours] = taken;
        state[Error] = error;
        Store(next, at, lane, lanes, state);
    }

    // ------------------------------------------------------------------ one channel (BC4)

    /// <summary>A one-channel block's state: the ends (first | second &lt;&lt; 8), its error, and 16 times 3 bits: which value each pixel takes.</summary>
    public const int ChannelInts = 4;

    /// <summary>The value of a pixel's channel, or its distance from -127 if the bytes are signed.</summary>
    private static int Level(int v, bool signed) => signed ? Math.Max((sbyte)(byte)v + 127, 0) : v;

    /// <summary>
    /// A thread for each block and channel: the ends around the channel's range, up to <paramref name="radius"/> to either side, and every pixel's nearest value. A pair with eight
    /// values has the greater end first; the other way round there are six and the two extremes. <paramref name="channels"/>: the first | the second &lt;&lt; 2 | how many &lt;&lt; 4 |
    /// signed &lt;&lt; 6; <paramref name="from"/> and <paramref name="count"/>: rows of the search, first those of eight values, then those of six. A radius of -1: the range itself
    /// with eight values, judged by thresholds (rgbcx's quick coder).
    /// </summary>
    public static void ChannelKernel(Index1D i, ArrayView<byte> rgba, ArrayView<int> previous, ArrayView<int> next, int channels, int radius, int modes, int from, int count, int firstBlock,
        int width, int height, int lanes)
    {
        var px = LocalMemory.Allocate<int>(16);
        var values = LocalMemory.Allocate<int>(8);
        int one = i.X / lanes, lane = i.X - one * lanes, at = one * ChannelInts;
        int parts = (channels >> 4) & 3, block = one / parts, channel = one - block * parts == 0 ? channels & 3 : (channels >> 2) & 3;
        bool signed = (channels >> 6) != 0;
        int least = 255, most = 0;
        int across = (width + 3) >> 2, x0 = (firstBlock + block) % across * 4, y0 = (firstBlock + block) / across * 4;
        for (int p = 0; p < 16; p++)
        {
            int v = Level(rgba[(Math.Min(y0 + (p >> 2), height - 1) * width + Math.Min(x0 + (p & 3), width - 1)) * 4 + channel], signed);
            px[p] = v;
            least = Math.Min(least, v);
            most = Math.Max(most, v);
        }
        int ends, error, low, high;
        if (from == 0)
        {
            ends = 0;
            error = int.MaxValue;
            low = 0;
            high = 0;
        }
        else
        {
            ends = previous[at];
            error = previous[at + 1];
            low = previous[at + 2];
            high = previous[at + 3];
        }
        int top = signed ? 254 : 255;
        if (least == most)
        {
            // one value: six values with equal ends, or eight and the end next to it
            ends = least | (least << 8);
            low = 0;
            high = 0;
            error = 0;
            if ((radius >= 0) & ((modes & 2) == 0))
            {
                if (least > 0) ends = least | ((least - 1) << 8);
                else
                {
                    ends = 1;
                    low = 0x249249;
                    high = 0x249249;
                }
            }
        }
        else if (radius < 0)
        {
            int range = most - least;
            ends = most | (least << 8);
            low = 0;
            high = 0;
            error = 0;
            for (int p = 0; p < 16; p++)
            {
                // 14 times the distance from the least one, and 4 for the decoder that rounds down (signed values are rounded to the nearest)
                int v = (px[p] - least) * 14 + (signed ? 0 : 4), steps = 0;
                for (int k = 1; k < 14; k += 2) steps += v >= range * k ? 1 : 0;
                int index = steps == 0 ? 1 : steps == 7 ? 0 : 8 - steps;
                if (p < 8) low |= index << (3 * p);
                else high |= index << (3 * p - 24);
            }
        }
        else
        {
            int rows = 2 * radius + 1;
            for (int row = from; row < from + count; row++)
            {
                bool six = row >= rows;
                int second = Clamp(least + (six ? row - rows : row) - radius, 0, top);
                if ((modes & (six ? 2 : 1)) != 0)
                {
                    for (int k = 0; k < rows; k++)
                    {
                        int first = Clamp(most + k - radius, 0, top);
                        if (first != second)
                        {
                            bool swap = first > second == six;
                            int a = swap ? second : first, b = swap ? first : second, parts7 = six ? 5 : 7;
                            // signed values go to the nearest, the others are cut
                            for (int j = 0; j < 8; j++)
                            {
                                int v;
                                if (j < 2) v = j == 0 ? a : b;
                                else if (j > parts7) v = j == 6 ? 0 : top;
                                else
                                {
                                    v = a * (parts7 + 1 - j) + b * (j - 1);
                                    if (signed)
                                    {
                                        v -= 127 * parts7;
                                        v = (v + (v < 0 ? -(parts7 >> 1) : parts7 >> 1)) / parts7 + 127;
                                    }
                                    else v /= parts7;
                                }
                                values[j] = v;
                            }
                            int total = 0, l = 0, h = 0;
                            for (int p = 0; p < 16; p++)
                            {
                                int best = int.MaxValue, index = 0;
                                for (int j = 0; j < 8; j++)
                                {
                                    int d = values[j] - px[p];
                                    if (d * d < best)
                                    {
                                        best = d * d;
                                        index = j;
                                    }
                                }
                                total += best;
                                if (p < 8) l |= index << (3 * p);
                                else h |= index << (3 * p - 24);
                            }
                            if (total < error)
                            {
                                error = total;
                                ends = a | (b << 8);
                                low = l;
                                high = h;
                            }
                        }
                    }
                }
            }
        }
        for (int k = 0; k < ChannelInts; k++)
        {
            if ((lanes == 1) | (k == lane)) next[at + k] = k == 0 ? ends : k == 1 ? error : k == 2 ? low : high;
        }
    }

    // ------------------------------------------------------------------ the blocks

    /// <summary>
    /// A thread for each 32-bit word of the blocks. <paramref name="layout"/>: words of a block &lt;&lt; 4 | what lies before the colour (0 nothing, 1 a channel, 2 sixteen alphas of
    /// 4 bits, 3 only channels) | signed &lt;&lt; 2 | three colours are allowed for a block of one colour &lt;&lt; 3.
    /// </summary>
    public static void PackKernel(Index1D i, ArrayView<byte> rgba, ArrayView<int> colour, ArrayView<int> channel, ArrayView<int> match, [ExclusiveWordWrites] ArrayView<byte> blocks,
        int layout, int firstBlock, int width, int height)
    {
        int words = layout >> 4, kind = layout & 3, block = i.X / words, word = i.X - block * words;
        bool signed = (layout & 4) != 0, three = (layout & 8) != 0;
        uint v = 0;
        if ((kind == 3) | ((kind == 1) & (word < 2)))
        {
            int at = (kind == 3 ? block * (words >> 1) + (word >> 1) : block) * ChannelInts;
            int ends = channel[at];
            uint low = (uint)channel[at + 2], high = (uint)channel[at + 3];
            if (signed) ends = (((ends & 255) - 127) & 255) | (((((ends >> 8) & 255) - 127) & 255) << 8);
            v = (word & 1) == 0 ? (uint)ends | (low << 16) : (low >> 16) | (high << 8);
        }
        else if ((kind == 2) & (word < 2))
        {
            int across = (width + 3) >> 2, x0 = (firstBlock + block) % across * 4, y0 = (firstBlock + block) / across * 4;
            for (int p = 0; p < 8; p++)
            {
                int a = rgba[(Math.Min(y0 + word * 2 + (p >> 2), height - 1) * width + Math.Min(x0 + (p & 3), width - 1)) * 4 + 3];
                v |= (uint)((a * 15 + 127) / 255) << (4 * p);
            }
        }
        else
        {
            int at = block * StateInts, flags = colour[at + Flags], ends = colour[at + Ends], taken = colour[at + Colours];
            bool thirds = (flags & Three) == 0;
            int first = ends & 0xFFFF, second = (int)((uint)ends >> 16);
            if ((flags & Solid) != 0)
            {
                // every pixel a third of the way, or half way if that is nearer
                int errors = 0, halfErrors = 0, half0 = 0, half1 = 0;
                first = 0;
                second = 0;
                for (int c = 0; c < 3; c++)
                {
                    int at256 = ((ends >> (8 * c)) & 255) + (c == 1 ? 256 : 0), a = match[at256], b = match[512 + at256];
                    errors += a >> 16;
                    halfErrors += b >> 16;
                    first |= ((a >> 8) & 255) << Shift(c);
                    second |= (a & 255) << Shift(c);
                    half0 |= ((b >> 8) & 255) << Shift(c);
                    half1 |= (b & 255) << Shift(c);
                }
                // 1: the second of the four colours in order, 2: half way
                taken = 0x55555555;
                if (three & (halfErrors < errors))
                {
                    thirds = false;
                    first = half0;
                    second = half1;
                    taken = unchecked((int)0xAAAAAAAA);
                }
            }
            uint s = (uint)taken;
            if (thirds)
            {
                // in the block's numbers the ends are 0 and 1, and the first one is the greater
                s = ((s ^ (s >> 1)) & 0x55555555) << 1 | ((s >> 1) & 0x55555555);
                if (first == second)
                {
                    // equal ends would mean three colours
                    s = second > 0 ? 0u : 0x55555555u;
                    if (second > 0) second--;
                    else first = 1;
                }
                else if (first < second)
                {
                    (first, second) = (second, first);
                    s ^= 0x55555555;
                }
            }
            else if (first > second)
            {
                (first, second) = (second, first);
                s ^= ~(s >> 1) & 0x55555555;
            }
            v = (word & 1) == 0 ? (uint)first | ((uint)second << 16) : s;
        }
        int o = (firstBlock * words + i.X) * 4;
        blocks[o] = (byte)v;
        blocks[o + 1] = (byte)(v >> 8);
        blocks[o + 2] = (byte)(v >> 16);
        blocks[o + 3] = (byte)(v >> 24);
    }
}
