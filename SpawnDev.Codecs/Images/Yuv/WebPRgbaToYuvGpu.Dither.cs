// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp's dithered import (config `preprocessing` 2, the photo preset): the rounding of every luma and chroma sample is a
// random number instead of one half (picture_csp_enc.c with a VP8Random, utils/random_utils). The numbers come from Knuth's
// subtractive generator, drawn in the order libwebp walks the picture: the two luma rows of a row pair, then U and V of its
// chroma samples in turns (a last single row: that row, then its chroma).
//
// The generator is a linear recurrence, s[n + 55] = s[n] - s[n + 31] mod 2^31, so s[n + m] is a fixed combination of s[n .. n + 54]
// for every m (x^m modulo x^55 + x^31 - 1). With the first K numbers known one launch makes the next K - 54, each thread one of
// them: 55, 56, 58, 62, 70, ... - some twenty launches for two million. The host works out the combinations, 55 numbers for each
// of those steps; large pictures go in bands of row pairs, each starting from the last 55 numbers of the band before.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Yuv;

public sealed partial class WebPRgbaToYuvGpu
{
    private const int RandomTableSize = 55;      // VP8_RANDOM_TABLE_SIZE
    private const int RandomSteps = 23;          // launches that take 55 known numbers past 2^22
    private const int RandomBand = 1 << 21;      // about as many numbers a band makes
    private const int RandomSeed = RandomSteps * RandomTableSize;   // where the first 55 numbers are in the step table

    private Task? _ditherLoad;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _randomStart = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _randomStep = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
        int, int, int, int, int> _convertDithered = null!;
    private MemoryBuffer1D<int, Stride1D.Dense>? _randomTable;
    private readonly StageBuffer<int> _random;

    // kRandomTable (random_utils.c)
    private static readonly uint[] RandomTable =
    {
        0x0de15230, 0x03b31886, 0x775faccb, 0x1c88626a, 0x68385c55, 0x14b3b828, 0x4a85fef8, 0x49ddb84b, 0x64fcf397, 0x5c550289, 0x4a290000,
        0x0d7ec1da, 0x5940b7ab, 0x5492577d, 0x4e19ca72, 0x38d38c69, 0x0c01ee65, 0x32a1755f, 0x5437f652, 0x5abb2c32, 0x0faa57b1, 0x73f533e7,
        0x685feeda, 0x7563cce2, 0x6e990e83, 0x4730a7ed, 0x4fc0d9c6, 0x496b153c, 0x4f1403fa, 0x541afb0c, 0x73990b32, 0x26d7cb1c, 0x6fcc3706,
        0x2cbb77d8, 0x75762f2a, 0x6425ccdd, 0x24b35461, 0x0a7d8715, 0x220414a8, 0x141ebf67, 0x56b41583, 0x73e502e3, 0x44cab16f, 0x28264d42,
        0x73baaefb, 0x0a50ebed, 0x1d6ab6fb, 0x0d3ad40b, 0x35db3b68, 0x2b081e83, 0x77ce6b95, 0x5181e5f0, 0x78853bbc, 0x009f9494, 0x27e5ed3c,
    };

    /// <summary>The combinations of step k, x^(54 + 2^k) modulo x^55 + x^31 - 1 with coefficients mod 2^31, k = 0..22; then the first 55 numbers.</summary>
    internal static int[] BuildRandomTable()
    {
        var table = new int[RandomSeed + RandomTableSize];
        var x54 = new uint[RandomTableSize];
        x54[54] = 1;
        var power = new uint[RandomTableSize];   // x^(2^k)
        power[1] = 1;
        for (int k = 0; k < RandomSteps; k++)
        {
            var step = MultiplyModulo(x54, power);
            for (int i = 0; i < RandomTableSize; i++) table[k * RandomTableSize + i] = (int)(step[i] & 0x7fffffff);
            power = MultiplyModulo(power, power);
        }
        for (int i = 0; i < RandomTableSize; i++) table[RandomSeed + i] = (int)RandomTable[i];
        return table;
    }

    private static uint[] MultiplyModulo(uint[] a, uint[] b)
    {
        var p = new uint[2 * RandomTableSize - 1];
        unchecked
        {
            for (int i = 0; i < RandomTableSize; i++)
                for (int j = 0; j < RandomTableSize; j++) p[i + j] += a[i] * b[j];
            for (int k = p.Length - 1; k >= RandomTableSize; k--)
            {
                p[k - 55] += p[k];   // x^55 = 1 - x^31
                p[k - 24] -= p[k];
            }
        }
        return p[..RandomTableSize];
    }

    private async Task EnsureDitherKernelsAsync()
    {
        var a = _accelerator;
        await KernelLoadBatch.Once(ref _ditherLoad, a,
            async () => _randomStart = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(RandomStartKernel),
            async () => _randomStep = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(RandomStepKernel),
            async () => _convertDithered = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
                int, int, int, int, int>(ConvertDitheredKernel));
        if (_randomTable == null)
        {
            _randomTable = a.Allocate1D<int>(RandomSeed + RandomTableSize);
            _randomTable.View.CopyFromCPU(BuildRandomTable());
        }
    }

    private async Task ConvertDitheredAsync(
        ArrayView<byte> rgba, int width, int height, ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane, ArrayView<byte> alpha, float dithering)
    {
        await EnsureDitherKernelsAsync();
        // VP8InitRandom
        int amplitude = dithering > 1.0 ? 256 : (int)(256 * dithering);
        int cw = (width + 1) >> 1, pairs = (height + 1) >> 1;
        int perPair = 2 * width + 2 * cw;
        int bandPairs = Math.Min(pairs, Math.Max(1, RandomBand / perPair));
        int total = RandomTableSize + bandPairs * perPair;
        var random = _random.EnsureQueued(total);
        var pacer = new LaunchPacer(_accelerator);
        for (int first = 0; first < pairs; first += bandPairs)
        {
            // the band's first 55 numbers: the generator's table, or the last ones of the band before
            _randomStart(RandomTableSize, random, _randomTable!.View, first == 0 ? -1 : total - RandomTableSize);
            int known = RandomTableSize;
            for (int step = 0; known < total; step++)
            {
                int more = Math.Min(known - 54, total - known);
                _randomStep(more, random, _randomTable.View, step, known);
                known += more;
            }
            int count = Math.Min(bandPairs, pairs - first);
            _convertDithered(count * cw, rgba, yPlane, uPlane, vPlane, alpha, _tables.View, random, width, height, cw, first, amplitude);
            await pacer.LaunchedAsync();
        }
    }

    private static void RandomStartKernel(Index1D i, ArrayView<int> random, ArrayView<int> table, int from)
    {
        if (from < 0) random[i] = table[RandomSeed + i];
        else random[i] = random[from + i];
    }

    /// <summary>Number <paramref name="known"/> + i from the 55 numbers i .. i + 54.</summary>
    private static void RandomStepKernel(Index1D i, ArrayView<int> random, ArrayView<int> table, int step, int known)
    {
        uint sum = 0;
        for (int k = 0; k < RandomTableSize; k++) sum += (uint)table[step * RandomTableSize + k] * (uint)random[i + k];
        random[known + i] = (int)(sum & 0x7fffffffu);
    }

    /// <summary>VP8RandomBits: a rounding value of <paramref name="bits"/> bits around one half.</summary>
    private static int RandomBits(ArrayView<int> random, int at, int bits, int amplitude)
    {
        int diff = (random[at] << 1) >> (32 - bits);
        return ((diff * amplitude) >> 8) + (1 << (bits - 1));
    }

    private static void ConvertDitheredKernel(
        Index1D index, ArrayView<byte> rgba, ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane,
        ArrayView<byte> alpha, ArrayView<int> t, ArrayView<int> random, int width, int height, int cw, int firstPair, int amplitude)
    {
        int cx = index % cw;
        int pair = index / cw;
        int cy = firstPair + pair;
        int at = RandomTableSize + pair * (2 * width + 2 * cw);
        int rows = cy * 2 + 1 < height ? 2 : 1;
        for (int k = 0; k < 4; k++)
        {
            int x = cx * 2 + (k & 1), row = k >> 1;
            if ((x < width) & (row < rows))
                WriteLumaAlpha(rgba, yPlane, alpha, ((cy * 2 + row) * width + x) * 4, (cy * 2 + row) * width + x,
                    RandomBits(random, at + row * width + x, 16, amplitude));
        }
        at += rows * width + 2 * cx;
        WriteChroma(rgba, uPlane, vPlane, t, width, height, cx, cy, cy * cw + cx,
            RandomBits(random, at, 18, amplitude), RandomBits(random, at + 1, 18, amplitude));
    }
}
