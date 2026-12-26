// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp's sharp conversion (config `use_sharp_yuv`; sharpyuv/sharpyuv.c DoSharpArgbToYuv with the WebP matrix and the sRGB
// transfer): looks for the luma and chroma whose upsampled picture is most like the source. Working values have 10 bits. Per 2x2
// block there are four W (a gray) and one chroma sample (R - W, G - W, B - W), and a target for both, worked out in linear light. A
// round upsamples the chroma (9 3 3 1), adds W, clips, measures the same quantities and moves W and chroma by what is missing;
// there are up to four rounds, fewer when the luma is close enough (3 of 1023 a pixel) or gets worse.
//
// The rounds are not independent of the order: libwebp updates the chroma in place, so row j sees row j - 1 as this round left it and
// rows j, j + 1 as the round before did. The same here with two copies of the chroma (one read, one written) and tiles of 32 x 32
// chroma samples that lean to the left, one column a row: the samples of a row depend on three of the row above, so a tile needs
// the tile to its left and the two above it. The tiles (a, b) with a + 2b = d run in one launch, 32 threads each, a row of the
// tile between two barriers.
//
// The targets are worked out again in every round (cheaper than keeping them), and the end of the search is decided on the
// accelerator: when it is over the remaining launches return at once. Nothing is read back.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Yuv;

public sealed partial class WebPRgbaToYuvGpu
{
    private const int SharpMinSize = 4;          // kMinDimensionIterativeConversion
    private const int SharpRounds = 4;           // kNumIterations
    private const int SharpTile = 32;            // chroma samples and rows of a tile
    private const int SharpGammaBase = 1024;     // the table: 1024 gamma -> linear (16 bits), then linear -> gamma (10 bits)
    private const int SharpTableSize = 1024 + 514;
    private const int SharpStop = 0, SharpDone = 1, SharpPrevLo = 2, SharpPrevHi = 3, SharpStateSize = 4;

    private Task? _sharpLoad;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _sharpStart = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _sharpRound = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int> _sharpDecide = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, int, int> _sharpFinish = null!;
    private MemoryBuffer1D<int, Stride1D.Dense>? _sharpTable, _sharpState;
    private readonly StageBuffer<int> _sharpW, _sharpChroma, _sharpSums;

    /// <summary>SharpYuvInitGammaTables; the second table already in 10 bits.</summary>
    internal static int[] BuildSharpTable()
    {
        const double a = 0.09929682680944, thresh = 0.018053968510807, gamma = 1.0 / 0.45, scale = 1 << 16;
        var t = new int[SharpTableSize];
        for (int v = 0; v < 1024; v++)
        {
            double g = (1.0 / 1024) * v;
            double value = g <= thresh * 4.5 ? g / 4.5 : Math.Pow(1.0 / (1.0 + a) * (g + a), gamma);
            t[v] = (int)(value * scale + .5);
        }
        for (int v = 0; v <= 512; v++)
        {
            double g = (1.0 / 512) * v;
            double value = g <= thresh ? 4.5 * g : (1.0 + a) * Math.Pow(g, 1.0 / gamma) - a;
            t[SharpGammaBase + v] = (int)(scale * value + 0.5) >> 6;
        }
        t[SharpGammaBase + 513] = t[SharpGammaBase + 512];
        return t;
    }

    private async Task EnsureSharpKernelsAsync()
    {
        var a = _accelerator;
        await KernelLoadBatch.Once(ref _sharpLoad, a,
            async () => _sharpStart = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(SharpStartKernel),
            async () => _sharpRound = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(SharpRoundKernel),
            async () => _sharpDecide = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>(SharpDecideKernel),
            async () => _sharpFinish = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, int, int>(SharpFinishKernel));
        if (_sharpTable == null)
        {
            _sharpState = a.Allocate1D<int>(SharpStateSize);
            _sharpTable = a.Allocate1D<int>(SharpTableSize);
            _sharpTable.View.CopyFromCPU(BuildSharpTable());
        }
    }

    private async Task ConvertSharpAsync(
        ArrayView<byte> rgba, int width, int height, ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane, ArrayView<byte> alpha)
    {
        await EnsureSharpKernelsAsync();
        int cw = (width + 1) >> 1, ch = (height + 1) >> 1, chroma = cw * ch;
        int tilesX = SharpTilesX(cw), tilesY = (ch + SharpTile - 1) / SharpTile;
        var w = _sharpW.EnsureQueued(2L * chroma);        // four W of a block, 16 bits each
        var uv = _sharpChroma.EnsureQueued(4L * chroma);  // two copies of (R, G in 16 bits each; B)
        var sums = _sharpSums.EnsureQueued((long)tilesX * tilesY);
        var state = _sharpState!.View;
        var table = _sharpTable!.View;
        var pacer = new LaunchPacer(_accelerator);
        state.MemSetToZero();
        _sharpStart(chroma, rgba, w, uv, table, width, height);
        await pacer.LaunchedAsync();
        for (int round = 0; round < SharpRounds; round++)
        {
            for (int d = 0; d <= tilesX - 1 + 2 * (tilesY - 1); d++)
            {
                int tiles = Math.Min(tilesY - 1, d >> 1) - SharpFirstTileRow(d, tilesX) + 1;
                if (tiles <= 0) continue;
                _sharpRound(new KernelConfig(tiles, SharpTile), rgba, w, uv, table, state, sums, width, height, d, round);
                await pacer.LaunchedAsync();
            }
            _sharpDecide(1, state, sums, tilesX * tilesY, 4 * chroma, round);
            await pacer.LaunchedAsync();
        }
        _sharpFinish(chroma, rgba, w, uv, state, yPlane, uPlane, vPlane, alpha, width, height);
        await pacer.LaunchedAsync();
    }

    /// <summary>Tile columns: a row's samples are shifted by its place in the tile, by at most <see cref="SharpTile"/> - 1.</summary>
    private static int SharpTilesX(int cw) => (cw + 2 * SharpTile - 2) / SharpTile;

    /// <summary>The first tile row b of diagonal d = a + 2b, a &lt; <paramref name="tilesX"/>.</summary>
    private static int SharpFirstTileRow(int d, int tilesX)
    {
        int over = d - (tilesX - 1);
        return over > 0 ? (over + 1) >> 1 : 0;
    }

    /// <summary>What a 2x2 block of RGB looks like: its W (summed in linear light, not divided yet) and its chroma.</summary>
    private struct SharpBlock
    {
        public uint W00, W01, W10, W11, Gray;
        public int R, G, B;
    }

    /// <summary>SharpYuvLinearToGamma of a 16-bit value, to 10 bits.</summary>
    private static int SharpToGamma(ArrayView<int> t, uint v)
    {
        int at = SharpGammaBase + (int)(v >> 7), x = (int)(v & 127);
        int v0 = t[at], v1 = t[at + 1];
        return v0 + (((v1 - v0) * x + 64) >> 7);
    }

    /// <summary>Channel <paramref name="c"/> of the block's four pixels (10 bits): UpdateW's and ScaleDown's sums.</summary>
    private static void SharpAdd(ArrayView<int> t, int c, int p00, int p01, int p10, int p11, ref SharpBlock b)
    {
        uint weight = c == 0 ? 13933u : c == 1 ? 46871u : 4732u;   // RGBToGray
        uint l00 = (uint)t[p00], l01 = (uint)t[p01], l10 = (uint)t[p10], l11 = (uint)t[p11];
        b.W00 += weight * l00;
        b.W01 += weight * l01;
        b.W10 += weight * l10;
        b.W11 += weight * l11;
        int mean = SharpToGamma(t, (l00 + l01 + l10 + l11 + 2) >> 2);
        b.Gray += weight * (uint)mean;
        b.R = c == 0 ? mean : b.R;
        b.G = c == 1 ? mean : b.G;
        b.B = c == 2 ? mean : b.B;
    }

    private static int SharpGray(uint sum) => (int)((sum + (1u << 15)) >> 16);

    private static int SharpClip(int v) => v < 0 ? 0 : v > 1023 ? 1023 : v;

    private static int Pack(int low, int high) => (low & 0xffff) | (high << 16);

    /// <summary>Channel <paramref name="c"/> of the chroma sample at <paramref name="at"/>.</summary>
    private static int SharpChroma(ArrayView<int> uv, int at, int c)
    {
        int v = uv[at + (c >> 1)];
        return c == 0 ? (v << 16) >> 16 : c == 1 ? v >> 16 : v;
    }

    /// <summary>One thread per block: the first guess, W from the pixels as they are and the target chroma.</summary>
    private static void SharpStartKernel(Index1D k, ArrayView<byte> rgba, ArrayView<int> w, ArrayView<int> uv, ArrayView<int> t, int width, int height)
    {
        int cw = (width + 1) >> 1;
        int x0 = (k % cw) * 2, y0 = (k / cw) * 2;
        int x1 = x0 + 1 < width ? x0 + 1 : x0, y1 = y0 + 1 < height ? y0 + 1 : y0;
        int s00 = (y0 * width + x0) * 4, s01 = (y0 * width + x1) * 4, s10 = (y1 * width + x0) * 4, s11 = (y1 * width + x1) * 4;
        var target = new SharpBlock();
        uint w00 = 0, w01 = 0, w10 = 0, w11 = 0;
        for (int c = 0; c < 3; c++)
        {
            int p00 = rgba[s00 + c] << 2, p01 = rgba[s01 + c] << 2, p10 = rgba[s10 + c] << 2, p11 = rgba[s11 + c] << 2;
            uint weight = c == 0 ? 13933u : c == 1 ? 46871u : 4732u;
            w00 += weight * (uint)p00;
            w01 += weight * (uint)p01;
            w10 += weight * (uint)p10;
            w11 += weight * (uint)p11;
            SharpAdd(t, c, p00, p01, p10, p11, ref target);
        }
        w[2 * k] = Pack(SharpGray(w00), SharpGray(w01));
        w[2 * k + 1] = Pack(SharpGray(w10), SharpGray(w11));
        int gray = SharpGray(target.Gray);
        uv[2 * k] = Pack(target.R - gray, target.G - gray);
        uv[2 * k + 1] = target.B - gray;
    }

    /// <summary>Round <paramref name="round"/>, the tiles of diagonal <paramref name="d"/> (see the file header).</summary>
    private static void SharpRoundKernel(ArrayView<byte> rgba, ArrayView<int> w, ArrayView<int> uv, ArrayView<int> t, ArrayView<int> state, ArrayView<int> sums,
        int width, int height, int d, int round)
    {
        var laneSums = SharedMemory.Allocate1D<int>(SharpTile);
        // an early return before barriers must be uniform for WGSL: the group-wide OR of the flag is
        if (Group.BarrierOr(state[SharpStop] != 0)) return;
        int lane = Group.IdxX;
        int cw = (width + 1) >> 1, ch = (height + 1) >> 1;
        int tilesX = SharpTilesX(cw);
        int b = SharpFirstTileRow(d, tilesX) + Grid.IdxX, a = d - 2 * b;
        int half = 2 * cw * ch;
        int src = (round & 1) * half, dst = half - src;
        int missing = 0;
        for (int r = 0; r < SharpTile; r++)
        {
            int j = b * SharpTile + r, i = a * SharpTile + lane - r;
            if ((i >= 0) & (i < cw) & (j < ch)) missing += SharpMove(rgba, w, uv, t, width, height, cw, ch, i, j, src, dst);
            Group.Barrier();
        }
        laneSums[lane] = missing;
        Group.Barrier();
        if (lane == 0)
        {
            int sum = 0;
            for (int k = 0; k < SharpTile; k++) sum += laneSums[k];
            sums[b * tilesX + a] = sum;
        }
    }

    /// <summary>One block of a round: InterpolateTwoRows, UpdateW, UpdateChroma, SharpYuvUpdateY, SharpYuvUpdateRGB. Returns the luma that was missing.</summary>
    private static int SharpMove(ArrayView<byte> rgba, ArrayView<int> w, ArrayView<int> uv, ArrayView<int> t,
        int width, int height, int cw, int ch, int i, int j, int src, int dst)
    {
        int k = j * cw + i;
        int row = src + 2 * j * cw;
        // the row above as this round left it (the first row: itself, before the round), the row below as it was
        int above = j > 0 ? dst + 2 * (j - 1) * cw : row;
        int below = j + 1 < ch ? row + 2 * cw : row;
        int left = 2 * (i > 0 ? i - 1 : i), right = 2 * (i + 1 < cw ? i + 1 : i), here = 2 * i;
        int x0 = i * 2, y0 = j * 2;
        int x1 = x0 + 1 < width ? x0 + 1 : x0, y1 = y0 + 1 < height ? y0 + 1 : y0;
        int s00 = (y0 * width + x0) * 4, s01 = (y0 * width + x1) * 4, s10 = (y1 * width + x0) * 4, s11 = (y1 * width + x1) * 4;
        int upper = w[2 * k], lower = w[2 * k + 1];
        int w00 = upper & 0xffff, w01 = upper >> 16, w10 = lower & 0xffff, w11 = lower >> 16;
        var target = new SharpBlock();
        var now = new SharpBlock();
        for (int c = 0; c < 3; c++)
        {
            SharpAdd(t, c, rgba[s00 + c] << 2, rgba[s01 + c] << 2, rgba[s10 + c] << 2, rgba[s11 + c] << 2, ref target);
            // SharpYuvFilterRow; at the borders Filter2, which is the same with the neighbour repeated
            int mid = SharpChroma(uv, row + here, c) * 9 + 8;
            int midLeft = mid + SharpChroma(uv, row + left, c) * 3, midRight = mid + SharpChroma(uv, row + right, c) * 3;
            int up = SharpChroma(uv, above + here, c) * 3, down = SharpChroma(uv, below + here, c) * 3;
            SharpAdd(t, c,
                SharpClip(w00 + ((midLeft + up + SharpChroma(uv, above + left, c)) >> 4)),
                SharpClip(w01 + ((midRight + up + SharpChroma(uv, above + right, c)) >> 4)),
                SharpClip(w10 + ((midLeft + down + SharpChroma(uv, below + left, c)) >> 4)),
                SharpClip(w11 + ((midRight + down + SharpChroma(uv, below + right, c)) >> 4)), ref now);
        }
        int d00 = SharpToGamma(t, (uint)SharpGray(target.W00)) - SharpToGamma(t, (uint)SharpGray(now.W00));
        int d01 = SharpToGamma(t, (uint)SharpGray(target.W01)) - SharpToGamma(t, (uint)SharpGray(now.W01));
        int d10 = SharpToGamma(t, (uint)SharpGray(target.W10)) - SharpToGamma(t, (uint)SharpGray(now.W10));
        int d11 = SharpToGamma(t, (uint)SharpGray(target.W11)) - SharpToGamma(t, (uint)SharpGray(now.W11));
        w[2 * k] = Pack(SharpClip(w00 + d00), SharpClip(w01 + d01));
        w[2 * k + 1] = Pack(SharpClip(w10 + d10), SharpClip(w11 + d11));
        int gray = SharpGray(target.Gray) - SharpGray(now.Gray);
        uv[dst + 2 * k] = Pack(SharpChroma(uv, row + here, 0) + target.R - now.R - gray, SharpChroma(uv, row + here, 1) + target.G - now.G - gray);
        uv[dst + 2 * k + 1] = SharpChroma(uv, row + here, 2) + target.B - now.B - gray;
        return IntrinsicMath.Abs(d00) + IntrinsicMath.Abs(d01) + IntrinsicMath.Abs(d10) + IntrinsicMath.Abs(d11);
    }

    /// <summary>One thread: ends the search after a round (not the first) that left little to do or more than the one before.</summary>
    private static void SharpDecideKernel(Index1D _, ArrayView<int> state, ArrayView<int> sums, int tiles, int pixels, int round)
    {
        if (state[SharpStop] != 0) return;
        long sum = 0;
        for (int k = 0; k < tiles; k++) sum += sums[k];
        long before = ((long)state[SharpPrevHi] << 32) | (uint)state[SharpPrevLo];
        bool stop = (round > 0) & ((sum < 3L * pixels) | (sum > before));
        state[SharpStop] = stop ? 1 : 0;
        state[SharpDone] = round + 1;
        state[SharpPrevLo] = (int)sum;
        state[SharpPrevHi] = (int)(sum >> 32);
    }

    /// <summary>One thread per block: ConvertWRGBToYUV with the WebP matrix, and the alpha as it is.</summary>
    private static void SharpFinishKernel(Index1D k, ArrayView<byte> rgba, ArrayView<int> w, ArrayView<int> uv, ArrayView<int> state,
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane, ArrayView<byte> alpha, int width, int height)
    {
        int cw = (width + 1) >> 1, ch = (height + 1) >> 1;
        int cx = k % cw, cy = k / cw;
        int at = (state[SharpDone] & 1) * 2 * cw * ch + 2 * k;
        int r = SharpChroma(uv, at, 0), g = SharpChroma(uv, at, 1), b = SharpChroma(uv, at, 2);
        for (int n = 0; n < 4; n++)
        {
            int x = cx * 2 + (n & 1), y = cy * 2 + (n >> 1);
            if ((x < width) & (y < height))
            {
                int gray = (w[2 * k + (n >> 1)] >> (16 * (n & 1))) & 0xffff;
                yPlane[y * width + x] = (byte)Clip8((16839 * (r + gray) + 33059 * (g + gray) + 6420 * (b + gray) + (16 << 18) + (1 << 17)) >> 18);
                alpha[y * width + x] = rgba[(y * width + x) * 4 + 3];
            }
        }
        uPlane[k] = (byte)Clip8((-9719 * r - 19081 * g + 28800 * b + (128 << 18) + (1 << 17)) >> 18);
        vPlane[k] = (byte)Clip8((28800 * r - 24116 * g - 4684 * b + (128 << 18) + (1 << 17)) >> 18);
    }

    private static int Clip8(int v) => v < 0 ? 0 : v > 255 ? 255 : v;
}
