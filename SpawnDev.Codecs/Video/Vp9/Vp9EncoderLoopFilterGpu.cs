// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libvpx: BSD-3-Clause).
//
// The loop filter of the VP9 encoder: the decoder's own filter (Vp9LoopFilterKernels: masks, then the superblock wavefront) over the
// frame the encoder has reconstructed, at the level whose result is closest to the source. The filtered frame is what a decoder shows
// and what the next frame is predicted from. VP9 filters after the whole frame is reconstructed (intra prediction reads unfiltered
// samples), so nothing of the frame's coding depends on it but the level in its uncompressed header.
//
// Host side: a pure coordinator. The errors are summed on the accelerator; the host reads one pair of sums per level and picks.

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>Where the shown planes of a frame are in its buffer (<see cref="Vp9PlaneLayout"/> for kernels). Public: ILGPU makes its launchers in an assembly of their own.</summary>
public struct Vp9PlanesParams
{
    /// <summary>The planes' shown sizes, their strides, and where U and V start.</summary>
    public int Width, Height, UvWidth, UvHeight, YStride, UvStride, UOffset, VOffset;
}

internal static class Vp9EncoderLoopFilterKernels
{
    /// <summary>
    /// One thread per 16x16 position inside the picture: the mode info of a key frame's leaf that the filter's masks read (block size,
    /// transform size, intra, not skipped) and its grid entries. The key frame encoder has the inter encoder's leaves and transform
    /// sizes (<see cref="Vp9InterEncodeKernels.LeafShape"/>) but keeps no mode info.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void KeyModesKernel(Index1D index, ArrayView<int> mi, int miCols, int miRows)
    {
        int cols16 = (miCols + 1) >> 1;
        int r16 = index / cols16, c16 = index - r16 * cols16;
        int miRow = r16 * 2, miCol = c16 * 2;
        int shape = Vp9InterEncodeKernels.LeafShape(miRow, miCol, miRows, miCols);
        int wide = shape == 0 | shape == 1 ? 2 : 1, high = shape == 0 | shape == 2 ? 2 : 1;   // in mi (8 pixels)
        int rec = miRow * miCols + miCol, b = rec * Vp9Mi.Stride;
        int grid = miCols * miRows * Vp9Mi.Stride;
        for (int y = 0; y < high; y++)
            for (int x = 0; x < wide; x++) mi[grid + rec + y * miCols + x] = rec;
        for (int k = 0; k < Vp9Mi.Stride; k++) mi[b + k] = 0;   // DC_PRED, intra, not skipped, segment 0
        mi[b + Vp9Mi.SbType] = 3 + (high - 1) + 2 * (wide - 1);   // BLOCK_8X8 3, 8X16 4, 16X8 5, 16X16 6
        mi[b + Vp9Mi.TxSize] = shape == 0 ? 2 : 1;                // TX_16X16, at the edge TX_8X8
        mi[b + Vp9Mi.Ref1] = Vp9Mi.NoRefFrame;
    }

    /// <summary>
    /// One thread per row of the shown planes (Y, then U, then V): the squared differences of the row between <paramref name="frame"/>
    /// and <paramref name="source"/> (one layout).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void RowErrorKernel(Index1D row, ArrayView<byte> frame, ArrayView<byte> source, ArrayView<long> rows, Vp9PlanesParams p) =>
        RowError<Vp9Bits8>(row, frame, source, rows, p);

    /// <summary><see cref="RowErrorKernel"/> for samples of the format <typeparamref name="TB"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void RowError<TB>(Index1D row, ArrayView<byte> frame, ArrayView<byte> source, ArrayView<long> rows, Vp9PlanesParams p) where TB : struct, IVp9Bits
    {
        int r = row, width = p.Width, stride = p.YStride, plane = 0;
        if (r >= p.Height)
        {
            r -= p.Height;
            width = p.UvWidth;
            stride = p.UvStride;
            plane = p.UOffset;
            if (r >= p.UvHeight)
            {
                r -= p.UvHeight;
                plane = p.VOffset;
            }
        }
        int at = plane + r * stride, high = 0, low = 0;   // at most 4096 pixels (Vp9InterEntropy.MaxMiCols) of 4095 * 4095: in two parts, which each fit 32 bits
        for (int c = 0; c < width; c++)
        {
            int d = default(TB).Get(frame, at + c) - default(TB).Get(source, at + c), square = d * d;
            high += square >> 12;
            low += square & 4095;
        }
        rows[row] = ((long)high << 12) + low;
    }

    /// <summary>Thread 0: the luma rows' sum, thread 1: the chroma rows', to <paramref name="sums"/>[slot * 2 + thread].</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ErrorSumKernel(Index1D i, ArrayView<long> rows, ArrayView<long> sums, int slot, int lumaRows)
    {
        int from = i == 0 ? 0 : lumaRows, to = i == 0 ? lumaRows : rows.IntLength;
        long sum = 0;
        for (int r = from; r < to; r++) sum += rows[r];
        sums[slot * 2 + i] = sum;
    }
}

/// <summary>Picks and applies a frame's loop filter level (see the file header).</summary>
internal sealed class Vp9EncoderLoopFilterGpu : IDisposable
{
    private const int Candidates = 5;
    internal static readonly Vp9SegmentationInfo NoSegments = new(false, false, false, false, false, new byte[7], new byte[3], new int[8], new int[8, 4]);
    private readonly Accelerator _acc;
    private readonly LaunchPacer _pacer;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _header, _table, _args;
    private readonly MemoryBuffer1D<long, Stride1D.Dense> _errors;   // per candidate the luma and the chroma error
    private MemoryBuffer1D<byte, Stride1D.Dense>? _trial;
    private MemoryBuffer1D<long, Stride1D.Dense>? _rowErrors;
    private Action<Index1D, ArrayView<int>, int, int> _keyModes = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _init = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<uint>> _masks = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<uint>, ArrayView<int>, int> _wave = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<long>, Vp9PlanesParams> _rowError = null!;
    private Action<Index1D, ArrayView<long>, ArrayView<long>, int, int> _errorSum = null!;

    private Vp9EncoderLoopFilterGpu(Accelerator accelerator)
    {
        _acc = accelerator;
        _pacer = new LaunchPacer(accelerator);
        _header = accelerator.Allocate1D<int>(Vp9LfHdr.Ints);
        _table = accelerator.Allocate1D<int>(Vp9LfTable.Ints);
        _args = accelerator.Allocate1D<int>(Vp9LArg.Count);
        _errors = accelerator.Allocate1D<long>(Candidates * 2);
    }

    /// <summary>One with its kernels loaded (started together: the browser builds their pipelines side by side). <paramref name="high"/>: for frames above 8 bits, else for those with 8.</summary>
    public static async Task<Vp9EncoderLoopFilterGpu> CreateAsync(Accelerator accelerator, bool high)
    {
        var f = new Vp9EncoderLoopFilterGpu(accelerator);
        try
        {
            await KernelLoadBatch.TogetherAsync(accelerator,
                async () => f._keyModes = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int>(Vp9EncoderLoopFilterKernels.KeyModesKernel),
                async () => f._init = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp9LoopFilterKernels.FrameInitKernel),
                async () => f._masks = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<uint>>(
                    Vp9LoopFilterKernels.MaskKernel),
                async () => f._wave = await accelerator.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<uint>, ArrayView<int>, int>(
                    high ? Vp9LoopFilterKernels.WavefrontKernel<Vp9Bits16> : Vp9LoopFilterKernels.WavefrontKernel<Vp9Bits8>),
                async () => f._rowError = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<long>, Vp9PlanesParams>(
                    high ? Vp9EncoderLoopFilterKernels.RowError<Vp9Bits16> : Vp9EncoderLoopFilterKernels.RowErrorKernel),
                async () => f._errorSum = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<long>, int, int>(
                    Vp9EncoderLoopFilterKernels.ErrorSumKernel));
            return f;
        }
        catch { f.Dispose(); throw; }
    }

    /// <summary>The mode info of a key frame's blocks, as far as the filter reads it.</summary>
    public void KeyModes(ArrayView1D<int, Stride1D.Dense> mi, int miCols, int miRows) =>
        _keyModes(new Index1D(((miCols + 1) >> 1) * ((miRows + 1) >> 1)), mi, miCols, miRows);

    /// <summary>libvpx's guess of the level from the quantizer (vp9_pick_filter_level, LPF_PICK_FROM_Q).</summary>
    internal static int GuessLevel(int baseQIndex, bool keyFrame, int bitDepth = 8)
    {
        long q = Vp9Dequantizer.AcQuant(baseQIndex, 0, bitDepth), offset = bitDepth switch { 8 => 1015158, 10 => 4060632, _ => 16242526 };
        int shift = 10 + bitDepth;
        return Math.Clamp((int)((q * 20723 + offset + (1L << (shift - 1))) >> shift) - (keyFrame ? 4 : 0), 1, 63);
    }

    /// <summary>
    /// Filters the frame at sample <paramref name="frameAt"/> of <paramref name="pool"/> and returns the level: <paramref name="level"/>, or of none and
    /// four levels around libvpx's guess the one whose result is closest to <paramref name="source"/> (all planes; the frame's layout from its
    /// start; level 0, no filter, wins a tie). <paramref name="masks"/>: <see cref="Vp9Lpf.SuperblockWords"/> per superblock of working memory.
    /// <paramref name="settings"/>: the frame's sharpness and deltas (its level is not read). With mode deltas the blocks' modes have to be those they are coded with.
    /// <paramref name="segments"/>: the blocks' segments can have levels of their own.
    /// </summary>
    public async Task<int> FilterAsync(ArrayView<byte> pool, long frameAt, ArrayView1D<byte, Stride1D.Dense> source, Vp9PlaneLayout layout,
        ArrayView1D<int, Stride1D.Dense> mi, int miCols, int miRows, ArrayView<uint> masks, int baseQIndex, bool keyFrame, int? level, Vp9LoopFilterInfo settings,
        Vp9SegmentationInfo segments)
    {
        int chosen = level ?? await PickAsync(pool.SubView(frameAt << layout.SampleShift, layout.Bytes << layout.SampleShift), source, layout, mi, miCols, miRows, masks, baseQIndex, keyFrame, settings, segments);
        await ApplyAsync(pool, frameAt, layout, mi, miCols, miRows, masks, chosen, settings, segments);
        return chosen;
    }

    private async Task<int> PickAsync(ArrayView<byte> frame, ArrayView1D<byte, Stride1D.Dense> source, Vp9PlaneLayout layout,
        ArrayView1D<int, Stride1D.Dense> mi, int miCols, int miRows, ArrayView<uint> masks, int baseQIndex, bool keyFrame, Vp9LoopFilterInfo settings,
        Vp9SegmentationInfo segments)
    {
        int rows = layout.Height + 2 * layout.UvCropHeight;
        long bytes = layout.Bytes << layout.SampleShift;
        if (_trial == null || _trial.Length != bytes || _rowErrors!.Length != rows)
        {
            // every earlier frame ended with a wait: nothing pending reads these
            _trial?.Dispose(); _rowErrors?.Dispose();
            _trial = _acc.Allocate1D<byte>(bytes);
            _rowErrors = _acc.Allocate1D<long>(rows);
        }
        var planes = new Vp9PlanesParams
        {
            Width = layout.Width, Height = layout.Height, UvWidth = layout.UvCropWidth, UvHeight = layout.UvCropHeight,
            YStride = layout.YStride, UvStride = layout.UvStride, UOffset = checked((int)layout.UOffset), VOffset = checked((int)layout.VOffset),
        };
        int guess = GuessLevel(baseQIndex, keyFrame, layout.BitDepth);
        var levels = new[] { 0, Math.Max(1, guess / 2), guess, Math.Min(63, guess * 2), Math.Min(63, guess * 4) };
        for (int k = 0; k < Candidates; k++)
        {
            _trial.View.AsContiguous().CopyFrom(frame);
            await ApplyAsync(_trial.View, 0, layout, mi, miCols, miRows, masks, levels[k], settings, segments);
            _rowError(new Index1D(rows), _trial.View, source, _rowErrors.View, planes);
            await _pacer.LaunchedAsync();
            _errorSum(new Index1D(2), _rowErrors.View, _errors.View, k, layout.Height);
            await _pacer.LaunchedAsync();
        }
        long[] errors = await _errors.CopyToHostAsync();
        int best = 0;
        for (int k = 1; k < Candidates; k++)
            if (errors[k * 2] + errors[k * 2 + 1] < errors[best * 2] + errors[best * 2 + 1]) best = k;
        return levels[best];
    }

    /// <summary>The decoder's loop filter over the frame at <paramref name="at"/> of <paramref name="pool"/> (Vp9DecodePipeline's launches, paced).</summary>
    private async Task ApplyAsync(ArrayView<byte> pool, long at, Vp9PlaneLayout layout, ArrayView1D<int, Stride1D.Dense> mi,
        int miCols, int miRows, ArrayView<uint> masks, int level, Vp9LoopFilterInfo settings, Vp9SegmentationInfo segments)
    {
        if (level == 0) return;   // libvpx: filter_level 0 = no filtering
        var header = new int[Vp9LfHdr.Ints];
        Vp9LfHdr.Pack(header, settings with { Level = level }, segments);
        _header.View.CopyFromCPU(header);   // frame metadata scalars
        _init(new Index1D(1), _header.View, _table.View);
        var a = new int[Vp9LArg.Count];
        a[Vp9LArg.MiRows] = miRows;
        a[Vp9LArg.MiCols] = miCols;
        a[Vp9LArg.SsX] = layout.SsX;
        a[Vp9LArg.SsY] = layout.SsY;
        a[Vp9LArg.BitDepth] = layout.BitDepth;
        a[Vp9LArg.GridOffset] = miCols * miRows * Vp9Mi.Stride;
        a[Vp9LArg.Y] = checked((int)at);
        a[Vp9LArg.U] = checked((int)(at + layout.UOffset));
        a[Vp9LArg.V] = checked((int)(at + layout.VOffset));
        a[Vp9LArg.YStride] = layout.YStride;
        a[Vp9LArg.UvStride] = layout.UvStride;
        _args.View.CopyFromCPU(a);
        int sbRows = (miRows + 7) >> 3, sbCols = (miCols + 7) >> 3;
        _masks(new Index1D(sbRows * sbCols), _args.View, mi, _table.View, masks);
        await _pacer.LaunchedAsync();
        for (int k = 0; k < 2 * (sbRows - 1) + sbCols; k++)
        {
            _wave(new KernelConfig(Math.Min(sbRows - 1, k / 2) + 1, Vp9Lpf.GroupLanes), pool, _args.View, masks, _table.View, k);
            await _pacer.LaunchedAsync();
        }
    }

    public void Dispose()
    {
        _header.Dispose(); _table.Dispose(); _args.Dispose(); _errors.Dispose();
        _trial?.Dispose(); _rowErrors?.Dispose();
    }
}
