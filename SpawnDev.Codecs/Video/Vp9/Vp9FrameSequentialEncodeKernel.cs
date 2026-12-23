// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP9 v1 multi-MB sequential encoder kernel. Single-thread-per-frame
// GPU kernel that processes every 16x16 macroblock in row-major order,
// running the full forward + inverse pipeline inline so the recon
// plane stays GPU-resident across the entire frame walk.
//
// Per macroblock:
//   Y 16x16  : edges + DC_PRED + residual + FDCT 16x16 + quant
//              + save coefs + dequant + IDCT 16x16 + add-pred -> recon
//   U  8x8   : same shape with 8x8 transform + uv quantizers
//   V  8x8   : same as U on the V plane
//
// Wave-front per-diagonal dispatch: every MB on a given anti-diagonal
// (r+c=d) is independent because DC_PRED only reads MB(r-1,c) and
// MB(r,c-1) - both of which are on diagonal d-1 and finished before
// diagonal d launches. The host driver dispatches one kernel per
// diagonal 0..mbCols+mbRows-2 in order. Peak parallelism is
// min(mbCols, mbRows); for typical 1920x1080 that's 67 (with mbCols=120,
// mbRows=68).
//
// Bounded launches: the single-dispatch (Group.Barrier) form walks at most DiagonalsPerLaunch
// diagonals per launch (one launch over every diagonal grew with the picture); the recon planes
// carry the wave-front between launches, and every host loop of launches is paced with LaunchPacer.
//
// v1 simplifications (mirror Vp9KeyframeEncoder.EncodeKeyFrame):
//   - Profile 0, YUV 4:2:0, width + height multiples of 16
//   - Y intra mode = DC_PRED for every block, transform = Tx16x16
//   - UV intra mode = DC_PRED for every block, transform = Tx8x8
//   - tx_mode = Allow32x32 (means luma uses Tx16x16 - no per-block
//     tx_size signalling)
//   - Single tile, LF disabled, segmentation disabled, default coef
//     probs (no per-frame updates)
//
// The kernel saves quantized coefs to global GPU buffers (yCoefs +
// uCoefs + vCoefs). After this kernel runs, a future
// Vp9FrameEntropyKernel will process those coefs into the bool-coded
// tile bitstream via Vp9BlockCoefEncoderGpu.
//
// Edge defaults for unavailable neighbors mirror libvpx
// (build_intra_predictors_high): the DC predictor variants Top-Only
// / Left-Only / None handle the unavailable side internally - we
// only populate the available side's edge buffer and pick the
// matching variant.

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>Per-frame slot strides for the batch wave-front sequential encode kernel.</summary>
public struct Vp9FrameSeqEncodeBatchParams
{
    /// <summary>Y plane bytes per frame (yLen).</summary>
    public int YStride;
    /// <summary>UV plane bytes per frame (uvLen).</summary>
    public int UvStride;
    /// <summary>Y coefs per frame (mbCount*256).</summary>
    public int YCoefStride;
    /// <summary>UV coefs per frame (mbCount*64).</summary>
    public int UvCoefStride;
    /// <summary>Dequant ints per frame (4).</summary>
    public int DequantStride;
    /// <summary>mbCols (working dim).</summary>
    public int MbCols;
    /// <summary>mbRows (working dim).</summary>
    public int MbRows;
    /// <summary>diagD packed in high 16 bits, rMin in low 16.</summary>
    public int DiagAndRMin;
    /// <summary>Number of MBs on this diagonal.</summary>
    public int DiagCount;
    /// <summary>
    /// Display mi rows = (DisplayHeight+7)>>3 in 8x8 mi units. When this is
    /// less than mbRows*2 the bottom mb row is at the SB16 boundary and uses
    /// the BLOCK_16X8 (top-half) encode path instead of BLOCK_16X16.
    /// </summary>
    public int FrameMiRows;
    /// <summary>
    /// Display mi cols = (DisplayWidth+7)>>3 (0: mbCols*2, no right edge). When the MB's right mi column lies past it,
    /// the MB is a right-edge (BLOCK_8X16) or corner (BLOCK_8X8) leaf.
    /// </summary>
    public int FrameMiCols;
    /// <summary>
    /// Where the working threads (frame, MB on the diagonal) sit in the launch (<see cref="SerialThreadPlacement"/>):
    /// a diagonal's few heavy MB threads, packed, share one multiprocessor (one launch group); spread, each gets its own.
    /// </summary>
    public SerialThreadPlacement Placement;
    /// <summary>
    /// The frame's tile columns: log2 tile columns | superblock columns &lt;&lt; 8 (0: one tile). Intra prediction takes
    /// no left neighbour at a tile column's first column (libvpx set_mi_row_col: left_mi is NULL there).
    /// </summary>
    public int TileInfo;
}

/// <summary>
/// VP9 v1 multi-MB sequential encoder kernel. Single thread per frame;
/// processes all 16x16 macroblocks in row-major order with inline math
/// composing the per-block GPU helpers. Saves quantized coefs for the
/// downstream entropy kernel; updates recon planes in place.
/// </summary>
public sealed class Vp9FrameSequentialEncodeKernel : IDisposable
{
    private readonly Accelerator _accelerator;
    /// <summary>Threads per launch group of the per-diagonal kernel (its working threads are placed by a SerialThreadPlacement).</summary>
    private readonly int _batchGroupSize;
    private readonly Action<
        Index1D,
        ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
        ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
        ArrayView<short>, ArrayView<short>, ArrayView<short>,
        ArrayView<int>,
        Vp9FrameSeqEncodeBatchParams> _batchKernel;

    /// <summary>
    /// Single-dispatch wave-front: gridSize=numFrames blocks, each block
    /// has peakDiag threads, processes one full frame's wave-front using
    /// Group.Barrier between diagonals. Eliminates per-diagonal launch
    /// overhead. Only batches of frames use it: loaded by the first one.
    /// </summary>
    private Action<
        KernelConfig,
        ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
        ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
        ArrayView<short>, ArrayView<short>, ArrayView<short>,
        ArrayView<int>,
        Vp9FrameSeqEncodeBatchParams, int, int>? _singleDispatchBatchKernel;

    /// <summary>WebGPU: builds the pipeline a single frame uses now (<see cref="KernelLoadBatch.BuildPipelinesAsync"/>).</summary>
    internal Task BuildPipelinesAsync() => KernelLoadBatch.BuildPipelinesAsync(_accelerator, Vp9EncodeWavefrontBatchKernel);

    /// <summary>Compile.</summary>
    public Vp9FrameSequentialEncodeKernel(Accelerator accelerator)
    {
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _batchKernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D,
            ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
            ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
            ArrayView<short>, ArrayView<short>, ArrayView<short>,
            ArrayView<int>,
            Vp9FrameSeqEncodeBatchParams>(Vp9EncodeWavefrontBatchKernel, out var batchInfo);
        _batchGroupSize = batchInfo?.MinGroupSize ?? 1;
    }

    /// <summary>
    /// Encode all MBs in a frame.
    /// </summary>
    /// <param name="yPlane">Source Y plane (mbRows*16 rows of mbCols*16 bytes).</param>
    /// <param name="uPlane">Source U plane (mbRows*8 rows of mbCols*8 bytes).</param>
    /// <param name="vPlane">Source V plane.</param>
    /// <param name="yRecon">Recon Y plane (in-out; caller pre-fills with arbitrary content - the kernel overwrites with prediction + residual).</param>
    /// <param name="uRecon">Recon U plane.</param>
    /// <param name="vRecon">Recon V plane.</param>
    /// <param name="yCoefs">Output: mbCount*256 quantized coefs.</param>
    /// <param name="uCoefs">Output: mbCount*64 quantized coefs.</param>
    /// <param name="vCoefs">Output: mbCount*64 quantized coefs.</param>
    /// <param name="dequant">4 ints: [Y_DC, Y_AC, UV_DC, UV_AC] - the libvpx dequantizer values that drive both the forward quantizer and the dequantizer step.</param>
    /// <param name="mbCols">Macroblock columns = width / 16.</param>
    /// <param name="mbRows">Macroblock rows = height / 16.</param>
    public async Task RunAsync(
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane,
        ArrayView<byte> yRecon, ArrayView<byte> uRecon, ArrayView<byte> vRecon,
        ArrayView<short> yCoefs, ArrayView<short> uCoefs, ArrayView<short> vCoefs,
        ArrayView<int> dequant,
        int mbCols, int mbRows,
        int frameMiRows = 0, int frameMiCols = 0, int tileInfo = 0)
    {
        if (mbCols <= 0) throw new ArgumentOutOfRangeException(nameof(mbCols));
        if (mbRows <= 0) throw new ArgumentOutOfRangeException(nameof(mbRows));
        if (dequant.Length < 4) throw new ArgumentException("dequant must hold 4 ints (Y_DC, Y_AC, UV_DC, UV_AC).", nameof(dequant));

        long mbCount = (long)mbCols * mbRows;
        if (yCoefs.Length < mbCount * 256) throw new ArgumentException("yCoefs too short.", nameof(yCoefs));
        if (uCoefs.Length < mbCount * 64) throw new ArgumentException("uCoefs too short.", nameof(uCoefs));
        if (vCoefs.Length < mbCount * 64) throw new ArgumentException("vCoefs too short.", nameof(vCoefs));

        // A single frame is the batch kernel at extent 1 with full-buffer strides. There used to be a
        // separate single-frame kernel; it lacked the boundary-superblock handling (frameMiRows), so a
        // picture whose height is not a multiple of 64 encoded differently from the same picture in a
        // batch. One kernel, one behaviour (same collapse the VP8 entropy kernels got).
        await RunBatchAsync(
            yPlane, uPlane, vPlane,
            yRecon, uRecon, vRecon,
            yCoefs, uCoefs, vCoefs,
            dequant,
            mbCols, mbRows, 1,
            mbCols * 16 * mbRows * 16, mbCols * 8 * mbRows * 8,
            (int)(mbCount * 256), (int)(mbCount * 64), 4,
            frameMiRows, frameMiCols, tileInfo);
    }

    /// <summary>
    /// Batch wave-front: encode N frames concurrently. 47 dispatches each
    /// at extent = numFrames * diagCount; thread = (frame, mb-on-diagonal).
    /// </summary>
    public async Task RunBatchAsync(
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane,
        ArrayView<byte> yRecon, ArrayView<byte> uRecon, ArrayView<byte> vRecon,
        ArrayView<short> yCoefs, ArrayView<short> uCoefs, ArrayView<short> vCoefs,
        ArrayView<int> dequant,
        int mbCols, int mbRows, int frameCount,
        int yStride, int uvStride,
        int yCoefStride, int uvCoefStride, int dequantStride,
        int frameMiRows = 0, int frameMiCols = 0, int tileInfo = 0)
    {
        if (frameCount <= 0) throw new ArgumentOutOfRangeException(nameof(frameCount));
        // Default frameMiRows = mbRows*2, frameMiCols = mbCols*2 (no boundary).
        if (frameMiRows == 0) frameMiRows = mbRows * 2;
        if (frameMiCols == 0) frameMiCols = mbCols * 2;
        int totalDiagonals = mbCols + mbRows - 1;
        var pacer = new LaunchPacer(_accelerator);
        for (int d = 0; d < totalDiagonals; d++)
        {
            int rMin = d - (mbCols - 1); if (rMin < 0) rMin = 0;
            int rMax = d; if (rMax > mbRows - 1) rMax = mbRows - 1;
            int diagCount = rMax - rMin + 1;
            int diagAndRMin = (d << 16) | (rMin & 0xFFFF);
            var p = new Vp9FrameSeqEncodeBatchParams
            {
                YStride = yStride,
                UvStride = uvStride,
                YCoefStride = yCoefStride,
                UvCoefStride = uvCoefStride,
                DequantStride = dequantStride,
                MbCols = mbCols,
                MbRows = mbRows,
                DiagAndRMin = diagAndRMin,
                DiagCount = diagCount,
                FrameMiRows = frameMiRows,
                FrameMiCols = frameMiCols,
                Placement = SerialThreadPlacement.Create(_accelerator, _batchGroupSize, frameCount * diagCount),
                TileInfo = tileInfo,
            };
            _batchKernel(checked((int)p.Placement.Extent),
                yPlane, uPlane, vPlane,
                yRecon, uRecon, vRecon,
                yCoefs, uCoefs, vCoefs,
                dequant, p);
            await pacer.LaunchedAsync();
            await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_accelerator, $"wavefront diagonal {d} of {totalDiagonals} ({frameCount} frames x {diagCount})");
        }
    }

    /// <summary>
    /// Try the single-dispatch wave-front: one block per frame, peakDiag
    /// threads per block, all 47 diagonals folded into one kernel via
    /// Group.Barrier.
    /// </summary>
    public async Task<bool> TryRunBatchSingleDispatchAsync(
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane,
        ArrayView<byte> yRecon, ArrayView<byte> uRecon, ArrayView<byte> vRecon,
        ArrayView<short> yCoefs, ArrayView<short> uCoefs, ArrayView<short> vCoefs,
        ArrayView<int> dequant,
        int mbCols, int mbRows, int frameCount,
        int yStride, int uvStride,
        int yCoefStride, int uvCoefStride, int dequantStride,
        int frameMiRows = 0, int frameMiCols = 0)
    {
        if (frameCount <= 0) throw new ArgumentOutOfRangeException(nameof(frameCount));
        int peakDiag = mbCols < mbRows ? mbCols : mbRows;
        int totalDiagonals = mbCols + mbRows - 1;
        if (peakDiag > 1024) return false;
        if (frameMiRows == 0) frameMiRows = mbRows * 2;
        if (frameMiCols == 0) frameMiCols = mbCols * 2;

        var p = new Vp9FrameSeqEncodeBatchParams
        {
            YStride = yStride,
            UvStride = uvStride,
            YCoefStride = yCoefStride,
            UvCoefStride = uvCoefStride,
            DequantStride = dequantStride,
            MbCols = mbCols,
            MbRows = mbRows,
            DiagAndRMin = 0,
            DiagCount = peakDiag,
            FrameMiRows = frameMiRows,
            FrameMiCols = frameMiCols,
        };
        var kernel = KernelLoadBatch.OnFirstUse(_accelerator, ref _singleDispatchBatchKernel, static a => a.LoadStreamKernel<
            ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
            ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
            ArrayView<short>, ArrayView<short>, ArrayView<short>,
            ArrayView<int>,
            Vp9FrameSeqEncodeBatchParams, int, int>(Vp9EncodeWavefrontGroupKernel));
        // diagonals [dStart, dEnd) per launch (dStart rides in DiagAndRMin).
        var pacer = new LaunchPacer(_accelerator);
        for (int dStart = 0; dStart < totalDiagonals; dStart += DiagonalsPerLaunch)
        {
            int dEnd = Math.Min(dStart + DiagonalsPerLaunch, totalDiagonals);
            p.DiagAndRMin = dStart;
            kernel(
                new KernelConfig(frameCount, peakDiag),
                yPlane, uPlane, vPlane,
                yRecon, uRecon, vRecon,
                yCoefs, uCoefs, vCoefs,
                dequant, p, frameCount, dEnd);
            await pacer.LaunchedAsync();
            // WORKAROUND: drain each group-kernel slice. In Chrome WebGPU (D3D12, NVIDIA RTX 4070) a
            // Vp9EntropyStepKernel queued while this barrier kernel still runs leaves the device in a state
            // where a LATER launch (the next encoder's first Vp9EncodeWavefrontBatchKernel) dies with
            // DXGI_ERROR_DEVICE_HUNG. Toggling ILGPU dispatch batching, single pass, caches or the compile
            // path changes nothing; a raw WebGPU replay without ILGPU did not reproduce, so the root cause
            // is unproven. Approved by TJ 2026-10-29; tracked in Docs/status.md (VP9 WebGPU device hang).
            // Regression test: WebGPU Batch_ArrayViewOverload then Batch_Unaligned in one page.
            await _accelerator.SynchronizeAsync();
            await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_accelerator, $"wavefront single-dispatch diagonals {dStart}..{dEnd} of {totalDiagonals} ({frameCount} frames x {peakDiag})");
        }
        return true;
    }

    /// <summary>
    /// Wave-front diagonals one single-dispatch launch walks. A diagonal costs one macroblock encode per thread
    /// (a 16x16 and two 8x8 FDCT / quantize / IDCT passes), so a launch stays at a few milliseconds.
    /// </summary>
    public const int DiagonalsPerLaunch = 8;

    private static void Vp9EncodeWavefrontGroupKernel(
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane,
        ArrayView<byte> yRecon, ArrayView<byte> uRecon, ArrayView<byte> vRecon,
        ArrayView<short> yCoefs, ArrayView<short> uCoefs, ArrayView<short> vCoefs,
        ArrayView<int> dequant,
        Vp9FrameSeqEncodeBatchParams p, int frameCount, int diagEnd)
    {
        int frameIdx = Grid.IdxX;
        int posInDiag = Group.IdxX;
        int mbCols = p.MbCols;
        int mbRows = p.MbRows;
        if (frameIdx >= frameCount) return;

        var fY = yPlane.SubView((long)frameIdx * p.YStride, p.YStride);
        var fU = uPlane.SubView((long)frameIdx * p.UvStride, p.UvStride);
        var fV = vPlane.SubView((long)frameIdx * p.UvStride, p.UvStride);
        var fYR = yRecon.SubView((long)frameIdx * p.YStride, p.YStride);
        var fUR = uRecon.SubView((long)frameIdx * p.UvStride, p.UvStride);
        var fVR = vRecon.SubView((long)frameIdx * p.UvStride, p.UvStride);
        var fYC = yCoefs.SubView((long)frameIdx * p.YCoefStride, p.YCoefStride);
        var fUC = uCoefs.SubView((long)frameIdx * p.UvCoefStride, p.UvCoefStride);
        var fVC = vCoefs.SubView((long)frameIdx * p.UvCoefStride, p.UvCoefStride);
        var fDQ = dequant.SubView((long)frameIdx * p.DequantStride, p.DequantStride);

        int yStride = mbCols * 16;
        int uvStride = mbCols * 8;
        int yDcQ = fDQ[0]; int yAcQ = fDQ[1];
        int uvDcQ = fDQ[2]; int uvAcQ = fDQ[3];

        var residual = LocalMemory.Allocate<short>(256);
        var coefsInt = LocalMemory.Allocate<int>(256);
        var coefsShort = LocalMemory.Allocate<short>(256);
        var fdctScratch = LocalMemory.Allocate<int>(256);
        var idctScratch = LocalMemory.Allocate<int>(256);
        var aboveLuma = LocalMemory.Allocate<byte>(16);
        var leftLuma = LocalMemory.Allocate<byte>(16);
        var aboveChroma = LocalMemory.Allocate<byte>(8);
        var leftChroma = LocalMemory.Allocate<byte>(8);

        for (int d = p.DiagAndRMin; d < diagEnd; d++)
        {
            int rMin = d - (mbCols - 1); if (rMin < 0) rMin = 0;
            int rMax = d; if (rMax > mbRows - 1) rMax = mbRows - 1;
            int diagCount = rMax - rMin + 1;
            int mbRow = rMin + posInDiag;
            int mbCol = d - mbRow;
            bool active = posInDiag < diagCount && mbRow >= 0 && mbRow < mbRows && mbCol >= 0 && mbCol < mbCols;
            if (active)
            {
                int shape = BoundaryShape(mbRow, mbCol, p.FrameMiRows, p.FrameMiCols);
                EncodeMacroblock(
                    mbRow, mbCol, mbCols, p.TileInfo, yStride, uvStride,
                    fY, fU, fV,
                    fYR, fUR, fVR,
                    fYC, fUC, fVC,
                    yDcQ, yAcQ, uvDcQ, uvAcQ,
                    residual, coefsInt, coefsShort,
                    fdctScratch, idctScratch,
                    aboveLuma, leftLuma, aboveChroma, leftChroma,
                    shape);
            }
            Group.Barrier();
        }
    }

    /// <summary>
    /// Compute whether an MB at (mbRow, mbCol) sits at the bottom-edge SB16
    /// boundary given display mi rows. SB16 is 2 mi tall; boundary fires
    /// when miRow + 1 &gt;= frameMiRows where miRow = mbRow*2.
    /// </summary>
    /// <summary>
    /// The MB's leaf at the display edge: 0 inside, 1 bottom edge (its lower mi row is outside: BLOCK_16X8), 2 right
    /// edge (its right mi column is outside: BLOCK_8X16), 3 both (BLOCK_8X8).
    /// </summary>
    private static int BoundaryShape(int mbRow, int mbCol, int frameMiRows, int frameMiCols)
    {
        int bottom = frameMiRows < mbRow * 2 + 2 ? 1 : 0;
        int right = frameMiCols < mbCol * 2 + 2 ? 2 : 0;
        return bottom | right;
    }

    private static bool IsBoundaryMb(int mbRow, int frameMiRows)
    {
        // mbRow * 2 = miRow of MB top. SB16's bottom mi at miRow+1.
        // Boundary when (miRow+1) is at or past the display boundary.
        return frameMiRows < (mbRow * 2 + 2);
    }

    /// <summary>Batch wave-front kernel: thread = (frame, mb-on-diag).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void Vp9EncodeWavefrontBatchKernel(
        Index1D idx,
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane,
        ArrayView<byte> yRecon, ArrayView<byte> uRecon, ArrayView<byte> vRecon,
        ArrayView<short> yCoefs, ArrayView<short> uCoefs, ArrayView<short> vCoefs,
        ArrayView<int> dequant,
        Vp9FrameSeqEncodeBatchParams p)
    {
        int g = SerialThreadPlacement.WorkingThread(p.Placement, idx.X);
        if (g < 0) return;
        int frameIdx = g / p.DiagCount;
        int posOnDiag = g - frameIdx * p.DiagCount;
        int diagD = p.DiagAndRMin >> 16;
        int rMin = p.DiagAndRMin & 0xFFFF;
        int mbRow = rMin + posOnDiag;
        int mbCol = diagD - mbRow;
        if (mbRow < 0 || mbRow >= p.MbRows || mbCol < 0 || mbCol >= p.MbCols) return;

        var fY = yPlane.SubView((long)frameIdx * p.YStride, p.YStride);
        var fU = uPlane.SubView((long)frameIdx * p.UvStride, p.UvStride);
        var fV = vPlane.SubView((long)frameIdx * p.UvStride, p.UvStride);
        var fYR = yRecon.SubView((long)frameIdx * p.YStride, p.YStride);
        var fUR = uRecon.SubView((long)frameIdx * p.UvStride, p.UvStride);
        var fVR = vRecon.SubView((long)frameIdx * p.UvStride, p.UvStride);
        var fYC = yCoefs.SubView((long)frameIdx * p.YCoefStride, p.YCoefStride);
        var fUC = uCoefs.SubView((long)frameIdx * p.UvCoefStride, p.UvCoefStride);
        var fVC = vCoefs.SubView((long)frameIdx * p.UvCoefStride, p.UvCoefStride);
        var fDQ = dequant.SubView((long)frameIdx * p.DequantStride, p.DequantStride);

        int yStride = p.MbCols * 16;
        int uvStride = p.MbCols * 8;
        int yDcQ = fDQ[0]; int yAcQ = fDQ[1];
        int uvDcQ = fDQ[2]; int uvAcQ = fDQ[3];

        var residual = LocalMemory.Allocate<short>(256);
        var coefsInt = LocalMemory.Allocate<int>(256);
        var coefsShort = LocalMemory.Allocate<short>(256);
        var fdctScratch = LocalMemory.Allocate<int>(256);
        var idctScratch = LocalMemory.Allocate<int>(256);
        var aboveLuma = LocalMemory.Allocate<byte>(16);
        var leftLuma = LocalMemory.Allocate<byte>(16);
        var aboveChroma = LocalMemory.Allocate<byte>(8);
        var leftChroma = LocalMemory.Allocate<byte>(8);

        int shape = BoundaryShape(mbRow, mbCol, p.FrameMiRows, p.FrameMiCols);
        EncodeMacroblock(
            mbRow, mbCol, p.MbCols, p.TileInfo, yStride, uvStride,
            fY, fU, fV,
            fYR, fUR, fVR,
            fYC, fUC, fVC,
            yDcQ, yAcQ, uvDcQ, uvAcQ,
            residual, coefsInt, coefsShort,
            fdctScratch, idctScratch,
            aboveLuma, leftLuma, aboveChroma, leftChroma,
            shape);
    }

    /// <summary>Encode a single 16x16 macroblock (Y + U + V).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void EncodeMacroblock(
        int mbRow, int mbCol, int mbCols,
        int yStride, int uvStride,
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane,
        ArrayView<byte> yRecon, ArrayView<byte> uRecon, ArrayView<byte> vRecon,
        ArrayView<short> yCoefs, ArrayView<short> uCoefs, ArrayView<short> vCoefs,
        int yDcQ, int yAcQ, int uvDcQ, int uvAcQ,
        ArrayView<short> residual, ArrayView<int> coefsInt, ArrayView<short> coefsShort,
        ArrayView<int> fdctScratch, ArrayView<int> idctScratch,
        ArrayView<byte> aboveLuma, ArrayView<byte> leftLuma,
        ArrayView<byte> aboveChroma, ArrayView<byte> leftChroma)
    {
        EncodeMacroblock(mbRow, mbCol, mbCols, 0, yStride, uvStride,
            yPlane, uPlane, vPlane, yRecon, uRecon, vRecon,
            yCoefs, uCoefs, vCoefs, yDcQ, yAcQ, uvDcQ, uvAcQ,
            residual, coefsInt, coefsShort, fdctScratch, idctScratch,
            aboveLuma, leftLuma, aboveChroma, leftChroma,
            shape: 0);
    }

    /// <summary>
    /// Encode one MB. <paramref name="shape"/>: 0 the whole BLOCK_16X16; at the frame's display edge only the part
    /// inside it, as the walker codes it (see <see cref="BoundaryShape"/>): 1 the top BLOCK_16X8 (bottom edge), 2 the
    /// left BLOCK_8X16 (right edge), 3 the top-left BLOCK_8X8 (the corner).
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void EncodeMacroblock(
        int mbRow, int mbCol, int mbCols, int tileInfo,
        int yStride, int uvStride,
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane,
        ArrayView<byte> yRecon, ArrayView<byte> uRecon, ArrayView<byte> vRecon,
        ArrayView<short> yCoefs, ArrayView<short> uCoefs, ArrayView<short> vCoefs,
        int yDcQ, int yAcQ, int uvDcQ, int uvAcQ,
        ArrayView<short> residual, ArrayView<int> coefsInt, ArrayView<short> coefsShort,
        ArrayView<int> fdctScratch, ArrayView<int> idctScratch,
        ArrayView<byte> aboveLuma, ArrayView<byte> leftLuma,
        ArrayView<byte> aboveChroma, ArrayView<byte> leftChroma,
        int shape)
    {
        long mbIdx = (long)mbRow * mbCols + mbCol;
        long yBase = (long)mbRow * 16 * yStride + mbCol * 16;
        long uvBase = (long)mbRow * 8 * uvStride + mbCol * 8;

        int topAvail = mbRow > 0 ? 1 : 0;
        // left: inside the tile column only (libvpx: left_mi is NULL at the tile's first mode-info column)
        int leftAvail = mbCol * 2 > TileColStartMi(mbCol * 2, tileInfo) ? 1 : 0;
        int variant = ComputeVariant(topAvail, leftAvail);

        if (shape == 0)
        {
            EncodeLumaBlock16x16(
                yBase, yStride,
                yPlane, yRecon, yCoefs, mbIdx,
                yDcQ, yAcQ,
                topAvail, leftAvail, variant,
                residual, coefsInt, coefsShort, fdctScratch, idctScratch,
                aboveLuma, leftLuma);

            EncodeChromaBlock8x8(
                uvBase, uvStride,
                uPlane, uRecon, uCoefs, mbIdx,
                uvDcQ, uvAcQ,
                topAvail, leftAvail, variant,
                residual, coefsInt, coefsShort, fdctScratch, idctScratch,
                aboveChroma, leftChroma);

            EncodeChromaBlock8x8(
                uvBase, uvStride,
                vPlane, vRecon, vCoefs, mbIdx,
                uvDcQ, uvAcQ,
                topAvail, leftAvail, variant,
                residual, coefsInt, coefsShort, fdctScratch, idctScratch,
                aboveChroma, leftChroma);
        }
        else
        {
            // Boundary MB, the leaf the walker emits (task #23 adds the right edge and the corner):
            //   shape 1, bottom edge: PARTITION_HORZ, the top BLOCK_16X8 (two 8x8 side by side);
            //   shape 2, right edge:  PARTITION_VERT, the left BLOCK_8X16 (two 8x8 stacked);
            //   shape 3, the corner:  forced SPLIT, the top-left BLOCK_8X8 only.
            // Luma Tx8x8 per 8x8, chroma Tx4x4 per 4x4, in the decoder's order (luma sub-blocks, then U, then V). The second
            // sub-block's top (vertical stack) or left (side by side) neighbour is the first one, always available. One
            // call site per helper and plane (Chrome's D3D compiler inlines every call).
            int subs = shape == 3 ? 1 : 2;
            for (int k = 0; k < subs; k++)
            {
                int rOff = shape == 2 ? k * 8 : 0, cOff = shape == 1 ? k * 8 : 0;
                int t = rOff > 0 ? 1 : topAvail, l = cOff > 0 ? 1 : leftAvail;
                EncodeBoundaryLuma8x8(yBase + (long)rOff * yStride + cOff, yStride,
                    yPlane, yRecon, yCoefs, mbIdx * 256 + k * 64,
                    yDcQ, yAcQ, t, l, ComputeVariant(t, l),
                    residual, coefsInt, coefsShort, fdctScratch, idctScratch,
                    aboveLuma, leftLuma);
            }
            for (int k = 0; k < subs; k++)
            {
                int rOff = shape == 2 ? k * 4 : 0, cOff = shape == 1 ? k * 4 : 0;
                int t = rOff > 0 ? 1 : topAvail, l = cOff > 0 ? 1 : leftAvail;
                EncodeBoundaryChroma4x4(uvBase + (long)rOff * uvStride + cOff, uvStride,
                    uPlane, uRecon, uCoefs, mbIdx * 64 + k * 16,
                    uvDcQ, uvAcQ, t, l, ComputeVariant(t, l),
                    residual, coefsInt, coefsShort, fdctScratch, idctScratch,
                    aboveChroma, leftChroma);
            }
            for (int k = 0; k < subs; k++)
            {
                int rOff = shape == 2 ? k * 4 : 0, cOff = shape == 1 ? k * 4 : 0;
                int t = rOff > 0 ? 1 : topAvail, l = cOff > 0 ? 1 : leftAvail;
                EncodeBoundaryChroma4x4(uvBase + (long)rOff * uvStride + cOff, uvStride,
                    vPlane, vRecon, vCoefs, mbIdx * 64 + k * 16,
                    uvDcQ, uvAcQ, t, l, ComputeVariant(t, l),
                    residual, coefsInt, coefsShort, fdctScratch, idctScratch,
                    aboveChroma, leftChroma);
            }
        }
    }

    /// <summary>Boundary-MB top-half luma 8x8 sub-block (Tx8x8).</summary>
    private static void EncodeBoundaryLuma8x8(
        long yBase, int yStride,
        ArrayView<byte> ySrc, ArrayView<byte> yRecon,
        ArrayView<short> yCoefs, long coefBase,
        int dcQ, int acQ,
        int topAvail, int leftAvail, int variant,
        ArrayView<short> residual, ArrayView<int> coefsInt, ArrayView<short> coefsShort,
        ArrayView<int> fdctScratch, ArrayView<int> idctScratch,
        ArrayView<byte> aboveBuf, ArrayView<byte> leftBuf)
    {
        if (topAvail != 0)
        {
            for (int i = 0; i < 8; i++) aboveBuf[i] = yRecon[yBase - yStride + i];
        }
        if (leftAvail != 0)
        {
            for (int r = 0; r < 8; r++) leftBuf[r] = yRecon[yBase + (long)r * yStride - 1];
        }
        Vp9DcPredictorGpu.Predict(aboveBuf, 0, leftBuf, 0,
            yRecon, yBase, yStride, 8, variant);
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
            {
                int s = ySrc[yBase + (long)r * yStride + c];
                int p = yRecon[yBase + (long)r * yStride + c];
                residual[r * 8 + c] = (short)(s - p);
            }
        Vp9ForwardDct8x8Gpu.Forward8x8(residual, 0, 8, coefsInt, 0, fdctScratch);
        Vp9ForwardQuantizerGpu.QuantizeBlock(coefsInt, 0, 64, dcQ, acQ);
        for (int i = 0; i < 64; i++)
        {
            short q = (short)coefsInt[i];
            yCoefs[coefBase + i] = q;
            coefsShort[i] = q;
        }
        Vp9DequantBlockGpu.DequantizeBlock(coefsShort, 0, 64, dcQ, acQ);
        Vp9Idct8x8Gpu.Idct8x8(coefsShort, 0, yRecon, yBase, yStride, idctScratch);
    }

    /// <summary>Boundary-MB top-half chroma 4x4 sub-block (Tx4x4).</summary>
    private static void EncodeBoundaryChroma4x4(
        long uvBase, int uvStride,
        ArrayView<byte> src, ArrayView<byte> recon,
        ArrayView<short> coefsOut, long coefBase,
        int dcQ, int acQ,
        int topAvail, int leftAvail, int variant,
        ArrayView<short> residual, ArrayView<int> coefsInt, ArrayView<short> coefsShort,
        ArrayView<int> fdctScratch, ArrayView<int> idctScratch,
        ArrayView<byte> aboveBuf, ArrayView<byte> leftBuf)
    {
        if (topAvail != 0)
        {
            for (int i = 0; i < 4; i++) aboveBuf[i] = recon[uvBase - uvStride + i];
        }
        if (leftAvail != 0)
        {
            for (int r = 0; r < 4; r++) leftBuf[r] = recon[uvBase + (long)r * uvStride - 1];
        }
        Vp9DcPredictorGpu.Predict(aboveBuf, 0, leftBuf, 0,
            recon, uvBase, uvStride, 4, variant);
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
            {
                int s = src[uvBase + (long)r * uvStride + c];
                int p = recon[uvBase + (long)r * uvStride + c];
                residual[r * 4 + c] = (short)(s - p);
            }
        Vp9ForwardDct4x4Gpu.Transform(residual, 0, 4, coefsInt, 0, fdctScratch, 0);
        Vp9ForwardQuantizerGpu.QuantizeBlock(coefsInt, 0, 16, dcQ, acQ);
        for (int i = 0; i < 16; i++)
        {
            short q = (short)coefsInt[i];
            coefsOut[coefBase + i] = q;
            coefsShort[i] = q;
        }
        Vp9DequantBlockGpu.DequantizeBlock(coefsShort, 0, 16, dcQ, acQ);
        // Idct4x4 needs a 16-short scratch; use the second half of coefsShort.
        Vp9Idct4x4Gpu.Idct4x4(coefsShort, 0, recon, uvBase, uvStride, coefsShort.SubView(16, 16));
    }

    /// <summary>Encode one Y 16x16 block end-to-end.</summary>
    private static void EncodeLumaBlock16x16(
        long yBase, int yStride,
        ArrayView<byte> ySrc, ArrayView<byte> yRecon,
        ArrayView<short> yCoefs, long mbIdx,
        int dcQ, int acQ,
        int topAvail, int leftAvail, int variant,
        ArrayView<short> residual, ArrayView<int> coefsInt, ArrayView<short> coefsShort,
        ArrayView<int> fdctScratch, ArrayView<int> idctScratch,
        ArrayView<byte> aboveBuf, ArrayView<byte> leftBuf)
    {
        // Build above edge from recon's row above (when available).
        if (topAvail != 0)
        {
            for (int i = 0; i < 16; i++)
                aboveBuf[i] = yRecon[yBase - yStride + i];
        }
        // Build left edge from recon's column to the left (when available).
        if (leftAvail != 0)
        {
            for (int r = 0; r < 16; r++)
                leftBuf[r] = yRecon[yBase + (long)r * yStride - 1];
        }

        // DC predict into recon (writes 16x16 = 256 bytes at yRecon[yBase..]).
        Vp9DcPredictorGpu.Predict(
            aboveBuf, 0, leftBuf, 0,
            yRecon, yBase, yStride,
            16, variant);

        // Residual = src - pred. Pred is in recon now.
        for (int r = 0; r < 16; r++)
        {
            for (int c = 0; c < 16; c++)
            {
                int s = ySrc[yBase + (long)r * yStride + c];
                int p = yRecon[yBase + (long)r * yStride + c];
                residual[r * 16 + c] = (short)(s - p);
            }
        }

        // FDCT 16x16: residual (short) -> coefsInt (int).
        Vp9ForwardDct16x16Gpu.Forward16x16(residual, 0, 16, coefsInt, 0, fdctScratch);

        // Forward quantize in place on coefsInt.
        Vp9ForwardQuantizerGpu.QuantizeBlock(coefsInt, 0, 256, dcQ, acQ);

        // Save quantized coefs to global yCoefs[mbIdx*256..] and stage
        // a short copy in coefsShort for the inverse path.
        long yCoefBase = mbIdx * 256;
        for (int i = 0; i < 256; i++)
        {
            short q = (short)coefsInt[i];
            yCoefs[yCoefBase + i] = q;
            coefsShort[i] = q;
        }

        // Dequant in place on coefsShort.
        Vp9DequantBlockGpu.DequantizeBlock(coefsShort, 0, 256, dcQ, acQ);

        // IDCT 16x16 + add residual to recon (in place).
        Vp9Idct16x16Gpu.Idct16x16(coefsShort, 0, yRecon, yBase, yStride, idctScratch);
    }

    /// <summary>Encode one chroma 8x8 block (U or V) end-to-end.</summary>
    private static void EncodeChromaBlock8x8(
        long uvBase, int uvStride,
        ArrayView<byte> src, ArrayView<byte> recon,
        ArrayView<short> coefsOut, long mbIdx,
        int dcQ, int acQ,
        int topAvail, int leftAvail, int variant,
        ArrayView<short> residual, ArrayView<int> coefsInt, ArrayView<short> coefsShort,
        ArrayView<int> fdctScratch, ArrayView<int> idctScratch,
        ArrayView<byte> aboveBuf, ArrayView<byte> leftBuf)
    {
        if (topAvail != 0)
        {
            for (int i = 0; i < 8; i++)
                aboveBuf[i] = recon[uvBase - uvStride + i];
        }
        if (leftAvail != 0)
        {
            for (int r = 0; r < 8; r++)
                leftBuf[r] = recon[uvBase + (long)r * uvStride - 1];
        }

        Vp9DcPredictorGpu.Predict(
            aboveBuf, 0, leftBuf, 0,
            recon, uvBase, uvStride,
            8, variant);

        for (int r = 0; r < 8; r++)
        {
            for (int c = 0; c < 8; c++)
            {
                int s = src[uvBase + (long)r * uvStride + c];
                int p = recon[uvBase + (long)r * uvStride + c];
                residual[r * 8 + c] = (short)(s - p);
            }
        }

        Vp9ForwardDct8x8Gpu.Forward8x8(residual, 0, 8, coefsInt, 0, fdctScratch);
        Vp9ForwardQuantizerGpu.QuantizeBlock(coefsInt, 0, 64, dcQ, acQ);

        long coefBase = mbIdx * 64;
        for (int i = 0; i < 64; i++)
        {
            short q = (short)coefsInt[i];
            coefsOut[coefBase + i] = q;
            coefsShort[i] = q;
        }

        Vp9DequantBlockGpu.DequantizeBlock(coefsShort, 0, 64, dcQ, acQ);
        Vp9Idct8x8Gpu.Idct8x8(coefsShort, 0, recon, uvBase, uvStride, idctScratch);
    }

    /// <summary>
    /// Map (topAvail, leftAvail) to the matching <see cref="Vp9DcVariant"/>
    /// integer. Returns: 0 = Both, 1 = TopOnly, 2 = LeftOnly, 3 = None.
    /// </summary>
    /// <summary>
    /// The first mode-info column of the tile column holding <paramref name="miCol"/> (libvpx get_tile_offset;
    /// <paramref name="tileInfo"/> = log2 tile columns | superblock columns &lt;&lt; 8; 0 = one tile: 0).
    /// </summary>
    private static int TileColStartMi(int miCol, int tileInfo)
    {
        int log2 = tileInfo & 0xFF, sbCols = tileInfo >> 8;
        int start = 0;
        int tiles = 1 << log2;
        for (int c = 1; c < tiles; c++)
        {
            int cs = ((c * sbCols) >> log2) << 3;
            if (cs <= miCol) start = cs;
        }
        return start;
    }

    private static int ComputeVariant(int topAvail, int leftAvail)
    {
        if (topAvail != 0 && leftAvail != 0) return (int)Vp9DcVariant.Both;
        if (topAvail != 0) return (int)Vp9DcVariant.TopOnly;
        if (leftAvail != 0) return (int)Vp9DcVariant.LeftOnly;
        return (int)Vp9DcVariant.None;
    }

    /// <summary>Release kernel resources.</summary>
    public void Dispose() { /* auto-grouped */ }
}
