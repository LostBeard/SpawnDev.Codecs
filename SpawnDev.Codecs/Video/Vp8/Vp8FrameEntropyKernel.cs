// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP8 frame-level entropy coding kernel. Runs the per-MB entropy
// stage entirely GPU-resident: writes mode bits to partition0 and
// coef tokens to a single token partition (v1 = npart=1).
//
// One thread per frame for v1, sequential within the thread, but RESUMABLE: a launch codes at most
// MbsPerLaunch macroblocks and stops, so no launch grows with the picture (a single launch over a whole
// frame held the GPU for tens of milliseconds at test sizes and seconds at 4K, long enough to stall the
// desktop compositor and trip the OS GPU watchdog). Everything carried from one macroblock to the next -
// both bool encoders, the left non-zero contexts and the macroblock cursor - lives in a small per-frame
// int state region (StateInts) between launches; the above contexts were already in device memory. The
// host launches ceil(mbCount / MbsPerLaunch) steps (a bound it knows, no readback); the step that codes
// the last macroblock also stops both coders and writes the lengths, and a step after that does nothing.
//
// What this kernel does NOT do (caller responsibility):
// - Frame header writing (caller pre-populates partition0 with the
//   frame header bits via the CPU Vp8FrameHeaderWriter, then runs
//   this kernel which APPENDS the per-MB modes after the header).
//   For the v1 unit test we skip the header entirely - both CPU and
//   GPU encoders skip it for an apples-to-apples comparison.
// - npart > 1 token partitions.
// - Inter modes / B_PRED / 4x4 mode trees (v1 assumes all DC_PRED).
//
// Constants buffer layout (constsExtended) - 62 bytes total:
//   Bytes  0..55  : Vp8CoefBlockEncoderGpu standard 56-byte layout
//                   (zigzag + bands + cat3-6).
//   Bytes 56..58  : kfYModeProbs (3 bytes - DefaultKfYModeProb[0..2]).
//   Bytes 59..61  : kfUvModeProbs (3 bytes - DefaultKfUvModeProb[0..2]).
// Caller materializes via ExtendConstsBuffer().

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>
/// Where the coefficient levels of a batch of frames lie in one buffer of shorts: every frame's Y blocks, then every frame's Y2 blocks,
/// then U, then V, each region starting on a 256-byte boundary (WebGPU binds the regions apart in the sequential encoder's kernel).
/// </summary>
public static class Vp8LevelLayout
{
    private static long Align(long shorts) => (shorts + 127) & ~127L;
    /// <summary>First short of the Y2 blocks (16 a macroblock); the Y blocks (256 a macroblock) start at 0.</summary>
    public static long Y2At(int mbCount, int frameCount) => Align(256L * mbCount * frameCount);
    /// <summary>First short of the U blocks (64 a macroblock).</summary>
    public static long UAt(int mbCount, int frameCount) => Y2At(mbCount, frameCount) + Align(16L * mbCount * frameCount);
    /// <summary>First short of the V blocks (64 a macroblock).</summary>
    public static long VAt(int mbCount, int frameCount) => UAt(mbCount, frameCount) + Align(64L * mbCount * frameCount);
    /// <summary>Shorts of the whole buffer.</summary>
    public static long Length(int mbCount, int frameCount) => VAt(mbCount, frameCount) + Align(64L * mbCount * frameCount);
}

/// <summary>Per-frame slot strides for the batch entropy kernel. The levels' place follows from the frame and batch size (<see cref="Vp8LevelLayout"/>).</summary>
public struct Vp8FrameEntropyBatchStrides
{
    /// <summary>partition0Out bytes per frame.</summary>
    public int P0Stride;
    /// <summary>tokenP0Out bytes per frame.</summary>
    public int TpStride;
    /// <summary>aboveCtx bytes per frame (mbCols * 9).</summary>
    public int AboveStride;
    /// <summary>mbCols.</summary>
    public int MbCols;
    /// <summary>mbRows.</summary>
    public int MbRows;
}

/// <summary>
/// VP8 frame-level entropy coding kernel. v1: one thread per frame, all MBs DC_PRED, npart=1, run as
/// bounded resumable launches of <see cref="MbsPerLaunch"/> macroblocks. Writes per-MB modes to partition0
/// and coefs to a single token partition - all GPU-resident.
/// </summary>
/// <remarks>Not thread-safe: the resumable-launch state buffer is owned by the instance.</remarks>
public sealed class Vp8FrameEntropyKernel : IDisposable
{
    /// <summary>Total bytes in the extended constants buffer.</summary>
    public const int ConstsExtendedTotalBytes = 62;
    /// <summary>kfYModeProbs offset within constsExtended.</summary>
    public const int KfYModeProbsOffset = 56;
    /// <summary>kfUvModeProbs offset within constsExtended.</summary>
    public const int KfUvModeProbsOffset = 59;

    /// <summary>
    /// Macroblocks one launch codes per frame. A macroblock is up to 25 coefficient blocks of 16 tokens (~0.2 ms
    /// of serial bool coding for a busy one on a desktop GPU), so a launch stays at a few milliseconds whatever
    /// the picture size.
    /// </summary>
    public const int MbsPerLaunch = 16;

    // Per-frame resumable state (ints).
    private const int StStarted = 0;    // 0 until the first step initializes the coders
    private const int StDone = 1;       // 1 once both coders are stopped and the lengths written
    private const int StNextMb = 2;     // next macroblock (raster index)
    private const int StP0 = 3;         // partition0 bool encoder (Vp8BoolEncoderGpu.StateInts)
    private const int StTp = StP0 + Vp8BoolEncoderGpu.StateInts;   // token partition bool encoder
    private const int StLeft = StTp + Vp8BoolEncoderGpu.StateInts; // 9 left non-zero contexts
    /// <summary>Ints of resumable state per frame.</summary>
    public const int StateInts = StLeft + 9;

    private readonly Accelerator _accelerator;
    private readonly StageBuffer<int> _state;

    // Batch kernel handles both single-frame and N-frame dispatches; single-
    // frame goes through extent=1 with full-buffer strides. See VP9 entropy
    // kernel for the same pattern - collapsed 2026-05-06 to halve cold-
    // compile cost on Wasm where the inlined entropy walker body is the
    // dominant compile-time pressure (Wasm structural analysis: 5K inlined
    // call sites + 52K locals per kernel module pre-collapse).
    private readonly Action<
        Index1D,
        ArrayView<short>,
        ArrayView<byte>, ArrayView<byte>,
        ArrayView<byte>, ArrayView<byte>, ArrayView<long>,
        ArrayView<byte>, ArrayView<int>, ArrayView<int>,
        Vp8FrameEntropyBatchStrides, long, long, long, int> _batchKernel;

    /// <summary>Compile.</summary>
    public Vp8FrameEntropyKernel(Accelerator accelerator)
    {
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _state = new StageBuffer<int>(accelerator);
        _batchKernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D,
            ArrayView<short>,
            ArrayView<byte>, ArrayView<byte>,
            ArrayView<byte>, ArrayView<byte>, ArrayView<long>,
            ArrayView<byte>, ArrayView<int>, ArrayView<int>,
            Vp8FrameEntropyBatchStrides, long, long, long, int>(Vp8EntropyStepKernel);
    }

    /// <summary>
    /// Build the extended consts buffer (56-byte standard + 6 mode-prob bytes).
    /// </summary>
    public static byte[] BuildExtendedConstsBuffer()
    {
        var buf = new byte[ConstsExtendedTotalBytes];
        var standard = Vp8CoefBlockEncoderGpu.BuildConstsBuffer();
        Array.Copy(standard, buf, standard.Length);
        var kfY = Vp8ModeProbTables.DefaultKfYModeProb;
        var kfUv = Vp8ModeProbTables.DefaultKfUvModeProb;
        Array.Copy(kfY, 0, buf, KfYModeProbsOffset, 3);
        Array.Copy(kfUv, 0, buf, KfUvModeProbsOffset, 3);
        return buf;
    }

    /// <summary>
    /// Encode one frame's per-MB entropy (bounded launches of <see cref="MbsPerLaunch"/> macroblocks, paced with
    /// <see cref="LaunchPacer"/>). The work is queued, not awaited to completion.
    /// </summary>
    /// <param name="levels">The frame's quantized coefficients as <see cref="Vp8LevelLayout"/> places one frame's.</param>
    /// <param name="coefProbsByType">4 block types * 264 bytes (Y_no_DC=0, Y2=1, UV=2, Y_with_DC=3).</param>
    /// <param name="constsExtended">62-byte buffer per <see cref="BuildExtendedConstsBuffer"/>.</param>
    /// <param name="partition0Out">Per-MB modes output bool stream (worst-case sized).</param>
    /// <param name="tokenP0Out">Coef tokens output bool stream.</param>
    /// <param name="outLens">2 longs: [partition0Len, tokenP0Len].</param>
    /// <param name="aboveCtx">Frame-wide above-context buffer (mbCols * 9 bytes). Caller zero-initializes.</param>
    /// <param name="initialP0State">Initial partition0 bool encoder state (5 ints): [LowValue, Range, Count, OutLen, _]. Encoded as int because of ILGPU type-handling rules; LowValue/Range fit in 32 bits unsigned; Count is signed (starts at -24); OutLen is the byte offset into partition0Out where partition0 currently ends. The 5th int is reserved/unused. Pass [0, 255, -24, 0, 0] to start fresh.</param>
    /// <param name="mbCols">Macroblock columns.</param>
    /// <param name="mbRows">Macroblock rows.</param>
    public async Task RunAsync(
        ArrayView<short> levels,
        ArrayView<byte> coefProbsByType,
        ArrayView<byte> constsExtended,
        ArrayView<byte> partition0Out,
        ArrayView<byte> tokenP0Out,
        ArrayView<long> outLens,
        ArrayView<byte> aboveCtx,
        ArrayView<int> initialP0State,
        int mbCols, int mbRows)
    {
        if (mbCols <= 0 || mbRows <= 0) throw new ArgumentOutOfRangeException();
        if (outLens.Length < 2) throw new ArgumentException("outLens must hold 2 longs.", nameof(outLens));
        if (aboveCtx.Length < mbCols * 9L) throw new ArgumentException("aboveCtx must hold mbCols*9 bytes.", nameof(aboveCtx));
        if (constsExtended.Length < ConstsExtendedTotalBytes)
            throw new ArgumentException("constsExtended must be at least ConstsExtendedTotalBytes.", nameof(constsExtended));
        if (initialP0State.Length < 5)
            throw new ArgumentException("initialP0State must hold 5 ints.", nameof(initialP0State));
        // Single-frame goes through batch kernel at extent=1 with full-buffer
        // strides; SubView(0, fullLength) is a pointer-arithmetic no-op.
        var strides = new Vp8FrameEntropyBatchStrides
        {
            P0Stride = checked((int)partition0Out.Length),
            TpStride = checked((int)tokenP0Out.Length),
            AboveStride = checked((int)aboveCtx.Length),
            MbCols = mbCols,
            MbRows = mbRows,
        };
        await RunStepsAsync(1,
            levels,
            coefProbsByType, constsExtended,
            partition0Out, tokenP0Out, outLens,
            aboveCtx, initialP0State, strides);
    }

    /// <summary>
    /// Batch entropy: encode <paramref name="frameCount"/> frames in parallel
    /// (extent = frameCount, one thread per frame, each launch codes <see cref="MbsPerLaunch"/>
    /// macroblocks of every frame). <paramref name="levels"/> is laid out by <see cref="Vp8LevelLayout"/>; each
    /// other per-frame buffer is laid out as N concatenated slots, sliced via SubView in the kernel using the per-frame strides supplied in <paramref name="strides"/>.
    /// outLens is layered as 2 longs per frame: [F*2+0]=p0Len, [F*2+1]=tpLen.
    /// </summary>
    public async Task RunBatchAsync(
        ArrayView<short> levels,
        ArrayView<byte> coefProbsByType, ArrayView<byte> constsExtended,
        ArrayView<byte> partition0Out, ArrayView<byte> tokenP0Out,
        ArrayView<long> outLens,
        ArrayView<byte> aboveCtx, ArrayView<int> initialP0State,
        int frameCount, Vp8FrameEntropyBatchStrides strides)
    {
        if (frameCount <= 0) throw new ArgumentOutOfRangeException(nameof(frameCount));
        await RunStepsAsync(frameCount,
            levels,
            coefProbsByType, constsExtended,
            partition0Out, tokenP0Out, outLens,
            aboveCtx, initialP0State, strides);
    }

    private async Task RunStepsAsync(
        int frameCount,
        ArrayView<short> levels,
        ArrayView<byte> coefProbsByType, ArrayView<byte> constsExtended,
        ArrayView<byte> partition0Out, ArrayView<byte> tokenP0Out,
        ArrayView<long> outLens,
        ArrayView<byte> aboveCtx, ArrayView<int> initialP0State,
        Vp8FrameEntropyBatchStrides strides)
    {
        int mbCount = strides.MbCols * strides.MbRows;
        if (levels.Length < Vp8LevelLayout.Length(mbCount, frameCount)) throw new ArgumentException("levels is shorter than Vp8LevelLayout.Length.", nameof(levels));
        long y2At = Vp8LevelLayout.Y2At(mbCount, frameCount), uAt = Vp8LevelLayout.UAt(mbCount, frameCount), vAt = Vp8LevelLayout.VAt(mbCount, frameCount);
        long stateLen = (long)frameCount * StateInts;
        var state = (await _state.EnsureDrainedAsync(stateLen)).SubView(0, stateLen);
        state.MemSetToZero();
        int steps = (mbCount + MbsPerLaunch - 1) / MbsPerLaunch;
        var pacer = new LaunchPacer(_accelerator);
        for (int s = 0; s < steps; s++)
        {
            _batchKernel(frameCount,
                levels,
                coefProbsByType, constsExtended,
                partition0Out, tokenP0Out, outLens,
                aboveCtx, initialP0State, state, strides, y2At, uAt, vAt, MbsPerLaunch);
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>
    /// One bounded step of the entropy walk: each thread picks its frame slot via SubView and codes the next
    /// <paramref name="mbsPerLaunch"/> macroblocks of that frame. Single-frame dispatch goes through extent=1
    /// with full-buffer strides (SubView(0, fullLen) is a no-op).
    /// </summary>
    private static void Vp8EntropyStepKernel(
        Index1D idx,
        ArrayView<short> levels,
        ArrayView<byte> coefProbsByType,
        ArrayView<byte> constsExtended,
        ArrayView<byte> partition0Out,
        ArrayView<byte> tokenP0Out,
        ArrayView<long> outLens,
        ArrayView<byte> aboveCtx,
        ArrayView<int> initialP0State,
        ArrayView<int> stepState,
        Vp8FrameEntropyBatchStrides s,
        long y2At, long uAt, long vAt,
        int mbsPerLaunch)
    {
        int f = idx.X;
        long mbsBefore = (long)f * (s.MbCols * s.MbRows);   // the macroblocks of the batch's frames before this one
        var fp0 = partition0Out.SubView((long)f * s.P0Stride, s.P0Stride);
        var ftp = tokenP0Out.SubView((long)f * s.TpStride, s.TpStride);
        var fOutLens = outLens.SubView((long)f * 2, 2);
        var fAbove = aboveCtx.SubView((long)f * s.AboveStride, s.AboveStride);
        var fInitState = initialP0State.SubView((long)f * 5, 5);
        var fStep = stepState.SubView((long)f * StateInts, StateInts);
        EncodeFrameStep(
            levels, mbsBefore * 256, y2At + mbsBefore * 16, uAt + mbsBefore * 64, vAt + mbsBefore * 64,
            coefProbsByType, constsExtended,
            fp0, ftp, fOutLens,
            fAbove, fInitState, fStep,
            s.MbCols, s.MbRows, mbsPerLaunch);
    }

    /// <summary>
    /// Static body of one step. Takes already-frame-scoped views (callers SubView for batch) and where the frame's blocks start in <paramref name="levels"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void EncodeFrameStep(
        ArrayView<short> levels, long y4At, long y2At, long uAt, long vAt,
        ArrayView<byte> coefProbsByType,
        ArrayView<byte> constsExtended,
        ArrayView<byte> partition0Out,
        ArrayView<byte> tokenP0Out,
        ArrayView<long> outLens,
        ArrayView<byte> aboveCtx,
        ArrayView<int> initialP0State,
        ArrayView<int> st,
        int mbCols, int mbRows, int mbsPerLaunch)
    {
        if (st[StDone] != 0) return;

        // Probe slices in coefProbsByType. Block types: 0=Y_no_DC,
        // 1=Y2, 2=UV, 3=Y_with_DC.
        const int probsPerType = 8 * 33;

        Vp8BoolEncoderGpuState p0State;
        Vp8BoolEncoderGpuState tpState;
        if (st[StStarted] == 0)
        {
            // First step: partition0 continues from the snapshot the setup kernel took after writing the
            // frame header; tokenP0 always starts fresh. Left contexts start at zero (state was cleared).
            p0State = new Vp8BoolEncoderGpuState
            {
                LowValue = (uint)initialP0State[0],
                Range = (uint)initialP0State[1],
                Count = initialP0State[2],
                OutLen = (long)initialP0State[3],
            };
            tpState = Vp8BoolEncoderGpu.Init();
            st[StStarted] = 1;
        }
        else
        {
            p0State = Vp8BoolEncoderGpu.Load(st, StP0);
            tpState = Vp8BoolEncoderGpu.Load(st, StTp);
        }

        // Mode probs read once into registers.
        byte kfYProb0 = constsExtended[56];
        byte kfYProb1 = constsExtended[57];
        byte kfYProb2 = constsExtended[58];
        byte kfUvProb0 = constsExtended[59];

        // The planes' levels are in ONE buffer so that the block coder below has one call site (inlined once) and reads them in
        // place. Calling it per block type (Y2, 16 x Y, 4 x U, 4 x V) inlined it 25 times: a 181k-line WGSL function whose module
        // step ran Chrome's GPU process past 6 GB. Copying each block from its plane's buffer into a private short[16] gave wrong
        // tokens on an RX 590's OpenCL (CPU, CUDA, WebGPU and Wasm were right).

        int mbCount = mbCols * mbRows;
        int mbIdx = st[StNextMb];
        int mbEnd = mbIdx + mbsPerLaunch;
        if (mbEnd > mbCount) mbEnd = mbCount;
        bool go = mbIdx < mbEnd;
        while (go)
        {
            int mbRow = mbIdx / mbCols;
            int mbCol = mbIdx - mbRow * mbCols;
            if (mbCol == 0)
            {
                // Left non-zero contexts (9 cells: Y rows 0..3, U rows 0..1, V rows 0..1, Y2) reset per row.
                for (int c = 0; c < 9; c++) st[StLeft + c] = 0;
            }

            long aboveBase = (long)mbCol * 9;

            // 1. Encode Y mode = DcPred (path: bit 1, bit 0, bit 0).
            Vp8BoolEncoderGpu.EncodeBool(ref p0State, partition0Out, 1, kfYProb0);
            Vp8BoolEncoderGpu.EncodeBool(ref p0State, partition0Out, 0, kfYProb1);
            Vp8BoolEncoderGpu.EncodeBool(ref p0State, partition0Out, 0, kfYProb2);

            // 2. Encode UV mode = DcPred (single bit 0).
            Vp8BoolEncoderGpu.EncodeBool(ref p0State, partition0Out, 0, kfUvProb0);

            // 3. The 25 coefficient blocks in bitstream order: Y2 (type 1, first coefficient 0), the 16 Y blocks in
            //    raster order (type 0, first coefficient 1), the 4 U blocks, the 4 V blocks (type 2, first coefficient 0).
            //    Context cells: above 0..3 = Y columns, 4..5 = U columns, 6..7 = V columns, 8 = Y2; left the same by rows.
            for (int b = 0; b < 25; b++)
            {
                int aboveIdx, leftIdx, firstCoef, probType;
                long src;
                if (b == 0)
                {
                    aboveIdx = 8; leftIdx = 8; firstCoef = 0; probType = 1;
                    src = y2At + (long)mbIdx * 16;
                }
                else if (b < 17)
                {
                    int k = b - 1;
                    aboveIdx = k & 3; leftIdx = k >> 2; firstCoef = 1; probType = 0;
                    src = y4At + (long)mbIdx * 256 + k * 16;
                }
                else if (b < 21)
                {
                    int k = b - 17;
                    aboveIdx = 4 + (k & 1); leftIdx = 4 + (k >> 1); firstCoef = 0; probType = 2;
                    src = uAt + (long)mbIdx * 64 + k * 16;
                }
                else
                {
                    int k = b - 21;
                    aboveIdx = 6 + (k & 1); leftIdx = 6 + (k >> 1); firstCoef = 0; probType = 2;
                    src = vAt + (long)mbIdx * 64 + k * 16;
                }

                int ctx = aboveCtx[aboveBase + aboveIdx] + st[StLeft + leftIdx];
                int eob = Vp8CoefBlockEncoderGpu.Encode(
                    ref tpState, tokenP0Out, coefProbsByType.SubView((long)probType * probsPerType, probsPerType),
                    constsExtended, ctx, firstCoef, levels.SubView(src, 16));
                int hasCoef = eob > 0 ? 1 : 0;
                aboveCtx[aboveBase + aboveIdx] = (byte)hasCoef;
                st[StLeft + leftIdx] = hasCoef;
            }

            mbIdx++;
            go = mbIdx < mbEnd;
        }

        if (mbIdx >= mbCount)
        {
            Vp8BoolEncoderGpu.Stop(ref p0State, partition0Out);
            Vp8BoolEncoderGpu.Stop(ref tpState, tokenP0Out);
            outLens[0] = p0State.OutLen;
            outLens[1] = tpState.OutLen;
            st[StDone] = 1;
        }

        st[StNextMb] = mbIdx;
        Vp8BoolEncoderGpu.Save(st, StP0, ref p0State);
        Vp8BoolEncoderGpu.Save(st, StTp, ref tpState);
    }

    /// <summary>Release kernel resources.</summary>
    public void Dispose() => _state.Dispose();
}
