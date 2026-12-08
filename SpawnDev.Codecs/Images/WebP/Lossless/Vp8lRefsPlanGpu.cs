// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's GetBackwardReferences decisions on the device (BSD, see NOTICE.md: src/enc/backward_references_enc.c
// GetBackwardReferences): which LZ77 type gives the cheapest refs with and without the color cache, the cache bits,
// whether TraceBackwards runs (and on which hash chain) and wins, and the final break. The host launches libwebp's whole
// sequence (its LZ77 types are static per sub-config); these kernels keep libwebp's comparisons (strict <, its order) and
// turn its swaps / clones into copies under a flag, so nothing is read back.
//
// The plan buffer (ints): best cost [2] (longs: 4 ints), best type [2], cache bits best, the copy flag, the trace gate,
// the trace's chain choice, the skip (libwebp's break), the trace's cache bits.

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>GetBackwardReferences' decisions as device kernels.</summary>
internal static class Vp8lRefsPlanGpu
{
    public const int PlanInts = 16;
    private const int PBest = 0, PType = 4, PCacheBest = 6, PCopy = 7, PTrace = 8, PUseBox = 9, PSkip = 10, PTraceBits = 11;
    public const int LZ77Standard = 1, LZ77Rle = 2, LZ77Box = 4;

    private static long GetBest(ArrayView<int> p, int i) => (long)(((ulong)(uint)p[PBest + 2 * i + 1] << 32) | (uint)p[PBest + 2 * i]);

    private static void SetBest(ArrayView<int> p, int i, long v)
    {
        p[PBest + 2 * i] = (int)(uint)(ulong)v;
        p[PBest + 2 * i + 1] = (int)(uint)((ulong)v >> 32);
    }

    /// <summary>The start (one thread): both best costs WEBP_UINT64_MAX (as signed: compared unsigned), no type, cache bits 0.</summary>
    public static void StartKernel(Index1D _, ArrayView<int> plan)
    {
        SetBest(plan, 0, -1);
        SetBest(plan, 1, -1);
        plan[PType] = 0;
        plan[PType + 1] = 0;
        plan[PCacheBest] = 0;
        plan[PCopy] = 0;
        plan[PSkip] = 0;
    }

    /// <summary>The histogram's palette code bits from a device value (bits[0]; one thread).</summary>
    public static void SetHistoBitsKernel(Index1D _, ArrayView<int> hist, ArrayView<int> bits) =>
        hist[Vp8lEntropyGpu.HPaletteCodeBits] = bits[0];

    /// <summary>
    /// The decision after an estimate for slot i (1: without cache, 0: with; one thread): if est &lt; best[i] (unsigned),
    /// best[i] = est, type[i] = lz77Type and (i == 0) cache bits best = bits[0]; the copy flag says whether refs_tmp
    /// replaces refs[i].
    /// </summary>
    public static void DecideKernel(Index1D _, ArrayView<int> plan, ArrayView<long> est, int i, int lz77Type, ArrayView<int> bits)
    {
        ulong cost = (ulong)est[0];
        bool better = cost < (ulong)GetBest(plan, i);
        plan[PCopy] = better ? 1 : 0;
        if (!better) return;
        SetBest(plan, i, (long)cost);
        plan[PType + i] = lz77Type;
        if (i == 0) plan[PCacheBest] = bits[0];
    }

    /// <summary>dst = src (a reference list, its count included) where the plan's copy flag is set (one thread an int).</summary>
    public static void CopyIfKernel(Index1D i, ArrayView<int> plan, ArrayView<int> src, ArrayView<int> dst)
    {
        if (plan[PCopy] == 0) return;
        if (i >= Vp8lBackwardRefsGpu.RefsHeader + Vp8lBackwardRefsGpu.RefInts * src[0]) return;
        dst[i] = src[i];
    }

    /// <summary>
    /// The trace plan for slot i (one thread): libwebp traces when the slot's type is standard or box and quality is at
    /// least 25, and not when the break skipped slot 0. The trace job gets the size (0 x 0 when off) and the cache bits
    /// (0 for slot 1, the best ones for slot 0); the locality job the width (0 when skipped).
    /// </summary>
    public static void TracePlanKernel(Index1D _, ArrayView<int> plan, int i, int quality, ArrayView<int> imageJob,
        ArrayView<int> traceJob, ArrayView<int> localityJob)
    {
        int width = imageJob[Vp8lJob.W], height = imageJob[Vp8lJob.H];
        int type = plan[PType + i];
        bool skipped = (i == 0) & (plan[PSkip] != 0);
        bool trace = ((type == LZ77Standard) | (type == LZ77Box)) & (quality >= 25) & !skipped;
        plan[PTrace] = trace ? 1 : 0;
        plan[PUseBox] = type == LZ77Box ? 1 : 0;
        int cacheBits = i == 1 ? 0 : plan[PCacheBest];
        plan[PTraceBits] = cacheBits;
        traceJob[Vp8lJob.W] = trace ? width : 0;
        traceJob[Vp8lJob.H] = trace ? height : 0;
        traceJob[Vp8lJob.CacheBits] = cacheBits;
        localityJob[Vp8lJob.W] = skipped ? 0 : width;
        localityJob[Vp8lJob.H] = skipped ? 0 : height;
    }

    /// <summary>The trace's hash chain (one thread an entry): the box chain when slot's type is box, else the standard one.</summary>
    public static void TraceChainKernel(Index1D i, ArrayView<int> plan, ArrayView<int> chain, ArrayView<int> boxChain, ArrayView<int> dst,
        int n)
    {
        if (i >= n) return;
        dst[i] = plan[PUseBox] != 0 ? boxChain[i] : chain[i];
    }

    /// <summary>The traced refs' decision for slot i (one thread): copy when the trace ran and est &lt; best[i].</summary>
    public static void TraceDecideKernel(Index1D _, ArrayView<int> plan, ArrayView<long> est, int i)
    {
        plan[PCopy] = ((plan[PTrace] != 0) & ((ulong)est[0] < (ulong)GetBest(plan, i))) ? 1 : 0;
    }

    /// <summary>
    /// libwebp's break after slot 1 (one thread): when both slots chose the same type and the cache bits are 0, refs[0]
    /// becomes refs[1] (the copy flag) and slot 0's trace and locality are skipped.
    /// </summary>
    public static void BreakKernel(Index1D _, ArrayView<int> plan)
    {
        bool skip = (plan[PType] == plan[PType + 1]) & (plan[PCacheBest] == 0);
        plan[PSkip] = skip ? 1 : 0;
        plan[PCopy] = skip ? 1 : 0;
    }

    /// <summary>
    /// EncodeImageInternal's trial job (one thread): the image's size and histogram bits (also as Bits, for the histogram
    /// image's VP8LOptimizeSampling); the cache bits: the chosen ones for trial 0, none for trial 1 (the no-cache refs).
    /// </summary>
    public static void TrialJobKernel(Index1D _, ArrayView<int> plan, ArrayView<int> imageJob, int iCache, ArrayView<int> dst)
    {
        dst[Vp8lJob.W] = imageJob[Vp8lJob.W];
        dst[Vp8lJob.H] = imageJob[Vp8lJob.H];
        dst[Vp8lJob.HistoBits] = imageJob[Vp8lJob.HistoBits];
        dst[Vp8lJob.Bits] = imageJob[Vp8lJob.HistoBits];
        dst[Vp8lJob.CacheBits] = iCache == 0 ? plan[PCacheBest] : 0;
    }

    /// <summary>The chosen cache bits into out[0] (one thread).</summary>
    public static void CacheBitsKernel(Index1D _, ArrayView<int> plan, ArrayView<int> outv) => outv[0] = plan[PCacheBest];
}
