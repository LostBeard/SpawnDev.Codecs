// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8LEncodeStream decisions on the device (BSD, see NOTICE.md: src/enc/vp8l_enc.c EncoderAnalyze,
// EncodeStreamHook, AllocateTransformBuffer, ApplyPredictFilter's bits, GetHistoBits / GetTransformBits). The host knows
// only the config (size, method, quality, near_lossless, exact) and from it the most crunch configs libwebp can try, in
// its order (config SLOTS); these kernels decide from the picture which slots libwebp runs and what each does, and write
// it as job records and gates the stage kernels read (a 0-sized job or a 0 gate: the step does not run), so nothing is
// read back.
//
// The picture plan (ints): the palette's raw count, use, size; histo / transform bits; the LZ77 sub-config count; then
// (written by the analysis) the chosen entropy mode and red_and_blue_always_zero. The stream state: libwebp's
// argb_content, its transform memory size (2 ints) and current_width, carried from slot to slot.

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>VP8LEncodeStream's analysis and crunch-config decisions as device kernels.</summary>
internal static class Vp8lStreamPlanGpu
{
    public const int Direct = 0, Spatial = 1, SubGreen = 2, SpatialSubGreen = 3, Palette = 4, PaletteAndSpatial = 5;

    /// <summary>The picture plan.</summary>
    public const int PictureInts = 16, PPalCount = 0, PUsePalette = 1, PPaletteSize = 2, PHistoBits = 3, PTransformBits = 4,
        PNLz77s = 5;

    /// <summary>The stream state (libwebp's encoder fields carried across crunch configs).</summary>
    public const int StateInts = 4;
    private const int SContent = 0, SMemLo = 1, SMemHi = 2, SCurW = 3;
    private const int ContentNone = 0, ContentArgb = 1, ContentNearLossless = 2, ContentPalette = 3;

    /// <summary>A slot's decisions (gates: 1 = the step runs).</summary>
    public const int SlotInts = 16, SActive = 0, SUsePalette = 1, SUseSubGreen = 2, SUsePredict = 3, SUseCross = 4,
        SApplyNearLossless = 5, SCopyInput = 6, SZeng = 7, SBox = 8;

    /// <summary>A slot's job records in one buffer (Vp8lJob.Ints each): the main image, its cache-size job, the predictor,
    /// cross color, subtract green, the palette header.</summary>
    public const int JobMain = 0, JobCache = Vp8lJob.Ints, JobPred = 2 * Vp8lJob.Ints, JobCross = 3 * Vp8lJob.Ints,
        JobSubGreen = 4 * Vp8lJob.Ints, JobPalette = 5 * Vp8lJob.Ints, JobsInts = 6 * Vp8lJob.Ints;

    /// <summary>Slot kinds: a fixed entropy mode (only with a palette when it is a palette mode), the analysis's choice,
    /// the low-effort choice, method 5's second slot (palette + spatial when the analysis chose palette).</summary>
    public const int KindFixed = 0, KindAnalyzed = 1, KindLowEffort = 2, KindM5Second = 3;

    private const int MaxTransformBits = 9, MinTransformBits = 2, MaxPredictorImageSize = 1 << 14, MaxColorCacheBits = 10;

    /// <summary>
    /// EncoderAnalyze's picture-level decisions after GetColorPalette (one thread): palette use / size, histo and transform
    /// bits, the LZ77 sub-config count (box when the palette has at most 16 colors, not at low effort), and the analysis
    /// job (the transform bits for AnalyzeEntropy's choice).
    /// </summary>
    public static void AnalysisPlanKernel(Index1D _, ArrayView<int> pal, int width, int height, int method, ArrayView<int> picture,
        ArrayView<int> analyzeJob)
    {
        int count = pal[Vp8lPaletteGpu.PCount];
        bool usePalette = count <= Vp8lPaletteGpu.MaxPaletteSize;
        int paletteSize = usePalette ? count : 0;
        int histoBits = Vp8lAnalyzeGpu.HistoBits(method, usePalette, width, height);
        int transformBits = Vp8lAnalyzeGpu.TransformBits(method, histoBits);
        picture[PPalCount] = count;
        picture[PUsePalette] = usePalette ? 1 : 0;
        picture[PPaletteSize] = paletteSize;
        picture[PHistoBits] = histoBits;
        picture[PTransformBits] = transformBits;
        picture[PNLz77s] = (method != 0) & (paletteSize > 0) & (paletteSize <= 16) ? 2 : 1;
        analyzeJob[Vp8lJob.W] = width;
        analyzeJob[Vp8lJob.H] = height;
        analyzeJob[Vp8lJob.Bits] = transformBits;
    }

    private static long GetMem(ArrayView<int> st) => (long)(((ulong)(uint)st[SMemHi] << 32) | (uint)st[SMemLo]);

    private static void SetMem(ArrayView<int> st, long v)
    {
        st[SMemLo] = (int)(uint)(ulong)v;
        st[SMemHi] = (int)(uint)((ulong)v >> 32);
    }

    /// <summary>AllocateTransformBuffer's bookkeeping: argb_content resets when the buffer grows; current_width.</summary>
    private static void AllocateTransformBuffer(ArrayView<int> st, int w, int h, bool usePredict, bool useCross)
    {
        long imageSize = (long)w * h;
        long argbScratchSize = usePredict ? (w + 1) * 2 + (w * 2 + 3) / 4 : 0;
        long transformDataSize = (usePredict | useCross)
            ? (long)Vp8lStoreGpu.SubSampleSize(w, MinTransformBits) * Vp8lStoreGpu.SubSampleSize(h, MinTransformBits) : 0;
        const long maxAlignmentInWords = (31 + 3) / 4;
        long memSize = imageSize + maxAlignmentInWords + argbScratchSize + maxAlignmentInWords + transformDataSize;
        long current = GetMem(st);
        if ((current == 0) | (memSize > current))
        {
            SetMem(st, memSize);
            st[SContent] = ContentNone;
        }
        st[SCurW] = w;
    }

    private static void ClearJob(ArrayView<int> job)
    {
        for (int k = 0; k < Vp8lJob.Ints; k++) job[k] = 0;
    }

    /// <summary>
    /// Turns a planned slot off (one thread) unless (gate[0] &amp; mask) != 0: the inactive slot's state (SlotPlanKernel's
    /// early return: the slot zeroed, every job 0 x 0), so the stream's launches find nothing to do. ALPH's filter trials
    /// that libwebp does not run (FAST's map has one bit: none alone, or the chosen filter alone).
    /// </summary>
    public static void GateSlotKernel(Index1D _, ArrayView<int> gate, int mask, ArrayView<int> slot, ArrayView<int> jobs)
    {
        if ((gate[0] & mask) != 0) return;
        for (int k = 0; k < SlotInts; k++) slot[k] = 0;
        ClearJob(jobs.SubView(JobMain, Vp8lJob.Ints));
        ClearJob(jobs.SubView(JobCache, Vp8lJob.Ints));
        ClearJob(jobs.SubView(JobPred, Vp8lJob.Ints));
        ClearJob(jobs.SubView(JobCross, Vp8lJob.Ints));
        ClearJob(jobs.SubView(JobSubGreen, Vp8lJob.Ints));
        ClearJob(jobs.SubView(JobPalette, Vp8lJob.Ints));
    }

    /// <summary>
    /// One crunch config slot of EncodeStreamHook (one thread, slots in libwebp's order): whether libwebp runs it, its
    /// transforms, libwebp's argb_content / near-lossless / input-copy decisions, and the jobs: the main image (EncodeImage
    /// Internal: current width, cache bits, histo bits), its cache-size job (no cache at quality &lt;= 25), the predictor
    /// (ApplyPredictFilter's bits, near-lossless quantization, subtract-green flag), cross color, subtract green and the
    /// palette header. An inactive slot changes nothing and every job is 0 x 0. res: AnalyzeEntropy's choice and
    /// red_and_blue_always_zero (unused at low effort).
    /// </summary>
    public static void SlotPlanKernel(Index1D _, ArrayView<int> picture, ArrayView<int> res, int kind, int fixedIdx, int sorting,
        int method, int quality, int nearLossless, int width, int height, ArrayView<int> st, ArrayView<int> slot, ArrayView<int> jobs)
    {
        var mainJob = jobs.SubView(JobMain, Vp8lJob.Ints);
        var cacheJob = jobs.SubView(JobCache, Vp8lJob.Ints);
        var predJob = jobs.SubView(JobPred, Vp8lJob.Ints);
        var crossJob = jobs.SubView(JobCross, Vp8lJob.Ints);
        var sgJob = jobs.SubView(JobSubGreen, Vp8lJob.Ints);
        var palJob = jobs.SubView(JobPalette, Vp8lJob.Ints);
        bool lowEffort = method == 0;
        bool paletteAvail = picture[PUsePalette] != 0;
        int paletteSize = picture[PPaletteSize];
        int minEntropyIx = lowEffort ? 0 : res[0];
        bool redAndBlueAlwaysZero = !lowEffort && res[1] != 0;
        int entropyIdx;
        bool active;
        if (kind == KindLowEffort)
        {
            entropyIdx = paletteAvail ? Palette : SpatialSubGreen;
            active = true;
        }
        else if (kind == KindAnalyzed)
        {
            entropyIdx = minEntropyIx;
            active = true;
        }
        else if (kind == KindM5Second)
        {
            entropyIdx = PaletteAndSpatial;
            active = minEntropyIx == Palette;
        }
        else
        {
            entropyIdx = fixedIdx;
            active = ((fixedIdx != Palette) & (fixedIdx != PaletteAndSpatial)) | paletteAvail;
        }
        for (int k = 0; k < SlotInts; k++) slot[k] = 0;
        ClearJob(mainJob);
        ClearJob(cacheJob);
        ClearJob(predJob);
        ClearJob(crossJob);
        ClearJob(sgJob);
        ClearJob(palJob);
        if (!active) return;
        bool usePalette = (entropyIdx == Palette) | (entropyIdx == PaletteAndSpatial);
        bool useSubtractGreen = (entropyIdx == SubGreen) | (entropyIdx == SpatialSubGreen);
        bool usePredict = (entropyIdx == Spatial) | (entropyIdx == SpatialSubGreen) | (entropyIdx == PaletteAndSpatial);
        bool useCross = !(lowEffort | usePalette) & !redAndBlueAlwaysZero & usePredict;
        int cacheBits = 0;
        bool applyNearLossless = false, copyInput = false;
        // near-lossless preprocessing
        bool useNearLossless = (nearLossless < 100) & !usePalette & !usePredict;
        if (useNearLossless)
        {
            AllocateTransformBuffer(st, width, height, usePredict, useCross);
            if (st[SContent] != ContentNearLossless) applyNearLossless = true;
            st[SContent] = ContentNearLossless;
        }
        else st[SContent] = ContentNone;
        if (usePalette)
        {
            int xbits = Vp8lPaletteGpu.XBits(paletteSize);
            AllocateTransformBuffer(st, Vp8lStoreGpu.SubSampleSize(width, xbits), height, usePredict, useCross);
            st[SContent] = ContentPalette;
            if (paletteSize < (1 << MaxColorCacheBits)) cacheBits = Vp8lStoreGpu.BitsLog2Floor((uint)paletteSize) + 1;
        }
        if ((st[SContent] != ContentNearLossless) & (st[SContent] != ContentPalette))
        {
            // MakeInputImageCopy
            AllocateTransformBuffer(st, width, height, usePredict, useCross);
            if (st[SContent] != ContentArgb)
            {
                copyInput = true;
                st[SContent] = ContentArgb;
            }
        }
        int cw = st[SCurW];
        slot[SActive] = 1;
        slot[SUsePalette] = usePalette ? 1 : 0;
        slot[SUseSubGreen] = useSubtractGreen ? 1 : 0;
        slot[SUsePredict] = usePredict ? 1 : 0;
        slot[SUseCross] = useCross ? 1 : 0;
        slot[SApplyNearLossless] = applyNearLossless ? 1 : 0;
        slot[SCopyInput] = copyInput ? 1 : 0;
        slot[SZeng] = (usePalette & (sorting == Vp8lPaletteGpu.ModifiedZeng)) ? 1 : 0;
        slot[SBox] = picture[PNLz77s] == 2 ? 1 : 0;
        // EncodeImageInternal's job: current width, cache bits (MAX_COLOR_CACHE_BITS when none), histo bits
        int cacheBitsInit = cacheBits == 0 ? MaxColorCacheBits : cacheBits;
        mainJob[Vp8lJob.W] = cw;
        mainJob[Vp8lJob.H] = height;
        mainJob[Vp8lJob.CacheBits] = cacheBitsInit;
        mainJob[Vp8lJob.HistoBits] = picture[PHistoBits];
        cacheJob[Vp8lJob.W] = cw;
        cacheJob[Vp8lJob.H] = height;
        cacheJob[Vp8lJob.CacheBits] = quality <= 25 ? 0 : cacheBitsInit;
        if (usePredict)
        {
            // ApplyPredictFilter
            int nearLosslessStrength = usePalette ? 100 : nearLossless;
            int maxBits = Vp8lAnalyzeGpu.ClampBits(cw, height, picture[PTransformBits], MinTransformBits, MaxTransformBits, MaxPredictorImageSize);
            int minBits = Vp8lAnalyzeGpu.ClampBits(cw, height, maxBits - 2 * (method > 4 ? method - 4 : 0), MinTransformBits, MaxTransformBits,
                MaxPredictorImageSize);
            predJob[Vp8lJob.W] = cw;
            predJob[Vp8lJob.H] = height;
            predJob[Vp8lJob.Bits] = maxBits;
            predJob[Vp8lJob.MinBits] = minBits;
            predJob[Vp8lJob.MaxQuant] = 1 << (5 - nearLosslessStrength / 20);
            predJob[Vp8lJob.Flags] = useSubtractGreen ? Vp8lJob.FlagSubGreen : 0;
        }
        if (useCross)
        {
            crossJob[Vp8lJob.W] = cw;
            crossJob[Vp8lJob.H] = height;
            crossJob[Vp8lJob.Bits] = picture[PTransformBits];
        }
        if (useSubtractGreen)
        {
            sgJob[Vp8lJob.W] = cw;
            sgJob[Vp8lJob.H] = height;
        }
        if (usePalette)
        {
            palJob[Vp8lJob.W] = 1;
            palJob[Vp8lJob.H] = 1;
        }
    }

    /// <summary>dst[i] = src[i] for i &lt; n when gate[at] is set (one thread an element): MakeInputImageCopy, a gated job copy.</summary>
    public static void GatedCopyKernel(Index1D i, ArrayView<int> src, ArrayView<int> dst, ArrayView<int> gate, int at, int n)
    {
        if ((gate[at] == 0) | (i >= n)) return;
        dst[i] = src[i];
    }
}
