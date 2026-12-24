// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The GIF encode kernels. Every stage that touches pixels or the bitstream runs on the accelerator; the host
// allocates, dispatches in order, and reads back one length (and, for Floyd-Steinberg / the exact-or-quantize
// decision, a few ints). Nothing here depends on thread scheduling: every result is deterministic.
//
//   Palette
//     1. ExactPaletteBuilder (shared with BMP)   hash set of the opaque colours of ALL frames: when there are at most
//                                                maxColors (minus one reserved transparent index) the palette is
//                                                EXACT (sorted ascending by 0xRRGGBB) and shared by every frame.
//     2. else, per frame: exact again, or QUANTIZED:
//        ColorQuantizerGpu (shared with PNG, BMP)  the palette with the least squared error that k-means finds, and how
//                                                strong ordered dithering must be for it.
//        QuantPaletteKernel (1 thread per entry) copies it to the frame's slot.
//   Pixels
//     A batch codes slots: a frame's rectangle, with the colours of all its pixels or with the unchanged ones transparent. A frame of an exact palette
//     may have both, and the shorter one goes into the file.
//     CutKernel (1 thread per pixel)             a slot's pixels out of the frame, when frames are not whole
//     3. MapKernel (1 thread per pixel)          nearest palette entry by squared RGB distance (lowest index wins a
//                                                tie), binary search for exact palettes, optional ordered dither
//                                                (8x8 Bayer, as strong as the palette's colours are apart). A pixel
//                                                with alpha < threshold gets the transparent index.
//        FsWaveKernel (1 thread per row)         Floyd-Steinberg, run in anti-diagonal waves (t = x + 2y) so that the
//                                                result equals the sequential algorithm: the error of a pixel is
//                                                pulled from its left, upper-left, upper and upper-right neighbours
//                                                with weights 7/3/5/1 (sum + 8) >> 4.
//                                                Both put a row where it is in the file: interlaced ones come in four passes.
//   Bitstream
//     4. LzwInitKernel / LzwStepKernel           LZW over SegmentPixels pixels: a clear code ends every segment (the
//        (1 thread per segment, resumable)       last one ends with the end code), so segments are independent and the
//                                                bit streams just concatenate. The dictionary is an open-addressing hash
//                                                table in per-thread scratch (cleared by the host before the first step);
//                                                one launch encodes LzwChunk pixels of every segment and keeps the
//                                                dictionary / bit writer state in device memory for the next one.
//     5. SegOffsetsKernel / FrameOffsetsKernel   prefix sums of the segment bit lengths (at most 4096 segments per
//                                                frame) and of the frame lengths (at most 64 slots per batch); a frame's shorter slot.
//     6. GatherKernel (1 thread per 64 bytes)    OR every segment's bits into its frame payload at its bit offset.
//
// No launch does serial work that grows with the input (a long launch stalls the desktop compositor and trips the OS
// GPU watchdog): every one-thread loop above is bounded by a constant, the serial stages are resumable chains of
// launches whose count the host knows in advance.
//     7. WritePrefixKernel / CopyFramedKernel    graphic control extension, image descriptor, local table, minimum code
//                                                size, then the payload cut into 255 byte sub-blocks, straight into the
//                                                caller's output view. HeaderKernel / TrailerKernel write the rest.
//
// Loop conditions and branch conditions with several terms are bool locals built with non-short-circuit & / |
// (a compound `while (a && b)` hung the WebGPU device).

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Gif;

/// <summary>Slots of the encoder's global state block.</summary>
internal static class GifEncGlobal
{
    public const int Size = 16;
    /// <summary>1 when every opaque colour of the whole animation fits the palette (one exact palette for all frames).</summary>
    public const int Exact = 0;
    /// <summary>Entries of the global exact palette.</summary>
    public const int Count = 1;
    /// <summary>1 when any pixel of any frame is transparent: then every frame carries the same transparent index.</summary>
    public const int AnimHasTrans = 2;
    /// <summary>1 when all frames use the palette of frame 0, written once as the global colour table.</summary>
    public const int SinglePalette = 3;
    /// <summary>Bytes of the file header (screen descriptor, global table, loop extension).</summary>
    public const int HeaderLen = 4;
    /// <summary>Output offset where the next frame goes.</summary>
    public const int Running = 5;
    /// <summary>Total file length once the trailer is written.</summary>
    public const int TotalLen = 6;
    /// <summary>1 when frames get a graphic control extension.</summary>
    public const int GceMode = 7;
    /// <summary>1 when the NETSCAPE loop extension is written.</summary>
    public const int LoopExt = 8;
}

/// <summary>Slots of one frame's entry in the frame info block.</summary>
internal static class GifEncFrame
{
    public const int Stride = 13;
    public const int PalCount = 0;
    public const int Trans = 1;
    /// <summary>1: the palette has every colour of the frame's rectangle; 2: every colour that has changed; 0: neither, it is quantized.</summary>
    public const int Exact = 2;
    public const int TableSize = 3;
    public const int Mcs = 4;
    public const int PayloadBytes = 5;
    public const int OutOffset = 6;
    public const int PrefixLen = 7;
    public const int FramedLen = 8;
    public const int HasGce = 9;
    public const int Local = 10;
    public const int Disposal = 11;
    /// <summary>Ordered dithering, in sixteenths of a level up and down.</summary>
    public const int Strength = 12;
}

/// <summary>Slots of the encoder's parameter block (uploaded once per call).</summary>
internal static class GifEncParam
{
    public const int Size = 16;
    public const int Frames = 0;
    public const int Width = 1;
    public const int Height = 2;
    public const int MaxColors = 3;
    public const int AlphaThreshold = 4;
    public const int Dither = 5;
    public const int LoopCount = 6;
    /// <summary>1: frames have unchanged pixels, which a transparent index would serve.</summary>
    public const int WantTrans = 7;
    public const int Interlaced = 8;
}

/// <summary>What the host says of a frame (uploaded once per call).</summary>
internal static class GifEncMeta
{
    public const int Stride = 8;
    /// <summary>In hundredths of a second.</summary>
    public const int Delay = 0;
    /// <summary>As the file has it; -1: <see cref="GifEncoderKernels"/> chooses.</summary>
    public const int Disposal = 1;
    public const int X = 2;
    public const int Y = 3;
    public const int Width = 4;
    public const int Height = 5;
}

/// <summary>A batch: some values for all of its slots, then each slot's.</summary>
internal static class GifEncSlot
{
    /// <summary>LZW segments that a slot has room for.</summary>
    public const int Segments = 0;
    /// <summary>Pixels that a slot has room for.</summary>
    public const int Pixels = 1;
    /// <summary>Alpha from which on a pixel of the batch is opaque.</summary>
    public const int Threshold = 2;
    public const int First = 8;
    public const int Stride = 8;
    // of a slot, from First + slot * Stride on
    public const int Frame = 0;
    /// <summary>The pixels of its rectangle.</summary>
    public const int Area = 1;
    /// <summary>1: the unchanged pixels are transparent.</summary>
    public const int Blank = 2;
    /// <summary>Bytes of its LZW data.</summary>
    public const int Bytes = 3;
    /// <summary>1: it is in the file.</summary>
    public const int Taken = 4;
}

/// <summary>Loads and launches the GIF encode kernels.</summary>
internal sealed class GifEncoderKernels : IDisposable
{
    /// <summary>Pixels per LZW segment (independent bit streams).</summary>
    public const int SegmentPixels = 1 << 15;
    /// <summary>Slots of the per-thread LZW hash table (the dictionary holds at most 4096 entries: load factor 0.5).</summary>
    public const int HashSlots = 8192;
    /// <summary>
    /// Pixels of every segment one LZW launch encodes: a pixel is a hash probe chain of dependent loads (about 0.7 us on
    /// one desktop GPU thread), plus at most two dictionary resets of HashSlots stores per chunk: 4096 was a 17.8 ms launch
    /// on CUDA (Nsight), 1024 is ~4 ms.
    /// </summary>
    public const int LzwChunk = 1024;
    /// <summary>Ints of resumable state per LZW thread.</summary>
    public const int LzwStateInts = 8;
    /// <summary>Segment bytes one gather thread ORs into the payload.</summary>
    public const int GatherBytes = 64;

    // LZW state fields (relative to thread * LzwStateInts)
    private const int LeK = 0, LePrefix = 1, LeNext = 2, LeWidth = 3, LePos = 4, LeAcc = 5, LeBits = 6, LeDone = 7;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _prepGlobal = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _framePalette = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _quantPalette = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _layout = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int, int> _cut = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _map = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _fsWave = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _lzwInit = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _lzwStep = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _segOffsets = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _frameOffsets = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _gather = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _writePrefix = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _copyFramed = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _header = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>> _trailer = null!;

    private readonly Accelerator _accelerator;
    // The kernels above load lazily (EnsureKernelsAsync, awaited loads): the constructor compiles nothing.
    private Task? _kernelsLoad;

    public GifEncoderKernels(Accelerator a)
    {
        ArgumentNullException.ThrowIfNull(a);
        _accelerator = a;
    }

    /// <summary>Load the kernels once (awaited loads: each compile yields to the browser's event loop first).</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _prepGlobal = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(PrepGlobalKernel),
            async () => _framePalette = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(FramePaletteKernel),
            async () => _quantPalette = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(QuantPaletteKernel),
            async () => _layout = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(LayoutKernel),
            async () => _cut = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(CutKernel),
            async () => _map = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(MapKernel),
            async () => _fsWave = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(FsWaveKernel),
            async () => _lzwInit = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(LzwInitKernel),
            async () => _lzwStep = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(LzwStepKernel),
            async () => _segOffsets = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(SegOffsetsKernel),
            async () => _frameOffsets = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(FrameOffsetsKernel),
            async () => _gather = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(GatherKernel),
            async () => _writePrefix = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(WritePrefixKernel),
            async () => _copyFramed = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(CopyFramedKernel),
            async () => _header = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(HeaderKernel),
            async () => _trailer = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>>(TrailerKernel));
    }

    // ------------------------------------------------------------------
    // launchers
    // ------------------------------------------------------------------

    /// <summary>Publish the global exact-palette verdict and, when exact, give every frame the shared palette.</summary>
    public void PrepGlobal(ArrayView<int> builderState, ArrayView<int> builderPalette, ArrayView<int> gstate,
        ArrayView<int> fpal, ArrayView<int> finfo, ArrayView<int> prm, int frames)
        => _prepGlobal(frames, builderState, builderPalette, gstate, fpal, finfo, prm);

    /// <summary>
    /// Gives frame <paramref name="frame"/> the builder's palette if that is exact and the frame has none yet, with <paramref name="kind"/> (see <see cref="GifEncFrame.Exact"/>).
    /// A transparent index: 0 none, 1 if there is room among <paramref name="maxColours"/>, 2 yes.
    /// </summary>
    public void FramePalette(ArrayView<int> builderState, ArrayView<int> builderPalette, ArrayView<int> fpal, ArrayView<int> finfo, int frame, int kind, int trans, int maxColours)
        => _framePalette(1, builderState, builderPalette, fpal, finfo, frame, kind, trans, maxColours);

    /// <summary>
    /// Gives frame <paramref name="frame"/> the palette in <paramref name="result"/> (<see cref="ColorQuantizerGpu.Result"/>) and the strength of ordered dithering that
    /// fits it.
    /// </summary>
    public void QuantPalette(ArrayView<int> result, ArrayView<int> fpal, ArrayView<int> finfo, int frame, int strength, bool trans)
        => _quantPalette(256, result, fpal, finfo, frame, strength, trans ? 1 : 0);

    /// <summary>Per-frame table size, minimum code size, prefix length, header length, running offset.</summary>
    public void Layout(ArrayView<int> gstate, ArrayView<int> finfo, ArrayView<int> prm, ArrayView<int> meta, int frames)
        => _layout(frames, gstate, finfo, prm, meta);

    /// <summary>
    /// Copies <paramref name="threads"/> pixels of slots into <paramref name="cut"/>, opaque ones with alpha 255, transparent ones, and unchanged ones if the slot leaves
    /// them out, as zeros. <paramref name="rgba"/> begins with picture <paramref name="firstFrame"/>, <paramref name="cut"/> with slot <paramref name="firstSlot"/>.
    /// </summary>
    public void Cut(ArrayView<byte> rgba, ArrayView<byte> cut, ArrayView<int> meta, ArrayView<int> slots, int threads, int width, int pixels, int threshold, int firstFrame, int firstSlot)
        => _cut(threads, rgba, cut, meta, slots, width, pixels, threshold, firstFrame, firstSlot);

    public void Map(ArrayView<byte> pixels, ArrayView<byte> idx, ArrayView<int> fpal, ArrayView<int> finfo, ArrayView<int> prm, ArrayView<int> meta, ArrayView<int> slots, int threads)
        => _map(threads, pixels, idx, fpal, finfo, prm, meta, slots);

    /// <summary>One anti-diagonal of a slot, whose pixels and indices the first two views are.</summary>
    public void FsWave(ArrayView<byte> pixels, ArrayView<byte> idx, ArrayView<int> err, ArrayView<int> fpal, ArrayView<int> finfo, ArrayView<int> meta,
        int wave, int frame, int threshold, bool interlaced, int rows)
        => _fsWave(rows, pixels, idx, err, fpal, finfo, meta, wave, frame, threshold, interlaced ? 1 : 0);

    /// <summary>Launches of <see cref="LzwStep"/> that finish every segment of a <paramref name="pixels"/> pixel frame.</summary>
    public static int LzwSteps(int pixels)
    {
        int cnt = Math.Min(pixels, SegmentPixels);
        return Math.Max(1, (cnt - 1 + LzwChunk - 1) / LzwChunk);
    }

    /// <summary>
    /// Start <paramref name="threads"/> segments (from <paramref name="segStart"/>) of the batch: their hash tables
    /// must be zero. Then <see cref="LzwStep"/> <see cref="LzwSteps"/> times.
    /// </summary>
    public void LzwInit(ArrayView<byte> idxBatch, ArrayView<byte> seg, ArrayView<int> state, ArrayView<int> finfo,
        ArrayView<int> slots, int segStart, int segBound, int threads)
        => _lzwInit(threads, idxBatch, seg, state, finfo, slots, segStart, segBound);

    /// <summary>The next <see cref="LzwChunk"/> pixels of each of <paramref name="threads"/> segments.</summary>
    public void LzwStep(ArrayView<byte> idxBatch, ArrayView<byte> seg, ArrayView<int> segInfo, ArrayView<int> hash,
        ArrayView<int> finfo, ArrayView<int> slots, ArrayView<int> state, int segStart, int segBound, int threads)
        => _lzwStep(threads, idxBatch, seg, segInfo, hash, finfo, slots, state, segStart, segBound);

    public void SegOffsets(ArrayView<int> segInfo, ArrayView<int> segOff, ArrayView<int> slots, int count)
        => _segOffsets(count, segInfo, segOff, slots);

    /// <summary>Takes each frame's shorter slot and gives it its place in the file.</summary>
    public void FrameOffsets(ArrayView<int> gstate, ArrayView<int> finfo, ArrayView<int> slots, int count)
        => _frameOffsets(1, gstate, finfo, slots, count);

    /// <summary>OR the bits of <paramref name="segments"/> segments into their slots' payloads (one thread per <see cref="GatherBytes"/> bytes).</summary>
    public void Gather(ArrayView<byte> seg, ArrayView<int> segInfo, ArrayView<int> segOff, ArrayView<int> payload,
        ArrayView<int> slots, int segBound, int payloadWords, int segments)
    {
        int groups = (segBound + GatherBytes - 1) / GatherBytes;
        _gather(checked(segments * groups), seg, segInfo, segOff, payload, slots, segBound, payloadWords, groups);
    }

    public void WritePrefix(ArrayView<byte> output, ArrayView<int> finfo, ArrayView<int> fpal, ArrayView<int> prm, ArrayView<int> meta, ArrayView<int> slots, int count)
        => _writePrefix(count, output, finfo, fpal, prm, meta, slots);

    public void CopyFramed(ArrayView<byte> output, ArrayView<int> finfo, ArrayView<int> payload, ArrayView<int> slots, int payloadWords, int framedBound, int threads)
        => _copyFramed(threads, output, finfo, payload, slots, payloadWords, framedBound);

    public void Header(ArrayView<byte> output, ArrayView<int> gstate, ArrayView<int> finfo, ArrayView<int> fpal,
        ArrayView<int> prm)
        => _header(1, output, gstate, finfo, fpal, prm);

    public void Trailer(ArrayView<byte> output, ArrayView<int> gstate)
        => _trailer(1, output, gstate);

    // ------------------------------------------------------------------
    // small helpers
    // ------------------------------------------------------------------

    private static int Clamp255(int v)
    {
        int r = v;
        if (r < 0) r = 0;
        if (r > 255) r = 255;
        return r;
    }

    /// <summary>Value (0..63) of the 8x8 Bayer matrix at (x, y).</summary>
    private static int Bayer8(int x, int y)
    {
        int xv = x & 7;
        int yv = y & 7;
        int xy = xv ^ yv;
        return ((xy & 1) << 5) | ((yv & 1) << 4) | ((xy & 2) << 2) | ((yv & 2) << 1) | ((xy & 4) >> 1) | ((yv & 4) >> 2);
    }

    private static int NearestIndex(ArrayView<int> fpal, int baseOff, int count, int r, int g, int b)
    {
        int best = 0;
        int bestD = int.MaxValue;
        for (int i = 0; i < count; i++)
        {
            int c = fpal[baseOff + i];
            int dr = r - ((c >> 16) & 255);
            int dg = g - ((c >> 8) & 255);
            int db = b - (c & 255);
            int d = dr * dr + dg * dg + db * db;
            if (d < bestD)
            {
                bestD = d;
                best = i;
            }
        }
        return best;
    }

    /// <summary>Index of <paramref name="key"/> in the ascending palette (0 when absent: callers only ask for colours they inserted).</summary>
    private static int ExactIndex(ArrayView<int> fpal, int baseOff, int count, int key)
    {
        int lo = 0;
        int hi = count - 1;
        int found = 0;
        bool go = lo <= hi;
        while (go)
        {
            int mid = (lo + hi) >> 1;
            int v = fpal[baseOff + mid];
            if (v == key)
            {
                found = mid;
                go = false;
            }
            else
            {
                if (v < key) lo = mid + 1;
                else hi = mid - 1;
                go = lo <= hi;
            }
        }
        return found;
    }

    // ------------------------------------------------------------------
    // palette
    // ------------------------------------------------------------------

    private static void PrepGlobalKernel(Index1D index, ArrayView<int> bstate, ArrayView<int> bpal, ArrayView<int> gstate,
        ArrayView<int> fpal, ArrayView<int> finfo, ArrayView<int> prm)
    {
        int f = index.X;
        int frames = prm[GifEncParam.Frames];
        int exact = bstate[ExactPaletteState.Exact];
        int count = bstate[ExactPaletteState.PaletteCount];
        int anim = bstate[ExactPaletteState.HasTransparent] != 0 ? 1 : 0;
        if (f == 0)
        {
            gstate[GifEncGlobal.Exact] = exact;
            gstate[GifEncGlobal.Count] = count;
            gstate[GifEncGlobal.AnimHasTrans] = anim;
            gstate[GifEncGlobal.SinglePalette] = (exact != 0) | (frames == 1) ? 1 : 0;
        }
        int fi = f * GifEncFrame.Stride;
        for (int k = 0; k < GifEncFrame.Stride; k++) finfo[fi + k] = 0;
        finfo[fi + GifEncFrame.Trans] = -1;
        if (exact != 0)
        {
            for (int i = 0; i < count; i++) fpal[f * 256 + i] = bpal[i];
            finfo[fi + GifEncFrame.PalCount] = count;
            finfo[fi + GifEncFrame.Exact] = 1;
            if ((anim != 0) | ((prm[GifEncParam.WantTrans] != 0) & (count < prm[GifEncParam.MaxColors]))) finfo[fi + GifEncFrame.Trans] = count;
        }
    }

    private static void FramePaletteKernel(Index1D _, ArrayView<int> bstate, ArrayView<int> bpal, ArrayView<int> fpal, ArrayView<int> finfo,
        int frame, int kind, int trans, int maxColours)
    {
        int fi = frame * GifEncFrame.Stride;
        bool take = (finfo[fi + GifEncFrame.Exact] == 0) & (bstate[ExactPaletteState.Exact] != 0);
        if (take)
        {
            int count = bstate[ExactPaletteState.PaletteCount];
            for (int i = 0; i < count; i++) fpal[frame * 256 + i] = bpal[i];
            finfo[fi + GifEncFrame.PalCount] = count;
            finfo[fi + GifEncFrame.Exact] = kind;
            finfo[fi + GifEncFrame.Trans] = (trans == 2) | ((trans == 1) & (count < maxColours)) ? count : -1;
        }
    }

    private static void QuantPaletteKernel(Index1D index, ArrayView<int> result, ArrayView<int> fpal, ArrayView<int> finfo, int frame, int strength, int trans)
    {
        int i = index.X;
        int count = result[0];
        fpal[frame * 256 + i] = i < count ? result[1 + i] & 0xFFFFFF : 0;
        if (i == 0)
        {
            int fi = frame * GifEncFrame.Stride;
            finfo[fi + GifEncFrame.PalCount] = count;
            finfo[fi + GifEncFrame.Exact] = 0;
            finfo[fi + GifEncFrame.Trans] = trans != 0 ? count : -1;
            finfo[fi + GifEncFrame.Strength] = strength;
        }
    }

    // ------------------------------------------------------------------
    // layout
    // ------------------------------------------------------------------

    private static int TableSizeFor(int entries)
    {
        int size = 2;
        while (size < entries) size <<= 1;
        return size;
    }

    private static int Log2(int powerOfTwo)
    {
        int n = 0;
        int v = powerOfTwo;
        while (v > 1)
        {
            v >>= 1;
            n++;
        }
        return n;
    }

    /// <summary>Frame <c>index</c>: table size, minimum code size, local table, disposal, prefix length; frame 0 also the header length.</summary>
    private static void LayoutKernel(Index1D index, ArrayView<int> gstate, ArrayView<int> finfo, ArrayView<int> prm, ArrayView<int> meta)
    {
        int f = index.X;
        int frames = prm[GifEncParam.Frames];
        int anim = gstate[GifEncGlobal.AnimHasTrans];
        int single = gstate[GifEncGlobal.SinglePalette];
        int gce = (frames > 1) | (anim != 0) ? 1 : 0;
        int loopExt = (frames > 1) & (prm[GifEncParam.LoopCount] >= 0) ? 1 : 0;
        int fi = f * GifEncFrame.Stride;
        int entries = finfo[fi + GifEncFrame.PalCount] + (finfo[fi + GifEncFrame.Trans] >= 0 ? 1 : 0);
        int size = TableSizeFor(entries);
        finfo[fi + GifEncFrame.TableSize] = size;
        finfo[fi + GifEncFrame.Mcs] = Log2(size) < 2 ? 2 : Log2(size);
        int local = single != 0 ? 0 : 1;
        finfo[fi + GifEncFrame.Local] = local;
        finfo[fi + GifEncFrame.HasGce] = gce;
        // -1 = automatic: an animation with transparency clears each frame before the next (restore to
        // background) so that every frame shows exactly its own pixels; without transparency frames just stay.
        int disposal = meta[f * GifEncMeta.Stride + GifEncMeta.Disposal];
        if (disposal < 0)
        {
            disposal = 0;
            if (frames > 1) disposal = anim != 0 ? 2 : 1;
        }
        finfo[fi + GifEncFrame.Disposal] = disposal;
        finfo[fi + GifEncFrame.PrefixLen] = (gce != 0 ? 8 : 0) + 10 + (local != 0 ? 3 * size : 0) + 1;
        if (f == 0)
        {
            int header = 13 + (loopExt != 0 ? 19 : 0);
            if (single != 0) header += 3 * size;
            gstate[GifEncGlobal.GceMode] = gce;
            gstate[GifEncGlobal.LoopExt] = loopExt;
            gstate[GifEncGlobal.HeaderLen] = header;
            gstate[GifEncGlobal.Running] = header;
        }
    }

    // ------------------------------------------------------------------
    // pixels
    // ------------------------------------------------------------------

    private static void CutKernel(Index1D index, ArrayView<byte> rgba, ArrayView<byte> cut, ArrayView<int> meta, ArrayView<int> slots,
        int width, int pixels, int threshold, int firstFrame, int firstSlot)
    {
        int room = slots[GifEncSlot.Pixels];
        int e = index.X / room;
        int p = index.X - e * room;
        int slot = GifEncSlot.First + (firstSlot + e) * GifEncSlot.Stride;
        if (p < slots[slot + GifEncSlot.Area])
        {
            int f = slots[slot + GifEncSlot.Frame];
            int m = f * GifEncMeta.Stride;
            int w = meta[m + GifEncMeta.Width];
            int row = p / w;
            int source = ((f - firstFrame) * pixels + (meta[m + GifEncMeta.Y] + row) * width + meta[m + GifEncMeta.X] + p - row * w) * 4;
            int r = rgba[source], g = rgba[source + 1], b = rgba[source + 2];
            bool drawn = rgba[source + 3] >= threshold;
            if (drawn & (slots[slot + GifEncSlot.Blank] != 0))
            {
                int before = source - pixels * 4;
                drawn = !((rgba[before + 3] >= threshold) & (rgba[before] == r) & (rgba[before + 1] == g) & (rgba[before + 2] == b));
            }
            int o = index.X * 4;
            cut[o] = (byte)(drawn ? r : 0);
            cut[o + 1] = (byte)(drawn ? g : 0);
            cut[o + 2] = (byte)(drawn ? b : 0);
            cut[o + 3] = (byte)(drawn ? 255 : 0);
        }
    }

    /// <summary>Which of a picture's <paramref name="rows"/> rows in the file row <paramref name="y"/> is.</summary>
    private static int RowInFile(int y, int rows, int interlaced)
    {
        int at = y;
        if (interlaced != 0)
        {
            int eighths = (rows + 7) >> 3, fourths = eighths + ((rows + 3) >> 3), halves = fourths + ((rows + 1) >> 2);
            at = (y & 1) != 0 ? halves + (y >> 1) : (y & 2) != 0 ? fourths + (y >> 2) : (y & 4) != 0 ? eighths + (y >> 3) : y >> 3;
        }
        return at;
    }

    private static void MapKernel(Index1D index, ArrayView<byte> pixels, ArrayView<byte> idx, ArrayView<int> fpal, ArrayView<int> finfo, ArrayView<int> prm,
        ArrayView<int> meta, ArrayView<int> slots)
    {
        int room = slots[GifEncSlot.Pixels];
        int i = index.X;
        int e = i / room;
        int p = i - e * room;
        int slot = GifEncSlot.First + e * GifEncSlot.Stride;
        int f = slots[slot + GifEncSlot.Frame];
        int fi = f * GifEncFrame.Stride;
        int exact = finfo[fi + GifEncFrame.Exact];
        int dither = prm[GifEncParam.Dither];
        bool fsFrame = (dither == 2) & (exact == 0);
        if (!fsFrame & (p < slots[slot + GifEncSlot.Area]))
        {
            int m = f * GifEncMeta.Stride;
            int width = meta[m + GifEncMeta.Width];
            int y = p / width;
            int x = p - y * width;
            int o = i * 4;
            int result = 0;
            if (pixels[o + 3] < slots[GifEncSlot.Threshold])
            {
                result = finfo[fi + GifEncFrame.Trans];
            }
            else
            {
                int r = pixels[o];
                int g = pixels[o + 1];
                int b = pixels[o + 2];
                int count = finfo[fi + GifEncFrame.PalCount];
                if (exact != 0)
                {
                    result = ExactIndex(fpal, f * 256, count, (r << 16) | (g << 8) | b);
                }
                else
                {
                    if (dither == 1)
                    {
                        int t = ((2 * Bayer8(meta[m + GifEncMeta.X] + x, meta[m + GifEncMeta.Y] + y) - 63) * finfo[fi + GifEncFrame.Strength] + 512) >> 10;
                        r = Clamp255(r + t);
                        g = Clamp255(g + t);
                        b = Clamp255(b + t);
                    }
                    result = NearestIndex(fpal, f * 256, count, r, g, b);
                }
            }
            idx[e * room + RowInFile(y, meta[m + GifEncMeta.Height], prm[GifEncParam.Interlaced]) * width + x] = (byte)result;
        }
    }

    private static void FsWaveKernel(Index1D index, ArrayView<byte> rgbaFrame, ArrayView<byte> idxFrame, ArrayView<int> err,
        ArrayView<int> fpal, ArrayView<int> finfo, ArrayView<int> meta, int wave, int frame, int threshold, int interlaced)
    {
        int width = meta[frame * GifEncMeta.Stride + GifEncMeta.Width];
        int y = index.X;
        int x = wave - 2 * y;
        bool inside = (x >= 0) & (x < width);
        if (inside)
        {
            int p = y * width + x;
            int o = p * 4;
            int fi = frame * GifEncFrame.Stride;
            int e0 = 0, e1 = 0, e2 = 0;
            int result = 0;
            if (rgbaFrame[o + 3] < threshold)
            {
                result = finfo[fi + GifEncFrame.Trans];
            }
            else
            {
                int accR = 0, accG = 0, accB = 0;
                if (x > 0)
                {
                    int q = (p - 1) * 3;
                    accR += 7 * err[q];
                    accG += 7 * err[q + 1];
                    accB += 7 * err[q + 2];
                }
                if (y > 0)
                {
                    if (x + 1 < width)
                    {
                        int q = (p - width + 1) * 3;
                        accR += 3 * err[q];
                        accG += 3 * err[q + 1];
                        accB += 3 * err[q + 2];
                    }
                    int q2 = (p - width) * 3;
                    accR += 5 * err[q2];
                    accG += 5 * err[q2 + 1];
                    accB += 5 * err[q2 + 2];
                    if (x > 0)
                    {
                        int q3 = (p - width - 1) * 3;
                        accR += err[q3];
                        accG += err[q3 + 1];
                        accB += err[q3 + 2];
                    }
                }
                int r = Clamp255(rgbaFrame[o] + ((accR + 8) >> 4));
                int g = Clamp255(rgbaFrame[o + 1] + ((accG + 8) >> 4));
                int b = Clamp255(rgbaFrame[o + 2] + ((accB + 8) >> 4));
                int count = finfo[fi + GifEncFrame.PalCount];
                result = NearestIndex(fpal, frame * 256, count, r, g, b);
                int c = fpal[frame * 256 + result];
                e0 = r - ((c >> 16) & 255);
                e1 = g - ((c >> 8) & 255);
                e2 = b - (c & 255);
            }
            idxFrame[RowInFile(y, meta[frame * GifEncMeta.Stride + GifEncMeta.Height], interlaced) * width + x] = (byte)result;
            err[p * 3] = e0;
            err[p * 3 + 1] = e1;
            err[p * 3 + 2] = e2;
        }
    }

    // ------------------------------------------------------------------
    // LZW
    // ------------------------------------------------------------------

    private struct BitWriter
    {
        public int Pos;
        public int Acc;
        public int Bits;
    }

    private static void Emit(ref BitWriter w, ArrayView<byte> seg, int ob, int code, int width)
    {
        w.Acc |= code << w.Bits;
        w.Bits += width;
        bool flush = w.Bits >= 8;
        while (flush)
        {
            seg[ob + w.Pos] = (byte)(w.Acc & 255);
            w.Pos++;
            w.Acc >>= 8;
            w.Bits -= 8;
            flush = w.Bits >= 8;
        }
    }

    /// <summary>Which segment an LZW thread encodes.</summary>
    private struct LzwSegment
    {
        /// <summary>Segment index in the batch, its frame, segment in the slot, first pixel, pixel count (none: the slot is smaller than others), 1 if it is the slot's last.</summary>
        public int G, Frame, S, PixBase, Cnt, Last;
    }

    private static LzwSegment SegmentOf(ArrayView<int> slots, int segStart, int t)
    {
        int segCount = slots[GifEncSlot.Segments];
        var r = new LzwSegment();
        r.G = segStart + t;
        int e = r.G / segCount;
        r.S = r.G - e * segCount;
        int slot = GifEncSlot.First + e * GifEncSlot.Stride;
        r.Frame = slots[slot + GifEncSlot.Frame];
        r.PixBase = e * slots[GifEncSlot.Pixels] + r.S * SegmentPixels;
        int cnt = slots[slot + GifEncSlot.Area] - r.S * SegmentPixels;
        r.Last = cnt <= SegmentPixels ? 1 : 0;
        r.Cnt = cnt > SegmentPixels ? SegmentPixels : cnt;
        return r;
    }

    /// <summary>
    /// Segment <c>segStart + index</c>: initial dictionary state (the hash table was cleared by the host), the leading
    /// clear code of a slot's first segment, the first pixel as the current prefix.
    /// </summary>
    private static void LzwInitKernel(Index1D index, ArrayView<byte> idxBatch, ArrayView<byte> seg, ArrayView<int> state,
        ArrayView<int> finfo, ArrayView<int> slots, int segStart, int segBound)
    {
        int t = index.X;
        var sg = SegmentOf(slots, segStart, t);
        int mcs = finfo[sg.Frame * GifEncFrame.Stride + GifEncFrame.Mcs];
        int clear = 1 << mcs;
        var w = new BitWriter { Pos = 0, Acc = 0, Bits = 0 };
        if (sg.S == 0) Emit(ref w, seg, sg.G * segBound, clear, mcs + 1);
        int st = t * LzwStateInts;
        state[st + LeK] = 1;
        state[st + LePrefix] = idxBatch[sg.PixBase];
        state[st + LeNext] = clear + 2;
        state[st + LeWidth] = mcs + 1;
        state[st + LePos] = w.Pos;
        state[st + LeAcc] = w.Acc;
        state[st + LeBits] = w.Bits;
        state[st + LeDone] = sg.Cnt > 0 ? 0 : 2;
    }

    /// <summary>
    /// Segment <c>segStart + index</c>: LZW over the next <see cref="LzwChunk"/> pixels from the state the previous
    /// launch left; the launch that reaches the end of the segment writes the last code, the trailing clear / end code
    /// and the segment's bit length. A launch after that does nothing. A segment without pixels has no bits.
    /// </summary>
    private static void LzwStepKernel(Index1D index, ArrayView<byte> idxBatch, ArrayView<byte> seg, ArrayView<int> segInfo,
        ArrayView<int> hash, ArrayView<int> finfo, ArrayView<int> slots, ArrayView<int> state, int segStart, int segBound)
    {
        int t = index.X;
        int st = t * LzwStateInts;
        if (state[st + LeDone] == 0)
        {
            var sg = SegmentOf(slots, segStart, t);
            int g = sg.G;
            int pixBase = sg.PixBase;
            int cnt = sg.Cnt;
            int mcs = finfo[sg.Frame * GifEncFrame.Stride + GifEncFrame.Mcs];
            int clear = 1 << mcs;
            int eoi = clear + 1;
            int hb = t * HashSlots;
            int ob = g * segBound;

            int k = state[st + LeK];
            int prefix = state[st + LePrefix];
            int next = state[st + LeNext];
            int width = state[st + LeWidth];
            var w = new BitWriter { Pos = state[st + LePos], Acc = state[st + LeAcc], Bits = state[st + LeBits] };
            int limit = k + LzwChunk;
            if (limit > cnt) limit = cnt;
            bool going = k < limit;
            while (going)
            {
                int c = idxBatch[pixBase + k];
                uint key = (uint)((prefix << 8) | c);
                int slot = (int)((key * 2654435761u) >> 19);
                int found = -1;
                bool probing = true;
                while (probing)
                {
                    uint e = (uint)hash[hb + slot];
                    if (e == 0)
                    {
                        probing = false;
                    }
                    else if ((e >> 12) == key)
                    {
                        found = (int)(e & 4095u);
                        probing = false;
                    }
                    else
                    {
                        slot = (slot + 1) & (HashSlots - 1);
                    }
                }
                if (found >= 0)
                {
                    prefix = found;
                }
                else
                {
                    Emit(ref w, seg, ob, prefix, width);
                    hash[hb + slot] = (int)((key << 12) | (uint)next);
                    next++;
                    if ((next > (1 << width)) & (width < 12)) width++;
                    if (next == 4096)
                    {
                        // At most one dictionary reset per 4093 codes: a chunk of LzwChunk pixels sees at most two.
                        Emit(ref w, seg, ob, clear, width);
                        for (int i = 0; i < HashSlots; i++) hash[hb + i] = 0;
                        next = eoi + 1;
                        width = mcs + 1;
                    }
                    prefix = c;
                }
                k++;
                going = k < limit;
            }
            int done = 0;
            if (k >= cnt)
            {
                Emit(ref w, seg, ob, prefix, width);
                // The decoder adds an entry after the last data code too, and may widen before it reads the next code.
                if (next < 4096)
                {
                    next++;
                    if ((next > (1 << width)) & (width < 12)) width++;
                }
                Emit(ref w, seg, ob, sg.Last != 0 ? eoi : clear, width);
                int bitLen = w.Pos * 8 + w.Bits;
                if (w.Bits > 0) seg[ob + w.Pos] = (byte)(w.Acc & 255);
                segInfo[g] = bitLen;
                done = 1;
            }
            state[st + LeK] = k;
            state[st + LePrefix] = prefix;
            state[st + LeNext] = next;
            state[st + LeWidth] = width;
            state[st + LePos] = w.Pos;
            state[st + LeAcc] = w.Acc;
            state[st + LeBits] = w.Bits;
            state[st + LeDone] = done;
        }
        else if (state[st + LeDone] == 2)
        {
            segInfo[segStart + t] = 0;
            state[st + LeDone] = 1;
        }
    }

    private static void SegOffsetsKernel(Index1D index, ArrayView<int> segInfo, ArrayView<int> segOff, ArrayView<int> slots)
    {
        int segCount = slots[GifEncSlot.Segments];
        int e = index.X;
        int running = 0;
        for (int s = 0; s < segCount; s++)
        {
            segOff[e * segCount + s] = running;
            running += segInfo[e * segCount + s];
        }
        slots[GifEncSlot.First + e * GifEncSlot.Stride + GifEncSlot.Bytes] = (running + 7) >> 3;
    }

    /// <summary>The bytes of slot <paramref name="e"/> if there is one and it is of this frame, else very many.</summary>
    private static int BytesFor(ArrayView<int> slots, int count, int e, int frame)
    {
        int bytes = int.MaxValue;
        bool there = (e >= 0) & (e < count);
        if (there)
        {
            int slot = GifEncSlot.First + e * GifEncSlot.Stride;
            if (slots[slot + GifEncSlot.Frame] == frame) bytes = slots[slot + GifEncSlot.Bytes];
        }
        return bytes;
    }

    private static void FrameOffsetsKernel(Index1D _, ArrayView<int> gstate, ArrayView<int> finfo, ArrayView<int> slots, int count)
    {
        int running = gstate[GifEncGlobal.Running];
        for (int j = 0; j < count; j++)
        {
            // a frame's two slots are neighbours, the one with all colours first; if they are as long, the second is taken
            int slot = GifEncSlot.First + j * GifEncSlot.Stride;
            int frame = slots[slot + GifEncSlot.Frame];
            int payload = slots[slot + GifEncSlot.Bytes];
            bool taken = (payload <= BytesFor(slots, count, j - 1, frame)) & (payload < BytesFor(slots, count, j + 1, frame));
            slots[slot + GifEncSlot.Taken] = taken ? 1 : 0;
            if (taken)
            {
                int fi = frame * GifEncFrame.Stride;
                int framed = payload + (payload + 254) / 255 + 1;
                finfo[fi + GifEncFrame.PayloadBytes] = payload;
                finfo[fi + GifEncFrame.FramedLen] = framed;
                finfo[fi + GifEncFrame.OutOffset] = running;
                running += finfo[fi + GifEncFrame.PrefixLen] + framed;
            }
        }
        gstate[GifEncGlobal.Running] = running;
    }

    /// <summary>Bytes [part * GatherBytes, +GatherBytes) of segment g (thread = g * groups + part): OR them into the slot's payload at the segment's bit offset.</summary>
    private static void GatherKernel(Index1D index, ArrayView<byte> seg, ArrayView<int> segInfo, ArrayView<int> segOff,
        ArrayView<int> payload, ArrayView<int> slots, int segBound, int payloadWords, int groups)
    {
        int segCount = slots[GifEncSlot.Segments];
        int g = index.X / groups;
        int part = index.X - g * groups;
        int fb = g / segCount;
        int bits = segInfo[g];
        int off = segOff[g];
        int nbytes = (bits + 7) >> 3;
        int pw = fb * payloadWords;
        int i0 = part * GatherBytes;
        int i1 = i0 + GatherBytes;
        if (i1 > nbytes) i1 = nbytes;
        for (int i = i0; i < i1; i++)
        {
            uint b = seg[g * segBound + i];
            int o = off + i * 8;
            int wi = pw + (o >> 5);
            int sh = o & 31;
            Atomic.Or(ref payload[wi], (int)(b << sh));
            if (sh > 24) Atomic.Or(ref payload[wi + 1], (int)(b >> (32 - sh)));
        }
    }

    // ------------------------------------------------------------------
    // file assembly
    // ------------------------------------------------------------------

    private static void Put16(ArrayView<byte> o, int p, int v)
    {
        o[p] = (byte)(v & 255);
        o[p + 1] = (byte)((v >> 8) & 255);
    }

    /// <summary>Writes the table of frame <paramref name="f"/>: entries, the transparent entry (black), zero padding up to the table size.</summary>
    private static void PutTable(ArrayView<byte> o, int p, ArrayView<int> fpal, ArrayView<int> finfo, int f)
    {
        int fi = f * GifEncFrame.Stride;
        int count = finfo[fi + GifEncFrame.PalCount];
        int size = finfo[fi + GifEncFrame.TableSize];
        for (int i = 0; i < size; i++)
        {
            int c = 0;
            if (i < count) c = fpal[f * 256 + i];
            o[p + i * 3] = (byte)((c >> 16) & 255);
            o[p + i * 3 + 1] = (byte)((c >> 8) & 255);
            o[p + i * 3 + 2] = (byte)(c & 255);
        }
    }

    private static void HeaderKernel(Index1D _, ArrayView<byte> output, ArrayView<int> gstate, ArrayView<int> finfo,
        ArrayView<int> fpal, ArrayView<int> prm)
    {
        output[0] = 0x47; output[1] = 0x49; output[2] = 0x46; output[3] = 0x38; output[4] = 0x39; output[5] = 0x61;
        Put16(output, 6, prm[GifEncParam.Width]);
        Put16(output, 8, prm[GifEncParam.Height]);
        int p = 13;
        int packed = 0;
        if (gstate[GifEncGlobal.SinglePalette] != 0)
        {
            int size = finfo[GifEncFrame.TableSize];
            packed = 0x80 | (7 << 4) | (Log2(size) - 1);
            PutTable(output, 13, fpal, finfo, 0);
            p += 3 * size;
        }
        output[10] = (byte)packed;
        output[11] = 0;
        output[12] = 0;
        if (gstate[GifEncGlobal.LoopExt] != 0)
        {
            output[p] = 0x21; output[p + 1] = 0xFF; output[p + 2] = 0x0B;
            output[p + 3] = 0x4E; output[p + 4] = 0x45; output[p + 5] = 0x54; output[p + 6] = 0x53;
            output[p + 7] = 0x43; output[p + 8] = 0x41; output[p + 9] = 0x50; output[p + 10] = 0x45;
            output[p + 11] = 0x32; output[p + 12] = 0x2E; output[p + 13] = 0x30;
            output[p + 14] = 3; output[p + 15] = 1;
            Put16(output, p + 16, prm[GifEncParam.LoopCount]);
            output[p + 18] = 0;
        }
    }

    private static void WritePrefixKernel(Index1D index, ArrayView<byte> output, ArrayView<int> finfo, ArrayView<int> fpal, ArrayView<int> prm, ArrayView<int> meta,
        ArrayView<int> slots)
    {
        int slot = GifEncSlot.First + index.X * GifEncSlot.Stride;
        if (slots[slot + GifEncSlot.Taken] != 0)
        {
            int f = slots[slot + GifEncSlot.Frame];
            int fi = f * GifEncFrame.Stride, m = f * GifEncMeta.Stride;
            int p = finfo[fi + GifEncFrame.OutOffset];
            int trans = finfo[fi + GifEncFrame.Trans];
            if (finfo[fi + GifEncFrame.HasGce] != 0)
            {
                output[p] = 0x21; output[p + 1] = 0xF9; output[p + 2] = 4;
                output[p + 3] = (byte)((finfo[fi + GifEncFrame.Disposal] << 2) | (trans >= 0 ? 1 : 0));
                Put16(output, p + 4, meta[m + GifEncMeta.Delay]);
                output[p + 6] = (byte)(trans >= 0 ? trans : 0);
                output[p + 7] = 0;
                p += 8;
            }
            output[p] = 0x2C;
            Put16(output, p + 1, meta[m + GifEncMeta.X]);
            Put16(output, p + 3, meta[m + GifEncMeta.Y]);
            Put16(output, p + 5, meta[m + GifEncMeta.Width]);
            Put16(output, p + 7, meta[m + GifEncMeta.Height]);
            int size = finfo[fi + GifEncFrame.TableSize];
            bool local = finfo[fi + GifEncFrame.Local] != 0;
            output[p + 9] = (byte)((local ? 0x80 | (Log2(size) - 1) : 0) | (prm[GifEncParam.Interlaced] != 0 ? 0x40 : 0));
            p += 10;
            if (local)
            {
                PutTable(output, p, fpal, finfo, f);
                p += 3 * size;
            }
            output[p] = (byte)finfo[fi + GifEncFrame.Mcs];
        }
    }

    private static void CopyFramedKernel(Index1D index, ArrayView<byte> output, ArrayView<int> finfo, ArrayView<int> payload,
        ArrayView<int> slots, int payloadWords, int framedBound)
    {
        int i = index.X;
        int fb = i / framedBound;
        int j = i - fb * framedBound;
        int slot = GifEncSlot.First + fb * GifEncSlot.Stride;
        int fi = slots[slot + GifEncSlot.Frame] * GifEncFrame.Stride;
        int framed = slots[slot + GifEncSlot.Taken] != 0 ? finfo[fi + GifEncFrame.FramedLen] : 0;
        if (j < framed)
        {
            int total = finfo[fi + GifEncFrame.PayloadBytes];
            int v = 0;
            if (j < framed - 1)
            {
                int block = j >> 8;
                int o = j & 255;
                if (o == 0)
                {
                    int left = total - block * 255;
                    v = left > 255 ? 255 : left;
                }
                else
                {
                    int k = block * 255 + o - 1;
                    int word = payload[fb * payloadWords + (k >> 2)];
                    v = (word >> ((k & 3) * 8)) & 255;
                }
            }
            output[finfo[fi + GifEncFrame.OutOffset] + finfo[fi + GifEncFrame.PrefixLen] + j] = (byte)v;
        }
    }

    private static void TrailerKernel(Index1D _, ArrayView<byte> output, ArrayView<int> gstate)
    {
        int p = gstate[GifEncGlobal.Running];
        output[p] = 0x3B;
        gstate[GifEncGlobal.TotalLen] = p + 1;
    }

    /// <summary>No-op (kernels are owned by the accelerator).</summary>
    public void Dispose() { }
}
