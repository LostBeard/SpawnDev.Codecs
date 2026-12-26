// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// GIF encoder (89a, still and animated), 100% accelerator-resident: palette discovery, quantization, dithering,
// LZW, sub-blocking and file assembly are kernels (see GifEncoderKernels for the kernel chain). The host is a pure
// coordinator: it uploads the pixels (necessary I/O), uploads a few parameter ints once, enqueues the kernels in
// order, and reads back the file length (plus, for an animation, the rectangles that change, which frames have an exact
// palette if they share none, and a few numbers about each quantized one).
//
// No GPU launch grows with the input: the LZW segments are chains of bounded launches whose count the host knows in
// advance (GifEncoderKernels.LzwSteps per segment chunk), every other kernel is parallel or bounded by a constant (see
// GifEncoderKernels and ColorQuantizerGpu).
//
// What it writes
//   * A pixel with alpha < AlphaThreshold is transparent. The first frame covers the whole canvas, a later one the smallest
//     rectangle that makes its picture out of the one before (FrameChangesGpu). Pixels in it that have not changed may be
//     transparent: a frame with an exact palette is coded with and without them and the shorter one is taken; in a
//     quantized frame they are transparent if they are at least an eighth, and its palette is for the others alone.
//     FullFrames, or disposals of the caller's own: every frame covers the whole canvas.
//   * One exact palette (sorted ascending by 0xRRGGBB) for the whole animation when its opaque colours fit
//     MaxColors (minus one index reserved for transparency): lossless. Otherwise every frame is exact if it can be,
//     else QUANTIZED on the accelerator (k-means, see ColorQuantizerGpu) with its own local colour table
//     (a single still image gets a global table). Dithering applies to quantized frames only.
//   * The transparent index is the entry after the colours. A frame has disposal 2 (restore to background) if the next
//     one has transparent pixels where it is opaque, else 1. Full frames: 2 for all if any pixel of the animation is
//     transparent, so each decoder - Pillow and browsers alike - shows exactly the pixels of the frame, else 1.
//   * Animations (2+ frames) get a NETSCAPE2.0 loop extension (LoopCount, -1 = none) and per-frame delays.
//   * The LZW stream is cut into independent segments (SegmentPixels = 32768 pixels each, a clear code between
//     them) so a single large frame is encoded by many threads; the segments' bits are concatenated on the
//     accelerator. Images of up to 32768 pixels are one segment, i.e. byte-identical to a plain sequential encoder.
//
// API shape (Plans/PLAN-Image-Codecs.md): three overloads per entry point, all funnelling into the ArrayView1D one.
// Not thread-safe: one in-flight call per instance.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Gif;

/// <summary>Dithering applied while mapping pixels to a QUANTIZED palette (an exact palette is lossless and never dithered).</summary>
public enum GifDither
{
    /// <summary>Nearest palette colour.</summary>
    None = 0,
    /// <summary>8x8 Bayer ordered dither: a pattern as strong as the palette's colours are apart is added to every channel before the nearest-colour search.</summary>
    Ordered = 1,
    /// <summary>Floyd-Steinberg error diffusion (weights 7/3/5/1; run in anti-diagonal waves, identical to the sequential algorithm).</summary>
    FloydSteinberg = 2,
}

/// <summary>Options for <see cref="GifEncoderGpu"/>.</summary>
public sealed record GifEncodeOptions
{
    /// <summary>Largest palette, transparent index included (2..256). Default 256.</summary>
    public int MaxColors { get; init; } = 256;
    /// <summary>Dithering for quantized frames. Default <see cref="GifDither.None"/>.</summary>
    public GifDither Dither { get; init; } = GifDither.None;
    /// <summary>Pixels with alpha below this are transparent (0 = none, 256 = all). Default 128.</summary>
    public int AlphaThreshold { get; init; } = 128;
    /// <summary>Animation repeat count written to the NETSCAPE extension: 0 = forever, n = n, -1 = no extension. Default 0.</summary>
    public int LoopCount { get; init; } = 0;
    /// <summary>Frame delay in milliseconds when <see cref="FrameDelaysMs"/> is not given (stored in 10 ms units, rounded). Default 100.</summary>
    public int FrameDelayMs { get; init; } = 100;
    /// <summary>Per-frame delays in milliseconds (one per frame), or null for <see cref="FrameDelayMs"/>.</summary>
    public IReadOnlyList<int>? FrameDelaysMs { get; init; }
    /// <summary>
    /// Per-frame disposal (one per frame), or null for automatic: whatever shows every picture as it is. With disposals of
    /// the caller's own every frame covers the whole canvas.
    /// </summary>
    public IReadOnlyList<FrameDispose>? FrameDisposals { get; init; }
    /// <summary>
    /// Every frame of an animation covers the whole canvas, for programs that take frames out of files as they are. Default false: a frame
    /// is only the rectangle that has changed. Decoders show the same pictures, and the files are smaller, often by a lot. (Colours that a
    /// palette does not hold exactly stay as the frame that brought them has them, instead of changing with every palette.)
    /// </summary>
    public bool FullFrames { get; init; }
    /// <summary>The rows come in four passes, every eighth one first, so that a slow connection shows a coarse picture early. A little larger. Default false.</summary>
    public bool Interlaced { get; init; }
}

/// <summary>GIF encoder running on an ILGPU accelerator.</summary>
/// <remarks>Not thread-safe: one in-flight call per instance.</remarks>
public sealed class GifEncoderGpu : IDisposable
{
    /// <summary>Largest picture (pixels per frame) the encoder accepts.</summary>
    public const int MaxPixels = 1 << 27;
    private const int PixelsPerBatch = 1 << 22;
    private const int MaxSlotsPerBatch = 64;
    /// <summary>The pictures that a batch of partial frames reads, all together (two at least).</summary>
    private const long BytesPerBatch = 1 << 26;
    /// <summary>A frame that is quantized leaves its unchanged pixels transparent if that costs its palette no more than one of so many colours.</summary>
    private const int BlankFromColours = 16;
    private const int MaxLzwThreads = 1024;

    private readonly Accelerator _accelerator;
    private readonly GifEncoderKernels _kernels;
    private readonly ExactPaletteBuilder _globalBuilder;
    private readonly ExactPaletteBuilder _frameBuilder;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _prm;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _gstate;
    private readonly ColorQuantizerGpu _quantizer;
    private readonly StageBuffer<int> _fpal;
    private readonly StageBuffer<int> _finfo;
    private readonly FrameChangesGpu _changes;
    private readonly StageBuffer<int> _meta;
    private readonly StageBuffer<int> _slots, _paletteSlots;
    private readonly StageBuffer<byte> _cut;
    private readonly StageBuffer<byte> _idx;
    private readonly StageBuffer<byte> _seg;
    private readonly StageBuffer<int> _segInfo;
    private readonly StageBuffer<int> _segOff;
    private readonly StageBuffer<int> _hash;
    private readonly StageBuffer<int> _lzwState;
    private readonly StageBuffer<int> _payload;
    private readonly StageBuffer<int> _err;
    private readonly StageBuffer<byte> _stageIn;
    private readonly StageBuffer<byte> _stageOut;

    /// <summary>An encoder bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public GifEncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernels = new GifEncoderKernels(accelerator);
        _globalBuilder = new ExactPaletteBuilder(accelerator);
        _frameBuilder = new ExactPaletteBuilder(accelerator);
        _prm = accelerator.Allocate1D<int>(GifEncParam.Size);
        _gstate = accelerator.Allocate1D<int>(GifEncGlobal.Size);
        _quantizer = new ColorQuantizerGpu(accelerator);
        _fpal = new StageBuffer<int>(accelerator);
        _finfo = new StageBuffer<int>(accelerator);
        _changes = new FrameChangesGpu(accelerator);
        _meta = new StageBuffer<int>(accelerator);
        _slots = new StageBuffer<int>(accelerator);
        _paletteSlots = new StageBuffer<int>(accelerator);
        _cut = new StageBuffer<byte>(accelerator);
        _idx = new StageBuffer<byte>(accelerator);
        _seg = new StageBuffer<byte>(accelerator);
        _segInfo = new StageBuffer<int>(accelerator);
        _segOff = new StageBuffer<int>(accelerator);
        _hash = new StageBuffer<int>(accelerator);
        _lzwState = new StageBuffer<int>(accelerator);
        _payload = new StageBuffer<int>(accelerator);
        _err = new StageBuffer<int>(accelerator);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
    }

    // Kernels load lazily (awaited by EncodeCoreAsync, where every overload ends up): the constructor compiles nothing.
    private Task? _kernelsLoad;

    /// <summary>Load every kernel once, as one batch: one compiler-cache release for the whole codec (see KernelLoadBatch).</summary>
    private Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        await _kernels.EnsureKernelsAsync();
        await _globalBuilder.EnsureKernelsAsync();
        await _frameBuilder.EnsureKernelsAsync();
        await _quantizer.EnsureKernelsAsync(remap: false);
        await _changes.EnsureKernelsAsync();
    }

    /// <summary>
    /// Compile and load every kernel the encoder uses, so the first encode does not wait for them. The loads start together
    /// (a browser builds their pipelines side by side) and yield to the browser's event loop before each compile.
    /// </summary>
    public Task WarmUpAsync() => EnsureKernelsAsync();

    // ------------------------------------------------------------------
    // sizes
    // ------------------------------------------------------------------

    private sealed record Geometry(int Pixels, int Segments, int SegBound, int PayloadBound, int PayloadWords, int FramedBound);

    private static Geometry GeometryFor(int width, int height)
    {
        if (width <= 0 || width > 65535) throw new ArgumentOutOfRangeException(nameof(width), "GIF dimensions are 1..65535.");
        if (height <= 0 || height > 65535) throw new ArgumentOutOfRangeException(nameof(height), "GIF dimensions are 1..65535.");
        long px = (long)width * height;
        if (px > MaxPixels) throw new ArgumentOutOfRangeException(nameof(width), $"{width}x{height} exceeds the encoder's {MaxPixels} pixel limit.");
        return GeometryFor((int)px);
    }

    private static Geometry GeometryFor(int pixels)
    {
        int segPx = GifEncoderKernels.SegmentPixels;
        int segments = (pixels + segPx - 1) / segPx;
        // A code is at most 12 bits; a segment emits at most one code per pixel plus a clear per 4093 codes plus its own
        // framing codes (leading clear, trailing clear / end).
        long segBound = ((long)(segPx + segPx / 4093 + 3) * 12 + 7) / 8 + 8;
        long payloadBound = (((long)pixels + pixels / 4093 + 3L * segments) * 12 + 7) / 8 + 8;
        long framedBound = payloadBound + (payloadBound + 254) / 255 + 1;
        return new Geometry(pixels, segments, (int)segBound, (int)payloadBound, (int)(payloadBound / 4 + 2), (int)framedBound);
    }

    /// <summary>Upper bound on the encoded size of one picture.</summary>
    public static int GetMaxEncodedSize(int width, int height, GifEncodeOptions? options = null)
        => GetMaxEncodedSize(width, height, 1, options);

    /// <summary>Upper bound on the encoded size of an animation of <paramref name="frameCount"/> frames.</summary>
    public static int GetMaxEncodedSize(int width, int height, int frameCount, GifEncodeOptions? options = null)
    {
        if (frameCount <= 0 || frameCount > GifMeta.MaxFrames)
            throw new ArgumentOutOfRangeException(nameof(frameCount), $"1..{GifMeta.MaxFrames} frames.");
        var g = GeometryFor(width, height);
        // header + global table + loop extension, per frame (GCE 8 + descriptor 10 + local table 768 + min code size 1 + framed data), trailer
        long total = 13 + 768 + 19 + (long)frameCount * (8 + 10 + 768 + 1 + g.FramedBound) + 1;
        if (total > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(frameCount), "The encoded animation could exceed 2 GB.");
        return (int)total;
    }

    // ------------------------------------------------------------------
    // encode
    // ------------------------------------------------------------------

    /// <summary>
    /// Encode one RGBA8 picture that is already on the accelerator into a caller-owned output view. Only the file
    /// length (and a few metadata ints) cross to the host.
    /// </summary>
    /// <param name="rgba">Tightly packed RGBA8, rows top to bottom (<c>width * height * 4</c> bytes).</param>
    /// <param name="width">Picture width (1..65535).</param>
    /// <param name="height">Picture height (1..65535).</param>
    /// <param name="output">Receives the file; at least <see cref="GetMaxEncodedSize(int, int, GifEncodeOptions?)"/> bytes.</param>
    /// <param name="options">Palette size, dithering, alpha threshold; defaults when null.</param>
    /// <returns>The file length in bytes.</returns>
    public Task<int> EncodeAsync(
        ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height,
        ArrayView1D<byte, Stride1D.Dense> output, GifEncodeOptions? options = null)
        => EncodeAnimationAsync(rgba, width, height, 1, output, options);

    /// <summary>
    /// Encode <paramref name="frameCount"/> RGBA8 frames of the same size (stored back to back in
    /// <paramref name="rgbaFrames"/>) as an animated GIF into a caller-owned output view.
    /// </summary>
    /// <returns>The file length in bytes.</returns>
    public async Task<int> EncodeAnimationAsync(
        ArrayView1D<byte, Stride1D.Dense> rgbaFrames, int width, int height, int frameCount,
        ArrayView1D<byte, Stride1D.Dense> output, GifEncodeOptions? options = null)
    {
        options ??= new GifEncodeOptions();
        int max = GetMaxEncodedSize(width, height, frameCount, options);
        var geo = GeometryFor(width, height);
        Validate(options, frameCount);
        long needed = (long)geo.Pixels * 4 * frameCount;
        if (rgbaFrames.Length < needed)
            throw new ArgumentException($"rgba must hold {needed} bytes for {frameCount} frame(s) of {width}x{height}.", nameof(rgbaFrames));
        if (output.Length < max)
            throw new ArgumentException($"output must hold {max} bytes (GetMaxEncodedSize).", nameof(output));
        return await EncodeCoreAsync(rgbaFrames, width, height, frameCount, output, options);
    }

    private static void Validate(GifEncodeOptions o, int frames)
    {
        if (o.MaxColors < 2 || o.MaxColors > 256) throw new ArgumentOutOfRangeException(nameof(o), "MaxColors must be 2..256.");
        if (o.AlphaThreshold < 0 || o.AlphaThreshold > 256) throw new ArgumentOutOfRangeException(nameof(o), "AlphaThreshold must be 0..256.");
        if (!Enum.IsDefined(o.Dither)) throw new ArgumentOutOfRangeException(nameof(o), "Unknown dither mode.");
        if (o.LoopCount < -1 || o.LoopCount > 65535) throw new ArgumentOutOfRangeException(nameof(o), "LoopCount must be -1..65535.");
        if (o.FrameDelayMs < 0 || o.FrameDelayMs > 655350) throw new ArgumentOutOfRangeException(nameof(o), "FrameDelayMs must be 0..655350.");
        if (o.FrameDelaysMs != null)
        {
            if (o.FrameDelaysMs.Count != frames) throw new ArgumentException($"FrameDelaysMs has {o.FrameDelaysMs.Count} entries for {frames} frame(s).", nameof(o));
            foreach (var d in o.FrameDelaysMs)
                if (d < 0 || d > 655350) throw new ArgumentOutOfRangeException(nameof(o), "Frame delays must be 0..655350 ms.");
        }
        if (o.FrameDisposals != null)
        {
            if (o.FrameDisposals.Count != frames) throw new ArgumentException($"FrameDisposals has {o.FrameDisposals.Count} entries for {frames} frame(s).", nameof(o));
            foreach (var d in o.FrameDisposals)
                if (!Enum.IsDefined(d)) throw new ArgumentOutOfRangeException(nameof(o), "Unknown frame disposal.");
        }
    }

    /// <summary>How a frame is coded: with the colours of all its pixels, with the unchanged ones transparent, or both ways.</summary>
    [Flags]
    private enum Ways { Colours = 1, Blank = 2 }

    private async Task<int> EncodeCoreAsync(
        ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, int frames,
        ArrayView1D<byte, Stride1D.Dense> output, GifEncodeOptions o)
    {
        await EnsureKernelsAsync();
        int pixels = width * height;
        long frameBytes = (long)pixels * 4;

        // ---- which rectangle of each frame goes into the file (null: the whole canvas) ----
        FramePart[]? parts = frames == 1 || o.FullFrames || o.FrameDisposals != null ? null
            : await _changes.FindAsync(rgba, width, height, frames, o.AlphaThreshold);

        // ---- parameters, uploaded once (never rewritten while kernels are in flight) ----
        var prm = new int[GifEncParam.Size];
        prm[GifEncParam.Frames] = frames;
        prm[GifEncParam.Width] = width;
        prm[GifEncParam.Height] = height;
        prm[GifEncParam.MaxColors] = o.MaxColors;
        prm[GifEncParam.AlphaThreshold] = o.AlphaThreshold;
        prm[GifEncParam.Dither] = (int)o.Dither;
        prm[GifEncParam.LoopCount] = o.LoopCount;
        prm[GifEncParam.WantTrans] = parts != null && parts.Any(p => p.HasUnchanged) ? 1 : 0;
        prm[GifEncParam.Interlaced] = o.Interlaced ? 1 : 0;
        _prm.View.CopyFromCPU(ref prm[0], prm.Length);

        var meta = new int[frames * GifEncMeta.Stride];
        for (int f = 0; f < frames; f++)
        {
            int ms = o.FrameDelaysMs != null ? o.FrameDelaysMs[f] : o.FrameDelayMs;
            var box = parts != null ? parts[f].Box : new PixelBox(0, 0, width, height);
            int m = f * GifEncMeta.Stride;
            meta[m + GifEncMeta.Delay] = Math.Min(65535, (ms + 5) / 10);
            meta[m + GifEncMeta.Disposal] = parts != null ? (parts[f].Clear ? 2 : 1) : o.FrameDisposals == null ? -1 : o.FrameDisposals[f] switch
            {
                FrameDispose.Background => 2,
                FrameDispose.Previous => 3,
                _ => 1,
            };
            meta[m + GifEncMeta.X] = box.X0;
            meta[m + GifEncMeta.Y] = box.Y0;
            meta[m + GifEncMeta.Width] = box.Width;
            meta[m + GifEncMeta.Height] = box.Height;
        }
        var metaView = _meta.Ensure(meta.Length);
        metaView.SubView(0, meta.Length).CopyFromCPU(ref meta[0], meta.Length);

        var fpal = _fpal.Ensure((long)frames * 256);
        var finfo = _finfo.Ensure((long)frames * GifEncFrame.Stride);
        _gstate.View.MemSetToZero();

        // ---- palette: one exact palette for the whole animation if it fits ----
        var gb = _globalBuilder;
        gb.Reset();
        for (int f = 0; f < frames; f++) gb.ScanAlpha(rgba.SubView(f * frameBytes, frameBytes), pixels, o.AlphaThreshold);
        gb.SetLimit(o.MaxColors);
        for (int f = 0; f < frames; f++) gb.Insert(rgba.SubView(f * frameBytes, frameBytes), pixels, o.AlphaThreshold);
        gb.Finish();
        _kernels.PrepGlobal(gb.State, gb.Palette, _gstate.View, fpal, finfo, _prm.View, frames);
        await _accelerator.SynchronizeAsync();
        var g0 = await _gstate.View.SubView(0, GifEncGlobal.Size).CopyToHostAsync();
        bool transparent = g0[GifEncGlobal.AnimHasTrans] != 0;

        // ---- not exact: every frame gets its own exact-or-quantized palette ----
        var ways = new Ways[frames];
        var quantized = new bool[frames];
        if (g0[GifEncGlobal.Exact] == 0) await FindFramePalettesAsync(rgba, width, height, parts, o, transparent, ways, quantized);
        else
        {
            bool blank = transparent || g0[GifEncGlobal.Count] < o.MaxColors;
            for (int f = 0; f < frames; f++) ways[f] = Ways.Colours | (blank && parts != null && parts[f].HasUnchanged ? Ways.Blank : 0);
        }
        _kernels.Layout(_gstate.View, finfo, _prm.View, metaView, frames);
        _kernels.Header(output, _gstate.View, finfo, fpal, _prm.View);

        // ---- frames, in batches that bound the scratch memory ----
        var pacer = new LaunchPacer(_accelerator);
        var slots = new List<(int Frame, bool Blank)>();
        for (int from = 0, to; from < frames; from = to)
        {
            slots.Clear();
            int room = 0;
            for (to = from; to < frames; to++)
            {
                int most = Math.Max(room, meta[to * GifEncMeta.Stride + GifEncMeta.Width] * meta[to * GifEncMeta.Stride + GifEncMeta.Height]);
                int with = slots.Count + (ways[to] == (Ways.Colours | Ways.Blank) ? 2 : 1);
                bool fits = with <= MaxSlotsPerBatch && (long)with * most <= PixelsPerBatch && (parts == null || (to - from + 2) * frameBytes <= BytesPerBatch);
                if (to > from && !fits) break;
                if (ways[to].HasFlag(Ways.Colours)) slots.Add((to, false));
                if (ways[to].HasFlag(Ways.Blank)) slots.Add((to, true));
                room = most;
            }
            int count = slots.Count;
            var geo = GeometryFor(room);
            int segs = geo.Segments;
            var table = SlotTable(slots, meta, room, segs, parts == null ? o.AlphaThreshold : 128);
            var slotView = await _slots.EnsureDrainedAsync(table.Length);
            slotView.SubView(0, table.Length).CopyFromCPU(ref table[0], table.Length);

            var idx = await _idx.EnsureDrainedAsync((long)count * room);
            var seg = await _seg.EnsureDrainedAsync((long)count * segs * geo.SegBound);
            var segInfo = await _segInfo.EnsureDrainedAsync((long)count * segs);
            var segOff = await _segOff.EnsureDrainedAsync((long)count * segs);
            int chunk = Math.Min(MaxLzwThreads, count * segs);
            var hash = await _hash.EnsureDrainedAsync((long)chunk * GifEncoderKernels.HashSlots);
            var lzwState = await _lzwState.EnsureDrainedAsync((long)chunk * GifEncoderKernels.LzwStateInts);
            int lzwSteps = GifEncoderKernels.LzwSteps(room);
            var payload = await _payload.EnsureDrainedAsync((long)count * geo.PayloadWords);

            ArrayView1D<byte, Stride1D.Dense> source;
            if (parts == null) source = rgba.SubView(from * frameBytes, count * frameBytes);
            else
            {
                int first = Math.Max(0, from - 1);
                source = await _cut.EnsureDrainedAsync((long)count * room * 4);
                _kernels.Cut(rgba.SubView(first * frameBytes, (to - first) * frameBytes), source, metaView, slotView, count * room,
                    width, pixels, o.AlphaThreshold, first, 0);
            }
            _kernels.Map(source, idx, fpal, finfo, _prm.View, metaView, slotView, count * room);
            // Floyd-Steinberg only touches frames whose palette is quantized.
            for (int e = 0; e < count && o.Dither == GifDither.FloydSteinberg; e++)
            {
                int f = slots[e].Frame;
                if (!quantized[f]) continue;
                int w = meta[f * GifEncMeta.Stride + GifEncMeta.Width], h = meta[f * GifEncMeta.Stride + GifEncMeta.Height];
                var err = await _err.EnsureDrainedAsync((long)room * 3);
                for (int wave = 0; wave < w + 2 * (h - 1); wave++)
                {
                    _kernels.FsWave(source.SubView((long)e * room * 4, (long)room * 4), idx.SubView((long)e * room, room), err, fpal, finfo, metaView,
                        wave, f, parts == null ? o.AlphaThreshold : 128, o.Interlaced, h);
                    await pacer.LaunchedAsync();
                }
            }
            payload.SubView(0, (long)count * geo.PayloadWords).MemSetToZero();
            int totalSegs = count * segs;
            for (int s = 0; s < totalSegs; s += chunk)
            {
                // Resumable LZW: the hash tables are cleared in parallel, then bounded launches of LzwChunk pixels each.
                int threads = Math.Min(chunk, totalSegs - s);
                hash.SubView(0, (long)threads * GifEncoderKernels.HashSlots).MemSetToZero();
                _kernels.LzwInit(idx, seg, lzwState, finfo, slotView, s, geo.SegBound, threads);
                for (int step = 0; step < lzwSteps; step++)
                {
                    _kernels.LzwStep(idx, seg, segInfo, hash, finfo, slotView, lzwState, s, geo.SegBound, threads);
                    await pacer.LaunchedAsync();
                }
            }
            _kernels.SegOffsets(segInfo, segOff, slotView, count);
            _kernels.FrameOffsets(_gstate.View, finfo, slotView, count);
            _kernels.Gather(seg, segInfo, segOff, payload, slotView, geo.SegBound, geo.PayloadWords, totalSegs);
            _kernels.WritePrefix(output, finfo, fpal, _prm.View, metaView, slotView, count);
            _kernels.CopyFramed(output, finfo, payload, slotView, geo.PayloadWords, geo.FramedBound, checked(count * geo.FramedBound));
            // The next batch reuses the scratch buffers.
            await _accelerator.SynchronizeAsync();
        }

        _kernels.Trailer(output, _gstate.View);
        await _accelerator.SynchronizeAsync();
        var g1 = await _gstate.View.SubView(0, GifEncGlobal.Size).CopyToHostAsync();
        return g1[GifEncGlobal.TotalLen];
    }

    private static int[] SlotTable(IReadOnlyList<(int Frame, bool Blank)> slots, int[] meta, int room, int segments, int threshold)
    {
        var table = new int[GifEncSlot.First + slots.Count * GifEncSlot.Stride];
        table[GifEncSlot.Segments] = segments;
        table[GifEncSlot.Pixels] = room;
        table[GifEncSlot.Threshold] = threshold;
        for (int e = 0; e < slots.Count; e++)
        {
            int at = GifEncSlot.First + e * GifEncSlot.Stride, m = slots[e].Frame * GifEncMeta.Stride;
            table[at + GifEncSlot.Frame] = slots[e].Frame;
            table[at + GifEncSlot.Area] = meta[m + GifEncMeta.Width] * meta[m + GifEncMeta.Height];
            table[at + GifEncSlot.Blank] = slots[e].Blank ? 1 : 0;
        }
        return table;
    }

    /// <summary>
    /// A palette for each frame: all the colours of its rectangle if they fit, else those of its changed pixels if they do, else the best one that can be found. Says how
    /// to code each frame, and which ones are quantized.
    /// </summary>
    private async Task FindFramePalettesAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, FramePart[]? parts, GifEncodeOptions o, bool transparent,
        Ways[] ways, bool[] quantized)
    {
        int frames = ways.Length, pixels = width * height, opaqueColours = o.MaxColors - (transparent ? 1 : 0);
        long frameBytes = (long)pixels * 4;
        var fpal = _fpal.View;
        var finfo = _finfo.View;
        var fb = _frameBuilder;

        // two slots a frame, for the pixels of one at a time
        ArrayView1D<byte, Stride1D.Dense> cut = default;
        if (parts != null)
        {
            var table = new int[GifEncSlot.First + 2 * frames * GifEncSlot.Stride];
            table[GifEncSlot.Pixels] = pixels;
            for (int e = 0; e < 2 * frames; e++)
            {
                table[GifEncSlot.First + e * GifEncSlot.Stride + GifEncSlot.Frame] = e >> 1;
                table[GifEncSlot.First + e * GifEncSlot.Stride + GifEncSlot.Area] = parts[e >> 1].Box.Area;
                table[GifEncSlot.First + e * GifEncSlot.Stride + GifEncSlot.Blank] = e & 1;
            }
            _paletteSlots.Ensure(table.Length).SubView(0, table.Length).CopyFromCPU(ref table[0], table.Length);
            cut = _cut.Ensure(frameBytes);
        }
        // The frame's pixels, their number, and the alpha from which on they are opaque.
        (ArrayView1D<byte, Stride1D.Dense> Pixels, int Count, int Threshold) Source(int f, bool blank)
        {
            if (parts == null) return (rgba.SubView(f * frameBytes, frameBytes), pixels, o.AlphaThreshold);
            int first = Math.Max(0, f - 1), area = parts[f].Box.Area;
            _kernels.Cut(rgba.SubView(first * frameBytes, (f + 1 - first) * frameBytes), cut, _meta.View, _paletteSlots.View, area,
                width, pixels, o.AlphaThreshold, first, 2 * f + (blank ? 1 : 0));
            return (cut, area, 128);
        }
        void Exact(int f, bool blank, int limit, int trans)
        {
            var (view, count, threshold) = Source(f, blank);
            fb.Reset();
            fb.SetLimit(limit);
            fb.Insert(view, count, threshold);
            fb.Finish();
            _kernels.FramePalette(fb.State, fb.Palette, fpal, finfo, f, blank ? 2 : 1, trans, o.MaxColors);
        }

        for (int f = 0; f < frames; f++)
        {
            bool unchanged = parts != null && parts[f].HasUnchanged;
            Exact(f, false, opaqueColours, transparent ? 2 : unchanged ? 1 : 0);
            if (unchanged) Exact(f, true, o.MaxColors - 1, 2);
        }
        await _accelerator.SynchronizeAsync();
        var info = await finfo.SubView(0, (long)frames * GifEncFrame.Stride).CopyToHostAsync();
        for (int f = 0; f < frames; f++)
        {
            bool unchanged = parts != null && parts[f].HasUnchanged;
            int exact = info[f * GifEncFrame.Stride + GifEncFrame.Exact];
            if (exact == 1) ways[f] = Ways.Colours | (unchanged && info[f * GifEncFrame.Stride + GifEncFrame.Trans] >= 0 ? Ways.Blank : 0);
            else if (exact == 2) ways[f] = Ways.Blank;
            else
            {
                bool blank = unchanged && o.MaxColors >= BlankFromColours && (parts![f].Box.Area - parts[f].ChangedPixels) * 8L >= parts[f].Box.Area;
                ways[f] = blank ? Ways.Blank : Ways.Colours;
                quantized[f] = true;
                var (view, count, threshold) = Source(f, blank);
                var palette = await _quantizer.FindPaletteAsync([(view, 0)], count, 4, blank ? o.MaxColors - 1 : opaqueColours, threshold);
                _kernels.QuantPalette(_quantizer.Result, fpal, finfo, f, palette.Strength, transparent || blank);
            }
        }
    }

    // ------------------------------------------------------------------
    // Managed overloads
    // ------------------------------------------------------------------

    /// <summary>
    /// Encode one managed RGBA8 picture. Returns the file as a managed array (a terminal CPU sink; in a browser
    /// prefer the <see cref="TypedArray"/> overload).
    /// </summary>
    public Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, GifEncodeOptions? options = null)
        => EncodeAnimationAsync(rgba, width, height, 1, options);

    /// <summary>Encode managed RGBA8 frames (back to back) as an animated GIF. Returns the file as a managed array.</summary>
    public async Task<byte[]> EncodeAnimationAsync(ReadOnlyMemory<byte> rgbaFrames, int width, int height, int frameCount, GifEncodeOptions? options = null)
    {
        int max = GetMaxEncodedSize(width, height, frameCount, options);
        long needed = (long)width * height * 4 * frameCount;
        if (rgbaFrames.Length < needed)
            throw new ArgumentException($"rgba must hold {needed} bytes for {frameCount} frame(s) of {width}x{height}.", nameof(rgbaFrames));
        _stageIn.Ensure(needed);
        DeviceTransfer.Upload(_stageIn.View, rgbaFrames.Span.Slice(0, (int)needed));
        _stageOut.Ensure(max);
        int length = await EncodeAnimationAsync(_stageIn.View, width, height, frameCount, _stageOut.View, options);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, length);
    }

    // ------------------------------------------------------------------
    // TypedArray overloads (browser: bulk bytes stay in JS)
    // ------------------------------------------------------------------

    /// <summary>
    /// Encode one RGBA8 picture held in a JS typed array (browser accelerators only). The pixels go to the GPU with
    /// <c>CopyFromJS</c> and the file comes back as a JS <see cref="Uint8Array"/>; none of it enters the .NET heap.
    /// The caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, GifEncodeOptions? options = null)
        => EncodeAnimationAsync(rgba, width, height, 1, options);

    /// <summary>Encode RGBA8 frames (back to back) held in a JS typed array as an animated GIF (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAnimationAsync(TypedArray rgbaFrames, int width, int height, int frameCount, GifEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(rgbaFrames);
        int max = GetMaxEncodedSize(width, height, frameCount, options);
        long needed = (long)width * height * 4 * frameCount;
        long length = rgbaFrames.ByteLength;
        if (length < needed)
            throw new ArgumentException($"rgba must hold {needed} bytes for {frameCount} frame(s) of {width}x{height}.", nameof(rgbaFrames));
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, rgbaFrames);
        _stageOut.Ensure(max);
        int encoded = await EncodeAnimationAsync(_stageIn.View, width, height, frameCount, _stageOut.View, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, encoded);
    }

    /// <summary>Release kernel resources and buffers.</summary>
    public void Dispose()
    {
        _kernels.Dispose();
        _globalBuilder.Dispose();
        _frameBuilder.Dispose();
        _prm.Dispose();
        _gstate.Dispose();
        _quantizer.Dispose();
        _fpal.Dispose();
        _finfo.Dispose();
        _changes.Dispose();
        _meta.Dispose();
        _slots.Dispose();
        _paletteSlots.Dispose();
        _cut.Dispose();
        _idx.Dispose();
        _seg.Dispose();
        _segInfo.Dispose();
        _segOff.Dispose();
        _hash.Dispose();
        _lzwState.Dispose();
        _payload.Dispose();
        _err.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
    }
}
