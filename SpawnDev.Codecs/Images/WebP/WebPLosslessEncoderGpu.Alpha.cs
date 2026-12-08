// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// ALPH chunk encoder: the alpha plane of a lossy WebP (VP8X + ALPH + VP8). The plane is predicted by one of the four
// filters (none / horizontal / vertical / gradient, chosen by a cost estimate on the accelerator unless the caller asks
// for one), then either stored raw or compressed with the VP8L coder this class already is (a green-only image, no
// 5-byte VP8L header). Pre-processing is level 0: the plane is reproduced exactly. The output is the chunk PAYLOAD (header
// byte + data): a lossy encoder wraps it in "ALPH" + size + padding; WebPDecoderGpu.DecodeAlphaAsync reads it back.
//
// Three overloads, funnelling into the ArrayView1D one, like every entry point of this class.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.WebP.Lossless;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.WebP;

public sealed partial class WebPLosslessEncoderGpu
{
    /// <summary>From this effort on, <see cref="WebPAlphaFilter.Auto"/> encodes with every filter and keeps the smallest; below it a quick estimate picks.</summary>
    private const int AlphaExactFilterTrialQuality = 50;

    /// <summary>
    /// Upper bound on the size of the ALPH payload of a <paramref name="width"/> x <paramref name="height"/> plane, for sizing the
    /// output buffer of <see cref="EncodeAlphaAsync(ArrayView1D{byte, Stride1D.Dense}, int, int, ArrayView1D{byte, Stride1D.Dense}, WebPAlphaEncodeOptions?)"/>.
    /// </summary>
    public static int GetMaxAlphaEncodedSize(int width, int height)
    {
        ValidateSize(width, height);
        long size = 1 + (long)width * height; // a longer coded stream is replaced by the raw plane
        if (size > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "Plane is too large to encode.");
        return (int)size;
    }

    /// <summary>
    /// The four exact filter trials of an ALPH plane in LOCKSTEP on WebGPU in a browser: each trial on its own encoder
    /// (its own buffers and metadata), the four started together, so their host round trips overlap: one synchronize
    /// covers the four trials' queued kernels instead of one each. Each trial makes the choices it makes alone, so the
    /// chosen filter and the bytes are those of the one-trial-after-another loop. In a browser the interleaved
    /// continuations all run on the page's one thread; elsewhere the loop stays sequential (one stream, launches from
    /// one thread).
    /// </summary>
    // Measured 2026-11-22 (WebPAlphaLockstep_SameBytesAsOneTrialAtATime, same bytes on every plane, RTX 4070): WebGPU
    // lockstep 856 / 283 / 194 / 597 ms vs one at a time 1196 / 641 / 470 / 907 ms; Wasm 71.6 / 15.8 / 1.4 / 51.0 s vs
    // 70.6 / 16.0 / 1.4 / 51.1 s (no gain: Wasm kernels run on the page's thread, there is no round trip to overlap). So
    // WebGPU only. Tests force either path with LockstepAlphaTrialsOverride.
    internal bool LockstepAlphaTrials =>LockstepAlphaTrialsOverride ?? (OperatingSystem.IsBrowser() && _accelerator.AcceleratorType == AcceleratorType.WebGPU);

    /// <summary>Tests only: forces the lockstep on (true) or off (false); null = the default (WebGPU in a browser).</summary>
    internal static bool? LockstepAlphaTrialsOverride;

    // the encoders of trials 1..3 (trial 0 runs on this one); created on the first lockstep trial
    private WebPLosslessEncoderGpu[]? _trialEncoders;

    private async Task EncodeAlphaTrialsLockstepAsync(ArrayView1D<byte, Stride1D.Dense> plane, int width, int height, int quality,
        int maxSize, ArrayView1D<byte, Stride1D.Dense> output, int[] hostMeta)
    {
        if (_trialEncoders == null)
        {
            var made = new WebPLosslessEncoderGpu[3];
            for (int i = 0; i < 3; i++) made[i] = new WebPLosslessEncoderGpu(_accelerator);
            _trialEncoders = made;
        }
        foreach (var e in _trialEncoders) await e._kernels.EnsureKernelsAsync();
        // one region per trial: no trial writes where another reads
        var regions = await _alphaTrial.EnsureDrainedAsync(4L * maxSize);
        var runs = new Task<int[]>[4];
        for (int f = 0; f < 4; f++)
        {
            var enc = f == 0 ? this : _trialEncoders[f - 1];
            runs[f] = enc.AlphaTrialAsync(plane, width, height, quality, f, (int[])hostMeta.Clone(),
                regions.SubView((long)f * maxSize, maxSize));
        }
        var metas = await Task.WhenAll(runs);
        // the first minimum, in filter order, as the sequential loop keeps it
        int best = 0;
        for (int f = 1; f < 4; f++)
            if (metas[f][WebPEncMeta.PayloadLength] < metas[best][WebPEncMeta.PayloadLength]) best = f;
        hostMeta[WebPEncMeta.AlphaFilterRequest] = best;
        _meta.View.CopyFromCPU(metas[best]);
        int length = metas[best][WebPEncMeta.PayloadLength];
        if (metas[best][WebPEncMeta.Error] == 0 && length > 0)
            regions.SubView((long)best * maxSize + 1, length).CopyTo(output.SubView(1, length));
    }

    // One exact-choice trial with filter `filter`, on this encoder's own buffers; returns its metadata block.
    private async Task<int[]> AlphaTrialAsync(ArrayView1D<byte, Stride1D.Dense> plane, int width, int height, int quality,
        int filter, int[] hostMeta, ArrayView1D<byte, Stride1D.Dense> into)
    {
        int n = width * height;
        var meta = _meta.View;
        var rowCost = _rowCost.Ensure(4L * height);
        hostMeta[WebPEncMeta.AlphaFilterRequest] = filter;
        var job = new StreamJob(width, height, quality, a => _kernels.AlphaToArgb(plane, a, meta, n), Plane: true,
            AfterMeta: () => _kernels.AlphaPickFilter(plane, rowCost, meta, height));
        await EncodeStreamAsync(job, hostMeta, into);
        await _accelerator.SynchronizeAsync();
        return await meta.CopyToHostAsync();
    }

    /// <summary>
    /// Encode an alpha plane that is already on the accelerator into an ALPH chunk payload in a caller-owned view. Only
    /// scalars cross to the host.
    /// </summary>
    /// <param name="alpha">One byte per pixel, rows top to bottom, at least width x height bytes.</param>
    /// <param name="width">Width in pixels (1..16384).</param>
    /// <param name="height">Height in pixels (1..16384).</param>
    /// <param name="output">Receives the payload; at least <see cref="GetMaxAlphaEncodedSize"/> bytes.</param>
    /// <param name="options">Encoder options (null = defaults).</param>
    /// <returns>The length of the payload in <paramref name="output"/>.</returns>
    public async Task<int> EncodeAlphaAsync(
        ArrayView1D<byte, Stride1D.Dense> alpha, int width, int height,
        ArrayView1D<byte, Stride1D.Dense> output, WebPAlphaEncodeOptions? options = null)
    {
        ValidateSize(width, height);
        options ??= new WebPAlphaEncodeOptions();
        if (options.Quality < 0 || options.Quality > 100) throw new ArgumentOutOfRangeException(nameof(options), "Quality must be 0..100.");
        if (!Enum.IsDefined(options.Filter)) throw new ArgumentOutOfRangeException(nameof(options), "Unknown alpha filter.");
        long pixels = (long)width * height;
        if (alpha.Length < pixels)
            throw new ArgumentException($"alpha must hold {pixels} bytes for {width}x{height}.", nameof(alpha));
        int maxSize = GetMaxAlphaEncodedSize(width, height);
        if (output.Length < maxSize)
            throw new ArgumentException($"output must hold {maxSize} bytes (GetMaxAlphaEncodedSize) for {width}x{height}.", nameof(output));
        await _kernels.EnsureKernelsAsync();
        if (options.Method != null || options.AlphaQuality < 100)
        {
            if (options.Method is < 0 or > 6) throw new ArgumentOutOfRangeException(nameof(options), "Method must be 0..6.");
            if (options.AlphaQuality is < 0 or > 100) throw new ArgumentOutOfRangeException(nameof(options), "AlphaQuality must be 0..100.");
            // libwebp 1.6.0's EncodeAlpha: alpha_filtering 0 none, 1 fast, 2 best
            int filtering = options.Filter switch
            {
                WebPAlphaFilter.None => 0,
                WebPAlphaFilter.Fast => 1,
                WebPAlphaFilter.Auto => 2,
                _ => throw new ArgumentOutOfRangeException(nameof(options),
                    "With Method or AlphaQuality set the filter is libwebp's alpha_filtering: None, Fast or Auto (best)."),
            };
            _libwebpExact ??= await Vp8lEncoderGpu.CreateAsync(_accelerator);
            return await _libwebpExact.EncodeAlphAsync(alpha, width, height, options.Method ?? 4, options.AlphaQuality, filtering,
                options.Compress ? 1 : 0, output);
        }

        var hostMeta = new int[WebPEncMeta.Size];
        // the coded stream may use at most the raw size (1 header byte + the plane): longer, and the plane is stored raw instead
        hostMeta[WebPEncMeta.OutputCapacity] = 1 + width * height;
        hostMeta[WebPEncMeta.PayloadStart] = 1; // after the ALPH header byte
        hostMeta[WebPEncMeta.AlphaFilterRequest] = (int)options.Filter;
        hostMeta[WebPEncMeta.Width] = width;
        hostMeta[WebPEncMeta.Height] = height;

        int n = (int)pixels;
        var meta = _meta.View;
        var plane = alpha;
        // the filter costs (4 x height), or first the flags of the fast filter map
        var rowCost = _rowCost.Ensure(Math.Max(4L * height, WebPEncodeKernels.AlphaFastBinsInts));

        if (!options.Compress)
        {
            // a prediction filter cannot make a stored plane smaller: Auto means None here
            if (options.Filter == WebPAlphaFilter.Auto) hostMeta[WebPEncMeta.AlphaFilterRequest] = (int)WebPAlphaFilter.None;
            meta.CopyFromCPU(hostMeta);
            _kernels.AlphaPickFilter(plane, rowCost, meta, height);
            _kernels.AlphaRaw(plane, output, meta, n);
            _kernels.FinalizeAlpha(output, meta, 1);
        }
        else
        {
            var job = new StreamJob(width, height, options.Quality, a => _kernels.AlphaToArgb(plane, a, meta, n), Plane: true,
                AfterMeta: () => _kernels.AlphaPickFilter(plane, rowCost, meta, height));
            // the filters to encode with, keeping the smallest stream (null: one encode, the requested or estimated filter)
            int[]? trials = null;
            if (options.Filter == WebPAlphaFilter.Fast)
            {
                // libwebp GetFilterMap (WEBP_FILTER_FAST): the filter (None for <= 16 values, else WebPEstimateBestFilter), and
                // None tried too above effort level 3 or 192 values; libwebp tries the filters in order, keeping a strictly
                // smaller stream (a tie keeps None)
                hostMeta[WebPEncMeta.AlphaFastEffort] = options.FilterEffort ?? options.Quality / 8;
                meta.CopyFromCPU(hostMeta);
                _kernels.AlphaFastFilterMap(plane, rowCost.SubView(0, WebPEncodeKernels.AlphaFastBinsInts), meta, height);
                await _accelerator.SynchronizeAsync();
                var map = await meta.CopyToHostAsync();
                int estimated = map[WebPEncMeta.AlphaFilter];
                hostMeta[WebPEncMeta.AlphaFilterRequest] = estimated;
                if (map[WebPEncMeta.AlphaFastTryNone] != 0 && estimated != 0) trials = new[] { 0, estimated };
            }
            else if (options.Filter == WebPAlphaFilter.Auto && options.ExactFilterChoice && options.Quality >= AlphaExactFilterTrialQuality)
            {
                trials = new[] { 0, 1, 2, 3 };
            }
            if (trials != null)
            {
                // Exact choice: encode with each filter and keep the smallest stream. The estimate the filter pick kernel makes
                // (used below this effort) cannot see LZ77 runs, which decide masks and flat areas.
                // The trials write into the two halves of _alphaTrial, which take turns: a trial always goes to the half that
                // does NOT hold the best stream so far, so the winner is kept as it was written and copied (on the device) into
                // the caller's buffer, instead of being encoded a fifth time (it used to be: four measuring passes with a
                // capacity of 0, then the winner again). The encoder is deterministic, so the kept stream is the one a re-encode
                // would write. The caller's buffer only ever receives the final payload: nothing of a longer trial lands past
                // it (WebPLosslessEncoderGpu_Alpha_ArrayViewOverload_WritesOnlyThePayload). A stream that overflows its 1 + n
                // capacity still counts every byte (and flags the overflow), so the lengths compare as before; such a winner is
                // replaced by the raw plane below.
                if (LockstepAlphaTrials && trials.Length == 4)
                {
                    await EncodeAlphaTrialsLockstepAsync(plane, width, height, options.Quality, maxSize, output, hostMeta);
                }
                else
                {
                var trialHalves = await _alphaTrial.EnsureDrainedAsync(2L * maxSize);
                int bestFilter = 0;
                int bestLength = int.MaxValue;
                int bestIn = 1;           // the half holding the best stream; the first trial goes to half 0
                int[]? bestMeta = null;
                foreach (int f in trials)
                {
                    int into = 1 - bestIn;
                    hostMeta[WebPEncMeta.AlphaFilterRequest] = f;
                    await EncodeStreamAsync(job, hostMeta, trialHalves.SubView((long)into * maxSize, maxSize));
                    await _accelerator.SynchronizeAsync();
                    var trial = await meta.CopyToHostAsync();
                    if (trial[WebPEncMeta.PayloadLength] < bestLength)
                    {
                        bestLength = trial[WebPEncMeta.PayloadLength];
                        bestFilter = f;
                        bestIn = into;
                        bestMeta = trial;
                    }
                }
                hostMeta[WebPEncMeta.AlphaFilterRequest] = bestFilter;
                // the winner's meta block (its filter, payload length, overflow flag) back on the device for FinalizeAlpha
                meta.CopyFromCPU(bestMeta!);
                if (bestMeta![WebPEncMeta.Error] == 0 && bestLength > 0)
                    trialHalves.SubView((long)bestIn * maxSize + 1, bestLength).CopyTo(output.SubView(1, bestLength));
                }
            }
            else
            {
                await EncodeStreamAsync(job, hostMeta, output);
            }
            _kernels.FinalizeAlpha(output, meta, 0);
            await _accelerator.SynchronizeAsync();
            var m = await meta.CopyToHostAsync();
            if (m[WebPEncMeta.Error] != 0 || m[WebPEncMeta.Total] >= 1 + pixels)
            {
                // the coder did not beat storing the plane (its stream overflowed the raw size): method 0, like libwebp
                // stored raw, a filter only costs the decoder time: an automatic choice becomes None (an explicit one is honoured)
                if (options.Filter is WebPAlphaFilter.Auto or WebPAlphaFilter.Fast) meta.SubView(WebPEncMeta.AlphaFilter, 1).CopyFromCPU(new[] { 0 });
                _kernels.AlphaRaw(plane, output, meta, n);
                _kernels.FinalizeAlpha(output, meta, 1);
            }
        }
        await _accelerator.SynchronizeAsync();

        var result = await meta.CopyToHostAsync();
        if (result[WebPEncMeta.Error] != 0 || result[WebPEncMeta.Total] > output.Length)
            throw new InvalidOperationException(
                $"ALPH encode overflowed the output buffer (needed {result[WebPEncMeta.Total]} bytes, GetMaxAlphaEncodedSize said {maxSize}).");
        return result[WebPEncMeta.Total];
    }

    /// <summary>Tests only: libwebp's fast filter map of a plane, on the accelerator (the filter, try None too, distinct values).</summary>
    internal async Task<(int Filter, bool TryNone, int Colors)> AlphaFastFilterMapAsync(
        ArrayView1D<byte, Stride1D.Dense> alpha, int width, int height, int effort)
    {
        ValidateSize(width, height);
        await _kernels.EnsureKernelsAsync();
        var hostMeta = new int[WebPEncMeta.Size];
        hostMeta[WebPEncMeta.Width] = width;
        hostMeta[WebPEncMeta.Height] = height;
        hostMeta[WebPEncMeta.AlphaFastEffort] = effort;
        var meta = _meta.View;
        meta.CopyFromCPU(hostMeta);
        var bins = _rowCost.Ensure(Math.Max(4L * height, WebPEncodeKernels.AlphaFastBinsInts));
        _kernels.AlphaFastFilterMap(alpha, bins.SubView(0, WebPEncodeKernels.AlphaFastBinsInts), meta, height);
        await _accelerator.SynchronizeAsync();
        var m = await meta.CopyToHostAsync();
        return (m[WebPEncMeta.AlphaFilter], m[WebPEncMeta.AlphaFastTryNone] != 0, m[WebPEncMeta.AlphaFastColors]);
    }

    /// <summary>
    /// Encode a managed alpha plane. Returns the ALPH payload as a managed array (a terminal CPU sink; in a browser prefer
    /// the <see cref="TypedArray"/> overload).
    /// </summary>
    public async Task<byte[]> EncodeAlphaAsync(ReadOnlyMemory<byte> alpha, int width, int height, WebPAlphaEncodeOptions? options = null)
    {
        ValidateSize(width, height);
        long needed = (long)width * height;
        if (alpha.Length < needed) throw new ArgumentException($"alpha must hold {needed} bytes for {width}x{height}.", nameof(alpha));
        _stageIn.Ensure(needed);
        DeviceTransfer.Upload(_stageIn.View, alpha.Span.Slice(0, (int)needed));
        _stageOut.Ensure(GetMaxAlphaEncodedSize(width, height));
        int length = await EncodeAlphaAsync(_stageIn.View, width, height, _stageOut.View, options);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, length);
    }

    /// <summary>
    /// Encode an alpha plane held in a JS typed array (browser accelerators only). The bytes go to the GPU with
    /// <c>CopyFromJS</c> and the payload comes back as a JS <see cref="Uint8Array"/>; none of it enters the .NET heap.
    /// The caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAlphaAsync(TypedArray alpha, int width, int height, WebPAlphaEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(alpha);
        ValidateSize(width, height);
        long needed = (long)width * height;
        if (alpha.ByteLength < needed) throw new ArgumentException($"alpha must hold {needed} bytes for {width}x{height}.", nameof(alpha));
        _stageIn.Ensure(needed);
        DeviceTransfer.Upload(_stageIn.View, alpha);
        _stageOut.Ensure(GetMaxAlphaEncodedSize(width, height));
        int length = await EncodeAlphaAsync(_stageIn.View, width, height, _stageOut.View, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, length);
    }
}
