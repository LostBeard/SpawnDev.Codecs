// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The passes of the lossy encoder over a picture, libwebp's two main loops (frame_enc.c):
//
//   VP8EncTokenLoop  methods 3 to 6: every pass makes the decisions of the method, records the tokens and refreshes the
//                    probabilities about eight times on the way; the last pass's tokens are the file.
//   VP8EncLoop       methods 0 to 2, and all with LowMemory: StatLoop's passes only count, then one pass codes with the
//                    probabilities they gave. The statistics passes make plain rate-distortion decisions for methods 3 to 6 and
//                    when a target is searched; otherwise those of methods 0 to 2, which are the coding pass's, so the last
//                    statistics pass is the coding pass here (its first macroblocks alone are counted for method 0).
//
// With a target size or PSNR each pass's result gives the quality of the next (ComputeNextQ: a secant search). That needs a
// read back a pass; everything else stays on the accelerator.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using M = SpawnDev.Codecs.Images.WebP.Lossy.WebPLossyEncMeta;

namespace SpawnDev.Codecs.Images.WebP.Lossy;

public sealed partial class WebPLossyEncoderGpu
{
    // the sums of a pass and the probabilities at its end; loaded with the first encode that needs them
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _passEnd = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _tokenCost = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _tokenCostSum = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int, int> _nextPartition = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int> _filterStore = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<double>, int> _filterTry = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<double>, ArrayView<double>, int> _filterSum = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<double>> _filterChoose = null!;
    private Task? _passLoad, _partitionLoad, _filterLoad;
    private readonly StageBuffer<byte> _recon;             // autofilter: the coded macroblocks
    private readonly StageBuffer<double> _filterScores, _filterSums;

    private async Task EnsureOptionKernelsAsync(WebPLossyEncodeOptions o)
    {
        var a = _accelerator;
        if (o.Method <= 2) await EnsureRdNoneKernelsAsync();
        if (!o.UsesTokenLoop) await EnsureSortKernelsAsync();
        if (o.Method == 5) await EnsureSimpleQuantizeKernelAsync();
        if (o.Method >= 6) await EnsureTrellisAllKernelsAsync();
        if (o.TargetSize > 0 || o.TargetPsnr > 0 || (o.Method >= 3 && o.LowMemory))
            await KernelLoadBatch.Once(ref _passLoad, a,
                async () => _passEnd = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(WebPLossyPassKernels.PassEndKernel),
                async () => _tokenCost = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(WebPLossyPassKernels.TokenCostKernel),
                async () => _tokenCostSum = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(WebPLossyPassKernels.TokenCostSumKernel));
        if (o.WrittenPartitions > 1)
            await KernelLoadBatch.Once(ref _partitionLoad, a,
                async () => _nextPartition = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int, int>(WebPLossyFinishKernel.NextPartitionKernel));
        if (o.AutoFilter)
            await KernelLoadBatch.Once(ref _filterLoad, a,
                async () => _filterStore = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int>(WebPLossyFilterSearchKernels.StoreKernel),
                async () => { using (F64EmulationScope.Use(F64EmulationMode.Ieee)) _filterTry = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<double>, int>(WebPLossyFilterSearchKernels.TryKernel); },
                async () => { using (F64EmulationScope.Use(F64EmulationMode.Ieee)) _filterSum = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<double>, ArrayView<double>, int>(WebPLossyFilterSearchKernels.SumKernel); },
                async () => { using (F64EmulationScope.Use(F64EmulationMode.Ieee)) _filterChoose = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<double>>(WebPLossyFilterSearchKernels.ChooseKernel); });
    }

    /// <summary>PassStats, InitPassStats and ComputeNextQ: the quality of the passes.</summary>
    private sealed class PassSearch
    {
        private readonly float _min, _max;
        private readonly double _target;
        private bool _first = true;
        private float _step = 10f, _lastQuality;
        private double _lastValue;

        /// <summary>Whether a target is searched, and whether it is a size.</summary>
        public readonly bool On, BySize;

        /// <summary>The quality of the next pass.</summary>
        public float Quality { get; private set; }

        /// <summary>DQ_LIMIT: the last step was too small to go on.</summary>
        public bool Converged => Math.Abs((double)_step) <= 0.4;

        public PassSearch(WebPLossyEncodeOptions o)
        {
            On = o.TargetSize > 0 || o.TargetPsnr > 0;
            BySize = o.TargetSize > 0;
            _min = o.MinQuality; _max = o.MaxQuality;
            _target = BySize ? o.TargetSize : o.TargetPsnr;
            Quality = _lastQuality = Clamp(o.Quality, _min, _max);
        }

        public void Next(double value)
        {
            float step;
            if (_first)
            {
                step = value > _target ? -_step : _step;
                _first = false;
            }
            else if (value != _lastValue)
            {
                double slope = (_target - value) / (_lastValue - value);
                step = (float)(slope * (float)(_lastQuality - Quality));
            }
            else step = 0f;
            _step = Clamp(step, -30f, 30f);
            _lastQuality = Quality;
            _lastValue = value;
            Quality = Clamp((float)(Quality + _step), _min, _max);
        }

        private static float Clamp(float v, float min, float max) => v < min ? min : v > max ? max : v;
    }

    private enum Decisions { Distortion, RateDistortion, Trellis, TrellisAll }

    private static Decisions DecisionsOf(int method) =>
        method >= 6 ? Decisions.TrellisAll : method == 5 ? Decisions.Trellis : method >= 3 ? Decisions.RateDistortion : Decisions.Distortion;

    // meta[lo], meta[lo + 1] as one number; GetPSNR; HEADER_SIZE_ESTIMATE
    private static ulong Sum64(int[] meta, int lo) => ((ulong)(uint)meta[lo + 1] << 32) | (uint)meta[lo];
    private static double Psnr(ulong error, ulong samples) => error > 0 && samples > 0 ? 10.0 * Math.Log10(255.0 * 255.0 * samples / error) : 99;
    private const int HeaderSizeEstimate = 12 + 8 + 10;

    /// <summary>The partition 0 bits of a pass: the macroblocks' and the segment header's.</summary>
    private static ulong Partition0Bits(int[] meta) => Sum64(meta, M.SizeP0Lo) + (uint)meta[M.SegmentHdrSize];

    /// <summary>VP8EncTokenLoop up to its last pass. The meta block after it, or null when a buffer was too small (it has grown: start over).</summary>
    private async Task<int[]?> TokenLoopAsync(Layout l, WebPLossyEncodeOptions o, bool alphaPlanePresent)
    {
        var search = new PassSearch(o);
        int maxI4 = o.MaxI4HeaderBits, left = o.Passes;
        for (bool first = true; ; first = false)
        {
            left--;
            bool last = search.Converged || left == 0 || maxI4 == 0;
            await StartPassAsync(l, o, alphaPlanePresent, first, search.Quality, l.MbCount, ownSlot: false, maxI4, resetStatistics: first || last, WebPLossyFinalProbas.Tokens);
            await RunPassAsync(l, o, DecisionsOf(o.Method), l.MbCount, l.MbCount, refresh: true, keepPicture: last && o.AutoFilter);
            var m = await ReadPassAsync(l);
            if (m == null) return null;
            ulong header = Partition0Bits(m);
            bool overflow = maxI4 > 0 && header > Partition0SizeLimit;
            if (last && !overflow) return m;
            double value;
            if (search.BySize)
            {
                // FinalizeTokenProbas and VP8EstimateTokenSize: the size with the probabilities the file would get
                int chunks = (m[M.TokenCount] + WebPLossyPassKernels.CostChunk - 1) / WebPLossyPassKernels.CostChunk;
                var sums = _tp.Ensure(Math.Max(1, chunks));
                _passEnd(1, _mbRecs.View, _state.View, _meta.View, _tables.View, WebPLossyPassKernels.TokenProbas);
                if (chunks > 0) _tokenCost(chunks, _state.View, _meta.View, _tables.View, _tokens.View, sums);
                _tokenCostSum(1, _meta.View, sums, chunks);
                await _accelerator.SynchronizeAsync();
                var cost = await _meta.View.SubView(M.CostLo, 2).CopyToHostAsync();
                value = ((Sum64(cost, 0) + header + 1024) >> 11) + HeaderSizeEstimate;
            }
            else value = Psnr(Sum64(m, M.DistoLo), (ulong)l.MbCount * 384);
            if (overflow)
            {
                left++;
                maxI4 >>= 1;   // strengthen the header bit limitation and do the pass again
            }
            else if (search.On) search.Next(value);
        }
    }

    /// <summary>VP8EncLoop: StatLoop's passes, then the coding pass (see the file header). The meta block after it, or null: start over.</summary>
    private async Task<int[]?> EncodeLoopAsync(Layout l, WebPLossyEncodeOptions o, bool alphaPlanePresent)
    {
        var search = new PassSearch(o);
        int maxI4 = o.MaxI4HeaderBits, left = o.Passes;
        int sample = StatsEnd(o.Method, l.MbCount, search.On);
        if (o.Method <= 2 && !search.On)
        {
            // These decisions count no mode bits, so without a segment header StatLoop takes a pass for a failed one: it ends, and the coding
            // pass has that pass's parameters. The filter strength among them comes from the sharpness of the pass before.
            bool ended = o.Segments == 1;
            for (bool first = true; ; first = false)
            {
                left--;
                bool last = left == 0 || maxI4 == 0 || ended;
                await StartPassAsync(l, o, alphaPlanePresent, first, search.Quality, sample, ownSlot: true, maxI4, resetStatistics: first, WebPLossyFinalProbas.StatLoop);
                await RunPassAsync(l, o, Decisions.Distortion, last ? l.MbCount : sample, sample, refresh: false, keepPicture: last && o.AutoFilter);
                var m = await ReadPassAsync(l);
                if (m == null || last) return m;
                if (m[M.SegmentHdrSize] == 0)
                {
                    ended = true;
                    _meta.View.SubView(M.FilterSharpness, 1).CopyFromCPU(new[] { first ? 0 : o.FilterSharpness });
                }
            }
        }
        for (bool first = true; ; first = false)
        {
            left--;
            bool last = search.Converged || left == 0 || maxI4 == 0;
            await StartPassAsync(l, o, alphaPlanePresent, first, search.Quality, sample, ownSlot: true, maxI4, resetStatistics: first, WebPLossyFinalProbas.Done);
            await RunPassAsync(l, o, Decisions.RateDistortion, sample, sample, refresh: false, keepPicture: false);
            if (search.BySize) _passEnd(1, _mbRecs.View, _state.View, _meta.View, _tables.View, WebPLossyPassKernels.SkipProba | WebPLossyPassKernels.TokenProbas);
            var m = await ReadPassAsync(l);
            if (m == null) return null;
            ulong header = Partition0Bits(m);
            if (maxI4 > 0 && header > Partition0SizeLimit)
            {
                left++;
                maxI4 >>= 1;
                continue;
            }
            if (last) break;
            if (search.On)
            {
                ulong size = Sum64(m, M.RateLo) + Sum64(m, M.SizeP0Lo) + Sum64(m, M.CostLo);
                search.Next(search.BySize ? ((size + header + 1024) >> 11) + HeaderSizeEstimate : Psnr(Sum64(m, M.DistoLo), (ulong)sample * 384));
                if (search.Converged) break;
            }
        }
        // the probabilities, if the search has not made them, and what the coding pass decides with
        _passEnd(1, _mbRecs.View, _state.View, _meta.View, _tables.View,
            (search.BySize ? 0 : WebPLossyPassKernels.SkipProba | WebPLossyPassKernels.TokenProbas) | WebPLossyPassKernels.LevelCosts | WebPLossyPassKernels.StartCoding);
        await RunPassAsync(l, o, DecisionsOf(o.Method), l.MbCount, 0, refresh: false, keepPicture: o.AutoFilter);
        return await ReadPassAsync(l);
    }

    /// <summary>
    /// The macroblocks StatLoop's passes look at: method 0 probes the first quarter (50 in pictures of at most 200), method 3 the first
    /// half (100), the others and every search all of them.
    /// </summary>
    private static int StatsEnd(int method, int mbCount, bool search)
    {
        if (search || method is not (0 or 3)) return mbCount;
        int count = method == 3 ? (mbCount > 200 ? mbCount >> 1 : 100) : mbCount > 200 ? mbCount >> 2 : 50;
        return Math.Min(count, mbCount);
    }

    /// <summary>
    /// SetLoopParams, for the first pass after the analysis of the picture. The accelerator must have finished the pass before
    /// (<see cref="ReadPassAsync"/>): the host writes the pass's settings and quantizers.
    /// </summary>
    private async Task StartPassAsync(Layout l, WebPLossyEncodeOptions o, bool alphaPlanePresent, bool first, float quality, int statsEnd, bool ownSlot,
        int maxI4HeaderBits, bool resetStatistics, WebPLossyFinalProbas finalProbabilities)
    {
        var pass = new int[M.PassInts];
        pass[M.StatsEnd - M.Pass] = statsEnd;
        pass[M.OwnSlot - M.Pass] = ownSlot ? 1 : 0;
        pass[M.PassMaxI4HeaderBits - M.Pass] = maxI4HeaderBits;
        pass[M.ResetStatistics - M.Pass] = resetStatistics ? 1 : 0;
        pass[M.FinalProbabilities - M.Pass] = (int)finalProbabilities;
        var state = _state.View;
        if (first)
        {
            var hostMeta = HostMeta(l, o, _tokenCapacity);
            hostMeta[M.AlphaPlanePresent] = alphaPlanePresent ? 1 : 0;
            hostMeta[M.RowTokenCap] = _rowTokenCapacity;
            hostMeta[M.WinReplayAll] = ReplayAllStatistics ? 1 : 0;
            pass.CopyTo(hostMeta, M.Pass);
            _meta.View.CopyFromCPU(hostMeta);
            if (PoisonScratch is byte poison)
            {
                // tests only: every byte of the working buffers is garbage before the encode writes them, so a stage that
                // reads what this encode never wrote gives different bytes for different garbage (the RX 590 in Chrome
                // WebGPU wrote a different file every encode, 2026-11-23)
                _work.View.MemSet(poison); state.MemSet(poison); _mbRecs.View.MemSet(poison);
                _tokens.View.MemSet(poison); _rowTokens.View.MemSet(poison); _scratch.View.MemSet(poison);
            }
            // ResetBoundaryPredictions: the border row / column of the 4x4 mode map is B_DC_PRED (0); the analysis writes the rest.
            _work.View.SubView(0, l.PredsSize).MemSetToZero();
            state.SubView(l.StWin, 2 * WebPLossySetupKernel.ProbaCount).MemSetToZero();   // the window statistics (WindowApplyKernel re-zeroes them)
            var yuv = _yuv.View;
            _analysis(l.MbCount, yuv.SubView(0, (long)l.Width * l.Height), yuv.SubView(l.YuvU, (long)l.Cw * l.Ch), yuv.SubView(l.YuvV, (long)l.Cw * l.Ch),
                yuv.SubView(l.YuvA, (long)l.Width * l.Height), _mbRecs.View, _work.View, _meta.View);
            _setup(1, _mbRecs.View, _meta.View, _tables.View, state.SubView(l.StCoeffs, WebPLossySetupKernel.ProbaCount));
            if (o.EmulateJpegSize)
            {
                // the quantizers depend on how hard the picture is to compress
                await _accelerator.SynchronizeAsync();
                _complexity = (await _meta.View.SubView(M.Alpha, 1).CopyToHostAsync())[0];
            }
        }
        else _meta.View.SubView(M.Pass, M.PassInts).CopyFromCPU(pass);
        _qTable.View.CopyFromCPU(WebPLossyEncTables.BuildQuantTable(quality, o.SnsStrength, o.EmulateJpegSize ? _complexity : null));
        _pass(1, _mbRecs.View, _meta.View, _tables.View, _qTable.View,
            state.SubView(l.StCoeffs, WebPLossySetupKernel.ProbaCount), state.SubView(l.StStats, WebPLossySetupKernel.ProbaCount),
            state.SubView(l.StLevelCost, WebPLossySetupKernel.LevelCostCount));
        await TraceAsync("analysis + setup", null);
        Phase("pre-RD queued");
    }

    private int _complexity;   // enc->alpha of the picture

    /// <summary>The end of a pass: waits, checks, reads the meta block. Null: a buffer was too small and is larger now.</summary>
    private async Task<int[]?> ReadPassAsync(Layout l)
    {
        var clock = System.Diagnostics.Stopwatch.StartNew();
        await _accelerator.SynchronizeAsync();
        LastRdLoopDrainMs = clock.Elapsed.TotalMilliseconds;
        Phase("RD loop + drain");
        var m = await _meta.View.CopyToHostAsync();
        Phase("meta readback");
        switch ((WebPLossyEncError)m[M.Error])
        {
            case WebPLossyEncError.None: return m;
            case WebPLossyEncError.TokenBufferTooSmall: _tokenCapacity = (long)(m[M.TokenCount] * 1.25) + 1024; return null;
            case WebPLossyEncError.RowTokenBufferTooSmall: _rowTokenCapacity *= 2; return null;
            case var error: throw new InvalidOperationException($"lossy WebP encode failed: {error}");
        }
    }

    /// <summary>With <see cref="Trace"/> or <see cref="StageDump"/>: waits and reports the step; else counts the launch for the pacer.</summary>
    private async ValueTask TraceAsync(string step, LaunchPacer? pacer)
    {
        if (Trace == null && StageDump == null)
        {
            if (pacer != null) await pacer.LaunchedAsync();
            return;
        }
        await _accelerator.SynchronizeAsync();
        Trace?.Invoke(step);
        if (StageDump != null) await StageDump(this, step);
    }

    /// <summary>
    /// One pass over the first <paramref name="count"/> macroblocks as a wavefront (WebPLossyEncodeRowKernel.Stages.cs), in windows between
    /// which the probabilities or the counting change. <paramref name="refresh"/>: VP8EncTokenLoop refreshes the probabilities before
    /// macroblock maxCount, then every maxCount + 1 macroblocks (`if (--cnt &lt; 0)`, cnt starting at maxCount). Otherwise nothing changes on the
    /// way, but only the macroblocks before <paramref name="statsEnd"/> are counted. Each stage runs once per diagonal d = x + 2y of a
    /// window, a group per macroblock. <paramref name="keepPicture"/>: the coded macroblocks are kept for the filter search.
    /// </summary>
    private async Task RunPassAsync(Layout l, WebPLossyEncodeOptions o, Decisions decisions, int count, int statsEnd, bool refresh, bool keepPicture)
    {
        // the launches are tiny (one macroblock diagonal of one stage, tens of us): a wait every 256 of them still bounds the
        // work in flight to a few tens of ms (8 / 32 cost ~17% of a 512x352 frame in Chrome WebGPU)
        var pacer = new LaunchPacer(_accelerator, RdFlushEvery, RdWaitEvery);
        // method 6: trellis quantization in every I16 / I4 scoring, its own entry points (the others' shaders carry no trellis code)
        bool trellis = decisions == Decisions.TrellisAll;
        var intra16 = trellis ? _intra16Trellis : _intra16;
        var intra4 = trellis ? _intra4Trellis : _intra4;
        var yuv = _yuv.View;
        var state = _state.View;
        var rowTokens = _rowTokens.View;
        int maxCount = Math.Max(l.MbCount >> 3, 96);
        int lastDiagonal = (l.MbW - 1) + 2 * (l.MbH - 1);
        var clock = System.Diagnostics.Stopwatch.StartNew();
        int end = refresh ? Math.Min(maxCount, count) : statsEnd > 0 && statsEnd < count ? statsEnd : count;
        for (int first = 0; first < count; first = end, end = refresh ? Math.Min(end + maxCount + 1, count) : count)
        {
            if (first > 0)
            {
                if (refresh) _refresh(new KernelConfig(1, WebPLossyEncodeRowKernel.PrepareLanes), state, _meta.View, _tables.View);
                else _clearRows(l.MbH, state, _meta.View);
                await TraceAsync("refresh", pacer);
            }
            int y0 = first / l.MbW, x0 = first % l.MbW, y1 = (end - 1) / l.MbW, x1 = (end - 1) % l.MbW;
            for (int d = 2 * y0; d <= lastDiagonal; d++)   // (a window that starts inside a row has lower diagonals in the next rows)
            {
                // the window's macroblocks on diagonal d: rows lo..hi (consecutive), x = d - 2y
                int lo = Math.Max(y0, (d - (l.MbW - 1) + 1) >> 1), hi = Math.Min(y1, d >> 1);
                if (lo == y0 && d - 2 * y0 < x0) lo++;
                if (hi == y1 && d - 2 * y1 > x1) hi--;
                if (lo > hi) continue;
                int mbs = hi - lo + 1, x = d - 2 * lo;
                int step = SerialWavefront ? 1 : mbs;
                for (int g0 = 0; g0 < mbs; g0 += step)
                {
                    int row = lo + g0, xg = x - 2 * g0;
                    for (int s = 0; s < _stages.Length; s++)
                    {
                        if (((RdStageMask >> s) & 1) == 0) continue;
                        if (decisions == Decisions.Distortion && s is 1 or 2 or 3)
                        {
                            // RefineUsingDistortion in place of the three RD stages
                            if (s != 1) continue;
                            _refine(step, yuv, _mbRecs.View, _work.View, state, _meta.View, _tables.View, rowTokens, row, xg);
                        }
                        else if (s == 0) _prepare(new KernelConfig(step, WebPLossyEncodeRowKernel.PrepareLanes), yuv, _mbRecs.View, _work.View, state, _meta.View, _tables.View, rowTokens, row, xg);
                        else if (s == 1) intra16(new KernelConfig(step, WebPLossyEncodeRowKernel.I16Lanes), yuv, _mbRecs.View, _work.View, state, _meta.View, _tables.View, rowTokens, row, xg);
                        else if (s == 2)
                        {
                            if (o.Method < 2) continue;   // (the statistics passes of a search: VP8Decimate tries 4x4 from method 2 on)
                            intra4(new KernelConfig(step, WebPLossyEncodeRowKernel.I4Lanes), yuv, _mbRecs.View, _work.View, state, _meta.View, _tables.View, rowTokens, row, xg);
                        }
                        else if (s == 3)
                        {
                            _uv(new KernelConfig(step, WebPLossyEncodeRowKernel.UVLanes), yuv, _mbRecs.View, _work.View, state, _meta.View, _tables.View, rowTokens, row, xg);
                            // method 5: finish off with trellis-optim now
                            if (decisions == Decisions.Trellis) _simpleQuantize(step, yuv, _mbRecs.View, _work.View, state, _meta.View, _tables.View, rowTokens, row, xg);
                        }
                        else _stages[s](step, yuv, _mbRecs.View, _work.View, state, _meta.View, _tables.View, rowTokens, row, xg);
                        await TraceAsync(StageNames[s], pacer);
                    }
                    if (keepPicture)
                    {
                        _filterStore(step, _work.View, state, _meta.View, _recon.View, row, xg);
                        await TraceAsync("keep picture", pacer);
                    }
                }
            }
            _window(new KernelConfig(y1 - y0 + 1, WebPLossyEncodeRowKernel.WindowLanes), _mbRecs.View, state, _meta.View, rowTokens, _tokens.View, first, end);
            _windowApply(WebPLossySetupKernel.ProbaCount, _mbRecs.View, state, _meta.View, rowTokens, _tokens.View, first, end);
            await TraceAsync("window", pacer);
        }
        LastRdLoopHostMs = clock.Elapsed.TotalMilliseconds;
    }

    /// <summary>The filter strengths of the segments (WebPLossyFilterSearchKernels), from the macroblocks the coding pass kept.</summary>
    private async Task SearchFilterAsync(Layout l, LaunchPacer pacer)
    {
        var scores = _filterScores.Ensure((long)WebPLossyFilterSearchKernels.MbsPerLaunch * WebPLossyFilterSearchKernels.Tries);
        var sums = _filterSums.Ensure(WebPLossyFilterSearchKernels.Sums);
        sums.MemSetToZero();
        for (int first = 0; first < l.MbCount; first += WebPLossyFilterSearchKernels.MbsPerLaunch)
        {
            int mbs = Math.Min(WebPLossyFilterSearchKernels.MbsPerLaunch, l.MbCount - first);
            _filterTry(mbs * WebPLossyFilterSearchKernels.Tries, _yuv.View, _mbRecs.View, _meta.View, _recon.View, scores, first);
            await pacer.LaunchedAsync();
            _filterSum(WebPLossyFilterSearchKernels.Sums, _mbRecs.View, _meta.View, scores, sums, first);
            await pacer.LaunchedAsync();
        }
        _filterChoose(1, _meta.View, sums);
        await pacer.LaunchedAsync();
    }

    /// <summary>
    /// The passes, the token partitions and partition 0 into the scratch buffer; returns the length of the simple file and whether the
    /// picture has transparency. The planes are in the YUV buffer.
    /// </summary>
    private async Task<(int Length, bool HasAlpha)> EncodePlanesToScratchAsync(int width, int height, WebPLossyEncodeOptions o, bool alphaPlanePresent)
    {
        // Every encode reaches its launches through here or EncodeToScratchAsync (both await the kernels first).
        await EnsureKernelsAsync();
        await EnsureOptionKernelsAsync(o);
        LastPhases.Clear(); PhaseClock.Restart();
        Layout l;
        int[]? m;
        do
        {
            l = MakeLayout(width, height, _tokenCapacity);
            _dumpLayout = l;
            _tokens.Ensure(_tokenCapacity);
            if (_rowTokenCapacity < l.MbW * RowTokensPerMacroblock) _rowTokenCapacity = l.MbW * RowTokensPerMacroblock;
            _rowTokens.Ensure((long)l.MbH * _rowTokenCapacity);
            _scratch.Ensure((long)l.P0Cap + l.T1Cap);
            if (o.AutoFilter) _recon.Ensure((long)l.MbCount * WebPLossyFilterSearchKernels.MbBytes);
            m = o.UsesTokenLoop ? await TokenLoopAsync(l, o, alphaPlanePresent) : await EncodeLoopAsync(l, o, alphaPlanePresent);
        } while (m == null);

        bool hasAlpha = alphaPlanePresent && m[M.HasAlpha] != 0;
        var state = _state.View;
        var pacer = new LaunchPacer(_accelerator, RdFlushEvery, RdWaitEvery);
        _finishProbas(1, _mbRecs.View, _work.View, state, _meta.View, _tables.View, _tokens.View, _scratch.View);
        int parts = o.WrittenPartitions;
        var tokenStart = new int[parts];
        var tokenCount = new int[parts];
        tokenCount[0] = m[M.TokenCount];
        var tokenView = _tokens.View;
        if (!o.UsesTokenLoop)
        {
            // VP8EncLoop codes no residuals for a skipped macroblock when the skip probability is used, and row y goes to
            // partition y mod parts
            tokenView = _tokensKept.Ensure(tokenCount[0] + parts * WebPLossyFinishKernel.PartitionAlign);
            _compactPlan(1, _mbRecs.View, _meta.View);
            _compactCopy(l.MbCount, _mbRecs.View, _meta.View, _tokens.View, tokenView);
            await _accelerator.SynchronizeAsync();
            Phase("probas + compact + sync");
            var counts = await _meta.View.SubView(M.PartTokens, 16).CopyToHostAsync();
            Phase("token count readback");
            for (int p = 0; p < parts; p++) (tokenCount[p], tokenStart[p]) = (counts[p], counts[M.PartTokStart - M.PartTokens + p]);
        }
        var tp = _tp.Ensure(WebPLossyTokenPartitionKernels.BufferInts(tokenCount.Max()));
        int at = l.P0Cap;   // where the partition's bytes go
        for (int p = 0; p < parts; p++)
        {
            int cap = p == parts - 1 ? l.P0Cap + l.T1Cap - at : Align4(tokenCount[p] + 1024);   // a token is at most 7 bits
            if (p > 0) _nextPartition(1, _meta.View, _tables.View, _scratch.View, p, at, cap);
            await EmitTokensAsync(parts == 1 ? tokenView : tokenView.SubView(tokenStart[p], Math.Max(1, tokenCount[p])), tokenCount[p], tp, at, cap, pacer);
            at += cap;
        }
        if (o.AutoFilter) await SearchFilterAsync(l, pacer);
        _finishHeader(1, _mbRecs.View, _work.View, state, _meta.View, _tables.View, tokenView, _scratch.View);
        int modeSteps = (l.MbCount + WebPLossyFinishKernel.MbsPerLaunch - 1) / WebPLossyFinishKernel.MbsPerLaunch;
        for (int i = 0; i < modeSteps; i++)
        {
            _finishModes(1, _mbRecs.View, _work.View, state, _meta.View, _tables.View, tokenView, _scratch.View);
            await pacer.LaunchedAsync();
        }
        _finishEnd(1, _mbRecs.View, _work.View, state, _meta.View, _tables.View, tokenView, _scratch.View);
        Phase("finish queued");
        await _accelerator.SynchronizeAsync();
        Phase("finish drain");
        Trace?.Invoke("finish");
        var f = await _meta.View.SubView(0, M.Seg).CopyToHostAsync();
        Phase("final readback");
        var error = (WebPLossyEncError)f[M.Error];
        if (error != WebPLossyEncError.None) throw new InvalidOperationException($"lossy WebP encode failed: {error}");
        return (f[M.OutLength], hasAlpha);
    }

    /// <summary>VP8EmitTokens of one partition, <paramref name="count"/> tokens to scratch[<paramref name="at"/>] on; the writer stays open.</summary>
    private async Task EmitTokensAsync(ArrayView1D<int, Stride1D.Dense> tokens, int count, ArrayView1D<int, Stride1D.Dense> tp, int at, int cap, LaunchPacer pacer)
    {
        var state = _state.View;
        if (SerialTokenPartition)
        {
            int steps = Math.Max(1, (count + WebPLossyFinishKernel.TokensPerLaunch - 1) / WebPLossyFinishKernel.TokensPerLaunch);
            for (int i = 0; i < steps; i++)
            {
                _finishTokens(1, _mbRecs.View, _work.View, state, _meta.View, _tables.View, tokens, _scratch.View);
                await pacer.LaunchedAsync();
            }
            return;
        }
        // VP8EmitTokens as one big number (WebPLossyTokenPartitionKernels): the range maps per chunk, their composition, the
        // additions, the digits, the writer rebuilt for VP8BitWriterFinish
        int chunks = WebPLossyTokenPartitionKernels.Chunks(count);
        if (chunks > 0)
        {
            tp.SubView(WebPLossyTokenPartitionKernels.NumberOff(chunks), WebPLossyTokenPartitionKernels.NumberWords(count)).MemSetToZero();
            _tpMap(chunks * 128, state, _meta.View, _tables.View, tokens, tp);
            _tpCompose(1, state, _meta.View, _tables.View, tokens, tp);
            _tpAdd(chunks, state, _meta.View, _tables.View, tokens, tp);
            _tpDigits((int)((7L * count + 16) / 8), state, _meta.View, _tables.View, tokens, tp, _scratch.View, at, cap);
        }
        _tpTail(1, state, _meta.View, _tables.View, tokens, tp, _scratch.View, at, cap);
        await TraceAsync("token partition", pacer);
    }
}
