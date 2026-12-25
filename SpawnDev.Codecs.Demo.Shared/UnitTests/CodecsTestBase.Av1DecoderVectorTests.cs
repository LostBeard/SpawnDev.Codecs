// Tests for the AV1 decoder (Plans/PLAN-AV1-Decoder.md) against libaom's AV1 test vectors (TestData/Av1Conformance/
// SOURCES.md): 242 streams, each with libaom's MD5 of every output frame and the frame's size in the .md5 line.
//
// Phase 1 (bitstream front end): every OBU of every vector is walked, every frame header read against the running reference
// state (frame refs incl. short signalling, frame size with refs, superres, tile info, segmentation, loop filter / CDEF /
// restoration, global motion, film grain...), every tile group's tiles located exactly. What can fail: a header field read
// with the wrong width or order shifts everything after it, which shows up as an exception, tiles that do not consume their
// tile group, a wrong output frame size (UpscaledWidth x FrameHeight against libaom's), or a wrong number of output frames
// (one per temporal unit: its last shown frame, as libaom outputs with output_all_layers = 0).

using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Video.Av1.Decoder;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string Av1VectorPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.Av1Conformance.";

    /// <summary>An AV1 vector: its temporal units and libaom's per-output-frame (MD5, width, height).</summary>
    private sealed record Av1Vector(string Name, List<byte[]> TemporalUnits, (string Md5, int W, int H)[] Frames);

    private static List<Av1Vector> Av1Vectors()
    {
        string? only = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("AV1_FILE_FILTER");
        var asm = typeof(CodecsTestBase).Assembly;
        var list = new List<Av1Vector>();
        foreach (string res in asm.GetManifestResourceNames().Order(StringComparer.Ordinal))
        {
            if (!res.StartsWith(Av1VectorPrefix, StringComparison.Ordinal)) continue;
            if (!res.EndsWith(".ivf", StringComparison.Ordinal) && !res.EndsWith(".mkv", StringComparison.Ordinal)) continue;
            string name = res[Av1VectorPrefix.Length..];
            if (only != null && !name.Contains(only)) continue;
            byte[] file = ReadEmbedded(res);
            List<byte[]> tus;
            if (name.EndsWith(".ivf", StringComparison.Ordinal))
                tus = IvfReader.EnumerateFrames(file).Select(f => f.Data.ToArray()).ToList();
            else
            {
                var mkv = new MatroskaContainer(new MemoryStream(file, writable: false));
                var track = mkv.Tracks.First(t => t.CodecId == "V_AV1");
                tus = mkv.Frames.Where(f => f.TrackNumber == track.TrackNumber).Select(f => f.Data).ToList();
            }
            var frames = System.Text.Encoding.ASCII.GetString(ReadEmbedded(res + ".md5")).Split('\n')
                .Select(l => l.Trim()).Where(l => l.Length > 0)
                .Select(l =>
                {
                    // "<md5>  <name>-<W>x<H>-<n>.i420"
                    string md5 = l.Split(' ')[0];
                    var m = System.Text.RegularExpressions.Regex.Match(l, @"-(\d+)x(\d+)-\d+\.i420$");
                    return (md5, int.Parse(m.Groups[1].Value), int.Parse(m.Groups[2].Value));
                }).ToArray();
            list.Add(new Av1Vector(name, tus, frames));
        }
        return list;
    }

    /// <summary>
    /// One frame header in scripts/video/libaom_ref/av1hdr_dump.c's canonical form (libaom's storage converted the same way:
    /// tile starts in superblocks, delta q / lf resolution as 1 &lt;&lt; res, CDEF strengths pri * 4 + coded sec, film grain
    /// scaling / AR shifts with their offsets added and AR coefficients minus 128; inter-only fields only on inter frames).
    /// </summary>
    private static string Av1HeaderLine(Av1FrameHeader fh, SpawnDev.Codecs.Video.Av1.Av1SequenceHeader sh)
    {
        var sb = new System.Text.StringBuilder();
        void P(string k, int v) => sb.Append(k).Append('=').Append(v).Append(' ');
        void B(string k, bool v) => P(k, v ? 1 : 0);
        void A(string k, IEnumerable<int> v) => sb.Append(k).Append('=').Append(string.Join(",", v)).Append(' ');
        bool inter = !fh.FrameIsIntra;
        int sbShift = sh.Use128x128Superblock ? 5 : 4;
        P("type", (int)fh.FrameType); B("show", fh.ShowFrame); B("showable", fh.ShowableFrame); B("er", fh.ErrorResilientMode);
        B("nocdf", fh.DisableCdfUpdate); B("sct", fh.AllowScreenContentTools);
        if (inter) B("intmv", fh.ForceIntegerMv);
        P("oh", fh.OrderHint); P("pri", fh.PrimaryRefFrame); P("refresh", fh.RefreshFrameFlags);
        if (inter) A("refidx", fh.RefFrameIdx);
        P("w", fh.FrameWidth); P("h", fh.FrameHeight); P("uw", fh.UpscaledWidth); P("rw", fh.RenderWidth); P("rh", fh.RenderHeight);
        if (fh.UseSuperres) P("denom", fh.SuperresDenom);
        P("mic", fh.MiCols); P("mir", fh.MiRows);
        B("ibc", fh.AllowIntrabc);
        if (inter) { B("hpmv", fh.AllowHighPrecisionMv); B("refmvs", fh.UseRefFrameMvs); B("mmsw", fh.IsMotionModeSwitchable); P("interp", fh.InterpolationFilter); }
        B("noend", fh.DisableFrameEndUpdateCdf);
        P("tc", fh.TileCols); P("tr", fh.TileRows); P("tcl", fh.TileColsLog2); P("trl", fh.TileRowsLog2);
        A("tcs", fh.MiColStarts.Select((m, i) => i == fh.TileCols ? (fh.MiCols + (1 << sbShift) - 1) >> sbShift : m >> sbShift));
        A("trs", fh.MiRowStarts.Select((m, i) => i == fh.TileRows ? (fh.MiRows + (1 << sbShift) - 1) >> sbShift : m >> sbShift));
        P("ctxid", fh.ContextUpdateTileId);
        P("qidx", fh.BaseQIdx); P("dqydc", fh.DeltaQYDc); P("dqudc", fh.DeltaQUDc); P("dquac", fh.DeltaQUAc);
        P("dqvdc", fh.DeltaQVDc); P("dqvac", fh.DeltaQVAc); B("qm", fh.UsingQmatrix);
        if (fh.UsingQmatrix) { P("qmy", fh.QmY); P("qmu", fh.QmU); P("qmv", fh.QmV); }
        B("seg", fh.SegmentationEnabled);
        if (fh.SegmentationEnabled)
        {
            B("segmap", fh.SegmentationUpdateMap); B("segtmp", fh.SegmentationTemporalUpdate); B("segdata", fh.SegmentationUpdateData);
            A("segmask", Enumerable.Range(0, 8).Select(i => Enumerable.Range(0, 8).Sum(j => fh.FeatureEnabled[i, j] ? 1 << j : 0)));
            A("segval", Enumerable.Range(0, 64).Select(k => fh.FeatureData[k / 8, k % 8]));
            B("segpre", fh.SegIdPreSkip); P("seglast", fh.LastActiveSegId);
        }
        B("dq", fh.DeltaQPresent); P("dqres", fh.DeltaQPresent ? 1 << fh.DeltaQRes : 1);
        B("dlf", fh.DeltaLfPresent); P("dlfres", fh.DeltaLfPresent ? 1 << fh.DeltaLfRes : 1); B("dlfmulti", fh.DeltaLfMulti);
        B("lossless", fh.CodedLossless); B("alllossless", fh.AllLossless);
        A("lf", fh.LoopFilterLevel.Take(fh.LoopFilterLevel[0] != 0 || fh.LoopFilterLevel[1] != 0 ? 4 : 2)); P("sharp", fh.LoopFilterSharpness); B("lfd", fh.LoopFilterDeltaEnabled);
        A("lfref", fh.LoopFilterRefDeltas); A("lfmode", fh.LoopFilterModeDeltas);
        int Cdef(int pri, int sec) => pri * 4 + (sec == 4 ? 3 : sec);
        if (sh.EnableCdef && !fh.CodedLossless && !fh.AllowIntrabc) P("cdefdamp", fh.CdefDamping);
        P("cdefbits", fh.CdefBits);
        A("cdefy", Enumerable.Range(0, 1 << fh.CdefBits).Select(i => Cdef(fh.CdefYPriStrength[i], fh.CdefYSecStrength[i])));
        A("cdefuv", Enumerable.Range(0, 1 << fh.CdefBits).Select(i => Cdef(fh.CdefUvPriStrength[i], fh.CdefUvSecStrength[i])));
        A("lr", fh.FrameRestorationType);
        A("lrsize", Enumerable.Range(0, 3).Select(p => fh.FrameRestorationType[p] != 0 ? fh.LoopRestorationSize[p] : 0));
        P("txmode", fh.TxMode); B("refsel", fh.ReferenceSelect); B("skipmode", fh.SkipModePresent);
        if (fh.SkipModePresent) { P("skip0", fh.SkipModeFrame[0]); P("skip1", fh.SkipModeFrame[1]); }
        B("warp", fh.AllowWarpedMotion); B("rtx", fh.ReducedTxSet);
        if (inter)
            for (int r = 1; r <= 7; r++)
                A("gm" + r, new[] { fh.GmType[r] }.Concat(Enumerable.Range(0, 6).Select(i => fh.GmParams[r, i])));
        var g = fh.FilmGrain;
        B("grain", g.ApplyGrain);
        if (g.ApplyGrain)
        {
            P("gseed", g.GrainSeed); B("gupd", g.UpdateGrain); P("gny", g.NumYPoints);
            A("gy", Enumerable.Range(0, g.NumYPoints).SelectMany(i => new[] { g.PointYValue[i], g.PointYScaling[i] }));
            B("gcfl", g.ChromaScalingFromLuma); P("gncb", g.NumCbPoints);
            A("gcb", Enumerable.Range(0, g.NumCbPoints).SelectMany(i => new[] { g.PointCbValue[i], g.PointCbScaling[i] }));
            P("gncr", g.NumCrPoints);
            A("gcr", Enumerable.Range(0, g.NumCrPoints).SelectMany(i => new[] { g.PointCrValue[i], g.PointCrScaling[i] }));
            P("gshift", g.GrainScalingMinus8 + 8); P("glag", g.ArCoeffLag);
            int nl = 2 * g.ArCoeffLag * (g.ArCoeffLag + 1);
            int nc = g.NumYPoints != 0 ? nl + 1 : nl;
            A("gary", g.ArCoeffsYPlus128.Take(g.NumYPoints != 0 ? nl : 0).Select(v => v - 128));
            A("garcb", g.ArCoeffsCbPlus128.Take(g.ChromaScalingFromLuma || g.NumCbPoints != 0 ? nc : 0).Select(v => v - 128));
            A("garcr", g.ArCoeffsCrPlus128.Take(g.ChromaScalingFromLuma || g.NumCrPoints != 0 ? nc : 0).Select(v => v - 128));
            P("garshift", g.ArCoeffShiftMinus6 + 6); P("gscale", g.GrainScaleShift);
            P("gcbm", g.CbMult); P("gcblm", g.CbLumaMult); P("gcbo", g.CbOffset);
            P("gcrm", g.CrMult); P("gcrlm", g.CrLumaMult); P("gcro", g.CrOffset);
            B("goverlap", g.OverlapFlag); B("gclip", g.ClipToRestrictedRange);
        }
        return sb.ToString().TrimEnd();
    }

    /// <summary>
    /// Phase 1: every frame header of every libaom vector parses, every tile group is consumed by its tiles, and each temporal
    /// unit's output frame has libaom's size; the output count is libaom's.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Av1Obu_EveryVector_HeadersTilesAndOutputSizesMatchLibaom()
    {
        await Task.Yield();
        var vectors = Av1Vectors();
        if (Environment.GetEnvironmentVariable("AV1_FILE_FILTER") == null) Equal(242, vectors.Count, "AV1 vectors embedded");
        var failures = new List<string>();
        int frames = 0, outputs = 0, tiles = 0, showExisting = 0, inter = 0, intraOnly = 0, superres = 0, grain = 0, multiTile = 0;
        foreach (var v in vectors)
        {
            var parser = new Av1ObuParser();
            int shown = 0;
            try
            {
                for (int t = 0; t < v.TemporalUnits.Count; t++)
                {
                    Av1FrameHeader? output = null;
                    foreach (var f in parser.ParseTemporalUnit(v.TemporalUnits[t]))
                    {
                        var fh = f.Header;
                        frames++;
                        if (fh.ShowExistingFrame) showExisting++;
                        else
                        {
                            tiles += f.Tiles.Count;
                            if (f.Tiles.Count != fh.TileCols * fh.TileRows)
                                failures.Add($"{v.Name} TU {t}: {f.Tiles.Count} tiles, header says {fh.TileCols}x{fh.TileRows}");
                            if (f.Tiles.Count > 1) multiTile++;
                            if (fh.FrameType == Av1FrameType.Inter) inter++;
                            if (fh.FrameType == Av1FrameType.IntraOnly) intraOnly++;
                            if (fh.UseSuperres) superres++;
                            if (fh.FilmGrain.ApplyGrain) grain++;
                        }
                        if (fh.ShowFrame || fh.ShowExistingFrame) output = fh;
                        Av1FrameHeaderReader.UpdateReferences(parser.References, parser.Sequence!, fh);
                    }
                    if (output == null) continue;
                    if (shown < v.Frames.Length)
                    {
                        var want = v.Frames[shown];
                        if (output.UpscaledWidth != want.W || output.FrameHeight != want.H)
                            failures.Add($"{v.Name} output {shown + 1}: {output.UpscaledWidth}x{output.FrameHeight}, libaom {want.W}x{want.H}");
                    }
                    shown++;
                }
            }
            catch (Exception ex)
            {
                failures.Add($"{v.Name} after {shown} outputs: {ex.GetType().Name}: {ex.Message}");
            }
            outputs += shown;
            if (shown != v.Frames.Length) failures.Add($"{v.Name}: {shown} output frames, libaom {v.Frames.Length}");
            if (failures.Count > 60) break;
        }
        Console.WriteLine($"AV1 front end: {vectors.Count} files, {frames} frames ({inter} inter, {intraOnly} intra-only, {showExisting} show-existing, {superres} superres, {grain} film grain, {multiTile} multi-tile), {tiles} tiles, {outputs} outputs");
        True(failures.Count == 0, $"{failures.Count} failure(s):\n" + string.Join("\n", failures.Take(60)));
    }

    /// <summary>
    /// Phase 1 oracle: every decoded frame's header equals libaom's, field by field (TestData/Av1Conformance/
    /// libaom_headers.tsv.gz from scripts/video/libaom_ref/av1hdr_dump.c, libaom v3.15.3 through its inspection callback).
    /// Show-existing frames are not decoded frames (libaom's callback skips them), so they are not compared.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Av1FrameHeader_EveryDecodedFrame_MatchesLibaom()
    {
        await Task.Yield();
        var want = new Dictionary<string, List<string>>();
        using (var gz = new System.IO.Compression.GZipStream(new MemoryStream(ReadEmbedded(Av1VectorPrefix + "libaom_headers.tsv.gz")), System.IO.Compression.CompressionMode.Decompress))
        using (var rd = new StreamReader(gz))
        {
            string? l;
            while ((l = rd.ReadLine()) != null)
            {
                int tab = l.IndexOf('\t');
                if (tab < 0) continue;
                string file = l[..tab];
                if (!want.TryGetValue(file, out var list)) want[file] = list = new List<string>();
                list.Add(System.Text.RegularExpressions.Regex.Replace(l[(tab + 1)..], @" ?(mi|mii|rec|lf|cdef|sr|lr|out)=[0-9a-f]{8}", ""));   // mode-info / pixel-stage hashes: the parse and reconstruction tests
            }
        }
        var failures = new List<string>();
        int compared = 0;
        foreach (var v in Av1Vectors().Where(x => x.Name.EndsWith(".ivf", StringComparison.Ordinal)))
        {
            if (!want.TryGetValue(v.Name, out var lines)) { failures.Add($"{v.Name}: no libaom reference"); continue; }
            var parser = new Av1ObuParser();
            int n = 0;
            try
            {
                foreach (var tu in v.TemporalUnits)
                    foreach (var f in parser.ParseTemporalUnit(tu))
                    {
                        if (!f.Header.ShowExistingFrame)
                        {
                            string got = Av1HeaderLine(f.Header, parser.Sequence!);
                            if (n >= lines.Count) failures.Add($"{v.Name}: more decoded frames than libaom's {lines.Count}");
                            else if (got != lines[n])
                            {
                                var a = got.Split(' '); var b = lines[n].Split(' ');
                                string diff = string.Join(" ", a.Zip(b).Where(p => p.First != p.Second).Take(4).Select(p => $"[{p.First} vs libaom {p.Second}]"));
                                if (a.Length != b.Length && diff.Length == 0) diff = $"{a.Length} fields vs libaom {b.Length}";
                                failures.Add($"{v.Name} frame {n + 1}: {diff}");
                            }
                            n++;
                            compared++;
                        }
                        Av1FrameHeaderReader.UpdateReferences(parser.References, parser.Sequence!, f.Header);
                    }
            }
            catch (Exception ex) { failures.Add($"{v.Name} frame {n + 1}: {ex.GetType().Name}: {ex.Message}"); }
            if (n != lines.Count) failures.Add($"{v.Name}: {n} decoded frames, libaom {lines.Count}");
            if (failures.Count > 60) break;
        }
        Console.WriteLine($"AV1 headers: {compared} decoded frames compared with libaom");
        True(failures.Count == 0, $"{failures.Count} mismatches:\n" + string.Join("\n", failures.Take(60)));
        True(compared > 580, $"only {compared} frames compared");
    }

    /// <summary>The mode-info grid hash of av1hdr_dump.c's "mi=" (FNV-1a over every 4x4 cell's parse fields).</summary>
    private static string Av1MiHash(int[] mi, int miRows, int miCols, System.Text.StringBuilder? dump = null)
    {
        uint h = 2166136261u;
        Span<int> v = stackalloc int[14];   // once: a stackalloc in the loop would grow the stack per cell
        for (int r = 0; r < miRows; r++)
            for (int c = 0; c < miCols; c++)
            {
                int b = (r * miCols + c) * Av1Mi.Stride;
                int ang = mi[b + Av1Mi.AngleDelta];
                int uv = mi[b + Av1Mi.UvMode];
                int fi = mi[b + Av1Mi.FilterIntra];
                int pal = mi[b + Av1Mi.PaletteSize];
                v[0] = mi[b + Av1Mi.BSize] - 1; v[1] = mi[b + Av1Mi.YMode]; v[2] = uv; v[3] = mi[b + Av1Mi.Skip];
                v[4] = mi[b + Av1Mi.TxSize]; v[5] = mi[b + Av1Mi.Segment];
                v[6] = (ang & 15) - 3; v[7] = (ang >> 4) - 3;
                v[8] = uv == 13 ? mi[b + Av1Mi.Cfl] : 0;
                v[9] = pal & 0xFF; v[10] = pal >> 8;
                v[11] = fi & 1; v[12] = (fi & 1) != 0 ? fi >> 1 : 0; v[13] = 0;
                for (int i = 0; i < 14; i++) { h ^= (uint)v[i]; h *= 16777619u; }
                if (dump != null)
                {
                    dump.Append(r).Append(' ').Append(c);
                    for (int i = 0; i < 13; i++) dump.Append(' ').Append(v[i]);
                    int ibc = mi[b + Av1Mi.IntraBc];
                    dump.Append(" ibc ").Append(ibc).Append(' ').Append(ibc != 0 ? mi[b + Av1Mi.Mv0] : 0).Append('\n');   // not hashed
                }
            }
        return h.ToString("x8");
    }

    /// <summary>
    /// Phase 2 (parse): every intra frame's tiles parse on the accelerator to libaom's mode-info grid (block sizes, modes,
    /// skip, transform sizes, segments, angle deltas, CfL, palette sizes, filter intra), checked by the grid hash of
    /// libaom_headers.tsv.gz.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1Parse_IntraFrames_ModeInfoMatchesLibaom()
    {
        var want = new Dictionary<string, List<string>>();
        using (var gz = new System.IO.Compression.GZipStream(new MemoryStream(ReadEmbedded(Av1VectorPrefix + "libaom_headers.tsv.gz")), System.IO.Compression.CompressionMode.Decompress))
        using (var rd = new StreamReader(gz))
        {
            string? l;
            while ((l = rd.ReadLine()) != null)
            {
                int tab = l.IndexOf('\t');
                if (tab < 0) continue;
                if (!want.TryGetValue(l[..tab], out var list)) want[l[..tab]] = list = new List<string>();
                var mm = System.Text.RegularExpressions.Regex.Match(l, @"mi=([0-9a-f]{8})");
                list.Add(mm.Success ? mm.Groups[1].Value : "");
            }
        }
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var pipe = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecodePipelineGpu(acc);
            var failures = new List<string>();
            int compared = 0, intrabc = 0;
            foreach (var v in Av1Vectors().Where(x => x.Name.EndsWith(".ivf", StringComparison.Ordinal)))
            {
                int before = failures.Count;
                if (!want.TryGetValue(v.Name, out var lines)) continue;
                var parser = new Av1ObuParser();
                int n = 0;
                try
                {
                    foreach (var tu in v.TemporalUnits)
                        foreach (var f in parser.ParseTemporalUnit(tu))
                        {
                            if (!f.Header.ShowExistingFrame)
                            {
                                if (f.Header.FrameIsIntra && f.Header.AllowIntrabc) intrabc++;   // intra block copy frames (compared too)
                                if (f.Header.FrameIsIntra && n < lines.Count && lines[n].Length > 0)
                                {
                                    int err = await pipe.ParseFrameAsync(tu, f, parser.Sequence!);
                                    if (err != 0) failures.Add($"{v.Name} frame {n + 1}: parse error {err}");
                                    else
                                    {
                                        var grid = await pipe.ModeInfo.SubView(0, (long)f.Header.MiRows * f.Header.MiCols * Av1Mi.Stride).CopyToHostAsync();
                                        string got = Av1MiHash(grid, f.Header.MiRows, f.Header.MiCols);
                                        string? dumpDir = Environment.GetEnvironmentVariable("AV1_MI_DUMP_DIR");
                                        if (got != lines[n] && !string.IsNullOrEmpty(dumpDir))
                                        {
                                            // diagnosis: the cells in av1hdr_dump.c's AV1_MI_DUMP format (row col bsize mode uv skip tx seg ay auv cfl paly paluv fi fimode)
                                            var sb = new System.Text.StringBuilder();
                                            Av1MiHash(grid, f.Header.MiRows, f.Header.MiCols, sb);
                                            File.WriteAllText(Path.Combine(dumpDir, $"{v.Name}.f{n + 1}.txt"), sb.ToString());
                                        }
                                        if (got != lines[n]) failures.Add($"{v.Name} frame {n + 1}: mode info differs ({f.Header.FrameWidth}x{f.Header.FrameHeight}, {f.Header.TileCols}x{f.Header.TileRows} tiles)");
                                    }
                                    compared++;
                                }
                                n++;
                            }
                            Av1FrameHeaderReader.UpdateReferences(parser.References, parser.Sequence!, f.Header);
                            if (failures.Count - before > 3) goto nextFile;   // more would only follow from these; the other files are still checked
                        }
                }
                catch (Exception ex) { failures.Add($"{v.Name} frame {n + 1}: {ex.GetType().Name}: {ex.Message}"); }
            nextFile:;
            }
            Console.WriteLine($"AV1 intra parse: {compared} frames compared with libaom ({intrabc} of them intrabc)");
            NoFailures(failures);
            True(compared > 250, $"only {compared} intra frames compared");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Phase 3: the inverse transforms (Av1Itx, every TX_SIZE x every 2-D type its 1-D transforms exist for x bit depth 8 /
    /// 10 / 12, and the lossless Walsh-Hadamard) equal libaom's on deterministic coefficient blocks: libaom_itx.txt.gz from
    /// scripts/video/libaom_ref/itx_dump.c (the same LCG and loop regenerate its coefficients here), each block's residual
    /// added to mid-grey and hashed.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1InverseTransform_EverySizeTypeAndDepth_MatchesLibaom()
    {
        var want = new List<(int Tx, int Type, int Bd, int Trial, string Hash)>();
        using (var gz = new System.IO.Compression.GZipStream(new MemoryStream(ReadEmbedded(Av1VectorPrefix + "libaom_itx.txt.gz")), System.IO.Compression.CompressionMode.Decompress))
        using (var rd = new StreamReader(gz))
        {
            string? l;
            while ((l = rd.ReadLine()) != null)
            {
                var p = l.Split(' ');
                if (p.Length == 5) want.Add((int.Parse(p[0]), int.Parse(p[1]), int.Parse(p[2]), int.Parse(p[3]), p[4]));
            }
        }
        int[] tw = { 4, 8, 16, 32, 64, 4, 8, 8, 16, 16, 32, 32, 64, 4, 16, 8, 32, 16, 64 };
        int[] th = { 4, 8, 16, 32, 64, 8, 4, 16, 8, 32, 16, 64, 32, 16, 4, 32, 8, 64, 16 };
        uint lcg = 12345u;
        uint Next() { lcg = lcg * 1103515245u + 12345u; return lcg >> 8; }
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var pipe = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecodePipelineGpu(acc);
            var failures = new List<string>();
            int compared = 0;
            foreach (int bd in new[] { 8, 10, 12 })
            {
                // itx_dump.c's loop for this depth: coefficients (its column-major <= 32x32 layout) into ours (real height)
                var cases = want.Where(w => w.Bd == bd).ToList();
                int maxv = (1 << (7 + bd)) - 1;
                var coefAt = new int[cases.Count];
                int total = 0;
                for (int k = 0; k < cases.Count; k++) { coefAt[k] = total; total += tw[cases[k].Tx] * th[cases[k].Tx]; }
                var coef = new int[total];
                var txr = new int[cases.Count * Av1TxRec.Stride];
                for (int k = 0; k < cases.Count; k++)
                {
                    var (tx, type, _, trial, _) = cases[k];
                    int aw = Math.Min(tw[tx], 32), ah = Math.Min(th[tx], 32), h = th[tx];
                    int density = 1 + (trial & 3);
                    for (int c = 0; c < aw; c++)
                        for (int r = 0; r < ah; r++)
                        {
                            int v = 0;
                            if ((int)(Next() & 3) < density)
                            {
                                uint n = Next();
                                int sh = Math.Min(r + c, 12);
                                int range = ((bd == 8 ? 1500 : bd == 10 ? 6000 : 24000) >> (sh >> 1)) + 1;
                                v = (int)(n % (uint)(2 * range + 1)) - range;
                                if (((n >> 18) & 31) == 0) v = (n & 1) != 0 ? maxv : -maxv - 1;
                            }
                            coef[coefAt[k] + c * h + r] = v;
                        }
                    txr[k * Av1TxRec.Stride + Av1TxRec.SizeType] = tx | ((type == 16 ? 0 : type) << 8) | Av1TxRec.NonZero | Av1TxRec.Valid | (type == 16 ? Av1TxRec.Lossless : 0);
                    txr[k * Av1TxRec.Stride + Av1TxRec.Eob] = coefAt[k];
                }
                using var dCoef = acc.Allocate1D(coef);
                using var dTxr = acc.Allocate1D(txr);
                await pipe.InverseTransformAsync(dTxr.View, dCoef.View, cases.Count, bd);
                await acc.SynchronizeAsync();
                var res = await dCoef.View.CopyToHostAsync();
                int grey = 1 << (bd - 1), pmax = (1 << bd) - 1;
                for (int k = 0; k < cases.Count; k++)
                {
                    var (tx, type, _, trial, hash) = cases[k];
                    uint hv = 2166136261u;
                    for (int r = 0; r < th[tx]; r++)
                        for (int c = 0; c < tw[tx]; c++)
                        {
                            int px = Math.Clamp(grey + res[coefAt[k] + c * th[tx] + r], 0, pmax);
                            hv ^= (uint)px; hv *= 16777619u;
                        }
                    if (hv.ToString("x8") != hash && failures.Count < 40) failures.Add($"tx {tx} type {type} bd {bd} trial {trial}: {hv:x8} vs libaom {hash}");
                    compared++;
                }
            }
            Console.WriteLine($"AV1 inverse transforms: {compared} blocks compared with libaom");
            True(failures.Count == 0, $"{failures.Count} mismatches:\n" + string.Join("\n", failures));
            True(compared == want.Count && compared > 3000, $"compared {compared} of {want.Count}");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Phase 3: every intra frame's reconstruction (prediction + residual, before any in-loop filter) and then its deblocked
    /// frame equal libaom's: the visible samples of each plane hashed as av1hdr_dump.c's "rec=" / "lf=" (libaom's stage hooks
    /// after its tiles decode and after its loop filter).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1Recon_IntraFrames_MatchLibaomReconstruction()
    {
        var want = new Dictionary<string, List<string>>();
        var wantLf = new Dictionary<string, List<string>>();
        var wantCdef = new Dictionary<string, List<string>>();
        var wantLr = new Dictionary<string, List<string>>();
        var wantSr = new Dictionary<string, List<string>>();
        using (var gz = new System.IO.Compression.GZipStream(new MemoryStream(ReadEmbedded(Av1VectorPrefix + "libaom_headers.tsv.gz")), System.IO.Compression.CompressionMode.Decompress))
        using (var rd = new StreamReader(gz))
        {
            string? l;
            while ((l = rd.ReadLine()) != null)
            {
                int tab = l.IndexOf('\t');
                if (tab < 0) continue;
                if (!want.TryGetValue(l[..tab], out var list)) want[l[..tab]] = list = new List<string>();
                var mm = System.Text.RegularExpressions.Regex.Match(l, @" rec=([0-9a-f]{8})");
                list.Add(mm.Success ? mm.Groups[1].Value : "");
                if (!wantLf.TryGetValue(l[..tab], out var lfl)) wantLf[l[..tab]] = lfl = new List<string>();
                var ml = System.Text.RegularExpressions.Regex.Match(l, @" lf=([0-9a-f]{8})");
                lfl.Add(ml.Success ? ml.Groups[1].Value : "");
                if (!wantCdef.TryGetValue(l[..tab], out var cdl)) wantCdef[l[..tab]] = cdl = new List<string>();
                var mc = System.Text.RegularExpressions.Regex.Match(l, @" cdef=([0-9a-f]{8})");
                cdl.Add(mc.Success ? mc.Groups[1].Value : "");
                if (!wantLr.TryGetValue(l[..tab], out var lrl)) wantLr[l[..tab]] = lrl = new List<string>();
                var mr = System.Text.RegularExpressions.Regex.Match(l, @" lr=([0-9a-f]{8})");
                lrl.Add(mr.Success ? mr.Groups[1].Value : "");
                if (!wantSr.TryGetValue(l[..tab], out var srl)) wantSr[l[..tab]] = srl = new List<string>();
                var ms = System.Text.RegularExpressions.Regex.Match(l, @" sr=([0-9a-f]{8})");
                srl.Add(ms.Success ? ms.Groups[1].Value : "");
            }
        }
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var pipe = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecodePipelineGpu(acc);
            var failures = new List<string>();
            int compared = 0, intrabc = 0, deblocked = 0, cdefed = 0, restored = 0, superres = 0, outputs = 0;
            async Task<string> OutputMd5(SpawnDev.Codecs.Video.Av1.Av1SequenceHeader sh)
            {
                // aomdec --rawvideo --i420: each plane's visible samples, 8-bit as bytes, deeper as 16-bit little endian;
                // a monochrome stream's chroma planes neutral grey
                var fb = await pipe.OutputFrame.CopyToHostAsync();
                var bytes = new List<byte>();
                for (int p = 0; p < 3; p++)
                {
                    var (at, stride, w, ht) = pipe.Plane(p < sh.NumPlanes ? p : 1);
                    if (p >= sh.NumPlanes) { var (_, _, w0, h0) = pipe.Plane(0); w = (w0 + 1) >> 1; ht = (h0 + 1) >> 1; }
                    for (int y = 0; y < ht; y++)
                        for (int x = 0; x < w; x++)
                        {
                            int v = p < sh.NumPlanes ? fb[at + y * stride + x] : 1 << (sh.BitDepth - 1);
                            bytes.Add((byte)v);
                            if (sh.BitDepth > 8) bytes.Add((byte)(v >> 8));
                        }
                }
                return Md5Hex(bytes.ToArray());
            }
            async Task<string> FrameHash(int planes)
            {
                var fb = await pipe.FrameBuffer.CopyToHostAsync();
                uint h = 2166136261u;
                for (int p = 0; p < planes; p++)
                {
                    var (at, stride, w, ht) = pipe.Plane(p);
                    for (int y = 0; y < ht; y++)
                        for (int x = 0; x < w; x++) { h ^= (uint)fb[at + y * stride + x]; h *= 16777619u; }
                }
                return h.ToString("x8");
            }
            foreach (var v in Av1Vectors().Where(x => x.Name.EndsWith(".ivf", StringComparison.Ordinal)))
            {
                int before = failures.Count;
                if (!want.TryGetValue(v.Name, out var lines)) continue;
                var parser = new Av1ObuParser();
                int n = 0, outIdx = 0;
                try
                {
                    foreach (var tu in v.TemporalUnits)
                    {
                        // aomdec (output_all_layers 0) outputs one picture per temporal unit: its last shown frame
                        var tuFrames = parser.ParseTemporalUnit(tu).ToList();
                        int lastShown = tuFrames.FindLastIndex(x => x.Header.ShowFrame || x.Header.ShowExistingFrame);
                        for (int fi = 0; fi < tuFrames.Count; fi++)
                        {
                            var f = tuFrames[fi];
                            if (!f.Header.ShowExistingFrame)
                            {
                                if (f.Header.FrameIsIntra && f.Header.AllowIntrabc) intrabc++;   // intra block copy frames (compared too)
                                if (f.Header.FrameIsIntra && n < lines.Count && lines[n].Length > 0)
                                {
                                    bool allOk = false;
                                    int err = await pipe.ParseFrameAsync(tu, f, parser.Sequence!);
                                    if (err == 0) err = await pipe.ReconstructAsync();
                                    if (err != 0) failures.Add($"{v.Name} frame {n + 1}: error {err}");
                                    else if (await FrameHash(parser.Sequence!.NumPlanes) != lines[n])
                                        failures.Add($"{v.Name} frame {n + 1}: reconstruction differs ({f.Header.FrameWidth}x{f.Header.FrameHeight}, {parser.Sequence!.BitDepth}-bit)");
                                    else if (wantLf[v.Name][n].Length > 0)
                                    {
                                        await pipe.DeblockAsync();
                                        if (await FrameHash(parser.Sequence!.NumPlanes) != wantLf[v.Name][n])
                                            failures.Add($"{v.Name} frame {n + 1}: deblocked frame differs (levels {string.Join(",", f.Header.LoopFilterLevel)}, sharpness {f.Header.LoopFilterSharpness})");
                                        else
                                        {
                                            bool ok = true;
                                            if (wantCdef[v.Name][n].Length > 0)
                                            {
                                                await pipe.CdefAsync();
                                                if (await FrameHash(parser.Sequence!.NumPlanes) != wantCdef[v.Name][n])
                                                {
                                                    failures.Add($"{v.Name} frame {n + 1}: CDEF output differs (bits {f.Header.CdefBits}, damping {f.Header.CdefDamping}, sb128 {parser.Sequence!.Use128x128Superblock})");
                                                    ok = false;
                                                }
                                                cdefed++;
                                            }
                                            if (ok && f.Header.UseSuperres)
                                            {
                                                await pipe.SuperresAsync();
                                                if (await FrameHash(parser.Sequence!.NumPlanes) != wantSr[v.Name][n])
                                                {
                                                    failures.Add($"{v.Name} frame {n + 1}: superres upscale differs (denom {f.Header.SuperresDenom}, {f.Header.FrameWidth} -> {f.Header.UpscaledWidth})");
                                                    ok = false;
                                                }
                                                superres++;
                                            }
                                            if (ok && wantLr[v.Name][n].Length > 0)
                                            {
                                                await pipe.LoopRestorationAsync();
                                                if (await FrameHash(parser.Sequence!.NumPlanes) != wantLr[v.Name][n])
                                                {
                                                    failures.Add($"{v.Name} frame {n + 1}: loop restoration differs (types {string.Join(",", f.Header.FrameRestorationType)}, sizes {string.Join(",", f.Header.LoopRestorationSize)})");
                                                    ok = false;
                                                }
                                                restored++;
                                            }
                                            allOk = ok;
                                        }
                                        deblocked++;
                                    }
                                    compared++;
                                    if (allOk && f.Header.ShowFrame && fi == lastShown && outIdx < v.Frames.Length)
                                    {
                                        // the output picture (film grain applied) against the vector's MD5
                                        await pipe.FilmGrainAsync(f.Header.FilmGrain, parser.Sequence!);
                                        string md5 = await OutputMd5(parser.Sequence!);
                                        if (md5 != v.Frames[outIdx].Md5)
                                            failures.Add($"{v.Name} output {outIdx + 1}: MD5 differs{(f.Header.FilmGrain.ApplyGrain ? " (film grain)" : "")}");
                                        outputs++;
                                    }
                                }
                                n++;
                            }
                            Av1FrameHeaderReader.UpdateReferences(parser.References, parser.Sequence!, f.Header);
                            if (failures.Count - before > 3) goto nextFile;   // more would only follow from these; the other files are still checked
                        }
                        if (lastShown >= 0) outIdx++;
                    }
                }
                catch (Exception ex) { failures.Add($"{v.Name} frame {n + 1}: {ex.GetType().Name}: {ex.Message}"); }
            nextFile:;
            }
            Console.WriteLine($"AV1 intra reconstruction: {compared} frames compared with libaom, {deblocked} deblocked, {cdefed} CDEF, {restored} restored, {superres} superres, {outputs} output MD5s ({intrabc} of them intrabc)");
            NoFailures(failures);
            True(compared > 250, $"only {compared} intra frames compared");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Phase 4d: every frame of every vector decoded in order on the accelerator (inter prediction from the reference
    /// pool, each loop filter stage libaom ran, the frame then kept for its refreshed slots) gives libaom's stage hashes
    /// (rec / lf / cdef / sr / lr) and each output picture the vector's MD5. A vector stops at its first difference (later
    /// frames predict from it). AV1_REC_DUMP_DIR: the reconstruction of a differing frame (int32 samples, plane by plane,
    /// crop size) for comparison with av1hdr_dump's AV1_REC_DUMP.
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "NotOnWebGL")]
    public async Task Av1Recon_AllFrames_MatchLibaomReconstruction()
    {
        var want = new Dictionary<string, List<Dictionary<string, string>>>();
        using (var gz = new System.IO.Compression.GZipStream(new MemoryStream(ReadEmbedded(Av1VectorPrefix + "libaom_headers.tsv.gz")), System.IO.Compression.CompressionMode.Decompress))
        using (var rd = new StreamReader(gz))
        {
            string? l;
            while ((l = rd.ReadLine()) != null)
            {
                int tab = l.IndexOf('\t');
                if (tab < 0) continue;
                if (!want.TryGetValue(l[..tab], out var list)) want[l[..tab]] = list = new List<Dictionary<string, string>>();
                var d = new Dictionary<string, string>();
                foreach (System.Text.RegularExpressions.Match mm in System.Text.RegularExpressions.Regex.Matches(l, @" (rec|lf|cdef|sr|lr)=([0-9a-f]{8})"))
                    d[mm.Groups[1].Value] = mm.Groups[2].Value;
                list.Add(d);
            }
        }
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            int intraOk = 0, interOk = 0, outputs = 0, intrabc = 0, unsupported = 0, existingSkipped = 0;
            foreach (var v in Av1Vectors().Where(x => x.Name.EndsWith(".ivf", StringComparison.Ordinal)))
            {
                int before = failures.Count;
                if (!want.TryGetValue(v.Name, out var lines)) continue;
                using var pipe = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecodePipelineGpu(acc);
                async Task<string> FrameHash(int planes)
                {
                    var fb = await pipe.FrameBuffer.CopyToHostAsync();
                    uint h = 2166136261u;
                    for (int p = 0; p < planes; p++)
                    {
                        var (at, stride, w, ht) = pipe.Plane(p);
                        for (int y = 0; y < ht; y++)
                            for (int x = 0; x < w; x++) { h ^= (uint)fb[at + y * stride + x]; h *= 16777619u; }
                    }
                    return h.ToString("x8");
                }
                async Task<string> OutputMd5(SpawnDev.Codecs.Video.Av1.Av1SequenceHeader sh)
                {
                    var fb = await pipe.OutputFrame.CopyToHostAsync();
                    var bytes = new List<byte>();
                    for (int p = 0; p < 3; p++)
                    {
                        var (at, stride, w, ht) = pipe.Plane(p < sh.NumPlanes ? p : 1);
                        if (p >= sh.NumPlanes) { var (_, _, w0, h0) = pipe.Plane(0); w = (w0 + 1) >> 1; ht = (h0 + 1) >> 1; }
                        for (int y = 0; y < ht; y++)
                            for (int x = 0; x < w; x++)
                            {
                                int val = p < sh.NumPlanes ? fb[at + y * stride + x] : 1 << (sh.BitDepth - 1);
                                bytes.Add((byte)val);
                                if (sh.BitDepth > 8) bytes.Add((byte)(val >> 8));
                            }
                    }
                    return Md5Hex(bytes.ToArray());
                }
                var parser = new Av1ObuParser();
                int n = 0, outIdx = 0;
                bool broken = false;
                try
                {
                    foreach (var tu in v.TemporalUnits)
                    {
                        // frames parsed one at a time (a frame header reads the reference state its predecessors left);
                        // aomdec outputs one picture per temporal unit: its last shown frame
                        string? tuMd5 = null;
                        bool tuShown = false;
                        foreach (var f in parser.ParseTemporalUnit(tu))
                        {
                            var sh = parser.Sequence!;
                            if (f.Header.ShowExistingFrame)
                            {
                                if (f.Header.FrameType == Av1FrameType.Key) pipe.ShowExistingKeyFrame(f.Header.FrameToShowMapIdx);
                                tuShown = true; tuMd5 = null;   // its output: the slot's picture (not compared yet)
                            }
                            else
                            {
                                if (f.Header.AllowIntrabc) intrabc++;   // intra block copy frames (compared too)
                                if (!broken && n < lines.Count)
                                {
                                    var w = lines[n];
                                    string stage = "rec";
                                    int err = await pipe.ParseFrameAsync(tu, f, sh, parser.References);
                                    if (err == 0) err = await pipe.ReconstructAsync();
                                    bool ok = err == 0 && w.TryGetValue("rec", out var wr) && await FrameHash(sh.NumPlanes) == wr;
                                    if (ok && w.TryGetValue("lf", out var wl)) { stage = "lf"; await pipe.DeblockAsync(); ok = await FrameHash(sh.NumPlanes) == wl; }
                                    if (ok && w.TryGetValue("cdef", out var wc)) { stage = "cdef"; await pipe.CdefAsync(); ok = await FrameHash(sh.NumPlanes) == wc; }
                                    if (ok && f.Header.UseSuperres && w.TryGetValue("sr", out var ws)) { stage = "sr"; await pipe.SuperresAsync(); ok = await FrameHash(sh.NumPlanes) == ws; }
                                    if (ok && w.TryGetValue("lr", out var wlr)) { stage = "lr"; await pipe.LoopRestorationAsync(); ok = await FrameHash(sh.NumPlanes) == wlr; }
                                    string kind = f.Header.FrameIsIntra ? "intra" : "inter";
                                    if (err == (int)SpawnDev.Codecs.Video.Av1.Decoder.Av1DecodeError.Unsupported) { unsupported++; broken = true; }
                                    else if (err != 0) { failures.Add($"{v.Name} frame {n + 1} ({kind}): error {err}"); broken = true; }
                                    else if (!ok)
                                    {
                                        failures.Add($"{v.Name} frame {n + 1} ({kind}): {stage} differs");
                                        broken = true;
                                        string? dumpDir = Environment.GetEnvironmentVariable("AV1_REC_DUMP_DIR");
                                        if (stage == "rec" && !string.IsNullOrEmpty(dumpDir))
                                        {
                                            var fb = await pipe.FrameBuffer.CopyToHostAsync();
                                            using var fs = new FileStream(Path.Combine(dumpDir, $"{v.Name}.f{n + 1}.rec"), FileMode.Create);
                                            for (int p = 0; p < sh.NumPlanes; p++)
                                            {
                                                var (at, stride, pw, ph) = pipe.Plane(p);
                                                for (int y = 0; y < ph; y++)
                                                    for (int x = 0; x < pw; x++) fs.Write(BitConverter.GetBytes(fb[at + y * stride + x]));
                                            }
                                            var grid = await pipe.ModeInfo.SubView(0, (long)f.Header.MiRows * f.Header.MiCols * Av1Mi.Stride).CopyToHostAsync();
                                            var sbm = new System.Text.StringBuilder();
                                            if (f.Header.FrameIsIntra) Av1MiHash(grid, f.Header.MiRows, f.Header.MiCols, sbm);
                                            else Av1InterMiHash(grid, f.Header.MiRows, f.Header.MiCols, sbm);
                                            File.WriteAllText(Path.Combine(dumpDir, $"{v.Name}.f{n + 1}.mi.txt"), sbm.ToString());
                                        }
                                    }
                                    else
                                    {
                                        if (f.Header.FrameIsIntra) intraOk++; else interOk++;
                                        if (f.Header.ShowFrame)
                                        {
                                            await pipe.FilmGrainAsync(f.Header.FilmGrain, sh);
                                            tuMd5 = await OutputMd5(sh);
                                            tuShown = true;
                                        }
                                    }
                                    if (!broken) pipe.EndFrame();
                                }
                                n++;
                            }
                            Av1FrameHeaderReader.UpdateReferences(parser.References, parser.Sequence!, f.Header);
                            if (failures.Count - before > 3) goto nextFile;   // more would only follow from these; the other files are still checked
                        }
                        if (tuShown)
                        {
                            if (tuMd5 == null) existingSkipped++;
                            else if (outIdx < v.Frames.Length)
                            {
                                if (tuMd5 != v.Frames[outIdx].Md5) failures.Add($"{v.Name} output {outIdx + 1}: MD5 differs");
                                outputs++;
                            }
                            outIdx++;
                        }
                    }
                }
                catch (Exception ex) { failures.Add($"{v.Name} frame {n + 1}: {ex.GetType().Name}: {ex.Message}"); }
            nextFile:;
            }
            Console.WriteLine($"AV1 reconstruction, all frames: intra {intraOk}, inter {interOk} equal through every stage; {outputs} output MD5s; " +
                $"{unsupported} vectors stopped at a tool not yet decoded, {intrabc} intrabc, {existingSkipped} show-existing outputs not compared");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Inter blocks whose transform is split unevenly, one part of 16x16 and four of 8x8 for example: the loop filter goes by the size of each part (libaom's get_transform_size,
    /// inter_tx_size). None of the conformance vectors has such a block, so these are two files of libaom's with large blocks (TestData/Av1Uneven/SOURCES.md), and the pictures those that
    /// dav1d and libaom both decode.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1Decoder_UnevenTransformSplits_AreFilteredByTheirSizes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecoderGpu(acc);
            var failures = new List<string>();
            foreach (string name in new[] { "uneven16.ivf", "uneven32_10bit.ivf" })
            {
                const string prefix = "SpawnDev.Codecs.Demo.Shared.TestData.Av1Uneven.";
                string[] expected = System.Text.Encoding.ASCII.GetString(ReadEmbedded(prefix + name + ".md5")).Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
                int i = 0, uneven = 0, inter = 0, filtered = 0;
                await foreach (var pic in dec.DecodeFileAsync(ReadEmbedded(prefix + name)))
                {
                    int[] state = await dec.Pipeline.State.CopyToHostAsync();
                    int cols = state[Av1FrameMeta.MiCols], rows = state[Av1FrameMeta.MiRows];
                    int[] mi = await dec.Pipeline.ModeInfo.SubView(0, (long)rows * cols * Av1Mi.Stride).CopyToHostAsync();
                    if (state[Av1FrameMeta.LfLevel] != 0 | state[Av1FrameMeta.LfLevel + 1] != 0) filtered++;
                    var sizes = new Dictionary<int, HashSet<int>>();
                    for (int m = 0; m < mi.Length; m += Av1Mi.Stride)
                        if (mi[m + Av1Mi.RefFrame] > 0 & mi[m + Av1Mi.Skip] == 0)
                        {
                            if (!sizes.TryGetValue(mi[m + Av1Mi.Origin], out var set)) sizes[mi[m + Av1Mi.Origin]] = set = new HashSet<int>();
                            set.Add(mi[m + Av1Mi.InterTxSize]);
                        }
                    inter += sizes.Count;
                    uneven += sizes.Values.Count(s => s.Count > 1);
                    if (i < expected.Length && Md5Hex(pic.Planes) != expected[i]) failures.Add($"{name} picture {i + 1}: MD5 differs");
                    i++;
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {i} pictures, {filtered} filtered; {inter} inter blocks with coefficients, {uneven} of them with transforms of more than one size");
                if (i != expected.Length) failures.Add($"{name}: {i} pictures, not {expected.Length}");
                if (uneven == 0 || filtered == 0) failures.Add($"{name}: no block with transforms of more than one size in a filtered frame");
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Files with quantizer matrices (TestData/Av1Matrix, scripts/video/make_av1_matrix_fixtures.py), of every level, format and three kinds of encoder settings: every picture is libdav1d's.
    /// Up to 1.1.21 the decoder took the matrices for none, without a word: such files came out with too much or too little of every coefficient but the first.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1DecoderGpu_QuantizerMatrices_MatchDav1d()
    {
        const string prefix = "SpawnDev.Codecs.Demo.Shared.TestData.Av1Matrix.";
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            int pictures = 0, files = 0;
            foreach (string line in System.Text.Encoding.ASCII.GetString(ReadEmbedded(prefix + "videos.tsv")).Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                string[] r = line.Trim().Split('\t'), want = r[4].Split(',');
                files++;
                using var dec = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecoderGpu(acc);
                int i = 0, luma = int.Parse(r[1]) * int.Parse(r[2]);
                await foreach (var pic in dec.DecodeFileAsync(ReadEmbedded(prefix + r[0])))
                {
                    byte[] planes = r[3] == "gray" ? pic.Planes[..luma] : pic.Planes;
                    if (i >= want.Length || Md5Hex(planes) != want[i]) failures.Add($"{r[0]} ({r[1]}x{r[2]} {r[3]}) picture {i + 1}: MD5 differs");
                    i++;
                    pictures++;
                }
                if (i != want.Length) failures.Add($"{r[0]}: {i} pictures, want {want.Length}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 quantizer matrices, {pictures} pictures of {files} files against libdav1d, {failures.Count} failures");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(40)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Inter blocks whose transform is split unevenly, one part of 16x16 and four of 8x8 for example: the loop filter goes by the size of each part (libaom's get_transform_size,
    /// inter_tx_size). None of the conformance vectors has such a block, so these are two files of libaom's with large blocks (TestData/Av1Uneven/SOURCES.md), and the pictures those that
    /// dav1d and libaom both decode.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1Decoder_UnevenTransformSplits_AreFilteredByTheirSizes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecoderGpu(acc);
            var failures = new List<string>();
            foreach (string name in new[] { "uneven16.ivf", "uneven32_10bit.ivf" })
            {
                const string prefix = "SpawnDev.Codecs.Demo.Shared.TestData.Av1Uneven.";
                string[] expected = System.Text.Encoding.ASCII.GetString(ReadEmbedded(prefix + name + ".md5")).Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
                int i = 0, uneven = 0, inter = 0, filtered = 0;
                await foreach (var pic in dec.DecodeFileAsync(ReadEmbedded(prefix + name)))
                {
                    int[] state = await dec.Pipeline.State.CopyToHostAsync();
                    int cols = state[Av1FrameMeta.MiCols], rows = state[Av1FrameMeta.MiRows];
                    int[] mi = await dec.Pipeline.ModeInfo.SubView(0, (long)rows * cols * Av1Mi.Stride).CopyToHostAsync();
                    if (state[Av1FrameMeta.LfLevel] != 0 | state[Av1FrameMeta.LfLevel + 1] != 0) filtered++;
                    var sizes = new Dictionary<int, HashSet<int>>();
                    for (int m = 0; m < mi.Length; m += Av1Mi.Stride)
                        if (mi[m + Av1Mi.RefFrame] > 0 & mi[m + Av1Mi.Skip] == 0)
                        {
                            if (!sizes.TryGetValue(mi[m + Av1Mi.Origin], out var set)) sizes[mi[m + Av1Mi.Origin]] = set = new HashSet<int>();
                            set.Add(mi[m + Av1Mi.InterTxSize]);
                        }
                    inter += sizes.Count;
                    uneven += sizes.Values.Count(s => s.Count > 1);
                    if (i < expected.Length && Md5Hex(pic.Planes) != expected[i]) failures.Add($"{name} picture {i + 1}: MD5 differs");
                    i++;
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}: {i} pictures, {filtered} filtered; {inter} inter blocks with coefficients, {uneven} of them with transforms of more than one size");
                if (i != expected.Length) failures.Add($"{name}: {i} pictures, not {expected.Length}");
                if (uneven == 0 || filtered == 0) failures.Add($"{name}: no block with transforms of more than one size in a filtered frame");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(40)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The public decoder: every conformance vector (IVF and Matroska files, read by Av1Packets) decoded with
    /// Av1DecoderGpu.DecodeFileAsync gives each output picture the vector's MD5 (aomdec --rawvideo: tight planar, 16-bit
    /// little endian above 8 bits, grey chroma for monochrome), show-existing frames, film grain and intra block copy
    /// included.
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "NotOnWebGL")]
    public async Task Av1Decoder_ConformanceVectors_MatchOutputMd5()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            int vectors = 0, pictures = 0;
            foreach (var v in Av1Vectors())
            {
                using var dec = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecoderGpu(acc);
                int i = 0, before = failures.Count;
                try
                {
                    await foreach (var pic in dec.DecodeFileAsync(ReadEmbedded(Av1VectorPrefix + v.Name)))
                    {
                        if (i >= v.Frames.Length) { failures.Add($"{v.Name}: more pictures than the MD5 list ({v.Frames.Length})"); break; }
                        var (md5, w, h) = v.Frames[i];
                        string got = Md5Hex(pic.Planes);
                        if (pic.Format.Width != w || pic.Format.Height != h) failures.Add($"{v.Name} picture {i + 1}: {pic.Format.Width}x{pic.Format.Height}, want {w}x{h}");
                        else if (got != md5) failures.Add($"{v.Name} picture {i + 1}: MD5 differs");
                        i++;
                        pictures++;
                        if (failures.Count - before > 3) break;   // the other files are still checked
                    }
                    if (i < v.Frames.Length && !failures.Any(f => f.StartsWith(v.Name))) failures.Add($"{v.Name}: {i} pictures, want {v.Frames.Length}");
                }
                catch (Exception ex) { failures.Add($"{v.Name} picture {i + 1}: {ex.GetType().Name}: {ex.Message}"); }
                vectors++;
            }
            Console.WriteLine($"Av1DecoderGpu: {vectors} vectors, {pictures} pictures equal to the vectors' MD5s");
            NoFailures(failures);
            True(pictures > 500, $"only {pictures} pictures compared");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// SVT-AV1 MP4 clips as ComfyUI's SaveVideo writes AV1 (TestData/Av1Conformance/svt: CRF 24 and lossless, plain
    /// ffmpeg MP4): Av1DecoderGpu.DecodeFileAsync gives every picture libaom aomdec's MD5 for the same bitstream.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1Decoder_SvtAv1Mp4Clips_MatchLibaomMd5()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            int pictures = 0;
            foreach (string clip in new[] { "cartoon_512x384_16f_crf24", "cartoon_512x384_16f_lossless" })
            {
                var want = System.Text.Encoding.ASCII.GetString(ReadEmbedded(Av1VectorPrefix + "svt." + clip + ".md5")).Split('\n')
                    .Select(l => l.Trim()).Where(l => l.Length > 0).Select(l => l.Split(' ')[0]).ToArray();
                using var dec = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecoderGpu(acc);
                int i = 0;
                await foreach (var pic in dec.DecodeFileAsync(ReadEmbedded(Av1VectorPrefix + "svt." + clip + ".mp4")))
                {
                    string got = Md5Hex(pic.Planes);
                    if (i >= want.Length || got != want[i]) failures.Add($"{clip} picture {i + 1}: MD5 differs");
                    i++;
                    pictures++;
                }
                if (i != want.Length) failures.Add($"{clip}: {i} pictures, want {want.Length}");
            }
            Console.WriteLine($"Av1DecoderGpu, SVT-AV1 MP4 clips: {pictures} pictures equal to aomdec's");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Files with palettes (TestData/Av1Palette, scripts/video/make_av1_palette_fixtures.py), 4:2:0 and 4:4:4: every picture is libdav1d's. 1.1.17 to 1.1.20 had them wrong:
    /// pair_*: two 4x16 (16x4) blocks of one 8x8 column (row) shared one palette, and both were drawn with the colours of the second.
    /// edge_*: the color map of a block over the right or the bottom edge was written over what comes after it in memory.
    /// chroma_420, default (libaom's default settings): the chroma map of the second of two 4x16 (16x4) blocks began inside the chroma block both share, and ended in the next one's.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1DecoderGpu_Palettes_MatchDav1d()
    {
        const string prefix = "SpawnDev.Codecs.Demo.Shared.TestData.Av1Palette.";
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            int pictures = 0, files = 0;
            foreach (string line in System.Text.Encoding.ASCII.GetString(ReadEmbedded(prefix + "videos.tsv")).Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                string[] r = line.Trim().Split('\t'), want = r[4].Split(',');
                files++;
                using var dec = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecoderGpu(acc);
                int i = 0;
                await foreach (var pic in dec.DecodeFileAsync(ReadEmbedded(prefix + r[0])))
                {
                    if (i >= want.Length || Md5Hex(pic.Planes) != want[i]) failures.Add($"{r[0]} ({r[1]}x{r[2]} {r[3]}) picture {i + 1}: MD5 differs");
                    i++;
                    pictures++;
                }
                if (i != want.Length) failures.Add($"{r[0]}: {i} pictures, want {want.Length}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 palettes, {pictures} pictures of {files} files against libdav1d, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Every division of a 16x16 area into blocks that may have a palette (8x8, 8x16, 16x8, 16x16, four 4x16, four 16x4), at every place of small frames: each block has its own
    /// position in the palette pool, inside the pool.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task Av1Palette_EveryBlockHasItsOwnColours()
    {
        await Task.CompletedTask;
        // origins (row, column in 4x4 units) of the blocks of each division
        (int R, int C)[][] divisions =
        {
            new[] { (0, 0) }, new[] { (0, 0), (2, 0) }, new[] { (0, 0), (0, 2) }, new[] { (0, 0), (0, 2), (2, 0), (2, 2) },
            new[] { (0, 0), (0, 1), (0, 2), (0, 3) }, new[] { (0, 0), (1, 0), (2, 0), (3, 0) },
        };
        int checks = 0;
        for (int miRows = 4; miRows <= 12; miRows += 2)
            for (int miCols = 4; miCols <= 12; miCols += 2)
            {
                int cols8 = (miCols + 1) >> 1, positions = ((miRows + 1) >> 1) * cols8, areas = (miRows / 4) * (miCols / 4);
                // each area's division from a counter, so that neighbours meet in every combination
                for (int seed = 0; seed < divisions.Length * divisions.Length; seed++)
                {
                    var used = new HashSet<int>();
                    for (int area = 0; area < areas; area++)
                    {
                        int row = area / (miCols / 4) * 4, col = area % (miCols / 4) * 4;
                        var division = divisions[(area % 2 == 0 ? seed : seed / divisions.Length) % divisions.Length];
                        foreach (var (r, c) in division)
                        {
                            int at = SpawnDev.Codecs.Video.Av1.Decoder.Av1ParseKernels.PalettePosition(cols8, row + r, col + c);
                            True(at >= 0 && at < positions, $"{miRows}x{miCols}: the block at ({row + r}, {col + c}) has position {at} of {positions}");
                            True(used.Add(at), $"{miRows}x{miCols}: the block at ({row + r}, {col + c}) has position {at}, which another block has");
                            checks++;
                        }
                    }
                }
            }
        Console.WriteLine($"[report] {checks} blocks, each with its own palette position");
    }

    /// <summary>The color maps of the blocks of a 16x16 area, for every division of it and in every chroma format: each pixel of the area is in one of them.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task Av1Palette_ColorMapsLieSideBySide()
    {
        await Task.CompletedTask;
        const int stride = 64, row = 4, col = 8;   // the area's place in a frame, in 4x4 units
        foreach (var (high, wide) in new[] { (4, 4), (2, 4), (4, 2), (2, 2), (4, 1), (1, 4) })
            foreach (var (ssx, ssy) in new[] { (0, 0), (1, 0), (1, 1) })
            {
                var pixels = new int[stride * stride];
                for (int r = 0; r < 4; r += high)
                    for (int c = 0; c < 4; c += wide)
                    {
                        // libaom is_chroma_reference: of blocks that share a chroma block the last one has its palette
                        if (ssy != 0 && high == 1 && r % 2 == 0 || ssx != 0 && wide == 1 && c % 2 == 0) continue;
                        int at = SpawnDev.Codecs.Video.Av1.Decoder.Av1ParseKernels.ColorMapOffset(stride, row + r, col + c, ssx, ssy);
                        for (int y = 0; y < Math.Max(4, high * 4 >> ssy); y++)
                            for (int x = 0; x < Math.Max(4, wide * 4 >> ssx); x++) pixels[at + y * stride + x]++;
                    }
                for (int y = 0; y < stride; y++)
                    for (int x = 0; x < stride; x++)
                    {
                        bool inside = y >= row * 4 >> ssy && y < (row + 4) * 4 >> ssy && x >= col * 4 >> ssx && x < (col + 4) * 4 >> ssx;
                        True(pixels[y * stride + x] == (inside ? 1 : 0), $"blocks of {wide * 4}x{high * 4}, subsampling {ssx} {ssy}: the pixel ({x}, {y}) is in {pixels[y * stride + x]} maps");
                    }
            }
    }

    /// <summary>The color maps have room for every block that starts inside a frame, whatever the frame's size.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task Av1Palette_ColorMapsHoldBlocksOverTheEdge()
    {
        await Task.CompletedTask;
        for (int mi = 2; mi <= 70; mi += 2)
        {
            int side = SpawnDev.Codecs.Video.Av1.Decoder.Av1ParseKernels.ColorMapSide(mi);
            for (int block = 1; block <= 16; block *= 2)
                for (int at = 0; at < mi; at += block)
                    True((at + block) * 4 <= side, $"a frame of {mi * 4}: the block of {block * 4} at {at * 4} ends behind the map's {side}");
        }
    }

    /// <summary>av1hdr_dump.c's inter-frame "mii=" hash over the mode-info grid (fields by block kind).</summary>
    private static string Av1InterMiHash(int[] mi, int miRows, int miCols, System.Text.StringBuilder? dump = null)
    {
        uint h = 2166136261u;
        Span<int> v = stackalloc int[24];
        for (int r = 0; r < miRows; r++)
            for (int c = 0; c < miCols; c++)
            {
                int b = (r * miCols + c) * Av1Mi.Stride;
                int n = 0;
                int rf0 = mi[b + Av1Mi.RefFrame], rf1 = mi[b + Av1Mi.RefFrame1];
                v[n++] = mi[b + Av1Mi.BSize] - 1; v[n++] = mi[b + Av1Mi.YMode]; v[n++] = mi[b + Av1Mi.Skip]; v[n++] = mi[b + Av1Mi.SkipMode];
                v[n++] = mi[b + Av1Mi.Segment]; v[n++] = rf0; v[n++] = rf1;
                if (rf0 <= 0)
                {
                    int uv = mi[b + Av1Mi.UvMode], ang = mi[b + Av1Mi.AngleDelta], fi = mi[b + Av1Mi.FilterIntra], pal = mi[b + Av1Mi.PaletteSize];
                    v[n++] = uv; v[n++] = (ang & 15) - 3; v[n++] = uv >= 1 && uv <= 8 ? (ang >> 4) - 3 : 0;
                    v[n++] = uv == 13 ? mi[b + Av1Mi.Cfl] : 0;
                    v[n++] = pal & 0xFF; v[n++] = pal >> 8; v[n++] = fi & 1; v[n++] = (fi & 1) != 0 ? fi >> 1 : 0;
                }
                else
                {
                    v[n++] = mi[b + Av1Mi.Mv0]; v[n++] = rf1 > 0 ? mi[b + Av1Mi.Mv1] : 0;
                    v[n++] = mi[b + Av1Mi.InterpFilter]; v[n++] = mi[b + Av1Mi.MotionMode];
                    if (rf1 == 0)
                    {
                        int ii = mi[b + Av1Mi.InterIntra];
                        v[n++] = ii & 15; v[n++] = (ii >> 4) & 1; v[n++] = ((ii >> 4) & 1) != 0 ? ii >> 5 : 0;
                    }
                    else if (rf1 > 0)
                    {
                        int ct = mi[b + Av1Mi.CompType], type = ct & 15, ci = mi[b + Av1Mi.CompIdx];
                        v[n++] = type; v[n++] = type == 2 ? (ct >> 4) & 15 : 0; v[n++] = type == 2 ? (ct >> 8) & 1 : 0;
                        v[n++] = type == 3 ? (ct >> 9) & 1 : 0; v[n++] = ci & 1; v[n++] = ci >> 1;
                    }
                }
                for (int i = 0; i < n; i++) { h ^= (uint)v[i]; h *= 16777619u; }
                if (dump != null)
                {
                    dump.Append(r).Append(' ').Append(c);
                    for (int i = 0; i < n; i++) dump.Append(' ').Append(v[i]);
                    dump.Append('\n');
                }
            }
        return h.ToString("x8");
    }

    /// <summary>
    /// Phase 4b: every frame of every vector parsed in decode order on the accelerator (entropy contexts, segmentation maps
    /// and show-existing key frames carried through the reference slots) gives libaom's mode info: mi= on intra frames,
    /// mii= on inter frames (temporal MVs from the projected motion field included). Intrabc frames wait for phase 4d.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1Parse_AllFrames_ModeInfoMatchesLibaom()
    {
        var want = new Dictionary<string, List<string>>();
        using (var gz = new System.IO.Compression.GZipStream(new MemoryStream(ReadEmbedded(Av1VectorPrefix + "libaom_headers.tsv.gz")), System.IO.Compression.CompressionMode.Decompress))
        using (var rd = new StreamReader(gz))
        {
            string? l;
            while ((l = rd.ReadLine()) != null)
            {
                int tab = l.IndexOf('\t');
                if (tab < 0) continue;
                if (!want.TryGetValue(l[..tab], out var list)) want[l[..tab]] = list = new List<string>();
                var mm = System.Text.RegularExpressions.Regex.Match(l, @" (mi|mii)=([0-9a-f]{8})");
                list.Add(mm.Success ? mm.Groups[2].Value : "");
            }
        }
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            int intraOk = 0, interOk = 0, interCompared = 0, refMvFrames = 0, intrabc = 0;
            foreach (var v in Av1Vectors().Where(x => x.Name.EndsWith(".ivf", StringComparison.Ordinal)))
            {
                int before = failures.Count;
                if (!want.TryGetValue(v.Name, out var lines)) continue;
                using var pipe = new SpawnDev.Codecs.Video.Av1.Decoder.Av1DecodePipelineGpu(acc);
                var parser = new Av1ObuParser();
                int n = 0;
                bool broken = false;
                try
                {
                    foreach (var tu in v.TemporalUnits)
                        foreach (var f in parser.ParseTemporalUnit(tu))
                        {
                            if (f.Header.ShowExistingFrame)
                            {
                                if (f.Header.FrameType == Av1FrameType.Key) pipe.ShowExistingKeyFrame(f.Header.FrameToShowMapIdx);
                            }
                            else
                            {
                                if (f.Header.AllowIntrabc) intrabc++;   // intra block copy frames (compared too)
                                if (!broken && n < lines.Count)
                                {
                                    int err = await pipe.ParseFrameAsync(tu, f, parser.Sequence!, parser.References);
                                    if (err != 0) { failures.Add($"{v.Name} frame {n + 1}: parse error {err}"); broken = true; }
                                    else
                                    {
                                        var grid = await pipe.ModeInfo.SubView(0, (long)f.Header.MiRows * f.Header.MiCols * Av1Mi.Stride).CopyToHostAsync();
                                        bool intra = f.Header.FrameIsIntra;
                                        string got = intra ? Av1MiHash(grid, f.Header.MiRows, f.Header.MiCols) : Av1InterMiHash(grid, f.Header.MiRows, f.Header.MiCols);
                                        bool ok = got == lines[n];
                                        if (intra) { if (ok) intraOk++; }
                                        else
                                        {
                                            interCompared++;
                                            if (ok) interOk++;
                                        }
                                        string? dumpDir = Environment.GetEnvironmentVariable("AV1_MI_DUMP_DIR");
                                        if (!ok && !intra && !string.IsNullOrEmpty(dumpDir))
                                        {
                                            // diagnosis: the cells in av1hdr_dump.c's AV1_MI_DUMP format (inter: the mii= fields)
                                            var sb = new System.Text.StringBuilder();
                                            Av1InterMiHash(grid, f.Header.MiRows, f.Header.MiCols, sb);
                                            File.WriteAllText(Path.Combine(dumpDir, $"{v.Name}.f{n + 1}.txt"), sb.ToString());
                                        }
                                        if (!ok)
                                        {
                                            failures.Add($"{v.Name} frame {n + 1} ({(intra ? "intra" : "inter")}): mode info differs");
                                            broken = true;   // later frames depend on this one
                                        }
                                        if (!intra && f.Header.UseRefFrameMvs) refMvFrames++;
                                        pipe.EndFrame();
                                        string? symDir = Environment.GetEnvironmentVariable("AV1_SYM_TRACE_DIR");
                                        if (SpawnDev.Codecs.Video.Av1.Decoder.Av1SymbolGpu.Trace && !string.IsNullOrEmpty(symDir)
                                            && (Environment.GetEnvironmentVariable("AV1_SYM_TRACE_VECTOR") ?? "").Split(',').Contains(v.Name))
                                        {
                                            // diagnosis: the frame's CDF reads ("symbol nsyms rng icdf0" as av1hdr_dump.c's AV1_SYM_TRACE lines, then the CDF offset)
                                            var tr = await pipe.SymbolTrace.CopyToHostAsync();
                                            var sbt = new System.Text.StringBuilder();
                                            int cnt = Math.Min(tr[0], SpawnDev.Codecs.Video.Av1.Decoder.Av1SymbolGpu.TraceEntries);
                                            for (int k = 0; k < cnt; k++)
                                                sbt.Append(tr[1 + k * 5]).Append(' ').Append(tr[2 + k * 5]).Append(' ').Append((uint)tr[3 + k * 5]).Append(' ').Append(tr[4 + k * 5]).Append(' ').Append(tr[5 + k * 5]).Append('\n');
                                            File.WriteAllText(Path.Combine(symDir, $"{v.Name}.f{n + 1}.sym"), sbt.ToString());
                                        }
                                        string? fcDir = Environment.GetEnvironmentVariable("AV1_FC_DUMP_DIR");
                                        if (!string.IsNullOrEmpty(fcDir))
                                        {
                                            // diagnosis: our saved context, in the order of av1hdr_dump.c's AV1_FC_DUMP file
                                            var fcx = await pipe.FrameContext.SubView(0, SpawnDev.Codecs.Video.Av1.Decoder.Av1ContextLayout.Size).CopyToHostAsync();
                                            using var fs = new FileStream(Path.Combine(fcDir, v.Name + ".fc"), FileMode.Append);
                                            foreach (int e in fcx) { fs.WriteByte((byte)e); fs.WriteByte((byte)(e >> 8)); }
                                        }
                                    }
                                }
                                n++;
                            }
                            Av1FrameHeaderReader.UpdateReferences(parser.References, parser.Sequence!, f.Header);
                            if (failures.Count - before > 3) goto nextFile;   // more would only follow from these; the other files are still checked
                        }
                }
                catch (Exception ex) { failures.Add($"{v.Name} frame {n + 1}: {ex.GetType().Name}: {ex.Message}"); }
            nextFile:;
            }
            Console.WriteLine($"AV1 parse, all frames: intra {intraOk} equal, inter {interOk} of {interCompared} equal; use_ref_frame_mvs frames {refMvFrames}; intrabc {intrabc}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
