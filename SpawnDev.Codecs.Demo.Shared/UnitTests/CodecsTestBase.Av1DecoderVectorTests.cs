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
}
