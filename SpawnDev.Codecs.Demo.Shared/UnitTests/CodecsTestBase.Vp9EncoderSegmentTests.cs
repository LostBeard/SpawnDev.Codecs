// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Vp9EncoderGpu.Segments: blocks with a quantizer, a loop filter level, a reference or stillness of their segment's own, by a map or by how busy the picture is, and what is
// sent of all that from frame to frame.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Eight segments as columns of a panning picture, flat above and busy below: our decoder and ffmpeg show the encoder's reconstruction, every block has its position's segment and
    /// does what that says, and a frame sends the map and the features only where a decoder does not have them.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_Segments_DecodersShowWhatTheEncoderKeeps()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            const int frames = 8, mapChanges = 2, without = 4, featuresChange = 6;
            const Vp9SegmentReference intra = Vp9SegmentReference.Intra, last = Vp9SegmentReference.Last, golden = Vp9SegmentReference.Golden, altRef = Vp9SegmentReference.AltRef;
            var failures = new List<string>();
            var report = new List<string>();
            Vp9Segments Relative(ArrayView1D<byte, Stride1D.Dense>? map) => new() { Quantizer = new int?[] { -80, -40, null, 0, 20, 50, 90, 155 }, FilterLevel = new int?[] { -24, -8, 6, null, 20 }, Map = map };
            Vp9Segments Absolute(ArrayView1D<byte, Stride1D.Dense>? map) => new()
                { Absolute = true, Quantizer = new int?[] { 1, 40, 70, 100, 130, 170, 210, 255 }, FilterLevel = new int?[] { 0, 4, 8, 16, null, 30, 40, 63 }, Map = map };
            // segment 5 repeats LAST and 6 GOLDEN, unfiltered
            Vp9Segments Named(ArrayView1D<byte, Stride1D.Dense>? map) => new()
            {
                Reference = new Vp9SegmentReference?[] { null, last, golden, altRef, intra, null, golden, null }, Still = new[] { false, false, false, false, false, true, true },
                Quantizer = new int?[] { 10, null, null, null, -20 }, FilterLevel = new int?[] { null, null, null, null, null, -63, -63 }, Map = map,
            };
            Vp9Segments ByActivity(ArrayView1D<byte, Stride1D.Dense>? map) => Vp9Segments.AdaptiveQuantization();
            var cases = new (string Name, int W, int H, int Q, int Tiles, bool Resilient, Func<ArrayView1D<byte, Stride1D.Dense>?, Vp9Segments> Segments)[]
            {
                ("quantizers and levels", 320, 192, 90, 0, false, Relative),
                ("quantizers and levels, odd size", 175, 143, 60, 0, false, Relative),
                ("absolute", 320, 192, 90, 0, false, Absolute),
                ("references and stillness", 320, 192, 60, 0, false, Named),
                ("references and stillness, odd size", 175, 143, 110, 0, false, Named),
                ("by activity", 320, 192, 90, 0, false, ByActivity),
                ("by activity, no loop filter", 320, 192, 90, 0, false, ByActivity),
                ("references and stillness, tiles, error resilient", 528, 136, 100, 1, true, Named),
                ("quantizers and levels, tiles", 528, 136, 100, 1, false, Relative),
                ("references, lossless", 175, 143, 0, 0, false, m => new() { Quantizer = new int?[] { 200, 100 }, Reference = new Vp9SegmentReference?[] { null, last, golden, altRef, intra }, Map = m }),
            };
            foreach (var (name, w, h, q, tiles, resilient, make) in cases)
            {
                int cols = (w + 15) / 16, rows = (h + 15) / 16, cw = (w + 1) / 2, ch = (h + 1) / 2;
                bool active = name.StartsWith("by activity");
                byte[] Y(int t)
                {
                    var p = Vp8PanPlane(w, h, 1, 0.75, 0.25, t, 0);
                    for (int y = 0; y < h; y++)
                        for (int x = 0; x < w; x++)
                        {
                            double fine = Math.Sin((x - 0.75 * t) * 1.9 + y * 0.7) * Math.Cos((y - 0.25 * t) * 1.6), wave = p[y * w + x];
                            // by activity: the slow wave alone would be as busy as the lower half
                            if (active && y < h / 2) wave = 128 + (wave - 128) * 0.15;
                            p[y * w + x] = (byte)Math.Clamp((int)Math.Round(wave + fine * (y < h / 2 ? active ? 8 : 3 : 34)), 0, 255);
                        }
                    return p;
                }
                // the segments as columns; once it has changed, those of the last row one position further left
                byte[] Map(bool changed) => Enumerable.Range(0, cols * rows).Select(k => (byte)Math.Min(7, (k % cols + (changed && k / cols == rows - 1 ? 1 : 0)) * 8 / cols)).ToArray();
                using var map = acc.Allocate1D(Map(false));
                var segments = make(map.View);
                bool mapped = segments.Map != null, names = segments.Reference.Length > 0;
                Vp9EncoderGpu Encoder() => new(acc) { GoldenInterval = 2, LoopFilterLevel = q == 0 || active ? null : 24, TileColumnsLog2 = tiles, TileRowsLog2 = tiles, ErrorResilient = resilient };
                using var enc = Encoder();
                using var plain = Encoder();
                if (name.EndsWith("no loop filter")) enc.LoopFilterLevel = plain.LoopFilterLevel = 0;
                using var dec = new Vp9DecoderGpu(acc);
                var expected = new List<byte[]>();
                var packets = new List<(byte[] Bytes, bool Key)>();
                var sent = new List<string>();
                double[] error = new double[8], halves = new double[4], squares = new double[4];   // by segment; flat and busy half with segments, then without
                List<int> levels = new(), plainLevels = new();
                int[] pixels = new int[8], units = new int[8];
                int plainBytes = 0;
                bool whole = true;
                for (int n = 0; n < frames && whole; n++)
                {
                    string f = $"{name} {w}x{h} q{q} frame {n}";
                    if (n == mapChanges) map.View.CopyFromCPU(Map(true));
                    if (n == featuresChange) segments = make(map.View) is { StepPerOctave: null } s ? new() { Absolute = s.Absolute, Quantizer = s.Quantizer, FilterLevel = new int?[] { 1, 2, 3, 4, 5, s.Still.Length > 0 ? -63 : 6 },
                        Reference = s.Reference, Still = s.Still, Map = s.Map } : Vp9Segments.AdaptiveQuantization(0.3);
                    enc.Segments = n == without ? null : segments;
                    byte[] y = Y(n), u = Vp8PanPlane(cw, ch, 2, 0.75, 0.25, n, 1), v = Vp8PanPlane(cw, ch, 2, 0.75, 0.25, n, 2);
                    var (bytes, key) = await enc.EncodeFrameAsync(y, u, v, w, h, q);
                    var recon = await enc.ReadReconAsync();
                    if (key != (n == 0)) failures.Add($"{f}: {(key ? "a" : "no")} key frame");
                    Vp9VideoFrame? shown = null;
                    try { shown = await dec.DecodePacketAsync(bytes); }
                    catch (Exception ex) { failures.Add($"{f}: the decoder threw {ex.GetType().Name}: {ex.Message}"); whole = false; }
                    if (whole && (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon))) { failures.Add($"{f}: decoder != encoder reconstruction"); whole = false; }
                    if (q == 0 && !recon.AsSpan().SequenceEqual(y.Concat(u).Concat(v).ToArray())) failures.Add($"{f}: lossless, but not the source");
                    plainBytes += (await plain.EncodeFrameAsync(y, u, v, w, h, q)).Bytes.Length;
                    var plainRecon = await plain.ReadReconAsync();
                    levels.Add(enc.LastFilterLevel);
                    plainLevels.Add(plain.LastFilterLevel);

                    // what the frame sent
                    var said = enc.LastSegmentation;
                    sent.Add(!said.Enabled ? "-" : (said.UpdateMap ? said.TemporalUpdate ? "predicted map" : "map" : "") + (said.UpdateData ? "+features" : "") is { Length: > 0 } text ? text : "nothing");
                    if (said.Enabled == (n == without)) failures.Add($"{f}: segments {(said.Enabled ? "on" : "off")}");
                    if (n != without)
                    {
                        bool anew = n == 0 || resilient || n == without + 1;
                        // a key frame has no references to name, so that the frame after it has other features
                        if (said.UpdateData != (anew || n == featuresChange || names && n == 1)) failures.Add($"{f}: features {(said.UpdateData ? "" : "not ")}sent");
                        if (mapped && said.UpdateMap != (anew || n == mapChanges)) failures.Add($"{f}: map {(said.UpdateMap ? "" : "not ")}sent");
                        if (mapped && said.TemporalUpdate != (!anew && n == mapChanges)) failures.Add($"{f}: map {(said.TemporalUpdate ? "" : "not ")}predicted from the last one");
                        // what the blocks are
                        var (used, asMapped) = await enc.ReadSegmentsAsync();
                        if (!asMapped) failures.Add($"{f}: blocks of another segment than their position's");
                        for (int s = 0; s < 8; s++)
                        {
                            int all = used[s, 0] + used[s, 1] + used[s, 2] + used[s, 3];
                            units[s] += all;
                            if (n == 0 || !names) continue;
                            bool still = s < segments.Still.Length && segments.Still[s];
                            int named = s < segments.Reference.Length && segments.Reference[s] is { } r ? (int)r : still ? 1 : -1;
                            if (named >= 0 && used[s, named] != all) failures.Add($"{f}: segment {s} has {all - used[s, named]} of {all} units with another reference than its own");
                            if (still && (used[s, 4] != 0 || used[s, 5] != 0)) failures.Add($"{f}: segment {s} stands still, with {used[s, 4]} units with coefficients and {used[s, 5]} with vectors");
                        }
                    }
                    if (mapped && n != without)
                    {
                        var where = Map(n >= mapChanges);
                        int moved = 0;
                        for (int r = 0; r < h; r++)
                            for (int x = 0; x < w; x++)
                            {
                                int s = where[r / 16 * cols + x / 16], at = r * w + x;
                                error[s] += Math.Abs(recon[at] - y[at]);
                                pixels[s]++;
                                // still blocks of LAST, unfiltered, away from the segments beside them (and from the row where the map changes)
                                if (names && q != 0 && n > 0 && s == 5 && r < (rows - 1) * 16 - 8 && x >= 8 && x + 8 < w && where[r / 16 * cols + (x - 8) / 16] == 5 && where[r / 16 * cols + (x + 8) / 16] == 5
                                    && recon[at] != expected[n - 1][at]) moved++;
                            }
                        if (moved > 0) failures.Add($"{f}: {moved} pixels inside the segment that stands still changed");
                    }
                    for (int at = 0; at < w * h; at++)
                    {
                        int half = at / w < h / 2 / 16 * 16 ? 0 : 1;
                        halves[half] += Math.Abs(recon[at] - y[at]);
                        halves[2 + half] += Math.Abs(plainRecon[at] - y[at]);
                        squares[half] += (recon[at] - y[at]) * (recon[at] - y[at]);
                        squares[2 + half] += (plainRecon[at] - y[at]) * (plainRecon[at] - y[at]);
                    }
                    expected.Add(recon);
                    packets.Add((bytes, key));
                }
                var mae = Enumerable.Range(0, 8).Select(s => error[s] / Math.Max(1, pixels[s])).ToArray();
                if (whole && mapped && !names && !(mae[0] * 1.3 < mae[7])) failures.Add($"{name}: the finest segment's error {mae[0]:F2}, the coarsest's {mae[7]:F2} on the same picture");
                if (whole && !mapped && !(halves[0] < halves[2] && halves[1] > halves[3])) failures.Add($"{name}: flat half {halves[0]:F0} (without {halves[2]:F0}), busy half {halves[1]:F0} ({halves[3]:F0}): not finer where it is flat and coarser where it is busy");
                if (whole && !mapped && packets.Sum(p => p.Bytes.Length) > 1.15 * plainBytes) failures.Add($"{name}: {packets.Sum(p => p.Bytes.Length)} B, without segments {plainBytes}");
                if (whole && units.Count(k => k > 0) < (mapped ? 8 : 2)) failures.Add($"{name}: {units.Count(k => k > 0)} segments in use");
                string ffmpeg = "not run";
                if (whole && FfmpegOracle.IsAvailable())
                {
                    var file = new MemoryStream();
                    using (var mux = new WebMWriter(file, leaveOpen: true))
                    {
                        int track = mux.AddVideoTrack(new WebMVideoTrack { CodecId = "V_VP9", Width = w, Height = h, DefaultDurationNs = 62_500_000 });
                        for (int n = 0; n < packets.Count; n++) mux.WriteFrame(track, packets[n].Bytes, (1000L * n + 8) / 16, packets[n].Key, 63);   // 16 fps
                        mux.Finish();
                    }
                    var theirs = FfmpegOracle.DecodeVideoI420(file.ToArray(), ".webm", w, h);
                    ffmpeg = $"{theirs.Count} pictures";
                    if (theirs.Count != expected.Count) failures.Add($"{name}: ffmpeg shows {theirs.Count} pictures of {expected.Count}");
                    for (int n = 0; n < Math.Min(theirs.Count, expected.Count); n++)
                        if (!theirs[n].AsSpan().SequenceEqual(expected[n])) failures.Add($"{name}: ffmpeg's picture {n} is not the encoder's reconstruction");
                }
                report.Add($"{name}, {w}x{h} q{q}: {packets.Sum(p => p.Bytes.Length)} B (without {plainBytes}), sent {string.Join(", ", sent)}; units by segment {string.Join(' ', units)}; "
                    + (mapped ? $"luma error by segment {string.Join(' ', mae.Select(m => $"{m:F2}"))}" : $"error of the flat half {halves[0] / halves[2] - 1:P1}, of the busy one {halves[1] / halves[3] - 1:P1} against no segments, squared {squares[0] / squares[2] - 1:P1} and {squares[1] / squares[3] - 1:P1}; filter levels {string.Join(' ', levels)} (without {string.Join(' ', plainLevels)})")
                    + $"; ffmpeg {ffmpeg}");
            }
            foreach (var bad in new Func<Vp9Segments>[]
            {
                () => new() { Quantizer = new int?[] { 256 } }, () => new() { Quantizer = new int?[] { null, -1 }, Absolute = true }, () => new() { FilterLevel = new int?[] { -64 } }, () => new() { Quantizer = new int?[9] },
                () => new() { Still = new[] { true }, Reference = new Vp9SegmentReference?[] { intra } }, () => new() { Reference = new Vp9SegmentReference?[] { (Vp9SegmentReference)4 } }, () => Vp9Segments.AdaptiveQuantization(0),
            })
            {
                using var enc = new Vp9EncoderGpu(acc);
                await ThrowsAsync<ArgumentException>(() => { enc.Segments = bad(); return Task.CompletedTask; }, "wrong segments");
            }
            using (var enc = new Vp9EncoderGpu(acc))
            using (var small = acc.Allocate1D<byte>(15))
            {
                byte[] y = new byte[64 * 64], c = new byte[32 * 32];
                enc.Segments = new() { Map = small.View };
                await ThrowsAsync<ArgumentException>(() => enc.EncodeFrameAsync(y, c, c, 64, 64, 60), "a map of 15 positions for 16");
                enc.Segments = new() { Reference = new Vp9SegmentReference?[] { golden } };
                enc.GoldenReferences = false;
                await enc.EncodeFrameAsync(y, c, c, 64, 64, 60);
                await ThrowsAsync<InvalidOperationException>(() => enc.EncodeFrameAsync(y, c, c, 64, 64, 60), "a segment of GOLDEN without golden references");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 segments, {frames} frames: " + string.Join(" | ", report));
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(16)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Segments by activity in the script of hidden, intra-only and shown again frames, some of them without: both bool coders write the same bytes, the decoders agree.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_SegmentsWithFrameOptions_DecodersShowWhatTheEncoderKeeps() => Vp9FrameScriptAsync("frame options with segments", Vp9ContextScript,
        new[] { (288, 288, 80, 0, false, false), (144, 72, 40, 0, true, false), (70, 50, 120, 0, false, true) },
        (enc, n) => enc.Segments = n % 6 == 4 ? null : new() { Quantizer = new int?[] { -30, -20, -10, null, 10, 20 }, Reference = n % 6 == 3 ? new Vp9SegmentReference?[] { Vp9SegmentReference.Golden } : new Vp9SegmentReference?[0] },
        judged: 8);   // see Vp9EncoderGpu_IntraOnlyFramesAndContexts_
}
