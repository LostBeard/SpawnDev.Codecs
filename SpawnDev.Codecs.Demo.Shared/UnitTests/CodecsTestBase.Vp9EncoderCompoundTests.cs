// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Vp9EncoderGpu's blocks with two references: the mean of an earlier and a later picture.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Picture <paramref name="n"/> of 0 .. 4: one moving picture fades into another one that moves with it, plane <paramref name="plane"/>.</summary>
    private static byte[] Vp9FadingPlane(int w, int h, int n, int plane)
    {
        const double dx = 1.5, dy = 0.5;
        double scale = plane == 0 ? 1 : 2;
        byte[] from = Vp8PanPlane(w, h, scale, dx, dy, n, plane), to = Vp8PanPlane(w, h, scale * 1.7, dx * 1.7, dy * 1.7, n, plane + 3);
        var p = new byte[w * h];
        for (int k = 0; k < p.Length; k++) p[k] = (byte)(((4 - n) * from[k] + n * to[k] + 2) >> 2);
        return p;
    }

    /// <summary>
    /// A fade: the last picture comes first, hidden; those between it and the first one are about the mean of an earlier and a later one. With two references for a block they
    /// cost less than with one, in every way the sign biases can pair the references; both bool coders write the same bytes, and our decoder and ffmpeg show what the encoder
    /// keeps.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_CompoundPrediction_CostsLessInAFade()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            const int last = 4;
            var failures = new List<string>();
            var report = new List<string>();
            // which references are said to be later pictures: ALTREF, GOLDEN, both (then LAST is in every pair)
            foreach (var (w, h, q, tiles, depth, golden, alt) in new[]
            {
                (288, 288, 60, 0, 8, false, true), (288, 288, 60, 0, 8, true, false), (288, 288, 110, 0, 8, true, true), (175, 143, 40, 0, 8, false, true),
                (528, 136, 90, 1, 8, false, true), (144, 72, 0, 0, 8, false, true), (176, 144, 70, 0, 10, false, true),
            })
            {
                string tag = $"{w}x{h} q{q}{(depth == 8 ? "" : $" {depth} bits")}{(tiles != 0 ? " tiles" : "")}, later: {(golden ? "GOLDEN " : "")}{(alt ? "ALTREF" : "")}";
                Vp9EncoderGpu Encoder(bool serialCoder, bool compound) => new(acc)
                    { SerialEntropy = serialCoder, CompoundPrediction = compound, BitDepth = depth, TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
                using var serial = Encoder(true, true);
                using var parallel = Encoder(false, true);
                using var single = Encoder(false, false);
                using var dec = new Vp9DecoderGpu(acc);
                using var shows = acc.Allocate1D<byte>(16);
                var expected = new List<byte[]>();
                var packets = new List<(byte[] Bytes, bool Key)>();
                var lines = new List<string>();
                byte[]? hidden = null;
                int between = 0, betweenSingle = 0, blocks = 0, large = 0, vectors = 0, positions = 0;
                double error = 0, errorSingle = 0;
                bool whole = true;
                foreach (int n in new[] { 0, last, 1, 2, 3, last })
                {
                    if (!whole) break;
                    string f = $"{tag}, picture {n}";
                    bool isHidden = n == last && hidden == null && packets.Count == 1, isShown = n == last && !isHidden, isKey = n == 0;
                    byte[] bytes, recon;
                    if (isShown)
                    {
                        var reference = alt ? Vp9Reference.AltRef : Vp9Reference.Golden;
                        int length = parallel.ShowReference(reference, shows.View).Length;
                        bytes = await shows.View.SubView(0, length).CopyToHostAsync();
                        recon = await parallel.ReadReconAsync();
                    }
                    else
                    {
                        int cw = (w + 1) >> 1, ch = (h + 1) >> 1;
                        byte[] y = Vp9DeepPlane(Vp9FadingPlane(w, h, n, 0), depth, true), u = Vp9DeepPlane(Vp9FadingPlane(cw, ch, n, 1), depth, true), v = Vp9DeepPlane(Vp9FadingPlane(cw, ch, n, 2), depth, true);
                        serial.Frame = parallel.Frame = single.Frame = isKey ? null
                            : isHidden ? new() { Show = false, RefreshLast = false, RefreshAltRef = alt, RefreshGolden = !alt } : new() { AltRefSignBias = alt, GoldenSignBias = golden };
                        var (a, _) = await serial.EncodeFrameAsync(y, u, v, w, h, q);
                        (bytes, bool key) = await parallel.EncodeFrameAsync(y, u, v, w, h, q);
                        var (one, _) = await single.EncodeFrameAsync(y, u, v, w, h, q);
                        if (key != isKey) failures.Add($"{f}: {(key ? "a" : "no")} key frame");
                        if (!a.AsSpan().SequenceEqual(bytes)) { failures.Add($"{f}: {bytes.Length} bytes from the parallel coder, {a.Length} from the serial one, not the same"); whole = false; }
                        recon = await parallel.ReadReconAsync();
                        byte[] source = y.Concat(u).Concat(v).ToArray();
                        if (q == 0 && !recon.AsSpan().SequenceEqual(source)) failures.Add($"{f}: lossless, but not the source");
                        if (isKey || isHidden)
                        {
                            if (!one.AsSpan().SequenceEqual(bytes) || parallel.LastCompoundPositions != 0) failures.Add($"{f}: two references in a frame without a sign bias");
                        }
                        else
                        {
                            byte[] reconSingle = await single.ReadReconAsync();
                            for (int k = 0; k < w * h; k++)
                            {
                                error += Math.Pow((Vp9SampleAt(recon, k, depth) - Vp9SampleAt(source, k, depth)) / (double)(1 << (depth - 8)), 2);
                                errorSingle += Math.Pow((Vp9SampleAt(reconSingle, k, depth) - Vp9SampleAt(source, k, depth)) / (double)(1 << (depth - 8)), 2);
                            }
                            between += bytes.Length;
                            betweenSingle += one.Length;
                            var found = await parallel.ReadCompoundAsync();
                            blocks += found.Blocks;
                            large += found.Large;
                            vectors += found.NewVectors;
                            positions += parallel.LastCompoundPositions;
                            if (single.LastCompoundPositions != 0 || (await single.ReadCompoundAsync()).Blocks != 0) failures.Add($"{f}: two references without CompoundPrediction");
                            lines.Add($"{bytes.Length} B with {parallel.LastCompoundPositions} positions of two references, {one.Length} B with one");
                        }
                    }
                    if (isHidden)
                    {
                        hidden = bytes;
                        continue;
                    }
                    byte[] packet = hidden == null || packets.Count != 1 ? bytes : hidden.Concat(bytes).Concat(Vp9Packets.SuperframeIndex(hidden.Length, bytes.Length)).ToArray();
                    Vp9VideoFrame? shown = null;
                    try { shown = await dec.DecodePacketAsync(packet); }
                    catch (Exception ex) { failures.Add($"{f}: the decoder threw {ex.GetType().Name}: {ex.Message}"); whole = false; }
                    if (whole && (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon))) { failures.Add($"{f}: decoder != encoder reconstruction"); whole = false; }
                    expected.Add(recon);
                    packets.Add((packet, isKey));
                }
                error /= 3 * w * h;
                errorSingle /= 3 * w * h;
                if (blocks == 0) failures.Add($"{tag}: no block has two references");
                if (w == 288 && vectors == 0) failures.Add($"{tag}: no block codes two vectors");
                // the encoder's own measure: squared error, and a bit at step * step / 16 / 64
                double bit = Math.Pow(Vp9Dequantizer.AcQuant(q, 0, depth) / (double)(1 << (depth - 8)), 2) / 1024 * 8 / (3 * w * h);
                double cost = q == 0 ? between : error + between * bit, costSingle = q == 0 ? betweenSingle : errorSingle + betweenSingle * bit;
                if (whole && cost >= costSingle) failures.Add($"{tag}: {between} B, squared error {error:F2} with two references, {betweenSingle} B, {errorSingle:F2} with one: cost {cost:F3}, not below {costSingle:F3}");
                string ffmpeg = "not run";
                if (whole && FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideo(Vp9WebM(packets, w, h), ".webm", depth == 8 ? "yuv420p" : $"yuv420p{depth}le", expected[0].Length);
                    ffmpeg = $"{theirs.Count} pictures";
                    if (theirs.Count != expected.Count) failures.Add($"{tag}: ffmpeg shows {theirs.Count} pictures of {expected.Count}");
                    for (int n = 0; n < Math.Min(theirs.Count, expected.Count); n++)
                        if (!theirs[n].AsSpan().SequenceEqual(expected[n])) failures.Add($"{tag}: ffmpeg's picture {n} is not the encoder's reconstruction");
                }
                report.Add($"{tag}: {string.Join("; ", lines)}; squared error {error:F2} and {errorSingle:F2}, cost {100 * (cost / costSingle - 1):F1} %; {blocks} blocks ({large} above 16x16, {vectors} with two new vectors); ffmpeg {ffmpeg}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 two references in a fade: " + string.Join(" | ", report));
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(16)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
