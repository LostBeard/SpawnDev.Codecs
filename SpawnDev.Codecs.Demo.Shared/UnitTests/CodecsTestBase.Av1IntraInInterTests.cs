// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Intra blocks in AV1 inter frames: a panning picture in which a plain object appears (frame 1), stays (frame 2) and moves (frame 3).
// No block of the last frame looks like it when it appears, so the encoder must code it as intra blocks, in fewer bytes than as
// inter blocks with a residual (IntraBlocks = false), and every decoder must get the encoder's reconstruction. The second size has
// several tiles, and 8x8 blocks at its right and bottom edges.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>A plane of <see cref="Av1SmoothPan"/> with, from frame 1 on, a soft-shaded box over it (in luma pixels / <paramref name="sub"/>).</summary>
    private static byte[] Av1PanWithBox(int w, int h, double scale, int f, int phase, int sub, int level)
    {
        var plane = Av1SmoothPan(w, h, scale, f + phase);
        if (f == 0) return plane;
        int left = (w * sub / 3 + (f == 3 ? 10 : 0)) / sub, top = h / 4, size = 110 / sub;
        for (int r = top; r < Math.Min(h, top + size); r++)
            for (int c = left; c < Math.Min(w, left + size); c++)
                plane[r * w + c] = (byte)(level + (r - top) * sub / 8);
        return plane;
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Av1InterFrameEncoder_NewObject_IntraBlocksCodeLess()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var key = new Av1KeyframeEncoderGpu(acc);
            using var inter = new Av1InterFrameEncoderGpu(acc);
            using var dec = new Av1DecoderGpu(acc);
            const int q = 60, frames = 3;
            var failures = new List<string>();
            foreach (var (w, h) in new[] { (352, 288), (834, 470) })
            {
                int cw = (w + 1) / 2, ch = (h + 1) / 2;
                var tiles = key.GetTileLayout(w, h);
                var appears = new int[2];
                var total = new long[2];
                var errors = new double[2];
                var intra = new int[frames + 1];
                for (int mode = 0; mode < 2; mode++)
                {
                    inter.IntraBlocks = mode == 1;
                    byte[] Y(int f) => Av1PanWithBox(w, h, 1, f, 0, 1, 190);
                    byte[] U(int f) => Av1PanWithBox(cw, ch, 2, f, 0, 2, 60);
                    byte[] V(int f) => Av1PanWithBox(cw, ch, 2, f, 40, 2, 200);
                    var units = new List<byte[]> { await key.EncodeKeyFrameAsync(Y(0), U(0), V(0), w, h, q) };
                    var recons = new List<byte[]> { await key.ReadReconAsync() };
                    inter.SetReference(key.ReconView, w, h, q, tiles);
                    for (int f = 1; f <= frames; f++)
                    {
                        units.Add(await inter.EncodeFrameAsync(Y(f), U(f), V(f), w, h, q, tiles));
                        recons.Add(await inter.ReadReconAsync());
                        if (f == 1) appears[mode] = units[^1].Length;
                        total[mode] += units[^1].Length;
                        errors[mode] += LumaMae(recons[^1], Y(f), w, h) / frames;
                        if (mode == 1) intra[f] = inter.LastIntraPositions;
                    }
                    for (int i = 0; i < units.Count; i++)
                    {
                        var f = await dec.DecodePacketAsync(units[i]);
                        if (f == null || !f.Planes.AsSpan().SequenceEqual(recons[i])) failures.Add($"{w}x{h} intra blocks {mode == 1}, frame {i}: decodes to another picture than the encoder's reconstruction");
                    }
                    if (FfmpegOracle.IsAvailable())
                    {
                        var decoded = FfmpegOracle.DecodeVideoI420(units.SelectMany(x => x).ToArray(), ".obu", w, h);
                        if (decoded.Count != units.Count) failures.Add($"{w}x{h}: ffmpeg decoded {decoded.Count} of {units.Count} frames");
                        for (int i = 0; i < decoded.Count; i++)
                            if (!decoded[i].AsSpan().SequenceEqual(recons[i])) failures.Add($"{w}x{h} intra blocks {mode == 1}, frame {i}: ffmpeg differs from the encoder's reconstruction");
                    }
                }
                Console.WriteLine($"[report] {acc.AcceleratorType}: {w}x{h} q{q}, {tiles.TileCount} tiles, an object appears: {appears[0]} B with inter blocks only, {appears[1]} B with intra blocks; " +
                    $"{frames} frames {total[0]} / {total[1]} B, luma MAE {errors[0]:F2} / {errors[1]:F2}; intra positions per frame {string.Join(", ", intra.Skip(1))}; ffmpeg {(FfmpegOracle.IsAvailable() ? "agrees" : "not here")}");
                if (intra[1] < 20) failures.Add($"{w}x{h}: {intra[1]} intra positions where the object appears, it covers about 40");
                if (intra[2] > intra[1] / 2) failures.Add($"{w}x{h}: {intra[2]} intra positions once the object is in the last frame, {intra[1]} when it appeared");
                if (appears[1] >= appears[0]) failures.Add($"{w}x{h}: the frame takes {appears[1]} bytes with intra blocks, {appears[0]} without");
                if (errors[1] > errors[0] + 0.1) failures.Add($"{w}x{h}: luma error {errors[1]:F2} with intra blocks, {errors[0]:F2} without");
            }
            inter.IntraBlocks = true;

            // another picture altogether: the encoder leaves the frame to a key frame when the caller asks for that, and keeps its reference
            {
                const int w = 352, h = 288;
                int cw = w / 2, ch = h / 2;
                var tiles = key.GetTileLayout(w, h);
                await key.EncodeKeyFrameAsync(Av1SmoothPan(w, h, 1, 0), Av1SmoothPan(cw, ch, 2, 0), Av1SmoothPan(cw, ch, 2, 40), w, h, q);
                inter.SetReference(key.ReconView, w, h, q, tiles);
                byte[] before = await inter.ReadReconAsync();
                using var y = acc.Allocate1D(Enumerable.Range(0, w * h).Select(i => (byte)(60 + i / w / 3)).ToArray());
                using var c = acc.Allocate1D(Enumerable.Repeat((byte)90, cw * ch).ToArray());
                using var output = acc.Allocate1D<byte>(Av1KeyframeEncoderGpu.GetMaxEncodedSize(w, h));
                int n = await inter.EncodeFrameAsync(y.View, c.View, c.View, w, h, q, tiles, output.View, maxIntraPercent: 50);
                if (n != 0) failures.Add($"a new picture was coded as an inter frame of {n} bytes ({inter.LastIntraPositions} intra positions of {w * h / 256})");
                if (!(await inter.ReadReconAsync()).AsSpan().SequenceEqual(before)) failures.Add("the refused frame changed the reference");
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
