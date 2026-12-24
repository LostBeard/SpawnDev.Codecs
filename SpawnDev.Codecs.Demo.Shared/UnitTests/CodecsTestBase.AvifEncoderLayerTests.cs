// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AVIF pictures with layers: rougher pictures in front of the whole one. Each layer is better than the one before, the part of the file up to a layer's end is enough to show it, and ffmpeg
// shows the same pictures.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task AvifEncoderGpu_Layers_ComeOneAfterTheOther()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new AvifEncoderGpu(acc);
            using var dec = new AvifDecoderGpu(acc);
            using var av1 = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            const ChromaSampling full = ChromaSampling.Yuv444;
            // (Least: the lowest PSNR of the whole picture's colours)
            var cases = new (string Name, int W, int H, AvifLook Look, AvifEncodeOptions Options, double Least)[]
            {
                ("two layers", 176, 144, AvifLook.Colour, new() { LayerQualities = new[] { 20 } }, 31),
                ("four layers, alpha", 175, 143, AvifLook.SoftEdge, new() { LayerQualities = new[] { 5, 25, 50 }, Quality = 80 }, 31),
                ("grey", 200, 120, AvifLook.Grey, new() { LayerQualities = new[] { 10, 40 } }, 31),
                ("4 4 4, 10 bits", 130, 97, AvifLook.CutOut, new() { LayerQualities = new[] { 30 }, Chroma = full, BitDepth = 10 }, 31),
                ("4 2 2", 98, 77, AvifLook.Colour, new() { LayerQualities = new[] { 30 }, Chroma = ChromaSampling.Yuv422 }, 30),
                ("lossless in the end", 98, 51, AvifLook.SoftEdge, new() { LayerQualities = new[] { 10, 60 }, Lossless = true }, 99),
                ("grid", 270, 200, AvifLook.SoftEdge, new() { LayerQualities = new[] { 15, 45 }, GridColumns = 2, GridRows = 2, Orientation = 6 }, 30),
                ("one pixel", 1, 1, AvifLook.Colour, new() { LayerQualities = new[] { 30 } }, 20),
            };
            foreach (var (name, w, h, look, o, least) in cases)
                try
                {
                    byte[] source = AvifPicture(w, h, 0, look), file = await enc.EncodeAsync(source, w, h, o), plain = await enc.EncodeAsync(source, w, h, o with { LayerQualities = null });
                    int layers = 1 + o.LayerQualities!.Count, cells = o.GridColumns * o.GridRows;
                    bool alpha = Enumerable.Range(0, w * h).Any(i => source[4 * i + 3] != 255);
                    True(file.Length <= AvifEncoderGpu.GetMaxEncodedSize(w, h, 1, o), "GetMaxEncodedSize is smaller than the file");
                    var facts = await dec.ReadFileInfoAsync(file);
                    Equal((await dec.ReadFileInfoAsync(plain)) with { LayerEnds = facts.LayerEnds }, facts, "facts");
                    Equal(layers, facts.LayerEnds?.Count ?? 0, "layers the file says it has");
                    Equal((long)file.Length, facts.LayerEnds![^1], "the last layer's end");
                    True((await dec.ReadFileInfoAsync(plain)).LayerEnds == null, "a file without layers says it has some");

                    byte[] shown = (await dec.DecodeAsync(file)).Pixels;
                    DumpAvif("layers " + name, file, source, shown, w, h);
                    var quality = new List<double>();
                    for (int k = 0; k < layers; k++)
                    {
                        int end = (int)facts.LayerEnds[k];
                        if (k > 0 && end <= facts.LayerEnds[k - 1]) failures.Add($"{name}: layer {k} ends at {end}, the one before at {facts.LayerEnds[k - 1]}");
                        byte[] of = (await dec.DecodeAsync(file, options: new() { Layer = k })).Pixels;
                        // what is there of a file that is on its way
                        byte[] early = file[..end];
                        EqualBytes(of, (await dec.DecodeAsync(early, options: new() { Layer = k })).Pixels, $"layer {k} of a file that ends with it");
                        Equal(facts.LayerEnds[0], (await dec.ReadFileInfoAsync(early)).LayerEnds![0], "ends that a part of the file says");
                        await ThrowsAsync<ImageDecodeException>(() => dec.DecodeAsync(file[..(end - 1)], options: new() { Layer = k }), $"layer {k} without its last byte");
                        quality.Add(AvifPsnr(source, of).Colour);
                        if (k > 0 && w > 1 && quality[k] <= quality[k - 1]) failures.Add($"{name}: layer {k} has {quality[k]:F2} dB, the one before {quality[k - 1]:F2}");
                        if (k == layers - 1) EqualBytes(shown, of, "the best layer");
                    }
                    EqualBytes(shown, (await dec.DecodeAsync(file, options: new() { Layer = 9 })).Pixels, "a layer that is not there");
                    var (colours, alphas) = AvifPsnr(source, shown);
                    if (colours < least || alphas < 29) failures.Add($"{name}: {colours:F1} dB, alpha {alphas:F1} dB");
                    if (o.Lossless) EqualBytes(source, shown, "lossless");

                    // the coded pictures, and those of the first layer alone
                    string ffmpeg = "not run";
                    var parts = AvifFile.Read(file);
                    foreach (var item in new[] { parts.Primary!, parts.Alpha })
                    {
                        if (item == null) continue;
                        var ids = item.Type == "grid" ? item.References["dimg"].ToArray() : new[] { item.Id };
                        Equal(cells, ids.Length, $"coded pictures of item {item.Id}");
                        foreach (uint id in ids)
                        {
                            var coded = parts.Find(id)!;
                            byte[] whole = parts.Data(coded), configuration = coded.Property("av1C")!;
                            Equal(layers, coded.Extents.Count, "pieces of the data");
                            True(whole.AsSpan().StartsWith(configuration.AsSpan(4)), $"{name}: item {id} begins with another sequence header than av1C has");
                            var sequence = Av1SequenceHeaderParser.Parse(configuration.AsSpan(4 + 2));
                            Equal(string.Join(" ", Enumerable.Range(0, layers).Select(p => ((1 << (layers - p)) - 1) << 8 | 1)), string.Join(" ", sequence.OperatingPointIdc), "operating points");
                            foreach (int? layer in new int?[] { null, 0 })
                            {
                                byte[] stream = parts.Data(coded, layer);
                                av1.Reset();
                                av1.SelectLayers(0, 3);
                                var ours = await av1.DecodePacketAsync(stream);
                                if (ours == null) { failures.Add($"{name}: item {id} does not decode"); continue; }
                                if (!FfmpegOracle.IsAvailable()) continue;
                                int depth = ours.Format.BitDepth;
                                bool luma = ours.Format.Monochrome, planar = o.Lossless && !luma;
                                string pixels = (planar ? "gbrp" : luma ? "gray" : ours.Format.SubsamplingX == 0 ? "yuv444p" : ours.Format.SubsamplingY == 0 ? "yuv422p" : "yuv420p") + (depth == 8 ? "" : $"{depth}le");
                                int bytes = luma ? ours.Format.Width * ours.Format.Height * (depth > 8 ? 2 : 1) : ours.Planes.Length;
                                var theirs = FfmpegOracle.DecodeVideo([0x12, 0x00, .. stream], ".obu", pixels, bytes, planar ? "setpts=N/TB" : "setrange=pc,setpts=N/TB");
                                if (theirs.Count != 1 || !theirs[0].AsSpan().SequenceEqual(ours.Planes.AsSpan(0, bytes)))
                                    failures.Add($"{name}: item {id}{(layer == 0 ? ", its first layer" : "")}: ffmpeg shows {(theirs.Count == 1 ? "another picture" : $"{theirs.Count} pictures")}");
                                ffmpeg = "run";
                            }
                        }
                    }
                    byte[] single = (await dec.DecodeAsync(plain)).Pixels;
                    report.Add($"{name} {w}x{h}: {string.Join(", ", facts.LayerEnds.Select((end, k) => $"{end} B {(quality[k] >= 99 ? "exact" : $"{quality[k]:F1} dB")}"))}{(alpha ? $", alpha {alphas:F1} dB" : "")}; without layers {plain.Length} B {AvifPsnr(source, single).Colour:F1} dB; ffmpeg {ffmpeg}");
                    if (name is not ("four layers, alpha" or "grid")) continue;
                    using var other = new AvifEncoderGpu(acc);
                    EqualBytes(file, await other.EncodeAsync(source, w, h, o), "file of a new encoder");
                }
                catch (Exception e) { failures.Add($"{name}: {Cause(e)}"); }

            try
            {
                // cells that need different levels: noise, which the lowest one's limits have no room for (375000 bytes of 4:4:4 in a second, which a still picture counts as), beside
                // almost nothing. One sequence header counts for all
                const int cw = 256, ch = 512;
                byte[] mixed = new byte[2 * cw * ch * 4], noise = AvifNoise(cw, ch);
                for (int i = 0; i < mixed.Length; i++) mixed[i] = (byte)(i % 4 == 3 ? 255 : 90);
                for (int y = 0; y < ch; y++) Buffer.BlockCopy(noise, y * cw * 4, mixed, (2 * y + 1) * cw * 4, cw * 4);
                var o = new AvifEncodeOptions { Lossless = true, GridColumns = 2 };
                byte[] file = await enc.EncodeAsync(mixed, 2 * cw, ch, o);
                var parts = AvifFile.Read(file);
                var ids = parts.Primary!.References["dimg"];
                byte[] first = parts.Find(ids[0])!.Property("av1C")!;
                foreach (uint id in ids)
                {
                    EqualBytes(first, parts.Find(id)!.Property("av1C")!, "av1C of the cells");
                    True(parts.Data(parts.Find(id)!).AsSpan().StartsWith(first.AsSpan(4)), $"cell {id} begins with another sequence header than av1C has");
                }
                EqualBytes(mixed, (await dec.DecodeAsync(file)).Pixels, "cells of different levels");
                byte[] even = Enumerable.Range(0, cw * ch * 4).Select(i => (byte)(i % 4 == 3 ? 255 : 90)).ToArray();
                byte[] flat = await enc.EncodeAsync(even, cw, ch, o with { GridColumns = 1 });
                int alone = AvifFile.Read(flat).Configuration[1] & 31, together = first[1] & 31;
                True(alone < together, $"the empty cell alone has level {alone}, both {together}: the case does not test what it should");
                report.Add($"levels of the cells: {alone} alone, {together} together");

                // the gain map lies behind all layers
                byte[] sdr = AvifPicture(97, 61, 0, AvifLook.SoftEdge), hdr = GainBrighter(sdr, 6, 9, 16);
                byte[] both = await enc.EncodeWithGainMapAsync(sdr, hdr, 97, 61, new() { LayerQualities = new[] { 25 } }, new());
                byte[] apart = await enc.EncodeWithGainMapAsync(sdr, hdr, 97, 61, new(), new());
                EqualBytes((await dec.DecodeGainMapAsync(apart)).Pixels, (await dec.DecodeGainMapAsync(both)).Pixels, "gain map of a picture with layers");
                var ends = (await dec.ReadFileInfoAsync(both)).LayerEnds!;
                True(ends.Count == 2 && ends[1] < both.Length, "the gain map does not lie behind the layers");
                Equal(97 * 61 * 4, (await dec.DecodeAsync(both[..(int)ends[1]])).Pixels.Length, "the picture without its gain map");
            }
            catch (Exception e) { failures.Add($"levels and gain map: {Cause(e)}"); }

            byte[] small = new byte[16 * 16 * 8];
            foreach (var o in new AvifEncodeOptions[]
            {
                new() { LayerQualities = new[] { 1, 2, 3, 4 } }, new() { LayerQualities = new[] { 101 } }, new() { LayerQualities = new[] { -1 } },
                new() { LayerQualities = new[] { 10 }, Lossless = true, BitDepth = 16, InputFormat = PixelFormat.Rgba16 },
            })
                await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(small.AsMemory(0, 16 * 16 * ImageInfo.BytesPerPixel(o.InputFormat)), 16, 16, o), $"{o}");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAnimationAsync(small, 16, 16, 2, new() { LayerQualities = new[] { 10 } }), "an animation with layers");
            byte[] any = await enc.EncodeAsync(small.AsMemory(0, 16 * 16 * 4), 16, 16);
            await ThrowsAsync<ArgumentException>(() => dec.DecodeAsync(any, options: new() { Layer = -1 }), "layer -1");
            Console.WriteLine($"[report] {acc.AcceleratorType}: AVIF layers: " + string.Join("; ", report));
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
