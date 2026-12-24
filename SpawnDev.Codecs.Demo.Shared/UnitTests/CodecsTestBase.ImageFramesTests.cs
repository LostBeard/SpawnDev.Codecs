// Tests for going through an animation once: GifDecoderGpu.DecodeFramesAsync, WebP's 16-bit output, and the frame functions of ImageDecoderGpu, which are the
// same for every format.
//
// Truths: Pillow's canvases and those of the browsers' rules for GIF (TestData/Gif), libwebp's for WebP, the APNG fixtures' for PNG.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Gif;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private static byte[] Doubled(byte[] rgba8) => rgba8.SelectMany(b => new[] { b, b }).ToArray();

    /// <summary>
    /// Every GIF fixture by both sets of rules: all frames, every third, the last alone, one of the middle, none; one instance for all, so nothing may stay
    /// from one pass to the next. The 70-frame file needs two batches.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task GifDecoderGpu_DecodeFrames_OnePass_EveryCanvasMatches()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new GifDecoderGpu(acc);
            var failures = new List<string>();
            int canvases = 0, animations = 0;
            foreach (string name in GifValidFixtureNames())
                foreach (var (mode, kind) in new[] { (GifCompositing.Pillow, "pil"), (GifCompositing.Web, "web") })
                {
                    var meta = GifMetaJson(name);
                    if (GifTruth(name, kind, meta) is not { } truth) continue;
                    byte[] gif = GifFixture(name);
                    dec.Compositing = mode;
                    int n = truth.Length, width = meta.GetProperty("width").GetInt32();
                    if (n > 1) animations++;
                    try
                    {
                        foreach (var (what, want) in new (string, Func<int, bool>?)[]
                        {
                            ("all", null), ("every third", k => k % 3 == 1), ("the last", k => k == n - 1), ("one", k => k == n / 2), ("none", k => false),
                        })
                        {
                            if (n == 1 && (what is "every third" or "one")) continue;
                            var seen = new List<int>();
                            var info = await dec.DecodeFramesAsync(gif, (frame, image) =>
                            {
                                seen.Add(frame.Index);
                                canvases++;
                                if (ComparePixels(truth[frame.Index], image.Pixels, 4, width) is { } diff) failures.Add($"{name} {mode}, {what}, frame {frame.Index}: {diff}");
                                return Task.CompletedTask;
                            }, want);
                            Equal(n, info.FrameCount, $"{name}: frames");
                            var expected = Enumerable.Range(0, n).Where(k => want is null || want(k));
                            if (!seen.SequenceEqual(expected)) failures.Add($"{name} {mode}, {what}: got frames {string.Join(",", seen)}");
                        }
                    }
                    catch (Exception e) { failures.Add($"{name} {mode}: {e.GetType().Name}: {e.Message}"); }
                }
            Console.WriteLine($"[report] {acc.AcceleratorType}: GIF in one pass, {canvases} canvases, {animations} animations, {failures.Count} failures");
            True(animations >= 60, $"only {animations} animations");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Where the LZW minimum code size of the last picture of a GIF file is.</summary>
    private static int LastGifPicture(byte[] gif)
    {
        int Table(byte flags) => (flags & 0x80) != 0 ? 3 << ((flags & 7) + 1) : 0;
        int at = 13 + Table(gif[10]), last = -1;
        void SkipBlocks() { while (gif[at] != 0) at += gif[at] + 1; at++; }
        while (gif[at] != 0x3B)
        {
            if (gif[at] == 0x21) at += 2;
            else
            {
                Equal((byte)0x2C, gif[at], $"byte {at}");
                at += 10 + Table(gif[at + 9]);
                last = at++;
            }
            SkipBlocks();
        }
        return last;
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task GifDecoderGpu_DecodeFrames_Views_Depth_Damage_And_Cancellation()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new GifDecoderGpu(acc);
            byte[] gif = GifFixture("anim_mixed");
            var meta = GifMetaJson("anim_mixed");
            var truth = GifTruth("anim_mixed", "pil", meta)!;
            int width = meta.GetProperty("width").GetInt32();
            foreach (var format in new[] { PixelFormat.Rgba8, PixelFormat.Rgba16 })
            {
                int bpp = ImageInfo.BytesPerPixel(format), size = truth[0].Length / 4 * bpp, k = 0;
                using var file = DeviceVerify.Upload(acc, gif.Concat(new byte[] { 0x2C, 1, 2, 3 }).ToArray());
                using var canvas = DeviceVerify.Poisoned(acc, size + 7);
                await dec.DecodeFramesAsync(file.View, gif.Length, canvas.View, async frame =>
                {
                    Equal(k, frame.Index, "order");
                    byte[] got = await DeviceTransfer.DownloadAsync(canvas.View, size + 7);
                    Equal(null, ComparePixels(bpp == 8 ? Doubled(truth[k]) : truth[k], got.AsSpan(0, size).ToArray(), bpp, width), $"{format}, frame {k}");
                    True(got.AsSpan(size).IndexOfAnyExcept((byte)0xAB) < 0, "bytes behind the canvas were written");
                    k++;
                }, format: format);
                Equal(truth.Length, k, $"{format}: frames");
                using var small = acc.Allocate1D<byte>(size - 1);
                await ThrowsAsync<ArgumentException>(() => dec.DecodeFramesAsync(file.View, gif.Length, small.View, _ => Task.CompletedTask, format: format), "a canvas one byte too small");
            }

            // the last of three pictures is damaged: the two before it come, then the exception
            const int w = 24, h = 20;
            var pixels = new byte[3 * w * h * 4];
            new Random(0x61F).NextBytes(pixels);
            for (int i = 3; i < pixels.Length; i += 4) pixels[i] = 255;
            using var enc = new GifEncoderGpu(acc);
            byte[] whole = await enc.EncodeAnimationAsync(pixels, w, h, 3);
            byte[] damaged = (byte[])whole.Clone();
            int p = LastGifPicture(damaged);
            Equal((byte)8, damaged[p], "minimum code size");
            Equal(256, damaged[p + 2] | (damaged[p + 3] & 1) << 8, "the first code clears the table");
            damaged[p + 3] |= 0xFE;   // the second becomes 511, which is not in it
            damaged[p + 4] |= 0x03;
            var got = new List<byte[]>();
            ImageDecodeException? caught = null;
            try { await dec.DecodeFramesAsync(damaged, (_, image) => { got.Add(image.Pixels); return Task.CompletedTask; }); }
            catch (ImageDecodeException e) { caught = e; }
            NotNull(caught, "a damaged frame");
            Contains("frame 2", caught!.Message, "which frame");
            Equal(2, got.Count, "frames before the damaged one");
            for (int k = 0; k < 2; k++) EqualBytes((await dec.DecodeFrameAsync(whole, k)).Pixels, got[k], $"frame {k} before the damaged one");
            await dec.DecodeFramesAsync(damaged, (_, _) => Task.CompletedTask, k => k < 2);   // (nobody wants the damaged one)
            await ThrowsAsync<ImageDecodeException>(() => dec.DecodeFrameAsync(damaged, 2), "the damaged frame alone");

            // stopped after frame 1; the decoder works after that
            using var stop = new CancellationTokenSource();
            int shown = 0;
            await ThrowsAsync<OperationCanceledException>(() => dec.DecodeFramesAsync(gif, (_, _) => { if (++shown == 2) stop.Cancel(); return Task.CompletedTask; }, cancellationToken: stop.Token), "cancelled");
            Equal(2, shown, "frames before the cancellation");
            Equal(null, ComparePixels(truth[^1], (await dec.DecodeFrameAsync(gif, truth.Length - 1)).Pixels, 4, width), "after the cancellation");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>WebP in 16 bits: every sample v of the 8-bit picture is v * 257; stills of each kind and animations, one frame alone and all in one pass.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task WebPDecoderGpu_Rgba16_WidensEverySample()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new WebPDecoderGpu(acc);
            var failures = new List<string>();
            int canvases = 0;
            var files = new List<(string Name, byte[] File)> { ("flat_32x24", WebPFile("flat_32x24")), ("photo_80x60_m4", WebPFile("photo_80x60_m4")), ("anim_blend_dispose_64x48", WebPFile("anim_blend_dispose_64x48")) };
            files.AddRange(WebPLossyManifest().Where(r => r.HasTruth && r.Frames == 1).Take(4).Select(r => (r.Name, WebPLossyFile(r))));
            files.AddRange(WebPLossyManifest().Where(r => r.Frames > 1).Take(2).Select(r => (r.Name, WebPLossyFile(r))));
            foreach (var (name, file) in files)
            {
                var narrow = new List<byte[]>();
                await dec.DecodeFramesAsync(file, (_, image) => { narrow.Add(image.Pixels); return Task.CompletedTask; });
                int k = 0;
                await dec.DecodeFramesAsync(file, (frame, image) =>
                {
                    Equal(PixelFormat.Rgba16, image.PixelFormat, "format");
                    if (ComparePixels(Doubled(narrow[frame.Index]), image.Pixels, 8, image.Info.Width) is { } diff) failures.Add($"{name} frame {frame.Index}: {diff}");
                    k++;
                    return Task.CompletedTask;
                }, null, PixelFormat.Rgba16);
                Equal(narrow.Count, k, $"{name}: frames");
                canvases += k;
                var one = await dec.DecodeFrameAsync(file, k - 1, PixelFormat.Rgba16);
                if (ComparePixels(Doubled(narrow[^1]), one.Pixels, 8, one.Info.Width) is { } alone) failures.Add($"{name} the last frame alone: {alone}");
            }
            True(canvases > 12, $"only {canvases} canvases");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>One file of each kind with what the frame functions must say about it: frames, plays, the canvases.</summary>
    private static List<(string Name, byte[] File, ImageFormat Format, int Frames, int Plays, byte[]? Truth)> ImageFrameCases()
    {
        var cases = new List<(string, byte[], ImageFormat, int, int, byte[]?)>();
        foreach (string name in new[] { "loop0", "loop3", "loop_none", "anim_dispose3" })
        {
            byte[][] truth = GifTruth(name, "pil", GifMetaJson(name))!;
            var loop = GifMetaJson(name).GetProperty("loop");
            // a GIF's number says how often it repeats
            int plays = loop.ValueKind != System.Text.Json.JsonValueKind.Number || loop.GetInt32() < 0 ? 1 : loop.GetInt32() == 0 ? 0 : loop.GetInt32() + 1;
            cases.Add((name + ".gif", GifFixture(name), ImageFormat.Gif, truth.Length, plays, truth.SelectMany(b => b).ToArray()));
        }
        // (no blending: that is computed with 16 bits for 16-bit output)
        foreach (var x in ApngFixtures().Where(x => x.Name is "rgba8_source" or "one" or "gray8"))
            cases.Add((x.Name + ".apng", x.File, ImageFormat.Png, x.Frames.Length, x.Plays < 0 ? 1 : x.Plays, x.Truth(PixelFormat.Rgba8)));
        string png = PngFixtureNames().First(n => HasEmbedded(PngFixturePrefix + n + ".rgba8") && !HasEmbedded(PngFixturePrefix + n + ".rgba16"));
        cases.Add((png + ".png", ReadEmbedded(PngFixturePrefix + png + ".png"), ImageFormat.Png, 1, 1, ReadEmbedded(PngFixturePrefix + png + ".rgba8")));
        var anim = WebPManifest().First(r => r.Name == "anim_blend_dispose_64x48");
        cases.Add((anim.Name, WebPFile(anim.Name), ImageFormat.WebP, anim.Frames, -1, Enumerable.Range(0, anim.Frames).SelectMany(k => WebPFrameTruth(anim.Name, k)).ToArray()));
        var still = WebPManifest().First(r => r.Kind == "still");
        cases.Add((still.Name, WebPFile(still.Name), ImageFormat.WebP, 1, 1, WebPTruth(still.Truth)));
        string jpeg = JpegTruthFixtureNames().First();
        cases.Add((jpeg + ".jpg", ReadEmbedded(JpegFixturePrefix + jpeg + ".jpg"), ImageFormat.Jpeg, 1, 1, ReadEmbedded(JpegFixturePrefix + jpeg + ".rgba8")));
        string bmp = GifBmpFixtureNames(BmpFixturePrefix, ".bmp").First();
        cases.Add((bmp + ".bmp", ReadEmbedded(BmpFixturePrefix + bmp + ".bmp"), ImageFormat.Bmp, 1, 1, ReadEmbedded(BmpFixturePrefix + bmp + ".rgba8")));
        return cases;
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task ImageDecoderGpu_Frames_AreTheSameForEveryFormat()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new ImageDecoderGpu(acc);
            var failures = new List<string>();
            foreach (var (name, file, imageFormat, frames, plays, truth) in ImageFrameCases())
                try
                {
                    var list = await dec.ReadFramesAsync(file);
                    Equal(frames, list.Length, "frames listed");
                    int count = await dec.ReadPlayCountAsync(file);
                    if (plays >= 0 ? count != plays : count < 0) failures.Add($"{name}: plays {count}, want {plays}");
                    int size = truth!.Length / frames;
                    using var buffer = DeviceVerify.Upload(acc, file);
                    foreach (var format in new[] { PixelFormat.Rgba8, PixelFormat.Rgba16 })
                    {
                        int bpp = ImageInfo.BytesPerPixel(format);
                        void Check(int k, byte[] got, int width, string how)
                        {
                            byte[] want = truth.AsSpan(k * size, size).ToArray();
                            if (ComparePixels(bpp == 8 ? Doubled(want) : want, got, bpp, width) is { } diff) failures.Add($"{name} {format} {how}, frame {k}: {diff}");
                        }
                        int next = 0;
                        var info = await dec.DecodeFramesAsync(file, (frame, image) =>
                        {
                            Equal(list[next], frame, "the frame");
                            Check(next++, image.Pixels, image.Info.Width, "one pass");
                            return Task.CompletedTask;
                        }, format: format);
                        Equal(imageFormat, info.Format, "format");
                        Equal(frames, info.FrameCount, "frames");
                        Equal(frames, next, "frames of the pass");
                        int last = frames - 1, bytes = size / 4 * bpp;
                        Check(last, (await dec.DecodeFrameAsync(file, last, format)).Pixels, info.Width, "alone");
                        using var canvas = DeviceVerify.Poisoned(acc, bytes);
                        next = 0;
                        await dec.DecodeFramesAsync(buffer.View, file.Length, canvas.View, async frame =>
                        {
                            next++;
                            Check(frame.Index, await DeviceTransfer.DownloadAsync(canvas.View, bytes), info.Width, "one pass into a view");
                        }, k => k == last, format);
                        Equal(1, next, "the last frame alone in a pass");
                        await dec.DecodeFrameAsync(buffer.View, file.Length, 0, canvas.View, format);
                        Check(0, await DeviceTransfer.DownloadAsync(canvas.View, bytes), info.Width, "alone into a view");
                    }
                    int none = 0;
                    var facts = await dec.DecodeFramesAsync(file, (_, _) => { none++; return Task.CompletedTask; }, _ => false);
                    Equal(0, none, "no frame wanted");
                    Equal(frames, facts.FrameCount, "facts without a frame");
                    await ThrowsAsync<ArgumentOutOfRangeException>(() => dec.DecodeFrameAsync(file, frames), "a frame behind the last");
                }
                catch (Exception e) { failures.Add($"{name}: {e.GetType().Name}: {e.Message}"); }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "BrowserOnly,NotOnWebGL")]
    public async Task ImageDecoderGpu_Frames_OfTypedArrays()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new ImageDecoderGpu(acc);
            await RunImageFramesOfTypedArraysAsync(dec);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunImageFramesOfTypedArraysAsync(ImageDecoderGpu dec)
    {
        var failures = new List<string>();
        foreach (var (name, file, _, frames, _, truth) in ImageFrameCases())
        {
            using var js = new Uint8Array(file.Length);
            js.Set(file);
            int size = truth!.Length / frames, next = 0;
            Equal(frames, (await dec.ReadFramesAsync(js)).Length, $"{name}: frames");
            Equal(await dec.ReadPlayCountAsync(file), await dec.ReadPlayCountAsync(js), $"{name}: plays");
            await dec.DecodeFramesAsync(js, (frame, image) =>
            {
                using (image)
                    if (ComparePixels(truth.AsSpan(frame.Index * size, size).ToArray(), image.Pixels.ReadBytes(), 4, image.Info.Width) is { } diff) failures.Add($"{name} frame {frame.Index}: {diff}");
                next++;
                return Task.CompletedTask;
            });
            Equal(frames, next, $"{name}: frames of the pass");
            using var last = await dec.DecodeFrameAsync(js, frames - 1);
            if (ComparePixels(truth.AsSpan((frames - 1) * size, size).ToArray(), last.Pixels.ReadBytes(), 4, last.Info.Width) is { } alone) failures.Add($"{name}, the last frame alone: {alone}");
        }
        NoFailures(failures);
    }
}
