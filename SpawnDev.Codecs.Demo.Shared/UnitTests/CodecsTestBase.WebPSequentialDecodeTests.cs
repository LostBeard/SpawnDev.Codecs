// Tests for WebPDecoderGpu.DecodeFramesAsync: one pass through an animation, a callback per wanted frame.
//
// The truth is the same as for DecodeFrameAsync: libwebp's WebPAnimDecoder canvases (TestData/WebP .f<k>.rgba8.gz and the
// lossy / mixed animations of TestData/WebPLossy), so a frame that passes here is byte-identical with DecodeFrameAsync of
// that frame (which passes against the same truth in WebPDecoderGpu_Animations_EveryCanvasMatchesLibwebp and
// WebPDecoderGpu_Lossy_AllFixtures_MatchLibwebp).
//
// What can fail: the compositing state carried from one frame to the next (a key-frame or disposal decision computed from
// the wrong previous frame shows up as a wrong canvas on a later frame), the frame order and indexes handed to the callback,
// the want predicate (subset, a single frame, none; frames after the last wanted one are not decoded), the ArrayView1D
// overload into a poisoned, over-long canvas (nothing written past the image), cancellation (and the decoder still works
// after it), and the TypedArray overload (browser lane) against the managed one.

using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Every animation (lossless, lossy, mixed) and two stills, each with a function checking frame k's canvas against libwebp.</summary>
    private static List<(string Name, byte[] File, int Frames, int Width, Func<int, byte[], string?> Check)> WebPSequentialCases()
    {
        var cases = new List<(string, byte[], int, int, Func<int, byte[], string?>)>();
        foreach (var row in WebPManifest().Where(r => r.Kind == "anim"))
        {
            var r = row;
            cases.Add((r.Name, WebPFile(r.Name), r.Frames, r.Width, (k, px) => ComparePixels(WebPFrameTruth(r.Name, k), px, 4, r.Width)));
        }
        var still = WebPManifest().First(r => r.Kind == "still" && r.Name == "mosaic_96x72");
        cases.Add((still.Name, WebPFile(still.Name), 1, still.Width, (k, px) => ComparePixels(WebPTruth(still.Truth), px, 4, still.Width)));
        foreach (var row in WebPLossyManifest().Where(r => r.Frames > 1))
        {
            var r = row;
            cases.Add((r.Name, WebPLossyFile(r), r.Frames, r.Width, (k, px) => CheckLossyFrame(r, k, px, r.Width)));
        }
        var lossyStill = WebPLossyManifest().First(r => r.Frames == 1 && r.HasTruth);
        cases.Add((lossyStill.Name, WebPLossyFile(lossyStill), 1, lossyStill.Width, (k, px) => CheckLossyFrame(lossyStill, k, px, lossyStill.Width)));
        return cases;
    }

    /// <summary>Runs the managed DecodeFramesAsync and checks order, indexes and every delivered canvas.</summary>
    private static async Task<int> CheckWebPDecodeFramesAsync(
        WebPDecoderGpu dec, string name, byte[] file, int frames, Func<int, byte[], string?> check,
        Func<int, bool>? want, string what, List<string> failures)
    {
        var expected = Enumerable.Range(0, frames).Where(k => want is null || want(k)).ToList();
        var got = new List<int>();
        await dec.DecodeFramesAsync(file, (frame, image) =>
        {
            got.Add(frame.Index);
            var diff = check(frame.Index, image.Pixels);
            if (diff != null) failures.Add($"{name} {what} frame {frame.Index}: {diff}");
            return Task.CompletedTask;
        }, want);
        if (!got.SequenceEqual(expected))
            failures.Add($"{name} {what}: frames delivered [{string.Join(",", got)}], expected [{string.Join(",", expected)}]");
        return got.Count;
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task WebPDecoderGpu_DecodeFrames_OnePass_EveryCanvasMatchesLibwebp()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new WebPDecoderGpu(acc);   // one instance for everything: state must not leak between files or passes
            var failures = new List<string>();
            int delivered = 0, animations = 0;
            foreach (var (name, file, frames, width, check) in WebPSequentialCases())
            {
                try
                {
                    if (frames > 1) animations++;
                    delivered += await CheckWebPDecodeFramesAsync(dec, name, file, frames, check, null, "[all]", failures);
                    delivered += await CheckWebPDecodeFramesAsync(dec, name, file, frames, check, k => k % 2 == 1, "[odd]", failures);
                    delivered += await CheckWebPDecodeFramesAsync(dec, name, file, frames, check, k => k == frames - 1, "[last only]", failures);
                    delivered += await CheckWebPDecodeFramesAsync(dec, name, file, frames, check, k => k == Math.Min(1, frames - 1), "[frame 1 only, rest not decoded]", failures);
                    await CheckWebPDecodeFramesAsync(dec, name, file, frames, check, k => false, "[none]", failures);
                }
                catch (Exception ex)
                {
                    failures.Add($"{name}: {ex.GetType().Name}: {ex.Message}");
                }
            }
            True(animations >= 10, $"only {animations} animations were exercised");
            True(delivered > 100, $"only {delivered} canvases were delivered");
            True(failures.Count == 0, $"{failures.Count} failure(s):\n" + string.Join("\n", failures.Take(30)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task WebPDecoderGpu_DecodeFrames_ArrayViewCanvas_And_Cancellation()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new WebPDecoderGpu(acc);
            var failures = new List<string>();
            int delivered = 0;
            foreach (var (name, file, frames, width, check) in WebPSequentialCases()
                         .Where(c => c.Name is "anim_blend_dispose_64x48" or "anim_libwebp_alpha_44x36" or "la_mixed_64x48" or "mosaic_96x72"))
            {
                var info = await dec.ReadInfoAsync(file);
                int bytes = info.Width * info.Height * 4;
                using var dFile = acc.Allocate1D<byte>(file.Length + 11);
                DeviceTransfer.Upload(dFile.View, file);
                using var dCanvas = acc.Allocate1D<byte>(bytes + 7);
                DeviceTransfer.Upload(dCanvas.View, Poison((int)dCanvas.Length));
                var got = new List<int>();
                await dec.DecodeFramesAsync(dFile.View, file.Length, dCanvas.View, async frame =>
                {
                    got.Add(frame.Index);
                    var px = await DeviceTransfer.DownloadAsync(dCanvas.View, bytes);
                    var diff = check(frame.Index, px);
                    if (diff != null) failures.Add($"{name} [ArrayView1D] frame {frame.Index}: {diff}");
                });
                delivered += got.Count;
                if (!got.SequenceEqual(Enumerable.Range(0, frames)))
                    failures.Add($"{name} [ArrayView1D]: frames delivered [{string.Join(",", got)}]");
                foreach (var b in await dCanvas.View.SubView(bytes, 7).CopyToHostAsync())
                    if (b != 0xAB) { failures.Add($"{name} [ArrayView1D]: wrote past the end of the canvas"); break; }
            }

            // Cancelled from inside the callback after frame 1: OperationCanceledException, and the decoder still works afterwards.
            var anim = WebPFile("anim_blend_dispose_64x48");
            using (var cts = new CancellationTokenSource())
            {
                int seen = 0;
                bool cancelled = false;
                try
                {
                    await dec.DecodeFramesAsync(anim, (frame, image) =>
                    {
                        seen++;
                        if (frame.Index == 1) cts.Cancel();
                        return Task.CompletedTask;
                    }, null, cts.Token);
                }
                catch (OperationCanceledException) { cancelled = true; }
                True(cancelled, "cancellation after frame 1 throws OperationCanceledException");
                Equal(2, seen, "frames delivered before the cancellation took effect");
            }
            var again = await dec.DecodeFrameAsync(anim, 5);
            var d5 = ComparePixels(WebPFrameTruth("anim_blend_dispose_64x48", 5), again.Pixels, 4, again.Info.Width);
            if (d5 != null) failures.Add("decode after a cancelled pass: " + d5);

            Equal(6 + 4 + 6 + 1, delivered, "canvases delivered (every frame of the 3 animations + the still)");
            True(failures.Count == 0, $"{failures.Count} failure(s):\n" + string.Join("\n", failures.Take(30)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "BrowserOnly,NotOnWebGL")]
    public async Task WebPDecoderGpu_DecodeFrames_TypedArray_MatchesManaged()
    {
        if (!OperatingSystem.IsBrowser())
            throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new WebPDecoderGpu(acc);
            await RunWebPDecodeFramesTypedArrayAsync(dec);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunWebPDecodeFramesTypedArrayAsync(WebPDecoderGpu dec)
    {
        foreach (var (name, file, frames, width, check) in WebPSequentialCases()
                     .Where(c => c.Name is "anim_blend_dispose_64x48" or "la_mixed_64x48"))
        {
            using var jFile = new Uint8Array(file.Length);
            jFile.Set(file);
            var got = new List<int>();
            await dec.DecodeFramesAsync(jFile, (frame, image) =>
            {
                using (image)
                {
                    got.Add(frame.Index);
                    var diff = check(frame.Index, image.Pixels.ReadBytes());   // the TEST's terminal compare
                    if (diff != null) throw new Exception($"{name} [TypedArray] frame {frame.Index}: {diff}");
                }
                return Task.CompletedTask;
            });
            True(got.SequenceEqual(Enumerable.Range(0, frames)), $"{name} [TypedArray]: frames delivered [{string.Join(",", got)}]");
        }
    }
}
