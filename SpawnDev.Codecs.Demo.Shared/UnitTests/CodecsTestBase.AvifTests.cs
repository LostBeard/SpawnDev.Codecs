// Tests of the AVIF decoder. The files and their truth come from scripts/images/make_avif_fixtures.py: dav1d's planes, converted there in double precision and rounded
// to the nearest value; files of libavif, of ffmpeg, and of a box writer for what those two do not write.
//
// The kernel's factors have 26 bits behind the point, so a value that lies within about a thousandth of a half may round to the other side: a sample may differ by 1, and
// only a few may. Alpha is exact.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string AvifPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.Avif.";

    private sealed record AvifFixture(string Name, int Width, int Height, int Frames, int Depth, bool Alpha, int Orientation, int Plays, int[] Milliseconds, bool Premultiplied,
        string Chroma, int GridColumns, int GridRows, (int, int, int, int)? Clap, int ShownWidth, int ShownHeight)
    {
        public byte[] File => ReadEmbedded(AvifPrefix + Name + ".avif");
        /// <summary>The pixels of every frame as stored, one after the other.</summary>
        public byte[] Truth(PixelFormat format) => Gunzip(ReadEmbedded(AvifPrefix + Name + (format == PixelFormat.Rgba16 ? ".rgba16.gz" : ".rgba8.gz")));
        /// <summary>The picture cut, turned and mirrored (RGBA8), for files with such properties.</summary>
        public byte[] Shown => Gunzip(ReadEmbedded(AvifPrefix + Name + ".shown.gz"));
        public bool HasTransforms => Orientation != 1 || Clap != null;
    }

    private static List<AvifFixture> AvifFixtures()
    {
        var list = new List<AvifFixture>();
        foreach (string line in System.Text.Encoding.ASCII.GetString(ReadEmbedded(AvifPrefix + "files.tsv")).Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] c = line.TrimEnd('\r').Split('\t');
            int[] Numbers(string text, char by) => text.Split(by).Select(int.Parse).ToArray();
            int[] grid = Numbers(c[11], 'x'), shown = Numbers(c[13], 'x');
            int[]? clap = c[12] == "-" ? null : Numbers(c[12], ',');
            list.Add(new AvifFixture(c[0], int.Parse(c[1]), int.Parse(c[2]), int.Parse(c[3]), int.Parse(c[4]), c[5] == "1", int.Parse(c[6]), int.Parse(c[7]), Numbers(c[8], ','), c[9] == "1",
                c[10], grid[0], grid[1], clap == null ? null : (clap[0], clap[1], clap[2], clap[3]), shown[0], shown[1]));
        }
        True(list.Count >= 70, $"only {list.Count} AVIF fixtures");
        return list;
    }

    /// <summary>What is wrong with a picture, or null.</summary>
    private static string? AvifDifference(ReadOnlySpan<byte> truth, ReadOnlySpan<byte> got, PixelFormat format, int width, bool premultiplied)
    {
        if (truth.Length != got.Length) return $"{got.Length} bytes, want {truth.Length}";
        int each = format == PixelFormat.Rgba16 ? 2 : 1, max = each == 2 ? 65535 : 255, samples = truth.Length / each, near = 0;
        int Value(ReadOnlySpan<byte> d, int i) => each == 1 ? d[i] : d[2 * i] | d[2 * i + 1] << 8;
        for (int i = 0; i < samples; i++)
        {
            int want = Value(truth, i), have = Value(got, i);
            if (want == have) continue;
            int alpha = Value(truth, i | 3), pixel = i / 4;
            // colours of 16 bits are rounded before alpha is divided out
            int allowed = (i & 3) == 3 ? 0 : premultiplied && each == 2 ? 2 + max / (2 * Math.Max(alpha, 1)) : 1;
            if (Math.Abs(want - have) > allowed) return $"pixel ({pixel % width}, {pixel / width}) channel {i & 3}: {have}, want {want} (alpha {alpha})";
            if (allowed == 1) near++;
        }
        int limit = Math.Max(3, samples / (premultiplied ? 100 : 500));
        return near > limit ? $"{near} of {samples} samples are 1 off, {limit} may be" : null;
    }

    /// <summary>
    /// The container alone: size, depth, alpha, orientation, frames, plays, grid, clean aperture and metadata of every file; then damaged files, which must be refused as
    /// such or read, never fail in another way.
    /// </summary>
    [TestMethod(Category = "CpuOnly", Timeout = 300000)]
    public async Task AvifDecoderGpu_ReadsEveryContainer_AndRefusesDamagedOnes()
    {
        CpuOnlyTest();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var dec = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            foreach (var x in AvifFixtures())
                try
                {
                    byte[] file = x.File;
                    Equal(ImageFormat.Avif, ImageDecoderGpu.Detect(file.AsSpan(0, Math.Min(file.Length, ImageFormatDetector.SniffLength))), "detected format");
                    var facts = await dec.ReadFileInfoAsync(file);
                    Equal(new ImageInfo(ImageFormat.Avif, x.Width, x.Height, x.Alpha, x.Depth, x.Frames, x.Orientation), facts.Info, "info");
                    Equal(x.Chroma == "4:0:0", facts.Monochrome, "monochrome");
                    if (!facts.Monochrome) Equal(x.Chroma switch { "4:2:0" => ChromaSampling.Yuv420, "4:2:2" => ChromaSampling.Yuv422, _ => ChromaSampling.Yuv444 }, facts.Chroma, "chroma format");
                    Equal(x.Premultiplied, facts.Premultiplied, "premultiplied");
                    Equal(x.Frames > 1, facts.IsSequence, "sequence");
                    Equal((x.GridColumns, x.GridRows), (facts.GridColumns, facts.GridRows), "grid");
                    Equal(x.Clap, facts.CleanAperture, "clean aperture");
                    var shown = await dec.ReadInfoAsync(file, new AvifDecodeOptions { ApplyTransforms = true });
                    Equal((x.ShownWidth, x.ShownHeight, 1), (shown.Width, shown.Height, shown.Orientation), "size and orientation when transformed");
                    Equal(x.Plays, await dec.ReadLoopCountAsync(file), "plays");
                    var frames = await dec.ReadFramesAsync(file);
                    var want = Enumerable.Range(0, x.Frames).Select(k => new ImageFrameInfo(k, 0, 0, x.Width, x.Height, x.Milliseconds[k], FrameDispose.None, FrameBlend.Source));
                    True(frames.SequenceEqual(want), $"frames {string.Join("; ", frames)}");
                    var metadata = await dec.ReadMetadataAsync(file);
                    if (x.Name == "libavif_metadata")
                    {
                        EqualBytes(ReadEmbedded(AvifPrefix + x.Name + ".icc"), metadata.IccProfile!, "ICC");
                        EqualBytes(ReadEmbedded(AvifPrefix + x.Name + ".exif"), metadata.Exif!, "EXIF");
                        EqualBytes(ReadEmbedded(AvifPrefix + x.Name + ".xmp"), metadata.Xmp!, "XMP");
                    }
                    else True(metadata.IccProfile == null && metadata.Xmp == null, "metadata out of nothing");
                }
                catch (Exception e) { failures.Add($"{x.Name}: {e.GetType().Name}: {e.Message}"); }

            // damage: each file cut at many places, and with single bytes changed
            var random = new Random(91);
            int refused = 0, read = 0;
            foreach (var x in AvifFixtures())
            {
                byte[] good = x.File;
                for (int k = 0; k < 400; k++)
                {
                    byte[] bad = k < 100 ? good.AsSpan(0, 1 + random.Next(good.Length - 1)).ToArray() : (byte[])good.Clone();
                    if (k >= 100)
                        for (int n = k % 3; n >= 0; n--) bad[random.Next(Math.Min(bad.Length, 1500))] = (byte)(k % 2 == 0 ? random.Next(256) : k % 4 == 1 ? 255 : 0);
                    try
                    {
                        await dec.ReadFileInfoAsync(bad);
                        await dec.ReadFramesAsync(bad);
                        await dec.ReadLoopCountAsync(bad);
                        await dec.ReadMetadataAsync(bad);
                        read++;
                    }
                    catch (ImageDecodeException) { refused++; }
                    catch (NotSupportedException) { refused++; }
                    catch (Exception e) { failures.Add($"{x.Name}, damage {k}: {e.GetType().Name}: {e.Message}"); }
                }
            }
            Console.WriteLine($"[report] AVIF containers: {refused} damaged files refused, {read} still readable, {failures.Count} failures");
            NoFailures(failures.Take(40).ToList());
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Every file with one decoder: every frame in 8 bits, in 16 where there are more than 8, and the picture as it is to be shown.</summary>
    [TestMethod(Timeout = 1200000, Category = "NotOnWebGL")]
    public async Task AvifDecoderGpu_EveryFile_MatchesTheExactConversion()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new AvifDecoderGpu(acc);
            var failures = new List<string>();
            int pictures = 0;
            foreach (var x in AvifFixtures())
                try
                {
                    byte[] file = x.File;
                    foreach (var format in x.Depth > 8 ? new[] { PixelFormat.Rgba8, PixelFormat.Rgba16 } : new[] { PixelFormat.Rgba8 })
                    {
                        byte[] truth = x.Truth(format);
                        int size = truth.Length / x.Frames, next = 0;
                        await dec.DecodeFramesAsync(file, (frame, image) =>
                        {
                            Equal(next++, frame.Index, "frame");
                            pictures++;
                            if (AvifDifference(truth.AsSpan(frame.Index * size, size), image.Pixels, format, x.Width, x.Premultiplied) is { } d) failures.Add($"{x.Name} {format} frame {frame.Index}: {d}");
                            return Task.CompletedTask;
                        }, format: format);
                        Equal(x.Frames, next, "frames");
                    }
                    if (!x.HasTransforms) continue;
                    var shown = await dec.DecodeAsync(file, options: new AvifDecodeOptions { ApplyTransforms = true });
                    Equal((x.ShownWidth, x.ShownHeight), (shown.Info.Width, shown.Info.Height), "size as shown");
                    if (AvifDifference(x.Shown, shown.Pixels, PixelFormat.Rgba8, x.ShownWidth, false) is { } diff) failures.Add($"{x.Name} as shown: {diff}");
                }
                catch (Exception e) { failures.Add($"{x.Name}: {e.GetType().Name}: {e.Message}"); }
            Console.WriteLine($"[report] {acc.AcceleratorType}: AVIF, {pictures} pictures, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Files and pixels on the accelerator, single frames in any order, passes with some frames, the 16-bit turn, cancellation, damaged pictures (which must leave nothing
    /// behind for the next file), and the same through <see cref="ImageDecoderGpu"/>.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task AvifDecoderGpu_Views_SingleFrames_AndDamage()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new AvifDecoderGpu(acc);
            using var any = new ImageDecoderGpu(acc);
            var failures = new List<string>();
            var fixtures = AvifFixtures().ToDictionary(x => x.Name);
            foreach (string name in new[] { "ffmpeg_sequence_10", "libavif_sequence_alpha", "ffmpeg_sequence_once", "grid_alpha_grid", "libavif_premultiplied" })
            {
                var x = fixtures[name];
                byte[] file = x.File;
                var format = x.Depth > 8 ? PixelFormat.Rgba16 : PixelFormat.Rgba8;
                byte[] truth = x.Truth(format);
                int size = truth.Length / x.Frames;
                void Check(int k, byte[] got, string how)
                {
                    if (AvifDifference(truth.AsSpan(k * size, size), got, format, x.Width, x.Premultiplied) is { } d) failures.Add($"{name} frame {k} ({how}): {d}");
                }
                // the file with other bytes behind it, the output full of other values
                using var buffer = DeviceVerify.Upload(acc, file.Concat(Enumerable.Repeat((byte)0xA5, 77)).ToArray());
                using var canvas = DeviceVerify.Poisoned(acc, size);
                foreach (int k in x.Frames == 1 ? new[] { 0 } : new[] { x.Frames - 1, 0, 2, 1 })
                {
                    var info = await dec.DecodeFrameAsync(buffer.View, file.Length, k, canvas.View, format);
                    Equal(x.Frames, info.FrameCount, "frame count");
                    Check(k, await DeviceTransfer.DownloadAsync(canvas.View, size), "alone into a view");
                    Check(k, (await any.DecodeFrameAsync(file, k, format)).Pixels, "alone, through ImageDecoderGpu");
                }
                var seen = new List<int>();
                await dec.DecodeFramesAsync(buffer.View, file.Length, canvas.View, async frame =>
                {
                    seen.Add(frame.Index);
                    Check(frame.Index, await DeviceTransfer.DownloadAsync(canvas.View, size), "every second in a pass");
                }, k => k % 2 == 0, format);
                Equal(string.Join(",", Enumerable.Range(0, x.Frames).Where(k => k % 2 == 0)), string.Join(",", seen), $"{name}: frames of the pass");
                int count = 0;
                await any.DecodeFramesAsync(buffer.View, file.Length, canvas.View, async frame => Check(count++, await DeviceTransfer.DownloadAsync(canvas.View, size), "a pass through ImageDecoderGpu"), null, format);
                Equal(x.Frames, count, $"{name}: frames through ImageDecoderGpu");
                Equal(x.Frames > 1 ? x.Plays : 1, await any.ReadPlayCountAsync(file), $"{name}: play count");
                Equal(x.Frames, (await any.ReadFramesAsync(buffer.View, file.Length)).Length, $"{name}: frame list");
                await ThrowsAsync<ArgumentOutOfRangeException>(() => dec.DecodeFrameAsync(file, x.Frames), $"{name}: a frame behind the last");
                using var small = acc.Allocate1D<byte>(size - 1);
                await ThrowsAsync<ArgumentException>(() => dec.DecodeAsync(buffer.View, file.Length, small.View, format), $"{name}: an output that is too small");
            }

            // 16 bits, cut and turned: the same as the turned 8 bits of a picture that has only 8, up to the rounding
            var turned = fixtures["clap_irot_imir"];
            var wide = await dec.DecodeAsync(turned.File, PixelFormat.Rgba16, new AvifDecodeOptions { ApplyTransforms = true });
            byte[] rounded = new byte[turned.Shown.Length];
            for (int i = 0; i < rounded.Length; i++) rounded[i] = (byte)(((wide.Pixels[2 * i] | wide.Pixels[2 * i + 1] << 8) + 128) / 257);
            if (AvifDifference(turned.Shown, rounded, PixelFormat.Rgba8, turned.ShownWidth, false) is { } diff) failures.Add($"16 bits as shown: {diff}");

            using var cancel = new CancellationTokenSource();
            int done = 0;
            await ThrowsAsync<OperationCanceledException>(() => dec.DecodeFramesAsync(fixtures["ffmpeg_sequence_forever"].File, (_, _) =>
            {
                if (++done == 2) cancel.Cancel();
                return Task.CompletedTask;
            }, cancellationToken: cancel.Token), "cancelled");
            Equal(2, done, "frames before the cancellation");

            // damaged AV1 data: refused, or decoded to something; and then a good file is what it always was
            var good = fixtures["libavif_420_full"];
            var random = new Random(17);
            int refused = 0;
            foreach (string name in new[] { "libavif_420_full", "ffmpeg_sequence_forever", "libavif_alpha" })
                for (int k = 0; k < 8; k++)
                {
                    byte[] bad = fixtures[name].File;
                    for (int n = 0; n < 6; n++) bad[bad.Length - 1 - random.Next(bad.Length / 3)] ^= (byte)(1 + random.Next(255));   // (the pictures are at the end)
                    try { await dec.DecodeFramesAsync(bad, (_, _) => Task.CompletedTask); }
                    catch (ImageDecodeException) { refused++; }
                    catch (NotSupportedException) { refused++; }
                    catch (Exception e) { failures.Add($"{name}, damage {k}: {e.GetType().Name}: {e.Message}"); }
                    if (k % 4 != 3) continue;
                    byte[] again = (await dec.DecodeAsync(good.File)).Pixels;
                    if (AvifDifference(good.Truth(PixelFormat.Rgba8), again, PixelFormat.Rgba8, good.Width, false) is { } after)
                        failures.Add($"a good file after damaged ones: {after}");
                }
            Console.WriteLine($"[report] {acc.AcceleratorType}: AVIF, {refused} of 24 damaged files refused, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "BrowserOnly,NotOnWebGL")]
    public async Task AvifDecoderGpu_TypedArrays()
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            await RunAvifTypedArraysAsync(acc);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunAvifTypedArraysAsync(Accelerator acc)
    {
        using var dec = new AvifDecoderGpu(acc);
        using var any = new ImageDecoderGpu(acc);
        var failures = new List<string>();
        foreach (var x in AvifFixtures().Where(x => x.Name is "libavif_alpha" or "libavif_sequence" or "aom_yuv420p10"))
        {
            byte[] file = x.File, truth = x.Truth(PixelFormat.Rgba8);
            using var js = new Uint8Array(file.Length);
            js.Set(file);
            int size = truth.Length / x.Frames, next = 0;
            Equal(x.Width, (await dec.ReadInfoAsync(js)).Width, $"{x.Name}: width");
            Equal(x.Frames, (await dec.ReadFramesAsync(js)).Length, $"{x.Name}: frames");
            Equal(x.Plays, await dec.ReadLoopCountAsync(js), $"{x.Name}: plays");
            Equal(x.Depth, (await dec.ReadFileInfoAsync(js)).Info.BitDepth, $"{x.Name}: depth");
            True((await dec.ReadMetadataAsync(js)).IccProfile == null, $"{x.Name}: no profile");
            await dec.DecodeFramesAsync(js, (frame, image) =>
            {
                using (image)
                    if (AvifDifference(truth.AsSpan(frame.Index * size, size), image.Pixels.ReadBytes(), PixelFormat.Rgba8, x.Width, x.Premultiplied) is { } d) failures.Add($"{x.Name} frame {frame.Index}: {d}");
                next++;
                return Task.CompletedTask;
            });
            Equal(x.Frames, next, $"{x.Name}: frames of the pass");
            using var last = await any.DecodeFrameAsync(js, x.Frames - 1);
            if (AvifDifference(truth.AsSpan((x.Frames - 1) * size, size), last.Pixels.ReadBytes(), PixelFormat.Rgba8, x.Width, x.Premultiplied) is { } alone) failures.Add($"{x.Name}, the last alone: {alone}");
        }
        NoFailures(failures);
    }
}
