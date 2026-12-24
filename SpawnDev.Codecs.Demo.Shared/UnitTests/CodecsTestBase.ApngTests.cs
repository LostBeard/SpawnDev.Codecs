// Tests for animated PNG (Images/Png: PngDecoderGpu.Animation, ApngKernels, PngEncoderGpu.Animation).
//
// Decoder oracle: scripts/images/make_apng_fixtures.py. The canvases are composed from the sample arrays the files are made
// of, by the rules of the PNG specification; ffmpeg and Pillow agree with them where they implement the rule.
//
// Encoder oracle: the host-side reader of CodecsTestBase.PngEncoderGpuTests. Every frame of a file is taken out as a PNG of
// its own (its fdAT data as IDAT), so its CRCs, zlib stream and filters are checked by code that shares nothing with the
// library; on the desktop ffmpeg shows the same files.

using System.Buffers.Binary;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string ApngPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.Apng.";

    private sealed record ApngFixture(string Name, int Width, int Height, int Plays, bool Wide, ImageFrameInfo[] Frames)
    {
        public byte[] File => ReadEmbedded(ApngPrefix + Name + ".png");
        /// <summary>The canvas of each frame, one after the other.</summary>
        public byte[] Truth(PixelFormat format) => Gunzip(ReadEmbedded(ApngPrefix + Name + (format == PixelFormat.Rgba16 ? ".rgba16.gz" : ".rgba8.gz")));
    }

    private static List<ApngFixture> ApngFixtures()
    {
        var list = new List<ApngFixture>();
        foreach (string line in System.Text.Encoding.ASCII.GetString(ReadEmbedded(ApngPrefix + "files.tsv")).Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] c = line.TrimEnd('\r').Split('\t');
            var frames = c[5].Split(' ').Select((text, k) =>
            {
                int[] v = text.Split(',').Select(int.Parse).ToArray();
                return new ImageFrameInfo(k, v[0], v[1], v[2], v[3], v[4], (FrameDispose)v[5], (FrameBlend)v[6]);
            }).ToArray();
            list.Add(new ApngFixture(c[0], int.Parse(c[1]), int.Parse(c[2]), int.Parse(c[3]), c[4] == "1", frames));
        }
        True(list.Count >= 20, $"only {list.Count} APNG fixtures");
        return list;
    }

    /// <summary>
    /// Every file: its list of frames, and every canvas in 8 bits (and 16 where the fixture has them), all in one pass, one by one into a buffer full of other
    /// values, and a few of them alone.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngDecoderGpu_Animations_EveryFrameMatches()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new PngDecoderGpu(acc);
            var failures = new List<string>();
            int canvases = 0, files = 0;
            foreach (var x in ApngFixtures())
            {
                files++;
                byte[] png = x.File;
                try
                {
                    var info = await dec.ReadInfoAsync(png);
                    Equal(x.Width, info.Width, $"{x.Name}: width");
                    Equal(x.Height, info.Height, $"{x.Name}: height");
                    Equal(x.Frames.Length, info.FrameCount, $"{x.Name}: frames");
                    Equal(x.Plays, await dec.ReadLoopCountAsync(png), $"{x.Name}: plays");
                    var frames = await dec.ReadFramesAsync(png);
                    Equal(x.Frames.Length, frames.Length, $"{x.Name}: frames of the list");
                    for (int k = 0; k < frames.Length; k++)
                        if (frames[k] != x.Frames[k]) failures.Add($"{x.Name}: frame {k} is {frames[k]}, want {x.Frames[k]}");

                    foreach (var format in x.Wide ? new[] { PixelFormat.Rgba8, PixelFormat.Rgba16 } : new[] { PixelFormat.Rgba8 })
                    {
                        byte[] truth = x.Truth(format);
                        int bpp = ImageInfo.BytesPerPixel(format), size = x.Width * x.Height * bpp;
                        void Check(int k, byte[] got, string how)
                        {
                            canvases++;
                            var diff = ComparePixels(truth.AsSpan(k * size, size).ToArray(), got, bpp, x.Width);
                            if (diff != null) failures.Add($"{x.Name} {format} frame {k} ({how}): {diff}");
                        }

                        int next = 0;
                        var canvasInfo = await dec.DecodeFramesAsync(png, (frame, image) =>
                        {
                            Equal(next, frame.Index, $"{x.Name}: order");
                            Check(next++, image.Pixels, "one pass");
                            return Task.CompletedTask;
                        }, format: format);
                        Equal(x.Frames.Length, next, $"{x.Name}: frames of the pass");
                        bool transparent = false;
                        for (int i = bpp - 1; i < truth.Length; i += bpp) transparent |= truth[i] != 255;
                        if (transparent && !canvasInfo.HasAlpha) failures.Add($"{x.Name}: a canvas has transparent pixels, HasAlpha is false");

                        using var file = acc.Allocate1D<byte>(png.Length + 5);
                        DeviceTransfer.Upload(file.View, png);
                        using var output = acc.Allocate1D<byte>(size + 13);
                        var other = new byte[output.Length];
                        System.Array.Fill(other, (byte)0xA7);
                        for (int k = frames.Length - 1; k >= 0; k--)
                        {
                            DeviceTransfer.Upload(output.View, other);
                            await dec.DecodeFrameAsync(file.View, png.Length, k, output.View, format);
                            byte[] all = await DeviceTransfer.DownloadAsync(output.View, output.Length);
                            Check(k, all.AsSpan(0, size).ToArray(), "alone");
                            for (int i = size; i < all.Length; i++) if (all[i] != 0xA7) { failures.Add($"{x.Name}: byte {i} behind the picture was written"); break; }
                        }

                        // two frames of the middle: those before the first wanted one are drawn only as far as they matter
                        int a = frames.Length / 3, b = Math.Min(frames.Length - 1, a + 2);
                        var seen = new List<int>();
                        await dec.DecodeFramesAsync(png, (frame, image) =>
                        {
                            seen.Add(frame.Index);
                            Check(frame.Index, image.Pixels, "wanted");
                            return Task.CompletedTask;
                        }, k => k == a || k == b, format);
                        True(seen.SequenceEqual(a == b ? new[] { a } : new[] { a, b }), $"{x.Name}: wanted {a} and {b}, got {string.Join(", ", seen)}");
                    }
                }
                catch (Exception e) { failures.Add($"{x.Name}: {e.GetType().Name}: {e.Message}"); }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: animated PNG, {canvases} canvases of {files} files, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    private static List<(string Type, byte[] Data)> PngChunksOf(byte[] file)
    {
        var list = new List<(string, byte[])>();
        for (int p = 8; p < file.Length;)
        {
            int n = BinaryPrimitives.ReadInt32BigEndian(file.AsSpan(p));
            list.Add((System.Text.Encoding.ASCII.GetString(file, p + 4, 4), file.AsSpan(p + 8, n).ToArray()));
            p += 12 + n;
        }
        return list;
    }

    private static byte[] PngOfChunks(IEnumerable<(string Type, byte[] Data)> chunks)
    {
        var file = new MemoryStream();
        file.Write(new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A });
        foreach (var (type, data) in chunks) AppendHostChunk(file, type, data);
        return file.ToArray();
    }

    /// <summary>A list of frames that is not right is an error that names the frame, for the frames only: the default image still decodes.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngDecoderGpu_Animations_DamagedLists_AreErrors()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new PngDecoderGpu(acc);
            var failures = new List<string>();
            var whole = PngChunksOf(ApngFixtures().Single(f => f.Name == "small_chunks").File);
            int FirstOf(string type, int skip = 0) => whole.Select((c, i) => (c.Type, i)).Where(c => c.Type == type).Skip(skip).First().i;

            async Task Expect(string what, string message, Action<List<(string Type, byte[] Data)>> damage, Func<byte[], byte[]>? bytes = null)
            {
                var chunks = whole.Select(c => (c.Type, (byte[])c.Data.Clone())).ToList();
                damage(chunks);
                byte[] png = PngOfChunks(chunks);
                if (bytes != null) png = bytes(png);
                foreach (var (how, run) in new (string, Func<Task>)[]
                {
                    ("ReadFramesAsync", () => dec.ReadFramesAsync(png)),
                    ("DecodeFrameAsync", () => dec.DecodeFrameAsync(png, 2)),
                })
                {
                    try { await run(); failures.Add($"{what}: {how} did not throw"); }
                    catch (ImageDecodeException e) when (e.Message.Contains(message)) { }
                    catch (Exception e) { failures.Add($"{what}: {how} threw {e.GetType().Name}: {e.Message}, want \"{message}\""); }
                }
                try { await dec.DecodeAsync(png); }
                catch (Exception e) { failures.Add($"{what}: the default image does not decode: {e.Message}"); }
            }

            void Put(List<(string Type, byte[] Data)> c, int chunk, int at, int value) => BinaryPrimitives.WriteInt32BigEndian(c[chunk].Data.AsSpan(at), value);
            int control = FirstOf("fcTL", 1), data = FirstOf("fdAT", 3), last = whole.FindLastIndex(c => c.Type == "fcTL");
            await Expect("a data chunk is missing", "not in order", c => c.RemoveAt(data));
            await Expect("two data chunks changed places", "not in order", c => (c[data], c[data + 1]) = (c[data + 1], c[data]));
            await Expect("a control chunk is missing", "not in order", c => c.RemoveAt(control));
            await Expect("the last frame is missing", "has 2 of its 3 frames", c => c.RemoveRange(last, c.Count - 1 - last));
            await Expect("more frames than chunks", "only", c => Put(c, FirstOf("acTL"), 0, 100000));
            await Expect("an empty rectangle", "frame 1", c => Put(c, control, 4, 0));
            await Expect("a rectangle over the right edge", "frame 1", c => Put(c, control, 12, 30));
            await Expect("a rectangle over the lower edge", "frame 1", c => Put(c, control, 16, 20));
            await Expect("a rectangle far away", "frame 1", c => Put(c, control, 12, int.MaxValue));
            await Expect("an unknown disposal", "frame 1", c => c[control].Data[24] = 3);
            await Expect("an unknown blend", "frame 1", c => c[control].Data[25] = 2);
            await Expect("a control chunk of 25 bytes", "frame 1", c => c[control] = ("fcTL", c[control].Data.AsSpan(0, 25).ToArray()));
            await Expect("a data chunk without a number", "frame 1", c => c[data] = ("fdAT", new byte[] { 0, 0 }));
            await Expect("a first frame smaller than its data", "frame 0", c => Put(c, FirstOf("fcTL"), 4, 8));
            await Expect("a control chunk with a bad CRC", "bad CRC", _ => { }, png =>
            {
                int p = 8;
                for (int i = 0; i < control; i++) p += 12 + BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(p));
                png[p + 8 + 21] ^= 1;   // the delay: nothing else would show it
                return png;
            });

            // damaged pixels of a frame: found when the frame is drawn; the frames before it are all right
            var spoilt = whole.Select(c => (c.Type, (byte[])c.Data.Clone())).ToList();
            // (behind the last fcTL: a text chunk, 11 bytes of data, none, 11 bytes ...)
            spoilt[last + 4] = ("fdAT", spoilt[last + 4].Item2.Select((b, i) => i == 6 ? (byte)(b ^ 0x55) : b).ToArray());
            byte[] file = PngOfChunks(spoilt);
            Equal(3, (await dec.ReadFramesAsync(file)).Length, "frames of the file with damaged pixels");
            await dec.DecodeFrameAsync(file, 1);
            await ThrowsAsync<ImageDecodeException>(() => dec.DecodeFrameAsync(file, 2), "damaged pixels");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => dec.DecodeFrameAsync(file, 3), "a frame the file does not have");

            // more frames than the file declares: not looked at
            var few = whole.Select(c => (c.Type, (byte[])c.Data.Clone())).ToList();
            Put(few, FirstOf("acTL"), 0, 2);
            Equal(2, (await dec.ReadFramesAsync(PngOfChunks(few))).Length, "frames of a file that declares 2 of 3");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The frames of an animated PNG, read on the host: the control chunk's fields and the frame as a PNG of its own through <see cref="ReadPngOnHost"/>. The numbers of
    /// the fcTL and fdAT chunks are checked, and that the frames are what acTL declares.
    /// </summary>
    private static (int Plays, HostPng? Default, List<(ImageFrameInfo Info, HostPng Png)> Frames) ReadApngOnHost(byte[] file)
    {
        var chunks = PngChunksOf(file);
        byte[] ihdr = chunks[0].Data, actl = chunks.Single(c => c.Type == "acTL").Data;
        var controls = new List<ImageFrameInfo?>();
        var data = new List<List<(string, byte[])>>();
        int sequence = 0;
        foreach (var (type, d) in chunks)
        {
            if (type is "fcTL" or "fdAT") Equal(sequence++, BinaryPrimitives.ReadInt32BigEndian(d), $"the number of an {type} chunk");
            if (type == "fcTL")
            {
                int I(int at) => BinaryPrimitives.ReadInt32BigEndian(d.AsSpan(at));
                int num = BinaryPrimitives.ReadUInt16BigEndian(d.AsSpan(20)), den = BinaryPrimitives.ReadUInt16BigEndian(d.AsSpan(22));
                controls.Add(new ImageFrameInfo(controls.Count(c => c != null), I(12), I(16), I(4), I(8), num * 1000 / den, (FrameDispose)d[24], (FrameBlend)d[25]));
                data.Add(new());
            }
            else if (type == "IDAT")
            {
                if (data.Count == 0) { controls.Add(null); data.Add(new()); }   // the default image is not a frame
                data[^1].Add(("IDAT", d));
            }
            else if (type == "fdAT") data[^1].Add(("IDAT", d.AsSpan(4).ToArray()));
        }
        var pictures = controls.Select((c, k) =>
        {
            var header = (byte[])ihdr.Clone();
            if (c != null)
            {
                BinaryPrimitives.WriteInt32BigEndian(header, c.Width);
                BinaryPrimitives.WriteInt32BigEndian(header.AsSpan(4), c.Height);
            }
            return ReadPngOnHost(PngOfChunks(data[k].Prepend(("IHDR", header)).Append(("IEND", System.Array.Empty<byte>()))));
        }).ToList();
        var frames = controls.Select((c, k) => (c, pictures[k])).Where(f => f.c != null).Select(f => (f.c!, f.Item2)).ToList();
        Equal(BinaryPrimitives.ReadInt32BigEndian(actl), frames.Count, "acTL's number of frames");
        ReadPngOnHost(file);   // every chunk's CRC, and the default image as a program without animation reads it
        return (BinaryPrimitives.ReadInt32BigEndian(actl.AsSpan(4)), controls[0] == null ? pictures[0] : null, frames);
    }

    private static byte[] HostPixels(HostPng png)
    {
        if (png.Depth == 8) return png.Rgba8;
        var b = new byte[png.Rgba16.Length * 2];
        System.Buffer.BlockCopy(png.Rgba16, 0, b, 0, b.Length);
        return b;
    }

    /// <summary>
    /// Animations of several kinds of pictures: each frame is the rectangle that changed, not a pixel more, and its pixels are the source's; the file has the smallest
    /// colour type that holds every picture; our decoder and (on the desktop) ffmpeg show the source pictures. Small blocks, so that a frame has several data chunks.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_Animations_ShowTheSourcePictures()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PngEncoderGpu(acc);
            using var dec = new PngDecoderGpu(acc);
            bool ffmpeg = !OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable();
            var failures = new List<string>();
            var report = new List<string>();
            const int w = 53, h = 37, count = 7;   // 53 * 37 * 4 bytes: no picture but the first begins at a multiple of 256
            foreach (var (name, opaque, gray, wide, type) in new[]
            {
                ("RGBA", false, false, false, 6), ("RGB", true, false, false, 2), ("gray", true, true, false, 0), ("gray + alpha", false, true, false, 4), ("RGBA 16", false, false, true, 6),
                ("RGB 16", true, false, true, 2),
            })
            {
                int bpp = wide ? 8 : 4, size = w * h * bpp;
                var pictures = new byte[count * size];
                byte[] ground = PicturePixels(w, h, 0x5E71, opaque, gray);
                for (int k = 0; k < count; k++)
                {
                    var p = (byte[])ground.Clone();
                    byte[] patch = PicturePixels(w, h, 0x5E80 + k, opaque, gray);
                    // 0: the ground; 1..: patches at other places; 3 = 2 again; 5: one pixel; 6: everything
                    int left = 5 * k, top = 3 * k + 1, right = left + 9 + k, bottom = top + 7;
                    int source = k == 3 ? 2 : k;
                    if (k == 3) (left, top, right, bottom) = (10, 7, 21, 14);
                    if (k == 6) { left = 0; top = 0; right = w; bottom = h; }
                    if (source == 2) patch = PicturePixels(w, h, 0x5E82, opaque, gray);
                    if (k > 0 && k != 5)
                        for (int y = top; y < bottom; y++) patch.AsSpan((y * w + left) * 4, (right - left) * 4).CopyTo(p.AsSpan((y * w + left) * 4));
                    if (k == 5)
                    {
                        p = new byte[w * h * 4];
                        for (int i = 0; i < p.Length; i++) p[i] = pictures[4 * size + i * (bpp / 4) + (wide ? 1 : 0)];
                        int at = (20 * w + 30) * 4;
                        p[at] ^= 0x10; p[at + 1] = p[at]; p[at + 2] = p[at];
                    }
                    if (!wide) p.CopyTo(pictures, k * size);
                    else
                        for (int i = 0; i < p.Length; i++)
                        {
                            pictures[k * size + 2 * i] = p[i] == 255 ? (byte)255 : (byte)(p[i] * 31 + 7);   // the low byte: opaque stays opaque, gray gray
                            pictures[k * size + 2 * i + 1] = p[i];
                        }
                }

                var options = new PngEncodeOptions
                {
                    InputFormat = wide ? PixelFormat.Rgba16 : PixelFormat.Rgba8, BlockSize = 1024, LoopCount = 4,
                    FrameDelaysMs = new[] { 0, 40, 65535, 70000, 655350, 33, 1000 }, TextChunks = new Dictionary<string, string> { ["prompt"] = "{\"seed\": 7}" },
                };
                byte[] file = await enc.EncodeAnimationAsync(pictures, w, h, count, options);
                try
                {
                    var (plays, apart, frames) = ReadApngOnHost(file);
                    Equal(4, plays, $"{name}: plays");
                    True(apart == null, $"{name}: the first picture is a frame");
                    Equal(count, frames.Count, $"{name}: frames");
                    Equal(type, frames[0].Png.ColorType, $"{name}: colour type");
                    True((await dec.ReadTextAsync(file))["prompt"] == "{\"seed\": 7}", $"{name}: text");
                    for (int k = 0; k < count; k++)
                    {
                        var (info, png) = frames[k];
                        // the rectangle that changed, found on the host
                        int x0 = w, y0 = h, x1 = -1, y1 = -1;
                        for (int y = 0; y < h; y++)
                            for (int x = 0; x < w; x++)
                                if (k == 0 || !pictures.AsSpan(k * size + (y * w + x) * bpp, bpp).SequenceEqual(pictures.AsSpan((k - 1) * size + (y * w + x) * bpp, bpp)))
                                    (x0, y0, x1, y1) = (Math.Min(x0, x), Math.Min(y0, y), Math.Max(x1, x), Math.Max(y1, y));
                        var want = x1 < 0 ? (0, 0, 1, 1) : (x0, y0, x1 - x0 + 1, y1 - y0 + 1);
                        if (want != (info.X, info.Y, info.Width, info.Height)) failures.Add($"{name} frame {k}: {info}, want {want}");
                        if (info.Dispose != FrameDispose.None || info.Blend != FrameBlend.Source) failures.Add($"{name} frame {k}: {info}");
                        if (info.DurationMs != options.FrameDelaysMs![k]) failures.Add($"{name} frame {k}: {info.DurationMs} ms, want {options.FrameDelaysMs[k]}");
                        byte[] got = HostPixels(png);
                        bool same = true;
                        for (int y = 0; y < info.Height; y++)
                            same &= got.AsSpan(y * info.Width * bpp, info.Width * bpp).SequenceEqual(pictures.AsSpan(k * size + ((info.Y + y) * w + info.X) * bpp, info.Width * bpp));
                        if (!same) failures.Add($"{name} frame {k}: its pixels are not the source's");
                    }

                    await dec.DecodeFramesAsync(file, (frame, image) =>
                    {
                        var diff = ComparePixels(pictures.AsSpan(frame.Index * size, size).ToArray(), image.Pixels, bpp, w);
                        if (diff != null) failures.Add($"{name}: our decoder, frame {frame.Index}: {diff}");
                        return Task.CompletedTask;
                    }, format: options.InputFormat);

                    // from a view of the accelerator: the same bytes, nothing behind them
                    using var input = acc.Allocate1D<byte>(pictures.Length);
                    DeviceTransfer.Upload(input.View, pictures);
                    using var output = acc.Allocate1D<byte>(PngEncoderGpu.GetMaxEncodedSize(w, h, count, options));
                    int length = await enc.EncodeAnimationAsync(input.View, w, h, count, output.View, options);
                    if (!(await DeviceTransfer.DownloadAsync(output.View, length)).AsSpan().SequenceEqual(file)) failures.Add($"{name}: the view overload writes another file");

                    if (ffmpeg)
                    {
                        // (its writer refuses frames that last no time)
                        byte[] shown = await enc.EncodeAnimationAsync(pictures, w, h, count, new PngEncodeOptions { InputFormat = options.InputFormat, BlockSize = 1024 });
                        var seen = FfmpegOracle.DecodeVideo(shown, ".png", wide ? "rgba64le" : "rgba", size);
                        if (seen.Count != count) failures.Add($"{name}: ffmpeg shows {seen.Count} frames");
                        for (int k = 0; k < Math.Min(count, seen.Count); k++)
                            if (ComparePixels(pictures.AsSpan(k * size, size).ToArray(), seen[k], bpp, w) is { } diff) failures.Add($"{name}: ffmpeg, frame {k}: {diff}");
                    }
                    report.Add($"{name} {file.Length} B, {frames.Sum(f => f.Png.IdatCount)} data chunks");
                }
                catch (Exception e) { failures.Add($"{name}: {e.GetType().Name}: {e.Message}"); }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: animated PNG written, {count} frames of {w}x{h}{(ffmpeg ? ", ffmpeg agrees" : "")}: {string.Join(" | ", report)}; {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Given disposals and blends are written as they are, with whole pictures; a default image that is not a frame; the checks of the options.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task PngEncoderGpu_Animations_RulesAndDefaultImage()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new PngEncoderGpu(acc);
            using var dec = new PngDecoderGpu(acc);
            const int w = 29, h = 18, count = 5, size = w * h * 4;
            var pictures = new byte[count * size];
            for (int k = 0; k < count; k++) PicturePixels(w, h, 0x5F10 + k, false, false).CopyTo(pictures, k * size);

            var disposals = new[] { FrameDispose.None, FrameDispose.Previous, FrameDispose.Background, FrameDispose.None, FrameDispose.None };
            var blends = new[] { FrameBlend.Source, FrameBlend.Over, FrameBlend.Over, FrameBlend.Source, FrameBlend.Over };
            byte[] file = await enc.EncodeAnimationAsync(pictures, w, h, count, new PngEncodeOptions { FrameDisposals = disposals, FrameBlends = blends, FrameDelayMs = 20 });
            var (plays, apart, frames) = ReadApngOnHost(file);
            Equal(0, plays, "plays for ever");
            True(apart == null, "the first picture is a frame");
            Equal(count, frames.Count, "frames");
            for (int k = 0; k < count; k++)
            {
                Equal(new ImageFrameInfo(k, 0, 0, w, h, 20, disposals[k], blends[k]), frames[k].Info, $"frame {k}");
                AssertPixelsEqual(pictures.AsSpan(k * size, size).ToArray(), frames[k].Png.Rgba8, $"frame {k}");
            }
            True((await dec.ReadFramesAsync(file)).SequenceEqual(frames.Select(f => f.Info)), "our decoder reads the same list");
            // frame 3 replaces everything: frame 4 is drawn over it
            byte[] third = (await dec.DecodeFrameAsync(file, 3)).Pixels;
            AssertPixelsEqual(pictures.AsSpan(3 * size, size).ToArray(), third, "a frame that replaces everything");

            // the first picture apart: what a program without animation shows; the frames begin with the second
            file = await enc.EncodeAnimationAsync(pictures, w, h, count, new PngEncodeOptions { SeparateDefaultImage = true, FrameDelaysMs = new[] { 10, 20, 30, 40 }, LoopCount = 1 });
            (plays, apart, frames) = ReadApngOnHost(file);
            Equal(1, plays, "plays once");
            True(apart != null, "the default image is apart");
            AssertPixelsEqual(pictures.AsSpan(0, size).ToArray(), apart!.Rgba8, "the default image");
            AssertPixelsEqual(pictures.AsSpan(0, size).ToArray(), (await dec.DecodeAsync(file)).Pixels, "the default image by our decoder");
            Equal(count - 1, frames.Count, "frames beside the default image");
            Equal(new ImageFrameInfo(0, 0, 0, w, h, 10, FrameDispose.None, FrameBlend.Source), frames[0].Info, "the first frame is whole");
            for (int k = 1; k < count; k++)
                AssertPixelsEqual(pictures.AsSpan(k * size, size).ToArray(), (await dec.DecodeFrameAsync(file, k - 1)).Pixels, $"frame {k - 1} beside the default image");

            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAnimationAsync(pictures, w, h, 0), "no pictures");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAnimationAsync(pictures, w, h, 1, new PngEncodeOptions { SeparateDefaultImage = true }), "a default image and no frame");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAnimationAsync(pictures, w, h, count + 1), "too few pixels");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAnimationAsync(pictures, w, h, count, new PngEncodeOptions { FrameDelaysMs = new[] { 1, 2 } }), "too few delays");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAnimationAsync(pictures, w, h, count, new PngEncodeOptions { FrameDelayMs = 655351 }), "a delay that is too long");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
