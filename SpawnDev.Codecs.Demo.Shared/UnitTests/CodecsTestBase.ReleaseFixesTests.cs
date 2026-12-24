// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The faults of 1.1.20 and before that this release fixes, each with the test that shows it.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private static byte[] BigEndian(int bytes, long value) => Enumerable.Range(0, bytes).Select(k => (byte)(value >> 8 * (bytes - 1 - k))).ToArray();

    private static byte[] BigEndian(int v) => [(byte)(v >> 24), (byte)(v >> 16), (byte)(v >> 8), (byte)v];

    private static byte[] AvifBox(string type, params byte[][] content)
        => BigEndian(4, 8 + content.Sum(c => c.Length)).Concat(System.Text.Encoding.ASCII.GetBytes(type)).Concat(content.SelectMany(c => c)).ToArray();

    /// <summary>
    /// Fails when a decoder test found differences. Each entry starts with its file's name ("name frame 3: ..." or "name: ..."); the message has
    /// the number of files, then each file's first difference, so a long list still shows every file.
    /// </summary>
    private static void NoFailures(List<string> failures)
    {
        if (failures.Count == 0) return;
        var files = failures.GroupBy(f => f.Split(' ', ':')[0]).ToList();
        throw new Exception($"{failures.Count} mismatches in {files.Count} files (a file is left after a few):\n"
            + string.Join("\n", files.Select(f => f.Count() == 1 ? f.First() : $"{f.First()} (+{f.Count() - 1})")));
    }

    /// <summary>
    /// An exception for such a list: the innermost one, because what a kernel throws arrives wrapped, with the place in the library it came from (else the topmost place).
    /// </summary>
    private static string Cause(Exception e)
    {
        while (e.InnerException is { } inner) e = inner;
        string[] places = e.StackTrace?.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) ?? System.Array.Empty<string>();
        string? place = places.FirstOrDefault(p => p.Contains("SpawnDev.Codecs.") && !p.Contains(".UnitTests.")) ?? places.FirstOrDefault();
        return $"{e.GetType().Name}: {e.Message} {place}".TrimEnd();
    }

    private static async Task ThrowsAsync<TException>(Func<Task> action, string? context = null) where TException : Exception
    {
        try { await action(); }
        catch (TException) { return; }
        catch (Exception ex)
        {
            throw new Exception($"{context}: Expected {typeof(TException).Name} but got {ex.GetType().Name}: {ex.Message}");
        }
        throw new Exception($"{context}: Expected {typeof(TException).Name} but no exception was thrown");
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

    /// <summary>
    /// Full hits right out of silence, variable bit rate: a window's gain is large there and its mask far below its largest value. The values have to stay within the 8206 that a file can hold (a mask
    /// that asks for more was taken for one that no step fulfils, and the granule came out thousands of times too fine).
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Mp3EncoderGpu_Vbr_HitsOutOfSilence_StayWithinTheFormat()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            using var dec = new Mp3DecoderGpu(acc);
            var failures = new List<string>();
            foreach (var (rate, channels) in new[] { (32000, 2), (44100, 1), (22050, 1) })
            {
                // a hit every 0.13 s, each at another place of its granule; between them nothing, or next to nothing
                var random = new Random(rate);
                var sound = new float[rate * channels];
                for (int hit = 0; hit < 7; hit++)
                {
                    int start = (int)((hit + 0.5) * 0.13 * rate) + 97 * hit, length = rate / 100;
                    for (int i = 0; i < length; i++)
                        for (int c = 0; c < channels; c++)
                            sound[(start + i) * channels + c] = (float)(0.95 * Math.Exp(-8.0 * i / length) * (hit % 2 == 0 ? Math.Sin(i * (0.3 + 0.2 * hit)) : random.NextDouble() * 2 - 1));
                }
                if (channels == 2) for (int i = 0; i < sound.Length; i++) sound[i] += (float)(random.NextDouble() - 0.5) * 2e-5f;
                foreach (int quality in new[] { 0, 1, 5, 9 })
                {
                    string name = $"{rate} Hz {channels} ch V{quality}";
                    byte[] file = await enc.EncodeAsync(sound, channels, rate, new Mp3EncodeOptions { VbrQuality = quality });
                    var heard = await dec.DecodeAsync(file);
                    double snr = AlignedSnr(sound, heard.Interleaved, channels, 1).Snr, agree = double.NaN;
                    if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable())
                    {
                        agree = AlignedSnr(heard.Interleaved, FfmpegOracle.DecodeFloat(file, ".mp3"), channels, 1).Snr;
                        if (!(agree > 80)) failures.Add($"{name}: FFmpeg's sound is {agree:F1} dB from ours");
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType} {name}: {file.Length} bytes, {snr:F1} dB, {enc.LastRequantFrames} frames quantized again; FFmpeg and Mp3DecoderGpu agree to {agree:F1} dB");
                    if (heard.LostFrames != 0 || snr < 12 - quality) failures.Add($"{name}: {heard.LostFrames} frames lost, {snr:F1} dB");
                }
            }
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>One encoder makes files of large pictures, then of smaller ones, in both codecs: each file is the one a new encoder makes.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoFileEncoder_LargePicturesThenSmall_SameFilesAsNewEncoders()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var (name, options) in new (string, VideoFileEncodeOptions)[]
            {
                ("VP9", new() { Codec = VideoCodec.Vp9, Container = VideoContainer.WebM }),
                ("AV1", new() { Codec = VideoCodec.Av1, Container = VideoContainer.WebM }),
            })
                foreach (var (w, h) in new[] { (272, 144), (79, 45), (64, 64), (144, 80) })
                {
                    var frames = TestFrames(w, h, 3, smooth: true);
                    byte[] file;
                    try { file = await encoder.EncodeAsync(frames, w, h, 24, 1, null, options); }
                    catch (Exception ex) { failures.Add($"{name} {w}x{h}: {ex.GetType().Name}: {ex.Message}"); continue; }
                    using var other = new VideoFileEncoderGpu(acc);
                    byte[] expected = await other.EncodeAsync(frames, w, h, 24, 1, null, options);
                    if (!file.AsSpan().SequenceEqual(expected)) failures.Add($"{name} {w}x{h}: {file.Length} bytes, {expected.Length} from a new encoder, not the same");
                }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// A VP9 file that says BT.709 loads with BT.709's matrix, and one that says BT.601 with that one's: the same samples in both, as only the three bits in the frames' headers differ.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task VideoLoaderGpu_Vp9_ByTheMatrixItNames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int w = 64, h = 48;
            using var encoder = new VideoFileEncoderGpu(acc);
            // key frames only: they are the ones that name the colours
            byte[] file = await encoder.EncodeAsync(TestFrames(w, h, 2, smooth: true), w, h, 24, 1, null, new() { Codec = VideoCodec.Vp9, Container = VideoContainer.WebM });
            byte[] Named(int space)
            {
                byte[] f = file.ToArray();
                int found = 0;
                for (int k = 0; k + 3 < f.Length; k++)
                    if (f[k] == 0x49 && f[k + 1] == 0x83 && f[k + 2] == 0x42) { f[k + 3] = (byte)(f[k + 3] & 0x0F | space << 5); found++; }   // color_space, then color_range 0
                True(found > 0, "the file has a VP9 key frame");
                return f;
            }
            using var loader = new VideoLoaderGpu(acc);
            using var webm = new WebMVideoLoaderGpu(acc);
            using var dec = new SpawnDev.Codecs.Video.Vp9.Decoder.Vp9DecoderGpu(acc);
            var convert = new SpawnDev.Codecs.Images.Yuv.Yuv420ToRgb16Gpu(acc);
            await convert.EnsureKernelsAsync();
            var failures = new List<string>();
            foreach (var (space, matrix) in new[] { (0, SpawnDev.Codecs.Images.Yuv.Yuv420Matrix.Bt601), (1, SpawnDev.Codecs.Images.Yuv.Yuv420Matrix.Bt601), (2, SpawnDev.Codecs.Images.Yuv.Yuv420Matrix.Bt709) })
            {
                byte[] named = Named(space);
                var expected = new List<float[]>();
                await foreach (var picture in dec.DecodeFileAsync(named))
                {
                    using var planes = acc.Allocate1D(picture.Planes);
                    using var rgb = acc.Allocate1D<float>(w * h * 3);
                    convert.ConvertToFloat(planes.View, w, h, rgb.View, matrix, 8);
                    expected.Add(await rgb.CopyToHostAsync());
                }
                foreach (var (name, loaded) in new[] { ("VideoLoaderGpu", await loader.LoadAsync(named)), ("WebMVideoLoaderGpu", await webm.LoadAsync(named)) })
                {
                    if (loaded.Frames.Count != 2 || expected.Count != 2) failures.Add($"{name}, color_space {space}: {loaded.Frames.Count} pictures loaded, {expected.Count} decoded");
                    for (int f = 0; f < Math.Min(loaded.Frames.Count, expected.Count); f++)
                        if (!loaded.Frames[f].AsSpan().SequenceEqual(expected[f])) failures.Add($"{name}, color_space {space}: picture {f} has not the colours of {matrix}");
                }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
