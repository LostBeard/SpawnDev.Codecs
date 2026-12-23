// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// YUV of every chroma format, bit depth, matrix and range to RGB (YuvToRgbGpu), and the loaders on files that have them, against ffmpeg's bilinear swscale, which ComfyUI's LoadVideo
// uses (Docs/comfyui-loadvideo-yuv-to-rgb.md; fixtures: scripts/video/make_yuv_rgb_fixtures.py).

using System.Runtime.InteropServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.Yuv;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string TestDataPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.";

    private static List<string[]> YuvRgbTable(string name)
        => System.Text.Encoding.ASCII.GetString(ReadEmbedded(TestDataPrefix + "YuvRgb." + name)).Split('\n').Select(l => l.Trim()).Where(l => l.Length > 0).Select(l => l.Split('\t')).ToList();

    /// <summary>
    /// Pictures of random samples in every format: every float is the one ffmpeg's 16-bit RGB stands for; planes of G, B and R give each value over the largest, from which saving
    /// makes the same bytes again.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task YuvToRgbGpu_EveryFormat_MatchesFfmpeg()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            var converter = new YuvToRgbGpu(acc);
            await converter.EnsureKernelsAsync();
            var rows = YuvRgbTable("planes.tsv");
            var failures = new List<string>();
            int rgbPictures = 0;
            for (int n = 0; n < rows.Count; n++)
            {
                string[] r = rows[n];
                int w = int.Parse(r[0]), h = int.Parse(r[1]), depth = int.Parse(r[3]), matrix = int.Parse(r[4]);
                var chroma = r[2] switch { "420" => ChromaSampling.Yuv420, "422" => ChromaSampling.Yuv422, "440" => ChromaSampling.Yuv440, _ => ChromaSampling.Yuv444 };
                var planes = new byte[YuvToRgbGpu.PlanarBytes(w, h, chroma, depth)];
                uint state = (uint)n + 1;
                for (int i = 0; i < planes.Length; i += depth > 8 ? 2 : 1)
                {
                    state = state * 1664525 + 1013904223;
                    uint sample = state >> (32 - depth);
                    planes[i] = (byte)sample;
                    if (depth > 8) planes[i + 1] = (byte)(sample >> 8);
                }
                using var source = acc.Allocate1D(planes);
                using var target = acc.Allocate1D<float>((long)w * h * 3);
                converter.Convert(source.View, w, h, chroma, depth, matrix, r[5] == "1", target.View);
                float[] rgb = await target.View.CopyToHostAsync();
                if (Md5Hex(MemoryMarshal.AsBytes(rgb.AsSpan()).ToArray()) != r[6]) failures.Add($"{w}x{h} {r[2]}, {depth} bits, matrix {matrix}, {(r[5] == "1" ? "full" : "studio")} range");
                if (matrix != 0) continue;
                rgbPictures++;
                if (depth == 8)
                    for (int i = 0; i < w * h; i++)
                        if ((int)(rgb[3 * i] * 255f) != planes[2 * w * h + i] || (int)(rgb[3 * i + 1] * 255f) != planes[i] || (int)(rgb[3 * i + 2] * 255f) != planes[w * h + i])
                        {
                            failures.Add($"{w}x{h}: pixel {i} of the RGB planes is not saved as the bytes it came from");
                            break;
                        }
            }

            // what is no picture
            using var some = acc.Allocate1D<byte>(64);
            using var few = acc.Allocate1D<float>(48);
            foreach (var (name, attempt) in new (string, Action)[]
            {
                ("RGB planes with 4:2:0", () => converter.Convert(some.View, 4, 4, ChromaSampling.Yuv420, 8, 0, true, few.View)),
                ("9 bits", () => converter.Convert(some.View, 4, 4, ChromaSampling.Yuv420, 9, 1, false, few.View)),
                ("a matrix no one knows", () => converter.Convert(some.View, 4, 4, ChromaSampling.Yuv420, 8, 8, false, few.View)),
                ("planes that are too short", () => converter.Convert(some.View, 4, 4, ChromaSampling.Yuv444, 12, 1, false, few.View)),
                ("RGB that is too short", () => converter.Convert(some.View, 5, 4, ChromaSampling.Yuv420, 8, 1, false, few.View)),
            })
            {
                bool refused = false;
                try { attempt(); }
                catch (ArgumentException) { refused = true; }
                if (!refused) failures.Add($"accepted: {name}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {rows.Count - rgbPictures} YUV pictures against ffmpeg, {rgbPictures} of RGB planes, {failures.Count} failures");
            True(rows.Count == 210 && rgbPictures == 6, $"{rows.Count} pictures, {rgbPictures} of RGB planes: the table has 210 and 6");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(30)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Files of every format through the loader: VP9 profiles 0 to 3 and AV1 profiles 0 to 2 with chroma formats, bit depths, matrices and ranges other than what ComfyUI writes. Every
    /// float is that of ffmpeg's conversion with the colours the stream itself names; the size, the bits and the transfer characteristics are ffprobe's.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoLoaderGpu_EveryFormat_MatchesFfmpeg()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var loader = new VideoLoaderGpu(acc);
            var failures = new List<string>();
            int pictures = 0, files = 0;
            foreach (string[] r in YuvRgbTable("videos.tsv"))
            {
                files++;
                string[] want = r[5].Split(',');
                LoadedVideo v;
                try { v = await loader.LoadAsync(ReadEmbedded(TestDataPrefix + r[0].Replace('/', '.'))); }
                catch (Exception ex) when (ex is NotSupportedException or InvalidDataException or ArgumentException) { failures.Add($"{r[0]}: {ex.Message}"); continue; }
                string said = $"{v.Width}x{v.Height}, {v.BitDepth} bits, transfer {v.TransferCharacteristics}", theirs = $"{r[1]}x{r[2]}, {r[3]} bits, transfer {r[4]}";
                if (said != theirs) failures.Add($"{r[0]}: {said}; ffprobe says {theirs}");
                if (v.Frames.Count != want.Length) failures.Add($"{r[0]}: {v.Frames.Count} pictures, ffmpeg shows {want.Length}");
                int count = Math.Min(v.Frames.Count, want.Length);
                var other = Enumerable.Range(0, count).Where(f => Md5Hex(MemoryMarshal.AsBytes(v.Frames[f].AsSpan()).ToArray()) != want[f]).ToList();
                if (other.Count > 0) failures.Add($"{r[0]}: {other.Count} of {count} pictures are not ffmpeg's, the first is {other[0]}");
                pictures += count;
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {pictures} pictures of {files} files against ffmpeg, {failures.Count} failures");
            True(files == 23, $"{files} files, the table has 23");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(30)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
