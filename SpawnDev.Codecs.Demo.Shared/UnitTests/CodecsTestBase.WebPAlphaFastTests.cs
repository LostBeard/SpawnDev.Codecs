// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// WebPAlphaFilter.Fast = libwebp's default ALPH filter choice (alpha_filtering 1): GetFilterMap with WEBP_FILTER_FAST,
// i.e. GetNumColors and WebPEstimateBestFilter (libwebp 1.6.0 src/enc/alpha_enc.c, src/utils/filters_utils.c). The
// accelerator's map (AlphaFastFilterMapAsync) must equal the transcription below on planes that reach every branch: at
// most 16 values (None), 17..192 (the estimate), more than 192 (None tried too), effort 3 / 4 (None tried above 3),
// pictures too small for any sample row or column.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>libwebp GetFilterMap (WEBP_FILTER_FAST), transcribed: (filter, try None too, distinct values).</summary>
    private static (int Filter, bool TryNone, int Colors) LibwebpFastAlphaFilterMap(byte[] data, int width, int height, int effortLevel)
    {
        // GetNumColors
        var present = new bool[256];
        for (int k = 0; k < width * height; k++) present[data[k]] = true;
        int colors = present.Count(p => p);
        int filter = colors <= 16 ? 0 : LibwebpEstimateBestFilter(data, width, height, width);
        bool tryNone = effortLevel > 3 || colors > 192;
        return (filter, tryNone, colors);
    }

    /// <summary>libwebp WebPEstimateBestFilter, transcribed (SMAX 16, SDIFF = |a - b| &gt;&gt; 4).</summary>
    private static int LibwebpEstimateBestFilter(byte[] data, int width, int height, int stride)
    {
        var bins = new int[4, 16];
        for (int j = 2; j < height - 1; j += 2)
        {
            int p = j * stride;
            int mean = data[p];
            for (int i = 2; i < width - 1; i += 2)
            {
                int diff0 = Math.Abs(data[p + i] - mean) >> 4;
                int diff1 = Math.Abs(data[p + i] - data[p + i - 1]) >> 4;
                int diff2 = Math.Abs(data[p + i] - data[p + i - width]) >> 4;
                int g = data[p + i - 1] + data[p + i - width] - data[p + i - width - 1];
                int gradPred = (g & ~0xff) == 0 ? g : (g < 0 ? 0 : 255);
                int diff3 = Math.Abs(data[p + i] - gradPred) >> 4;
                bins[0, diff0] = 1;
                bins[1, diff1] = 1;
                bins[2, diff2] = 1;
                bins[3, diff3] = 1;
                mean = (3 * mean + data[p + i] + 2) >> 2;
            }
        }
        int bestFilter = 0, bestScore = 0x7fffffff;
        for (int filter = 0; filter < 4; ++filter)
        {
            int score = 0;
            for (int i = 0; i < 16; ++i)
                if (bins[filter, i] > 0) score += i;
            if (score < bestScore)
            {
                bestScore = score;
                bestFilter = filter;
            }
        }
        return bestFilter;
    }

    /// <summary>Synthetic planes for the fast map: a given number of distinct values, in shapes each filter likes.</summary>
    private static IEnumerable<(string Name, int W, int H, byte[] Plane)> AlphaFastPlanes()
    {
        var rnd = new Random(1208);
        foreach (int values in new[] { 2, 16, 17, 60, 192, 193, 256 })
        {
            foreach (var (shape, w, h) in new[] { ("rows", 47, 33), ("cols", 40, 29), ("diag", 64, 48), ("noise", 37, 31) })
            {
                var p = new byte[w * h];
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        int k = shape switch
                        {
                            "rows" => y * values / h,
                            "cols" => x * values / w,
                            "diag" => (x + y) * values / (w + h),
                            _ => rnd.Next(values),
                        };
                        // spread the values over 0..255 so the scaled differences differ between the filters
                        p[y * w + x] = (byte)(values == 1 ? 0 : k * 255 / (values - 1));
                    }
                // every value present (the count must be exact): the first ones are written in the first row
                for (int k = 0; k < values && k < w * h; k++) p[k] = (byte)(values == 1 ? 0 : k * 255 / (values - 1));
                yield return ($"{shape}{values}_{w}x{h}", w, h, p);
            }
        }
        foreach (var (w, h) in new[] { (1, 1), (3, 3), (2, 5), (5, 2), (4, 4) })
        {
            var p = new byte[w * h];
            for (int k = 0; k < p.Length; k++) p[k] = (byte)rnd.Next(256);
            yield return ($"tiny_{w}x{h}", w, h, p);
        }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task WebPLosslessEncoderGpu_AlphaFastFilterMap_MatchesLibwebp()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        var failures = new List<string>();
        int cases = 0;
        var branches = new HashSet<string>();
        try
        {
            using var enc = new WebPLosslessEncoderGpu(acc);
            var planes = AlphaFastPlanes().ToList();
            foreach (var name in WebPAlphaPlaneNames)
            {
                var (w, h, plane, _) = WebPAlphaSource(name);
                planes.Add((name, w, h, plane));
            }
            foreach (var (name, w, h, plane) in planes)
            {
                using var buf = acc.Allocate1D<byte>(plane.Length);
                buf.View.CopyFromCPU(plane);
                foreach (int effort in new[] { 0, 3, 4, 6 })
                {
                    var expected = LibwebpFastAlphaFilterMap(plane, w, h, effort);
                    var got = await enc.AlphaFastFilterMapAsync(buf.View, w, h, effort);
                    cases++;
                    branches.Add(expected.Colors <= 16 ? "<=16 values" : expected.Colors <= 192 ? "17..192 values" : ">192 values");
                    branches.Add($"filter {expected.Filter}");
                    branches.Add(expected.TryNone ? "try None" : "no None trial");
                    if (got != expected)
                        failures.Add($"{name} effort {effort}: accelerator {got}, libwebp {expected}");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
        Console.WriteLine($"[report] {acc.AcceleratorType}: alpha fast filter map: {cases - failures.Count} of {cases} match libwebp; branches: {string.Join(", ", branches.OrderBy(b => b))}");
        if (failures.Count > 0) throw new Exception($"{failures.Count} of {cases} differ:\n" + string.Join("\n", failures.Take(20)));
        foreach (var b in new[] { "<=16 values", "17..192 values", ">192 values", "filter 0", "filter 1", "filter 2", "filter 3", "try None", "no None trial" })
            if (!branches.Contains(b)) throw new Exception($"no plane reached the branch '{b}': the planes do not cover the map");
    }
}
