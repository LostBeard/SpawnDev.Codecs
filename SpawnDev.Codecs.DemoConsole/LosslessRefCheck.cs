using System.IO.Compression;
using SpawnDev.Codecs.References.Images.WebP.Lossless;

namespace SpawnDev.Codecs.DemoConsole;

/// <summary>
/// `lossless-ref-check [fixture dir|-] [name filter|-] [method|-] [repeat]`: runs the CPU reference port of libwebp's
/// lossless still encoder (WebPLosslessEncoderReference) on every fixture of
/// SpawnDev.Codecs.Demo.Shared/TestData/WebPLosslessLibwebp and compares the whole .webp file with libwebp 1.6.0's (cwebp)
/// (manifest.tsv: name, source, width, height, quality, method, exact, near_lossless, z (-1 = none), size; source pixels =
/// source.rgba.gz). Prints identical / first differing byte per fixture, the counts per method and per option class, and
/// the total. 'repeat' > 1 encodes each fixture that many times and reports the fastest (warm) time.
/// </summary>
public static class LosslessRefCheck
{
    public static int Run(string[] args)
    {
        string? dir = args.Length > 1 && args[1] != "-" ? args[1] : FindFixtureDir();
        string? nameFilter = args.Length > 2 && args[2] != "-" ? args[2] : null;
        int methodFilter = args.Length > 3 && args[3] != "-" ? int.Parse(args[3]) : -1;
        int repeat = args.Length > 4 ? int.Parse(args[4]) : 1;
        if (dir == null || !Directory.Exists(dir))
        {
            Console.WriteLine("lossless-ref-check: fixture folder TestData/WebPLosslessLibwebp not found");
            return 2;
        }
        var lines = File.ReadAllLines(Path.Combine(dir, "manifest.tsv"));
        int total = 0, identical = 0;
        var perMethodTotal = new int[7];
        var perMethodOk = new int[7];
        var perClassTotal = new SortedDictionary<string, int>();
        var perClassOk = new SortedDictionary<string, int>();
        var sources = new Dictionary<string, byte[]>();
        var swAll = System.Diagnostics.Stopwatch.StartNew();
        foreach (var line in lines)
        {
            if (line.Length == 0) continue;
            var f = line.Split('\t');
            string name = f[0];
            string source = f[1];
            int width = int.Parse(f[2]);
            int height = int.Parse(f[3]);
            float quality = float.Parse(f[4], System.Globalization.CultureInfo.InvariantCulture);
            int method = int.Parse(f[5]);
            bool exact = f[6] == "1";
            int nearLossless = int.Parse(f[7]);
            int z = int.Parse(f[8]);
            if (nameFilter != null && !name.Contains(nameFilter)) continue;
            if (methodFilter >= 0 && method != methodFilter) continue;
            if (!sources.TryGetValue(source, out var rgba))
            {
                using var gz = new GZipStream(File.OpenRead(Path.Combine(dir, source + ".rgba.gz")), CompressionMode.Decompress);
                using var ms = new MemoryStream();
                gz.CopyTo(ms);
                rgba = ms.ToArray();
                sources[source] = rgba;
            }
            string cls = z >= 0 ? "z presets" : nearLossless < 100 ? (exact ? "near_lossless + exact" : "near_lossless")
                       : exact ? "exact" : "lossless";
            byte[] expected = File.ReadAllBytes(Path.Combine(dir, name + ".webp"));
            total++;
            perMethodTotal[method]++;
            perClassTotal[cls] = perClassTotal.GetValueOrDefault(cls) + 1;
            string result;
            try
            {
                if (z >= 0)
                {
                    // cwebp -z: WebPConfigLosslessPreset decides method and quality.
                    var preset = WebPLosslessEncoderReference.LosslessPreset(z);
                    if (preset.Method != method || preset.Quality != quality)
                        throw new InvalidOperationException($"preset {z} is m{preset.Method} q{preset.Quality}, manifest m{method} q{quality}");
                }
                byte[] actual = Array.Empty<byte>();
                double bestMs = double.MaxValue;
                for (int r = 0; r < Math.Max(1, repeat); ++r)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    actual = WebPLosslessEncoderReference.Encode(rgba, width, height, quality, method, exact, nearLossless);
                    sw.Stop();
                    bestMs = Math.Min(bestMs, sw.Elapsed.TotalMilliseconds);
                }
                int diff = -1;
                int n = Math.Min(actual.Length, expected.Length);
                for (int i = 0; i < n; ++i)
                {
                    if (actual[i] != expected[i]) { diff = i; break; }
                }
                if (diff < 0 && actual.Length != expected.Length) diff = n;
                if (diff < 0)
                {
                    identical++;
                    perMethodOk[method]++;
                    perClassOk[cls] = perClassOk.GetValueOrDefault(cls) + 1;
                    result = $"identical ({actual.Length} bytes, {bestMs:F1} ms)";
                }
                else
                {
                    string a = diff < actual.Length ? $"0x{actual[diff]:x2}" : "end";
                    string e = diff < expected.Length ? $"0x{expected[diff]:x2}" : "end";
                    result = $"DIFF at byte {diff}: ours {a} libwebp {e} (ours {actual.Length} bytes, libwebp {expected.Length})";
                }
            }
            catch (Exception ex)
            {
                result = "EXCEPTION " + ex.GetType().Name + ": " + ex.Message + " " + ex.StackTrace?.Split('\n').FirstOrDefault()?.Trim();
            }
            Console.WriteLine($"{name}: {result}");
        }
        for (int m = 0; m < 7; ++m)
        {
            if (perMethodTotal[m] > 0) Console.WriteLine($"method {m}: {perMethodOk[m]} of {perMethodTotal[m]}");
        }
        foreach (var kv in perClassTotal) Console.WriteLine($"{kv.Key}: {perClassOk.GetValueOrDefault(kv.Key)} of {kv.Value}");
        Console.WriteLine($"{identical} of {total} byte-identical ({swAll.Elapsed.TotalSeconds:F1} s)");
        return identical == total ? 0 : 1;
    }

    private static string? FindFixtureDir()
    {
        var d = new DirectoryInfo(AppContext.BaseDirectory);
        while (d != null)
        {
            var candidate = Path.Combine(d.FullName, "SpawnDev.Codecs.Demo.Shared", "TestData", "WebPLosslessLibwebp");
            if (Directory.Exists(candidate)) return candidate;
            d = d.Parent;
        }
        return null;
    }
}
