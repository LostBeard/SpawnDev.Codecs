using System.IO.Compression;
using SpawnDev.Codecs.References.Images.WebP.Lossless;

namespace SpawnDev.Codecs.DemoConsole;

/// <summary>
/// `alph-ref-check [fixture dir|options|-] [name filter|-] [method filter|-] [repeat]`: runs the CPU reference port of libwebp's ALPH
/// encoder (Vp8lAlphaEncoderReference) on every fixture of SpawnDev.Codecs.Demo.Shared/TestData/WebPAlphLibwebp
/// (alpha_quality 100, fast filter, lossless; manifest.tsv: name, width, height, method, payload length, header byte;
/// plane = name.alpha8.gz, libwebp payload = name_m{method}.alph) or, with 'options', of TestData/WebPAlphOptionsLibwebp
/// (every alpha option; manifest.tsv: name, width, height, method, alpha_q, alpha_filter, alpha_method, payload length,
/// header byte; payload = name_m{M}_q{Q}_f{F}_c{C}.alph) and compares the payload with libwebp 1.6.0's own. Prints
/// identical / first differing byte per fixture, the counts per method and per option, and the total.
/// </summary>
public static class AlphRefCheck
{
    public static int Run(string[] args)
    {
        bool options = args.Length > 1 && args[1] == "options";
        string? dir = options ? FindFixtureDir("WebPAlphOptionsLibwebp")
                    : args.Length > 1 && args[1] != "-" ? args[1] : FindFixtureDir("WebPAlphLibwebp");
        string? nameFilter = args.Length > 2 && args[2] != "-" ? args[2] : null;
        int methodFilter = args.Length > 3 && args[3] != "-" ? int.Parse(args[3]) : -1;
        int repeat = args.Length > 4 ? int.Parse(args[4]) : 1; // > 1: the fastest (warm) of that many encodes
        if (dir == null || !Directory.Exists(dir))
        {
            Console.WriteLine("alph-ref-check: fixture folder not found");
            return 2;
        }
        var lines = File.ReadAllLines(Path.Combine(dir, "manifest.tsv"));
        int total = 0, identical = 0;
        var perMethodTotal = new int[7];
        var perMethodOk = new int[7];
        var perOptionTotal = new SortedDictionary<string, int>();
        var perOptionOk = new SortedDictionary<string, int>();
        var planes = new Dictionary<string, byte[]>();
        foreach (var line in lines)
        {
            if (line.Length == 0) continue;
            var f = line.Split('\t');
            string name = f[0];
            int width = int.Parse(f[1]);
            int height = int.Parse(f[2]);
            int method = int.Parse(f[3]);
            // the options manifest: alpha_q, alpha_filter, alpha_method; the base one is 100 / 1 (fast) / 1 (lossless)
            bool withOptions = f.Length >= 9;
            int alphaQ = withOptions ? int.Parse(f[4]) : 100;
            int alphaFilter = withOptions ? int.Parse(f[5]) : 1;
            int alphaMethod = withOptions ? int.Parse(f[6]) : 1;
            string payloadName = withOptions ? $"{name}_m{method}_q{alphaQ}_f{alphaFilter}_c{alphaMethod}" : $"{name}_m{method}";
            string[] optionKeys =
            {
                "alpha_filter " + (alphaFilter == 0 ? "none" : alphaFilter == 1 ? "fast" : "best"),
                "alpha_method " + alphaMethod,
                alphaQ < 100 ? "alpha_q < 100" : "alpha_q 100",
            };
            if (nameFilter != null && !name.Contains(nameFilter)) continue;
            if (methodFilter >= 0 && method != methodFilter) continue;
            if (!planes.TryGetValue(name, out var plane))
            {
                using var gz = new GZipStream(File.OpenRead(Path.Combine(dir, name + ".alpha8.gz")), CompressionMode.Decompress);
                using var ms = new MemoryStream();
                gz.CopyTo(ms);
                plane = ms.ToArray();
                planes[name] = plane;
            }
            byte[] expected = File.ReadAllBytes(Path.Combine(dir, payloadName + ".alph"));
            total++;
            perMethodTotal[method]++;
            foreach (var k in optionKeys) perOptionTotal[k] = perOptionTotal.GetValueOrDefault(k) + 1;
            string result;
            try
            {
                byte[] actual = Array.Empty<byte>();
                double bestMs = double.MaxValue;
                for (int r = 0; r < Math.Max(1, repeat); ++r)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    actual = Vp8lAlphaEncoderReference.EncodeAlph(plane, width, height, method, alphaQ, alphaFilter, alphaMethod);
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
                    foreach (var k in optionKeys) perOptionOk[k] = perOptionOk.GetValueOrDefault(k) + 1;
                    result = $"identical ({actual.Length} bytes, {bestMs:F1} ms)";
                }
                else
                {
                    string a = diff < actual.Length ? $"0x{actual[diff]:x2}" : "end";
                    string e = diff < expected.Length ? $"0x{expected[diff]:x2}" : "end";
                    result = $"DIFF at byte {diff}: ours {a} libwebp {e} (ours {actual.Length} bytes, libwebp {expected.Length}; " +
                             $"header ours 0x{actual[0]:x2} libwebp 0x{expected[0]:x2})";
                }
            }
            catch (Exception ex)
            {
                result = "EXCEPTION " + ex.GetType().Name + ": " + ex.Message + " " + ex.StackTrace?.Split('\n').FirstOrDefault()?.Trim();
            }
            Console.WriteLine($"{payloadName}: {result}");
        }
        for (int m = 0; m < 7; ++m)
        {
            if (perMethodTotal[m] > 0) Console.WriteLine($"method {m}: {perMethodOk[m]} of {perMethodTotal[m]}");
        }
        foreach (var kv in perOptionTotal) Console.WriteLine($"{kv.Key}: {perOptionOk.GetValueOrDefault(kv.Key)} of {kv.Value}");
        Console.WriteLine($"{identical} of {total} byte-identical");
        return identical == total ? 0 : 1;
    }

    private static string? FindFixtureDir(string folder)
    {
        var d = new DirectoryInfo(AppContext.BaseDirectory);
        while (d != null)
        {
            var candidate = Path.Combine(d.FullName, "SpawnDev.Codecs.Demo.Shared", "TestData", folder);
            if (Directory.Exists(candidate)) return candidate;
            d = d.Parent;
        }
        return null;
    }
}
