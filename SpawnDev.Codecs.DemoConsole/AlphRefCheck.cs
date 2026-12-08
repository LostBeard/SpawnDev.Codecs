using System.IO.Compression;
using SpawnDev.Codecs.References.Images.WebP.Lossless;

namespace SpawnDev.Codecs.DemoConsole;

/// <summary>
/// `alph-ref-check [fixture dir] [name filter] [method filter]`: runs the CPU reference port of libwebp's ALPH encoder
/// (Vp8lAlphaEncoderReference) on every fixture of SpawnDev.Codecs.Demo.Shared/TestData/WebPAlphLibwebp and compares the
/// payload with libwebp 1.6.0's own (manifest.tsv: name, width, height, method, payload length, header byte; plane =
/// name.alpha8.gz, libwebp payload = name_m{method}.alph). Prints identical / first differing byte per fixture and the total.
/// </summary>
public static class AlphRefCheck
{
    public static int Run(string[] args)
    {
        string? dir = args.Length > 1 && args[1] != "-" ? args[1] : FindFixtureDir();
        string? nameFilter = args.Length > 2 && args[2] != "-" ? args[2] : null;
        int methodFilter = args.Length > 3 ? int.Parse(args[3]) : -1;
        if (dir == null || !Directory.Exists(dir))
        {
            Console.WriteLine("alph-ref-check: fixture folder TestData/WebPAlphLibwebp not found");
            return 2;
        }
        var lines = File.ReadAllLines(Path.Combine(dir, "manifest.tsv"));
        int total = 0, identical = 0;
        var perMethodTotal = new int[7];
        var perMethodOk = new int[7];
        var planes = new Dictionary<string, byte[]>();
        foreach (var line in lines)
        {
            if (line.Length == 0) continue;
            var f = line.Split('\t');
            string name = f[0];
            int width = int.Parse(f[1]);
            int height = int.Parse(f[2]);
            int method = int.Parse(f[3]);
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
            byte[] expected = File.ReadAllBytes(Path.Combine(dir, $"{name}_m{method}.alph"));
            total++;
            perMethodTotal[method]++;
            string result;
            try
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                byte[] actual = Vp8lAlphaEncoderReference.EncodeAlph(plane, width, height, method);
                sw.Stop();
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
                    result = $"identical ({actual.Length} bytes, {sw.Elapsed.TotalMilliseconds:F1} ms)";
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
            Console.WriteLine($"{name} m{method}: {result}");
        }
        for (int m = 0; m < 7; ++m)
        {
            if (perMethodTotal[m] > 0) Console.WriteLine($"method {m}: {perMethodOk[m]} of {perMethodTotal[m]}");
        }
        Console.WriteLine($"{identical} of {total} byte-identical");
        return identical == total ? 0 : 1;
    }

    private static string? FindFixtureDir()
    {
        var d = new DirectoryInfo(AppContext.BaseDirectory);
        while (d != null)
        {
            var candidate = Path.Combine(d.FullName, "SpawnDev.Codecs.Demo.Shared", "TestData", "WebPAlphLibwebp");
            if (Directory.Exists(candidate)) return candidate;
            d = d.Parent;
        }
        return null;
    }
}
