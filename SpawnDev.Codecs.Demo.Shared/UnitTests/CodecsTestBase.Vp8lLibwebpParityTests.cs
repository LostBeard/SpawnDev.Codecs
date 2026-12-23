// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The libwebp-exact VP8L encoder (Vp8lEncoderGpu: libwebp 1.6.0's VP8LEncodeStream / EncodeAlpha on the accelerator)
// against libwebp's own files: lossless stills (TestData/WebPLosslessLibwebp, cwebp -lossless with every method, exact,
// near_lossless and -z preset) and ALPH payloads (TestData/WebPAlphLibwebp at the default alpha options,
// TestData/WebPAlphOptionsLibwebp with every alpha_quality / alpha_filtering / alpha_compression class). The whole
// encode runs on the device (EncodeStillAsync / EncodeAlphAsync read back only the length). Each lane runs a
// deterministic sample (every 8th lossless still, every 6th option payload, the whole base ALPH set on a desktop GPU;
// sparser on WebGPU and the CPU family: Vp8lSampleStep). The DemoConsole gates (vp8l-gpu-check encode-fixtures /
// encode-alph) run every fixture.

using System.IO.Compression;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.Codecs.Images.WebP.Lossless;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string Vp8lLosslessPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.WebPLosslessLibwebp.";
    private const string Vp8lAlphPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.WebPAlphLibwebp.";
    private const string Vp8lAlphOptionsPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.WebPAlphOptionsLibwebp.";

    /// <summary>The VP8L encoder's kernels: serial streams (bit writers, LZ77 walks) and atomics (histograms).</summary>
    private static readonly AcceleratorRequirements Vp8lEncoderKernels = new() { RequiresScatterStores = true, RequiresAtomics = true };

    /// <summary>The CPU-family accelerators: group barriers emulated, the encoder's group kernels slow.</summary>
    private static bool Vp8lCpuFamily(Accelerator acc) =>
        acc.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity or AcceleratorType.Wasm;

    /// <summary>The browser accelerators: a flat 30 s per test, kernel compiles included, and paced launches.</summary>
    private static bool Vp8lBrowser(Accelerator acc) =>
        acc.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm;

    /// <summary>
    /// The sampling step over a fixture set: as given on a desktop GPU (CUDA, OpenCL: the full samples); 16x sparser on
    /// the CPU family and in a browser, a smoke sample of the same spread (2026-12-09 release sweep: a paced WebGPU encode
    /// is ~1 s a still and ~3 s an ALPH plane, over the browser's 30 s with a 4x sample). The console gates
    /// (vp8l-gpu-check encode-fixtures / encode-alph) run every fixture.
    /// </summary>
    private static int Vp8lSampleStep(Accelerator acc, int gpuStep) =>
        Vp8lCpuFamily(acc) || Vp8lBrowser(acc) ? 16 * gpuStep : gpuStep;

    /// <summary>
    /// The CPU family skips methods 5 and 6 (the heaviest searches, emulated barriers); a browser also skips pictures
    /// above 80x60 (the large ALPH planes take seconds each there). Both are covered by the desktop GPU lanes.
    /// </summary>
    private static bool Vp8lSkip(Accelerator acc, int method, int width, int height) =>
        (Vp8lCpuFamily(acc) && method > 4) || (Vp8lBrowser(acc) && width * height > 80 * 60);

    private static byte[] Vp8lGunzip(byte[] gz)
    {
        using var ms = new MemoryStream(gz);
        using var g = new GZipStream(ms, CompressionMode.Decompress);
        using var o = new MemoryStream();
        g.CopyTo(o);
        return o.ToArray();
    }

    private static string? Vp8lFirstDifference(byte[] got, byte[] expected)
    {
        int n = Math.Min(got.Length, expected.Length);
        for (int i = 0; i < n; i++)
            if (got[i] != expected[i]) return $"first difference at byte {i} (ours 0x{got[i]:x2}, libwebp 0x{expected[i]:x2}; {got.Length} vs {expected.Length} bytes)";
        return got.Length != expected.Length ? $"{got.Length} bytes vs libwebp's {expected.Length}" : null;
    }

    // in four parts: the 130 stills a GPU takes are 70 s on an RX 590, over the 30 s limit, and 26 s of that build the kernels: a test of its own, before them
    [TestMethod(Category = "NotOnWebGL")]
    public async Task Vp8lEncoderGpu_Kernels_Load()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, Vp8lEncoderKernels);
        try
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            using var enc = await Vp8lEncoderGpu.CreateAsync(acc);
            Console.WriteLine($"[report] {acc.AcceleratorType}: the lossless WebP encoder's kernels loaded in {sw.Elapsed.TotalMilliseconds:F0} ms");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_LosslessStills_Part1of4_MatchLibwebp() => Vp8lLosslessStillsAsync(0, 4);

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_LosslessStills_Part2of4_MatchLibwebp() => Vp8lLosslessStillsAsync(1, 4);

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_LosslessStills_Part3of4_MatchLibwebp() => Vp8lLosslessStillsAsync(2, 4);

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_LosslessStills_Part4of4_MatchLibwebp() => Vp8lLosslessStillsAsync(3, 4);

    /// <summary>
    /// The fixtures of a manifest this lane tests, every <paramref name="step"/>th without those <see cref="Vp8lSkip"/> leaves out, and of them
    /// <paramref name="part"/> of <paramref name="parts"/>: the dearest first, each to the part with the least so far. Method 6 tries every combination of the
    /// transforms; the parts' times on an RX 590 are nearly all its pictures'.
    /// </summary>
    private static List<string[]> Vp8lFixtures(Accelerator acc, string manifest, int step, int part, int parts, int widthAt, int methodAt)
    {
        long Cost(string[] f) => (4096 + long.Parse(f[widthAt]) * long.Parse(f[widthAt + 1])) * (f[methodAt] == "6" ? 40 : 1);
        var fixtures = System.Text.Encoding.UTF8.GetString(ReadEmbedded(manifest)).Split('\n', StringSplitOptions.RemoveEmptyEntries)
            .Where((_, row) => row % step == 0).Select(line => line.TrimEnd('\r').Split('\t'))
            .Where(f => !Vp8lSkip(acc, int.Parse(f[methodAt]), int.Parse(f[widthAt]), int.Parse(f[widthAt + 1])));
        var sums = new long[parts];
        var mine = new List<string[]>();
        foreach (var f in fixtures.OrderByDescending(Cost))
        {
            int least = System.Array.IndexOf(sums, sums.Min());
            sums[least] += Cost(f);
            if (least == part) mine.Add(f);
        }
        return mine;
    }

    private async Task Vp8lLosslessStillsAsync(int part, int parts)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, Vp8lEncoderKernels);
        try
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            double firstMs = -1;
            using var enc = await Vp8lEncoderGpu.CreateAsync(acc);
            var sources = new Dictionary<string, byte[]>();
            var failures = new List<string>();
            int tested = 0;
            // a browser: half the smoke sample again (these tests pay the encoder's cold kernel compiles, 17-21 s in Chrome)
            int stillsStep = Vp8lSampleStep(acc, 8) * (Vp8lBrowser(acc) ? 2 : 1);
            foreach (var f in Vp8lFixtures(acc, Vp8lLosslessPrefix + "manifest.tsv", stillsStep, part, parts, 2, 5))
            {
                string name = f[0], source = f[1];
                int width = int.Parse(f[2]), height = int.Parse(f[3]);
                float quality = float.Parse(f[4], System.Globalization.CultureInfo.InvariantCulture);
                int method = int.Parse(f[5]);
                bool exact = f[6] == "1";
                int nearLossless = int.Parse(f[7]);
                if (!sources.TryGetValue(source, out var rgba))
                    sources[source] = rgba = Vp8lGunzip(ReadEmbedded(Vp8lLosslessPrefix + source + ".rgba.gz"));
                byte[] expected = ReadEmbedded(Vp8lLosslessPrefix + name + ".webp");
                using var dRgba = acc.Allocate1D(rgba.AsSpan(0, 4 * width * height).ToArray());
                using var dOut = acc.Allocate1D<byte>(8 * width * height + 4096);
                int len = await enc.EncodeStillAsync(dRgba.View, width, height, quality, method, nearLossless, exact, dOut.View);
                var all = await dOut.CopyToHostAsync();
                string? diff = Vp8lFirstDifference(all.AsSpan(0, len).ToArray(), expected);
                if (diff != null) failures.Add($"{name}: {diff}");
                tested++;
                if (firstMs < 0) firstMs = sw.Elapsed.TotalMilliseconds;
            }
            if (tested == 0) throw new Exception("the sample selected no fixture on this lane");
            if (failures.Count > 0)
                throw new Exception($"{failures.Count} of {tested} lossless stills differ from libwebp 1.6.0: " + string.Join("; ", failures));
            Console.WriteLine($"[report] {acc.AcceleratorType}: {tested} lossless stills byte-identical with libwebp 1.6.0 (first item incl. kernel loads {firstMs:F0} ms, all {sw.Elapsed.TotalMilliseconds:F0} ms)");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_LaunchScale_Exact_GivesTheSameFile() => Vp8lLaunchScaleAsync(75f, 4, true);

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_LaunchScale_NotExact_GivesTheSameFile() => Vp8lLaunchScaleAsync(100f, 3, false);

    /// <summary>
    /// A picture larger than the fixtures, whose passes take many launches: the file is the same whether a launch does the default's work or a sixteenth of it
    /// (every pass that goes on from the launch before), with the serial residual rows (<paramref name="exact"/>) and without.
    /// </summary>
    private async Task Vp8lLaunchScaleAsync(float quality, int method, bool exact)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, Vp8lEncoderKernels);
        int scale = Vp8lEncoderGpu.LaunchScale;
        try
        {
            // the photo fixture side by side, each copy brighter or darker and with some noise: matches of every length
            const int pw = 96, ph = 64;
            byte[] photo = Vp8lGunzip(ReadEmbedded(Vp8lLosslessPrefix + "photo_96x64.rgba.gz"));
            bool small = Vp8lCpuFamily(acc) || Vp8lBrowser(acc);
            int width = small ? 64 : 384, height = small ? 32 : 256;
            var rgba = new byte[4 * width * height];
            var random = new Random(3);
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                    for (int c = 0; c < 4; c++)
                    {
                        int v = photo[4 * (y % ph * pw + x % pw) + c];
                        if (c < 3) v += 3 * (x / pw) - 5 * (y / ph) + (random.Next(16) == 0 ? 1 : 0);
                        rgba[4 * (y * width + x) + c] = (byte)Math.Clamp(v, 0, 255);
                    }
            using var enc = await Vp8lEncoderGpu.CreateAsync(acc);
            using var dRgba = acc.Allocate1D(rgba);
            using var dOut = acc.Allocate1D<byte>(8 * width * height + 4096);
            byte[]? first = null;
            long firstOps = 0;
            foreach (int s in new[] { scale, Math.Max(1, scale / 16) })
            {
                Vp8lEncoderGpu.LaunchScale = s;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                int len = await enc.EncodeStillAsync(dRgba.View, width, height, quality, method, 100, exact, dOut.View);
                byte[] file = (await dOut.CopyToHostAsync()).AsSpan(0, len).ToArray();
                Console.WriteLine($"[report] {acc.AcceleratorType}: lossless WebP {width}x{height} q{quality} m{method}, launch scale {s}: {len} bytes, {Vp8lEncoderGpu.LastReplayOps} operations, {sw.Elapsed.TotalMilliseconds:F0} ms");
                if (first == null) { first = file; firstOps = Vp8lEncoderGpu.LastReplayOps; }
                else if (Vp8lFirstDifference(file, first) is { } diff) throw new Exception($"q{quality} m{method}: launch scale {s} gives another file: {diff}");
                else if (Vp8lEncoderGpu.LastReplayOps <= firstOps) throw new Exception($"the picture is too small to test launch scales: {firstOps} operations, {Vp8lEncoderGpu.LastReplayOps} at scale {s}");
            }
        }
        finally
        {
            Vp8lEncoderGpu.LaunchScale = scale;
            ReleaseAccelerator(ctx, acc);
        }
    }

    /// <summary>The chunk (fourcc, payload offset, payload length) list of a RIFF/WEBP file.</summary>
    private static List<(string Fourcc, int Offset, int Length)> Vp8lChunks(byte[] file)
    {
        var chunks = new List<(string, int, int)>();
        for (int p = 12; p + 8 <= file.Length;)
        {
            int len = BitConverter.ToInt32(file, p + 4);
            chunks.Add((System.Text.Encoding.ASCII.GetString(file, p, 4), p + 8, len));
            p += 8 + len + (len & 1);
        }
        return chunks;
    }

    /// <summary>
    /// The public path: WebPLosslessEncoderGpu with WebPEncodeOptions.Method (and NearLossless / Exact / fractional Quality)
    /// encodes with the libwebp-exact encoder: the file equals cwebp's. With EXIF the file is VP8X-extended (alpha and EXIF
    /// flags, canvas size) and its VP8L chunk equals cwebp's.
    /// </summary>
    [TestMethod(Category = "NotOnWebGL")]
    public async Task WebPLosslessEncoderGpu_MethodOption_MatchesLibwebp()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, Vp8lEncoderKernels);
        try
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            double firstMs = -1;
            using var enc = new WebPLosslessEncoderGpu(acc);
            var manifest = System.Text.Encoding.UTF8.GetString(ReadEmbedded(Vp8lLosslessPrefix + "manifest.tsv"))
                .Split('\n', StringSplitOptions.RemoveEmptyEntries);
            var sources = new Dictionary<string, byte[]>();
            var failures = new List<string>();
            int tested = 0;
            byte[] exif = { (byte)'I', (byte)'I', 42, 0, 8, 0, 0, 0, 0, 0, 0 };
            for (int row = 5; row < manifest.Length; row += Vp8lSampleStep(acc, 32))
            {
                var f = manifest[row].TrimEnd('\r').Split('\t');
                string name = f[0], source = f[1];
                int width = int.Parse(f[2]), height = int.Parse(f[3]);
                if (Vp8lSkip(acc, int.Parse(f[5]), width, height)) continue;
                var options = new WebPEncodeOptions
                {
                    Quality = float.Parse(f[4], System.Globalization.CultureInfo.InvariantCulture),
                    Method = int.Parse(f[5]),
                    Exact = f[6] == "1",
                    NearLossless = int.Parse(f[7]),
                };
                if (!sources.TryGetValue(source, out var rgba))
                    sources[source] = rgba = Vp8lGunzip(ReadEmbedded(Vp8lLosslessPrefix + source + ".rgba.gz"));
                byte[] expected = ReadEmbedded(Vp8lLosslessPrefix + name + ".webp");
                var pixels = rgba.AsMemory(0, 4 * width * height);
                byte[] file = await enc.EncodeAsync(pixels, width, height, options);
                string? diff = Vp8lFirstDifference(file, expected);
                if (diff != null) failures.Add($"{name}: {diff}");
                // the same with EXIF: an extended file around the same VP8L chunk
                options.Exif = exif;
                byte[] ext = await enc.EncodeAsync(pixels, width, height, options);
                var chunks = Vp8lChunks(ext);
                var want = Vp8lChunks(expected).Single(c => c.Fourcc == "VP8L");
                string kinds = string.Join(",", chunks.Select(c => c.Fourcc));
                if (kinds != "VP8X,VP8L,EXIF") failures.Add($"{name} +EXIF: chunks {kinds}");
                else
                {
                    var vp8l = chunks[1];
                    bool alpha = (expected[want.Offset + 4] & 0x10) != 0;   // alpha_is_used: bit 28 of the header after the signature
                    int flags = ext[chunks[0].Offset];
                    int canvasW = 1 + (ext[chunks[0].Offset + 4] | ext[chunks[0].Offset + 5] << 8 | ext[chunks[0].Offset + 6] << 16);
                    int canvasH = 1 + (ext[chunks[0].Offset + 7] | ext[chunks[0].Offset + 8] << 8 | ext[chunks[0].Offset + 9] << 16);
                    if (flags != (0x08 | (alpha ? 0x10 : 0)) || canvasW != width || canvasH != height)
                        failures.Add($"{name} +EXIF: VP8X flags 0x{flags:x2} canvas {canvasW}x{canvasH}");
                    string? d = Vp8lFirstDifference(ext.AsSpan(vp8l.Offset, vp8l.Length).ToArray(),
                        expected.AsSpan(want.Offset, want.Length).ToArray());
                    if (d != null) failures.Add($"{name} +EXIF VP8L chunk: {d}");
                    if (!ext.AsSpan(chunks[2].Offset, chunks[2].Length).SequenceEqual(exif)) failures.Add($"{name} +EXIF: EXIF payload differs");
                }
                tested++;
                if (firstMs < 0) firstMs = sw.Elapsed.TotalMilliseconds;
            }
            if (tested == 0) throw new Exception("the sample selected no fixture on this lane");
            if (failures.Count > 0)
                throw new Exception($"{failures.Count} failures over {tested} fixtures: " + string.Join("; ", failures));
            Console.WriteLine($"[report] {acc.AcceleratorType}: {tested} files (and their EXIF-extended forms) byte-identical with cwebp's through WebPEncodeOptions.Method (first item incl. kernel loads {firstMs:F0} ms, all {sw.Elapsed.TotalMilliseconds:F0} ms)");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// The public ALPH path: WebPLosslessEncoderGpu.EncodeAlphaAsync with WebPAlphaEncodeOptions.Method / AlphaQuality (Filter
    /// None / Fast / Auto = alpha_filtering 0 / 1 / 2, Compress = alpha_compression) gives libwebp's payload.
    /// </summary>
    [TestMethod(Category = "NotOnWebGL")]
    public async Task WebPLosslessEncoderGpu_AlphaMethodOption_MatchesLibwebp()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, Vp8lEncoderKernels);
        try
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            double firstMs = -1;
            using var enc = new WebPLosslessEncoderGpu(acc);
            var failures = new List<string>();
            int tested = 0;
            foreach (var (prefix, options, start, step) in new[] { (Vp8lAlphPrefix, false, 1, 4), (Vp8lAlphOptionsPrefix, true, 3, 24) })
            {
                var manifest = System.Text.Encoding.UTF8.GetString(ReadEmbedded(prefix + "manifest.tsv"))
                    .Split('\n', StringSplitOptions.RemoveEmptyEntries);
                for (int row = start; row < manifest.Length; row += Vp8lSampleStep(acc, step))
                {
                    var f = manifest[row].TrimEnd('\r').Split('\t');
                    string name = f[0];
                    int width = int.Parse(f[1]), height = int.Parse(f[2]), method = int.Parse(f[3]);
                    if (Vp8lSkip(acc, method, width, height)) continue;
                    int alphaQ = options ? int.Parse(f[4]) : 100, alphaFilter = options ? int.Parse(f[5]) : 1, alphaMethod = options ? int.Parse(f[6]) : 1;
                    byte[] plane = Vp8lGunzip(ReadEmbedded(prefix + name + ".alpha8.gz"));
                    string payloadName = options ? $"{name}_m{method}_q{alphaQ}_f{alphaFilter}_c{alphaMethod}" : $"{name}_m{method}";
                    byte[] expected = ReadEmbedded(prefix + payloadName + ".alph");
                    var o = new WebPAlphaEncodeOptions
                    {
                        Method = method,
                        AlphaQuality = alphaQ,
                        Filter = alphaFilter == 0 ? WebPAlphaFilter.None : alphaFilter == 1 ? WebPAlphaFilter.Fast : WebPAlphaFilter.Auto,
                        Compress = alphaMethod == 1,
                    };
                    using var dPlane = acc.Allocate1D(plane.AsSpan(0, width * height).ToArray());
                    using var dOut = acc.Allocate1D<byte>(WebPLosslessEncoderGpu.GetMaxAlphaEncodedSize(width, height));
                    int len = await enc.EncodeAlphaAsync(dPlane.View, width, height, dOut.View, o);
                    var all = await dOut.CopyToHostAsync();
                    string? diff = Vp8lFirstDifference(all.AsSpan(0, len).ToArray(), expected);
                    if (diff != null) failures.Add($"{payloadName}: {diff}");
                    tested++;
                if (firstMs < 0) firstMs = sw.Elapsed.TotalMilliseconds;
                }
            }
            if (tested == 0) throw new Exception("the sample selected no fixture on this lane");
            if (failures.Count > 0)
                throw new Exception($"{failures.Count} of {tested} ALPH payloads differ from libwebp 1.6.0: " + string.Join("; ", failures));
            Console.WriteLine($"[report] {acc.AcceleratorType}: {tested} ALPH payloads byte-identical with libwebp 1.6.0 through WebPAlphaEncodeOptions.Method (first item incl. kernel loads {firstMs:F0} ms, all {sw.Elapsed.TotalMilliseconds:F0} ms)");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    // One test did all of it and took 32 s of the 30 s limit on an RTX 2060 (the 1.1.20 sweep): the stills (105 payloads) and the
    // payloads with alpha quality / filter / method options (152), in parts; kernel builds come on top when one runs alone. The first half of the
    // stills took 46 s on an RX 590: they are in four.
    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_AlphPayloads_StillsPart1of4_MatchLibwebp() => Vp8lAlphPayloadsAsync(Vp8lAlphPrefix, false, 1, 0, 4);

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_AlphPayloads_StillsPart2of4_MatchLibwebp() => Vp8lAlphPayloadsAsync(Vp8lAlphPrefix, false, 1, 1, 4);

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_AlphPayloads_StillsPart3of4_MatchLibwebp() => Vp8lAlphPayloadsAsync(Vp8lAlphPrefix, false, 1, 2, 4);

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_AlphPayloads_StillsPart4of4_MatchLibwebp() => Vp8lAlphPayloadsAsync(Vp8lAlphPrefix, false, 1, 3, 4);

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_AlphPayloads_OptionsPart1of2_MatchLibwebp() => Vp8lAlphPayloadsAsync(Vp8lAlphOptionsPrefix, true, 6, 0, 2);

    [TestMethod(Category = "NotOnWebGL")]
    public Task Vp8lEncoderGpu_AlphPayloads_OptionsPart2of2_MatchLibwebp() => Vp8lAlphPayloadsAsync(Vp8lAlphOptionsPrefix, true, 6, 1, 2);

    /// <summary>The sampled payloads (every <paramref name="gpuStep"/>th on a GPU) whose number in the sample is <paramref name="part"/> modulo <paramref name="parts"/>.</summary>
    private async Task Vp8lAlphPayloadsAsync(string prefix, bool options, int gpuStep, int part, int parts)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, Vp8lEncoderKernels);
        try
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            double firstMs = -1;
            using var enc = await Vp8lEncoderGpu.CreateAsync(acc);
            var failures = new List<string>();
            int tested = 0;
            var planes = new Dictionary<string, byte[]>();
            foreach (var f in Vp8lFixtures(acc, prefix + "manifest.tsv", Vp8lSampleStep(acc, gpuStep), part, parts, 1, 3))
            {
                string name = f[0];
                int width = int.Parse(f[1]), height = int.Parse(f[2]), method = int.Parse(f[3]);
                int alphaQ = options ? int.Parse(f[4]) : 100, alphaFilter = options ? int.Parse(f[5]) : 1, alphaMethod = options ? int.Parse(f[6]) : 1;
                string key = prefix + name;
                if (!planes.TryGetValue(key, out var plane)) planes[key] = plane = Vp8lGunzip(ReadEmbedded(prefix + name + ".alpha8.gz"));
                string payloadName = options ? $"{name}_m{method}_q{alphaQ}_f{alphaFilter}_c{alphaMethod}" : $"{name}_m{method}";
                byte[] expected = ReadEmbedded(prefix + payloadName + ".alph");
                using var dPlane = acc.Allocate1D(plane.AsSpan(0, width * height).ToArray());
                using var dOut = acc.Allocate1D<byte>(width * height + 64);
                int len = await enc.EncodeAlphAsync(dPlane.View, width, height, method, alphaQ, alphaFilter, alphaMethod, dOut.View);
                var all = await dOut.CopyToHostAsync();
                string? diff = Vp8lFirstDifference(all.AsSpan(0, len).ToArray(), expected);
                if (diff != null) failures.Add($"{payloadName}: {diff}");
                tested++;
                if (firstMs < 0) firstMs = sw.Elapsed.TotalMilliseconds;
            }
            if (tested == 0) throw new Exception("the sample selected no fixture on this lane");
            if (failures.Count > 0)
                throw new Exception($"{failures.Count} of {tested} ALPH payloads differ from libwebp 1.6.0: " + string.Join("; ", failures));
            Console.WriteLine($"[report] {acc.AcceleratorType}: {tested} ALPH payloads byte-identical with libwebp 1.6.0 (first item incl. kernel loads {firstMs:F0} ms, all {sw.Elapsed.TotalMilliseconds:F0} ms)");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
