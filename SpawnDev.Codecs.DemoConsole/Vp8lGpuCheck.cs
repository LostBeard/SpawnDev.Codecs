using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Cuda;
using WebPLosslessEncoderGpu = SpawnDev.Codecs.Images.WebP.WebPLosslessEncoderGpu;
using WebPEncodeOptions = SpawnDev.Codecs.Images.WebP.WebPEncodeOptions;
using WebPAlphaEncodeOptions = SpawnDev.Codecs.Images.WebP.WebPAlphaEncodeOptions;
using WebPAlphaFilter = SpawnDev.Codecs.Images.WebP.WebPAlphaFilter;
using SpawnDev.Codecs.Images.WebP.Lossless;
using SpawnDev.Codecs.References.Images.WebP.Lossless;

namespace SpawnDev.Codecs.DemoConsole;

/// <summary>
/// `vp8l-gpu-check &lt;stage&gt; [cpu|cuda]`: the accelerator stages of the libwebp-faithful VP8L encoder against the CPU
/// reference port (SpawnDev.Codecs.References/Images/WebP/Lossless), stage by stage. The CPU accelerator (default) runs the
/// kernels on the CPU: no GPU needed. Stages: huffman, store, backrefs, crlog [expectation file].
/// </summary>
public static class Vp8lGpuCheck
{
    public static int Run(string[] args)
    {
        string stage = args.Length > 1 ? args[1] : "huffman";
        string accName = args.Length > 2 ? args[2] : "cpu";
        using var ctx = accName == "cuda" ? Context.Create(b => b.Cuda()) : Context.Create(b => b.CPU());
        using Accelerator acc = accName == "cuda" ? ctx.CreateCudaAccelerator(0) : ctx.CreateCPUAccelerator(0);
        Console.WriteLine($"vp8l-gpu-check {stage} on {acc.AcceleratorType} ({acc.Name})");
        Vp8lEncoderGpu.Timing = Environment.GetEnvironmentVariable("VP8L_TIMING") == "1";
        if (int.TryParse(Environment.GetEnvironmentVariable("VP8L_GROUP"), out int vg)) Vp8lEncoderGpu.GroupThreadsOverride = vg;
        if (int.TryParse(Environment.GetEnvironmentVariable("VP8L_LAUNCH_SCALE"), out int ls) && ls > 0) Vp8lEncoderGpu.LaunchScale = ls;
        return stage switch
        {
            "huffman" => Huffman(acc),
            "store" => Store(acc),
            "backrefs" => Backrefs(acc),
            "entropy" => Entropy(acc),
            "cache" => Cache(acc),
            "trace" => Trace(acc),
            "box" => Box(acc),
            "cluster" => Cluster(acc),
            "palette" => Palette(acc),
            "analyze" => Analyze(acc),
            "predictor" => Predictor(acc),
            "crosscolor" => CrossColor(acc),
            "nearlossless" => NearLosslessPre(acc),
            "alpha" => AlphaPre(acc),
            "tables" => Tables(),
            "intlog" => IntLog(acc, args.Length > 3 ? uint.Parse(args[3]) : 1u << 29),
            "api" => Api(acc),
            "encode-alph" => EncodeAlphFixtures(acc, args.Length > 3 && args[3] == "options", args.Length > 4 && args[4] != "-" ? args[4] : null),
            "encode-fixtures" => EncodeFixtures(acc, args.Length > 3 && args[3] != "-" ? args[3] : null, args.Length > 4 && args[4] != "-" ? int.Parse(args[4]) : -1),
            "encode" => Encode(acc, args.Length > 3 && args[3] != "-" ? args[3] : null, args.Length > 4 && args[4] != "-" ? args[4] : null),
            "crlog" => CrLog(acc, args.Length > 3 ? args[3] : null),
            "crlog-impact" => CrLogImpact(args.Length > 3 ? uint.Parse(args[3]) : 1u << 24),
            "crlog-exceptions" => CrLogExceptions(args.Length > 3 ? uint.Parse(args[3]) : 1u << 29, args.Length > 4 ? args[4] : "crlog_exceptions.txt"),
            _ => throw new ArgumentException($"unknown stage {stage}"),
        };
    }

    /// <summary>Histograms that reach every branch: sparse, dense, flat runs (the RLE smoothing), skewed (the depth limit).</summary>
    private static List<uint[]> HuffmanCases()
    {
        var rnd = new Random(1208);
        var cases = new List<uint[]>();
        foreach (int n in new[] { 40, 256, 280, 280 + 16, 280 + 1024 })
        {
            cases.Add(new uint[n]);                                         // all zero
            var one = new uint[n]; one[rnd.Next(n)] = 7; cases.Add(one);    // one symbol
            var two = new uint[n]; two[1] = 3; two[n - 1] = 1000; cases.Add(two);
            for (int k = 0; k < 4; k++)
            {
                var h = new uint[n];
                for (int i = 0; i < n; i++) h[i] = rnd.Next(3) == 0 ? 0u : (uint)rnd.Next(1, 1 << rnd.Next(1, 16));
                cases.Add(h);
            }
            var flat = new uint[n];                                         // runs of equal / near-equal counts
            for (int i = 0; i < n; i++) flat[i] = (uint)(i / 9 % 3 == 0 ? 0 : 50 + (i / 9) % 4);
            cases.Add(flat);
            var fib = new uint[n];                                          // exponential counts: depths beyond 15
            uint a = 1, b = 1;
            for (int i = 0; i < Math.Min(n, 40); i++) { fib[i] = a; uint c = a + b; a = b; b = Math.Min(c, 1u << 30); }
            cases.Add(fib);
            var skew = new uint[n];
            for (int i = 0; i < n; i++) skew[i] = (uint)(1 << Math.Min(i % 31, 30));
            cases.Add(skew);
        }
        return cases;
    }

    private static int Huffman(Accelerator acc)
    {
        var cases = HuffmanCases();
        int trees = cases.Count;
        var desc = new int[trees * Vp8lHuffmanGpu.DescInts];
        int histInts = 0, scratchInts = 0;
        for (int t = 0; t < trees; t++)
        {
            int n = cases[t].Length;
            desc[t * Vp8lHuffmanGpu.DescInts + Vp8lHuffmanGpu.DHist] = histInts;
            desc[t * Vp8lHuffmanGpu.DescInts + Vp8lHuffmanGpu.DNum] = n;
            desc[t * Vp8lHuffmanGpu.DescInts + Vp8lHuffmanGpu.DOut] = histInts;
            desc[t * Vp8lHuffmanGpu.DescInts + Vp8lHuffmanGpu.DScratch] = scratchInts;
            histInts += n;
            scratchInts += Vp8lHuffmanGpu.ScratchInts(n);
        }
        var hist = new int[histInts];
        for (int t = 0; t < trees; t++)
            for (int i = 0; i < cases[t].Length; i++) hist[desc[t * Vp8lHuffmanGpu.DescInts] + i] = (int)cases[t][i];

        using var dDesc = acc.Allocate1D(desc);
        using var dHist = acc.Allocate1D(hist);
        using var dLen = acc.Allocate1D<int>(histInts);
        using var dCode = acc.Allocate1D<int>(histInts);
        using var dScratch = acc.Allocate1D<int>(Math.Max(1, scratchInts));
        var kernel = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(
            Vp8lHuffmanGpu.CreateHuffmanTreeKernel);
        using var dTrees = acc.Allocate1D(new[] { trees });
        kernel(trees, dDesc.View, dHist.View, dLen.View, dCode.View, dScratch.View, dTrees.View, 0, Vp8lHuffmanGpu.MaxAllowedCodeLength);
        acc.Synchronize();
        var gotHist = dHist.GetAsArray1D();
        var gotLen = dLen.GetAsArray1D();
        var gotCode = dCode.GetAsArray1D();

        int ok = 0;
        for (int t = 0; t < trees; t++)
        {
            int n = cases[t].Length, o = desc[t * Vp8lHuffmanGpu.DescInts];
            var refHist = (uint[])cases[t].Clone();
            var code = new HuffmanTreeCode(n);
            Vp8lHuffman.CreateHuffmanTree(refHist, Vp8lHuffmanGpu.MaxAllowedCodeLength, code);
            string? diff = null;
            for (int i = 0; i < n && diff == null; i++)
            {
                if ((uint)gotHist[o + i] != refHist[i]) diff = $"count[{i}] {(uint)gotHist[o + i]} vs {refHist[i]}";
                else if (gotLen[o + i] != code.CodeLengths[i]) diff = $"length[{i}] {gotLen[o + i]} vs {code.CodeLengths[i]}";
                else if (gotCode[o + i] != code.Codes[i]) diff = $"code[{i}] {gotCode[o + i]} vs {code.Codes[i]}";
            }
            if (diff == null) ok++;
            else Console.WriteLine($"tree {t} ({n} symbols): {diff}");
        }
        Console.WriteLine($"huffman: {ok} of {trees} trees identical (counts after OptimizeHuffmanForRle, lengths, codes)");
        return ok == trees ? 0 : 1;
    }

    /// <summary>
    /// StoreHuffmanCode + ClearHuffmanTreeIfOnlyOneSymbol for every code of a histogram image, then StoreImageToBitMask of
    /// random references, against the reference's own functions (private there: reached by reflection) on the same codes.
    /// </summary>
    private static int Store(Accelerator acc)
    {
        var refType = typeof(Vp8lHuffman).Assembly.GetType("SpawnDev.Codecs.References.Images.WebP.Lossless.Vp8lEncoderReference", true)!;
        var bf = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static;
        var storeCode = refType.GetMethod("StoreHuffmanCode", bf)!;
        var clearCode = refType.GetMethod("ClearHuffmanTreeIfOnlyOneSymbol", bf)!;
        var storeImage = refType.GetMethod("StoreImageToBitMask", bf)!;
        var rnd = new Random(1208);
        int ok = 0, total = 0;
        foreach (var (width, height, histoBits, cacheBits, groups) in new[] {
            (37, 21, 0, 0, 1), (64, 48, 3, 0, 4), (300, 7, 2, 4, 9), (128, 128, 5, 10, 6), (1, 50, 0, 1, 1), (513, 3, 4, 3, 3) })
        {
            total++;
            int litSize = 256 + 24 + (cacheBits > 0 ? 1 << cacheBits : 0);
            int[] sizes = { litSize, 256, 256, 256, 40 };
            // histograms with every kind of code: empty, one / two symbols (the small form), full
            var refCodes = new HuffmanTreeCode[5 * groups];
            for (int g = 0; g < groups; g++)
                for (int k = 0; k < 5; k++)
                {
                    int n = sizes[k];
                    var h = new uint[n];
                    int kind = rnd.Next(6);
                    if (kind == 1) h[rnd.Next(Math.Min(n, 300))] = 5;
                    else if (kind == 2) { h[rnd.Next(2)] = 3; h[rnd.Next(n)] += 9; }
                    else if (kind >= 3)
                        for (int i = 0; i < n; i++) h[i] = rnd.Next(4) == 0 ? (uint)rnd.Next(1, 1 << rnd.Next(1, 12)) : 0;
                    var code = new HuffmanTreeCode(n);
                    Vp8lHuffman.CreateHuffmanTree(h, 15, code);
                    refCodes[5 * g + k] = code;
                }
            // references covering the picture: literals, cache indices, copies
            var refs = new Vp8lBackwardRefs();
            int pixels = width * height, at = 0;
            while (at < pixels)
            {
                int kind = rnd.Next(8) < 5 ? 0 : (cacheBits > 0 && rnd.Next(2) == 0 ? 2 : 1);
                if (kind == 0 || at == 0) { refs.Add(PixOrCopy.CreateLiteral((uint)rnd.Next() ^ ((uint)rnd.Next() << 16))); at++; }
                else if (kind == 2) { refs.Add(PixOrCopy.CreateCacheIdx(rnd.Next(1 << cacheBits))); at++; }
                else
                {
                    int len = Math.Min(pixels - at, rnd.Next(40) == 0 ? rnd.Next(1, 4096) : rnd.Next(1, 12));
                    refs.Add(PixOrCopy.CreateCopy((uint)rnd.Next(1, rnd.Next(2) == 0 ? 120 : 1 << 20), (ushort)len));
                    at += len;
                }
            }
            int hx = histoBits != 0 ? (width + (1 << histoBits) - 1) >> histoBits : 1;
            int hy = histoBits != 0 ? (height + (1 << histoBits) - 1) >> histoBits : 1;
            var symbols = new uint[hx * hy];
            for (int i = 0; i < symbols.Length; i++) symbols[i] = (uint)rnd.Next(groups) << 8;

            // the GPU inputs: the reference's codes before the writers touch them
            int numCodes = 5 * groups;
            var codeDesc = new int[numCodes * Vp8lStoreGpu.CodeDescInts];
            int symTotal = 0, maxSym = 0;
            for (int c = 0; c < numCodes; c++)
            {
                codeDesc[c * Vp8lStoreGpu.CodeDescInts + Vp8lStoreGpu.CNum] = refCodes[c].NumSymbols;
                codeDesc[c * Vp8lStoreGpu.CodeDescInts + Vp8lStoreGpu.COff] = symTotal;
                symTotal += refCodes[c].NumSymbols;
                maxSym = Math.Max(maxSym, refCodes[c].NumSymbols);
            }
            var lens = new int[symTotal];
            var cds = new int[symTotal];
            for (int c = 0; c < numCodes; c++)
                for (int i = 0; i < refCodes[c].NumSymbols; i++)
                {
                    lens[codeDesc[c * 2 + 1] + i] = refCodes[c].CodeLengths[i];
                    cds[codeDesc[c * 2 + 1] + i] = refCodes[c].Codes[i];
                }
            var refInts = ToRefInts(refs);

            // the reference
            var bw = new Vp8lBitWriter();
            var tokens = new HuffmanTreeToken[maxSym];
            for (int c = 0; c < numCodes; c++)
            {
                storeCode.Invoke(null, new object[] { bw, tokens, refCodes[c] });
                clearCode.Invoke(null, new object[] { refCodes[c] });
            }
            int headerBits = 8 * bw.Cur + bw.Used;
            storeImage.Invoke(null, new object[] { bw, width, histoBits, refs, symbols, refCodes });
            byte[] expected = bw.Finish();

            // the accelerator
            int words = expected.Length / 4 + 8;
            using var dDesc = acc.Allocate1D(codeDesc);
            using var dLen = acc.Allocate1D(lens);
            using var dCode = acc.Allocate1D(cds);
            using var dWords = acc.Allocate1D<int>(words);
            using var dState = acc.Allocate1D<int>(Vp8lStoreGpu.StateInts);
            using var dScratch = acc.Allocate1D<int>(Vp8lStoreGpu.StoreScratchInts(maxSym));
            using var dRefs = acc.Allocate1D(refInts);
            using var dJob = Job(acc, width, height, cacheBits, histoBits);
            using var dSym = acc.Allocate1D(symbols.Select(v => (int)v).ToArray());
            dWords.MemSetToZero();
            var st = new int[Vp8lStoreGpu.StateInts];
            st[Vp8lStoreGpu.SCodes] = -1;
            dState.CopyFromCPU(st);
            var storeCodes = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(
                Vp8lStoreGpu.StoreHuffmanCodesKernel);
            var storeImg = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(
                Vp8lStoreGpu.StoreImageToBitMaskKernel);
            using var dGroups = acc.Allocate1D(new[] { groups });
            storeCodes(1, dDesc.View, dGroups.View, dLen.View, dCode.View, dWords.View, dState.View, dScratch.View);
            acc.Synchronize();
            int gotHeaderBits = dState.GetAsArray1D()[Vp8lStoreGpu.SBitPos];
            for (int launched = 0; launched < refs.Count; launched += 97)
                storeImg(1, dRefs.View, dJob.View, dSym.View, dDesc.View, dLen.View, dCode.View, dWords.View, dState.View, 97);
            acc.Synchronize();
            int bits = dState.GetAsArray1D()[Vp8lStoreGpu.SBitPos];
            var w = dWords.GetAsArray1D();
            var got = new byte[(bits + 7) >> 3];
            for (int i = 0; i < got.Length; i++) got[i] = (byte)(w[i >> 2] >> (8 * (i & 3)));
            string? diff = null;
            if (gotHeaderBits != headerBits) diff = $"code headers {gotHeaderBits} bits vs {headerBits}";
            else if (got.Length != expected.Length) diff = $"{got.Length} bytes vs {expected.Length}";
            else for (int i = 0; i < got.Length && diff == null; i++) if (got[i] != expected[i]) diff = $"first difference at byte {i}";
            string what = $"{width}x{height} histo bits {histoBits} cache {cacheBits} groups {groups}: {refs.Count} refs, {expected.Length} bytes";
            if (diff == null) { ok++; Console.WriteLine($"{what}: identical"); }
            else Console.WriteLine($"{what}: {diff}");
        }
        Console.WriteLine($"store: {ok} of {total} streams identical (Huffman code headers + StoreImageToBitMask)");
        return ok == total ? 0 : 1;
    }
    /// <summary>Pictures for the backward references: runs, repeats along rows / columns, palettes, noise, tiny sizes.</summary>
    private static List<(string Name, int W, int H, uint[] Argb)> RefsPictures()
    {
        var rnd = new Random(1208);
        var list = new List<(string, int, int, uint[])>();
        void Add(string name, int w, int h, Func<int, int, uint> f)
        {
            var a = new uint[w * h];
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) a[y * w + x] = f(x, y);
            list.Add((name, w, h, a));
        }
        Add("noise_64x48", 64, 48, (x, y) => (uint)rnd.Next() | 0xff000000u);
        Add("pal4_96x40", 96, 40, (x, y) => 0xff000000u | (uint)(rnd.Next(4) * 0x404040));
        Add("rows_120x30", 120, 30, (x, y) => 0xff000000u | (uint)((x * 7 + (y / 3) * 13) % 50));
        Add("runs_512x16", 512, 16, (x, y) => 0xff000000u | (uint)(((x / 37) + y) % 3));
        Add("flat_300x7", 300, 7, (x, y) => 0xff336699u);
        Add("blocks_256x128", 256, 128, (x, y) => ((x / 8 + y / 8) % 2 == 0 ? 0xff00ff00u : 0xff00cc00u) ^ (uint)(rnd.Next(20) == 0 ? 1 : 0));
        Add("repeat_77x55", 77, 55, (x, y) => 0xff000000u | (uint)(((x % 11) * 31 + (y % 5) * 7) & 0xff));
        Add("one_1x37", 1, 37, (x, y) => 0xff000000u | (uint)(y / 4));
        Add("tiny_3x1", 3, 1, (x, y) => 0xff000000u | (uint)x);
        Add("long_4500x2", 4500, 2, (x, y) => 0xff445566u);
        // chain matches of 255+ at an odd distance, and of the full 4095 at distance 2 (the extension's limit rule)
        var seg = Enumerable.Range(0, 600).Select(_ => 0xff000000u | (uint)rnd.Next(1 << 24)).ToArray();
        Add("rep600_2100x1", 2100, 1, (x, y) => x % 700 < 600 ? seg[x % 700] : 0xff000000u | (uint)rnd.Next(1 << 24));
        Add("alt_9000x1", 9000, 1, (x, y) => (x & 1) == 0 ? 0xff102030u : 0xff405060u);
        Add("alt3_3000x4", 3000, 4, (x, y) => 0xff000000u | (uint)(((x + 2 * y) % 3) * 77));
        // natural content: the lossless fixtures' photo sources and a crop of the apple photo (many overlapping partial
        // matches: TraceBackwards' interval list at work)
        foreach (var (file, pw, ph) in new[] { ("photo_96x64", 96, 64), ("photoa_80x60", 80, 60), ("synth_64x48", 64, 48) })
        {
            var raw = Gunzip(File.ReadAllBytes(Path.Combine(FindRepoRoot(), "SpawnDev.Codecs.Demo.Shared", "TestData", "WebPLosslessLibwebp", file + ".rgba.gz")));
            Add(file, pw, ph, (x, y) => BitConverter.ToUInt32(raw, 4 * (y * pw + x)) is uint v ? (v & 0xff00ff00u) | ((v & 0xff) << 16) | ((v >> 16) & 0xff) : 0);
        }
        string apple = Path.Combine(Path.GetTempPath(), "claude", "s", "667910575524", "scratchpad", "apple_256x160.rgba");
        if (File.Exists(apple))
        {
            var raw = File.ReadAllBytes(apple);
            Add("apple_256x160", 256, 160, (x, y) => BitConverter.ToUInt32(raw, 4 * (y * 256 + x)) is uint v ? (v & 0xff00ff00u) | ((v & 0xff) << 16) | ((v >> 16) & 0xff) : 0);
        }
        return list;
    }

    private static int[] ToInts(uint[] a) => a.Select(v => (int)v).ToArray();

    /// <summary>An always-on gate for the crunch-config-gated kernels.</summary>
    private static MemoryBuffer1D<int, Stride1D.Dense> On(Accelerator acc) => acc.Allocate1D(new[] { 1 });

    /// <summary>A job record (Vp8lJob) on the device for a w x h image.</summary>
    private static MemoryBuffer1D<int, Stride1D.Dense> Job(Accelerator acc, int w, int h, int cacheBits = 0, int histoBits = 0, int bits = 0,
        int minBits = 0, int maxQuant = 1, int flags = 0)
    {
        var j = new int[Vp8lJob.Ints];
        j[Vp8lJob.W] = w; j[Vp8lJob.H] = h; j[Vp8lJob.CacheBits] = cacheBits; j[Vp8lJob.HistoBits] = histoBits; j[Vp8lJob.Bits] = bits;
        j[Vp8lJob.MinBits] = minBits; j[Vp8lJob.MaxQuant] = maxQuant; j[Vp8lJob.Flags] = flags;
        return acc.Allocate1D(j);
    }

    /// <summary>A reference list in the accelerator's form: the count, then 3 ints a reference.</summary>
    private static int[] ToRefInts(Vp8lBackwardRefs refs)
    {
        const int H = Vp8lBackwardRefsGpu.RefsHeader;
        var a = new int[Vp8lBackwardRefsGpu.RefsInts(Math.Max(1, refs.Count))];
        a[0] = refs.Count;
        for (int r = 0; r < refs.Count; r++)
        {
            a[H + 3 * r] = refs.Data[r].Mode; a[H + 3 * r + 1] = refs.Data[r].Len; a[H + 3 * r + 2] = (int)refs.Data[r].ArgbOrDistance;
        }
        return a;
    }

    private static int Backrefs(Accelerator acc)
    {
        var bf = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static;
        var refsType = typeof(Vp8lHuffman).Assembly.GetType("SpawnDev.Codecs.References.Images.WebP.Lossless.Vp8lBackwardRefsEnc", true)!;
        var lz77 = refsType.GetMethod("BackwardReferencesLz77", bf)!;
        var rle = refsType.GetMethod("BackwardReferencesRle", bf)!;
        var loc2d = refsType.GetMethod("BackwardReferences2DLocality", bf)!;
        var hashInit = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(Vp8lBackwardRefsGpu.HashInitKernel);
        var chainK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.ChainKernel);
        var searchK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(Vp8lBackwardRefsGpu.SearchKernel);
        var extendK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.ExtendKernel);
        var lz77K = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.Lz77Kernel);
        var rleK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.RleKernel);
        var locK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lBackwardRefsGpu.Locality2DKernel);
        int ok = 0, total = 0;
        using var dHash = acc.Allocate1D<int>(Vp8lBackwardRefsGpu.HashSize);
        using var dState = acc.Allocate1D<int>(Vp8lBackwardRefsGpu.StateInts);
        foreach (var (name, w, h, argb) in RefsPictures())
        {
            int size = w * h;
            using var dArgb = acc.Allocate1D(ToInts(argb).Concat(new int[8]).ToArray());
            using var dJob = Job(acc, w, h);
            using var dChain = acc.Allocate1D<int>(size + 1);
            using var dFound = acc.Allocate1D<int>(size + 1);
            using var dOl = acc.Allocate1D<int>(size + 1);
            using var dRefs = acc.Allocate1D<int>(Vp8lBackwardRefsGpu.RefsInts(size));
            foreach (int quality in new[] { 0, 25, 40, 75, 100 })
                foreach (bool lowEffort in new[] { false, true })
                {
                    total++;
                    // the reference
                    var hc = new Vp8lHashChain(size);
                    Vp8lBackwardRefsEnc.HashChainFill(hc, quality, argb, w, h, lowEffort);
                    var refLz = new Vp8lBackwardRefs();
                    lz77.Invoke(null, new object?[] { w, h, argb, 0, hc, refLz });
                    loc2d.Invoke(null, new object[] { w, refLz });
                    var refRle = new Vp8lBackwardRefs();
                    rle.Invoke(null, new object?[] { w, h, argb, 0, refRle });
                    // the accelerator
                    string? diff = null;
                    var ol = new int[size];
                    if (size > 2)
                    {
                        hashInit(Vp8lBackwardRefsGpu.HashSize, dHash.View);
                        dState.CopyFromCPU(new[] { 0, argb[0] == argb[1] ? 1 : 0, 0, 0 });
                        for (int k = 0; k <= size / 500 + 1; k++) chainK(1, dArgb.View, dJob.View, dChain.View, dHash.View, dState.View, 500);
                        searchK(size - 2, dArgb.View, dJob.View, dChain.View, dFound.View, quality, lowEffort ? 1 : 0, 0);
                        dState.CopyFromCPU(new[] { -1, 0, 0, 0 });
                        for (int k = 0; k <= size / 700 + 1; k++) extendK(1, dArgb.View, dJob.View, dFound.View, dOl.View, dState.View, 700);
                        acc.Synchronize();
                        ol = dOl.GetAsArray1D().Take(size).ToArray();
                    }
                    else dOl.CopyFromCPU(new int[size + 1]);
                    for (int i = 0; i < size && diff == null; i++)
                        if ((uint)ol[i] != hc.OffsetLength[i]) diff = $"offset_length[{i}] {(uint)ol[i]:x} vs {hc.OffsetLength[i]:x}";
                    if (diff == null)
                    {
                        dState.CopyFromCPU(new[] { 0, 0, 0, -1 });
                        for (int k = 0; k <= size / 300 + 1; k++) lz77K(1, dArgb.View, dJob.View, dOl.View, dRefs.View, dState.View, 300);
                        acc.Synchronize();
                        int n = dState.GetAsArray1D()[Vp8lBackwardRefsGpu.SCount];
                        locK(Math.Max(1, n), dRefs.View, dJob.View);
                        acc.Synchronize();
                        diff = CompareRefs("lz77", dRefs.GetAsArray1D(), n, refLz);
                    }
                    if (diff == null && quality == 0 && !lowEffort)
                    {
                        dState.CopyFromCPU(new[] { 0, 0, 0, 0 });
                        for (int k = 0; k <= size / 300 + 1; k++) rleK(1, dArgb.View, dJob.View, dRefs.View, dState.View, 300);
                        acc.Synchronize();
                        int n = dState.GetAsArray1D()[Vp8lBackwardRefsGpu.SCount];
                        diff = CompareRefs("rle", dRefs.GetAsArray1D(), n, refRle);
                    }
                    if (diff == null) ok++;
                    else Console.WriteLine($"{name} q{quality} lowEffort {lowEffort}: {diff}");
                }
        }
        Console.WriteLine($"backrefs: {ok} of {total} identical (hash chain offset_length, LZ77 + 2D locality, RLE)");
        return ok == total ? 0 : 1;
    }

    private static string? CompareRefs(string what, int[] got, int n, Vp8lBackwardRefs expected)
    {
        if (n != expected.Count) return $"{what}: {n} refs vs {expected.Count}";
        for (int r = 0; r < n; r++)
        {
            var e = expected.Data[r];
            int g = Vp8lBackwardRefsGpu.RefsHeader + 3 * r;
            if (got[g] != e.Mode || got[g + 1] != e.Len || (uint)got[g + 2] != e.ArgbOrDistance)
                return $"{what} ref {r}: ({got[g]}, {got[g + 1]}, {(uint)got[g + 2]:x}) vs ({e.Mode}, {e.Len}, {e.ArgbOrDistance:x})";
        }
        return null;
    }
    private static void CrLogKernel(Index1D i, ArrayView<int> v, ArrayView<long> outBits) =>
        outBits[i] = (long)Interop.FloatAsInt(Vp8lCrLog.Log((uint)v[i]));

    /// <summary>Vp8lCrLog.Log against mpmath's correctly rounded log (lines "v bits", from crlog_expect.py), host and kernel.</summary>
    private static int CrLog(Accelerator acc, string? file)
    {
        file ??= Path.Combine(Path.GetTempPath(), "claude", "s", "667910575524", "scratchpad", "crlog_expect.txt");
        var lines = File.ReadAllLines(file).Where(l => l.Length > 0).Select(l => l.Split(' ')).ToArray();
        var vs = lines.Select(f => (int)uint.Parse(f[0])).ToArray();
        var expect = lines.Select(f => ulong.Parse(f[1])).ToArray();
        int hostBad = 0, devBad = 0, platformBad = 0;
        for (int k = 0; k < vs.Length; k++)
        {
            ulong got = BitConverter.DoubleToUInt64Bits(Vp8lCrLog.Log((uint)vs[k]));
            if (got != expect[k] && hostBad++ < 5) Console.WriteLine($"host: log({(uint)vs[k]}) {got:X16} vs {expect[k]:X16}");
            if (BitConverter.DoubleToUInt64Bits(Math.Log((uint)vs[k])) != expect[k]) platformBad++;
        }
        using var dV = acc.Allocate1D(vs);
        using var dOut = acc.Allocate1D<long>(vs.Length);
        var k1 = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(CrLogKernel);
        k1(vs.Length, dV.View, dOut.View);
        acc.Synchronize();
        var dev = dOut.GetAsArray1D();
        for (int k = 0; k < vs.Length; k++)
            if ((ulong)dev[k] != expect[k] && devBad++ < 5) Console.WriteLine($"kernel: log({(uint)vs[k]}) {(ulong)dev[k]:X16} vs {expect[k]:X16}");
        Console.WriteLine($"crlog: {vs.Length - hostBad} of {vs.Length} correctly rounded on the host, {vs.Length - devBad} in the kernel " +
            $"(this platform's Math.Log: {vs.Length - platformBad})");
        return hostBad == 0 && devBad == 0 ? 0 : 1;
    }
    /// <summary>
    /// Whether the log choice reaches libwebp's integers: FastSLog2Slow / FastLog2Slow (v &gt;= 65536) with this platform's
    /// Math.Log against Vp8lCrLog.Log, for every v in [65536, limit).
    /// </summary>
    private static int CrLogImpact(uint limit)
    {
        const double C = 12102203.161561485379934310913085937500;   // LOG_2_RECIPROCAL_FIXED_DOUBLE
        long sDiff = 0, lDiff = 0, logDiff = 0;
        uint firstS = 0, firstL = 0;
        for (uint v = 65536; v < limit; v++)
        {
            double a = Math.Log(v), b = Vp8lCrLog.Log(v);
            if (a == b) continue;
            logDiff++;
            if ((ulong)(C * v * a + .5) != (ulong)(C * v * b + .5)) { if (sDiff++ == 0) firstS = v; }
            if ((uint)(C * a + .5) != (uint)(C * b + .5)) { if (lDiff++ == 0) firstL = v; }
        }
        Console.WriteLine($"crlog-impact [65536, {limit}): the logs differ for {logDiff} v; FastSLog2Slow differs for {sDiff} (first {firstS}), " +
            $"FastLog2Slow for {lDiff} (first {firstL})");
        return 0;
    }
    /// <summary>
    /// Every v in [65536, limit) where FastSLog2Slow / FastLog2Slow with this platform's Math.Log differ from the same
    /// formulas with Vp8lCrLog.Log: "s v delta" / "l v delta" lines (delta = platform - correctly rounded), in v order.
    /// </summary>
    private static int CrLogExceptions(uint limit, string outFile)
    {
        const double C = 12102203.161561485379934310913085937500;
        const uint chunk = 1u << 20;
        int chunks = (int)((limit - 65536 + chunk - 1) / chunk);
        var found = new System.Collections.Concurrent.ConcurrentBag<(uint V, char Kind, long Delta)>();
        Parallel.For(0, chunks, c =>
        {
            uint lo = 65536 + (uint)c * chunk, hi = Math.Min(limit, lo + chunk);
            for (uint v = lo; v < hi; v++)
            {
                double a = Math.Log(v), b = Vp8lCrLog.Log(v);
                if (a == b) continue;
                ulong sa = (ulong)(C * v * a + .5), sb = (ulong)(C * v * b + .5);
                if (sa != sb) found.Add((v, 's', (long)(sa - sb)));
                uint la = (uint)(C * a + .5), lb = (uint)(C * b + .5);
                if (la != lb) found.Add((v, 'l', (long)la - lb));
            }
        });
        var sorted = found.OrderBy(f => f.V).ThenBy(f => f.Kind).ToList();
        File.WriteAllLines(outFile, sorted.Select(f => $"{f.Kind} {f.V} {f.Delta}"));
        Console.WriteLine($"crlog-exceptions [65536, {limit}): {sorted.Count(f => f.Kind == 's')} FastSLog2Slow, " +
            $"{sorted.Count(f => f.Kind == 'l')} FastLog2Slow, deltas {string.Join(",", sorted.Select(f => f.Delta).Distinct().OrderBy(d => d))} -> {outFile}");
        return 0;
    }
    /// <summary>
    /// Vp8lIntLog (integer arithmetic) against the double formulas with Vp8lCrLog's correctly rounded log, for every v in
    /// [65536, limit): (uint32)(C * log(v) + .5) and (uint64)(C * v * log(v) + .5) must be equal.
    /// </summary>
    private static int IntLog(Accelerator acc, uint limit)
    {
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var dTables = acc.Allocate1D(tables);
        using var dRes = acc.Allocate1D<int>(4);
        var k = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, uint>(IntLogCheckKernel);
        dRes.View.CopyFromCPU(new[] { 0, 0, int.MaxValue, int.MaxValue });
        var sw = System.Diagnostics.Stopwatch.StartNew();
        const uint chunk = 1u << 22;
        for (uint lo = 65536; lo < limit; lo += chunk)
        {
            uint n = Math.Min(chunk, limit - lo);
            k((int)n, dTables.View, dRes.View, lo);
            acc.Synchronize();
        }
        var r = dRes.GetAsArray1D();
        Console.WriteLine($"intlog [65536, {limit}): FastLog2 {r[0]} differ (first v {(r[2] == int.MaxValue ? "-" : r[2].ToString())}), " +
            $"FastSLog2 {r[1]} differ (first v {(r[3] == int.MaxValue ? "-" : r[3].ToString())}) ({sw.Elapsed.TotalSeconds:F0} s)");
        return r[0] == 0 && r[1] == 0 ? 0 : 1;
    }

    private static void IntLogCheckKernel(Index1D i, ArrayView<long> tables, ArrayView<int> res, uint start)
    {
        uint v = start + (uint)i.X;
        double l = Vp8lCrLog.Log(v);
        uint a = (uint)(Vp8lEntropyGpu.Log2ReciprocalFixedDouble * l + .5);
        uint b = Vp8lIntLog.FastLog2(tables, Vp8lEntropyGpu.LnAt, v);
        ulong c = (ulong)(Vp8lEntropyGpu.Log2ReciprocalFixedDouble * v * l + .5);
        ulong d = Vp8lIntLog.FastSLog2(tables, Vp8lEntropyGpu.LnAt, v);
        if (a != b)
        {
            Atomic.Add(ref res[0], 1);
            Atomic.Min(ref res[2], (int)v);
        }
        if (c != d)
        {
            Atomic.Add(ref res[1], 1);
            Atomic.Min(ref res[3], (int)v);
        }
    }

    /// <summary>The UCRT exception table (Images/WebP/Lossless/Data/ucrt_fastslog2_exceptions.txt, "s v delta" lines).</summary>
    private static List<(uint V, long Delta)> LoadCrtExceptions()
    {
        string? dir = FindRepoRoot();
        while (dir != null && !File.Exists(Path.Combine(dir, "SpawnDev.Codecs", "Images", "WebP", "Lossless", "Data", "ucrt_fastslog2_exceptions.txt")))
            dir = Path.GetDirectoryName(dir);
        if (dir == null) throw new FileNotFoundException("ucrt_fastslog2_exceptions.txt");
        return File.ReadAllLines(Path.Combine(dir, "SpawnDev.Codecs", "Images", "WebP", "Lossless", "Data", "ucrt_fastslog2_exceptions.txt"))
            .Select(l => l.Split(' ')).Where(f => f[0] == "s").Select(f => (uint.Parse(f[1]), long.Parse(f[2]))).ToList();
    }

    private static int Entropy(Accelerator acc)
    {
        var bf = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static;
        var refsType = typeof(Vp8lHuffman).Assembly.GetType("SpawnDev.Codecs.References.Images.WebP.Lossless.Vp8lBackwardRefsEnc", true)!;
        var lz77 = refsType.GetMethod("BackwardReferencesLz77", bf)!;
        var rle = refsType.GetMethod("BackwardReferencesRle", bf)!;
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var dTables = acc.Allocate1D(tables);
        var storeK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lEntropyGpu.StoreRefsKernel);
        var estK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<long>>(Vp8lEntropyGpu.EstimateBitsKernel);
        int ok = 0, total = 0;

        // 1. histograms of real references (the pictures of the backrefs stage, LZ77 and RLE, palette code bits 0 / 4 / 10)
        foreach (var (name, w, h, argb) in RefsPictures())
        {
            var hc = new Vp8lHashChain(w * h);
            Vp8lBackwardRefsEnc.HashChainFill(hc, 40, argb, w, h, false);
            foreach (string kind in new[] { "lz77", "rle" })
                foreach (int pcb in new[] { 0, 4, 10 })
                {
                    total++;
                    var refs = new Vp8lBackwardRefs();
                    if (kind == "lz77") lz77.Invoke(null, new object?[] { w, h, argb, 0, hc, refs });
                    else rle.Invoke(null, new object?[] { w, h, argb, 0, refs });
                    if (pcb > 0)   // a few cache indices, as a cached stream has
                        for (int r = 0; r < refs.Count; r += 7)
                            if (refs.Data[r].Mode == PixOrCopy.kLiteral) refs.Data[r] = PixOrCopy.CreateCacheIdx(r % (1 << pcb));
                    var hist = new Vp8lHistogram(pcb);
                    Vp8lHistogramEnc.HistogramCreate(hist, refs, pcb);
                    ulong expect = Vp8lHistogramEnc.HistogramEstimateBits(hist);
                    var refInts = ToRefInts(refs);
                    var buf = new int[Vp8lEntropyGpu.HistoInts];
                    buf[Vp8lEntropyGpu.HPaletteCodeBits] = pcb;
                    using var dRefs = acc.Allocate1D(refInts);
                    using var dBuf = acc.Allocate1D(buf);
                    using var dOut = acc.Allocate1D<long>(1);
                    storeK(Math.Max(1, refs.Count), dRefs.View, dBuf.View, 0);
                    estK(1, dTables.View, dBuf.View, dOut.View);
                    acc.Synchronize();
                    var gotBuf = dBuf.GetAsArray1D();
                    string? diff = CompareHisto(gotBuf, 0, hist);
                    ulong got = (ulong)dOut.GetAsArray1D()[0];
                    if (diff == null && got != expect) diff = $"estimate {got} vs {expect}";
                    if (diff == null) ok++;
                    else Console.WriteLine($"{name} {kind} cache bits {pcb}: {diff}");
                }
        }

        // 2. synthetic populations reaching every log regime: < 256, the integer approximation below 65536, the double
        // path above, and the CRT exceptions (as single counts and as sums)
        var rnd = new Random(1208);
        var exc = LoadCrtExceptions();
        var special = new List<uint> { 255, 256, 4095, 4096, 65535, 65536, 650066, 650065, 1493940, 99999999 };
        special.AddRange(exc.Take(20).Select(e => e.V));
        special.AddRange(Enumerable.Range(0, 20).Select(_ => exc[rnd.Next(exc.Count)].V));
        var synth = new List<Vp8lHistogram>();
        foreach (uint v in special)
        {
            var hs = new Vp8lHistogram(0);
            hs.Literal[rnd.Next(280)] = v;                       // one big symbol (sum = v)
            hs.Red[3] = v; hs.Red[200] = 1;                      // two
            for (int i = 0; i < 9; i++) hs.Blue[rnd.Next(256)] += v / 9;
            hs.Alpha[255] = v / 2; hs.Alpha[0] = v - v / 2;      // a sum exactly v
            hs.Distance[rnd.Next(40)] = 1 + v / 3;
            synth.Add(hs);
        }
        for (int k = 0; k < 40; k++)
        {
            var hs = new Vp8lHistogram(0);
            foreach (var arr in new[] { hs.Literal, hs.Red, hs.Blue, hs.Alpha, hs.Distance })
                for (int i = 0; i < Math.Min(arr.Length, 280); i++)
                    arr[i] = rnd.Next(3) == 0 ? 0 : (uint)rnd.Next(1 << rnd.Next(1, 22));
            synth.Add(hs);
        }
        var sbuf = new int[synth.Count * Vp8lEntropyGpu.HistoInts];
        for (int k = 0; k < synth.Count; k++) WriteHisto(sbuf, k * Vp8lEntropyGpu.HistoInts, synth[k]);
        using (var dS = acc.Allocate1D(sbuf))
        using (var dO = acc.Allocate1D<long>(synth.Count))
        {
            estK(synth.Count, dTables.View, dS.View, dO.View);
            acc.Synchronize();
            var got = dO.GetAsArray1D();
            for (int k = 0; k < synth.Count; k++)
            {
                total++;
                ulong expect = Vp8lHistogramEnc.HistogramEstimateBits(synth[k]);
                if ((ulong)got[k] == expect) ok++;
                else Console.WriteLine($"synthetic {k}: estimate {(ulong)got[k]} vs {expect} (diff {(long)((ulong)got[k] - expect)})");
            }
        }
        Console.WriteLine($"entropy: {ok} of {total} identical (histograms from refs + HistogramEstimateBits; synthetic populations incl. CRT exceptions)");
        return ok == total ? 0 : 1;
    }

    private static void WriteHisto(int[] buf, int h, Vp8lHistogram hs)
    {
        buf[h + Vp8lEntropyGpu.HPaletteCodeBits] = hs.PaletteCodeBits;
        for (int i = 0; i < hs.Literal.Length; i++) buf[h + Vp8lEntropyGpu.HLiteral + i] = (int)hs.Literal[i];
        for (int i = 0; i < 256; i++)
        {
            buf[h + Vp8lEntropyGpu.HRed + i] = (int)hs.Red[i];
            buf[h + Vp8lEntropyGpu.HBlue + i] = (int)hs.Blue[i];
            buf[h + Vp8lEntropyGpu.HAlpha + i] = (int)hs.Alpha[i];
        }
        for (int i = 0; i < 40; i++) buf[h + Vp8lEntropyGpu.HDistance + i] = (int)hs.Distance[i];
    }

    private static string? CompareHisto(int[] buf, int h, Vp8lHistogram hs)
    {
        int n = Vp8lEntropyGpu.HistogramNumCodes(hs.PaletteCodeBits);
        for (int i = 0; i < n; i++) if ((uint)buf[h + Vp8lEntropyGpu.HLiteral + i] != hs.Literal[i]) return $"literal[{i}] {buf[h + i]} vs {hs.Literal[i]}";
        for (int i = 0; i < 256; i++)
        {
            if ((uint)buf[h + Vp8lEntropyGpu.HRed + i] != hs.Red[i]) return $"red[{i}]";
            if ((uint)buf[h + Vp8lEntropyGpu.HBlue + i] != hs.Blue[i]) return $"blue[{i}]";
            if ((uint)buf[h + Vp8lEntropyGpu.HAlpha + i] != hs.Alpha[i]) return $"alpha[{i}]";
        }
        for (int i = 0; i < 40; i++) if ((uint)buf[h + Vp8lEntropyGpu.HDistance + i] != hs.Distance[i]) return $"distance[{i}]";
        return null;
    }
    /// <summary>CalculateBestCacheSize (the chosen size and every size's estimate) and BackwardRefsWithLocalCache.</summary>
    private static int Cache(Accelerator acc)
    {
        var bf = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static;
        var refsType = typeof(Vp8lHuffman).Assembly.GetType("SpawnDev.Codecs.References.Images.WebP.Lossless.Vp8lBackwardRefsEnc", true)!;
        var lz77 = refsType.GetMethod("BackwardReferencesLz77", bf)!;
        var rle = refsType.GetMethod("BackwardReferencesRle", bf)!;
        var bestSize = refsType.GetMethod("CalculateBestCacheSize", bf)!;
        var localCache = refsType.GetMethod("BackwardRefsWithLocalCache", bf)!;
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var dTables = acc.Allocate1D(tables);
        var walkK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lCacheGpu.CacheWalkKernel);
        var estK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<long>>(Vp8lEntropyGpu.EstimateBitsKernel);
        var pickK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>>(Vp8lCacheGpu.PickKernel);
        var localK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lCacheGpu.LocalCacheKernel);
        int ok = 0, total = 0;
        foreach (var (name, w, h, argb) in RefsPictures())
        {
            var hc = new Vp8lHashChain(w * h);
            Vp8lBackwardRefsEnc.HashChainFill(hc, 40, argb, w, h, false);
            foreach (string kind in new[] { "lz77", "rle" })
                foreach (int bitsMax in new[] { 10, 4, 1 })
                {
                    total++;
                    var refs = new Vp8lBackwardRefs();
                    if (kind == "lz77") lz77.Invoke(null, new object?[] { w, h, argb, 0, hc, refs });
                    else rle.Invoke(null, new object?[] { w, h, argb, 0, refs });
                    var args = new object[] { argb, 40, refs, bitsMax };
                    bestSize.Invoke(null, args);
                    int expectBits = (int)args[3];
                    var refsCached = new Vp8lBackwardRefs();
                    refsCached.CloneFrom(refs);
                    if (expectBits > 0) localCache.Invoke(null, new object[] { argb, expectBits, refsCached });

                    var refInts = ToRefInts(refs);
                    var histos = new int[(bitsMax + 1) * Vp8lEntropyGpu.HistoInts];
                    for (int i = 0; i <= bitsMax; i++) histos[i * Vp8lEntropyGpu.HistoInts + Vp8lEntropyGpu.HPaletteCodeBits] = i;
                    using var dArgb = acc.Allocate1D(ToInts(argb));
                    using var dRefs = acc.Allocate1D(refInts);
                    using var dHist = acc.Allocate1D(histos);
                    using var dCaches = acc.Allocate1D<int>(2 << bitsMax);
                    using var dWalk = acc.Allocate1D<int>(Vp8lCacheGpu.WalkInts * (bitsMax + 1));
                    using var dEst = acc.Allocate1D<long>(bitsMax + 1);
                    using var dBits = acc.Allocate1D<int>(1);
                    dCaches.MemSetToZero(); dWalk.MemSetToZero();
                    using var dJob = Job(acc, w, h, bitsMax);
                    for (int k = 0; k <= w * h / 50 + 1; k++) walkK(bitsMax + 1, dArgb.View, dRefs.View, dJob.View, dHist.View, dCaches.View, dWalk.View, 50);
                    estK(bitsMax + 1, dTables.View, dHist.View, dEst.View);
                    pickK(1, dEst.View, dJob.View, dBits.View);
                    acc.Synchronize();
                    int gotBits = dBits.GetAsArray1D()[0];
                    string? diff = gotBits != expectBits ? $"cache bits {gotBits} vs {expectBits}" : null;
                    if (diff == null && expectBits > 0)
                    {
                        using var dCache = acc.Allocate1D<int>(1 << expectBits);
                        using var dState = acc.Allocate1D<int>(2);
                        dCache.MemSetToZero(); dState.MemSetToZero();
                        for (int k = 0; k <= w * h / 40 + 1; k++) localK(1, dArgb.View, dRefs.View, dBits.View, dCache.View, dState.View, 40);
                        acc.Synchronize();
                        diff = CompareRefs("local cache", dRefs.GetAsArray1D(), refs.Count, refsCached);
                    }
                    if (diff == null) ok++;
                    else Console.WriteLine($"{name} {kind} bits max {bitsMax}: {diff}");
                }
        }
        Console.WriteLine($"cache: {ok} of {total} identical (CalculateBestCacheSize's pick, BackwardRefsWithLocalCache's refs)");
        return ok == total ? 0 : 1;
    }
    /// <summary>VP8LBackwardReferencesTraceBackwards' refs against the reference's.</summary>
    private static int Trace(Accelerator acc)
    {
        var bf = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static;
        var refsType = typeof(Vp8lHuffman).Assembly.GetType("SpawnDev.Codecs.References.Images.WebP.Lossless.Vp8lBackwardRefsEnc", true)!;
        var lz77 = refsType.GetMethod("BackwardReferencesLz77", bf)!;
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var dTables = acc.Allocate1D(tables);
        var storeK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lTraceGpu.StoreRefsPlaneKernel);
        var distOnly = typeof(Vp8lHuffman).Assembly.GetType("SpawnDev.Codecs.References.Images.WebP.Lossless.Vp8lBackwardRefsCost", true)!.GetMethod("BackwardReferencesHashChainDistanceOnly", bf)!;
        var initK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(Vp8lTraceGpu.CostsInitKernel);
        var modelK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>>(Vp8lTraceGpu.ModelKernel);
        var dpK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int>(Vp8lTraceGpu.DistanceOnlyKernel);
        var backK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(Vp8lTraceGpu.TraceBackKernel);
        var followK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lTraceGpu.FollowPathKernel);
        int ok = 0, total = 0;
        foreach (var (name, w, h, argb) in RefsPictures())
        {
            int pix = w * h;
            if (pix < 3) continue;
            foreach (int quality in new[] { 25, 50, 100 })
            {
                var hc = new Vp8lHashChain(pix);
                Vp8lBackwardRefsEnc.HashChainFill(hc, quality, argb, w, h, false);
                var src = new Vp8lBackwardRefs();
                lz77.Invoke(null, new object?[] { w, h, argb, 0, hc, src });
                foreach (int cacheBits in new[] { 0, 3, 10 })
                {
                    total++;
                    var dst = new Vp8lBackwardRefs();
                    Vp8lBackwardRefsCost.TraceBackwards(w, h, argb, cacheBits, hc, src, dst);

                    var refInts = ToRefInts(src);
                    var histo = new int[Vp8lEntropyGpu.HistoInts];
                    histo[Vp8lEntropyGpu.HPaletteCodeBits] = cacheBits;
                    using var dArgb = acc.Allocate1D(ToInts(argb));
                    using var dSrc = acc.Allocate1D(refInts);
                    using var dHisto = acc.Allocate1D(histo);
                    using var dOl = acc.Allocate1D(hc.OffsetLength.Select(v => (int)v).ToArray());
                    using var dIb = acc.Allocate1D<int>(Vp8lTraceGpu.IntInts(pix));
                    using var dLb = acc.Allocate1D<long>(Vp8lTraceGpu.LongInts(pix));
                    using var dDst = acc.Allocate1D<int>(Vp8lBackwardRefsGpu.RefsInts(pix));
                    dIb.MemSetToZero();
                    using var dJob = Job(acc, w, h, cacheBits);
                    storeK(Math.Max(1, src.Count), dSrc.View, dJob.View, dHisto.View);
                    initK(pix, dJob.View, dLb.View);
                    modelK(1, dTables.View, dHisto.View, dArgb.View, dJob.View, dIb.View, dLb.View);
                    for (int k = 0; k <= pix / 211; k++) dpK(1, dArgb.View, dJob.View, dOl.View, dIb.View, dLb.View, 211);
                    // the DP's dist_array against the reference's BackwardReferencesHashChainDistanceOnly (before the trace-back)
                    var refDist = new ushort[pix];
                    distOnly.Invoke(null, new object[] { w, h, argb, cacheBits, hc, src, refDist });
                    acc.Synchronize();
                    var ibNow = dIb.GetAsArray1D();
                    string? distDiff = null;
                    for (int q = 0; q < pix && distDiff == null; q++)
                        if (ibNow[Vp8lTraceGpu.Da + q] != refDist[q]) distDiff = $"dist_array[{q}] {ibNow[Vp8lTraceGpu.Da + q]} vs {refDist[q]}";
                    for (int k = 0; k <= pix / 300 + 1; k++) backK(1, dIb.View, 300);
                    dIb.View.SubView(Vp8lTraceGpu.Cc, 1024).MemSetToZero();
                    for (int k = 0; k <= pix / 250 + 1; k++) followK(1, dArgb.View, dJob.View, dOl.View, dIb.View, dDst.View, 250);
                    acc.Synchronize();
                    int n = dIb.GetAsArray1D()[13];
                    string? diff = distDiff ?? CompareRefs("trace", dDst.GetAsArray1D(), n, dst);
                    if (diff == null) ok++;
                    else Console.WriteLine($"{name} q{quality} cache {cacheBits}: {diff}");
                }
            }
        }
        Console.WriteLine($"trace: {ok} of {total} identical (the DP's dist_array, then VP8LBackwardReferencesTraceBackwards' refs)");
        return ok == total ? 0 : 1;
    }
    private static byte[] Gunzip(byte[] gz)
    {
        using var ms = new MemoryStream(gz);
        using var g = new System.IO.Compression.GZipStream(ms, System.IO.Compression.CompressionMode.Decompress);
        using var o = new MemoryStream();
        g.CopyTo(o);
        return o.ToArray();
    }

    private static string FindRepoRoot()
    {
        // from the exe's folder, else from the working folder (an exe built elsewhere, e.g. with -o)
        foreach (string? start in new[] { AppContext.BaseDirectory, Environment.CurrentDirectory })
        {
            string? dir = start;
            while (dir != null && !Directory.Exists(Path.Combine(dir, "SpawnDev.Codecs.Demo.Shared"))) dir = Path.GetDirectoryName(dir);
            if (dir != null) return dir;
        }
        throw new DirectoryNotFoundException("repo root");
    }
    /// <summary>BackwardReferencesLz77Box: the box hash chain and its LZ77 refs, against the reference's.</summary>
    private static int Box(Accelerator acc)
    {
        var bf = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static;
        var refsType = typeof(Vp8lHuffman).Assembly.GetType("SpawnDev.Codecs.References.Images.WebP.Lossless.Vp8lBackwardRefsEnc", true)!;
        var box = refsType.GetMethod("BackwardReferencesLz77Box", bf)!;
        var countsK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBoxGpu.CountsKernel);
        var winK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lBoxGpu.WindowKernel);
        var boxSearchK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBoxGpu.BoxSearchKernel);
        var boxPickK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBoxGpu.BoxPickKernel);
        var lz77K = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.Lz77Kernel);
        int ok = 0, total = 0;
        foreach (var (name, w, h, argb) in RefsPictures())
        {
            int pix = w * h;
            if (pix < 3) continue;
            foreach (int quality in new[] { 25, 100 })
            {
                total++;
                var hcBest = new Vp8lHashChain(pix);
                Vp8lBackwardRefsEnc.HashChainFill(hcBest, quality, argb, w, h, false);
                var hcBox = new Vp8lHashChain(pix);
                var refs = new Vp8lBackwardRefs();
                box.Invoke(null, new object?[] { w, h, argb, 0, hcBest, hcBox, refs });

                using var dArgb = acc.Allocate1D(ToInts(argb).Concat(new int[8]).ToArray());
                using var dJob = Job(acc, w, h);
                using var dBest = acc.Allocate1D(hcBest.OffsetLength.Select(v => (int)v).ToArray());
                using var dCounts = acc.Allocate1D<int>(pix);
                using var dWin = acc.Allocate1D<int>(Vp8lBoxGpu.WindowInts);
                using var dBox = acc.Allocate1D<int>(pix);
                using var dState = acc.Allocate1D<int>(4);
                using var dRefs = acc.Allocate1D<int>(Vp8lBackwardRefsGpu.RefsInts(pix));
                dState.CopyFromCPU(new[] { int.MaxValue, 0, 0, 0 });
                for (int k = 0; k <= pix / 400 + 1; k++) countsK(1, dArgb.View, dJob.View, dCounts.View, dState.View, 400);
                winK(1, dJob.View, dWin.View);
                dState.CopyFromCPU(new[] { 1, -1, -1, 0 });
                using var dCand = acc.Allocate1D<int>(Vp8lBoxGpu.CandInts(pix));
                boxSearchK(pix, dArgb.View, dJob.View, dBest.View, dCounts.View, dWin.View, dCand.View, 0);
                for (int k = 0; k <= pix / 173 + 1; k++) boxPickK(1, dJob.View, dCand.View, dBox.View, dState.View, 173);
                acc.Synchronize();
                var gotBox = dBox.GetAsArray1D();
                string? diff = null;
                for (int i = 0; i < pix && diff == null; i++)
                    if ((uint)gotBox[i] != hcBox.OffsetLength[i]) diff = $"box chain[{i}] {(uint)gotBox[i]:x} vs {hcBox.OffsetLength[i]:x}";
                if (diff == null)
                {
                    dState.CopyFromCPU(new[] { 0, 0, 0, -1 });
                    for (int k = 0; k <= pix / 300 + 1; k++) lz77K(1, dArgb.View, dJob.View, dBox.View, dRefs.View, dState.View, 300);
                    acc.Synchronize();
                    int n = dState.GetAsArray1D()[Vp8lBackwardRefsGpu.SCount];
                    diff = CompareRefs("box lz77", dRefs.GetAsArray1D(), n, refs);
                }
                if (diff == null) ok++;
                else Console.WriteLine($"{name} q{quality}: {diff}");
            }
        }
        Console.WriteLine($"box: {ok} of {total} identical (the box hash chain, its LZ77 refs)");
        return ok == total ? 0 : 1;
    }
    /// <summary>VP8LGetHistoImageSymbols: the histogram image symbols and the clustered histograms, against the reference's.</summary>
    private static int StochRounds => int.TryParse(Environment.GetEnvironmentVariable("VP8L_STOCH_ROUNDS"), out int n) ? n : 7;

    private static int Cluster(Accelerator acc)
    {
        var bf = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static;
        var refsType = typeof(Vp8lHuffman).Assembly.GetType("SpawnDev.Codecs.References.Images.WebP.Lossless.Vp8lBackwardRefsEnc", true)!;
        var lz77 = refsType.GetMethod("BackwardReferencesLz77", bf)!;
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var dTables = acc.Allocate1D(tables);
        var walkK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.TileWalkKernel);
        var clearK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.ClearOrigKernel);
        var addK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.TileAddKernel);
        var costK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.OrigCostKernel);
        var copyK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.CopyAnalyzeKernel);
        var copyUsedK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.CopyUsedKernel);
        var binK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.AnalyzeEntropyBinKernel);
        var binStartK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.BinStartKernel);
        var combK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, int, int, int>(Vp8lClusterGpu.CombineEntropyBinKernel);
        var imgCostK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.ImageCostKernel);
        var stStartK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int>(Vp8lClusterGpu.StochasticStartKernel);
        var decideK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int>(Vp8lClusterGpu.CombineDecideKernel);
        var stK = acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.StochasticGroupKernel);
        var grK = acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.GreedyGroupKernel);
        var chooseK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lClusterGpu.RemapChooseKernel);
        var fixK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.RemapFixKernel);
        var remapClearK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.RemapClearKernel);
        var remapAddK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.RemapAddKernel);
        int ok = 0, total = 0;
        foreach (var (name, w, h, argb) in RefsPictures())
        {
            int pix = w * h;
            if (pix < 16) continue;
            if (Environment.GetEnvironmentVariable("VP8L_ONLY") is string only && name != only) continue;
            var hc = new Vp8lHashChain(pix);
            Vp8lBackwardRefsEnc.HashChainFill(hc, 40, argb, w, h, false);
            var refs = new Vp8lBackwardRefs();
            lz77.Invoke(null, new object?[] { w, h, argb, 0, hc, refs });
            foreach (int histoBits in new[] { 2, 3, 5 })
                foreach (int quality in new[] { 25, 75, 100 })
                    foreach (bool lowEffort in new[] { false, true })
                    {
                        int cacheBits = 0;
                        int hx = Vp8lStoreGpu.SubSampleSize(w, histoBits), hy = Vp8lStoreGpu.SubSampleSize(h, histoBits);
                        int raw = hx * hy;
                        total++;
                        var imageHisto = Vp8lHistogramEnc.AllocateHistogramSet(raw, cacheBits);
                        var tmpHisto = Vp8lHistogramEnc.AllocateHistogram(cacheBits);
                        var symbols = new uint[raw];
                        Vp8lHistogramEnc.GetHistoImageSymbols(w, h, refs, quality, lowEffort, histoBits, cacheBits, imageHisto, tmpHisto, symbols);

                        var L = new Vp8lClusterGpu.Layout(raw, w * h);
                        var refInts = ToRefInts(refs);
                        using var dRefs = acc.Allocate1D(refInts);
                        using var dW = acc.Allocate1D<int>(L.Ints);
                        using var dJob = Job(acc, w, h, cacheBits, histoBits);
                        dW.MemSetToZero();
                        for (int k = 0; k <= refs.Count / 200; k++) walkK(1, dRefs.View, dJob.View, dW.View, 200);
                        clearK(raw, dJob.View, dW.View);
                        addK(Math.Max(1, refs.Count), dRefs.View, dJob.View, dW.View);
                        costK(raw, dTables.View, dJob.View, dW.View);
                        copyK(1, dJob.View, dW.View, lowEffort ? 1 : 0);
                        copyUsedK(raw, dJob.View, dW.View);
                        // libwebp's branches on the device: the combine decision gates the bin combine and the stochastic start
                        decideK(1, dW.View, quality, lowEffort ? 1 : 0);
                        binK(1, dJob.View, dW.View, lowEffort ? 1 : 0);
                        binStartK(64, dJob.View, dW.View);
                        for (int k = 0; k <= raw / 50 + 1; k++)
                            combK(1, dTables.View, dJob.View, dW.View, quality, lowEffort ? 1 : 0, 50);
                        if (lowEffort) imgCostK(raw, dTables.View, dJob.View, dW.View);
                        int thresholdSize = (int)(1 + Vp8lEntropyGpu.DivRound((long)quality * quality * quality * (100 - 1), 100 * 100 * 100));
                        stStartK(1, dW.View, thresholdSize, lowEffort ? 1 : 0);
                        using var dCand = acc.Allocate1D<int>(Vp8lClusterGpu.CandBufferInts(raw));
                        int group = Vp8lEncoderGpu.WideGroupSize(acc);
                        for (int k = Vp8lClusterGpu.StochasticLaunches(raw, StochRounds, group); k > 0; k--)
                            stK(new KernelConfig(1, group), dTables.View, dJob.View, dW.View, dCand.View, StochRounds);
                        for (int k = Vp8lClusterGpu.GreedyLaunches(Math.Min(raw, thresholdSize), 1000); k > 0; k--)
                            grK(new KernelConfig(1, group), dTables.View, dJob.View, dW.View, dCand.View, 1000);
                        for (int first = 0; first < raw; first += 7) chooseK(raw, dTables.View, dJob.View, dW.View, first, 7);
                        fixK(1, dJob.View, dW.View);
                        remapClearK(raw, dJob.View, dW.View);
                        remapAddK(raw, dJob.View, dW.View);
                        acc.Synchronize();
                        var got = dW.GetAsArray1D();
                        string? diff = null;
                        if (got[Vp8lClusterGpu.ImageSizeIndex] != imageHisto.Size) diff = $"clusters {got[Vp8lClusterGpu.ImageSizeIndex]} vs {imageHisto.Size}";
                        for (int i = 0; i < raw && diff == null; i++)
                            if ((uint)got[L.Symbols + i] != symbols[i]) diff = $"symbol[{i}] {got[L.Symbols + i]} vs {symbols[i]}";
                        for (int c = 0; c < imageHisto.Size && diff == null; c++)
                        {
                            int hAt = got[L.ImagePtr + c];
                            var e = imageHisto.Histograms[c];
                            diff = CompareHisto(got, hAt, e);
                            for (int k = 0; k < 5 && diff == null; k++)
                            {
                                if (got[hAt + Vp8lEntropyGpu.HIsUsed + k] != e.IsUsed[k]) diff = $"cluster {c} is_used[{k}]";
                                else if (got[hAt + Vp8lEntropyGpu.HTrivial + k] != e.TrivialSymbol[k]) diff = $"cluster {c} trivial[{k}]";
                            }
                            if (diff != null) diff = $"cluster {c}: {diff}";
                        }
                        if (diff == null) ok++;
                        else Console.WriteLine($"{name} bits {histoBits} q{quality} low {lowEffort} ({raw} tiles): {diff}");
                    }
        }
        Console.WriteLine($"cluster: {ok} of {total} identical (VP8LGetHistoImageSymbols' symbols and clustered histograms)");
        return ok == total ? 0 : 1;
    }
    /// <summary>GetColorPalette, PaletteSort (default, minimize-delta, modified Zeng), ApplyPalette, EncodePalette's deltas.</summary>
    private static int Palette(Accelerator acc)
    {
        var bf = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public;
        var encType = typeof(Vp8lHuffman).Assembly.GetType("SpawnDev.Codecs.References.Images.WebP.Lossless.Vp8lEncoderReference", true)!;
        var palType = encType.GetNestedType("Palette", System.Reflection.BindingFlags.NonPublic)!;
        var getPal = palType.GetMethod("GetColorPalette", bf)!;
        var sortPal = palType.GetMethod("PaletteSort", bf)!;
        var applyPal = encType.GetMethod("ApplyPalette", bf)!;
        // the encoder's GetColorPalette: the parallel insert, then the one-thread finish
        var colorK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int, int, ArrayView<int>>(Vp8lPaletteGpu.ColorPaletteInsertKernel);
        var colorFinishK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPaletteGpu.ColorPaletteFinishKernel);
        var sortK = acc.LoadAutoGroupedStreamKernel<Index1D, int, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.PaletteSortKernel);
        using var dOn = On(acc);
        var idxK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.IdxMapKernel);
        var idxSK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.IdxMapSortedKernel);
        var coocK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.CoOccurrenceKernel);
        var applyK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.ApplyPaletteKernel);
        int ok = 0, total = 0;
        var pics = RefsPictures();
        // ALPH-like planes (green only: 0xff000000 | a << 8) and a few more palettes
        var rnd = new Random(1208);
        void AddPlane(string n, int w, int h, Func<int, int, int> a)
        {
            var px = new uint[w * h];
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) px[y * w + x] = 0xff000000u | ((uint)a(x, y) << 8);
            pics.Add((n, w, h, px));
        }
        AddPlane("mask_61x45", 61, 45, (x, y) => (x / 7 + y / 5) % 3 == 0 ? 255 : 0);
        AddPlane("alpha17_50x40", 50, 40, (x, y) => ((x + y) % 17) * 15);
        AddPlane("alpha40_64x48", 64, 48, (x, y) => ((x * 3 + y) % 40) * 6);
        AddPlane("alpha256_80x60", 80, 60, (x, y) => rnd.Next(256));
        // random RGB palettes: non-monotonous deltas (PaletteSortMinimizeDeltas reorders)
        foreach (int nc in new[] { 5, 12, 24, 200 })
        {
            var cols = Enumerable.Range(0, nc).Select(_ => 0xff000000u | (uint)rnd.Next(1 << 24)).ToArray();
            if (nc > 17) cols[3] = 0;   // a transparent black: the default sort moves it last
            var px = new uint[60 * 40];
            for (int i = 0; i < px.Length; i++) px[i] = cols[(i / 3 + i % 7) % nc];
            pics.Add(($"rgbpal{nc}_60x40", 60, 40, px));
        }
        foreach (var (name, w, h, argb) in pics)
        {
            int pix = w * h;
            var sorted = new uint[256];
            int n = (int)getPal.Invoke(null, new object[] { argb, w, h, w, sorted })!;
            using var dArgb = acc.Allocate1D(ToInts(argb));
            using var dScr = acc.Allocate1D<int>(2048);
            using var dPal = acc.Allocate1D<int>(Vp8lPaletteGpu.PalInts);
            dScr.MemSetToZero(); dPal.MemSetToZero();
            colorK(Vp8lPaletteGpu.PalThreads, dArgb.View, w, h, w, dScr.View);
            colorFinishK(1, dScr.View, dPal.View);
            acc.Synchronize();
            var gp = dPal.GetAsArray1D();
            total++;
            string? diff = gp[Vp8lPaletteGpu.PCount] != n ? $"count {gp[Vp8lPaletteGpu.PCount]} vs {n}" : null;
            for (int i = 0; i < n && n <= 256 && diff == null; i++) if ((uint)gp[Vp8lPaletteGpu.PSorted + i] != sorted[i]) diff = $"sorted[{i}]";
            if (diff == null) ok++; else Console.WriteLine($"{name}: color palette {diff}");
            if (diff != null || n > 256) continue;
            // enc->palette persists across libwebp's crunch configs (a 1-color modified-Zeng sort writes nothing)
            var palette = new uint[256];
            foreach (int method in new[] { Vp8lPaletteGpu.SortedDefault, Vp8lPaletteGpu.MinimizeDelta, Vp8lPaletteGpu.ModifiedZeng })
            {
                total++;
                sortPal.Invoke(null, new object[] { method, argb, w, h, sorted, n, palette });
                using var dCooc = acc.Allocate1D<int>(Math.Max(1, n * n));
                using var dSc = acc.Allocate1D<int>(768);
                dCooc.MemSetToZero();
                if (method == Vp8lPaletteGpu.ModifiedZeng)
                {
                    idxSK(256, dPal.View, dOn.View, 0);
                    coocK(pix, dArgb.View, w, h, dPal.View, dCooc.View, dOn.View, 0);
                }
                sortK(1, method, dPal.View, dCooc.View, dSc.View, dOn.View, 0);
                idxK(256, dPal.View, dOn.View, 0);
                int xbits = Vp8lPaletteGpu.XBits(n);
                int dw = Vp8lStoreGpu.SubSampleSize(w, xbits);
                using var dDst = acc.Allocate1D<int>(dw * h);
                applyK(w * h, dArgb.View, w, h, dPal.View, dDst.View, dOn.View, 0);
                acc.Synchronize();
                gp = dPal.GetAsArray1D();
                string? d2 = null;
                for (int i = 0; i < n && d2 == null; i++) if ((uint)gp[Vp8lPaletteGpu.PPalette + i] != palette[i]) d2 = $"palette[{i}] {(uint)gp[Vp8lPaletteGpu.PPalette + i]:x} vs {palette[i]:x}";
                if (d2 == null)
                {
                    var expect = new uint[dw * h];
                    applyPal.Invoke(null, new object[] { argb, w, expect, dw, palette, n, w, h, xbits });
                    var got = dDst.GetAsArray1D();
                    for (int i = 0; i < expect.Length && d2 == null; i++) if ((uint)got[i] != expect[i]) d2 = $"packed[{i}] {(uint)got[i]:x} vs {expect[i]:x}";
                }
                if (d2 == null) ok++;
                else Console.WriteLine($"{name} sort {method}: {d2}");
            }
        }
        Console.WriteLine($"palette: {ok} of {total} identical (GetColorPalette, PaletteSort x 3, ApplyPalette + bundling)");
        return ok == total ? 0 : 1;
    }
    /// <summary>AnalyzeEntropy (choice + red/blue flag), VP8LOptimizeSampling, VP8LSubtractGreenFromBlueAndRed.</summary>
    private static int Analyze(Accelerator acc)
    {
        var bf = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public;
        var encType = typeof(Vp8lHuffman).Assembly.GetType("SpawnDev.Codecs.References.Images.WebP.Lossless.Vp8lEncoderReference", true)!;
        var analyze = encType.GetMethod("AnalyzeEntropy", bf)!;
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var dTables = acc.Allocate1D(tables);
        var histoK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int, int, ArrayView<int>>(Vp8lAnalyzeGpu.HistoKernel);
        var chooseK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lAnalyzeGpu.ChooseKernel);
        var sgK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lAnalyzeGpu.SubtractGreenKernel);
        using var dOnSg = On(acc);
        var osK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>>(Vp8lAnalyzeGpu.OptimizeSamplingKernel);
        int ok = 0, total = 0;
        foreach (var (name, w, h, argb) in RefsPictures())
        {
            using var dArgb = acc.Allocate1D(ToInts(argb));
            using var dH = acc.Allocate1D<int>(Vp8lAnalyzeGpu.HistoInts);
            using var dR = acc.Allocate1D<int>(Vp8lAnalyzeGpu.ResultInts);
            foreach (var (usePal, palSize) in new[] { (false, 0), (true, 16), (true, 40), (true, 256) })
                foreach (int tb in new[] { 2, 4, 6 })
                {
                    total++;
                    var args = new object[] { argb, w, h, w, usePal, palSize, tb, 0, false };
                    analyze.Invoke(null, args);
                    dH.MemSetToZero();
                    histoK(w * h, dArgb.View, w, h, w, dH.View);
                    // the palette count as GetColorPalette leaves it (257: no palette), the transform bits in the record
                    var palInts = new int[Vp8lPaletteGpu.PalInts];
                    palInts[Vp8lPaletteGpu.PCount] = usePal ? palSize : Vp8lPaletteGpu.MaxPaletteSize + 1;
                    using var dPalC = acc.Allocate1D(palInts);
                    using var dJobC = Job(acc, w, h, bits: tb);
                    chooseK(1, dTables.View, dH.View, dPalC.View, dJobC.View, dR.View);
                    acc.Synchronize();
                    var r = dR.GetAsArray1D();
                    if (r[0] == (int)args[7] && (r[1] != 0) == (bool)args[8]) ok++;
                    else Console.WriteLine($"{name} pal {usePal}/{palSize} tb {tb}: analyze ({r[0]}, {r[1]}) vs ({args[7]}, {args[8]})");
                }
            // subtract green
            total++;
            var sg = (uint[])argb.Clone();
            Vp8lDsp.SubtractGreenFromBlueAndRed(sg, sg.Length);
            using (var dS = acc.Allocate1D(ToInts(argb)))
            {
                sgK(argb.Length, dS.View, dOnSg.View, 0);
                acc.Synchronize();
                var got = dS.GetAsArray1D();
                bool same = true;
                for (int i = 0; i < sg.Length && same; i++) same = (uint)got[i] == sg[i];
                if (same) ok++; else Console.WriteLine($"{name}: subtract green differs");
            }
        }
        // VP8LOptimizeSampling on sub-images with uniform blocks of several sizes
        var rnd = new Random(1208);
        foreach (int fw in new[] { 64, 100, 37 })
            foreach (int fh in new[] { 48, 13 })
                foreach (int bits in new[] { 2, 3 })
                    foreach (int block in new[] { 1, 2, 4, 8 })
                    {
                        total++;
                        int iw = Vp8lStoreGpu.SubSampleSize(fw, bits), ih = Vp8lStoreGpu.SubSampleSize(fh, bits);
                        var img = new uint[iw * ih];
                        for (int y = 0; y < ih; y++) for (int x = 0; x < iw; x++) img[y * iw + x] = (uint)((x / block) * 7 + (y / block) * 13) | 0xff000000u;
                        if (block == 4) img[iw * ih / 2] ^= 1;   // a broken block
                        var refImg = (uint[])img.Clone();
                        Vp8lPredictor.OptimizeSampling(refImg, fw, fh, bits, 9, out int refBits);
                        using var dI = acc.Allocate1D(ToInts(img));
                        using var dB = acc.Allocate1D<int>(1);
                        using var dJobO = Job(acc, fw, fh, bits: bits);
                        osK(1, dI.View, dJobO.View, 9, dB.View);
                        acc.Synchronize();
                        var gi = dI.GetAsArray1D();
                        int gb = dB.GetAsArray1D()[0];
                        string? d = gb != refBits ? $"bits {gb} vs {refBits}" : null;
                        int n = Vp8lStoreGpu.SubSampleSize(fw, refBits) * Vp8lStoreGpu.SubSampleSize(fh, refBits);
                        for (int i = 0; i < n && d == null; i++) if ((uint)gi[i] != refImg[i]) d = $"image[{i}]";
                        if (d == null) ok++; else Console.WriteLine($"optimize sampling {fw}x{fh} bits {bits} block {block}: {d}");
                    }
        Console.WriteLine($"analyze: {ok} of {total} identical (AnalyzeEntropy, subtract green, VP8LOptimizeSampling)");
        return ok == total ? 0 : 1;
    }
    /// <summary>VP8LResidualImage (modes image, chosen bits, residuals) against the reference's.</summary>
    private static int Predictor(Accelerator acc)
    {
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var dTables = acc.Allocate1D(tables);
        var startK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.SearchStartKernel);
        var searchK = acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int, int>(Vp8lPredictorGpu.SearchGroupKernel);
        using var dCosts = acc.Allocate1D<long>(Vp8lPredictorGpu.SearchCostsLongs);
        // VP8L_SEARCH=serial: the single-thread search (fast on the CPU accelerator, whose group barriers are emulated)
        bool serialSearch = Environment.GetEnvironmentVariable("VP8L_SEARCH") == "serial";
        var searchSerialK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lPredictorGpu.SearchKernel);
        var chooseK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.ChooseKernel);
        var lowK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.LowEffortModesKernel);
        var bitsK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.BestBitsKernel);
        var copyStartK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.CopyStartKernel);
        var copyK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lPredictorGpu.CopyKernel);
        var parK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lPredictorGpu.ResidualsParallelKernel);
        var pics = RefsPictures().Where(p => p.W * p.H >= 16 && p.W * p.H <= 50000).ToList();
        // transparent variants: alpha 0 regions with RGB noise under them (the non-exact cleanup), soft alpha
        var rnd = new Random(1208);
        foreach (var (name, w, h, argb) in pics.Where(p => p.Name.StartsWith("photo") || p.Name.StartsWith("apple")).ToList())
        {
            var t = (uint[])argb.Clone();
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
            {
                int i = y * w + x;
                if ((x / 9 + y / 7) % 3 == 0) t[i] = (uint)rnd.Next(1 << 24);                         // alpha 0, RGB noise
                else if ((x + y) % 5 == 0) t[i] = (t[i] & 0x00ffffffu) | ((uint)rnd.Next(1, 255) << 24); // soft alpha
            }
            pics.Add((name + "_trans", w, h, t));
        }
        int ok = 0, total = 0;
        foreach (var (name, w, h, argb) in pics)
        {
            foreach (var (minB, maxB) in new[] { (3, 3), (4, 4), (2, 4), (2, 5) })
                foreach (bool lowEffort in new[] { false, true })
                    foreach (bool exact in new[] { true, false })
                        foreach (int nl in new[] { 100, 60, 20 })
                            foreach (bool sg in new[] { false, true })
                            {
                                if (lowEffort && (nl != 100 || minB != maxB)) continue;
                                if (exact && nl != 100) continue;   // libwebp's near-lossless runs without exact
                                total++;
                                var refArgb = (uint[])argb.Clone();
                                var refImage = new uint[Vp8lStoreGpu.SubSampleSize(w, minB) * Vp8lStoreGpu.SubSampleSize(h, minB)];
                                Vp8lPredictor.ResidualImage(w, h, minB, maxB, lowEffort, refArgb, refImage, nl, exact, sg, out int refBits);

                                var l = new Vp8lPredictorGpu.Layout(w, h, minB, maxB);
                                int maxQ = 1 << Vp8lDsp.NearLosslessBits(nl);
                                using var dArgb = acc.Allocate1D(ToInts(argb));
                                using var dPw = acc.Allocate1D<int>(l.Ints);
                                using var dJob = Job(acc, w, h, bits: maxB, minBits: minB, maxQuant: maxQ, flags: sg ? Vp8lJob.FlagSubGreen : 0);
                                using var dImg = acc.Allocate1D<int>(refImage.Length);
                                using var dBits = acc.Allocate1D<int>(1);
                                dPw.MemSetToZero();
                                if (lowEffort)
                                {
                                    int n = Vp8lStoreGpu.SubSampleSize(w, maxB) * Vp8lStoreGpu.SubSampleSize(h, maxB);
                                    lowK(n, dImg.View, dPw.View, dJob.View);
                                }
                                else
                                {
                                    startK(1, dPw.View, dJob.View);
                                    int tiles = Vp8lStoreGpu.SubSampleSize(w, minB) * Vp8lStoreGpu.SubSampleSize(h, minB);
                                    for (int k = 0; k <= tiles / 13 + 1; k++)
                                        {
                                            if (serialSearch) searchSerialK(1, dTables.View, dArgb.View, dPw.View, dJob.View, exact ? 1 : 0, 13);
                                            else searchK(new KernelConfig(1, Vp8lEncoderGpu.WideGroupSize(acc)), dTables.View, dArgb.View, dPw.View, dCosts.View, dJob.View, exact ? 1 : 0, 13 * (Vp8lPredictorGpu.SearchTileWork + (1 << (2 * minB))));
                                        }
                                    chooseK(1, dTables.View, dPw.View, dJob.View, dImg.View);
                                }
                                if (lowEffort || (exact && maxQ == 1))
                                {
                                    // no source rewrites: one thread a pixel
                                    using var dRes = acc.Allocate1D<int>(w * h);
                                    parK(w * h, dArgb.View, dRes.View, dImg.View, dPw.View, dJob.View, lowEffort ? 1 : 0);
                                    dRes.View.CopyTo(dArgb.View.SubView(0, w * h));
                                    acc.Synchronize();
                                }
                                else
                                {
                                    copyStartK(1, dPw.View, dJob.View);
                                    for (int k = 0; k <= h / 5 + 1; k++)
                                        copyK(1, dArgb.View, dPw.View, dImg.View, dJob.View, exact ? 1 : 0, 5);
                                }
                                bitsK(1, dPw.View, dBits.View);
                                acc.Synchronize();
                                int gotBits = dBits.GetAsArray1D()[0];
                                string? diff = gotBits != refBits ? $"bits {gotBits} vs {refBits}" : null;
                                if (diff == null)
                                {
                                    var gi = dImg.GetAsArray1D();
                                    int n = Vp8lStoreGpu.SubSampleSize(w, refBits) * Vp8lStoreGpu.SubSampleSize(h, refBits);
                                    for (int i = 0; i < n && diff == null; i++) if ((uint)gi[i] != refImage[i]) diff = $"mode[{i}] {(gi[i] >> 8) & 0xff} vs {(refImage[i] >> 8) & 0xff}";
                                }
                                if (diff == null)
                                {
                                    var ga = dArgb.GetAsArray1D();
                                    for (int i = 0; i < refArgb.Length && diff == null; i++) if ((uint)ga[i] != refArgb[i]) diff = $"residual[{i}] {(uint)ga[i]:x} vs {refArgb[i]:x}";
                                }
                                if (diff == null) ok++;
                                else Console.WriteLine($"{name} bits {minB}..{maxB} low {lowEffort} exact {exact} nl {nl} sg {sg}: {diff}");
                            }
        }
        Console.WriteLine($"predictor: {ok} of {total} identical (VP8LResidualImage: bits, modes, residuals)");
        return ok == total ? 0 : 1;
    }
    /// <summary>VP8LColorSpaceTransform (multipliers image, chosen bits, transformed pixels) against the reference's.</summary>
    private static int CrossColor(Accelerator acc)
    {
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var dTables = acc.Allocate1D(tables);
        var txK = acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lCrossColorGpu.TransformGroupKernel);
        var osK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>>(Vp8lAnalyzeGpu.OptimizeSamplingKernel);
        int ok = 0, total = 0;
        foreach (var (name, w, h, argb0) in RefsPictures().Where(p => p.W * p.H >= 16 && p.W * p.H <= 50000 &&
            (Environment.GetEnvironmentVariable("VP8L_ONLY") is not string only || only.Split(',').Contains(p.Name))))
        {
            // the transform runs on the predictor's residuals in libwebp; the raw pictures (and their subtract-green
            // versions) exercise it as well
            foreach (bool sg in new[] { false, true })
            {
                var argb = (uint[])argb0.Clone();
                if (sg) Vp8lDsp.SubtractGreenFromBlueAndRed(argb, argb.Length);
                foreach (int bits in new[] { 2, 3, 5 })
                    foreach (int quality in new[] { 10, 30, 75, 100 })
                    {
                        total++;
                        var refArgb = (uint[])argb.Clone();
                        var refImage = new uint[Vp8lStoreGpu.SubSampleSize(w, bits) * Vp8lStoreGpu.SubSampleSize(h, bits)];
                        Vp8lPredictor.ColorSpaceTransform(w, h, bits, quality, refArgb, refImage, out int refBits);
                        using var dArgb = acc.Allocate1D(ToInts(argb));
                        using var dImg = acc.Allocate1D<int>(refImage.Length);
                        using var dSt = acc.Allocate1D<int>(Vp8lCrossColorGpu.StateInts);
                        using var dJobX = Job(acc, w, h, bits: bits);
                        using var dBits = acc.Allocate1D<int>(1);
                        dSt.MemSetToZero();
                        for (int k = 0; k <= refImage.Length / 7 + 1; k++)
                            txK(new KernelConfig(1, Vp8lEncoderGpu.WideGroupSize(acc)), dTables.View, dArgb.View, dImg.View, dSt.View, dJobX.View, quality, 7);
                        osK(1, dImg.View, dJobX.View, Vp8lPredictorGpu.MaxTransformBits, dBits.View);
                        acc.Synchronize();
                        int gotBits = dBits.GetAsArray1D()[0];
                        string? diff = gotBits != refBits ? $"bits {gotBits} vs {refBits}" : null;
                        if (diff == null)
                        {
                            var gi = dImg.GetAsArray1D();
                            int n = Vp8lStoreGpu.SubSampleSize(w, refBits) * Vp8lStoreGpu.SubSampleSize(h, refBits);
                            for (int i = 0; i < n && diff == null; i++) if ((uint)gi[i] != refImage[i]) diff = $"code[{i}] {(uint)gi[i]:x} vs {refImage[i]:x}";
                        }
                        if (diff == null)
                        {
                            var ga = dArgb.GetAsArray1D();
                            for (int i = 0; i < refArgb.Length && diff == null; i++) if ((uint)ga[i] != refArgb[i]) diff = $"pixel[{i}] {(uint)ga[i]:x} vs {refArgb[i]:x}";
                        }
                        if (diff == null) ok++;
                        else Console.WriteLine($"{name} sg {sg} bits {bits} q {quality}: {diff}");
                    }
            }
        }
        Console.WriteLine($"crosscolor: {ok} of {total} identical (VP8LColorSpaceTransform: bits, multipliers, pixels)");
        return ok == total ? 0 : 1;
    }
    /// <summary>VP8ApplyNearLossless against the reference's (every near_lossless quality below 100).</summary>
    private static int NearLosslessPre(Accelerator acc)
    {
        var passK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int, int, int, ArrayView<int>, int>(Vp8lNearLosslessGpu.PassKernel);
        using var dOnNl = On(acc);
        var pics = RefsPictures();
        // smooth gradients with noise (IsSmooth both ways at every limit), a tall narrow and a 2-row picture
        var rnd = new Random(1208);
        foreach (var (w, h) in new[] { (100, 70), (1, 80), (90, 2), (64, 3) })
        {
            var g = new uint[w * h];
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
            {
                int n = rnd.Next(4) == 0 ? rnd.Next(-40, 40) : rnd.Next(-3, 4);
                uint c(int v) => (uint)Math.Clamp(v + n, 0, 255);
                g[y * w + x] = (c(200 + x / 8) << 24) | (c(x * 2) << 16) | (c(y * 3) << 8) | c(x + y);
            }
            pics.Add(($"gradient_{w}x{h}", w, h, g));
        }
        int ok = 0, total = 0;
        foreach (var (name, w, h, argb) in pics)
            foreach (int q in new[] { 0, 20, 40, 60, 80, 99 })
            {
                total++;
                var refDst = new uint[w * h];
                Vp8lNearLossless.ApplyNearLossless(argb, w, h, q, refDst);
                int limitBits = Vp8lDsp.NearLosslessBits(q);
                using var dA = acc.Allocate1D(ToInts(argb));
                using var dB = acc.Allocate1D<int>(w * h);
                var src = dA; var dst = dB;
                for (int bits = limitBits; bits >= 1; bits--)
                {
                    passK(w * h, src.View, dst.View, w, h, bits, dOnNl.View, 0);
                    (src, dst) = (dst, src);
                }
                acc.Synchronize();
                var got = src.GetAsArray1D();
                string? diff = null;
                for (int i = 0; i < refDst.Length && diff == null; i++) if ((uint)got[i] != refDst[i]) diff = $"pixel[{i}] {(uint)got[i]:x} vs {refDst[i]:x}";
                if (diff == null) ok++; else Console.WriteLine($"{name} q {q}: {diff}");
            }
        Console.WriteLine($"nearlossless: {ok} of {total} identical (VP8ApplyNearLossless)");
        return ok == total ? 0 : 1;
    }
    /// <summary>QuantizeLevels (alpha_quality below 100) and the ALPH filters + green dispatch against the reference's.</summary>
    private static int AlphaPre(Accelerator acc)
    {
        var bf = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static;
        var quant = typeof(Vp8lAlphaEncoderReference).GetMethod("QuantizeLevels", bf)!;
        var filt = typeof(Vp8lAlphaEncoderReference).GetMethod("ApplyFilter", bf)!;
        var widenK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(Vp8lAlphaGpu.WidenKernel);
        var countK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lAlphaGpu.QuantCountKernel);
        var quantK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<double>, int, int>(Vp8lAlphaGpu.QuantizeKernel);
        var remapK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lAlphaGpu.QuantRemapKernel);
        var filterK = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lAlphaGpu.FilterToGreenKernel);
        // planes: every picture's alpha, green and red channels, plus a smooth ramp with a few outliers
        var planes = new List<(string, int, int, byte[])>();
        foreach (var (name, w, h, argb) in RefsPictures())
            foreach (var (ch, sh) in new[] { ("a", 24), ("g", 8), ("r", 16) })
                planes.Add(($"{name}.{ch}", w, h, argb.Select(p => (byte)(p >> sh)).ToArray()));
        var rnd = new Random(1208);
        var ramp = new byte[97 * 41];
        for (int i = 0; i < ramp.Length; i++) ramp[i] = rnd.Next(30) == 0 ? (byte)rnd.Next(256) : (byte)(40 + (i % 97) + (i / 97) / 3);
        planes.Add(("ramp_97x41", 97, 41, ramp));
        int ok = 0, total = 0;
        foreach (var (name, w, h, plane) in planes)
        {
            foreach (int quality in new[] { 100, 0, 10, 35, 50, 70, 71, 80, 90, 99 })
            {
                var refPlane = (byte[])plane.Clone();
                if (quality < 100)
                {
                    int levels = (quality <= 70) ? (2 + quality / 5) : (16 + (quality - 70) * 8);
                    quant.Invoke(null, new object[] { refPlane, w, h, levels, 0UL });
                }
                using var dB = acc.Allocate1D(plane);
                using var dP = acc.Allocate1D<int>(w * h);
                using var dQ = acc.Allocate1D<int>(Vp8lAlphaGpu.QuantInts);
                using var dD = acc.Allocate1D<double>(Vp8lAlphaGpu.QuantDoubles);
                using var dArgb = acc.Allocate1D<int>(w * h);
                using var dF = acc.Allocate1D<int>(w * h);
                widenK(w * h, dB.View, dP.View);
                if (quality < 100)
                {
                    int levels = (quality <= 70) ? (2 + quality / 5) : (16 + (quality - 70) * 8);
                    dQ.MemSetToZero();
                    countK(w * h, dP.View, dQ.View);
                    quantK(1, dQ.View, dD.View, w * h, levels);
                    remapK(w * h, dP.View, dQ.View);
                }
                acc.Synchronize();
                total++;
                var gp = dP.GetAsArray1D();
                string? diff = null;
                for (int i = 0; i < refPlane.Length && diff == null; i++) if (gp[i] != refPlane[i]) diff = $"sample[{i}] {gp[i]} vs {refPlane[i]}";
                if (diff == null) ok++; else Console.WriteLine($"{name} q {quality}: quantize {diff}");
                if (quality != 100 && quality != 50) continue;
                for (int filter = 0; filter < 4; filter++)
                {
                    total++;
                    var refF = (byte[])refPlane.Clone();
                    if (filter != 0) { refF = new byte[w * h]; filt.Invoke(null, new object[] { filter, refPlane, w, h, w, refF }); }
                    filterK(w * h, dP.View, dArgb.View, dF.View, w, filter);
                    acc.Synchronize();
                    var ga = dArgb.GetAsArray1D();
                    var gf = dF.GetAsArray1D();
                    string? fd = null;
                    for (int i = 0; i < refF.Length && fd == null; i++)
                        if (gf[i] != refF[i] || ga[i] != refF[i] << 8) fd = $"sample[{i}] {gf[i]} / {ga[i]:x} vs {refF[i]}";
                    if (fd == null) ok++; else Console.WriteLine($"{name} q {quality} filter {filter}: {fd}");
                }
            }
        }
        Console.WriteLine($"alpha: {ok} of {total} identical (QuantizeLevels, ALPH filters + green dispatch)");
        return ok == total ? 0 : 1;
    }
    /// <summary>
    /// `encode [name filter|-] [configs|-]`: the library encoder (Vp8lEncoderGpu) against the reference's
    /// VP8LEncodeStream on the stage pictures (+ transparent variants) over methods, qualities, near-lossless and exact.
    /// `encode-fixtures [name filter|-] [method|-]`: the harness with the VP8L header + RIFF wrapper against libwebp 1.6.0's
    /// files (TestData/WebPLosslessLibwebp).
    /// </summary>
    private static int Encode(Accelerator acc, string? filter, string? configFilter)
    {
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var h = Vp8lEncoderGpu.CreateAsync(acc, tables).GetAwaiter().GetResult();
        var pics = RefsPictures();
        var rnd = new Random(1208);
        foreach (var (name, w, hh, argb) in pics.Where(p => p.Name.StartsWith("photo")).ToList())
        {
            var t = (uint[])argb.Clone();
            for (int y = 0; y < hh; y++) for (int x = 0; x < w; x++)
            {
                int i = y * w + x;
                if ((x / 9 + y / 7) % 3 == 0) t[i] = 0;                                                   // transparent (replaced)
                else if ((x + y) % 5 == 0) t[i] = (t[i] & 0x00ffffffu) | ((uint)rnd.Next(1, 255) << 24);  // soft alpha
            }
            pics.Add((name + "_trans", w, hh, t));
        }
        var configs = new List<(string Name, float Q, int M, int Nl, bool Exact)>
        {
            ("m0", 0, 0, 100, false), ("m1q20", 20, 1, 100, false), ("m2q25", 25, 2, 100, false), ("m3q50", 50, 3, 100, false),
            ("m4q75", 75, 4, 100, false), ("m5q90", 90, 5, 100, false), ("m6q100", 100, 6, 100, false), ("m4q100", 100, 4, 100, true),
            ("m6q75", 75, 6, 100, true), ("m4nl60", 75, 4, 60, false), ("m5nl20", 80, 5, 20, false), ("m1nl80", 30, 1, 80, true),
        };
        int ok = 0, total = 0;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        foreach (var (name, w, hh, argb) in pics)
        {
            if (filter != null && !name.Contains(filter)) continue;
            foreach (var c in configs)
            {
                if (configFilter != null && !configFilter.Split(',').Contains(c.Name)) continue;
                total++;
                var bw = new Vp8lBitWriter();
                Vp8lEncoderReference.EncodeStream(c.Q, c.M, c.Nl, c.Exact, w, hh, argb, bw);
                byte[] expected = bw.Finish();
                string result;
                try
                {
                    byte[] got = h.EncodeStream(argb, w, hh, c.Q, c.M, c.Nl, c.Exact, Array.Empty<(int, int)>());
                    int diff = -1;
                    for (int i = 0; i < Math.Min(got.Length, expected.Length) && diff < 0; i++) if (got[i] != expected[i]) diff = i;
                    if (diff < 0 && got.Length != expected.Length) diff = Math.Min(got.Length, expected.Length);
                    if (diff < 0) { ok++; result = $"identical ({got.Length} bytes)"; }
                    else result = $"DIFF at byte {diff} (ours {got.Length} bytes, reference {expected.Length})";
                }
                catch (Exception ex) { result = $"EXCEPTION {ex.GetType().Name}: {ex.Message}"; }
                Console.WriteLine($"{name} {c.Name}: {result}");
            }
        }
        foreach (var line in Vp8lEncoderGpu.ProfileLines()) Console.WriteLine(line);
        Console.WriteLine($"encode: {ok} of {total} streams identical with the reference's VP8LEncodeStream ({sw.Elapsed.TotalSeconds:F1} s)");
        return ok == total ? 0 : 1;
    }
    /// <summary>`encode-fixtures [name filter|-] [method|-]`: whole .webp files against libwebp 1.6.0's (WebPLosslessLibwebp).</summary>
    /// <summary>
    /// The public options routing to the libwebp-exact encoder, on a few fixtures: WebPLosslessEncoderGpu with
    /// WebPEncodeOptions.Method (plain: the whole file equals cwebp's; with EXIF: VP8X, EXIF, the same VP8L chunk) and
    /// EncodeAlphaAsync with WebPAlphaEncodeOptions.Method / AlphaQuality. The unit tests
    /// (WebPLosslessEncoderGpu_MethodOption_MatchesLibwebp, _AlphaMethodOption_MatchesLibwebp) run larger samples.
    /// </summary>
    private static int Api(Accelerator acc)
    {
        string root = Path.Combine(FindRepoRoot(), "SpawnDev.Codecs.Demo.Shared", "TestData");
        // VP8L_REPLAY_PROFILE=1: the public per-stage profile of the libwebp-exact path (WebPLosslessEncoderGpu.LibwebpProfiling)
        bool profile = Environment.GetEnvironmentVariable("VP8L_REPLAY_PROFILE") == "1";
        WebPLosslessEncoderGpu.LibwebpProfiling = profile;
        WebPLosslessEncoderGpu.LibwebpProfileReset();
        using var enc = new WebPLosslessEncoderGpu(acc);
        int ok = 0, total = 0;
        var exif = new byte[] { (byte)'I', (byte)'I', 42, 0, 8, 0, 0, 0, 0, 0, 0 };
        string dir = Path.Combine(root, "WebPLosslessLibwebp");
        foreach (var line in File.ReadAllLines(Path.Combine(dir, "manifest.tsv")))
        {
            var f = line.Split('\t');
            if (f.Length < 8 || !(f[0] is "pal16_64x40_q75_m2" or "gray_70x50_q74p9_m2" or "photoa_80x60_q75_m4_nl60")) continue;
            int w = int.Parse(f[2]), h = int.Parse(f[3]);
            var rgba = Gunzip(File.ReadAllBytes(Path.Combine(dir, f[1] + ".rgba.gz")));
            var expected = File.ReadAllBytes(Path.Combine(dir, f[0] + ".webp"));
            var o = new WebPEncodeOptions
            {
                Quality = float.Parse(f[4], System.Globalization.CultureInfo.InvariantCulture),
                Method = int.Parse(f[5]),
                Exact = f[6] == "1",
                NearLossless = int.Parse(f[7]),
            };
            var file = enc.EncodeAsync(rgba.AsMemory(0, 4 * w * h), w, h, o).GetAwaiter().GetResult();
            bool same = file.AsSpan().SequenceEqual(expected);
            o.Exif = exif;
            var ext = enc.EncodeAsync(rgba.AsMemory(0, 4 * w * h), w, h, o).GetAwaiter().GetResult();
            // VP8X (18) then VP8L: its payload must equal cwebp's (from byte 20 of the plain file)
            int vp8lAt = 12 + 18;
            int len = BitConverter.ToInt32(ext, vp8lAt + 4);
            bool extOk = System.Text.Encoding.ASCII.GetString(ext, 12, 4) == "VP8X" && (ext[20] & 0x08) != 0
                && System.Text.Encoding.ASCII.GetString(ext, vp8lAt, 4) == "VP8L"
                && len == BitConverter.ToInt32(expected, 16) && ext.AsSpan(vp8lAt + 8, len).SequenceEqual(expected.AsSpan(20, len));
            Console.WriteLine($"  {f[0]}: file {(same ? "identical" : $"DIFFERS ({file.Length} vs {expected.Length})")}, +EXIF {(extOk ? "ok" : "WRONG")}");
            total += 2;
            ok += (same ? 1 : 0) + (extOk ? 1 : 0);
            if (f[0] == "photoa_80x60_q75_m4_nl60")
            {
                // explicit frames: two ANMF frames of this image, each frame's VP8L chunk = cwebp's
                var ao = new SpawnDev.Codecs.Images.WebP.WebPAnimationEncodeOptions { Quality = o.Quality, Method = o.Method, Exact = o.Exact, NearLossless = o.NearLossless };
                var infos = new[]
                {
                    new SpawnDev.Codecs.Images.ImageFrameInfo(0, 0, 0, w, h, 40, SpawnDev.Codecs.Images.FrameDispose.None, SpawnDev.Codecs.Images.FrameBlend.Source),
                    new SpawnDev.Codecs.Images.ImageFrameInfo(1, 0, 0, w, h, 40, SpawnDev.Codecs.Images.FrameDispose.None, SpawnDev.Codecs.Images.FrameBlend.Over),
                };
                using var dFrame = acc.Allocate1D(rgba.AsSpan(0, 4 * w * h).ToArray());
                using var dAnim = acc.Allocate1D<byte>(WebPLosslessEncoderGpu.GetMaxAnimationEncodedSize(infos, ao));
                int alen = enc.EncodeAnimationAsync(new[] { dFrame.View, dFrame.View }, infos, w, h, dAnim.View, ao).GetAwaiter().GetResult();
                var anim = dAnim.GetAsArray1D().AsSpan(0, alen).ToArray();
                int frameOk = 0, anmf = 0;
                int want = BitConverter.ToInt32(expected, 16);
                for (int p = 12; p + 8 <= anim.Length;)
                {
                    string cc = System.Text.Encoding.ASCII.GetString(anim, p, 4);
                    int clen = BitConverter.ToInt32(anim, p + 4);
                    if (cc == "ANMF")
                    {
                        anmf++;
                        int q = p + 8 + 16;   // the frame's image chunk
                        if (System.Text.Encoding.ASCII.GetString(anim, q, 4) == "VP8L" && BitConverter.ToInt32(anim, q + 4) == want
                            && anim.AsSpan(q + 8, want).SequenceEqual(expected.AsSpan(20, want))) frameOk++;
                    }
                    p += 8 + clen + (clen & 1);
                }
                bool animOk = anmf == 2 && frameOk == 2;
                Console.WriteLine($"  {f[0]} as a 2-frame animation: {(animOk ? "both frames' VP8L identical" : $"WRONG ({anmf} ANMF, {frameOk} identical)")}");
                total++;
                ok += animOk ? 1 : 0;
            }
        }
        foreach (var (sub, opts) in new[] { ("WebPAlphLibwebp", false), ("WebPAlphOptionsLibwebp", true) })
        {
            string ad = Path.Combine(root, sub);
            int n = 0;
            foreach (var line in File.ReadAllLines(Path.Combine(ad, "manifest.tsv")))
            {
                var f = line.Split('\t');
                if (f[0] != "mask_61x45") continue;
                int w = int.Parse(f[1]), h = int.Parse(f[2]), m = int.Parse(f[3]);
                int q = opts ? int.Parse(f[4]) : 100, flt = opts ? int.Parse(f[5]) : 1, c = opts ? int.Parse(f[6]) : 1;
                if (opts && !((q < 100 && flt == 2) || (q == 100 && flt == 0 && c == 0))) continue;
                if (n++ >= 3) break;
                var plane = Gunzip(File.ReadAllBytes(Path.Combine(ad, f[0] + ".alpha8.gz")));
                string pn = opts ? $"{f[0]}_m{m}_q{q}_f{flt}_c{c}" : $"{f[0]}_m{m}";
                var expected = File.ReadAllBytes(Path.Combine(ad, pn + ".alph"));
                using var dPlane = acc.Allocate1D(plane.AsSpan(0, w * h).ToArray());
                using var dOut = acc.Allocate1D<byte>(WebPLosslessEncoderGpu.GetMaxAlphaEncodedSize(w, h));
                var ao = new WebPAlphaEncodeOptions
                {
                    Method = m, AlphaQuality = q, Compress = c == 1,
                    Filter = flt == 0 ? WebPAlphaFilter.None : flt == 1 ? WebPAlphaFilter.Fast : WebPAlphaFilter.Auto,
                };
                int got = enc.EncodeAlphaAsync(dPlane.View, w, h, dOut.View, ao).GetAwaiter().GetResult();
                bool same = got == expected.Length && dOut.GetAsArray1D().AsSpan(0, got).SequenceEqual(expected);
                Console.WriteLine($"  ALPH {pn}: {(same ? "identical" : $"DIFFERS ({got} vs {expected.Length})")}");
                total++;
                ok += same ? 1 : 0;
            }
        }
        Console.WriteLine($"api: {ok} of {total} identical with libwebp 1.6.0 through the public options");
        if (profile) foreach (var line in WebPLosslessEncoderGpu.LibwebpProfileLines()) Console.WriteLine(line);
        return ok == total ? 0 : 1;
    }

    private static int EncodeFixtures(Accelerator acc, string? filter, int methodFilter)
    {
        string dir = Path.Combine(FindRepoRoot(), "SpawnDev.Codecs.Demo.Shared", "TestData", "WebPLosslessLibwebp");
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var h = Vp8lEncoderGpu.CreateAsync(acc, tables).GetAwaiter().GetResult();
        var sources = new Dictionary<string, byte[]>();
        var perMethodTotal = new int[7];
        var perMethodOk = new int[7];
        int ok = 0, total = 0;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        foreach (var line in File.ReadAllLines(Path.Combine(dir, "manifest.tsv")))
        {
            if (line.Length == 0) continue;
            var f = line.Split('\t');
            string name = f[0], source = f[1];
            int width = int.Parse(f[2]), height = int.Parse(f[3]);
            float quality = float.Parse(f[4], System.Globalization.CultureInfo.InvariantCulture);
            int method = int.Parse(f[5]);
            bool exact = f[6] == "1";
            int nearLossless = int.Parse(f[7]);
            if (filter != null && !name.Contains(filter)) continue;
            if (methodFilter >= 0 && method != methodFilter) continue;
            if (!sources.TryGetValue(source, out var rgba)) sources[source] = rgba = Gunzip(File.ReadAllBytes(Path.Combine(dir, source + ".rgba.gz")));
            byte[] expected = File.ReadAllBytes(Path.Combine(dir, name + ".webp"));
            total++;
            perMethodTotal[method]++;
            string result;
            try
            {
                var t0 = sw.Elapsed;
                // the library's device path: RGBA in, the .webp file assembled on the device, its length read back
                using var dRgba = acc.Allocate1D(rgba.AsSpan(0, 4 * width * height).ToArray());
                using var dOut = acc.Allocate1D<byte>(8 * width * height + 4096);
                int len = h.EncodeStill(dRgba.View, width, height, quality, method, nearLossless, exact, dOut.View);
                var file = dOut.View.SubView(0, len).GetAsArray1D();
                double ms = (sw.Elapsed - t0).TotalMilliseconds;
                int diff = -1;
                for (int i = 0; i < Math.Min(file.Length, expected.Length) && diff < 0; i++) if (file[i] != expected[i]) diff = i;
                if (diff < 0 && file.Length != expected.Length) diff = Math.Min(file.Length, expected.Length);
                if (diff < 0) { ok++; perMethodOk[method]++; result = $"identical ({file.Length} bytes, {ms:F0} ms)"; }
                else result = $"DIFF at byte {diff} (ours {file.Length} bytes, libwebp {expected.Length})";
            }
            catch (Exception ex) { result = $"EXCEPTION {ex.GetType().Name}: {ex.Message}"; }
            Console.WriteLine($"{name}: {result}");
        }
        for (int m = 0; m < 7; m++) if (perMethodTotal[m] > 0) Console.WriteLine($"method {m}: {perMethodOk[m]} of {perMethodTotal[m]}");
        foreach (var line in Vp8lEncoderGpu.ProfileLines()) Console.WriteLine(line);
        Console.WriteLine($"encode-fixtures: {ok} of {total} files byte-identical with libwebp 1.6.0 ({sw.Elapsed.TotalSeconds:F1} s)");
        return ok == total ? 0 : 1;
    }
    /// <summary>`encode-alph [options] [name filter|-]`: the harness's ALPH payloads against libwebp 1.6.0's (WebPAlphLibwebp,
    /// or every alpha option: WebPAlphOptionsLibwebp).</summary>
    private static int EncodeAlphFixtures(Accelerator acc, bool options, string? filter)
    {
        string dir = Path.Combine(FindRepoRoot(), "SpawnDev.Codecs.Demo.Shared", "TestData", options ? "WebPAlphOptionsLibwebp" : "WebPAlphLibwebp");
        var tables = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        using var h = Vp8lEncoderGpu.CreateAsync(acc, tables).GetAwaiter().GetResult();
        var planes = new Dictionary<string, byte[]>();
        int ok = 0, total = 0;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        foreach (var line in File.ReadAllLines(Path.Combine(dir, "manifest.tsv")))
        {
            if (line.Length == 0) continue;
            var f = line.Split('\t');
            string name = f[0];
            int width = int.Parse(f[1]), height = int.Parse(f[2]), method = int.Parse(f[3]);
            int alphaQ = options ? int.Parse(f[4]) : 100, alphaFilter = options ? int.Parse(f[5]) : 1, alphaMethod = options ? int.Parse(f[6]) : 1;
            if (filter != null && !name.Contains(filter)) continue;
            if (!planes.TryGetValue(name, out var plane)) planes[name] = plane = Gunzip(File.ReadAllBytes(Path.Combine(dir, name + ".alpha8.gz")));
            string payloadName = options ? $"{name}_m{method}_q{alphaQ}_f{alphaFilter}_c{alphaMethod}" : $"{name}_m{method}";
            byte[] expected = File.ReadAllBytes(Path.Combine(dir, payloadName + ".alph"));
            total++;
            string result;
            try
            {
                var t0 = sw.Elapsed;
                // the library's device path: the plane on the device, the payload copied into a device buffer, its length read back
                using var dPlane = acc.Allocate1D(plane.AsSpan(0, width * height).ToArray());
                using var dOut = acc.Allocate1D<byte>(width * height + 64);
                int len = h.EncodeAlph(dPlane.View, width, height, method, alphaQ, alphaFilter, alphaMethod, dOut.View);
                byte[] got = dOut.View.SubView(0, len).GetAsArray1D();
                double ms = (sw.Elapsed - t0).TotalMilliseconds;
                int diff = -1;
                for (int i = 0; i < Math.Min(got.Length, expected.Length) && diff < 0; i++) if (got[i] != expected[i]) diff = i;
                if (diff < 0 && got.Length != expected.Length) diff = Math.Min(got.Length, expected.Length);
                if (diff < 0) { ok++; result = $"identical ({got.Length} bytes, {ms:F0} ms)"; }
                else result = $"DIFF at byte {diff} (ours {got.Length} bytes, header 0x{got[0]:x2}; libwebp {expected.Length}, header 0x{expected[0]:x2})";
            }
            catch (Exception ex) { result = $"EXCEPTION {ex.GetType().Name}: {ex.Message}"; }
            Console.WriteLine($"{payloadName}: {result}");
        }
        foreach (var line in Vp8lEncoderGpu.ProfileLines()) Console.WriteLine(line);
        Console.WriteLine($"encode-alph{(options ? " options" : "")}: {ok} of {total} ALPH payloads byte-identical with libwebp 1.6.0 ({sw.Elapsed.TotalSeconds:F1} s)");
        return ok == total ? 0 : 1;
    }
    /// <summary>`tables`: the library's embedded entropy table (Vp8lTables) against the one the checks build from the
    /// reference's log tables and the text exception table.</summary>
    private static int Tables()
    {
        var expected = Vp8lEntropyGpu.BuildTables(Vp8lDsp.kLog2Table, Vp8lDsp.kSLog2Table, LoadCrtExceptions());
        var got = Vp8lTables.EntropyTables;
        string? diff = got.Length != expected.Length ? $"{got.Length} entries vs {expected.Length}" : null;
        for (int i = 0; i < got.Length && diff == null; i++) if (got[i] != expected[i]) diff = $"entry {i}: {got[i]} vs {expected[i]}";
        Console.WriteLine(diff == null ? $"tables: identical ({got.Length} entries, {Vp8lTables.LoadExceptions().Count} CRT exceptions)" : $"tables: {diff}");
        return diff == null ? 0 : 1;
    }
}
