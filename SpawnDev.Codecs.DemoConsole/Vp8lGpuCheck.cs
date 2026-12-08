using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Cuda;
using SpawnDev.Codecs.Images.WebP.Lossless;
using SpawnDev.Codecs.References.Images.WebP.Lossless;

namespace SpawnDev.Codecs.DemoConsole;

/// <summary>
/// `vp8l-gpu-check &lt;stage&gt; [cpu|cuda]`: the accelerator stages of the libwebp-faithful VP8L encoder against the CPU
/// reference port (SpawnDev.Codecs.References/Images/WebP/Lossless), stage by stage. The CPU accelerator (default) runs the
/// kernels on the CPU: no GPU needed. Stages: huffman.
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
        return stage switch
        {
            "huffman" => Huffman(acc),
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
        var kernel = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(
            Vp8lHuffmanGpu.CreateHuffmanTreeKernel);
        kernel(trees, dDesc.View, dHist.View, dLen.View, dCode.View, dScratch.View, Vp8lHuffmanGpu.MaxAllowedCodeLength);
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
}
