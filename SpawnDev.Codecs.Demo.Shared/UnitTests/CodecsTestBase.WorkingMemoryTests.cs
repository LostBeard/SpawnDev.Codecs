// Codecs whose output must not depend on what their working memory held before (WorkingMemory.cs): run, fill the memory, run again.
//
// Found with it, 2026-12-23: DeflateGpu built the code lengths of 286 literal and 30 distance symbols and then assigned codes to 288 and 32. The last lengths
// were whatever the memory held: an index into 16 counters and the number of rounds of a loop. WeightPackGpu hung an RX 590 after other work had used the memory.

using System.IO.Compression;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Runs <paramref name="run"/>, then again after each fill of the buffers <paramref name="codec"/> keeps; every run must give the first one's bytes.</summary>
    private static async Task<List<string>> AssertWorkingMemoryIsWrittenFirstAsync(Accelerator acc, object codec, Func<Task<byte[]>> run, params string[] keep)
    {
        byte[] expected = await run();
        var filled = new List<string>();
        foreach (int value in new[] { 3, 0 })
        {
            filled = await WorkingMemory.FillAsync(acc, codec, value, keep);
            True(filled.Count > 0, $"{codec.GetType().Name}: no buffers found to fill");
            byte[] again = await run();
            int first = 0;
            while (first < Math.Min(expected.Length, again.Length) && expected[first] == again[first]) first++;
            True(again.Length == expected.Length && first == expected.Length,
                $"{codec.GetType().Name}: working memory full of {value}: {again.Length} bytes instead of {expected.Length}, the first difference at {first}");
        }
        Console.WriteLine($"[report] {acc.AcceleratorType}: {codec.GetType().Name}: {expected.Length} bytes, the same after filling {string.Join(", ", filled)}");
        return filled;
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task WorkingMemory_WeightPackGpu_WritesBeforeItReads()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            // two chunks a plane, the second one short
            byte[] data = Weights(100_000, 2, 5);
            using var pack = new WeightPackGpu(acc, decompressWave: 16);
            byte[] packed = System.Array.Empty<byte>();
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, pack, async () => packed = await pack.PackAsync(data, 2));
            await AssertWorkingMemoryIsWrittenFirstAsync(acc, pack, () => pack.UnpackAsync(packed));
            True((await pack.UnpackAsync(packed)).AsSpan().SequenceEqual(data), "WeightPackGpu: the round trip changed the data");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task WorkingMemory_ZlibCompressorGpu_WritesBeforeItReads()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            // words with repeats, so that blocks have matches and dynamic codes; the last block is short
            var random = new Random(11);
            var words = Enumerable.Range(0, 200).Select(_ => string.Concat(Enumerable.Range(0, random.Next(2, 9)).Select(_ => (char)('a' + random.Next(26))))).ToArray();
            var text = new System.Text.StringBuilder();
            while (text.Length < 150_000) text.Append(words[(int)(200 * Math.Pow(random.NextDouble(), 2))]).Append(' ');
            byte[] data = System.Text.Encoding.ASCII.GetBytes(text.ToString());
            using var zlib = new ZlibCompressorGpu(acc);
            foreach (int level in new[] { 1, 2, 3, DeflateGpu.LevelHuffmanOnly })
            {
                byte[] packed = System.Array.Empty<byte>();
                await AssertWorkingMemoryIsWrittenFirstAsync(acc, zlib, async () => packed = await zlib.CompressAsync(data, level));
                using var inflate = new ZLibStream(new MemoryStream(packed), CompressionMode.Decompress);
                using var back = new MemoryStream();
                inflate.CopyTo(back);
                True(back.ToArray().AsSpan().SequenceEqual(data), $"ZlibCompressorGpu level {level}: .NET inflates to other data");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
