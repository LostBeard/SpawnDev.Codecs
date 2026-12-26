// Codecs whose output must not depend on what their working memory held before (WorkingMemory.cs): run, fill the memory, run again.
//
// Found with it, 2026-12-23: DeflateGpu built the code lengths of 286 literal and 30 distance symbols and then assigned codes to 288 and 32. The last lengths
// were whatever the memory held: an index into 16 counters and the number of rounds of a loop. WeightPackGpu hung an RX 590 after other work had used the memory.

using System.IO.Compression;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Runs <paramref name="run"/>, then again after each fill of the buffers <paramref name="codec"/> keeps; every run must give the first one's bytes.</summary>
    private static async Task<List<string>> AssertWorkingMemoryIsWrittenFirstAsync(Accelerator acc, object codec, Func<Task<byte[]>> run, params string[] keep)
    {
        if (WorkingMemoryTables.TryGetValue(codec.GetType().Name, out var tables)) keep = [.. keep, .. tables];
        byte[] expected = await run();
        var filled = new List<string>();
        if (Environment.GetEnvironmentVariable("WORKMEM_EACH") == "1") { await WhichBuffersMatterAsync(acc, codec, run, expected, keep); return filled; }
        foreach (int value in new[] { 3, 0 })
        {
            filled = await WorkingMemory.FillAsync(acc, codec, value, keep);
            True(filled.Count > 0 || keep.Length > 0, $"{codec.GetType().Name}: no buffers found to fill");   // some keep only tables: their working memory lives for one call
            byte[] again = await run();
            int first = 0;
            while (first < Math.Min(expected.Length, again.Length) && expected[first] == again[first]) first++;
            True(again.Length == expected.Length && first == expected.Length,
                $"{codec.GetType().Name}: working memory full of {value}: {again.Length} bytes instead of {expected.Length}, the first difference at {first}");
        }
        Console.WriteLine($"[report] {acc.AcceleratorType}: {codec.GetType().Name}: {expected.Length} bytes, {(filled.Count == 0 ? "it keeps only tables" : $"the same after filling {string.Join(", ", filled)}")}");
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

    /// <summary>Each buffer alone: saved, filled, a run, restored. Says which ones change the output or make the run fail: tables a run only reads, or memory read before it is written.</summary>
    private static async Task WhichBuffersMatterAsync(Accelerator acc, object codec, Func<Task<byte[]>> run, byte[] expected, string[] keep)
    {
        // buffers an earlier try found, whose fill ended the process (Codec.field, separated by commas)
        string me = codec.GetType().Name + ".";
        keep = keep.Concat((Environment.GetEnvironmentVariable("WORKMEM_KEEP") ?? "").Split(',').Where(x => x.StartsWith(me, StringComparison.Ordinal)).Select(x => x[me.Length..])).ToArray();
        var matter = new List<string>(keep);
        var buffers = WorkingMemory.Buffers(codec, keep);
        foreach (string name in buffers.Select(x => x.Name).ToList())
        {
            // the buffer that has the name now: a run may have made a larger one or changed two over
            var buffer = WorkingMemory.Buffers(codec, keep).FirstOrDefault(x => x.Name == name).Buffer;
            if (buffer == null) { Console.WriteLine($"[report] {name}: gone after a run"); continue; }
            byte[] before = await new ArrayView1D<byte, Stride1D.Dense>(buffer.AsRawArrayView(), buffer.LengthInBytes, default).CopyToHostAsync();
            string? what = null;
            foreach (int value in new[] { 3, 0 })
            {
                Console.WriteLine($"[trying] {me}{name.Split('.')[^1].Split('[')[0]} = {name} full of {value}");
                WorkingMemory.FillOne(buffer, value, name);
                await acc.SynchronizeAsync();
                try
                {
                    byte[] again = await run();
                    int first = 0; while (first < Math.Min(expected.Length, again.Length) && expected[first] == again[first]) first++;
                    if (again.Length != expected.Length || first != expected.Length) what = $"full of {value}: {again.Length} bytes instead of {expected.Length}, first difference at {first}";
                }
                catch (Exception e) { what = $"full of {value}: {e.GetType().Name} {e.Message.Split('\n')[0]}"; }
                if (what != null) break;
            }
            if (what == null) continue;
            string now = "gone";
            if (buffer.IsDisposed == false)
            {
                // a table keeps what the fill left; working memory has been written over by the run
                byte[] after = await new ArrayView1D<byte, Stride1D.Dense>(buffer.AsRawArrayView(), buffer.LengthInBytes, default).CopyToHostAsync();
                now = after.All(b => b == after[0]) || after.Where((b, i) => i % 4 == 0).All(b => b is 3 or 0) ? "still full of it: nobody writes it" : "written since";
                new ArrayView1D<byte, Stride1D.Dense>(buffer.AsRawArrayView(), buffer.LengthInBytes, default).CopyFromCPU(before);
                await acc.SynchronizeAsync();
            }
            matter.Add(name.Split('.')[^1].Split('[')[0]);
            Console.WriteLine($"[report] MATTERS {name} ({buffer.LengthInBytes} bytes): {what}; {now}");
        }
        byte[] last = await run();
        Console.WriteLine($"[report] {codec.GetType().Name}: {buffers.Count} buffers, {matter.Count} matter: {string.Join(", ", matter)}; restored, the run is {(last.AsSpan().SequenceEqual(expected) ? "the first one's" : "NOT the first one's")} again");
        await WorkingMemory.FillAsync(acc, codec, 3, matter.ToArray());
        last = await run();
        Console.WriteLine($"[report] {codec.GetType().Name}: all others full of 3 together: {(last.AsSpan().SequenceEqual(expected) ? "the same" : "DIFFERENT")}");
    }
}
