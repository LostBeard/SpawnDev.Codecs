// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// How long one launch of the decompressors that decode many 64 KB pieces at once holds the GPU, by how many a launch has: a measurement (CODECS_BENCH=1).
// A piece takes the same time however long the stream is, but a GPU runs only so many side by side (GDeflate's have 3.4 KB of shared memory and 32 threads
// each), and the rest of the launch waits for them. The default waves are 4096 tiles (GDeflateDecompressorGpu) and 8192 chunks (WeightPackGpu); the tests'
// streams have at most 123 and 1220. Windows resets a GPU after about 2 s, so the waves here double, and stop once a launch takes 400 ms.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.Codecs.Compression.GDeflate;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Bench_Decompressors_LongestLaunch_ByWave()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, Lz4Requirements);
        try
        {
            const double most = 400;
            async Task<double> Measure(string name, int pieces, Func<Task> decode)
            {
                await decode();   // kernels built, buffers allocated
                var before = LaunchPacer.LaunchTimes;   // the launch survey's, if it is on
                var times = LaunchPacer.LaunchTimes = new List<(string Owner, double Ms)>();
                var clock = System.Diagnostics.Stopwatch.StartNew();
                try { await decode(); }
                finally { LaunchPacer.LaunchTimes = before; }
                double ms = clock.Elapsed.TotalMilliseconds, longest = times.Count == 0 ? 0 : times.Max(x => x.Ms);
                Console.WriteLine($"[report] {acc.AcceleratorType}: {name}, {pieces} pieces of 64 KB a launch: longest launch {longest:F0} ms, the whole {ms:F0} ms, {pieces * 65536.0 / 1e6 / ms:F2} GB/s");
                return longest;
            }

            // the whole tiles of two streams, over and over: the longest reference stream, and weights by our encoder, which have hardly a match: a tile
            // is then a symbol for nearly every byte, several times the text's
            var c = GDeflateCases().Where(x => x.Expected == "ok").OrderByDescending(x => x.Length).First();
            int room = acc.MemorySize > 0 ? (int)Math.Min(WeightPackGpu.DecompressWave, acc.MemorySize / 65536 / 8) : 512;   // an eighth of the memory at most; a browser does not say
            int memory = Math.Min(2048, room);
            byte[] literals;
            using (var encoder = new GDeflateCompressorGpu(acc)) literals = await encoder.CompressAsync(Weights(9 * 32768, 2, 22));
            foreach (var (name, stream) in new[] { (c.Name, ReadEmbedded(GDeflateFixturePrefix + c.Name + ".gdf")), ("BF16 weights", literals) })
            for (int tiles = 64; tiles <= memory; tiles *= 2)
            {
                byte[] repeated = RepeatGDeflateTiles(stream, tiles);
                using var input = acc.Allocate1D(repeated);
                using var output = acc.Allocate1D<byte>(tiles * 65536L);
                using var dec = new GDeflateDecompressorGpu(acc, tiles);
                double longest = await Measure($"GDeflate ({name}, {repeated.Length} B)", tiles, async () =>
                {
                    int n = await dec.DecompressAsync(input.View, repeated.Length, output.View);
                    True(n == tiles * 65536, $"{tiles} tiles decode to {n} bytes");
                });
                if (longest > most) break;
            }
            for (int chunks = 64; chunks <= room; chunks *= 2)
            {
                byte[] weights = Weights(chunks * 32768, 2, 21);   // BF16: two planes
                using var pack = new WeightPackGpu(acc, chunks);
                byte[] packed = await pack.PackAsync(weights, 2);
                using var input = acc.Allocate1D(packed);
                using var output = acc.Allocate1D<byte>(weights.Length);
                double longest = await Measure($"WeightPack (BF16, {packed.Length} B)", chunks, async () =>
                {
                    int n = await pack.UnpackAsync(input.View, packed.Length, output.View);
                    True(n == weights.Length, $"{chunks} chunks unpack to {n} bytes");
                });
                if (longest > most) break;
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A stream of <paramref name="count"/> tiles: the whole ones of <paramref name="stream"/> (every one but its last), over and over.</summary>
    private static byte[] RepeatGDeflateTiles(byte[] stream, int count)
    {
        int tiles = BitConverter.ToUInt16(stream, 2), data = 8 + 4 * tiles;
        True(tiles > 1, $"{tiles} tiles: a stream of two or more is needed");
        // entry 0 of the table is the last tile's size, every other its tile's offset
        int At(int tile) => tile == 0 ? 0 : BitConverter.ToInt32(stream, 8 + 4 * tile);
        var table = new byte[8 + 4 * count];
        stream.AsSpan(0, 2).CopyTo(table);
        BitConverter.TryWriteBytes(table.AsSpan(2), (ushort)count);
        BitConverter.TryWriteBytes(table.AsSpan(4), 1u);   // 64 KB tiles, the last one whole
        using var body = new MemoryStream();
        for (int k = 0; k < count; k++)
        {
            int tile = k % (tiles - 1), size = At(tile + 1) - At(tile);
            if (k > 0) BitConverter.TryWriteBytes(table.AsSpan(8 + 4 * k), (int)body.Length);
            if (k == count - 1) BitConverter.TryWriteBytes(table.AsSpan(8), size);
            body.Write(stream, data + At(tile), size);
        }
        return table.Concat(body.ToArray()).ToArray();
    }
}
