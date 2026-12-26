using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// What later pictures need of one (VideoDependencyGpu): all of a picture that they repeat, moved or not, next to nothing of one that is gone, by the plan of hidden frames too; the
    /// quantizers follow; and samples of 10 bits say the same as 8.
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task VideoDependency_WeighsWhatLaterPicturesRepeat()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int w = 330, h = 200, count = 9, index = 100, cols = (w + 15) / 16, rows = (h + 15) / 16;
            // a texture, four samples between its values, the mean of those around
            static int Value(int x, int y, int seed) => (int)((uint)((x * 374761393 + y * 668265263 + seed * 974634777) ^ (x * 1274126177 >> 7)) * 2654435761u >> 24);
            static byte Texture(int x, int y, int seed)
            {
                int cx = x >> 2, cy = y >> 2, fx = x & 3, fy = y & 3;
                return (byte)((Value(cx, cy, seed) * (4 - fx) * (4 - fy) + Value(cx + 1, cy, seed) * fx * (4 - fy) + Value(cx, cy + 1, seed) * (4 - fx) * fy + Value(cx + 1, cy + 1, seed) * fx * fy + 8) >> 4);
            }
            var steps = Enumerable.Range(0, 256).Select(q => (double)Av1DequantTables.AcQuantQtx(q, 0, 8)).ToArray();
            using var dependency = new VideoDependencyGpu(acc);
            async Task<(int Index, int[] Weights, int[] Quantizers)> WeighAsync(Func<int, int, int, byte> sample, IReadOnlyList<(int, int, int)> plan, int bits = 8)
            {
                int bytes = bits > 8 ? 2 : 1;
                await dependency.StartAsync(w, h, bits, count);
                using var luma = acc.Allocate1D<byte>(w * h * bytes);
                for (int f = 0; f < count; f++)
                {
                    var picture = new byte[w * h * bytes];
                    for (int k = 0; k < w * h; k++)
                    {
                        int value = sample(f, k % w, k / w) << (bits - 8);
                        picture[k * bytes] = (byte)value;
                        if (bytes == 2) picture[2 * k + 1] = (byte)(value >> 8);
                    }
                    await acc.SynchronizeAsync();
                    luma.CopyFromCPU(picture);
                    dependency.Load(f, luma.View);
                }
                int frame = await dependency.QuantizersAsync(plan, index, bits == 8 ? steps : steps.Select(s => s * (1 << (bits - 8))).ToArray());
                return (frame, await dependency.ReadWeightsAsync(0), await dependency.Quantizers.CopyToHostAsync());
            }
            var film = CodingOrder(count, 0, 0);

            var still = await WeighAsync((f, x, y) => Texture(x, y, 1), film);
            True(still.Weights.All(v => v == 256 * count), $"a still film's blocks count once for each picture: {string.Join(" ", still.Weights.Distinct().Take(5))}");
            // nine pictures: a third of the step
            True(Math.Abs(steps[still.Index] * 3 / steps[index] - 1) < 0.1 && still.Quantizers.All(d => Math.Abs(d) <= 1), $"index {still.Index}, {string.Join(" ", still.Quantizers)}");

            // by hand: 3 gives 2 and 4 a quarter each, 1 gives 0 and 2 a quarter; 2 has 1.5 and gives a quarter each to 0 and 4; 4 has 1.625, all of it from 0
            var hidden = await WeighAsync((f, x, y) => Texture(x, y, 1), CodingOrder(5, 4, 2));
            True(hidden.Weights.All(v => v == 832), $"with hidden frames: {string.Join(" ", hidden.Weights.Distinct().Take(5))}");

            var moving = await WeighAsync((f, x, y) => Texture(x + 4 * f, y + 2 * f, 1), film);
            // (what leaves the picture on the left and above is gone)
            var inside = moving.Weights.Where((_, b) => b % cols is >= 3 and < cols - 1 && b / cols is >= 2 and < rows - 1).ToArray();
            True(inside.All(v => v > 0.85 * 256 * count), $"moving, inside: {inside.Min()}");
            True(moving.Weights[0] < 0.5 * 256 * count, $"moving, the corner that leaves: {moving.Weights[0]}");

            var other = await WeighAsync((f, x, y) => Texture(x, y, 1 + f), film);
            True(other.Weights.Average() < 256 * 1.6, $"nothing repeats: {other.Weights.Average():F0}");

            var halves = await WeighAsync((f, x, y) => Texture(x, y, x < 192 ? 1 : 1 + f), film);
            int across = (w + 63) / 64;
            for (int s = 0; s < halves.Quantizers.Length; s++)
                if (s % across is 0 or 1 or 4) True(s % across < 2 ? halves.Quantizers[s] < 0 : halves.Quantizers[s] > 10, $"superblock {s}: {halves.Quantizers[s]}");

            var deep = await WeighAsync((f, x, y) => Texture(x + 4 * f, y + 2 * f, 1), film, bits: 10);
            True(deep.Index == moving.Index && deep.Weights.SequenceEqual(moving.Weights) && deep.Quantizers.SequenceEqual(moving.Quantizers), "10 bits as 8");
            Console.WriteLine($"[report] {acc.AcceleratorType}: still {still.Index}, moving {moving.Index} (inside {inside.Average():F0}), nothing repeats {other.Weights.Average():F0}, digest {Md5Hex(moving.Weights.SelectMany(BitConverter.GetBytes).ToArray())}");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
