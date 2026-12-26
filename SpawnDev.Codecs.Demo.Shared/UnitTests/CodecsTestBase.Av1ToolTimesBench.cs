// What each of the AV1 encoder's tools costs in time, on the device that the test runs on: which of them files have by default is decided by this and by their gain in the films
// (Bench_Av1InterFrameEncoder_RateDistortionAgainstLibaom).

using System.Diagnostics;
using System.Globalization;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// A measurement, not a check: how long a key frame and an inter frame of 352x288 take with files' tools and with one more or one less of them. The pictures are the first two of foreman, from
    /// libaom's finest test vector, in turn. The medians of AV1_BENCH_ROUNDS (5) frames, after two that are not counted (they load kernels and grow buffers). The configurations take turns within a
    /// round, so that a slower minute of the machine is everybody's. AV1_BENCH_CONFIGS: others, as "name=value+name=value,...", of which TileSize is the tiles' side in superblocks.
    /// AV1_BENCH_TIMES (1): how many times the picture is repeated each way, for the times of a large one (4: 1408x1152).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Bench_Av1InterFrameEncoder_TimeOfEachTool()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        var encoders = new List<(string Name, Av1InterFrameEncoderGpu Encoder, List<double> Key, List<double> Inter, long[] Bytes, Av1TileLayout Tiles)>();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            const int q = 140, before = 2;
            int times = int.Parse(Environment.GetEnvironmentVariable("AV1_BENCH_TIMES") ?? "1", CultureInfo.InvariantCulture), w = 352 * times, h = 288 * times;
            int rounds = int.Parse(Environment.GetEnvironmentVariable("AV1_BENCH_ROUNDS") ?? "5", CultureInfo.InvariantCulture);
            string sets = Environment.GetEnvironmentVariable("AV1_BENCH_CONFIGS") is { Length: > 0 } given ? given
                : "LargeIntraBlocks=0,LargeIntraShapes=1,IntraDepths=0,IntraRunners=3,IntraRunners=8,IntraStrips=1,IntraThrees=1,VectorsAgain=1,PairVectors=1,PairVectors=1+JointVectors=1,AskEveryStart=1,NarrowBlocks=1,InterThrees=1,GlobalMotion=1,LargeRectangles=1,LargeVectors=1,LargeVectors=1+LargeRectangles=1,LargeVectors=1+LargeStrips=1,TileSize=8,TileSize=64";
            var pictures = new List<(byte[] Y, byte[] U, byte[] V)>();
            using (var dec = new Av1DecoderGpu(acc))
                await foreach (var frame in dec.DecodeFileAsync(ReadEmbedded(Av1VectorPrefix + "av1-1-b8-00-quantizer-00.ivf")))
                {
                    byte[] Repeated(byte[] plane, int width) => Enumerable.Range(0, times).SelectMany(_ => plane.Chunk(width).SelectMany(line => Enumerable.Repeat(line, times).SelectMany(l => l))).ToArray();
                    var (y, u, v) = Vp8BenchPlanes(frame.Planes, 352, 288);
                    pictures.Add((Repeated(y, 352), Repeated(u, 176), Repeated(v, 176)));
                }
            Equal(2, pictures.Count, "pictures of the vector");
            foreach (string set in sets.Split(',', StringSplitOptions.RemoveEmptyEntries).Prepend(""))
            {
                var enc = VideoFileEncoderGpu.NewAv1Encoder(acc);
                string[] options = set.Split('+', StringSplitOptions.RemoveEmptyEntries);
                int side = options.Where(o => o.StartsWith("TileSize=")).Select(o => int.Parse(o[9..], CultureInfo.InvariantCulture)).FirstOrDefault(VideoFileEncoderGpu.Av1TileSuperblocks);
                encoders.Add((set.Length == 0 ? "as files have it" : set, enc, new(), new(), new long[2], Av1TileLayout.Compute(w, h, side)));
                foreach (string option in options.Where(o => !o.StartsWith("TileSize="))) SetAv1Option(enc, option);
                await enc.WarmUpAsync();
            }
            for (int round = -before; round < rounds; round++)
                foreach (var (_, enc, key, inter, bytes, tiles) in encoders)
                {
                    var (y, u, v) = pictures[0];
                    await acc.SynchronizeAsync();
                    var watch = Stopwatch.StartNew();
                    int keyBytes = (await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles)).Length;
                    double keyTime = watch.Elapsed.TotalMilliseconds;
                    // the second of two: the first has no frame before it to take vectors and probabilities from
                    (y, u, v) = pictures[1];
                    await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                    (y, u, v) = pictures[0];
                    await acc.SynchronizeAsync();
                    watch.Restart();
                    int interBytes = (await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles)).Length;
                    double interTime = watch.Elapsed.TotalMilliseconds;
                    bytes[0] = keyBytes;
                    bytes[1] = interBytes;
                    if (round < 0) continue;
                    key.Add(keyTime);
                    inter.Add(interTime);
                }
            double Middle(List<double> times) => times.Order().ElementAt(times.Count / 2);
            // where the time goes: once more, with a wait after each group of passes
            foreach (var (name, enc, _, _, _, tiles) in encoders)
            {
                string line = "";
                for (int frame = 0; frame < 3; frame++)
                {
                    var (y, u, v) = pictures[frame & 1];
                    enc.PassTimes = frame == 1 ? null : new();
                    if (frame == 0) await enc.EncodeKeyFrameAsync(y, u, v, w, h, q, tiles);
                    else await enc.EncodeFrameAsync(y, u, v, w, h, q, tiles);
                    if (enc.PassTimes is { } passes) line += (frame == 0 ? " key frame " : "; inter frame ") + string.Join(", ", passes.Select(p => FormattableString.Invariant($"{p.Key} {p.Value:F1}")));
                    enc.PassTimes = null;
                }
                Console.WriteLine($"[report] {acc.AcceleratorType} {name}, ms:{line}");
            }
            double files = Middle(encoders[0].Key), filesInter = Middle(encoders[0].Inter);
            foreach (var (name, _, key, inter, bytes, _) in encoders)
                Console.WriteLine(FormattableString.Invariant(
                    $"[report] {acc.AcceleratorType} {name}: key frame {Middle(key):F0} ms (x{Middle(key) / files:F2}, {key.Min():F0} to {key.Max():F0}), {bytes[0]} B; inter frame {Middle(inter):F0} ms (x{Middle(inter) / filesInter:F2}, {inter.Min():F0} to {inter.Max():F0}), {bytes[1]} B"));
        }
        finally
        {
            foreach (var e in encoders) e.Encoder.Dispose();
            ReleaseAccelerator(ctx, acc);
        }
    }
}
