// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What SpawnDev.ILGPU 5.4.83's two Wasm features do for the codecs: workers by measured cost (WasmAccelerator.SizeWorkersByCost) and
// buffers that stay in place between dispatches (KeepBuffersInPlace). One page, one accelerator, every codec warm: passes with both on
// and both off alternate, and the output must not change. Runs only with CODECS_WASM_AB=1 (PMT_PAGE_ENV="CODECS_WASM_AB=1").

using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.Codecs.Images.WebP.Lossy;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU.Wasm;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Probe_Wasm_WorkersByCost_AndBuffersInPlace()
    {
        if (Environment.GetEnvironmentVariable("CODECS_WASM_AB") != "1") throw new UnsupportedTestException("CODECS_WASM_AB=1 runs it");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        bool workers = WasmAccelerator.SizeWorkersByCost, inPlace = WasmAccelerator.KeepBuffersInPlace;
        try
        {
            if (acc is not WasmAccelerator wasm) throw new UnsupportedTestException("about the Wasm backend");
            using var loader = new VideoLoaderGpu(acc);
            using var files = new VideoFileEncoderGpu(acc);
            using var flac = new FlacEncoderGpu(acc);
            using var flacDecoder = new FlacDecoderGpu(acc);
            using var png = new PngEncoderGpu(acc);
            using var webp = new WebPLossyEncoderGpu(acc);
            using var webpDecoder = new WebPDecoderGpu(acc);
            byte[] av1Opus = ReadEmbedded(LoadVideoAv1Prefix + "comfy_av1_webm_opus.webm");
            var frames = TestFrames(320, 192, 12, smooth: true);
            byte[] vp9File = await files.EncodeAsync(frames, 320, 192, 24, 1, null, new VideoFileEncodeOptions { Codec = VideoCodec.Vp9, Container = VideoContainer.WebM });
            var samples = new int[FlacEncoder5Seconds * 2];
            for (int i = 0; i < samples.Length; i++) samples[i] = (int)(9000 * Math.Sin(i * 0.031) + 5000 * Math.Sin(i * 0.0071));
            byte[] flacFile = await flac.EncodeStreamAsync(samples, 2);
            var rgba = new byte[512 * 384 * 4];
            for (int i = 0; i < 512 * 384; i++)
            {
                int x = i % 512, y = i / 512;
                rgba[i * 4] = (byte)(128 + 90 * Math.Sin(x * 0.05 + y * 0.01)); rgba[i * 4 + 1] = (byte)(x ^ y); rgba[i * 4 + 2] = (byte)(y / 2 + 30); rgba[i * 4 + 3] = 255;
            }
            byte[] webpFile = await webp.EncodeAsync(rgba, 512, 384);

            static byte[] Join(IEnumerable<float[]> f) => f.SelectMany(x => System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan(0, Math.Min(x.Length, 20000))).ToArray()).ToArray();
            var work = new (string Name, Func<Task<byte[]>> Run)[]
            {
                ("AV1 + Opus file, 24 frames 512x384, decode", async () => Join((await loader.LoadAsync(av1Opus)).Frames)),
                ("VP9 file, 12 frames 320x192, decode", async () => Join((await loader.LoadAsync(vp9File)).Frames)),
                ("AV1 file, 12 frames 320x192, encode", async () => await files.EncodeAsync(frames, 320, 192, 24, 1, null, new VideoFileEncodeOptions { Codec = VideoCodec.Av1 })),
                ("VP9 file, 12 frames 320x192, encode", async () => await files.EncodeAsync(frames, 320, 192, 24, 1, null, new VideoFileEncodeOptions { Codec = VideoCodec.Vp9 })),
                ("FLAC, 5 s stereo, encode", async () => await flac.EncodeStreamAsync(samples, 2)),
                ("FLAC, 5 s stereo, decode", async () => { var r = await flacDecoder.DecodeStreamAsync(flacFile); return System.Runtime.InteropServices.MemoryMarshal.AsBytes(r.InterleavedSamples.AsSpan()).ToArray(); }),
                ("PNG, 512x384, encode", async () => await png.EncodeAsync(rgba, 512, 384)),
                ("WebP lossy, 512x384, encode", async () => await webp.EncodeAsync(rgba, 512, 384)),
                ("WebP lossy, 512x384, decode", async () => (await webpDecoder.DecodeAsync(webpFile)).Pixels),
            };
            // CODECS_WASM_TRACE=<part of a name>: only that job, warm, then one pass with WasmBackend.VerboseLogging (a line per dispatch)
            string? trace = Environment.GetEnvironmentVariable("CODECS_WASM_TRACE");
            if (!string.IsNullOrEmpty(trace))
            {
                var job = work.First(x => x.Name.Contains(trace, StringComparison.OrdinalIgnoreCase));
                for (int pass = 0; pass < 4; pass++) await job.Run();
                await acc.SynchronizeAsync();
                SpawnDev.ILGPU.Wasm.Backend.WasmBackend.VerboseLogging = true;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                try { await job.Run(); await acc.SynchronizeAsync(); }
                finally { SpawnDev.ILGPU.Wasm.Backend.WasmBackend.VerboseLogging = false; }
                Console.WriteLine($"[report] Wasm: traced {job.Name}: {sw.Elapsed.TotalMilliseconds:F0} ms with logging");
                return;
            }
            const int warm = 2, passes = 5;
            var failures = new List<string>();
            foreach (var (name, run) in work)
            {
                var ms = new[] { new List<double>(), new List<double>() };
                var pipelined = new long[2];
                string? hash = null;
                for (int pass = 0; pass < (warm + passes) * 2; pass++)
                {
                    int on = pass & 1;
                    await acc.SynchronizeAsync();
                    WasmAccelerator.SizeWorkersByCost = WasmAccelerator.KeepBuffersInPlace = on == 1;
                    long before = WasmAccelerator.PipelinedDispatchCount;
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    byte[] result = await run();
                    sw.Stop();
                    pipelined[on] = WasmAccelerator.PipelinedDispatchCount - before;
                    string h = Md5Hex(result);
                    hash ??= h;
                    if (h != hash) failures.Add($"{name}, pass {pass} ({(on == 1 ? "on" : "off")}): another result");
                    if (pass >= warm * 2) ms[on].Add(sw.Elapsed.TotalMilliseconds);
                }
                double Median(int k) => ms[k].OrderBy(x => x).ElementAt(passes / 2);
                Console.WriteLine($"[report] Wasm: {name}: off {Median(0):F0} ms ({ms[0].Min():F0} - {ms[0].Max():F0}), on {Median(1):F0} ms ({ms[1].Min():F0} - {ms[1].Max():F0}), " +
                    $"{Median(0) / Median(1):F2}x; pipelined dispatches {pipelined[0]} / {pipelined[1]}");
            }
            True(failures.Count == 0, string.Join("\n", failures.Take(10)));
        }
        finally
        {
            WasmAccelerator.SizeWorkersByCost = workers;
            WasmAccelerator.KeepBuffersInPlace = inPlace;
            ReleaseAccelerator(ctx, acc);
        }
    }

    /// <summary>Samples per channel of the FLAC clip above.</summary>
    private const int FlacEncoder5Seconds = 54 * 4096;   // the encoder takes whole 4096-sample blocks: 5.0 s
}
