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
        // KeepBuffersResident is read by name (older packages lack it); restored to what it was, not to a guessed default
        var residentProperty = typeof(WasmAccelerator).GetProperty("KeepBuffersResident", System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Static);
        object? residentBefore = residentProperty?.GetValue(null);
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
            // CODECS_WASM_TRACE=<part of a name>[|<part>...]: only those jobs, each warm, then per setting one timed pass (its pipelined
            // dispatches counted) and one pass with WasmBackend.VerboseLogging (a line per serialized dispatch) between TRACE START / END.
            // The setting: CODECS_WASM_TRACE_SWITCH=size (SizeWorkersByCost on / off) or resident (KeepBuffersResident on / off); without
            // it the package's defaults only. (CODECS_WASM_TRACE_SIZEOFF=1 is the older name of size.)
            string? trace = Environment.GetEnvironmentVariable("CODECS_WASM_TRACE");
            if (!string.IsNullOrEmpty(trace))
            {
                string? which = Environment.GetEnvironmentVariable("CODECS_WASM_TRACE_SWITCH")
                    ?? (Environment.GetEnvironmentVariable("CODECS_WASM_TRACE_SIZEOFF") == "1" ? "size" : null);
                var resident = typeof(WasmAccelerator).GetProperty("KeepBuffersResident", System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Static);
                foreach (string part in trace.Split('|', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                {
                    var job = work.First(x => x.Name.Contains(part, StringComparison.OrdinalIgnoreCase));
                    for (int setting = 0; setting < (which == null ? 1 : 2); setting++)
                    {
                        bool on = setting == 0;
                        if (which == "size") WasmAccelerator.SizeWorkersByCost = on;
                        if (which == "resident") resident?.SetValue(null, on);
                        string label = $"{job.Name}{(which == null ? "" : $", {(which == "size" ? "SizeWorkersByCost" : "KeepBuffersResident")} {(on ? "on" : "off")}")}";
                        for (int pass = 0; pass < 4; pass++) await job.Run();
                        await acc.SynchronizeAsync();
                        // ResidencyDiagnostic (5.4.89 on: homes, hits, write-backs, evictions, pages, memory grows, pipelined), read by name
                        var diagnostic = wasm.GetType().GetProperty("ResidencyDiagnostic");
                        string Diag() => diagnostic?.GetValue(wasm)?.ToString() ?? "(no ResidencyDiagnostic)";
                        Console.WriteLine($"[report] Wasm: {label}: before the timed pass: {Diag()}");
                        long before = WasmAccelerator.PipelinedDispatchCount;
                        var timed = System.Diagnostics.Stopwatch.StartNew();
                        await job.Run();
                        await acc.SynchronizeAsync();
                        timed.Stop();
                        long pipelined = WasmAccelerator.PipelinedDispatchCount - before;
                        Console.WriteLine($"[report] Wasm: {label}: after it: {Diag()}");
                        Console.WriteLine($"[Wasm] TRACE START {label}");
                        SpawnDev.ILGPU.Wasm.Backend.WasmBackend.VerboseLogging = true;
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        try { await job.Run(); await acc.SynchronizeAsync(); }
                        finally { SpawnDev.ILGPU.Wasm.Backend.WasmBackend.VerboseLogging = false; }
                        Console.WriteLine($"[Wasm] TRACE END {label}");
                        Console.WriteLine($"[report] Wasm: traced {label}: {timed.Elapsed.TotalMilliseconds:F0} ms and {pipelined} pipelined dispatches without logging, {sw.Elapsed.TotalMilliseconds:F0} ms with");
                    }
                    if (which == "resident") resident?.SetValue(null, residentBefore);
                    if (which == "size") WasmAccelerator.SizeWorkersByCost = true;
                }
                return;
            }
            // CODECS_WASM_AB_MODE=barrier: three settings of the barrier dispatches (newer packages; set by name, older ones lack them),
            // both other switches on: the old rule (ChooseBarrierWorkersByTime false), the timed choice (true), always one worker
            // (BarrierMinThreadsPerWorker 1 << 20, which overrides it)
            const System.Reflection.BindingFlags open = System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Static;
            var chooseSwitch = typeof(WasmAccelerator).GetProperty("ChooseBarrierWorkersByTime", open);
            var minSwitch = typeof(WasmAccelerator).GetProperty("BarrierMinThreadsPerWorker", open);
            bool barrierAb = Environment.GetEnvironmentVariable("CODECS_WASM_AB_MODE") == "barrier";
            // CODECS_WASM_AB_MODE=resident: WasmAccelerator.KeepBuffersResident (5.4.87) off / on, everything else at the package's defaults
            var residentSwitch = typeof(WasmAccelerator).GetProperty("KeepBuffersResident", open);
            bool residentAb = Environment.GetEnvironmentVariable("CODECS_WASM_AB_MODE") == "resident";
            if (residentAb && residentSwitch == null) throw new UnsupportedTestException("this SpawnDev.ILGPU has no WasmAccelerator.KeepBuffersResident");
            if (barrierAb && (chooseSwitch == null || minSwitch == null)) throw new UnsupportedTestException("this SpawnDev.ILGPU has no barrier worker switches");
            string[] settings = barrierAb ? new[] { "old rule", "timed", "one worker" } : new[] { "off", "on" };
            void Apply(int k)
            {
                if (residentAb) { residentSwitch!.SetValue(null, k == 1); return; }
                if (!barrierAb) { WasmAccelerator.SizeWorkersByCost = WasmAccelerator.KeepBuffersInPlace = k == 1; return; }
                WasmAccelerator.SizeWorkersByCost = WasmAccelerator.KeepBuffersInPlace = true;
                chooseSwitch!.SetValue(null, k == 1);
                minSwitch!.SetValue(null, k == 2 ? 1 << 20 : 1);
            }
            const int warm = 2, passes = 5;
            int n = settings.Length;
            var failures = new List<string>();
            foreach (var (name, run) in work)
            {
                var ms = Enumerable.Range(0, n).Select(_ => new List<double>()).ToArray();
                var pipelined = new long[n];
                string? hash = null;
                for (int pass = 0; pass < (warm + passes) * n; pass++)
                {
                    int k = pass % n;
                    await acc.SynchronizeAsync();
                    Apply(k);
                    long before = WasmAccelerator.PipelinedDispatchCount;
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    byte[] result = await run();
                    sw.Stop();
                    pipelined[k] = WasmAccelerator.PipelinedDispatchCount - before;
                    string h = Md5Hex(result);
                    hash ??= h;
                    if (h != hash) failures.Add($"{name}, pass {pass} ({settings[k]}): another result");
                    if (pass >= warm * n) ms[k].Add(sw.Elapsed.TotalMilliseconds);
                }
                double Median(int k) => ms[k].OrderBy(x => x).ElementAt(passes / 2);
                Console.WriteLine($"[report] Wasm: {name}: " + string.Join(", ", Enumerable.Range(0, n).Select(k =>
                    $"{settings[k]} {Median(k):F0} ms ({ms[k].Min():F0} - {ms[k].Max():F0})")) +
                    $"; {settings[0]} / {settings[n - 1]} {Median(0) / Median(n - 1):F2}x; pipelined dispatches {string.Join(" / ", pipelined)}");
                // resident mode: the accelerator's ResidencyDiagnostic after each job's block (process-wide running counts: diff consecutive lines)
                if (residentAb) Console.WriteLine($"[report] Wasm: {name}: ResidencyDiagnostic after the block: {wasm.GetType().GetProperty("ResidencyDiagnostic")?.GetValue(wasm) ?? "(none)"}");
            }
            True(failures.Count == 0, string.Join("\n", failures.Take(10)));
        }
        finally
        {
            WasmAccelerator.SizeWorkersByCost = workers;
            WasmAccelerator.KeepBuffersInPlace = inPlace;
            if (residentBefore != null) residentProperty!.SetValue(null, residentBefore);
            if (Environment.GetEnvironmentVariable("CODECS_WASM_AB_MODE") == "barrier")
            {
                typeof(WasmAccelerator).GetProperty("BarrierMinThreadsPerWorker")?.SetValue(null, 1);
                typeof(WasmAccelerator).GetProperty("ChooseBarrierWorkersByTime")?.SetValue(null, true);   // the package's default
            }
            ReleaseAccelerator(ctx, acc);
        }
    }

    /// <summary>Samples per channel of the FLAC clip above.</summary>
    private const int FlacEncoder5Seconds = 54 * 4096;   // the encoder takes whole 4096-sample blocks: 5.0 s
}
