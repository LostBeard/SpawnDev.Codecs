using Microsoft.Extensions.DependencyInjection;
using SpawnDev.Codecs.DemoConsole;
using SpawnDev.Codecs.DemoConsole.UnitTests;
using SpawnDev.UnitTesting;

// Diagnostic commands (offline, no test harness). `wasm-vp9-dump` measures the VP9
// frame-entropy walker's EncodeFrameBody Wasm locals — the before/after for Geordi's
// CumulativeInlinedILBudget fix (ILGPU 4.9.16-local.1).
if (args.Length > 0 && args[0] == "wasm-vp9-dump")
    return await WasmVp9Dump.Run();

// `weightpack-bench <file.safetensors> [maxMB] [cuda|opencl|cpu] [reps]`: WeightPackGpu on real model weights.
if (args.Length > 0 && args[0] == "weightpack-bench")
    return await WeightPackBench.Run(args);

// `gdeflate-bench <file.gdf> <original> [cuda|opencl|cpu] [reps]`: GDeflateDecompressorGpu on a reference stream.
if (args.Length > 0 && args[0] == "gdeflate-bench")
    return await GDeflateBench.Run(args);

// `gdeflate-encode <in> <out.gdf> [level] [cpu|cuda|opencl]`: GDeflateCompressorGpu, for the reference check.
if (args.Length > 0 && args[0] == "gdeflate-encode")
    return await GDeflateEncode.Run(args);

// `zlib-encode <in> <out.zz> [level] [cpu|cuda|opencl] [time] [wave]`: ZlibCompressorGpu speed bench.
if (args.Length > 0 && args[0] == "zlib-encode")
    return await ZlibEncode.Run(args);

// `bcn-encode <in.rgba> <width> <height> <bc1|bc3|bc4|bc5|bc7> <out> [cpu|cuda|opencl] [time]`: BcnEncoderGpu speed bench.
if (args.Length > 0 && args[0] == "bcn-encode")
    return await BcnEncode.Run(args);

// `vp9-encode-bench <clip.webm> [--backend cpu|velocity|cuda|opencl] [--frames N] [--q 20,40,60] [--intervals 1,128]
// [--out dir]`: VideoFileEncoderGpu (VP9) on a real clip: video bytes, PSNR and speed per quantizer and key frame interval.
if (args.Length > 0 && args[0] == "vp9-encode-bench")
    return await Vp9EncodeBench.Run(args);

// `av1-encode-bench [--backend cpu|velocity|cuda|opencl] [--size 832x480] [--frames 12] [--warmup 2] [--q 40]`:
// Av1KeyframeEncoderGpu on a synthetic picture already on the accelerator: time per keyframe and encoded size.
if (args.Length > 0 && args[0] == "av1-encode-bench")
    return await Av1EncodeBench.Run(args);

// `vp9-key-bench [--backend cpu|velocity|cuda|opencl] [--size 512x512] [--frames 12] [--q 40] [--stages 1]`:
// Vp9KeyframeEncoderGpu on a synthetic picture already on the accelerator: time per key frame (and per stage).
if (args.Length > 0 && args[0] == "vp9-key-bench")
    return await Vp9KeyBench.Run(args);

// `vp9-lf-bench <file> [--backend ...] [--frames 20] [--reps 3]`: the VP9 loop filter's time per frame on a backend, as it
// is and with every thread group inactive (launch + barrier cost only).
if (args.Length > 0 && args[0] == "vp9-lf-bench")
    return await Vp9LfBench.Run(args);

// `webp-anim-bench <frames folder> [--backend ...] [--mode rect|anim|lossy] [--quality 80] [--stages 1]`: animated WebP
// encode time + size of a folder of PNG frames (Lore's SpawnGen Save Animated WEBP report).
if (args.Length > 0 && args[0] == "webp-anim-bench")
    return await WebPAnimBench.Run(args);

// `vp9-psnr <source.webm> <encoded1.webm> [...] [--backend ...] [--frames N] [--label text]`: video bytes and PSNR (RGB
// and luma) of encoded WebM files against a source clip, e.g. libvpx's files of a clip beside this library's.
if (args.Length > 0 && args[0] == "vp9-psnr")
    return await Vp9PsnrCompare.Run(args);

// `alph-ref-check [fixture dir|options|-] [name filter|-] [method|-] [repeat]`: the CPU reference port of libwebp's ALPH encoder
// against libwebp 1.6.0's own payloads (TestData/WebPAlphLibwebp; 'options': every alpha option,
// TestData/WebPAlphOptionsLibwebp): identical / first differing byte per fixture.
if (args.Length > 0 && args[0] == "alph-ref-check")
    return AlphRefCheck.Run(args);

// `lossless-ref-check [fixture dir|-] [name filter|-] [method|-] [repeat]`: the CPU reference port of libwebp's lossless
// still encoder against libwebp 1.6.0's own files (TestData/WebPLosslessLibwebp): identical / first differing byte.
if (args.Length > 0 && args[0] == "lossless-ref-check")
    return LosslessRefCheck.Run(args);

// `vp8l-gpu-check <stage> [cpu|cuda]`: the libwebp-faithful VP8L encoder's accelerator stages against the CPU reference
if (args.Length > 0 && args[0] == "vp8l-bench")
{
    SpawnDev.Codecs.Images.WebP.Lossless.Vp8lEncoderGpu.Timing = Environment.GetEnvironmentVariable("VP8L_TIMING") == "1";
    return await SpawnDev.Codecs.DemoConsole.Vp8lBench.Run(args);
}
if (args.Length > 0 && args[0] == "vp8l-gpu-check")
    return SpawnDev.Codecs.DemoConsole.Vp8lGpuCheck.Run(args);

// `dump-ptx|dump-glsl <Namespace.Type> <MethodName> <out>`: one kernel's PTX (for ptxas -v) or WebGL GLSL (+ its
// transform-feedback output count).
if (args.Length > 0 && (args[0] == "dump-ptx" || args[0] == "dump-glsl" || args[0] == "dump-wgsl"))
    return DumpPtx.Run(args);

// count-bindings [filter] [folder]: the WebGPU storage buffers each kernel binds (at most 10 on a Mac); writes the shaders into the folder
if (args.Length > 0 && args[0] == "count-bindings")
    return CountBindings.Run(args);

// Run SpawnDev.UnitTesting unit tests on desktop .NET via PlaywrightMultiTest harness.
try
{
    var services = new ServiceCollection();
    // One concrete test class per desktop ILGPU backend. Each currently inherits all
    // tests from CodecsTestBase; CELT kernel work will override per-backend accelerator.
    services.AddSingleton<CpuCodecsTests>();
    services.AddSingleton<CudaCodecsTests>();
    services.AddSingleton<OpenCLCodecsTests>();
    services.AddSingleton<VelocityCodecsTests>();
    var sp = services.BuildServiceProvider();
    // one test by its name: the runner looks up just that one (listing every test of every loaded assembly takes about a second)
    var runner = new UnitTestRunner(sp, args.Length == 0 || args[0] == "--batch");
    // --batch <file>: every test named in the file ("Type.Method" per line) in this one process. Starting a process per
    // test costs ~0.75 s each (~90 min of a full desktop sweep). "BEGIN: name" before and "TEST: {...}" after each test
    // let scripts/dev/run-desktop-tests.ps1 -Batch charge a crash or hang to the test that was running and restart the
    // rest in a fresh process.
    if (args.Length == 2 && args[0] == "--batch")
    {
        foreach (var name in File.ReadAllLines(args[1]))
        {
            if (name.Length == 0) continue;
            Console.WriteLine($"BEGIN: {name}");
            var test = runner.Tests.FirstOrDefault(t => $"{t.TestTypeName}.{t.TestMethodName}" == name) ?? runner.ResolveSingleTest(name);
            if (test == null) { Console.WriteLine($"ERROR: Test not found: {name}"); continue; }
            var sw = System.Diagnostics.Stopwatch.StartNew();
            await runner.RunTest(test);
            Console.WriteLine("TEST: " + System.Text.Json.JsonSerializer.Serialize(new { Name = name, test.ResultText, test.Error, Ms = (long)sw.Elapsed.TotalMilliseconds }));
            Console.Out.Flush();
        }
        return 0;
    }
    await ConsoleRunner.Run(args, runner);
}
catch (Exception ex)
{
    Console.Error.WriteLine(ex.Message);
    return 1;
}
return 0;
