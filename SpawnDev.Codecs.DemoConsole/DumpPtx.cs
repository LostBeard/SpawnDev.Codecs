using System.Reflection;
using System.Text.RegularExpressions;
using ILGPU;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.PTX;
using ILGPU.Runtime.Cuda;
using SpawnDev.Codecs.Images.Texture;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.DemoConsole;

/// <summary>
/// Writes the code ILGPU generates for one (implicitly grouped) kernel of the library, to inspect it offline:
/// PTX for `ptxas -v` (registers, spills, local memory), or the WebGL GLSL with its transform-feedback output count
/// (each store site of an output view is one; a WebGL device captures at most
/// MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS, 120 on the test machine).
///
/// Run: SpawnDev.Codecs.DemoConsole dump-ptx Namespace.Type MethodName out.ptx
///      SpawnDev.Codecs.DemoConsole dump-glsl Namespace.Type MethodName out.glsl
///      SpawnDev.Codecs.DemoConsole dump-wgsl Namespace.Type MethodName out.wgsl   (WebGPU; counts the emulated 64-bit helper calls;
///      DUMP_F64=ieee for kernels loaded under F64EmulationMode.Ieee)
/// </summary>
internal static class DumpPtx
{
    public static int Run(string[] args)
    {
        if (args.Length < 4)
        {
            Console.WriteLine("usage: dump-ptx|dump-glsl|dump-wgsl <Namespace.Type> <MethodName> <out file>");
            return 2;
        }
        var type = typeof(BcnEncoderGpu).Assembly.GetType(args[1], throwOnError: true)!;
        // a generic VP9 reconstruction kernel: "Name" = its 8-bit instantiation, "Name#hbd" = the high-bit-depth one
        bool hbd = args[2].EndsWith("#hbd");
        string name = hbd ? args[2][..^4] : args[2];
        var method = type.GetMethod(name, BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)
            ?? throw new ArgumentException($"{args[1]}.{args[2]} not found");
        if (method.IsGenericMethodDefinition)
            method = method.MakeGenericMethod(hbd ? typeof(SpawnDev.Codecs.Video.Vp9.Decoder.Vp9Bits16) : typeof(SpawnDev.Codecs.Video.Vp9.Decoder.Vp9Bits8));
        if (args[0] == "dump-wgsl")
        {
            // DUMP_F64=ieee: the F64 emulation of kernels loaded under F64EmulationScope.Use(Ieee) (the VP8L encoder's)
            using var f64 = Environment.GetEnvironmentVariable("DUMP_F64") == "ieee" ? F64EmulationScope.Use(F64EmulationMode.Ieee) : null;
            var gen = ShaderCompiler.Generate(method, CapabilityProfiles.WebGPUBaseline);
            File.WriteAllText(args[3], gen.Source);
            // WGSL has no 64-bit integers: SpawnDev.ILGPU emulates them (vec2<u32>) with helper functions named _i64_* / _u64_*
            int i64 = Regex.Matches(gen.Source, @"\b_[iu]64_\w+\(").Count;
            Console.WriteLine($"{args[1]}.{args[2]}: {gen.Source.Length} chars of WGSL, {i64} emulated 64-bit helper calls -> {args[3]}");
            return 0;
        }
        if (args[0] == "dump-glsl")
        {
            var gen = ShaderCompiler.Generate(method, CapabilityProfiles.WebGL2Baseline);
            File.WriteAllText(args[3], gen.Source);
            int outputs = Regex.Matches(gen.Source, @"^\s*(flat\s+)?out\s+\w+\s+\w+", RegexOptions.Multiline).Count;
            Console.WriteLine($"{args[1]}.{args[2]}: {gen.Source.Length} chars of GLSL, {outputs} transform-feedback outputs -> {args[3]}");
            return 0;
        }
        using var ctx = Context.Create(b => b.Cuda());
        using var acc = ctx.CreateCudaAccelerator(0);
        var kernel = (PTXCompiledKernel)acc.CompileKernel(EntryPointDescription.FromImplicitlyGroupedKernel(method));
        File.WriteAllText(args[3], kernel.PTXAssembly);
        Console.WriteLine($"{args[1]}.{args[2]}: {kernel.PTXAssembly.Length} chars of PTX -> {args[3]}");
        return 0;
    }
}
