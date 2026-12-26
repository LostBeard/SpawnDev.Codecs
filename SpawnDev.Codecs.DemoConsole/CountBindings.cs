// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// count-bindings [filter]: the WebGPU storage buffers every kernel of the library binds, from shaders generated here (no GPU, no
// browser). Chrome allows a shader 10 on Macs; a kernel with more works on the GPUs we develop on and throws there. The embedded
// shaders have their own checks (EmbeddedShaders_FitTheStorageBindingLimit, scripts/dev/validate-embedded-shaders.py); this one
// covers the kernels that compile at run time too. Exit code 1 when a kernel is over the limit.

using System.Reflection;
using ILGPU;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;

internal static class CountBindings
{
    private const int Limit = 10;

    /// <summary>A kernel by its shape: static, void, an index first, whatever its name, or (generic, explicitly grouped) a name that says so; only unmanaged parameters.</summary>
    private static bool IsKernel(MethodInfo m)
    {
        if (m.ReturnType != typeof(void) || m.GetParameters() is not { Length: > 1 } ps) return false;
        if (ps.Any(p => p.ParameterType.IsByRef || !p.ParameterType.IsValueType)) return false;
        if (IsIndex(ps[0].ParameterType) && !m.IsGenericMethodDefinition) return true;
        bool named = m.Name.Contains("Kernel", StringComparison.Ordinal) || m.Name.EndsWith("Stage", StringComparison.Ordinal);
        return named && ps.Any(p => IsView(p.ParameterType));
    }

    private static bool IsIndex(Type t) => typeof(IIndex).IsAssignableFrom(t);

    private static bool IsView(Type t) => t.IsGenericType && t.Name.StartsWith("ArrayView", StringComparison.Ordinal);

    public static int Run(string[] args)
    {
        string filter = args.Length > 1 ? args[1] : "";
        // a folder for the shaders, one file a kernel: for scripts that look at all of them
        string? folder = args.Length > 2 ? args[2] : null;
        if (folder != null) System.IO.Directory.CreateDirectory(folder);
        const BindingFlags all = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        var methods = typeof(VideoLoaderGpu).Assembly.GetTypes().SelectMany(t => t.GetMethods(all)).Where(IsKernel)
            .Where(m => $"{m.DeclaringType!.Name}.{m.Name}".Contains(filter, StringComparison.OrdinalIgnoreCase))
            .OrderBy(m => m.DeclaringType!.FullName).ThenBy(m => m.Name).ToList();
        var counts = new List<(string Kernel, int Count)>();
        var notGenerated = new List<string>();
        foreach (var m in methods)
        {
            string name = $"{m.DeclaringType!.Name}.{m.Name}";
            try
            {
                // the VP9 reconstruction kernels are generic over the sample type: the 8-bit one (the parameters are the same)
                var method = m.IsGenericMethodDefinition ? m.MakeGenericMethod(typeof(SpawnDev.Codecs.Video.Vp9.Decoder.Vp9Bits8)) : m;
                var gen = ShaderCompiler.Generate(method, CapabilityProfiles.WebGPUBaseline, null, explicitlyGrouped: !IsIndex(m.GetParameters()[0].ParameterType));
                if (folder != null) System.IO.File.WriteAllText(System.IO.Path.Combine(folder, $"{name}{(methods.Count(o => o.DeclaringType!.Name == m.DeclaringType.Name && o.Name == m.Name) > 1 ? "_" + m.MetadataToken : "")}.wgsl"), gen.Source ?? "");
                counts.Add((name, (gen.Source ?? "").Split("var<storage").Length - 1));
            }
            catch (Exception ex) { notGenerated.Add($"{name}: {(ex.InnerException ?? ex).Message.Split('\n')[0]}"); }
        }
        foreach (var (kernel, count) in counts.Where(c => c.Count > 8).OrderByDescending(c => c.Count).ThenBy(c => c.Kernel))
            Console.WriteLine($"{(count > Limit ? "OVER" : "    ")} {count,3}  {kernel}");
        foreach (var line in notGenerated) Console.WriteLine($"not generated: {line}");
        int over = counts.Count(c => c.Count > Limit);
        Console.WriteLine($"{counts.Count} kernels generated, {notGenerated.Count} not; {over} bind more than {Limit} storage buffers");
        return over > 0 || counts.Count == 0 ? 1 : 0;
    }
}
