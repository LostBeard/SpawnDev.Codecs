// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Diagnostics of first-use cost: on the browser backends loading a kernel compiles its shader (Chrome's WebGPU compiler
// spent 14.5 s on the MP3 encoder's kernels and ~1 min on Opus' on an RTX 2060, 2026-12-07). Encoders wrap their kernel
// loads in Timed; a test sets Sink to collect each kernel's name and seconds (the timing tests report them). Loads started
// together overlap: each kernel's seconds include its wait for the others, and their sum is more than the time that passed.

namespace SpawnDev.Codecs;

internal static class KernelLoadTrace
{
    /// <summary>Called with each kernel's name and load seconds while set (tests only; null in normal use).</summary>
    internal static Action<string, double>? Sink;

    /// <summary>Await a kernel load, timing it when <see cref="Sink"/> is set.</summary>
    internal static async Task<T> Timed<T>(string name, Task<T> load)
    {
        var sink = Sink;
        if (sink == null) return await load;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var kernel = await load;
        sink(name, sw.Elapsed.TotalSeconds);
        return kernel;
    }
}
