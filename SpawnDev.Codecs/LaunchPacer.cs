// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Keeps the GPU queue short however many bounded launches a stage needs. Every serial codec stage runs as a chain of
// short launches (no launch may hold the GPU long: the desktop stalls and the OS watchdog resets the driver), but short
// launches alone are not enough in a browser: WebGPU records every dispatch into one command encoder until a flush, so a
// thousand short launches would reach the GPU as ONE long command buffer, and a long queue of submitted work has hung
// Chrome's GPU process (device lost) even when every single launch was short. So a launch loop reports each launch here:
// every FlushEvery launches the batch is submitted (Flush: no wait), every WaitEvery launches the loop waits for the GPU
// to finish (SynchronizeAsync), which bounds the work in flight to WaitEvery short launches. On desktop backends Flush is
// a no-op and the waits cost a round trip per WaitEvery launches.

using ILGPU.Runtime;

namespace SpawnDev.Codecs;

/// <summary>Bounds the GPU work in flight of a launch loop (see the file header).</summary>
public sealed class LaunchPacer
{
    /// <summary>Launches per submitted batch.</summary>
    public const int FlushEvery = 8;
    /// <summary>Launches between waits for completion (each launch is bounded to a few ms: at most ~0.3 s in flight).</summary>
    public const int WaitEvery = 32;

    /// <summary>Tests only (measurements): replace <see cref="FlushEvery"/> / <see cref="WaitEvery"/> for every pacer.</summary>
    internal static int? FlushEveryOverride, WaitEveryOverride;

    /// <summary>Tests only (measurements): launches reported to every pacer since the last reset.</summary>
    internal static long TotalLaunches;

    /// <summary>
    /// Tests only (measurements): while set, every pacer waits after each launch and adds the method that launched it and the milliseconds the
    /// GPU still needed for it, so a launch that a slow GPU cannot finish within the OS watchdog's limit shows by itself.
    /// </summary>
    internal static List<(string Owner, double Ms)>? LaunchTimes;

    private readonly Accelerator _accelerator;
    private readonly int _flushEvery, _waitEvery;
    private int _count;

    /// <summary>A pacer for launches on <paramref name="accelerator"/>.</summary>
    public LaunchPacer(Accelerator accelerator) : this(accelerator, FlushEvery, WaitEvery) { }

    /// <summary>
    /// A pacer for a loop of launches much shorter than "a few ms": waiting for the GPU every
    /// <paramref name="waitEvery"/> launches instead of <see cref="WaitEvery"/> keeps the work in flight as bounded (a
    /// wait in a browser is a submit plus a round trip to the GPU, ms each; the lossy WebP RD loop's ~1,400 tiny launches
    /// per frame spent ~17% of the frame in them at 8 / 32 in Chrome WebGPU, 2026-11-23).
    /// </summary>
    public LaunchPacer(Accelerator accelerator, int flushEvery, int waitEvery)
    {
        if (flushEvery < 1 || waitEvery < flushEvery) throw new ArgumentOutOfRangeException(nameof(waitEvery));
        _accelerator = accelerator;
        _flushEvery = flushEvery;
        _waitEvery = waitEvery;
    }

    /// <summary>Call after each launch: submits every <see cref="FlushEvery"/> launches, waits every <see cref="WaitEvery"/>.</summary>
    public ValueTask LaunchedAsync() => LaunchedAsync(null);

    /// <summary>
    /// <see cref="LaunchedAsync()"/> for a loop that replays recorded launches: <paramref name="owner"/> is the method that recorded this one (measurements),
    /// <paramref name="weight"/> how many launches it counts for (a long one among many tiny ones: more than 1).
    /// </summary>
    internal ValueTask LaunchedAsync(string? owner, int weight = 1)
    {
        int before = _count;
        _count += weight;
        Interlocked.Increment(ref TotalLaunches);
        if (LaunchTimes is { } times) return TimedAsync(times, owner ?? Caller());
        int wait = WaitEveryOverride ?? _waitEvery, flush = FlushEveryOverride ?? _flushEvery;
        if (_count / wait != before / wait) return new ValueTask(_accelerator.SynchronizeAsync());
        if (_count / flush != before / flush) _accelerator.Flush();
        return default;
    }

    /// <summary>
    /// The method of this library that called, as "Namespace.Type.Method" (measurements): the first one on the stack outside this class and without a name in
    /// <paramref name="skip"/>.
    /// </summary>
    internal static string Caller(params string[] skip)
    {
        // an async method's frame is its state machine's MoveNext: Type+<Method>d__n; a lambda's is Type+<>c__DisplayClass.<Method>b__n
        // (DiagnosticMethodInfo and not GetMethod: names are all that is needed, and a trimmed app has those)
        const string library = "SpawnDev.Codecs.", self = library + nameof(LaunchPacer);
        foreach (var frame in new System.Diagnostics.StackTrace().GetFrames())
        {
            if (System.Diagnostics.DiagnosticMethodInfo.Create(frame) is not { DeclaringTypeName: { } type } method) continue;
            if (!type.StartsWith(library) || type == self || type.StartsWith(self + "+")) continue;
            if (skip.Any(s => method.Name == s || method.Name.StartsWith($"<{s}>"))) continue;
            return $"{type[library.Length..]}.{method.Name}".Replace(".MoveNext", "");
        }
        return "?";
    }

    private async ValueTask TimedAsync(List<(string Owner, double Ms)> times, string owner)
    {
        var clock = System.Diagnostics.Stopwatch.StartNew();
        await _accelerator.SynchronizeAsync();
        times.Add((owner, clock.Elapsed.TotalMilliseconds));
    }

    /// <summary>
    /// The launches of <paramref name="times"/> by their owner: how many, the longest, and the longest <see cref="FlushEvery"/> in a row
    /// (what one submission can hold).
    /// </summary>
    internal static IEnumerable<(string Owner, int Launches, double Longest, double LongestBatch)> Summarize(List<(string Owner, double Ms)> times)
        => times.GroupBy(t => t.Owner).Select(g =>
        {
            var ms = g.Select(t => t.Ms).ToArray();
            double sum = 0, batch = 0;
            for (int i = 0; i < ms.Length; i++)
            {
                sum += ms[i] - (i >= FlushEvery ? ms[i - FlushEvery] : 0);
                batch = Math.Max(batch, sum);
            }
            return (g.Key, ms.Length, ms.Max(), batch);
        });
}
