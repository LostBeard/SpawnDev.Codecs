using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;
using SpawnDev.ILGPU;
using System.Runtime.CompilerServices;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>
/// Whether AV1 can be decoded and encoded on a device. AMD's OpenCL compiler for older cards (seen with version 3584.0 on a Radeon RX 590, Windows, drivers 26.11.2 and 26.12.1) makes wrong code for
/// valid kernels: threads that leave a loop before others miss what comes after it, comparisons give the opposite, variables lose their value. AV1's kernels meet all three: the pictures are wrong,
/// and a launch can write to wrong places and end the program. Such a device is found by what its compiler does, not by its name: a small kernel that shows the first of these faults runs once.
/// It knows the compilers that have this fault; it does not prove the others right where a later version repairs this one alone (no small kernel shows those).
/// </summary>
internal static class Av1Support
{
    /// <summary>
    /// Thread = a cell: 1 to b where a has 1 or 2, which is also how many turns the outer loop takes. Where some threads of 64 take two turns, the compiler above loses those that take one: they never
    /// come to the store. As OpenCL text and not as a kernel in C#, because it is that text which the compiler gets wrong: with int for bool, or as ILGPU writes the same loops, it is right.
    /// </summary>
    private const string LeaveEarly = """
        kernel void k(global const int* in, global int* out)
        {
            int i, r, c;
            bool a, b, d;
            i = get_global_id(0);
            r = in[i] == 2 ? -1 : 0;
            a = 1;
        outer: ;
            if (r <= 0) goto body;
            if (a) out[i] = 1;
            return;
        body: ;
            c = -1; b = a;
        inner: ;
            if (c <= 0) goto test;
            r = r + 1; a = b;
            goto outer;
        test: ;
            if (in[i] > 0) { d = b; goto next; }
            d = 0;
        next: ;
            c = c + 1; b = d;
            goto inner;
        }
        """;

    private const int Threads = 4096;

    private static readonly ConditionalWeakTable<Accelerator, Task<int>> s_lost = new();

    /// <summary>Whether AV1's kernels run right on <paramref name="accelerator"/>. The first call on an OpenCL device runs a kernel.</summary>
    public static async Task<bool> IsSupportedAsync(Accelerator accelerator)
        => accelerator.AcceleratorType != AcceleratorType.WebGL && await LostThreadsAsync(accelerator) == 0;

    /// <summary>Throws where the OpenCL compiler makes wrong code.</summary>
    public static async Task RequireAsync(Accelerator accelerator)
    {
        if (await LostThreadsAsync(accelerator) > 0)
            throw new NotSupportedException($"AV1 does not run on {accelerator.Name} with OpenCL: this driver's OpenCL compiler makes wrong code for valid kernels (threads that leave a loop early miss " +
                "what comes after it), and the pictures would be wrong. Take another device, or the CPU (AcceleratorType.Velocity).");
    }

    /// <summary>How many of the threads of <see cref="LeaveEarly"/> do not do what it says; 0 where it is not asked.</summary>
    internal static Task<int> LostThreadsAsync(Accelerator accelerator)
    {
        if (accelerator is not CLAccelerator device) return Task.FromResult(0);
        lock (s_lost)
        {
            if (s_lost.TryGetValue(device, out var known) && known is { IsFaulted: false, IsCanceled: false }) return known;
            s_lost.Remove(device);
            var found = CountLostAsync(device);
            s_lost.Add(device, found);
            return found;
        }
    }

    private static async Task<int> CountLostAsync(CLAccelerator device)
    {
        // of 64 threads 24 take a turn, and 8 of these a second one in every other 64: the 16 beside them are lost there, 512 in all
        int[] turns = Enumerable.Range(0, Threads).Select(i => i % 64 >= 24 ? 0 : i % 128 < 8 ? 2 : 1).ToArray();
        using var passes = device.Allocate1D(turns);
        using var reached = device.Allocate1D<int>(Threads);
        reached.MemSetToZero();
        if (!Launch(device, passes.Buffer.NativePtr, reached.Buffer.NativePtr)) return 0;   // it does not take this text: nothing is known against it
        int[] result = await reached.CopyToHostAsync();
        return Enumerable.Range(0, Threads).Count(i => result[i] != (turns[i] > 0 ? 1 : 0));
    }

    private static unsafe bool Launch(CLAccelerator device, IntPtr passes, IntPtr reached)
    {
        var api = CLAPI.CurrentAPI;
        if (api.CreateProgram(device.NativePtr, LeaveEarly, out IntPtr program) != CLError.CL_SUCCESS) return false;
        IntPtr kernel = IntPtr.Zero;
        try
        {
            if (api.BuildProgram(program, new[] { device.DeviceId }, "") != CLError.CL_SUCCESS || api.CreateKernel(program, "k", out kernel) != CLError.CL_SUCCESS) return false;
            CLException.ThrowIfFailed(api.SetKernelArgument(kernel, 0, passes));
            CLException.ThrowIfFailed(api.SetKernelArgument(kernel, 1, reached));
            IntPtr threads = Threads;
            CLException.ThrowIfFailed(api.LaunchKernelUnsafe(((CLStream)device.DefaultStream).CommandQueue, kernel, 1, null, &threads, null));   // the driver's group size: with groups of 1 it is right
            return true;
        }
        finally
        {
            if (kernel != IntPtr.Zero) api.ReleaseKernel(kernel);   // (what is launched keeps them)
            api.ReleaseProgram(program);
        }
    }
}
