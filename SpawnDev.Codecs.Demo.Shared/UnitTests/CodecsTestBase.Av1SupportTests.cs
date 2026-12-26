using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// What the OpenCL compiler makes of a kernel that one of AMD's loses threads in (Av1Support): nothing is lost on other devices, and AV1 is supported. Where threads are lost, decoder and encoder
    /// throw a NotSupportedException that says why, before they build a kernel.
    /// </summary>
    [TestMethod]
    public async Task Av1Support_FindsWhatTheCompilerDoes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            int lost = await Av1Support.LostThreadsAsync(acc);
            bool supported = await Av1DecoderGpu.IsSupportedAsync(acc);
            Console.WriteLine($"[report] {acc.AcceleratorType} {acc.Name}: {lost} of 4096 threads are lost; AV1 is {(supported ? "" : "not ")}supported");
            Equal(lost == 0 && acc.AcceleratorType != AcceleratorType.WebGL, supported, "supported");
            if (lost == 0) return;
            using var dec = new Av1DecoderGpu(acc);
            using var enc = new Av1InterFrameEncoderGpu(acc);
            True((await CaughtAsync<NotSupportedException>(() => dec.WarmUpAsync())).Message.Contains("OpenCL"), "the decoder's message");
            True((await CaughtAsync<NotSupportedException>(() => enc.WarmUpAsync())).Message.Contains("OpenCL"), "the encoder's message");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
