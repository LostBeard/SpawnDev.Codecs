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
    /// throw a NotSupportedException that says why.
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
            using var enc = new Av1KeyframeEncoderGpu(acc);
            foreach (var (what, call) in new (string, Func<Task>)[] { ("decoder", () => dec.WarmUpAsync()), ("encoder", () => enc.EncodeKeyFrameAsync(new byte[64 * 64], new byte[32 * 32], new byte[32 * 32], 64, 64)) })
                try
                {
                    await call();
                    True(false, $"the {what} runs");
                }
                catch (NotSupportedException e) { True(e.Message.Contains("OpenCL"), $"the {what}'s message is \"{e.Message}\""); }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
