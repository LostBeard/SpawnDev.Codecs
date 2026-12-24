// FLAC encoder: the same file on every backend. The window, autocorrelation and LPC analysis compute in double; the
// coefficients (and so the file) depend on IEEE-754 binary64 rounding. WebGPU and WebGL emulate f64, and the encoder
// compiles those kernels with ILGPU's bit-exact Ieee emulation (F64EmulationScope). The expected MD5s were
// produced on the desktop CPU accelerator (native IEEE doubles); every backend must write the same bytes.
// Regenerate with FLAC_PRINT_MD5=1 on CpuCodecsTests (prints the table) when the encoder's output changes on purpose.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    // (name, channels, bits, level, block size) -> MD5 of the FLAC file the desktop CPU accelerator writes.
    private static readonly (string Name, int Channels, int Bits, FlacEncodeOptions Options, string Md5)[] FlacSameFileCases =
    {
        ("stereo16_l0", 2, 16, new() { CompressionLevel = 0 }, "e9d512d3e1fbb39da80c8ddc741f0a5a"),
        ("stereo16_l5", 2, 16, new() { CompressionLevel = 5 }, "d347bb61fc9d79bb262258a2555d62d4"),
        ("stereo16_l8", 2, 16, new() { CompressionLevel = 8 }, "7653d3caf61c478b880df3b75a72fb0a"),
        ("mono24_l8", 1, 24, new() { CompressionLevel = 8 }, "506c33a956c2b14ec9b373fa09bfab55"),
        ("stereo16_l8_b1152", 2, 16, new() { CompressionLevel = 8, BlockSize = 1152 }, "a599ce40b344c7c98697b4ef80c92540"),
        ("stereo20_l7_b2048", 2, 20, new() { CompressionLevel = 7, BlockSize = 2048 }, "df93b8b74db570f7b480dc5186f8cad2"),
        ("mono16_every_window", 1, 16, new() { CompressionLevel = 7, Windows = FlacWindow.Parse(FlacAllWindows) }, "10eee2e726639ae1ca3f5e29dc1b4e52"),
        ("stereo31_order32", 2, 31, new() { CompressionLevel = 8, MaxLpcOrder = 32, MaxPartitionOrder = 10, SeekPointInterval = 5000, SeekPlaceholders = 1 }, "97bf1d1f515babb89d916c38bd1d03a1"),
        ("mono16_precision9", 1, 16, new() { CompressionLevel = 6, CoefficientPrecision = 9, LimitMinBitrate = true, OrdersPerWindow = 32 }, "18ece3b09923959891362297c0e47976"),
    };

    [TestMethod(Timeout = 1200000)]
    public async Task FlacEncoderGpu_SameFileOnEveryBackend()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            bool print = Environment.GetEnvironmentVariable("FLAC_PRINT_MD5") == "1";
            using var enc = new FlacEncoderGpu(acc);
            var failures = new List<string>();
            int seed = 7;
            foreach (var c in FlacSameFileCases)
            {
                int[] pcm = FlacEncSynth(20000, c.Channels, c.Bits, seed++);
                byte[] file = await enc.EncodeAsync(pcm, c.Channels, 44100, c.Bits, c.Options);
                string md5 = Md5Hex(file);
                if (print) Console.WriteLine($"FLAC_MD5 {c.Name} {md5}");
                else if (md5 != c.Md5) failures.Add($"{c.Name}: {md5}, desktop {c.Md5} ({file.Length} bytes)");
            }
            if (print) throw new UnsupportedTestException("FLAC_PRINT_MD5=1: printed the table instead of checking it.");
            True(failures.Count == 0, $"{acc.AcceleratorType}: FLAC files differ from the desktop's:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
