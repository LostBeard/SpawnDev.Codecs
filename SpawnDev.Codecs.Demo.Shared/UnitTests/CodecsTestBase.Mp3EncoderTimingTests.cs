// MP3 encode time by phase, on every lane (browser included): the kernel loads (WarmUpAsync), a first encode and a
// second encode of 3 s of 24 kHz mono speech-like audio at V0 (Lore, SpawnGen 2026-12-07: Save Audio mp3 V0 of a few
// seconds of Kokoro speech took 55 s in Chrome WebGPU, 5 s on CUDA, first use). The two encodes must give the same file.

using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_Speech24kVbr0_LoadAndEncodeTimes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int rate = 24000, seconds = 3;
            // voiced speech-like: a gliding fundamental with harmonics, syllable envelopes, noise bursts (fricatives)
            var r = new Random(24);
            var pcm = new float[rate * seconds];
            double phase = 0;
            for (int i = 0; i < pcm.Length; i++)
            {
                double t = (double)i / rate;
                double f0 = 140 + 40 * Math.Sin(2 * Math.PI * 0.7 * t);
                phase += 2 * Math.PI * f0 / rate;
                double env = Math.Max(0, Math.Sin(2 * Math.PI * 3.1 * t));
                double v = 0;
                for (int h = 1; h <= 12; h++) v += Math.Sin(h * phase) / h;
                bool fricative = (int)(t * 3.1 * 2) % 5 == 4;
                pcm[i] = (float)(0.25 * env * v + (fricative ? 0.1 * (r.NextDouble() - 0.5) : 0.002 * (r.NextDouble() - 0.5)));
            }
            var options = new Mp3EncodeOptions { VbrQuality = 0 };
            using var enc = new Mp3EncoderGpu(acc);
            var sw = System.Diagnostics.Stopwatch.StartNew();
            await enc.WarmUpAsync();
            double warm = sw.Elapsed.TotalSeconds;
            sw.Restart();
            var first = await enc.EncodeAsync(pcm, 1, rate, options);
            double t1 = sw.Elapsed.TotalSeconds;
            sw.Restart();
            var second = await enc.EncodeAsync(pcm, 1, rate, options);
            double t2 = sw.Elapsed.TotalSeconds;
            Console.WriteLine($"[report] {acc.AcceleratorType}: MP3 V0, {seconds} s of 24 kHz mono: kernel loads + warm-up {warm:F2} s, " +
                $"first encode {t1:F2} s, second {t2:F2} s, {first.Length} B");
            True(first.Length > 1000, $"{first.Length} B");
            EqualBytes(first, second, "the same input encodes to the same file");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
