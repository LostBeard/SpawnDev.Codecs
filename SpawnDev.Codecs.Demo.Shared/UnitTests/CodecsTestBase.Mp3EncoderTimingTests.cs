// MP3 encode time by phase, on every lane (browser included), for 3 s of 24 kHz mono speech-like audio at V0 (Lore,
// SpawnGen 2026-12-07: Save Audio mp3 V0 of a few seconds of Kokoro speech took 55 s in Chrome WebGPU, 5 s on CUDA, first
// use): a cold first encode on a fresh encoder (the kernels it loads, by group), the rest of the kernels (WarmUpAsync), a
// warm encode, and 60 s of audio. Measured 2026-12-07 (RTX 4070, Chrome WebGPU): the encode itself is 0.08 s on both
// lanes, the first use was kernel loads (14.5 s, the budgeted quantizer alone 9.2 s, which a VBR encode needs only for
// frames over the highest rate). The encodes of the same input must give the same file.
// Mp3EncoderGpu_VbrOverTheTopRate_RequantizedFramesDecode: noise bursts at V0 need more than 320 kbps in some frames: those
// are re-quantized to the top rate's budget (the quantizer then loads), and the file still decodes.

using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_Speech24kVbr0_LoadAndEncodeTimes()
    {
        RequireBenchmarks();   // a measurement, not a check: CODECS_BENCH=1 runs it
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
            // each kernel's load time (on WebGPU the shader compile and pipeline creation)
            var loads = new List<(string Name, double Seconds)>();
            KernelLoadTrace.Sink = (name, sec) => loads.Add((name, sec));
            var sw = System.Diagnostics.Stopwatch.StartNew();
            byte[] first;
            double t1, warm;
            List<(string Name, double Seconds)> coldLoads;
            try
            {
                first = await enc.EncodeAsync(pcm, 1, rate, options);   // cold: loads what a mono V0 encode needs
                t1 = sw.Elapsed.TotalSeconds;
                coldLoads = loads.ToList();
                loads.Clear();
                sw.Restart();
                await enc.WarmUpAsync();   // the rest of the kernels, and two short encodes
                warm = sw.Elapsed.TotalSeconds;
            }
            finally { KernelLoadTrace.Sink = null; }
            Console.WriteLine($"[report] {acc.AcceleratorType}: MP3 V0 cold first encode {t1:F2} s ({coldLoads.Sum(l => l.Seconds):F2} s of kernel loads, which overlap: " +
                string.Join(", ", coldLoads.OrderByDescending(l => l.Seconds).Take(6).Select(l => $"{l.Name} {l.Seconds:F2}")) + ")");
            Console.WriteLine($"[report] {acc.AcceleratorType}: MP3 warm-up {warm:F2} s ({loads.Sum(l => l.Seconds):F2} s of loads of the other kernels, which overlap: " +
                string.Join(", ", loads.OrderByDescending(l => l.Seconds).Take(6).Select(l => $"{l.Name} {l.Seconds:F2}")) + ")");
            True(!coldLoads.Any(l => l.Name == "QuantizeKernel"), "a VBR encode with no frame over the top rate loaded the budgeted quantizer");
            sw.Restart();
            var second = await enc.EncodeAsync(pcm, 1, rate, options);
            double t2 = sw.Elapsed.TotalSeconds;
            Console.WriteLine($"[report] {acc.AcceleratorType}: MP3 V0, {seconds} s of 24 kHz mono: first encode {t1:F2} s (cold), " +
                $"second {t2:F2} s, {first.Length} B");
            True(first.Length > 1000, $"{first.Length} B");
            EqualBytes(first, second, "the same input encodes to the same file");
            // throughput on a longer clip (the speech 20 times, 60 s)
            var longPcm = new float[pcm.Length * 20];
            for (int k = 0; k < 20; k++) pcm.CopyTo(longPcm, k * pcm.Length);
            sw.Restart();
            var longFile = await enc.EncodeAsync(longPcm, 1, rate, options);
            double tLong = sw.Elapsed.TotalSeconds;
            Console.WriteLine($"[report] {acc.AcceleratorType}: MP3 V0, 60 s of 24 kHz mono: encode {tLong:F2} s, {longFile.Length} B");
            // the files' identity across code changes that must not change them (hash in the run log)
            var cbr = await enc.EncodeAsync(longPcm, 1, rate, new Mp3EncodeOptions { BitrateKbps = 64 });
            static string H(byte[] f) => Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(f)).Substring(0, 16);
            Console.WriteLine($"[report] {acc.AcceleratorType}: MP3 hashes: V0 3 s {H(first)}, V0 60 s {H(longFile)}, CBR 64k 60 s {H(cbr)} ({cbr.Length} B)");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderGpu_VbrOverTheTopRate_RequantizedFramesDecode()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            // bursts of full-scale noise (10 ms on, 10 ms off), stereo 48 kHz, V0: each attack's short blocks ask for more than
            // a 320 kbps frame holds (measured 2026-12-07 on CUDA: 36 of 43 frames; steady noise, dense tones and clicks reach
            // no such frame)
            const int rate = 48000, ch = 2, n = rate;
            var r = new Random(320);
            var pcm = new float[n * ch];
            for (int i = 0; i < n; i++)
                for (int c = 0; c < ch; c++) pcm[i * ch + c] = (i / 480) % 2 == 0 ? (float)(r.NextDouble() * 2 - 1) * 0.98f : 0f;
            using var enc = new Mp3EncoderGpu(acc);
            var file = await enc.EncodeAsync(pcm, ch, rate, new Mp3EncodeOptions { VbrQuality = 0 });
            long requant = enc.LastRequantFrames;
            True(requant > 0, "no frame went over the highest rate: the test does not reach the re-quantization");
            // every frame after the Info frame at 320 kbps or under, frame headers in sequence (walk the headers)
            int at = 0, frames = 0, top = 0;
            if (file.AsSpan().StartsWith("ID3"u8))
            {
                // an ID3v2 tag first: 10-byte header, syncsafe size, a 10-byte footer when flagged
                int size = (file[6] << 21) | (file[7] << 14) | (file[8] << 7) | file[9];
                at = 10 + size + ((file[5] & 0x10) != 0 ? 10 : 0);
            }
            while (at + 4 <= file.Length && file[at] == 0xFF && (file[at + 1] & 0xE0) == 0xE0)
            {
                int brIndex = file[at + 2] >> 4, pad = (file[at + 2] >> 1) & 1;
                True(brIndex is > 0 and < 15, $"frame {frames}: bit rate index {brIndex}");
                if (brIndex == 14) top++;
                at += 144000 * Mp3Rate(brIndex) / rate + pad;
                frames++;
            }
            True(at == file.Length || file.AsSpan(at).StartsWith("TAG"u8), $"the frame walk stops at {at} of {file.Length}");
            // (a frame in which only one granule needs more than its 4095 bits may have a lower rate)
            True(top > 0, $"{requant} re-quantized frames, {top} frames at 320 kbps");
            if (!OperatingSystem.IsBrowser())
            {
                // FFmpeg decodes it without an error (strict), to at least the input's length (stereo, interleaved)
                var decoded = FfmpegOracle.DecodeFloat(file, ".mp3");
                True(decoded.Length / ch >= n, $"{decoded.Length / ch} samples decoded of {n}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: MP3 V0 noise: {requant} of {frames} frames re-quantized, {top} at 320 kbps, {file.Length} B");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>MPEG-1 Layer III bit rates (kbps) by index.</summary>
    private static int Mp3Rate(int index) => new[] { 0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320 }[index];
}
