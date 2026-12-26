// ADPCM from SoundFileEncoderGpu: byte for byte what the reference in Python writes (scripts/audio/make_adpcm_encoder_fixtures.py, whose mono and stereo files ffmpeg decodes to the samples the search foresaw), and
// files of every kind that load again with as many samples as went in.
using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Audio.Adpcm;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private static readonly SoundFileSamples[] AdpcmForms = [SoundFileSamples.AdpcmMicrosoft, SoundFileSamples.AdpcmIma, SoundFileSamples.AdpcmIma3];

    /// <summary>The sound of the fixture script: a tone that rises, noise at full scale, next to nothing, edges, a quiet tone with some noise.</summary>
    private static float[] AdpcmSoundOfTheReference(int frames, int channels)
    {
        var x = new float[frames * channels];
        uint state = 12345;
        var phase = new int[channels];
        for (int i = 0; i < frames; i++)
            for (int c = 0; c < channels; c++)
            {
                state = state * 1664525 + 1013904223;
                int r = (int)(state >> 16) - 32768;
                phase[c] = phase[c] + 331 + 97 * c + (i >> 3) & 0xFFFF;
                int tone = Math.Abs(phase[c] - 32768) - 16384;
                int v = (i / 2500 % 5) switch
                {
                    0 => (tone * 7 >> 2) + (r >> 7),
                    1 => r,
                    2 => 57 + (r & 3),
                    3 => (i / 37 + c & 1) != 0 ? 32767 : -32768,
                    _ => (tone >> 4) + (r >> 10),
                };
                x[i * channels + c] = Math.Clamp(v, -32768, 32767) / 32768f;
            }
        return x;
    }

    /// <summary>The bytes of the reference: every kind, small and large blocks, one way to 16, and the same in rounds of a few blocks.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task SoundFileEncoderGpu_Adpcm_SameBytesAsTheReference()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            var enc = new SoundFileEncoderGpu(acc);
            var failures = new List<string>();
            var lines = ReadEmbeddedText("SpawnDev.Codecs.Demo.Shared.TestData.SoundEnc.adpcm.tsv").Split(['\n', '\r'], StringSplitOptions.RemoveEmptyEntries);
            foreach (var line in lines)
            {
                var f = line.Split('\t');
                int kind = int.Parse(f[0]), bits = int.Parse(f[1]), channels = int.Parse(f[2]), block = int.Parse(f[3]), ways = int.Parse(f[4]), bytes = int.Parse(f[5]);
                var options = new SoundFileOptions
                {
                    Kind = kind == 2 ? SoundFileKind.Aiff : SoundFileKind.Wav,
                    Samples = kind == 0 ? SoundFileSamples.AdpcmMicrosoft : bits == 3 ? SoundFileSamples.AdpcmIma3 : SoundFileSamples.AdpcmIma,
                    AdpcmBlockBytes = kind == 2 ? null : block,
                    AdpcmSearch = ways,
                };
                var sound = AdpcmSoundOfTheReference(12700, channels);
                foreach (int round in new[] { 1 << 21, 5000 })
                {
                    enc.AdpcmRound = round;
                    byte[] file = await enc.EncodeAsync(sound, channels, 44100, options);
                    string hash = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(file.AsSpan(file.Length - bytes - (bytes & 1), bytes))).ToLowerInvariant();
                    if (hash != f[6]) failures.Add($"{string.Join(' ', f[..6])}, {round} samples a round: other bytes");
                }
            }
            True(lines.Length > 30 && failures.Count == 0, $"{failures.Count} of {2 * lines.Length}:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Every kind of file with ADPCM comes back through AudioLoaderGpu, and on the desktop through ffmpeg, with the same samples from both, as many as went in, and near the original.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task SoundFileEncoderGpu_Adpcm_LoadsAgain()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            var enc = new SoundFileEncoderGpu(acc);
            using var loader = new AudioLoaderGpu(acc);
            var failures = new List<string>();
            foreach (var kind in new[] { SoundFileKind.Wav, SoundFileKind.Wave64, SoundFileKind.Aiff, SoundFileKind.Caf })
                foreach (var form in kind is SoundFileKind.Aiff or SoundFileKind.Caf ? [SoundFileSamples.AdpcmIma] : AdpcmForms)
                    foreach (var (channels, rate) in kind is SoundFileKind.Aiff or SoundFileKind.Caf ? new[] { (1, 8000), (2, 44100), (6, 48000) } : [(1, 8000), (2, 44100)])
                    {
                        string name = $"{kind} {form} {channels} ch {rate} Hz";
                        var sound = Mp3FormSound(rate, channels, 1);
                        int frames = sound.Length / channels;
                        byte[] file = await enc.EncodeAsync(sound, channels, rate, new SoundFileOptions { Kind = kind, Samples = form });
                        var loaded = (await loader.LoadAsync(file)).Audio!;
                        // AIFC counts packets of 64 samples
                        int expected = kind == SoundFileKind.Aiff ? (frames + 63) / 64 * 64 : frames;
                        if (loaded.Channels != channels || loaded.SampleRate != rate || loaded.Samples.Length != expected * channels)
                        {
                            failures.Add($"{name}: loads as {loaded.Samples.Length / Math.Max(1, loaded.Channels)} samples, {loaded.Channels} channels, {loaded.SampleRate} Hz; {frames} went in");
                            continue;
                        }
                        double signal = 0, noise = 0;
                        for (int i = 0; i < sound.Length; i++)
                        {
                            double v = Math.Clamp(sound[i], -1.0, 32767.0 / 32768);
                            signal += v * v;
                            noise += (v - loaded.Samples[i]) * (v - loaded.Samples[i]);
                        }
                        double snr = 10 * Math.Log10(signal / noise);
                        Console.WriteLine($"[report] {acc.AcceleratorType} {name}: {file.Length} bytes, {snr:F1} dB");
                        if (!(snr > (form == SoundFileSamples.AdpcmIma3 ? 12 : 18))) failures.Add($"{name}: {snr:F1} dB");
                        if (channels > 2 || OperatingSystem.IsBrowser() || !FfmpegOracle.IsAvailable()) continue;   // ffmpeg plays Apple's packets with one or two channels
                        float[] theirs = FfmpegOracle.DecodeFloat(file, kind switch { SoundFileKind.Wav => ".wav", SoundFileKind.Wave64 => ".w64", SoundFileKind.Aiff => ".aiff", _ => ".caf" });
                        // ffmpeg plays a last block of WAV and CAF to its end
                        if (theirs.Length < loaded.Samples.Length || !theirs.AsSpan(0, loaded.Samples.Length).SequenceEqual(loaded.Samples)) failures.Add($"{name}: ffmpeg reads other samples ({theirs.Length} and {loaded.Samples.Length})");
                    }
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Short and empty sounds, and what is refused.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task SoundFileEncoderGpu_Adpcm_ShortSoundsAndRefusals()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            var enc = new SoundFileEncoderGpu(acc);
            using var loader = new AudioLoaderGpu(acc);
            foreach (var kind in new[] { SoundFileKind.Wav, SoundFileKind.Wave64, SoundFileKind.Caf })
                foreach (var form in kind == SoundFileKind.Caf ? [SoundFileSamples.AdpcmIma] : AdpcmForms)
                    foreach (int frames in new[] { 1, 2, 3, 65 })
                    {
                        var sound = Enumerable.Range(0, 2 * frames).Select(i => (i % 7 - 3) / 100f).ToArray();
                        var loaded = (await loader.LoadAsync(await enc.EncodeAsync(sound, 2, 22050, new SoundFileOptions { Kind = kind, Samples = form }))).Audio!;
                        Equal(2 * frames, loaded.Samples.Length, $"{kind} {form}: samples of a sound of {frames}");
                    }
            Equal(60, (await enc.EncodeAsync(System.Array.Empty<float>(), 1, 44100, new SoundFileOptions { Samples = SoundFileSamples.AdpcmIma })).Length, "a WAV file of IMA's ADPCM without samples");
            var some = new float[600];
            Task Refused<T>(int channels, SoundFileOptions o, string what) where T : Exception => ThrowsAsync<T>(() => enc.EncodeAsync(some, channels, 44100, o), what);
            await Refused<NotSupportedException>(3, new() { Samples = SoundFileSamples.AdpcmMicrosoft }, "three channels in WAV");
            await Refused<NotSupportedException>(1, new() { Kind = SoundFileKind.Au, Samples = SoundFileSamples.AdpcmIma }, "AU");
            await Refused<NotSupportedException>(1, new() { Kind = SoundFileKind.Caf, Samples = SoundFileSamples.AdpcmMicrosoft }, "Microsoft's in CAF");
            await Refused<NotSupportedException>(1, new() { Kind = SoundFileKind.Aiff, Samples = SoundFileSamples.AdpcmIma3 }, "3 bits in AIFC");
            await Refused<NotSupportedException>(1, new() { Samples = SoundFileSamples.AdpcmIma, BigEndian = true }, "RIFX");
            foreach (int ways in new[] { 0, 17 }) await Refused<ArgumentOutOfRangeException>(1, new() { Samples = SoundFileSamples.AdpcmIma, AdpcmSearch = ways }, $"{ways} ways");
            foreach (int bytes in new[] { 31, 8193 }) await Refused<ArgumentOutOfRangeException>(1, new() { Samples = SoundFileSamples.AdpcmMicrosoft, AdpcmBlockBytes = bytes }, $"blocks of {bytes} bytes");
            await Refused<ArgumentOutOfRangeException>(2, new() { Samples = SoundFileSamples.AdpcmIma, AdpcmBlockBytes = 1020 }, "a block that ends within a turn");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
