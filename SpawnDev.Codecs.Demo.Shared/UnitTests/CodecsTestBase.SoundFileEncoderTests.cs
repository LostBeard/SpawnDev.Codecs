// Tests for SoundFileEncoderGpu: WAV, Wave64, AIFF, AU and CAF files of samples without compression.
//
// Truth: files that ffmpeg 8.1 wrote from the same samples (scripts/audio/make_sound_file_encoder_fixtures.py), byte for byte, on every backend; for the integers besides, .NET's own rounding of the exact
// product in double precision; for G.711 the decision levels, which follow from its values by the standard's own rule: a value is the middle of its two levels. On the desktop ffmpeg also reads every
// kind of file, and AudioLoaderGpu reads all of them everywhere.
//
// What can fail: a half rounded away from the even number; the largest sample at full scale; a backend's float to integer conversion past its range; no number at all; the bytes' order; a chunk's
// size or padding; the last samples of a launch, which do not fill a thread; the noise that repeats itself from one launch to the next.

using ILGPU.Runtime;
using SpawnDev.Codecs.Audio;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private static readonly SoundFileSamples[] EverySoundForm = Enum.GetValues<SoundFileSamples>().Except(AdpcmForms).ToArray();

    /// <summary>The files as ffmpeg wrote them.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task SoundFileEncoderGpu_SameBytesAsFfmpeg()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            var lines = ReadEmbeddedText("SpawnDev.Codecs.Demo.Shared.TestData.SoundEnc.files.tsv").Split(['\n', '\r'], StringSplitOptions.RemoveEmptyEntries);
            byte[] raw = Convert.FromHexString(lines[0]);
            var samples = new float[raw.Length / 4];
            Buffer.BlockCopy(raw, 0, samples, 0, raw.Length);
            var enc = new SoundFileEncoderGpu(acc);
            var failures = new List<string>();
            foreach (var line in lines.Skip(1))
            {
                var f = line.Split('\t');
                var kind = Enum.Parse<SoundFileKind>(f[0]);
                bool usual = kind is SoundFileKind.Aiff or SoundFileKind.Au;
                var options = new SoundFileOptions { Kind = kind, Samples = Enum.Parse<SoundFileSamples>(f[1]), BigEndian = f[4] == "1" ? !usual : null };
                bool adpcm = AdpcmForms.Contains(options.Samples);
                if (adpcm && kind == SoundFileKind.Wav) options = options with { AdpcmBlockBytes = 1024 };
                byte[] expected = Convert.FromHexString(f[6]), actual = await enc.EncodeAsync(samples, int.Parse(f[2]), int.Parse(f[3]), options);
                if (adpcm && kind == SoundFileKind.Wav) actual.AsSpan(28, 4).CopyTo(expected.AsSpan(28));   // bytes a second: ffmpeg writes a number that the blocks do not have
                // quadraphonic: ffmpeg has Apple's number for it in the CHAN chunk, we the speakers' bits
                int chan = kind == SoundFileKind.Aiff ? expected.AsSpan().IndexOf("CHAN"u8) : -1;
                if (chan >= 0) Convert.FromHexString("0001000000000033").CopyTo(expected, chan + 8);
                int compare = f[5] == "-1" ? expected.Length : int.Parse(f[5]), at = 0;
                while (at < compare && at < actual.Length && actual[at] == expected[at]) at++;
                if (actual.Length != expected.Length || at < compare) failures.Add($"{string.Join(' ', f[..5])}: {actual.Length} bytes, ffmpeg {expected.Length}; the first that differs is {at}");
            }
            True(lines.Length == 130 && failures.Count == 0, $"{failures.Count} of {lines.Length - 1} files:\n" + string.Join("\n", failures.Take(20)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Samples that are hard to store: halves, full scale and what is around it, everything a float can be.</summary>
    private static float[] HardSamples()
    {
        var random = new Random(77);
        var s = new List<float> { 0f, -0f, 1f, -1f, float.MaxValue, float.MinValue, float.PositiveInfinity, float.NegativeInfinity, float.NaN, float.Epsilon, -float.Epsilon, 1.1754942e-38f, 1.17549435e-38f, -3e-39f };
        foreach (int bits in new[] { 8, 16, 24, 32 })
        {
            float full = MathF.ScaleB(1, bits - 1);
            foreach (float v in new[] { 0.5f, 1.5f, 2.5f, 0.49999997f, 0.50000006f, full - 0.5f, full - 1, full - 1.5f, full, full + 0.5f, full + 1, 100.5f, 101.5f })
                foreach (float near in new[] { v, MathF.BitIncrement(v), MathF.BitDecrement(v) }) { s.Add(near / full); s.Add(-near / full); }
        }
        for (int k = 0; k < 3000; k++) s.Add((float)((random.NextDouble() * 2 - 1) * Math.Pow(2, -random.Next(0, 34))));
        while ((s.Count & 3) != 3) s.Add(0.75f);   // the last thread is not full
        return [.. s];
    }

    /// <summary>What .NET makes of a sample, as the bytes of a little-endian file.</summary>
    private static byte[] StoredSample(float x, SoundFileSamples form, bool signedByte)
    {
        if (form == SoundFileSamples.Float32) return BitConverter.GetBytes(x);
        if (form == SoundFileSamples.Float64) return BitConverter.GetBytes((double)x);
        int bits = form switch { SoundFileSamples.Int8 => 8, SoundFileSamples.Int16 => 16, SoundFileSamples.Int24 => 24, _ => 32 };
        double full = Math.ScaleB(1, bits - 1), v = float.IsNaN(x) ? 0 : Math.Clamp(Math.Round(x * full, MidpointRounding.ToEven), -full, full - 1);
        long n = (long)v + (bits == 8 && !signedByte ? 128 : 0);
        return BitConverter.GetBytes(n)[..(bits / 8)];
    }

    /// <summary>Every sample of every form without G.711 against .NET's arithmetic, in both orders of bytes.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task SoundFileEncoderGpu_HardSamples_RoundedAsDotNet()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            var enc = new SoundFileEncoderGpu(acc);
            float[] samples = HardSamples();
            var failures = new List<string>();
            foreach (var form in EverySoundForm.Where(f => f is not (SoundFileSamples.ALaw or SoundFileSamples.MuLaw)))
                foreach (bool big in new[] { false, true })
                {
                    byte[] file = await enc.EncodeAsync(samples, 1, 8000, new SoundFileOptions { Kind = SoundFileKind.Caf, Samples = form, BigEndian = big });
                    int size = StoredSample(0, form, true).Length, at = file.Length - size * samples.Length, wrong = 0;
                    for (int i = 0; i < samples.Length; i++)
                    {
                        byte[] expected = StoredSample(samples[i], form, true), actual = file[(at + i * size)..(at + (i + 1) * size)];
                        if (big) System.Array.Reverse(actual);
                        // which of the numbers that are none a backend gives is its own choice
                        bool same = form == SoundFileSamples.Float32 && float.IsNaN(samples[i]) ? float.IsNaN(BitConverter.ToSingle(actual))
                            : form == SoundFileSamples.Float64 && float.IsNaN(samples[i]) ? double.IsNaN(BitConverter.ToDouble(actual)) : actual.AsSpan().SequenceEqual(expected);
                        if (!same && wrong++ < 3) failures.Add($"{form} {(big ? "big" : "little")}-endian: {samples[i]:R} is {Convert.ToHexString(actual)}, .NET has {Convert.ToHexString(expected)}");
                    }
                    if (wrong > 3) failures.Add($"{form}: {wrong} samples in all");
                }
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// G.711: AudioLoaderGpu's values of all 256 codes give the decision levels (each value is the middle of its two, the lowest level is 0), and every sample of 16 bits and those beside each level have
    /// to get the code between whose levels they are.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task SoundFileEncoderGpu_G711_ByItsDecisionLevels()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            var enc = new SoundFileEncoderGpu(acc);
            using var loader = new AudioLoaderGpu(acc);
            foreach (var form in new[] { SoundFileSamples.ALaw, SoundFileSamples.MuLaw })
            {
                byte[] header = (await enc.EncodeAsync(new float[256], 1, 8000, new SoundFileOptions { Kind = SoundFileKind.Au, Samples = form }))[..32];
                float[] values = (await loader.LoadAsync([.. header, .. Enumerable.Range(0, 256).Select(k => (byte)k)])).Audio!.Samples;
                // the codes of positive sound by their size; mu-law's lowest value is 0, with a level at 1 / 8192
                var codes = Enumerable.Range(128, 128).OrderBy(k => values[k]).ToArray();
                var levels = new double[129];
                for (int k = 0; k < 128; k++)
                {
                    double v = values[codes[k]];
                    levels[k + 1] = v == 0 ? 1.0 / 8192 : 2 * v - levels[k];
                }
                True(Math.Abs(levels[128] - (form == SoundFileSamples.ALaw ? 1 : 8159.0 / 8192)) < 1e-9, $"{form}: the last level is {levels[128]}");
                var samples = new List<float>();
                for (int k = 0; k < 32768; k++) samples.Add(k / 32768f);
                foreach (double level in levels) { samples.Add((float)level); samples.Add(MathF.BitIncrement((float)level)); if (level > 0) samples.Add(MathF.BitDecrement((float)level)); }
                samples.Add(2f);
                byte[] up = (await enc.EncodeAsync(samples.ToArray(), 1, 8000, new SoundFileOptions { Kind = SoundFileKind.Au, Samples = form }))[32..];
                byte[] down = (await enc.EncodeAsync(samples.Select(s => -s).ToArray(), 1, 8000, new SoundFileOptions { Kind = SoundFileKind.Au, Samples = form }))[32..];
                int wrong = 0;
                string first = "";
                for (int i = 0; i < samples.Count; i++)
                {
                    int k = 0;
                    while (k < 127 && samples[i] >= levels[k + 1]) k++;
                    int expected = codes[k];
                    if (up[i] == expected && (samples[i] == 0 || down[i] == (expected ^ 0x80))) continue;
                    if (wrong++ == 0) first = $"{samples[i]:R} is code {up[i]}, and below zero {down[i]}, not {expected} and {expected ^ 0x80}";
                }
                True(wrong == 0, $"{form}: {wrong} of {samples.Count} samples; {first}");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Every kind of file with every form of samples and one to nine channels comes back through AudioLoaderGpu, on the desktop through ffmpeg too, as what was stored.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task SoundFileEncoderGpu_EveryKind_LoadsAgain()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            var enc = new SoundFileEncoderGpu(acc);
            using var loader = new AudioLoaderGpu(acc);
            var failures = new List<string>();
            int files = 0;
            var random = new Random(3);
            foreach (var kind in Enum.GetValues<SoundFileKind>())
                foreach (var form in EverySoundForm)
                    foreach (bool? big in new bool?[] { null, true, false })
                        foreach (int channels in big == null ? new[] { 1, 2, 3, 5, 6, 9 } : new[] { 1 })
                        {
                            string name = $"{kind} {form}{(big == null ? "" : big.Value ? " big-endian" : " little-endian")} with {channels} channels";
                            var samples = new float[channels * 13];
                            for (int i = 0; i < samples.Length; i++) samples[i] = (float)(random.NextDouble() * 2 - 1);
                            byte[] file;
                            try { file = await enc.EncodeAsync(samples, channels, 48000, new SoundFileOptions { Kind = kind, Samples = form, BigEndian = big }); }
                            catch (NotSupportedException)
                            {
                                // the other order of bytes, where the kind has none
                                if (big == null || kind == SoundFileKind.Caf || kind == SoundFileKind.Wav) failures.Add($"{name}: refused");
                                continue;
                            }
                            files++;
                            var sound = (await loader.LoadAsync(file)).Audio!;
                            if (sound.Channels != channels || sound.SampleRate != 48000 || sound.Samples.Length != samples.Length)
                            {
                                failures.Add($"{name}: loads as {sound.Samples.Length} samples, {sound.Channels} channels, {sound.SampleRate} Hz");
                                continue;
                            }
                            // half a step; G.711's is up to 1 / 32 of full scale
                            double most = form switch { SoundFileSamples.Int8 => 1.0 / 256, SoundFileSamples.Int16 => 1.0 / 65536, SoundFileSamples.Int24 => 1.0 / (1 << 24), SoundFileSamples.Int32 or SoundFileSamples.Float32 or SoundFileSamples.Float64 => 0, _ => 1.0 / 60 };
                            for (int i = 0; i < samples.Length; i++)
                                if (!(Math.Abs(sound.Samples[i] - samples[i]) <= most * (Math.Abs(samples[i]) > 1 - 2 * most ? 2 : 1) + 1e-9)) { failures.Add($"{name}: sample {i}, {samples[i]:R}, loads as {sound.Samples[i]:R}"); break; }
                            // ffmpeg reads the samples of RIFX the other way round
                            if (OperatingSystem.IsBrowser() || !FfmpegOracle.IsAvailable() || kind == SoundFileKind.Wav && big == true && form != SoundFileSamples.Int8) continue;
                            if (channels is 1 or 6)
                            {
                                float[] theirs = FfmpegOracle.DecodeFloat(file, kind switch { SoundFileKind.Wav => ".wav", SoundFileKind.Wave64 => ".w64", SoundFileKind.Aiff => ".aiff", SoundFileKind.Au => ".au", _ => ".caf" });
                                if (!theirs.AsSpan().SequenceEqual(sound.Samples)) failures.Add($"{name}: ffmpeg reads other samples");
                            }
                        }
            Console.WriteLine($"[report] {acc.AcceleratorType} sound files: {files} written and read");
            True(failures.Count == 0, $"{failures.Count}:\n" + string.Join("\n", failures.Take(20)));
            if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable())
            {
                foreach (var kind in new[] { SoundFileKind.Wav, SoundFileKind.Wave64, SoundFileKind.Aiff, SoundFileKind.Caf })
                {
                    byte[] file = await enc.EncodeAsync(new float[12], 6, 48000, new SoundFileOptions { Kind = kind, ChannelMask = 0x60F });
                    string layout = FfmpegOracle.Probe(file, kind == SoundFileKind.Caf ? ".caf" : kind == SoundFileKind.Aiff ? ".aiff" : ".wav", "-show_entries", "stream=channel_layout", "-of", "csv=p=0").Trim();
                    Equal("5.1(side)", layout, $"{kind}: the speakers that ffmpeg sees");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>More samples than one launch takes, from the host, from the accelerator and from JavaScript; the noise makes the mean of a sound below half a step right and is the same every time.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task SoundFileEncoderGpu_LongSounds_NoiseAndOverloads()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            var enc = new SoundFileEncoderGpu(acc);
            var samples = new float[(1 << 21) + 6];
            for (int i = 0; i < samples.Length; i++) samples[i] = ((int)(i * 7919L % 65536) - 32768) / 32768f;
            byte[] file = await enc.EncodeAsync(samples, 2, 48000);
            Equal(44 + 2 * samples.Length, file.Length, "a WAV file of 16 bits");
            int wrong = 0;
            for (int i = 0; i < samples.Length; i++) wrong += BitConverter.ToInt16(file, 44 + 2 * i) != (int)(i * 7919L % 65536) - 32768 ? 1 : 0;
            Equal(0, wrong, "samples of a long sound");
            using (var device = acc.Allocate1D<float>(samples.Length + 8))
            {
                device.MemSetToZero();
                device.View.SubView(8, samples.Length).CopyFromCPU(samples);
                EqualBytes(file, await enc.EncodeAsync(device.View.SubView(8, samples.Length), 2, 48000), "from the accelerator");
            }
            if (OperatingSystem.IsBrowser()) await RunSoundFileTypedArray(enc, samples, file);

            // 0.3 of a step: nothing without the noise, right on average with it
            System.Array.Fill(samples, 0.3f / 32768f);
            True((await enc.EncodeAsync(samples, 1, 48000)).Skip(44).All(b => b == 0), "0.3 of a step without noise");
            var noisy = new SoundFileOptions { Dither = true };
            byte[] once = await enc.EncodeAsync(samples, 1, 48000, noisy), again = await enc.EncodeAsync(samples, 1, 48000, noisy);
            EqualBytes(once, again, "the same noise again");
            // full scale stays full scale with noise, and 32 bits have none
            float[] ends = [-1f, 1f, -1f, 1f, -1f, 1f, -1f, 1f];
            foreach (var form in new[] { SoundFileSamples.Int8, SoundFileSamples.Int16, SoundFileSamples.Int24, SoundFileSamples.Int32 })
            {
                var loud = await LoadSoundFileAsync(acc, await enc.EncodeAsync(ends, 1, 48000, new SoundFileOptions { Samples = form, Dither = true }));
                for (int i = 0; i < ends.Length; i++) True(Math.Abs(loud[i] - ends[i]) < 0.03, $"{form} with noise: {ends[i]} loads as {loud[i]}");
            }
            var halves = new double[2];
            int repeated = 0;
            for (int i = 0; i < samples.Length; i++)
            {
                int v = BitConverter.ToInt16(once, 44 + 2 * i);
                True(v is >= -1 and <= 2, $"noise of more than a step: {v}");
                halves[i < 1 << 20 ? 0 : 1] += v;
                if (i >= 1 << 20 && i < 1 << 21) repeated += v == BitConverter.ToInt16(once, 44 + 2 * (i - (1 << 20))) ? 1 : 0;
            }
            double low = halves[0] / (1 << 20), high = halves[1] / (samples.Length - (1 << 20)), same = repeated / (double)(1 << 20);
            Console.WriteLine($"[report] {acc.AcceleratorType} dither: the mean of 0.3 steps is {low:F4} and {high:F4}; {same:P1} of the second launch's samples are as in the first");
            True(Math.Abs(low - 0.3) < 0.005 && Math.Abs(high - 0.3) < 0.005, $"means {low:F4} and {high:F4} of 0.3");
            True(same < 0.7, $"{same:P1} of the noise repeats itself");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    private static async Task<float[]> LoadSoundFileAsync(Accelerator acc, byte[] file)
    {
        using var loader = new AudioLoaderGpu(acc);
        return (await loader.LoadAsync(file)).Audio!.Samples;
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunSoundFileTypedArray(SoundFileEncoderGpu enc, float[] samples, byte[] expected)
    {
        using var js = new Float32Array(samples);
        EqualBytes(expected, await enc.EncodeAsync(js, 2, 48000), "from JavaScript");
    }

    /// <summary>A file without samples, and what is refused.</summary>
    [TestMethod]
    public async Task SoundFileEncoderGpu_EmptyFilesAndRefusals()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, new() { RequiresScatterStores = true });
        try
        {
            var enc = new SoundFileEncoderGpu(acc);
            using var loader = new AudioLoaderGpu(acc);
            foreach (var kind in Enum.GetValues<SoundFileKind>())
            {
                var empty = (await loader.LoadAsync(await enc.EncodeAsync(new float[0], 2, 44100, new SoundFileOptions { Kind = kind }))).Audio!;
                True(empty.Samples.Length == 0 && empty.Channels == 2 && empty.SampleRate == 44100, $"an empty {kind} file");
            }
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(new float[5], 2, 44100), "half a pair of samples");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(new float[4], 0, 44100), "no channels");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(new float[4], 2, 0), "no rate");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(new float[4], 2, 44100, new SoundFileOptions { Kind = (SoundFileKind)9 }), "no such kind");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(new float[4], 2, 44100, new SoundFileOptions { Samples = (SoundFileSamples)99 }), "no such form");
            await ThrowsAsync<NotSupportedException>(() => enc.EncodeAsync(new float[4], 2, 44100, new SoundFileOptions { Kind = SoundFileKind.Au, BigEndian = false }), "a little-endian AU file");
            await ThrowsAsync<NotSupportedException>(() => enc.EncodeAsync(new float[4], 2, 44100, new SoundFileOptions { Kind = SoundFileKind.Wave64, BigEndian = true }), "a big-endian Wave64 file");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
