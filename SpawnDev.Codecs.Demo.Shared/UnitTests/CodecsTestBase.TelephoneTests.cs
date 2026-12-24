// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The codecs of telephones (G.722, G.726, GSM 06.10) and the ADPCM of Yamaha, Dialogic, Creative, Duck and the Xbox: files of every kind that has them, random codes that reach every limit, and streams cut into segments of any length. What
// must play comes from the reference decoders of scripts/audio/make_telephone_fixtures.py, which agree with the ITU's test sequences (G.726), libgsm (GSM) and ffmpeg (G.722, Yamaha's).

using System.Diagnostics;
using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Audio.Adpcm;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private static List<string[]> TelephoneLines(string kind) => ReadEmbeddedText("SpawnDev.Codecs.Demo.Shared.TestData.Telephone.telephone.tsv")
        .Split(['\n', '\r'], StringSplitOptions.RemoveEmptyEntries).Select(l => l.Split('\t')).Where(l => l[0] == kind).ToList();

    private static byte[] TelephoneRandom(int count, long seed)
    {
        var bytes = new byte[count];
        for (int i = 0; i < count; i++)
        {
            seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF;
            bytes[i] = (byte)(seed >> 16);
        }
        return bytes;
    }

    /// <summary>The first 32 digits of the samples' hash as integers of 16 bits; a sample that is none: an exception.</summary>
    private static string TelephoneHash(ReadOnlySpan<float> samples)
    {
        var bytes = new byte[2 * samples.Length];
        for (int i = 0; i < samples.Length; i++)
        {
            float v = samples[i] * 32768;
            if (v != MathF.Round(v) || v is < -32768 or > 32767) throw new Exception($"sample {i} is {samples[i]}, none of 16 bits");
            System.Buffers.Binary.BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(2 * i), (short)v);
        }
        return Sha256Text(bytes)[..32];
    }

    /// <summary>WAV by every format number, AU, AIFC, CAF, Matroska and bare frames of GSM play what the reference decodes; also Microsoft's and IMA's ADPCM in CAF.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task AudioLoaderGpu_TelephoneCodecs_PlayWhatTheStandardsSay()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var loader = new AudioLoaderGpu(acc);
            var failures = new List<string>();
            var files = TelephoneLines("file");
            foreach (var l in files)
            {
                try
                {
                    var file = await loader.LoadAsync(Convert.FromBase64String(l[6]));
                    if (file.Audio is not { } a) { failures.Add($"{l[1]}: no sound"); continue; }
                    string said = $"{a.SampleRate} Hz, {a.Channels} channels, {a.Samples.Length / a.Channels} samples", must = $"{l[2]} Hz, {l[3]} channels, {l[4]} samples";
                    if (said != must) failures.Add($"{l[1]}: {said}; must be {must}");
                    else if (TelephoneHash(a.Samples) != l[5]) failures.Add($"{l[1]}: other samples ({string.Join(" ", a.Samples.Take(12).Select(v => v * 32768))} ...)");
                }
                catch (Exception ex) when (ex is not UnsupportedTestException) { failures.Add($"{l[1]}: {ex.GetType().Name}: {ex.Message}"); }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {files.Count - failures.Count} of {files.Count} files");
            True(files.Count >= 36, $"only {files.Count} files");
            True(failures.Count == 0, $"{failures.Count} of {files.Count}:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>IMA's ADPCM in the blocks of games: the Xbox's, and Duck's DK4 and DK3, in whole files, with a cut off last block, and in pieces of any size.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task AudioLoaderGpu_AdpcmOfGames_PlaysItsBlocks()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var loader = new AudioLoaderGpu(acc);
            var decoder = new AdpcmDecoderGpu(acc);
            var failures = new List<string>();
            var files = TelephoneLines("blocks");
            foreach (var l in files)
            {
                byte[] bytes = Convert.FromBase64String(l[6]);
                var file = await loader.LoadAsync(bytes);
                if (file.Audio is not { } a) { failures.Add($"{l[1]}: no sound"); continue; }
                string said = $"{a.SampleRate} Hz, {a.Channels} channels, {a.Samples.Length / a.Channels} samples", must = $"{l[2]} Hz, {l[3]} channels, {l[4]} samples";
                if (said != must) failures.Add($"{l[1]}: {said}; must be {must}");
                else if (TelephoneHash(a.Samples) != l[5]) failures.Add($"{l[1]}: other samples ({string.Join(" ", a.Samples.Take(12).Select(v => v * 32768))} ...)");
                var track = SpawnDev.Codecs.Container.PcmFileReader.Read(bytes)!;
                foreach (int chunk in new[] { 1, 700 })
                {
                    var parts = await decoder.DecodeAsync(track.Packets[0], track.Adpcm!, track.Channels, chunk);
                    if (TelephoneHash(parts.SelectMany(p => p).Take(a.Samples.Length).ToArray()) != l[5]) failures.Add($"{l[1]} in {parts.Count} pieces: other samples");
                }
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {files.Count} files, {failures.Count} failures");
            True(files.Count >= 6, $"only {files.Count} files");
            True(failures.Count == 0, string.Join("\n", failures));
            byte[] dk3 = Convert.FromBase64String(files.First(l => l[1] == "wav_dk3.wav")[6]);
            dk3[22] = 1;
            await ThrowsAsync<NotSupportedException>(() => loader.LoadAsync(dk3), "DK3 with one channel");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Random codes, in segments and pieces of several lengths: the same samples as from one thread, though most segments of the short ones have to be decoded again and again.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task TelephoneDecoderGpu_SegmentsOfAnyLength_AreTheSameSound()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            int runs = 0;
            var decoders = new[] { 8192, 2000, 160 }.Select(s => new TelephoneDecoderGpu(acc) { SegmentSamples = s }).ToList();
            var lines = TelephoneLines("codes");
            foreach (var l in lines)
            {
                var layout = new TelephoneLayout(Enum.Parse<TelephoneKind>(l[1]), int.Parse(l[2]));
                int channels = int.Parse(l[3]), count = int.Parse(l[4]);
                byte[] data = TelephoneRandom(count, long.Parse(l[5]));
                string rounds = "";
                foreach (var decoder in decoders)
                    foreach (int chunk in new[] { 1 << 22, 6000 })
                    {
                        // short segments in short pieces are only more of the same launches
                        if (chunk == 6000 && decoder.SegmentSamples == 160) continue;
                        runs++;
                        var parts = await decoder.DecodeAsync(data, layout, channels, chunk);
                        float[] sound = parts.SelectMany(p => p).ToArray();
                        rounds += $", {decoder.SegmentSamples}{(chunk == 6000 ? $" in {parts.Count} pieces" : "")}: {decoder.Rounds}";
                        string what = $"{l[1]} {l[2]} bits, {channels} channels, segments of {decoder.SegmentSamples}, {parts.Count} pieces";
                        if (sound.Length != int.Parse(l[6]) * channels) failures.Add($"{what}: {sound.Length} samples, not {l[6]} times {channels}");
                        else if (TelephoneHash(sound) != l[7]) failures.Add($"{what}: other samples ({string.Join(" ", sound.Take(12).Select(v => v * 32768))} ...)");
                    }
                Console.WriteLine($"[report] {acc.AcceleratorType} {l[1]} {l[2]} bits, {channels} channels, {l[6]} samples; rounds by segment{rounds}");
            }
            True(lines.Count >= 16, $"only {lines.Count} streams");
            True(failures.Count == 0, $"{failures.Count} of {runs}:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Streams of nothing and of part of a frame; channels that a codec does not have; files that say so.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task TelephoneDecoderGpu_ShortStreamsAndRefusals()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var decoder = new TelephoneDecoderGpu(acc);
            foreach (var kind in Enum.GetValues<TelephoneKind>())
            {
                Equal(0, (await decoder.DecodeAsync([], new(kind), 1)).Count, $"{kind}: nothing");
                float[] one = (await decoder.DecodeAsync(new byte[70], new(kind), 1)).SelectMany(p => p).ToArray();
                Equal(kind switch { TelephoneKind.Gsm or TelephoneKind.GsmMicrosoft => 320, _ => 140 }, one.Length, $"{kind}: samples of 70 bytes");
                if (kind is not (TelephoneKind.Yamaha or TelephoneKind.Dialogic or TelephoneKind.Creative)) await ThrowsAsync<InvalidDataException>(() => decoder.DecodeAsync(new byte[70], new(kind), 2), $"{kind} with two channels");
            }
            await ThrowsAsync<InvalidDataException>(() => decoder.DecodeAsync(new byte[70], new(TelephoneKind.G726, 6), 1), "G.726 with 6 bits");
            // as many channels as a WAV file can claim, and two samples for each: whole segments of all of them would be 2 GB
            foreach (var kind in new[] { TelephoneKind.Yamaha, TelephoneKind.Dialogic, TelephoneKind.Creative })
                Equal(2 * 65535, (await decoder.DecodeAsync(new byte[65535], new(kind), 65535)).Sum(p => p.Length), $"{kind}: samples of 65535 channels");

            using var loader = new AudioLoaderGpu(acc);
            byte[] of(string name) => Convert.FromBase64String(TelephoneLines("file").First(l => l[1] == name)[6]);
            byte[] changed(string name, int at, byte value)
            {
                byte[] file = of(name);
                file[at] = value;
                return file;
            }
            await ThrowsAsync<NotSupportedException>(() => loader.LoadAsync(changed("wav_g722.wav", 22, 2)), "G.722 in WAV with two channels");
            await ThrowsAsync<NotSupportedException>(() => loader.LoadAsync(changed("au_g722.au", 23, 2)), "G.722 in AU with two channels");
            await ThrowsAsync<NotSupportedException>(() => loader.LoadAsync(changed("caf_gsm.caf", 47, 2)), "GSM in CAF with two channels");
            // three frames only, or one that begins with something else: not taken for GSM
            True((await CaughtAsync<Exception>(() => loader.LoadAsync(changed("gsm.gsm", 33 * 5, 0x7D)))) != null, "a file whose sixth frame is none");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Ten minutes of each: how long the decoding takes, and how many rounds.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task TelephoneDecoderGpu_Times()
    {
        RequireBenchmarks();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var loader = new AudioLoaderGpu(acc);
            foreach (var (name, header, layout) in new (string, int, TelephoneLayout)[]
            {
                ("wav_g726_24.wav", 58, new(TelephoneKind.G726, 3)), ("wav_g722.wav", 58, new(TelephoneKind.G722)), ("wav_gsm.wav", 60, new(TelephoneKind.GsmMicrosoft)),
                ("wav_yamaha_1.wav", 58, new(TelephoneKind.Yamaha)), ("wav_dialogic_1.wav", 58, new(TelephoneKind.Dialogic)), ("wav_creative_1.wav", 58, new(TelephoneKind.Creative)),
            })
            {
                var l = TelephoneLines("file").First(l => l[1] == name);
                byte[] file = Convert.FromBase64String(l[6]);
                int unit = layout.Unit(1).Bytes, body = (file.Length - header) / unit * unit, minutes = 10;
                long bytes = 60L * minutes * int.Parse(l[2]) / layout.Unit(1).Samples * unit;
                var data = new byte[bytes];
                for (long at = 0; at < bytes; at += body) file.AsSpan(header, (int)Math.Min(body, bytes - at)).CopyTo(data.AsSpan((int)at));
                var decoder = new TelephoneDecoderGpu(acc);
                await decoder.EnsureAsync(layout.Kind);
                await decoder.DecodeAsync(data[..(100 * unit)], layout, 1);
                var watch = Stopwatch.StartNew();
                var parts = await decoder.DecodeAsync(data, layout, 1);
                double ms = watch.Elapsed.TotalMilliseconds;
                Console.WriteLine($"[report] {acc.AcceleratorType} {layout.Kind} {layout.Bits} bits: {minutes} minutes ({parts.Sum(p => (long)p.Length)} samples) in {ms:F0} ms, {decoder.Rounds} rounds, {60000.0 * minutes / ms:F0} times real time");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
