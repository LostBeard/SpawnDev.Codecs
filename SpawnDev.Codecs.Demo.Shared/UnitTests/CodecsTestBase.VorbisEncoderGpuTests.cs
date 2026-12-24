// VorbisEncoderGpu against LIBVORBIS 1.3.7 with strict floating point (TestData/VorbisEnc, scripts/audio/make_vorbis_encoder_fixtures.py): the packets of 88 sounds and settings. Where a backend
// computes as a CPU does, they are equal byte for byte. A GPU may fuse a multiplication with an addition, and then a value at the edge of a decision falls on the other side: there the blocks
// must be the same, and the packets take the same number of bytes but for a little.

using System.Globalization;
using System.IO.Compression;
using System.Text;
using System.Text.RegularExpressions;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string VorbisQualities = @"^q-?\d+$|^mono_q", VorbisRates = @"^rate\d+", VorbisChannels = @"^ch\d", VorbisSounds = "^(silence|noise|clicks|pauses|loud|quiet|voice|turns)_",
        VorbisShort = @"^short\d", VorbisSettings = "^(lowpass|uncoupled|rate_not_held)", VorbisHeld = @"^(abr|max|min|cbr|tight|bias0|damping|no_reservoir)";

    private static readonly string[] VorbisGroups = { VorbisQualities, VorbisRates, VorbisChannels, VorbisSounds, VorbisShort, VorbisSettings, VorbisHeld };

    private sealed record VorbisCase(string Name, int Rate, int Channels, string Sound, int Samples, VorbisEncodeOptions Options, List<EncodedVorbisPacket> Packets);

    // sound() of the script: count samples of each channel, interleaved
    private static float[] VorbisEncoderSound((short[] Voice, short[] Music) sources, string kind, int rate, int channels, int count)
    {
        long At(long i)
        {
            bool voice = kind == "voice" || (kind == "turns" && i * 10 / (rate * 7L) % 2 == 0);
            var source = voice ? sources.Voice : sources.Music;
            long p = i * (voice ? 16000 : 48000), k = p / rate, f = p % rate, v = source[(int)(k % source.Length)] * (rate - f) + source[(int)((k + 1) % source.Length)] * f;
            return v >= 0 ? v / rate : -((-v + rate - 1) / rate);
        }
        var sound = new float[(long)count * channels];
        for (int i = 0; i < count; i++)
            for (int c = 0; c < channels; c++)
            {
                uint seed = unchecked((uint)(((long)i * channels + c) * 1103515245 + 12345));
                seed = unchecked((seed ^ (seed >> 15)) * 2246822519u);
                long v;
                if (kind == "silence") v = 0;
                else if (kind == "noise") v = (long)(seed >> 16) - 32768;
                else if (kind == "clicks")
                {
                    int k = i % (rate / 3) - rate / 9 - c * 3;
                    v = k is >= 0 and < 24 ? (k % 2 == 0 ? 28000 : -20000) >> (k / 2) : 0;
                }
                else
                {
                    v = channels == 1 ? At(i) : c == 0 ? (At(i) * 3 + At((long)i + rate)) >> 2 : (At(i + (long)c * rate / 2000) + At(i + (c + 1L) * rate)) >> 1;
                    if (kind == "loud") v *= 6;
                    else if (kind == "quiet") v >>= 6;
                    else if (kind == "pauses" && i * 2L / rate % 3 == 1) v = 0;
                }
                sound[(long)i * channels + c] = Math.Clamp(v, short.MinValue, short.MaxValue) / 32768f;
            }
        return sound;
    }

    private static List<VorbisCase> VorbisCases(string group)
    {
        using var unpacked = new MemoryStream();
        using (var gz = new GZipStream(new MemoryStream(ReadEmbedded(TestDataPrefix + "VorbisEnc.packets.gz")), CompressionMode.Decompress)) gz.CopyTo(unpacked);
        unpacked.Position = 0;
        using var r = new BinaryReader(unpacked);
        var cases = new List<VorbisCase>();
        foreach (var line in Encoding.UTF8.GetString(ReadEmbedded(TestDataPrefix + "VorbisEnc.cases.tsv")).Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            var part = line.TrimEnd('\r').Split('\t');
            var s = part[5].Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => x.Split('=')).ToDictionary(x => x[0], x => double.Parse(x[1], CultureInfo.InvariantCulture));
            int? Rate(string name) => s.TryGetValue(name, out double v) ? (int)v : null;
            bool set = s.GetValueOrDefault("manage", 1) == 2;
            var options = new VorbisEncodeOptions
            {
                Quality = (float)(s.GetValueOrDefault("q", 30) / 100), Bitrate = Rate("nominal"), MaxBitrate = Rate("max"), MinBitrate = Rate("min"), ManageBitrate = s.GetValueOrDefault("manage", 1) != 0,
                ReservoirBits = set ? Rate("reservoir") : null, ReservoirBias = s.GetValueOrDefault("bias", .1), AverageDamping = s.GetValueOrDefault("damping", 1.5),
                LowpassKHz = s.TryGetValue("lowpass", out double hz) ? hz / 1000 : null, ImpulseNoiseTune = s.GetValueOrDefault("iblock"), Coupling = s.GetValueOrDefault("coupling", 1) != 0,
            };
            var packets = new List<EncodedVorbisPacket>();
            for (int n = r.ReadInt32(); n > 0; n--)
            {
                int length = r.ReadInt32(), granule = r.ReadInt32();
                bool last = r.ReadInt32() != 0;
                packets.Add(new EncodedVorbisPacket(r.ReadBytes(length), granule, last));
            }
            cases.Add(new VorbisCase(part[0], int.Parse(part[1]), int.Parse(part[2]), part[3], int.Parse(part[4]), options, packets));
        }
        Equal(88, cases.Count, "cases");
        foreach (var c in cases) Equal(1, VorbisGroups.Count(g => Regex.IsMatch(c.Name, g)), $"tests that have {c.Name}");
        cases.RemoveAll(c => !Regex.IsMatch(c.Name, group));
        True(cases.Count > 0, "there are cases");
        return cases;
    }

    private static async Task<List<EncodedVorbisPacket>> VorbisEncodeAsync(Accelerator acc, VorbisEncoderGpu encoder, float[] pcm, int channels, params int[] pieces)
    {
        using var input = acc.Allocate1D<float>(Math.Max(1, pcm.Length));
        input.View.SubView(0, pcm.Length).CopyFromCPU(pcm);
        var got = new List<EncodedVorbisPacket>();
        for (int at = 0, k = 0; at < pcm.Length; k++)
        {
            int count = pieces.Length == 0 ? pcm.Length : Math.Min(pieces[k % pieces.Length] * channels, pcm.Length - at);
            got.AddRange(await encoder.EncodeAsync(input.View.SubView(at, count)));
            at += count;
        }
        got.AddRange(await encoder.FinishAsync());
        return got;
    }

    private async Task RunVorbisEncoderAsync(string group)
    {
        var cases = VorbisCases(group);
        var sources = OpusSpeechSources();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            bool exact = acc.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity;
            var wrong = new List<string>();
            foreach (var c in cases)
            {
                using var encoder = new VorbisEncoderGpu(acc, c.Rate, c.Channels, c.Options);
                List<EncodedVorbisPacket> got;
                try { got = await VorbisEncodeAsync(acc, encoder, VorbisEncoderSound(sources, c.Sound, c.Rate, c.Channels, c.Samples), c.Channels); }
                catch (Exception e) when (e is not OutOfMemoryException)
                {
                    wrong.Add($"{c.Name}: {e.GetType().Name}: {e.Message}");
                    continue;
                }
                int equal = 0, first = -1;
                for (int p = 0; p < Math.Max(got.Count, c.Packets.Count); p++)
                    if (p < got.Count && p < c.Packets.Count && got[p].GranulePosition == c.Packets[p].GranulePosition && got[p].IsLast == c.Packets[p].IsLast && got[p].Data.AsSpan().SequenceEqual(c.Packets[p].Data)) equal++;
                    else if (first < 0) first = p;
                long bytes = got.Sum(p => (long)p.Data.Length), want = c.Packets.Sum(p => (long)p.Data.Length);
                if (first < 0) continue;
                string difference = $"{c.Name}: {equal} of {c.Packets.Count} packets equal, {bytes} bytes for {want}; packet {first} of {got.Count}: ";
                if (first >= got.Count || first >= c.Packets.Count) difference += $"libvorbis has {c.Packets.Count}";
                else
                {
                    var (a, b) = (got[first], c.Packets[first]);
                    int same = a.Data.AsSpan().CommonPrefixLength(b.Data);
                    string Hex(byte[] d) => Convert.ToHexString(d.AsSpan(0, Math.Min(d.Length, 24)));
                    difference += $"byte {same}, {a.Data.Length} bytes to {a.GranulePosition}{(a.IsLast ? ", the last" : "")}: {Hex(a.Data)}; libvorbis {b.Data.Length} bytes to {b.GranulePosition}{(b.IsLast ? ", the last" : "")}: {Hex(b.Data)}";
                }
                bool sameBlocks = got.Count == c.Packets.Count && got.Zip(c.Packets).All(p => p.First.GranulePosition == p.Second.GranulePosition && p.First.IsLast == p.Second.IsLast);
                if (exact || !sameBlocks || Math.Abs(bytes - want) > want / 100 + 8) wrong.Add(difference);
                else Console.WriteLine("[report] " + difference);
            }
            foreach (var line in wrong) Console.WriteLine("[report] WRONG " + line);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {cases.Count} cases differ from libvorbis. {string.Join("; ", wrong)}");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Quality -1 to 10, in stereo and mono, of a voice and music by turns.</summary>
    [TestMethod(Timeout = 600000)]
    public Task VorbisEncoderGpu_Qualities_AreLibvorbiss() => RunVorbisEncoderAsync(VorbisQualities);

    /// <summary>8 to 96 kHz: every set of templates.</summary>
    [TestMethod(Timeout = 600000)]
    public Task VorbisEncoderGpu_Rates_AreLibvorbiss() => RunVorbisEncoderAsync(VorbisRates);

    /// <summary>3, 4, 6 and 8 channels: 5.1 with coupled channels, the others without.</summary>
    [TestMethod(Timeout = 600000)]
    public Task VorbisEncoderGpu_Channels_AreLibvorbiss() => RunVorbisEncoderAsync(VorbisChannels);

    /// <summary>Silence, noise, clicks, pauses, clipped and quiet sound.</summary>
    [TestMethod(Timeout = 600000)]
    public Task VorbisEncoderGpu_Sounds_AreLibvorbiss() => RunVorbisEncoderAsync(VorbisSounds);

    /// <summary>1 to 5000 samples: what is predicted before the start and after the end, and the last granule position.</summary>
    [TestMethod(Timeout = 600000)]
    public Task VorbisEncoderGpu_ShortSounds_AreLibvorbiss() => RunVorbisEncoderAsync(VorbisShort);

    /// <summary>Lowpass, no coupling, a bitrate that only chooses the quality.</summary>
    [TestMethod(Timeout = 600000)]
    public Task VorbisEncoderGpu_Settings_AreLibvorbiss() => RunVorbisEncoderAsync(VorbisSettings);

    /// <summary>Average, highest, lowest and constant bitrates, with their reservoirs.</summary>
    [TestMethod(Timeout = 600000)]
    public Task VorbisEncoderGpu_HeldBitrates_AreLibvorbiss() => RunVorbisEncoderAsync(VorbisHeld);

    /// <summary>
    /// For work on the encoder: the first value of each table and stage that is not libvorbis's. CODECS_VORBIS_TAP is a folder with taps of the script; only where the host may read a view at any time.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task VorbisEncoderGpu_Stages_AreLibvorbiss()
    {
        string? folder = Environment.GetEnvironmentVariable("CODECS_VORBIS_TAP");
        if (string.IsNullOrEmpty(folder)) throw new UnsupportedTestException("Set CODECS_VORBIS_TAP to a folder with taps (scripts/audio/make_vorbis_encoder_fixtures.py).");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            if (acc.AcceleratorType is not (AcceleratorType.CPU or AcceleratorType.Velocity)) throw new UnsupportedTestException("This one reads the views while the encoder is at work.");
            var sources = OpusSpeechSources();
            foreach (var c in VorbisCases("."))
            {
                string file = Path.Combine(folder, c.Name + ".tap");
                if (!File.Exists(file)) continue;
                var taps = new Dictionary<(string, int), float[]>();
                using (var r = new BinaryReader(File.OpenRead(file)))
                    while (r.BaseStream.Position < r.BaseStream.Length)
                    {
                        string name = Encoding.ASCII.GetString(r.ReadBytes(16)).TrimEnd('\0');
                        int seq = r.ReadInt32(), n = r.ReadInt32(), whole = r.ReadInt32();
                        var values = new float[n];
                        for (int i = 0; i < n; i++) values[i] = whole != 0 ? r.ReadInt32() : r.ReadSingle();
                        // of 3 channels and more libvorbis does not say which one it is: they come in their order
                        for (int again = 0; ; again++)
                            if (taps.TryAdd((again == 0 ? name : $"{name}#{again}", seq), values)) break;
                    }
                var setup = new VorbisEncoderSetup(c.Rate, c.Channels, c.Options);
                var tab = new VorbisEncoderTab(setup);
                for (int p = 0; p < setup.Psys.Count(); p++)
                {
                    int floats = tab.Ints[VorbisEncoderTab.Psy + p * VorbisEncoderTab.PsyStride + VorbisEncoderTab.PsyFloats], half = taps[("ath", p)].Length;
                    foreach (var (name, at) in new[] { ("few", 0), ("curves", VorbisEncoderTab.PfCurves), ("ath", VorbisEncoderTab.PfAth), ("noiseoffset0", VorbisEncoderTab.PfAth + half),
                        ("noiseoffset1", VorbisEncoderTab.PfAth + 2 * half), ("noiseoffset2", VorbisEncoderTab.PfAth + 3 * half) })
                    {
                        var want = taps[(name, p)];
                        var off = Enumerable.Range(0, want.Length).Where(i => BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(tab.Floats[floats + at + i])).ToList();
                        if (off.Count > 0) Console.WriteLine($"[report] {c.Name}, table {name} of kind {p}: {off.Count} of {want.Length} values differ: " + string.Join("; ", off.Take(6).Select(i => $"[{i}] {tab.Floats[floats + at + i]:R}, libvorbis {want[i]:R}")));
                    }
                }
                using var encoder = new VorbisEncoderGpu(acc, c.Rate, c.Channels, c.Options);
                var first = new SortedDictionary<string, string>();
                var counts = new SortedDictionary<string, (int Wrong, int All)>();
                int before = 0, inSegment = 0, blocks = 0;
                static T[] Now<T>(ArrayView<T> view) where T : unmanaged
                {
                    var values = new T[view.Length];
                    view.CopyToCPU(values);
                    return values;
                }
                void Compare(EncodedVorbisPacket packet)
                {
                    if (inSegment++ == 0)
                    {
                        var (b, f, q, it) = encoder.Stages;
                        blocks = Now(b.SubView(VorbisEncoderKernels.SBlocks, 1))[0];
                        var record = Now(b.SubView(it[VorbisEncoderTab.BRecords], blocks * VorbisEncoderKernels.RecordInts));
                        int lines = it[VorbisEncoderTab.Lines];
                        for (int k = 0; k < blocks; k++)
                        {
                            int flags = record[k * VorbisEncoderKernels.RecordInts + VorbisEncoderKernels.RFlags], at = record[k * VorbisEncoderKernels.RecordInts + VorbisEncoderKernels.RLines] * c.Channels;
                            int half = it[VorbisEncoderTab.Block + (flags & 1) * VorbisEncoderTab.BlockStride + VorbisEncoderTab.BlockN] / 2;
                            for (int ch = 0; ch < c.Channels; ch++)
                            {
                                string of = c.Channels == 2 ? ch == 0 ? "L" : "R" : ch == 0 ? "" : $"#{ch}";
                                foreach (var (name, section) in new[] { ("fft", 1), ("mdct", 2), ("noise", 3), ("tone", 4), (setup.HoldsBitrate ? "mask0" : "mask1", 5) })
                                {
                                    if (!taps.TryGetValue((name + of, before + k), out var want)) continue;
                                    var got = Now(f.SubView((long)section * lines * c.Channels + at + ch * half, half));
                                    int wrong = -1, different = 0;
                                    for (int j = 0; j < half; j++)
                                        if (BitConverter.SingleToInt32Bits(got[j]) != BitConverter.SingleToInt32Bits(want[j]))
                                        {
                                            different++;
                                            if (wrong < 0) wrong = j;
                                        }
                                    string key = System.Array.IndexOf(new[] { "fft", "mdct", "noise", "tone" }, name) is var x and >= 0 ? $"{x} {name}" : $"4 {name}";
                                    var n = counts.GetValueOrDefault(key);
                                    counts[key] = (n.Wrong + different, n.All + half);
                                    if (wrong >= 0) first.TryAdd(key, $"block {before + k}{of} (flags {flags}) line {wrong} of {half}: {got[wrong]:R}, libvorbis {want[wrong]:R}; {different} lines of the block");
                                }
                            }
                        }
                    }
                    if (inSegment == blocks)
                    {
                        before += blocks;
                        inSegment = 0;
                    }
                }
                var pcm = VorbisEncoderSound(sources, c.Sound, c.Rate, c.Channels, c.Samples);
                using var input = acc.Allocate1D(pcm);
                await encoder.RunAsync(input.View, true, Compare);
                foreach (var (key, n) in counts) Console.WriteLine($"[report] {c.Name}, {key}: {n.Wrong} of {n.All} values differ" + (first.TryGetValue(key, out var where) ? "; first in " + where : ""));
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>However the caller splits the sound, and whatever the encoder made before Reset, the packets are the same.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task VorbisEncoderGpu_PiecesAndReset_ChangeNothing()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var sources = OpusSpeechSources();
            foreach (var options in new[] { new VorbisEncodeOptions { Quality = .4f }, new VorbisEncodeOptions { Bitrate = 96000 } })
            {
                // longer than a segment
                var pcm = VorbisEncoderSound(sources, "turns", 44100, 2, 300000);
                using var encoder = new VorbisEncoderGpu(acc, 44100, 2, options);
                var whole = await VorbisEncodeAsync(acc, encoder, pcm, 2);
                True(whole.Count > 300 && whole[^1].IsLast && whole[^1].GranulePosition == 300000, $"{whole.Count} packets to {whole[^1].GranulePosition}");
                foreach (var pieces in new[] { new[] { 1024 }, new[] { 1, 5000, 63, 100000, 2048 } })
                {
                    encoder.Reset();
                    var split = await VorbisEncodeAsync(acc, encoder, pcm, 2, pieces);
                    Equal(whole.Count, split.Count, "packets");
                    for (int p = 0; p < whole.Count; p++)
                    {
                        Equal(whole[p].GranulePosition, split[p].GranulePosition, $"packet {p}: granule position");
                        True(whole[p].Data.AsSpan().SequenceEqual(split[p].Data), $"packet {p} is another one in pieces of {string.Join(", ", pieces)}");
                    }
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A file, from int16 and from float samples, read again by <see cref="AudioLoaderGpu"/>: the length, the channels in their places, and the sound but for the noise of the quality.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task OggVorbisEncoder_Files_LoadAgain()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var sources = OpusSpeechSources();
            using var loader = new AudioLoaderGpu(acc);
            foreach (var (rate, channels, count, least) in new[] { (44100, 2, 70000, 14.0), (48000, 6, 40000, 12.0), (8000, 1, 9000, 8.0), (44100, 2, 1, -100.0) })
            {
                var pcm = VorbisEncoderSound(sources, "turns", rate, channels, count);
                var options = new VorbisEncodeOptions { Quality = .7f, Comments = new[] { "TITLE=turns" }, Serial = 77 };
                byte[] file = await OggVorbisEncoder.EncodeAsync(acc, pcm, rate, channels, options);
                byte[] fromInts = await OggVorbisEncoder.EncodeAsync(acc, pcm.Select(v => (short)(v * 32768)).ToArray(), rate, channels, options);
                True(file.AsSpan().SequenceEqual(fromInts), "int16 samples give the same file");
                var audio = (await loader.LoadAsync(file)).Audio!;
                Equal(rate, audio.SampleRate, "sample rate");
                Equal(channels, audio.Channels, "channels");
                Equal(count, audio.Samples.Length / channels, "samples of a channel");
                var got = audio.Samples;
                double worst = double.MaxValue;
                for (int c = 0; c < channels; c++)
                {
                    double signal = 0, noise = 0;
                    for (int i = 0; i < count; i++)
                    {
                        double want = pcm[i * channels + c], d = got[i * channels + c] - want;
                        signal += want * want;
                        noise += d * d;
                    }
                    if (c != 3 || channels != 6) worst = Math.Min(worst, 10 * Math.Log10((signal + 1e-12) / (noise + 1e-12)));      // the low frequency channel is cut off at 120 Hz or so
                }
                Console.WriteLine($"[report] {rate} Hz, {channels} channels, {count} samples: {file.Length} bytes, the worst channel {worst:F1} dB above its noise");
                True(worst > least, $"{rate} Hz, {channels} channels: a channel is only {worst:F1} dB above its noise");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
