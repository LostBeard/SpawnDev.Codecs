// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AudioLoaderGpu on sound files of every kind it reads: whole, chained, cut off, damaged, with other data between, and samples without compression or with ADPCM in every storage format
// (fixtures: scripts/audio/make_sound_file_fixtures.py, which says for each file whether what must play is ffmpeg's or the format's specification's).

using System.Globalization;
using System.IO.Compression;
using System.Runtime.InteropServices;
using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Audio.Adpcm;
using SpawnDev.Codecs.Container;
using SpawnDev.Codecs.Video;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string SoundFilesPrefix = TestDataPrefix + "SoundFiles.";

    private static List<string[]> SoundFiles() => System.Text.Encoding.ASCII.GetString(ReadEmbedded(SoundFilesPrefix + "files.tsv"))
        .Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => l.Trim().Split('\t')).ToList();

    /// <summary>Ogg with Opus, Vorbis and FLAC (also as before FLAC 1.1.1): 25 files.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task AudioLoaderGpu_Ogg_PlaysWhatTheFileSays() => AudioFilesPlayAsync(25, 4, name => IsOgg(name));

    /// <summary>MP3, FLAC, WebM, Matroska, MP4, WAV, Wave64, AIFF, AU, CAF: 69 files; AAC (MP4, ADTS) and ALAC (CAF) come back undecoded.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task AudioLoaderGpu_OtherFiles_PlayWhatTheFileSays() => AudioFilesPlayAsync(69, 58, name => !IsOgg(name));

    private static bool IsOgg(string name) => name.EndsWith(".opus") || name.EndsWith(".ogg") || name.EndsWith(".oga");

    private async Task AudioFilesPlayAsync(int expected, int expectedExact, Func<string, bool> take)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var loader = new AudioLoaderGpu(acc);
            var failures = new List<string>();
            int files = 0, exact = 0;
            string distances = "";
            foreach (var r in SoundFiles().Where(r => take(r[0])))
            {
                string name = r[0];
                int rate = int.Parse(r[1]), channels = int.Parse(r[2]), samples = int.Parse(r[3]);
                files++;
                LoadedAudioFile file;
                try { file = await loader.LoadAsync(ReadEmbedded(SoundFilesPrefix + name)); }
                catch (Exception ex) { failures.Add($"{name}: {ex.GetType().Name}: {ex.Message}"); continue; }
                if (r[4] == "-")
                {
                    if (file.Audio != null || file.UndecodedAudio is not { } u || u.SampleRate != rate || u.Channels != channels || u.Packets.Count != samples)
                        failures.Add($"{name}: not handed over undecoded with its {samples} packets");
                    continue;
                }
                if (file.Audio is not { } a) { failures.Add($"{name}: no sound"); continue; }
                if (a.SampleRate != rate || a.Channels != channels || a.Samples.Length != samples * channels)
                {
                    failures.Add($"{name}: {a.SampleRate} Hz, {a.Channels} channels, {a.Samples.Length / (double)a.Channels} samples; must be {rate} Hz, {channels}, {samples}");
                    continue;
                }
                if (r[4] != "~")
                {
                    exact++;
                    if (Md5Hex(MemoryMarshal.AsBytes(a.Samples.AsSpan()).ToArray()) != r[4]) failures.Add($"{name}: other samples ({string.Join(" ", a.Samples.Take(6))} ...)");
                    continue;
                }
                using var gz = new GZipStream(new MemoryStream(ReadEmbedded(SoundFilesPrefix + name + ".s16.gz")), CompressionMode.Decompress);
                using var ms = new MemoryStream();
                gz.CopyTo(ms);
                var reference = MemoryMarshal.Cast<byte, short>(ms.ToArray());
                double most = 0, far = double.Parse(r[5], CultureInfo.InvariantCulture);
                int at = 0;
                for (int i = 0; i < reference.Length; i++)
                {
                    double d = Math.Abs(a.Samples[i] - reference[i] / 32768.0);
                    if (!(d <= most)) { most = d; at = i; }
                }
                distances += $", {name} {most:E1}";
                if (!(most <= far)) failures.Add($"{name}: {most:E2} away at sample {at / channels} of channel {at % channels}, at most {far:E2} allowed");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {files} sound files, {exact} without loss; the furthest from the reference{distances}; {failures.Count} failures");
            True(files == expected && exact == expectedExact || failures.Count > 0, $"{files} files, {exact} without loss: the table has {expected} and {expectedExact}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(40)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>ADPCM decoded in pieces of any size is the same sound: blocks of three kinds, also a cut off last one, and Apple's packets, which go on from piece to piece.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task AdpcmDecoderGpu_PiecesOfAnySize_AreTheSameSound()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var decoder = new AdpcmDecoderGpu(acc);
            foreach (string name in new[] { "wav_ms_pairs.wav", "wav_ima_cut.wav", "wav_ima_3_bits.wav", "aifc_ima4.aifc", "caf_ima4_headers.caf" })
            {
                byte[] file = ReadEmbedded(SoundFilesPrefix + name);
                var track = PcmFileReader.Read(file) ?? CafReader.Read(file)!.Value.Sound!;
                async Task<(int Pieces, float[] Sound)> In(int chunk)
                {
                    var parts = await decoder.DecodeAsync(track.Packets[0], track.Adpcm!, track.Channels, chunk);
                    return (parts.Count, parts.SelectMany(p => p).ToArray());
                }
                var (one, whole) = await In(1 << 20);
                Equal(1, one);
                foreach (int chunk in new[] { 1, 700 })
                {
                    var (pieces, sound) = await In(chunk);
                    True(pieces > 1, $"{name}: one piece only");
                    True(sound.AsSpan().SequenceEqual(whole), $"{name} in {pieces} pieces: another sound");
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What does not load says so: a chained file whose links differ, codecs that do not decode here, files without a sound. And a warm-up decodes nothing but takes every file.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task AudioLoaderGpu_RefusesWhatItCannotPlay()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var loader = new AudioLoaderGpu(acc);
            Task Load(byte[] file) => loader.LoadAsync(file);
            byte[] Changed(string name, params (int At, byte Value)[] bytes)
            {
                var file = ReadEmbedded(SoundFilesPrefix + name).ToArray();
                foreach (var (at, value) in bytes) file[at] = value;
                return file;
            }
            await ThrowsAsync<NotSupportedException>(() => Load(ReadEmbedded(SoundFilesPrefix + "flac_chain_differs.oga")), "one link in stereo, one in mono");
            await ThrowsAsync<NotSupportedException>(() => Load(Changed("wav_alaw.wav", (20, 2), (34, 4))), "WAV with Microsoft's ADPCM without its coefficients");
            await ThrowsAsync<NotSupportedException>(() => Load(Changed("au_s16.au", (15, 23))), "AU with G.721");
            await ThrowsAsync<NotSupportedException>(() => Load(Changed("aifc_offset.aifc", (50, (byte)'M'), (51, (byte)'A'), (52, (byte)'C'), (53, (byte)'3'))), "AIFF with MACE");
            await ThrowsAsync<InvalidDataException>(() => Load([0xFF, 0xF1, 0x50, 0x80, 0x02, 0x3F, 0xFC, 0, 0, 0]), "AAC (ADTS), its only frame cut off");
            await ThrowsAsync<InvalidDataException>(() => Load([]), "nothing");
            await ThrowsAsync<InvalidDataException>(() => Load(new byte[1000]), "zeros");
            var opus = ReadEmbedded(SoundFilesPrefix + "opus_stereo.opus");
            int headers = 47 + 28 + opus[47 + 26 + 1];   // the pages of OpusHead (19 bytes) and OpusTags (one segment)
            await ThrowsAsync<InvalidDataException>(() => Load(opus[..headers]), "an Ogg file of headers alone");
            await loader.WarmUpAsync(opus);
            Equal(9001 * 2, (await loader.LoadAsync(opus)).Audio!.Samples.Length);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
