// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VideoLoaderGpu on VP8 files and on every sound codec that decodes here (SoundLoaderGpu), against what ffmpeg shows and plays (fixtures: scripts/video/make_video_sound_fixtures.py).

using System.IO.Compression;
using System.Runtime.InteropServices;
using SpawnDev.Codecs.Video;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string VideoSoundPrefix = TestDataPrefix + "VideoSound.";

    /// <summary>
    /// Files with VP8 or VP9 video and Vorbis (1, 2, 6 and 8 channels), Opus (6, 8 and 10 channels, one with an output gain, one with a matrix that ffmpeg does not know: its streams by ffmpeg, the matrix by the fixture's script), MP3, FLAC (one cut out of a longer stream) or PCM (8 to 64 bits, both byte orders) in WebM, Matroska and
    /// MP4, one of them with packed tracks (zlib and header stripping, as mkvmerge can write them). Every picture is ffmpeg's; the sound has ffmpeg's rate, channels in ffmpeg's order and exactly as many samples, the same ones where the codec has no loss and within
    /// 1.2e-4 (Vorbis), 2.5e-4 (Opus) or 5e-4 (MP3) where the other decoder (libopus for Opus) rounds in other places. AAC comes back undecoded, with its delay. One VP8 file has the header bit that ffmpeg takes for full range.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task VideoLoaderGpu_EverySound_MatchesFfmpeg()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var loader = new VideoLoaderGpu(acc);
            var failures = new List<string>();
            int files = 0, exact = 0;
            string distances = "";
            foreach (string line in System.Text.Encoding.ASCII.GetString(ReadEmbedded(VideoSoundPrefix + "files.tsv")).Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                string[] r = line.Trim().Split('\t');
                string name = r[0];
                files++;
                LoadedVideo v;
                try { v = await loader.LoadAsync(ReadEmbedded(VideoSoundPrefix + name)); }
                catch (Exception ex) when (ex is NotSupportedException or InvalidDataException or ArgumentException) { failures.Add($"{name}: {ex.Message}"); continue; }

                string said = $"{v.Width}x{v.Height}, {v.FrameRate} a second, transfer {v.TransferCharacteristics}", theirs = $"{r[1]}x{r[2]}, {r[3]} a second, transfer {r[4]}";
                if (said != theirs) failures.Add($"{name}: {said}; ffprobe says {theirs}");
                string[] want = r[5].Split(',');
                if (v.Frames.Count != want.Length) failures.Add($"{name}: {v.Frames.Count} pictures, ffmpeg shows {want.Length}");
                int other = Enumerable.Range(0, Math.Min(v.Frames.Count, want.Length)).Count(f => Md5Hex(MemoryMarshal.AsBytes(v.Frames[f].AsSpan()).ToArray()) != want[f]);
                if (other > 0) failures.Add($"{name}: {other} of {want.Length} pictures are not ffmpeg's");
                if (v.Timings is not { } tm || tm.FrameMs.Count != v.Frames.Count) failures.Add($"{name}: no times for every picture");

                if (r.Length == 6)
                {
                    if (v.Audio != null || v.UndecodedAudio != null) failures.Add($"{name}: a sound the file does not have");
                    continue;
                }
                int rate = int.Parse(r[6]), channels = int.Parse(r[7]);
                if (r[8] == "-")
                {
                    if (v.Audio != null || v.UndecodedAudio is not { } u) { failures.Add($"{name}: not handed over undecoded"); continue; }
                    long bytes = u.Packets.Sum(p => (long)p.Data.Length);
                    said = $"{u.Codec} {u.SampleRate} Hz, {u.Channels} channels, {u.Packets.Count} packets, delay {u.PrimingSamples}, {bytes} bytes";
                    theirs = $"A_AAC {rate} Hz, {channels} channels, {r[9]} packets, delay {r[10]}, {r[11]} bytes";
                    if (said != theirs) failures.Add($"{name}: {said}; ffprobe says {theirs}");
                    // a packet is 1024 samples; Matroska's times are whole milliseconds
                    for (int p = 0; p < u.Packets.Count; p++)
                        if (Math.Abs(u.Packets[p].Pts - (p * 1024L - u.PrimingSamples)) > rate / 1000 + 1) { failures.Add($"{name}: packet {p} at sample {u.Packets[p].Pts}"); break; }
                    if (u.Timescale != rate || u.Config is not { Length: >= 2 }) failures.Add($"{name}: timescale {u.Timescale}, {u.Config?.Length ?? 0} bytes of configuration");
                    continue;
                }
                if (v.Audio is not { } a) { failures.Add($"{name}: no sound"); continue; }
                int samples = int.Parse(r[8]);
                if (a.SampleRate != rate || a.Channels != channels || a.Samples.Length != samples * channels)
                {
                    failures.Add($"{name}: {a.SampleRate} Hz, {a.Channels} channels, {a.Samples.Length / (double)a.Channels} samples; ffmpeg plays {rate} Hz, {channels}, {samples}");
                    continue;
                }
                if (r[9] != "~")
                {
                    exact++;
                    if (Md5Hex(MemoryMarshal.AsBytes(a.Samples.AsSpan()).ToArray()) != r[9]) failures.Add($"{name}: other samples than ffmpeg's");
                    continue;
                }
                using var gz = new GZipStream(new MemoryStream(ReadEmbedded(VideoSoundPrefix + name + ".s16.gz")), CompressionMode.Decompress);
                using var ms = new MemoryStream();
                gz.CopyTo(ms);
                var reference = MemoryMarshal.Cast<byte, short>(ms.ToArray());
                double most = 0;
                int at = 0;
                for (int i = 0; i < reference.Length; i++)
                {
                    double d = Math.Abs(a.Samples[i] - reference[i] / 32768.0);
                    if (!(d <= most)) { most = d; at = i; }
                }
                distances += $", {name} {most:E1}";
                if (!(most <= (name.Contains("mp3") ? 5e-4 : name.Contains("opus") ? 2.5e-4 : 1.2e-4))) failures.Add($"{name}: {most:E2} from ffmpeg's sound at sample {at / channels} of channel {at % channels}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {files} files with VP8 and VP9, {exact} sounds without loss equal to ffmpeg's; the furthest from it{distances}; {failures.Count} failures");
            True(files == 28 && exact == 12, $"{files} files, {exact} sounds without loss: the table has 28 and 12");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(30)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
