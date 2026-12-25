// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Films whose file ends too early, as a stopped download or recording leaves them: what is whole plays.

using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Video;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// WebM and MKV files cut in the middle of a cluster (behind a block) and in the middle of a block, in its header and in its data: both loaders give every frame whose block is whole, with
    /// the pictures of the whole file, and nothing throws. Without a whole frame the file is refused as damaged.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoLoaders_FilmThatIsCutOff_GivesItsWholeFrames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var encoder = new VideoFileEncoderGpu(acc);
            using var loader = new VideoLoaderGpu(acc);
            var webm = new WebMVideoLoaderGpu(acc);
            var failures = new List<string>();
            const int w = 64, h = 48, count = 10;
            var clip = TestFrames(w, h, count, smooth: true);
            var sound = new float[2 * 48000 * count / 24];
            for (int i = 0; i < sound.Length; i++) sound[i] = (float)(0.3 * Math.Sin(i / 2 * 0.05));
            foreach (var (name, codec, container, audio) in new[]
            {
                ("VP9 WebM", VideoCodec.Vp9, VideoContainer.WebM, false), ("VP9 WebM with sound", VideoCodec.Vp9, VideoContainer.WebM, true),
                ("VP8 WebM", VideoCodec.Vp8, VideoContainer.WebM, false), ("AV1 MKV", VideoCodec.Av1, VideoContainer.Mkv, false),
            })
            {
                byte[] file = await encoder.EncodeAsync(clip, w, h, 24, 1, audio ? new LoadedAudio(48000, 2, sound) : null, new VideoFileEncodeOptions { Codec = codec, Container = container });
                var whole = await loader.LoadAsync(file);
                Equal((count, false), (whole.Frames.Count, whole.IsCutOff), $"{name}: frames of the whole file");
                // where each picture's block ends in the file
                var mkv = new MatroskaContainer(new MemoryStream(file, writable: false));
                ulong track = mkv.Tracks.First(t => t.IsVideo).TrackNumber;
                var ends = new List<(int Start, int End)>();
                int from = 0;
                foreach (var f in mkv.Frames)
                {
                    int at = file.AsSpan(from).IndexOf(f.Data) + from;
                    if (at < from) throw new Exception($"{name}: a frame's bytes were not found in the file");
                    if (f.TrackNumber == track) ends.Add((at, at + f.Data.Length));
                    from = at + f.Data.Length;
                }
                foreach (var (what, cut) in new[]
                {
                    ("behind a block", ends[4].End), ("in a block's data", (ends[5].Start + ends[5].End) / 2), ("a byte before a block's end", ends[7].End - 1), ("in a block's header", ends[6].Start - 2),
                    ("in the last block", ends[^1].End - 1), ("behind the first block", ends[0].End),
                })
                {
                    int expected = ends.Count(e => e.End <= cut);
                    foreach (var (how, load) in new (string, Func<byte[], Task<LoadedVideo>>)[] { ("VideoLoaderGpu", loader.LoadAsync), ("WebMVideoLoaderGpu", webm.LoadAsync) })
                        try
                        {
                            var got = await load(file[..cut]);
                            if (!got.IsCutOff) failures.Add($"{name}, cut {what}, {how}: does not say that it is cut off");
                            if (got.Frames.Count != expected) failures.Add($"{name}, cut {what}, {how}: {got.Frames.Count} frames, {expected} are whole");
                            for (int f = 0; f < Math.Min(got.Frames.Count, expected); f++)
                                if (!got.Frames[f].AsSpan().SequenceEqual(whole.Frames[f])) { failures.Add($"{name}, cut {what}, {how}: frame {f} is another picture"); break; }
                        }
                        catch (Exception e) { failures.Add($"{name}, cut {what}, {how} ({expected} frames are whole): {Cause(e)}"); }
                }
                foreach (var load in new Func<byte[], Task<LoadedVideo>>[] { loader.LoadAsync, webm.LoadAsync })
                    try
                    {
                        var got = await load(file[..(ends[0].End - 1)]);
                        failures.Add($"{name}, cut in the first block: is read, {got.Frames.Count} frames");
                    }
                    catch (InvalidDataException) { }
                    catch (Exception e) { failures.Add($"{name}, cut in the first block: {Cause(e)}"); }
            }
            // sound alone: what plays is the beginning of the whole sound
            byte[] film = await encoder.EncodeAsync(clip, w, h, 24, 1, new LoadedAudio(48000, 2, sound), new VideoFileEncodeOptions { Codec = VideoCodec.Vp9, Container = VideoContainer.WebM });
            using var sounds = new AudioLoaderGpu(acc);
            var (heard, part) = (await sounds.LoadAsync(film), await sounds.LoadAsync(film[..(film.Length * 2 / 3)]));
            int n = part.Audio!.Samples.Length;
            if (heard.IsCutOff || !part.IsCutOff || n == 0 || n >= heard.Audio!.Samples.Length) failures.Add($"sound: {n} samples of {heard.Audio!.Samples.Length}, cut off: {heard.IsCutOff}, {part.IsCutOff}");
            else if (!part.Audio.Samples.AsSpan(0, n).SequenceEqual(heard.Audio.Samples.AsSpan(0, n))) failures.Add("sound: the part that is there is another sound");
            foreach (string f in failures) Console.WriteLine($"[report] {f}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// A film of three clusters cut at every one of its bytes, with known and with unknown sizes of segment and clusters: the container gives the whole blocks and ends, without an exception, once
    /// its header is there; it says that the film is cut off wherever a size tells it. A size that is damaged is still refused: a block behind the end of the file in a cluster, and a cluster in a
    /// segment, that do not run past it.
    /// </summary>
    [TestMethod(Category = "CpuOnly", Timeout = 300000)]
    public async Task MatroskaContainer_FileThatIsCutAtAnyByte_GivesItsWholeBlocks()
    {
        CpuOnlyTest();
        await Task.Yield();
        const long unknown = 0xFFFFFFFFFFFFFF;
        static byte[] Element(string id, long size, params byte[][] content) => Convert.FromHexString(id).Append((byte)1).Concat(BigEndian(7, size)).Concat(content.SelectMany(c => c)).ToArray();
        static byte[] Whole(string id, params byte[][] content) => Element(id, content.Sum(c => c.Length), content);
        static byte[] Block(int number, int bytes) => new byte[] { 0x81, 0, (byte)number, 0x80 }.Concat(Enumerable.Repeat((byte)(0xC0 + number), bytes)).ToArray();
        var failures = new List<string>();
        int cuts = 0, said = 0;
        byte[] head = Whole("1A45DFA3", Whole("4282", "webm"u8.ToArray()));
        byte[] tracks = Whole("1654AE6B", Whole("AE", Whole("D7", new byte[] { 1 }), Whole("83", new byte[] { 1 }), Whole("86", "V_VP9"u8.ToArray())));
        foreach (bool open in new[] { false, true })
        {
            byte[] Around(string id, params byte[][] content) => open ? Element(id, unknown, content) : Whole(id, content);
            // simple blocks, and one in a group with a duration behind it
            byte[] Cluster(int k) => Around("1F43B675", Whole("E7", new byte[] { (byte)k }), Whole("A3", Block(3 * k, 20)), Whole("A0", Whole("A1", Block(3 * k + 1, 9)), Whole("9B", new byte[] { 1 })), Whole("A3", Block(3 * k + 2, 14)));
            byte[] file = head.Concat(Around("18538067", tracks, Cluster(0), Cluster(1), Cluster(2))).ToArray();
            // where each block (or its group) ends
            var ends = new List<int>();
            for (int k = 0; k < 9; k++) ends.Add(file.AsSpan().LastIndexOf((byte)(0xC0 + k)) + 1 + (k % 3 == 1 ? 10 : 0));   // the duration: an element of 1 + 8 + 1 bytes
            int ready = file.AsSpan().IndexOf(tracks) + tracks.Length;
            for (int cut = ready; cut <= file.Length; cut++)
            {
                cuts++;
                string what = $"{(open ? "unknown" : "known")} sizes, {cut} of {file.Length} bytes";
                try
                {
                    var mkv = new MatroskaContainer(new CountedStream(file[..cut], 5000));
                    if (mkv.Tracks.Count() != 1) failures.Add($"{what}: no track");
                    var got = mkv.Frames.Select(f => f.Data[0] - 0xC0).ToList();
                    int expected = ends.Count(e => e <= cut);
                    if (!got.SequenceEqual(Enumerable.Range(0, expected))) failures.Add($"{what}: blocks {string.Join(" ", got)}, the first {expected} are whole");
                    if (mkv.IsCutOff) said++;
                    if (!open && mkv.IsCutOff != cut < file.Length || cut == file.Length && mkv.IsCutOff) failures.Add($"{what}: IsCutOff is {mkv.IsCutOff}");
                }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
        }
        // damaged sizes: the file is whole, one element claims more than is around it
        byte[] claims = Element("A3", 500, Block(0, 20)), stamp = Whole("E7", new byte[] { 0 });
        foreach (var (what, file) in new[]
        {
            ("a block behind the end of the file, in a cluster that ends with it", head.Concat(Whole("18538067", tracks, Whole("1F43B675", stamp, claims))).ToArray()),
            ("the same in a segment of unknown size", head.Concat(Element("18538067", unknown, tracks, Whole("1F43B675", stamp, claims))).ToArray()),
            ("a cluster behind the end of the file, in a segment that ends with it", head.Concat(Whole("18538067", tracks, Element("1F43B675", 500, stamp, Whole("A3", Block(0, 20))))).ToArray()),
        })
            try
            {
                var mkv = new MatroskaContainer(new MemoryStream(file, writable: false));
                failures.Add($"{what}: is read, {mkv.Frames.Count()} blocks, cut off: {mkv.IsCutOff}");
            }
            catch (InvalidDataException) { }
            catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
        Console.WriteLine($"[report] {cuts} files that are cut off, {said} say so, {failures.Count} failures");
        foreach (string f in failures.Take(40)) Console.WriteLine($"[report] {f}");
        NoFailures(failures);
    }
}
