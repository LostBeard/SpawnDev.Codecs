// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Films whose file ends too early, as a stopped download or recording leaves them: what is whole plays.

using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;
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

    /// <summary>
    /// MP4 films with pictures and sound that take turns, cut at every one of their bytes: the index in front (the data's size in 32 and 64 bits, and left open), fragments, and the index at the end.
    /// Each track gives its samples up to its first one that is not whole, and says that there were more. Without the whole index the file is refused, and the message names it.
    /// </summary>
    [TestMethod(Category = "CpuOnly", Timeout = 120000)]
    public async Task Mp4Demuxer_FileThatIsCutAtAnyByte_GivesItsWholeSamples()
    {
        CpuOnlyTest();
        await Task.Yield();
        static byte[] Row(params long[] numbers) => numbers.SelectMany(n => BigEndian(4, n)).ToArray();
        static byte[] Full(string type, long flags, params byte[][] content) => AvifBox(type, content.Prepend(BigEndian(4, flags)).ToArray());
        static byte[] Join(params byte[][] parts) => parts.SelectMany(p => p).ToArray();
        byte[] picture = new byte[78], sound = new byte[28];
        (picture[25], picture[27], sound[17]) = (64, 48, 2);
        // samples 0, 2, 4, 6 are pictures (track 1), 1, 3, 5, 7 sound (track 2)
        int[] sizes = { 30, 7, 25, 9, 40, 5, 12, 8 };
        byte[] data = sizes.SelectMany((n, k) => Enumerable.Repeat((byte)(0xC0 + k), n)).ToArray();
        int[] starts = sizes.Select((_, k) => sizes.Take(k).Sum()).ToArray();
        byte[] ftyp = AvifBox("ftyp", "isom"u8.ToArray(), new byte[4], "isom"u8.ToArray()), more = AvifBox("free", new byte[20]);
        byte[] Track(int id, params byte[][] tables) => AvifBox("trak", Full("tkhd", 0, Row(0, 0, id), new byte[68]), AvifBox("mdia", Full("mdhd", 0, Row(0, 0, 1000, 0, 0)),
            Full("hdlr", 0, new byte[4], id == 1 ? "vide"u8.ToArray() : "soun"u8.ToArray(), new byte[13]),
            AvifBox("minf", AvifBox("stbl", tables.Prepend(Full("stsd", 0, Row(1), id == 1 ? AvifBox("av01", picture) : AvifBox("mp4a", sound))).ToArray()))));
        byte[] Index(long at, int tooLong = 0) => AvifBox("moov", new[] { 1, 2 }.Select(id =>
        {
            var own = Enumerable.Range(0, sizes.Length).Where(k => k % 2 == id - 1).ToArray();
            return Track(id, Full("stsz", 0, Row(0, own.Length), Row(own.Select(k => (long)sizes[k] + (k == 7 ? tooLong : 0)).ToArray())), Full("stsc", 0, Row(1, 1, 1, 1)),
                Full("stco", 0, Row(own.Length), Row(own.Select(k => at + starts[k]).ToArray())));
        }).ToArray());
        byte[] Media(byte[] header) => Join(header, data);
        byte[] normal = Join(BigEndian(4, 8 + data.Length), "mdat"u8.ToArray()), open = Join(BigEndian(4, 0), "mdat"u8.ToArray()), wide = Join(BigEndian(4, 1), "mdat"u8.ToArray(), BigEndian(8, 16 + data.Length));

        // a film: its bytes, where the index is whole, where the data begin, where each sample lies, and where the tables that name it begin and are whole
        var films = new List<(string What, byte[] File, int Ready, int DataAt, int[] At, (int From, int To)[] Named)>();
        int head = ftyp.Length + Index(0).Length;
        foreach (var (what, header, behind) in new[] { ("index in front", normal, more), ("data in 64 bits", wide, more), ("data without a size", open, Array.Empty<byte>()) })
        {
            int at = head + header.Length;
            films.Add((what, Join(ftyp, Index(at), Media(header), behind), head, at, starts.Select(k => at + k).ToArray(), sizes.Select(_ => (0, 0)).ToArray()));
        }
        int first = ftyp.Length + normal.Length;
        films.Add(("index at the end", Join(ftyp, Media(normal), Index(first)), first + data.Length + head - ftyp.Length, first, starts.Select(k => first + k).ToArray(), sizes.Select(_ => (0, 0)).ToArray()));
        foreach (int each in new[] { 2, 4 })
        {
            byte[] nothing = Join(Full("stsz", 0, Row(0, 0)), Full("stsc", 0, Row(0)), Full("stco", 0, Row(0)));
            byte[] film = Join(ftyp, AvifBox("moov", Track(1, nothing), Track(2, nothing), AvifBox("mvex", Full("trex", 0, Row(1, 1, 10, 0, 0)), Full("trex", 0, Row(2, 1, 10, 0, 0)))));
            int ready = film.Length;
            var (at, named) = (new int[sizes.Length], new (int, int)[sizes.Length]);
            for (int from = 0; from < sizes.Length; from += each)
            {
                // the places count from the fragment's own beginning
                byte[] Tables(int length) => AvifBox("moof", new[] { 1, 2 }.Select(id => AvifBox("traf", Enumerable.Range(from, each).Where(k => k % 2 == id - 1)
                    .Select(k => Full("trun", 0x201, Row(1, length + 8 + starts[k] - starts[from], sizes[k]))).Prepend(Full("tfhd", 0x20000, Row(id))).ToArray())).ToArray());
                int length = Tables(0).Length, begin = film.Length;
                byte[] own = data[starts[from]..(from + each < sizes.Length ? starts[from + each] : data.Length)];
                for (int k = from; k < from + each; k++) (at[k], named[k]) = (begin + length + 8 + starts[k] - starts[from], (begin, begin + length));
                film = Join(film, Tables(length), AvifBox("mdat", own));
            }
            films.Add(($"fragments of {each} samples", film, ready, 0, at, named));
        }

        var failures = new List<string>();
        int files = 0, refused = 0, said = 0;
        foreach (var (what, file, ready, dataAt, at, named) in films)
            for (int cut = 0; cut <= file.Length; cut++)
            {
                files++;
                string how = $"{what}, {cut} of {file.Length} bytes";
                try
                {
                    var tracks = Mp4Demuxer.Read(file[..cut]);
                    if (cut < ready || cut < dataAt) { failures.Add($"{how}: is read, without {(cut < ready ? "the index" : "any data")}"); continue; }
                    if (tracks.Count != 2) { failures.Add($"{how}: {tracks.Count} tracks"); continue; }
                    foreach (var track in tracks)
                    {
                        var own = Enumerable.Range(0, sizes.Length).Where(k => k % 2 == (int)track.TrackId - 1).ToList();
                        var whole = own.TakeWhile(k => named[k].To <= cut && at[k] + sizes[k] <= cut).ToList();
                        // (a file that ends between two fragments, or in the first 8 bytes of one, does not show that there were more)
                        bool lacks = own.Any(k => named[k].To <= cut ? at[k] + sizes[k] > cut : named[k].From + 8 <= cut);
                        if (!track.Samples.Select(s => s.Data).SelectMany(d => d).SequenceEqual(whole.SelectMany(k => Enumerable.Repeat((byte)(0xC0 + k), sizes[k]))) || track.Samples.Count != whole.Count)
                            failures.Add($"{how}, track {track.TrackId}: {track.Samples.Count} samples, {whole.Count} are whole");
                        if (track.IsCutOff != lacks) failures.Add($"{how}, track {track.TrackId}: IsCutOff is {track.IsCutOff}");
                        if (track.IsCutOff) said++;
                    }
                }
                catch (InvalidDataException e) when (cut < ready || cut < dataAt)
                {
                    refused++;
                    if (cut < ready && !e.Message.Contains("index")) failures.Add($"{how}: \"{e.Message}\" does not name the index");
                }
                catch (Exception e) { failures.Add($"{how}: {Cause(e)}"); }
            }
        // damage: a sample that ends behind the file and behind the data it lies in, in a whole file and in one that is cut
        byte[] damaged = Join(ftyp, Index(head + normal.Length, 5), Media(normal));
        foreach (var (what, file) in new[] { ("a sample that ends behind its data", damaged), ("the same in a file that is cut", damaged[..^3]) })
            try { failures.Add($"{what}: is read, {string.Join(" and ", Mp4Demuxer.Read(file).Select(t => t.Samples.Count))} samples"); }
            catch (InvalidDataException) { }
            catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
        Console.WriteLine($"[report] {files} MP4 files: {refused} without an index or data refused, {said} tracks say that they are cut off, {failures.Count} failures");
        foreach (string f in failures.Take(20)) Console.WriteLine($"[report] {f}");
        NoFailures(failures);
    }

    /// <summary>The same MP4 with its index in front of its data, as a file for the web has it; the places in the tables move with the data.</summary>
    private static byte[] Mp4IndexInFront(byte[] file)
    {
        var boxes = new List<(string Type, int Start, int End)>();
        for (int p = 0; p < file.Length;)
        {
            int size = (int)System.Buffers.Binary.BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan(p));
            if (size < 8) throw new Exception($"a box of {size} bytes at {p}");
            boxes.Add((System.Text.Encoding.ASCII.GetString(file, p + 4, 4), p, p + size));
            p += size;
        }
        var (_, start, end) = boxes.Single(b => b.Type == "moov");
        int media = boxes.Single(b => b.Type == "mdat").Start;
        if (start < media) return file;
        byte[] index = file[start..end];
        for (int at = 0; index.AsSpan(at).IndexOf("stco"u8) is >= 0 and var next;)
        {
            at += next + 4;
            int count = (int)System.Buffers.Binary.BinaryPrimitives.ReadUInt32BigEndian(index.AsSpan(at + 4));
            for (int k = 0; k < count; k++)
            {
                var place = index.AsSpan(at + 8 + 4 * k, 4);
                System.Buffers.Binary.BinaryPrimitives.WriteUInt32BigEndian(place, System.Buffers.Binary.BinaryPrimitives.ReadUInt32BigEndian(place) + (uint)index.Length);
            }
        }
        return file[..media].Concat(index).Concat(file[media..start]).Concat(file[end..]).ToArray();
    }

    /// <summary>
    /// MP4 files with their index in front, cut behind a picture, within one and within the last one, without and with sound: the loader gives every picture up to the first that is not whole, as in
    /// the whole file, and the sound that is there. Without a whole picture, and with an index at the end that is missing, the file is refused.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoLoaderGpu_Mp4ThatIsCutOff_GivesItsWholeFrames()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            using var encoder = new VideoFileEncoderGpu(acc);
            using var loader = new VideoLoaderGpu(acc);
            using var sounds = new AudioLoaderGpu(acc);
            var failures = new List<string>();
            const int w = 64, h = 48, count = 10;
            var clip = TestFrames(w, h, count, smooth: true);
            var sound = new float[2 * 48000 * count / 24];
            for (int i = 0; i < sound.Length; i++) sound[i] = (float)(0.3 * Math.Sin(i / 2 * 0.05));
            foreach (var (name, codec, audio) in new[] { ("VP9", VideoCodec.Vp9, false), ("VP9 with sound", VideoCodec.Vp9, true), ("AV1", VideoCodec.Av1, false) })
            {
                byte[] written = await encoder.EncodeAsync(clip, w, h, 24, 1, audio ? new LoadedAudio(48000, 2, sound) : null, new VideoFileEncodeOptions { Codec = codec, Container = VideoContainer.Mp4 });
                byte[] file = Mp4IndexInFront(written);
                var whole = await loader.LoadAsync(file);
                Equal((count, false), (whole.Frames.Count, whole.IsCutOff), $"{name}: frames of the whole file");
                var ends = new List<(int Start, int End)>();
                int from = file.AsSpan().IndexOf("mdat"u8);
                foreach (var s in Mp4Demuxer.Read(file).First(t => t.Handler == "vide").Samples)
                {
                    int at = file.AsSpan(from).IndexOf(s.Data) + from;
                    if (at < from) throw new Exception($"{name}: a frame's bytes were not found in the file");
                    ends.Add((at, at + s.Data.Length));
                    from = at + s.Data.Length;
                }
                foreach (var (what, cut) in new[]
                {
                    ("behind a picture", ends[4].End), ("within a picture", (ends[5].Start + ends[5].End) / 2), ("a byte before a picture's end", ends[7].End - 1), ("in the last picture", ends[^1].End - 1),
                    ("behind the first picture", ends[0].End),
                })
                {
                    int expected = ends.Count(e => e.End <= cut);
                    try
                    {
                        var got = await loader.LoadAsync(file[..cut]);
                        if (!got.IsCutOff) failures.Add($"{name}, cut {what}: does not say that it is cut off");
                        if (got.Frames.Count != expected) failures.Add($"{name}, cut {what}: {got.Frames.Count} frames, {expected} are whole");
                        for (int f = 0; f < Math.Min(got.Frames.Count, expected); f++)
                            if (!got.Frames[f].AsSpan().SequenceEqual(whole.Frames[f])) { failures.Add($"{name}, cut {what}: frame {f} is another picture"); break; }
                    }
                    catch (Exception e) { failures.Add($"{name}, cut {what} ({expected} frames are whole): {Cause(e)}"); }
                }
                foreach (var (what, bytes) in new[] { ("in the first picture", file[..(ends[0].End - 1)]), ("before its index", written[..(written.Length / 2)]) })
                    try { failures.Add($"{name}, cut {what}: is read, {(await loader.LoadAsync(bytes)).Frames.Count} frames"); }
                    catch (InvalidDataException) { }
                    catch (Exception e) { failures.Add($"{name}, cut {what}: {Cause(e)}"); }
                if (!audio) continue;
                var (heard, part) = (await sounds.LoadAsync(file), await sounds.LoadAsync(file[..(file.Length * 2 / 3)]));
                int n = part.Audio!.Samples.Length;
                if (heard.IsCutOff || !part.IsCutOff || n == 0 || n >= heard.Audio!.Samples.Length) failures.Add($"{name}: {n} samples of {heard.Audio!.Samples.Length}, cut off: {heard.IsCutOff}, {part.IsCutOff}");
                else if (!part.Audio.Samples.AsSpan(0, n).SequenceEqual(heard.Audio.Samples.AsSpan(0, n))) failures.Add($"{name}: the part that is there is another sound");
            }
            foreach (string f in failures) Console.WriteLine($"[report] {f}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
