// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The video decoders in a stream with damaged packets, as a live stream with losses has them: what fails says so, nothing is lost by it, and the stream goes on at the next key frame.

using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Each way to fail <paramref name="times"/> times on one decoder: the damaged packet throws, and so do the inter frames behind it, which would predict from the wrong pictures. After each way the
    /// whole stream from its key frame on has the right pictures.
    /// </summary>
    private static async Task DamagedPacketsAsync<T>(string name, IReadOnlyList<byte[]> packets, string[] md5, Func<byte[], Task<byte[]?>> decode, Action<bool> smallLimit,
        (string What, int Packet, Func<byte[], byte[]>? Damage)[] ways, Func<T, bool> saysSo, List<string> failures, int times = 40) where T : Exception
    {
        async Task WholeAsync(string when)
        {
            for (int i = 0; i < packets.Count; i++)
                try
                {
                    byte[]? picture = await decode(packets[i]);
                    if (picture == null || Md5Hex(picture) != md5[i]) failures.Add($"{name}, {when}: picture {i} is {(picture == null ? "missing" : "another one")}");
                }
                catch (Exception e) { failures.Add($"{name}, {when}: packet {i}: {Cause(e)}"); }
        }
        await WholeAsync("whole");
        int refused = 0;
        foreach (var (what, at, damage) in ways)
        {
            for (int n = 0; n < times && failures.Count < 20; n++)
            {
                if (at > 0) for (int i = 0; i < at; i++) await decode(packets[i]);
                if (damage == null) smallLimit(true);
                try
                {
                    await decode(damage?.Invoke(packets[at]) ?? packets[at]);
                    failures.Add($"{name}, {what}, time {n}: does not throw");
                }
                catch (DecodeLimitException) when (damage == null) { }
                catch (T) when (damage != null) { }
                catch (Exception e) { failures.Add($"{name}, {what}, time {n}: {Cause(e)}"); }
                smallLimit(false);
                for (int i = at + 1; i < Math.Min(packets.Count, at + 3); i++)
                    try
                    {
                        await decode(packets[i]);
                        failures.Add($"{name}, {what}, time {n}: inter frame {i} behind it is decoded");
                    }
                    catch (T e) when (saysSo(e)) { refused++; }
                    catch (Exception e) { failures.Add($"{name}, {what}, time {n}: inter frame {i} behind it: {Cause(e)}"); }
            }
            await WholeAsync($"behind \"{what}\"");
        }
        Console.WriteLine($"[report] {name}: {ways.Length} ways to fail, {times} times each; {refused} inter frames behind them refused, {failures.Count} failures");
    }

    private static bool SaysThatAFrameFailed(InvalidDataException e) => e.Message.Contains("before this one did not decode");
    private static byte[] Changed(byte[] packet, int at, byte value)
    {
        var changed = (byte[])packet.Clone();
        changed[at] = value;
        return changed;
    }

    /// <summary>VP9: damaged headers, a first partition that is cut off, a superframe index that contradicts itself, a frame above the limit. (Every failure kept one of 12 frame buffers before 1.1.22.)</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Vp9DecoderGpu_DamagedPackets_GoOnAtTheNextKeyFrame()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var v = Vp9VectorsAll().First(x => x.Name == "vp90-2-02-size-64x64.webm");
            var packets = Vp9Packets.ReadFile(v.File).ToList();
            using var decoder = new Vp9DecoderGpu(acc);
            var failures = new List<string>();
            async Task<byte[]?> Decode(byte[] packet) => (await decoder.DecodePacketAsync(packet))?.Planes;
            // the index of a superframe of two frames whose marker is only at its end
            static byte[] Superframe(byte[] p) => p.Concat(new byte[] { 0, 1, 1, 0xC1 }).ToArray();
            await DamagedPacketsAsync<InvalidDataException>("VP9", packets, v.FrameMd5, Decode, small => decoder.Limits = small ? new DecodeLimits { MaxPixels = 100 } : DecodeLimits.Default, new (string, int, Func<byte[], byte[]>?)[]
            {
                ("a key frame of 3 bytes", 0, p => p[..3]), ("a key frame cut within its first partition", 0, p => p[..20]), ("a key frame without its marker", 0, p => Changed(p, 0, 0)),
                ("a key frame above the limit", 0, null), ("a superframe's index", 0, Superframe),
                ("an inter frame of 2 bytes", 1, p => p[..2]), ("an inter frame without its marker", 2, p => Changed(p, 0, 0)), ("an inter frame above the limit", 1, null), ("an inter frame's superframe index", 1, Superframe),
            }, SaysThatAFrameFailed, failures);

            // what is held can still be shown: show_existing_frame of slot 0, which the key frame filled
            await Decode(packets[0]);
            try
            {
                await Decode(packets[1][..2]);
                failures.Add("an inter frame of 2 bytes is decoded");
            }
            catch (InvalidDataException) { }
            byte[]? held = await Decode([0x88]);
            if (held == null || Md5Hex(held) != v.FrameMd5[0]) failures.Add("the key frame's picture is not shown again behind a damaged frame");
            foreach (string f in failures.Take(12)) Console.WriteLine($"[report] {f}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>VP8: packets that are too short, a damaged start code, partitions that are cut off or end early, a frame above the limit.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Vp8DecoderGpu_DamagedPackets_GoOnAtTheNextKeyFrame()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var v = Vp8Vectors().First(x => x.Name == "vp80-00-comprehensive-001.ivf");
            var packets = Vp8Packets.ReadFile(v.File).Take(6).ToList();
            using var decoder = new Vp8DecoderGpu(acc);
            var failures = new List<string>();
            await DamagedPacketsAsync<Vp8DecodeException>("VP8", packets, v.FrameMd5, async p => (await decoder.DecodePacketAsync(p))?.Planes, small => decoder.Limits = small ? new DecodeLimits { MaxPixels = 100 } : DecodeLimits.Default,
                new (string, int, Func<byte[], byte[]>?)[]
                {
                    ("a key frame of 2 bytes", 0, p => p[..2]), ("a key frame without its start code", 0, p => Changed(p, 3, 0)), ("a key frame cut within its first partition", 0, p => p[..30]),
                    ("a key frame whose last partition ends early", 0, p => p[..(p.Length * 2 / 3)]), ("a key frame above the limit", 0, null),
                    ("no byte of an inter frame", 1, _ => []), ("an inter frame cut within its first partition", 1, p => p[..4]), ("an inter frame whose last partition ends early", 2, p => p[..(p.Length * 2 / 3)]),
                }, e => e.Error == Vp8DecodeError.AfterDamage, failures);
            foreach (string f in failures.Take(12)) Console.WriteLine($"[report] {f}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>AV1: OBUs that are cut off or not valid, a frame above the limit.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1DecoderGpu_DamagedPackets_GoOnAtTheNextKeyFrame()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var v = Av1Vectors().First(x => x.Name == "av1-1-b8-06-mfmv.ivf");
            using var decoder = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            await DamagedPacketsAsync<InvalidDataException>("AV1", v.TemporalUnits, v.Frames.Select(f => f.Md5).ToArray(), async p => (await decoder.DecodePacketAsync(p))?.Planes,
                small => decoder.Limits = small ? new DecodeLimits { MaxPixels = 100 } : DecodeLimits.Default, new (string, int, Func<byte[], byte[]>?)[]
                {
                    ("a key frame that is cut off", 0, p => p[..(p.Length / 2)]), ("a key frame's OBU with its forbidden bit", 0, p => Changed(p, 2, (byte)(p[2] | 0x80))), ("a key frame above the limit", 0, null),
                    ("an inter frame that is cut off", 1, p => p[..(p.Length / 2)]), ("an inter frame's OBU with its forbidden bit", 1, p => Changed(p, 2, (byte)(p[2] | 0x80))), ("an inter frame above the limit", 1, null),
                }, SaysThatAFrameFailed, failures, times: 12);
            foreach (string f in failures.Take(12)) Console.WriteLine($"[report] {f}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// VP9 frames cut to every length: an exception, or the right picture where what is missing is not needed, never another picture (the reader of the data gives zeros behind their end). The same
    /// for the overload that leaves the picture on the accelerator, and for a file with such a frame, which the loader refuses.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Vp9DecoderGpu_DataThatEndEarly_AreRefused()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var v = Vp9VectorsAll().First(x => x.Name == "vp90-2-02-size-64x64.webm");
            var packets = Vp9Packets.ReadFile(v.File).ToList();
            using var decoder = new Vp9DecoderGpu(acc);
            using var dst = acc.Allocate1D<byte>(64 * 64 * 3 / 2);
            var failures = new List<string>();
            int refused = 0, early = 0, right = 0;
            foreach (int k in new[] { 0, 1 })
                for (int length = 1; length < packets[k].Length; length++)
                    foreach (bool onDevice in length % 8 == 0 ? new[] { false, true } : new[] { false })
                    {
                        if (k > 0) await decoder.DecodePacketAsync(packets[0]);
                        string what = $"frame {k}, {length} of {packets[k].Length} bytes{(onDevice ? ", on the accelerator" : "")}";
                        try
                        {
                            byte[]? picture;
                            if (onDevice)
                            {
                                await decoder.DecodePacketAsync(packets[k][..length], dst.View);
                                picture = await DeviceTransfer.DownloadAsync(dst.View, dst.Length);
                            }
                            else picture = (await decoder.DecodePacketAsync(packets[k][..length]))?.Planes;
                            if (picture == null || Md5Hex(picture) != v.FrameMd5[k]) failures.Add($"{what}: another picture");
                            else right++;
                        }
                        catch (InvalidDataException e)
                        {
                            refused++;
                            if (e.Message.Contains("end before its blocks")) early++;
                        }
                        catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
                    }
            if (early == 0) failures.Add("no frame was refused because its data end early");
            for (int i = 0; i < packets.Count; i++)
                if (Md5Hex((await decoder.DecodePacketAsync(packets[i]))!.Planes) != v.FrameMd5[i]) failures.Add($"picture {i} is another one behind all that");

            // a file: the loader leaves the pictures on the accelerator and asks once, at its end
            byte[] cut = packets[2][..(packets[2].Length / 2)];
            using var loader = new VideoLoaderGpu(acc);
            Equal(packets.Count, (await loader.LoadAsync(IvfOf("VP90", 64, 64, packets))).Frames.Count, "frames of the whole file");
            foreach (int place in new[] { 2, packets.Count - 1 })
                try
                {
                    var damaged = packets.ToList();
                    damaged[place] = place == 2 ? cut : packets[place][..(packets[place].Length / 2)];
                    failures.Add($"a file whose frame {place} ends early is read, {(await loader.LoadAsync(IvfOf("VP90", 64, 64, damaged))).Frames.Count} frames");
                }
                catch (InvalidDataException) { }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 cut to every length: {refused} refused, {early} of them because the data end early, {right} right, {failures.Count} failures");
            foreach (string f in failures.Take(12)) Console.WriteLine($"[report] {f}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    private static byte[] IvfOf(string fourCc, int width, int height, IEnumerable<byte[]> packets)
    {
        var file = new MemoryStream();
        void Write(long value, int bytes) { for (int i = 0; i < bytes; i++) file.WriteByte((byte)(value >> 8 * i)); }
        file.Write("DKIF"u8);
        Write(0, 2); Write(32, 2);
        file.Write(System.Text.Encoding.ASCII.GetBytes(fourCc));
        Write(width, 2); Write(height, 2); Write(30, 4); Write(1, 4); Write(packets.Count(), 4); Write(0, 4);
        int time = 0;
        foreach (byte[] packet in packets)
        {
            Write(packet.Length, 4); Write(time++, 8);
            file.Write(packet);
        }
        return file.ToArray();
    }

    /// <summary>
    /// AV1 frames whose last tile is cut, with sizes that fit the shorter data: refused, or right where what is missing is not needed. (The decoder looks up to two bytes ahead of what it has used, so
    /// up to two missing bytes can give another picture that only the padding bits would show, as in libaom's decoder without that check.)
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1DecoderGpu_DataThatEndEarly_AreRefused()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var v = Av1Vectors().First(x => x.Name == "av1-1-b8-06-mfmv.ivf");
            using var decoder = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            int early = 0, right = 0;
            // the last OBU of a temporal unit with so many bytes less, and the size it has then
            static byte[] Shorter(byte[] tu, int less)
            {
                int at = 0, header = 0, start = 0, size = 0;
                while (at < tu.Length)
                {
                    header = at;
                    int p = at + ((tu[at] & 4) != 0 ? 2 : 1), shift = 0;
                    size = 0;
                    do { size |= (tu[p] & 0x7F) << shift; shift += 7; } while ((tu[p++] & 0x80) != 0);
                    start = p;
                    at = p + size;
                }
                var bytes = new List<byte>();
                for (int rest = size - less; ; rest >>= 7)
                {
                    bytes.Add((byte)(rest > 127 ? rest & 0x7F | 0x80 : rest));
                    if (rest <= 127) break;
                }
                return tu[..(header + ((tu[header] & 4) != 0 ? 2 : 1))].Concat(bytes).Concat(tu[start..(start + size - less)]).ToArray();
            }
            foreach (int k in new[] { 0, 1 })
            {
                byte[] tu = v.TemporalUnits[k];
                foreach (int less in new[] { 3, 4, 8, 20, 100, tu.Length / 4, tu.Length / 2, tu.Length * 3 / 4 })
                {
                    for (int i = 0; i < k; i++) await decoder.DecodePacketAsync(v.TemporalUnits[i]);
                    try
                    {
                        var picture = await decoder.DecodePacketAsync(Shorter(tu, less));
                        if (picture == null || Md5Hex(picture.Planes) != v.Frames[k].Md5) failures.Add($"frame {k} of {tu.Length} bytes, {less} less: another picture");
                        else right++;
                    }
                    catch (InvalidDataException e) when (e.Message.Contains("end before its blocks")) { early++; }
                    catch (Exception e) { failures.Add($"frame {k} of {tu.Length} bytes, {less} less: {Cause(e)}"); }
                }
            }
            if (early == 0) failures.Add("no frame was refused because its data end early");
            Console.WriteLine($"[report] {acc.AcceleratorType}: AV1 frames with shorter data: {early} refused, {right} right, {failures.Count} failures");
            foreach (string f in failures.Take(12)) Console.WriteLine($"[report] {f}");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
