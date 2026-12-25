// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The video decoders in a stream with damaged packets, as a live stream with losses has them: what fails says so, nothing is lost by it, and the stream goes on at the next key frame.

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
}
