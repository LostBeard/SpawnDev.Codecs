// Tests for the VP8 stream decoder (Vp8DecoderGpu: key AND inter frames) against libvpx's VP8 conformance vectors
// (TestData/Vp8Conformance/SOURCES.md): every vector's every output frame must have libvpx's MD5 (the .md5 next to it,
// from libvpx's own test data, never from this library). The vectors cover intra and inter frames, golden / alt-ref
// refresh, copy and sign bias, hidden frames, every motion vector mode and SPLITMV partitioning, six-tap / bilinear /
// full-pixel prediction (versions 0..3), segmentation map persistence and updates, 1..8 token partitions, loop-filter
// sharpness and deltas, odd sizes (175x143) down to 16x16 and up to 1432x888 and 1920x96.
//
// What can fail: any decoded pixel (MD5 per output frame), the number of output frames (hidden frames must not be output),
// the ArrayView1D overload (into a poisoned, over-long buffer: nothing past the picture may be written), the TypedArray
// overload (browser), and the error of a stream that does not start with a key frame.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string Vp8VectorPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.Vp8Conformance.";

    private sealed record Vp8Vector(string Name, byte[] File, string[] FrameMd5);

    /// <summary>Every embedded VP8 vector (VP8_FILE_FILTER=substring limits them on desktop, for diagnostics).</summary>
    private static List<Vp8Vector> Vp8Vectors()
    {
        string? only = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("VP8_FILE_FILTER");
        var asm = typeof(CodecsTestBase).Assembly;
        var list = new List<Vp8Vector>();
        foreach (string res in asm.GetManifestResourceNames().Order(StringComparer.Ordinal))
        {
            if (!res.StartsWith(Vp8VectorPrefix, StringComparison.Ordinal) || !res.EndsWith(".ivf", StringComparison.Ordinal)) continue;
            string name = res[Vp8VectorPrefix.Length..];
            if (only != null && !name.Contains(only)) continue;
            list.Add(new Vp8Vector(name, ReadEmbedded(res), Md5Lines(ReadEmbedded(res + ".md5"))));
        }
        return list;
    }

    /// <summary>Decode files index % parts == part through the managed API; every output frame against libvpx's MD5.</summary>
    private async Task Vp8DecodeEveryFrameAsync(int part, int parts)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var vectors = Vp8Vectors();
            if (Environment.GetEnvironmentVariable("VP8_FILE_FILTER") == null) True(vectors.Count == 62, $"{vectors.Count} VP8 vectors embedded, expected 62");
            var failures = new List<string>();
            int files = 0, outputs = 0;
            var clock = System.Diagnostics.Stopwatch.StartNew();
            for (int index = 0; index < vectors.Count; index++)
            {
                if (index % parts != part) continue;
                var v = vectors[index];
                files++;
                using var dec = new Vp8DecoderGpu(acc);
                int shown = 0;
                int bad = 0;
                try
                {
                    await foreach (var frame in dec.DecodeFileAsync(v.File))
                    {
                        if (shown < v.FrameMd5.Length && Md5Hex(frame.Planes) != v.FrameMd5[shown])
                        {
                            if (bad++ < 3) failures.Add($"{v.Name} output frame {shown + 1} ({frame.Format.Width}x{frame.Format.Height}): MD5 differs from libvpx's");
                        }
                        shown++;
                    }
                }
                catch (Exception ex)
                {
                    failures.Add($"{v.Name} after {shown} frames: {ex.GetType().Name}: {ex.Message}");
                }
                outputs += shown;
                if (bad > 3) failures.Add($"{v.Name}: {bad} of {shown} output frames differ");
                if (shown != v.FrameMd5.Length) failures.Add($"{v.Name}: {shown} output frames, libvpx {v.FrameMd5.Length}");
            }
            Console.WriteLine($"{acc.AcceleratorType} VP8 part {part + 1} of {parts}: {files} files, {outputs} output frames, {clock.Elapsed.TotalSeconds:F0} s");
            True(failures.Count == 0, $"{failures.Count} mismatches:\n" + string.Join("\n", failures.Take(60)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Every libvpx VP8 conformance vector (inter frames, golden / alt-ref, hidden frames, SPLITMV, bilinear and full-pixel
    /// versions, segmentation, partitions, sharpness, odd sizes): every output frame has libvpx's MD5. First of two halves.
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "NotOnWebGL")]
    public Task Vp8Decode_EveryVector_MatchesLibvpx_Part1of2() => Vp8DecodeEveryFrameAsync(0, 2);

    /// <inheritdoc cref="Vp8Decode_EveryVector_MatchesLibvpx_Part1of2"/>
    [TestMethod(Timeout = 3600000, Category = "NotOnWebGL")]
    public Task Vp8Decode_EveryVector_MatchesLibvpx_Part2of2() => Vp8DecodeEveryFrameAsync(1, 2);

    /// <summary>
    /// The ArrayView1D overload (packet already on the accelerator, picture into a poisoned, over-long caller buffer) gives
    /// libvpx's pictures and writes nothing past them; a hidden frame returns null and still updates the references.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public async Task Vp8DecoderGpu_ArrayViewOverload_MatchesLibvpx()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            int outputs = 0, hidden = 0;
            foreach (var v in Vp8Vectors().Where(v => v.Name is "vp80-00-comprehensive-006.ivf" or "vp80-05-sharpness-1438.ivf"
                         or "vp80-00-comprehensive-010.ivf" or "vp80-03-segmentation-1436.ivf" or "vp80-00-comprehensive-018.ivf"))
            {
                using var dec = new Vp8DecoderGpu(acc);
                int shown = 0;
                foreach (byte[] packet in Vp8Packets.ReadFile(v.File))
                {
                    using var dPacket = acc.Allocate1D<byte>(packet.Length + 13);
                    DeviceTransfer.Upload(dPacket.View, packet);
                    var head = Vp8FrameTagParser.Parse(packet);
                    int w = dec.Format.Width, h = dec.Format.Height;
                    if (head.IsKeyFrame) { w = head.Width!.Value; h = head.Height!.Value; }
                    long bytes = new Vp8PictureFormat(w, h).PlanarBytes;
                    using var dst = acc.Allocate1D<byte>(bytes + 9);
                    DeviceTransfer.Upload(dst.View, Poison((int)dst.Length));
                    var format = await dec.DecodePacketAsync(dPacket.View, packet.Length, dst.View);
                    if (format == null) { hidden++; continue; }
                    var planes = await DeviceTransfer.DownloadAsync(dst.View, format.Value.PlanarBytes);
                    if (shown < v.FrameMd5.Length && Md5Hex(planes) != v.FrameMd5[shown])
                        failures.Add($"{v.Name} output frame {shown + 1}: MD5 differs from libvpx's");
                    foreach (var b in await dst.View.SubView(format.Value.PlanarBytes, 9).CopyToHostAsync())
                        if (b != 0xAB) { failures.Add($"{v.Name} output frame {shown + 1}: wrote past the picture"); break; }
                    shown++;
                }
                outputs += shown;
                if (shown != v.FrameMd5.Length) failures.Add($"{v.Name}: {shown} output frames, libvpx {v.FrameMd5.Length}");
            }
            True(outputs > 60, $"only {outputs} output frames were checked");
            Equal(1, hidden, "hidden frames (vp80-00-comprehensive-018 has one) return null");
            True(failures.Count == 0, $"{failures.Count} mismatches:\n" + string.Join("\n", failures.Take(40)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A stream whose first packet is an inter frame is rejected with <see cref="Vp8DecodeError.NoKeyFrame"/>.</summary>
    [TestMethod(Category = "NotOnWebGL")]
    public async Task Vp8DecoderGpu_InterFrameFirst_IsRejected()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var v = Vp8Vectors().First(x => x.Name == "vp80-02-inter-1402.ivf");
            var packets = Vp8Packets.ReadFile(v.File).ToList();
            using var dec = new Vp8DecoderGpu(acc);
            Vp8DecodeException? caught = null;
            try { await dec.DecodePacketAsync(packets[1]); }
            catch (Vp8DecodeException ex) { caught = ex; }
            NotNull(caught, "an inter frame before any key frame must throw");
            Equal(Vp8DecodeError.NoKeyFrame, caught!.Error, "error code");
            // The decoder still works from the key frame on.
            var first = await dec.DecodePacketAsync(packets[0]);
            NotNull(first, "key frame decodes after the error");
            Equal(v.FrameMd5[0], Md5Hex(first!.Planes), "key frame MD5");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The TypedArray overload (browser): every output frame of two vectors equals libvpx's.</summary>
    [TestMethod(Timeout = 1800000, Category = "BrowserOnly,NotOnWebGL")]
    public async Task Vp8DecoderGpu_TypedArrayOverload_MatchesLibvpx()
    {
        if (!OperatingSystem.IsBrowser())
            throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            await RunVp8TypedArrayAsync(acc);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunVp8TypedArrayAsync(Accelerator acc)
    {
        foreach (var v in Vp8Vectors().Where(v => v.Name is "vp80-00-comprehensive-007.ivf" or "vp80-03-segmentation-1437.ivf"))
        {
            using var dec = new Vp8DecoderGpu(acc);
            int shown = 0;
            foreach (byte[] packet in Vp8Packets.ReadFile(v.File))
            {
                using var js = new Uint8Array(packet.Length);
                js.Set(packet);
                using var frame = await dec.DecodePacketAsync(js);
                if (frame == null) continue;
                Equal(v.FrameMd5[shown], Md5Hex(frame.Planes.ReadBytes()), $"{v.Name} output frame {shown + 1}");   // the TEST's terminal compare
                shown++;
            }
            Equal(v.FrameMd5.Length, shown, $"{v.Name} output frames");
        }
    }
}
