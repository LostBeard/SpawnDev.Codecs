// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP8 stream decoder on the accelerator: key frames AND inter frames (RFC 6386; bit-exact with libvpx's decoder). Every
// libvpx feature of the format: inter prediction from the last, golden and alt-ref frames with their sign biases, the
// near / nearest motion vector search, NEW / NEAREST / NEAR / ZERO / SPLIT (16x8, 8x16, 8x8, 4x4) motion vectors, six-tap
// and bilinear sub-pixel filters and full-pixel chroma (versions 0..3), intra macroblocks in inter frames, golden / alt-ref
// refresh and copy (with the sign-bias flags), hidden frames (show_frame = 0), refresh_entropy_probs and refresh_last,
// inherited coefficient / mode / motion vector probabilities, persistent segment maps and loop-filter deltas, and the
// loop filter's reference / mode deltas and inter-frame thresholds. WebM files with a VP8 alpha stream decode the alpha
// too.
//
// Host = coordinator: it reads the 3- or 10-byte uncompressed frame tag (metadata), picks the frame buffer to decode into,
// dispatches Vp8FullKernels' pipeline, reads back the 128-int meta block once per frame (errors and the reference update
// flags), and moves the last / golden / alt-ref indices exactly like libvpx's swap_frame_buffers. Pictures stay on the
// accelerator until the caller takes them (one readback per output frame for the managed overload, none for ArrayView).
// Reference frames are macroblock-aligned (libvpx's internal buffers are always multiples of 16); output is cropped.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>Size of a decoded VP8 picture (always 4:2:0).</summary>
public readonly record struct Vp8PictureFormat(int Width, int Height)
{
    /// <summary>Chroma plane width.</summary>
    public int ChromaWidth => (Width + 1) >> 1;
    /// <summary>Chroma plane height.</summary>
    public int ChromaHeight => (Height + 1) >> 1;
    /// <summary>Bytes of the tight planar picture: Y (Width x Height), then U, then V (ChromaWidth x ChromaHeight each).</summary>
    public long PlanarBytes => (long)Width * Height + 2L * ChromaWidth * ChromaHeight;
    /// <summary>
    /// The key frame's clamping type: set, no value of the pictures needs clamping to 0 .. 255. ffmpeg shows such pictures as full range, all others as studio range (RFC 6386
    /// itself gives VP8 no range); the colours are BT.601 in both.
    /// </summary>
    public bool FullRange { get; init; }
}

/// <summary>
/// A decoded VP8 picture: tight planar I420 in <see cref="Planes"/>; <see cref="Alpha"/> = Width x Height alpha bytes when the
/// file carries a WebM alpha stream, else null.
/// </summary>
public sealed record Vp8VideoFrame(Vp8PictureFormat Format, byte[] Planes, byte[]? Alpha = null);

/// <summary>A decoded VP8 picture as a JS <see cref="Uint8Array"/> (browser). The caller disposes it.</summary>
[SupportedOSPlatform("browser")]
public sealed class Vp8VideoFrameJS : IDisposable
{
    /// <summary>Size.</summary>
    public Vp8PictureFormat Format { get; }
    /// <summary>Y, then U, then V (<see cref="Vp8PictureFormat.PlanarBytes"/> bytes).</summary>
    public Uint8Array Planes { get; }

    internal Vp8VideoFrameJS(Vp8PictureFormat format, Uint8Array planes) { Format = format; Planes = planes; }

    /// <inheritdoc/>
    public void Dispose() => Planes.Dispose();
}

/// <summary>Demux of VP8 packets from IVF, WebM / Matroska and MP4 files.</summary>
public static class Vp8Packets
{
    /// <summary>The frames of an IVF (FourCC VP80), WebM / Matroska (first V_VP8 track) or MP4 (first vp08 track) file, with each frame's WebM alpha packet or null.</summary>
    public static IEnumerable<(byte[] Packet, byte[]? Alpha)> ReadFileWithAlpha(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        if (file.Length >= 4 && file[0] == (byte)'D' && file[1] == (byte)'K' && file[2] == (byte)'I' && file[3] == (byte)'F')
        {
            var header = IvfReader.ParseHeader(file);
            // libvpx's own VP8 vectors vp80-03-segmentation-01..04 say "I420": the FourCC is a label, the caller chose VP8
            // (as libvpx's test harness does). Only a FourCC of another video codec is refused.
            if (header.FourCc is "VP90" or "AV01" or "H264" or "H265" or "HEVC")
                throw new InvalidDataException($"IVF FourCC {header.FourCc} is not VP8.");
            foreach (var f in IvfReader.EnumerateFrames(file)) yield return (f.Data.ToArray(), null);
            yield break;
        }
        if (file.Length >= 8 && file[4] == (byte)'f' && file[5] == (byte)'t' && file[6] == (byte)'y' && file[7] == (byte)'p')
        {
            var video = Mp4Demuxer.Read(file).FirstOrDefault(t => t.SampleEntry == "vp08") ?? throw new InvalidDataException("MP4: no vp08 track.");
            foreach (var sample in video.Samples) yield return (sample.Data, null);
            yield break;
        }
        var mkv = new MatroskaContainer(new MemoryStream(file, writable: false));
        var track = mkv.Tracks.FirstOrDefault(t => t.CodecId == "V_VP8")
            ?? throw new InvalidDataException("No V_VP8 track in the file.");
        foreach (var f in mkv.Frames)
            if (f.TrackNumber == track.TrackNumber) yield return (f.Data, f.BlockAdditional);
    }

    /// <summary>The frames of an IVF, WebM / Matroska or MP4 file.</summary>
    public static IEnumerable<byte[]> ReadFile(byte[] file) => ReadFileWithAlpha(file).Select(p => p.Packet);
}

/// <summary>VP8 decoder whose whole pipeline runs on an ILGPU accelerator: key and inter frames, bit-exact with libvpx.</summary>
/// <remarks>Not thread-safe: one in-flight decode per instance.</remarks>
public sealed class Vp8DecoderGpu : IDisposable
{
    private const int Slots = 4;   // the frame being decoded + last + golden + alt-ref

    /// <summary>One VP8 stream: its inherited state, frame buffers and reference indices.</summary>
    private sealed class Stream : IDisposable
    {
        public readonly Vp8FullStreamState State;
        public MemoryBuffer1D<byte, Stride1D.Dense>? Pool;
        public int Width, Height, MbCols, MbRows;
        public int Last = -1, Golden = -1, Alt = -1;
        public bool HaveKeyFrame, FullRange;
        /// <summary>A packet did not decode, and no key frame came since.</summary>
        public bool Damaged;

        public Stream(Accelerator a) { State = new Vp8FullStreamState(a); }

        public long YSize => Vp8FrameLayout.LumaSize(MbCols, MbRows);
        public long CSize => Vp8FrameLayout.ChromaSize(MbCols, MbRows);
        public long UOffset => Vp8FrameLayout.UOffset(MbCols, MbRows);
        public long VOffset => Vp8FrameLayout.VOffset(MbCols, MbRows);
        public long FrameBytes => Vp8FrameLayout.FrameBytes(MbCols, MbRows);
        public long Base(int slot) => slot * FrameBytes;
        public Vp8PictureFormat Format => new(Width, Height) { FullRange = FullRange };

        public void Dispose() { State.Dispose(); Pool?.Dispose(); }
    }

    private readonly Accelerator _acc;
    private readonly Vp8FullKernels _kernels;
    private readonly Stream _main;
    private Stream? _alpha;
    private readonly StageBuffer<byte> _stageIn;
    private readonly StageBuffer<byte> _out;   // DecodePacketOnDeviceAsync's picture

    /// <summary>How large a frame may be (<see cref="DecodeLimits.MaxPixels"/>). A larger one is refused with a <see cref="DecodeLimitException"/> before memory is taken for it.</summary>
    public DecodeLimits Limits { get; set; } = DecodeLimits.Default;

    /// <summary>A decoder on <paramref name="accelerator"/>. Compiles no kernels: they load (awaited) with the first packet.</summary>
    public Vp8DecoderGpu(Accelerator accelerator)
    {
        _acc = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
        _kernels = new Vp8FullKernels(_acc);
        _main = new Stream(_acc);
        _stageIn = new StageBuffer<byte>(_acc);
        _out = new StageBuffer<byte>(_acc);
    }

    /// <summary>
    /// Compile and load every kernel a decode uses, so the first packet does not wait for them (started together, yielding to
    /// the browser's event loop before each compile).
    /// </summary>
    public async Task WarmUpAsync()
    {
        using var kernelLoads = KernelLoadBatch.Scope(_acc);
        await _kernels.EnsureKernelsAsync();
    }

    /// <summary>The size of the current stream (zero before the first key frame).</summary>
    public Vp8PictureFormat Format => _main.Format;

    // ------------------------------------------------------------------
    // Core: one packet that is on the accelerator
    // ------------------------------------------------------------------

    /// <summary>Decode the packet at <paramref name="packet"/>; returns the slot to show, or -1 for a hidden frame.</summary>
    private async Task<int> DecodeCoreAsync(Stream s, ArrayView1D<byte, Stride1D.Dense> packet, int length, byte[] head)
    {
        if (length > packet.Length) throw new ArgumentOutOfRangeException(nameof(length));
        try { return await DecodeFrameAsync(s, packet, length, head); }
        catch
        {
            s.Damaged = true;
            throw;
        }
    }

    /// <summary>A packet that is too short to be one: the frame it stood for is missing from here on.</summary>
    private static Vp8DecodeException TooShort(Stream s)
    {
        s.Damaged = true;
        return Vp8DecodeException.From(Vp8DecodeError.TooShort);
    }

    private async Task<int> DecodeFrameAsync(Stream s, ArrayView1D<byte, Stride1D.Dense> packet, int length, byte[] head)
    {
        if (length < 3) throw Vp8DecodeException.From(Vp8DecodeError.TooShort);
        bool key = (head[0] & 1) == 0;
        int version = (head[0] >> 1) & 7;
        bool show = ((head[0] >> 4) & 1) != 0;
        int p0 = (head[0] | (head[1] << 8) | (head[2] << 16)) >> 5;
        int headerBytes = key ? 10 : 3;
        if (key)
        {
            if (length < 10) throw Vp8DecodeException.From(Vp8DecodeError.TooShort);
            if (head[3] != 0x9D || head[4] != 0x01 || head[5] != 0x2A) throw Vp8DecodeException.From(Vp8DecodeError.BadStartCode);
            int w = (head[6] | (head[7] << 8)) & 0x3FFF;
            int h = (head[8] | (head[9] << 8)) & 0x3FFF;
            if (w == 0 || h == 0) throw Vp8DecodeException.From(Vp8DecodeError.ZeroSize);
            Limits.CheckPixels("VP8 frame", w, h);
            if (w != s.Width || h != s.Height || s.Pool == null)
            {
                // A new size: new buffers, no references (libvpx vp8_alloc_frame_buffers).
                s.Width = w; s.Height = h;
                s.MbCols = (w + 15) / 16; s.MbRows = (h + 15) / 16;
                s.Pool?.Dispose();
                s.Pool = _acc.Allocate1D<byte>(Slots * s.FrameBytes);
                s.Last = s.Golden = s.Alt = -1;
            }
        }
        else if (!s.HaveKeyFrame)
        {
            throw Vp8DecodeException.From(Vp8DecodeError.NoKeyFrame);
        }
        else if (s.Damaged) throw Vp8DecodeException.From(Vp8DecodeError.AfterDamage);
        if ((long)headerBytes + p0 > length) throw Vp8DecodeException.From(Vp8DecodeError.FirstPartitionExceedsFrame);

        int slot = 0;
        while (slot == s.Last || slot == s.Golden || slot == s.Alt) slot++;
        long b = s.Base(slot);
        var pool = s.Pool!.View;
        var job = new Vp8FullFrameJob(packet, length, key, version, p0, s.Width, s.Height);
        int[] meta = await _kernels.DecodeFrameAsync(s.State, job,
            pool.SubView(b, s.YSize), pool.SubView(b + s.UOffset, s.CSize), pool.SubView(b + s.VOffset, s.CSize),
            pool, checked((int)b), Base(s, s.Last), Base(s, s.Golden), Base(s, s.Alt));
        if (meta[Vp8FullMeta.Error] != 0) throw Vp8DecodeException.From((Vp8DecodeError)meta[Vp8FullMeta.Error]);
        if (key)
        {
            s.HaveKeyFrame = true;
            s.Damaged = false;
            s.FullRange = meta[Vp8FullMeta.ClampingType] != 0;
        }

        // libvpx swap_frame_buffers: alt-ref copy, then golden copy (a copy from "alt" sees the updated alt), then refreshes.
        int copyAlt = meta[Vp8FullMeta.CopyToAlt];
        if (copyAlt == 1) s.Alt = s.Last;
        else if (copyAlt == 2) s.Alt = s.Golden;
        int copyGolden = meta[Vp8FullMeta.CopyToGolden];
        if (copyGolden == 1) s.Golden = s.Last;
        else if (copyGolden == 2) s.Golden = s.Alt;
        if (meta[Vp8FullMeta.RefreshGolden] != 0) s.Golden = slot;
        if (meta[Vp8FullMeta.RefreshAlt] != 0) s.Alt = slot;
        if (meta[Vp8FullMeta.RefreshLast] != 0) s.Last = slot;
        return show ? slot : -1;
    }

    private static int Base(Stream s, int slot) => slot < 0 ? 0 : checked((int)s.Base(slot));

    /// <summary>Write slot <paramref name="slot"/> cropped as tight planar I420 into <paramref name="dst"/>.</summary>
    private void Pack(Stream s, int slot, ArrayView<byte> dst)
    {
        var f = s.Format;
        long b = s.Base(slot);
        int yStride = s.MbCols * 16, cStride = s.MbCols * 8;
        var pool = s.Pool!.View;
        long ySize = (long)f.Width * f.Height, cSize = (long)f.ChromaWidth * f.ChromaHeight;
        _kernels.Crop.Run(pool, b, yStride, dst, 0, f.Width, f.Height);
        _kernels.Crop.Run(pool, b + s.UOffset, cStride, dst, ySize, f.ChromaWidth, f.ChromaHeight);
        _kernels.Crop.Run(pool, b + s.VOffset, cStride, dst, ySize + cSize, f.ChromaWidth, f.ChromaHeight);
    }

    private int StageManaged(ReadOnlyMemory<byte> packet)
    {
        _stageIn.Ensure(Math.Max(packet.Length, 1));
        DeviceTransfer.Upload(_stageIn.View, packet.Span);
        return packet.Length;
    }

    private static byte[] Head(ReadOnlySpan<byte> packet)
    {
        var head = new byte[10];
        packet.Slice(0, Math.Min(10, packet.Length)).CopyTo(head);
        return head;
    }

    // ------------------------------------------------------------------
    // ArrayView1D overload: the implementation
    // ------------------------------------------------------------------

    /// <summary>
    /// Decode one packet that is already on the accelerator and write its picture (tight planar I420, see
    /// <see cref="Vp8PictureFormat.PlanarBytes"/>) into <paramref name="dst"/>. Only the frame tag (10 bytes) and the meta block
    /// cross to the host. Returns the picture's format, or null for a hidden frame (show_frame = 0), which only updates the
    /// references.
    /// </summary>
    /// <exception cref="Vp8DecodeException">The packet is truncated or corrupt, or the stream did not start with a key frame. Behind a packet that threw, inter frames throw too until the next key frame.</exception>
    public async Task<Vp8PictureFormat?> DecodePacketAsync(
        ArrayView1D<byte, Stride1D.Dense> packet, int length, ArrayView1D<byte, Stride1D.Dense> dst)
    {
        if (length < 3) throw TooShort(_main);
        var head = Head(await DeviceTransfer.DownloadAsync(packet, Math.Min(10, length)));
        int slot = await DecodeCoreAsync(_main, packet, length, head);
        if (slot < 0) return null;
        var f = _main.Format;
        if (dst.Length < f.PlanarBytes) throw new ArgumentException($"dst holds {dst.Length} bytes, the picture needs {f.PlanarBytes}.", nameof(dst));
        Pack(_main, slot, dst);
        return f;
    }

    /// <summary>
    /// Decode one packet; its picture (tight planar I420) stays on the accelerator in a buffer of the decoder's, which the next packet overwrites. Null for a hidden frame.
    /// </summary>
    internal async Task<(Vp8PictureFormat Format, ArrayView1D<byte, Stride1D.Dense> Planes)?> DecodePacketOnDeviceAsync(ReadOnlyMemory<byte> packet)
    {
        int length = StageManaged(packet);
        int slot = await DecodeCoreAsync(_main, _stageIn.View, length, Head(packet.Span));
        if (slot < 0) return null;
        var planes = _out.Ensure(_main.Format.PlanarBytes);
        Pack(_main, slot, planes);
        return (_main.Format, planes);
    }

    // ------------------------------------------------------------------
    // Managed overloads
    // ------------------------------------------------------------------

    /// <summary>Decode one packet (an IVF frame or WebM block). Returns its picture, or null for a hidden frame.</summary>
    /// <exception cref="Vp8DecodeException">The packet is truncated or corrupt, or the stream did not start with a key frame. Behind a packet that threw, inter frames throw too until the next key frame.</exception>
    public async Task<Vp8VideoFrame?> DecodePacketAsync(ReadOnlyMemory<byte> packet)
    {
        if (packet.Length < 3) throw TooShort(_main);
        int length = StageManaged(packet);
        int slot = await DecodeCoreAsync(_main, _stageIn.View, length, Head(packet.Span));
        if (slot < 0) return null;
        return new Vp8VideoFrame(_main.Format, await DownloadAsync(_main, slot));
    }

    private async Task<byte[]> DownloadAsync(Stream s, int slot)
    {
        var f = s.Format;
        using var dst = _acc.Allocate1D<byte>(f.PlanarBytes);
        Pack(s, slot, dst.View);
        return await DeviceTransfer.DownloadAsync(dst.View, f.PlanarBytes);
    }

    /// <summary>
    /// Decode one packet of a WebM alpha stream (a second VP8 stream whose luma is the alpha plane); returns the alpha plane
    /// (Width x Height) or null for a hidden frame.
    /// </summary>
    public async Task<byte[]?> DecodeAlphaPacketAsync(ReadOnlyMemory<byte> alphaPacket)
    {
        _alpha ??= new Stream(_acc);
        if (alphaPacket.Length < 3) throw TooShort(_alpha);
        int length = StageManaged(alphaPacket);
        int slot = await DecodeCoreAsync(_alpha, _stageIn.View, length, Head(alphaPacket.Span));
        if (slot < 0) return null;
        var planes = await DownloadAsync(_alpha, slot);
        return planes.AsSpan(0, _alpha.Width * _alpha.Height).ToArray();
    }

    /// <summary>Decode the packets of an IVF (VP80), WebM / Matroska (first V_VP8 track) or MP4 (first vp08 track) file; one picture per shown frame.</summary>
    /// <remarks>WebM alpha (BlockAdditional, AlphaMode 1) is decoded too: <see cref="Vp8VideoFrame.Alpha"/>.</remarks>
    public async IAsyncEnumerable<Vp8VideoFrame> DecodeFileAsync(byte[] file)
    {
        foreach (var (packet, alpha) in Vp8Packets.ReadFileWithAlpha(file))
        {
            var frame = await DecodePacketAsync(packet);
            byte[]? alphaPlane = null;
            if (alpha != null) alphaPlane = await DecodeAlphaPacketAsync(alpha);
            if (frame != null) yield return alphaPlane == null ? frame : frame with { Alpha = alphaPlane };
        }
    }

    // ------------------------------------------------------------------
    // TypedArray overload (browser: bulk bytes stay in JS)
    // ------------------------------------------------------------------

    /// <summary>
    /// Decode one packet held in a JS typed array (browser accelerators only). The packet goes to the GPU with
    /// <c>CopyFromJS</c> (only its 10-byte frame tag is read back) and the picture comes back as a JS <see cref="Uint8Array"/>;
    /// neither enters the .NET heap. The caller disposes the result. Returns null for a hidden frame.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Vp8VideoFrameJS?> DecodePacketAsync(TypedArray packet)
    {
        ArgumentNullException.ThrowIfNull(packet);
        long length = packet.ByteLength;
        if (length < 3) throw TooShort(_main);
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, packet);
        var head = Head(await DeviceTransfer.DownloadAsync(_stageIn.View, Math.Min(10, length)));
        int slot = await DecodeCoreAsync(_main, _stageIn.View, checked((int)length), head);
        if (slot < 0) return null;
        var f = _main.Format;
        using var dst = _acc.Allocate1D<byte>(f.PlanarBytes);
        Pack(_main, slot, dst.View);
        return new Vp8VideoFrameJS(f, await DeviceTransfer.DownloadUint8ArrayAsync(dst.View, f.PlanarBytes));
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _main.Dispose();
        _alpha?.Dispose();
        _kernels.Dispose();
        _stageIn.Dispose();
        _out.Dispose();
    }
}
