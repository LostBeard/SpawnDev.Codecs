// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 decoder on the accelerator (every libvpx feature: inter frames, compound and scaled references, tiles,
// segmentation, lossless, hidden / show-existing frames, superframes). Profile 0 (8-bit 4:2:0): every frame of libvpx's
// 303 profile-0 conformance vectors decodes to libvpx v1.17.0's output bit for bit. Profiles 1..3 (4:2:2 / 4:4:0 /
// 4:4:4, 10 and 12-bit: the sample format is a kernel type argument, IVp9Bits) are checked against libvpx's 11 vectors
// of those profiles (Plans/PLAN-VP9-Decoder-Full.md, CodecsTestBase.Vp9DecoderVectorTests.cs).
//
// Host = coordinator: container packets, frame headers, superframe index and tile sizes (metadata) on the host; the
// compressed header, tile parse, reconstruction, loop filter and backward adaptation are kernels; pictures stay on the
// accelerator until the caller takes them (one readback per output frame for the managed overload, none for ArrayView).
// One output frame per packet, as libvpx: the packet's last shown frame (a show_existing_frame shows a reference).

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Video.Vp9.Decoder;

/// <summary>
/// A decoded VP9 picture as JS <see cref="Uint8Array"/>s (browser): tight planar Y, U, V in <see cref="Planes"/> (16-bit
/// little-endian samples above 8 bits, <see cref="Vp9PictureFormat.BitDepth"/>), and the
/// WebM alpha plane (Width x Height) in <see cref="Alpha"/> when there is one. The caller disposes it; the pictures never
/// entered the .NET heap.
/// </summary>
[SupportedOSPlatform("browser")]
public sealed class Vp9VideoFrameJS : IDisposable
{
    /// <summary>Size and chroma layout.</summary>
    public Vp9PictureFormat Format { get; }
    /// <summary>Y, then U, then V (<see cref="Vp9PictureFormat.PlanarBytes"/> bytes).</summary>
    public Uint8Array Planes { get; }
    /// <summary>The alpha plane, or null.</summary>
    public Uint8Array? Alpha { get; }

    internal Vp9VideoFrameJS(Vp9PictureFormat format, Uint8Array planes, Uint8Array? alpha = null)
    {
        Format = format; Planes = planes; Alpha = alpha;
    }

    /// <summary>Dispose the arrays.</summary>
    public void Dispose()
    {
        Planes.Dispose();
        Alpha?.Dispose();
    }
}

/// <summary>Size and chroma layout of a decoded VP9 picture.</summary>
/// <param name="Width">Luma width (crop size).</param>
/// <param name="Height">Luma height.</param>
/// <param name="SubsamplingX">1 for 4:2:0 / 4:2:2.</param>
/// <param name="SubsamplingY">1 for 4:2:0.</param>
/// <param name="BitDepth">8 (profiles 0 and 1), 10 or 12 (profiles 2 and 3: 16-bit little-endian samples).</param>
/// <param name="ColorSpace">What the samples are, by the stream's headers. <see cref="Vp9ColorSpace.Srgb"/>: the planes are G, B and R.</param>
/// <param name="FullRange">color_range: full-range samples (0..255) rather than studio range (16..235).</param>
public readonly record struct Vp9PictureFormat(int Width, int Height, int SubsamplingX, int SubsamplingY, int BitDepth = 8,
    Vp9ColorSpace ColorSpace = Vp9ColorSpace.Unknown, bool FullRange = false)
{
    /// <summary><see cref="ColorSpace"/> as matrix_coefficients (ISO 23091-4 / H.273: 0 G, B, R; 1 BT.709; 2 unspecified; 6 BT.601; 7 SMPTE 240M; 9 BT.2020).</summary>
    public int MatrixCoefficients => ColorSpace switch
    {
        Vp9ColorSpace.Srgb => 0,
        Vp9ColorSpace.Bt709 => 1,
        Vp9ColorSpace.Bt601 or Vp9ColorSpace.Smpte170 => 6,
        Vp9ColorSpace.Smpte240 => 7,
        Vp9ColorSpace.Bt2020 => 9,
        _ => 2,
    };
    /// <summary>Bytes per sample: 1 at 8 bits, 2 at 10 and 12 bits (little endian).</summary>
    public int BytesPerSample => BitDepth > 8 ? 2 : 1;
    /// <summary>Chroma plane width ((Width + SubsamplingX) &gt;&gt; SubsamplingX).</summary>
    public int ChromaWidth => (Width + SubsamplingX) >> SubsamplingX;
    /// <summary>Chroma plane height.</summary>
    public int ChromaHeight => (Height + SubsamplingY) >> SubsamplingY;
    /// <summary>Bytes of the tight planar picture: Y (Width x Height), then U, then V (ChromaWidth x ChromaHeight each).</summary>
    public long PlanarBytes => ((long)Width * Height + 2L * ChromaWidth * ChromaHeight) * BytesPerSample;
}

/// <summary>
/// A decoded VP9 picture: tight planar Y, U, V (I420 for 8-bit 4:2:0; 16-bit little-endian samples at 10 and 12 bits,
/// <see cref="Vp9PictureFormat.BitDepth"/>) in <see cref="Planes"/>; <see cref="Alpha"/> =
/// Width x Height alpha bytes when the file carries a WebM alpha stream, else null.
/// </summary>
public sealed record Vp9VideoFrame(Vp9PictureFormat Format, byte[] Planes, byte[]? Alpha = null);

/// <summary>VP9 decoder whose whole pipeline runs on an ILGPU accelerator.</summary>
public sealed class Vp9DecoderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Vp9DecodePipeline _pipe;
    /// <summary>Tests: the pipeline (its symbol counts and frame contexts, compared with the encoder's).</summary>
    internal Vp9DecodePipeline Pipeline => _pipe;
    private Vp9DecodePipeline? _alphaPipe;   // the WebM alpha stream (a second VP9 stream)
    private MemoryBuffer1D<byte, Stride1D.Dense>? _packet;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _out;   // DecodePacketOnDeviceAsync's picture
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int, long, long, long, int>? _pack;   // loaded by the first decode

    /// <summary>How large a frame may be (<see cref="DecodeLimits.MaxPixels"/>). A larger one is refused with a <see cref="DecodeLimitException"/> before memory is taken for it.</summary>
    public DecodeLimits Limits
    {
        get => _limits;
        set
        {
            _limits = _pipe.Limits = value;
            if (_alphaPipe != null) _alphaPipe.Limits = value;
        }
    }
    private DecodeLimits _limits = DecodeLimits.Default;

    /// <summary>A decoder on <paramref name="accelerator"/>. Compiles no kernels: they load (awaited) with the first packet.</summary>
    public Vp9DecoderGpu(Accelerator accelerator)
    {
        _acc = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
        _pipe = new Vp9DecodePipeline(_acc);
    }

    /// <summary>
    /// Compile and load every kernel a decode uses, so the first packet does not wait for them. On browser backends the first
    /// compile of the shaders can take tens of seconds; call this early. The loads start together (a browser builds their
    /// pipelines side by side) and yield to the browser's event loop before each compile (WebGPU builds the pipelines
    /// asynchronously), so the page keeps painting and answering input meanwhile.
    /// </summary>
    public async Task WarmUpAsync()
    {
        using var kernelLoads = KernelLoadBatch.Scope(_acc);   // one release for the whole warm-up
        await _pipe.EnsureKernelsAsync();
        await EnsurePackAsync();
    }

    private async Task EnsurePackAsync()
        => _pack ??= await KernelLoadBatch.RunAsync(_acc, () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int, long, long, long, int>(
            Vp9OutputKernels.PackPlanesKernel));

    /// <summary>Decode the packets of a WebM / Matroska (first V_VP9 track), MP4 (first vp09 track) or IVF file; one picture per shown packet.</summary>
    /// <remarks>WebM alpha (BlockAdditional, AlphaMode 1) is decoded too: <see cref="Vp9VideoFrame.Alpha"/>.</remarks>
    public async IAsyncEnumerable<Vp9VideoFrame> DecodeFileAsync(byte[] file)
    {
        foreach (var (packet, alpha) in Vp9Packets.ReadFileWithAlpha(file))
        {
            var frame = await DecodePacketAsync(packet);
            byte[]? alphaPlane = null;
            if (alpha != null) alphaPlane = await DecodeAlphaPacketAsync(alpha);
            if (frame != null) yield return alphaPlane == null ? frame : frame with { Alpha = alphaPlane };
        }
    }

    /// <summary>Decode one packet of the WebM alpha stream; returns its picture's luma (the alpha plane) or null.</summary>
    public async Task<byte[]?> DecodeAlphaPacketAsync(ReadOnlyMemory<byte> alphaPacket)
    {
        _alphaPipe ??= new Vp9DecodePipeline(_acc) { Limits = _limits };
        int show = await DecodeCheckedAsync(_alphaPipe, alphaPacket);
        if (show < 0) return null;
        var l = _alphaPipe.Frames.Layout(show);
        long size = (long)l.Width * l.Height;
        using var dst = _acc.Allocate1D<byte>(Format(_alphaPipe, show).PlanarBytes);
        Pack(_alphaPipe, show, dst.View);
        var damage = _alphaPipe.ReadDamageAsync();
        byte[] plane = await DeviceTransfer.DownloadAsync(dst.View, size);   // the luma plane comes first
        _alphaPipe.ThrowIf(await damage);
        return plane;
    }

    /// <summary>Decode one packet (a WebM block or IVF frame; superframes included). Returns its picture, or null when the
    /// packet shows nothing (hidden frames only).</summary>
    /// <exception cref="InvalidDataException">The packet is damaged. Behind a packet that threw, inter frames throw too until the next key frame or intra-only frame.</exception>
    public async Task<Vp9VideoFrame?> DecodePacketAsync(ReadOnlyMemory<byte> packet)
    {
        int show = await DecodeCheckedAsync(_pipe, packet);
        if (show < 0) return null;
        var format = Format(_pipe, show);
        using var dst = _acc.Allocate1D<byte>(format.PlanarBytes);
        Pack(_pipe, show, dst.View);
        var damage = _pipe.ReadDamageAsync();   // asked for with the picture: one wait for both
        byte[] planes = await DeviceTransfer.DownloadAsync(dst.View, format.PlanarBytes);
        _pipe.ThrowIf(await damage);
        return new Vp9VideoFrame(format, planes);
    }

    /// <summary>
    /// Decode one packet and write its picture (tight planar Y, U, V; see <see cref="Vp9PictureFormat.PlanarBytes"/>) into
    /// <paramref name="dst"/> on the accelerator. Returns the picture's format, or null when the packet shows nothing.
    /// </summary>
    /// <exception cref="InvalidDataException">The packet is damaged, or its data end early (<paramref name="dst"/> may be written then). Behind a packet that threw, inter frames throw too until the next key frame or intra-only frame.</exception>
    public async Task<Vp9PictureFormat?> DecodePacketAsync(ReadOnlyMemory<byte> packet, ArrayView1D<byte, Stride1D.Dense> dst)
    {
        int show = ChecksEveryFrame ? await DecodeCheckedAsync(_pipe, packet) : await DecodePacketCoreAsync(_pipe, packet);
        if (show < 0) return null;
        var format = Format(_pipe, show);
        if (dst.Length < format.PlanarBytes) throw new ArgumentException($"dst holds {dst.Length} bytes, the picture needs {format.PlanarBytes}.", nameof(dst));
        Pack(_pipe, show, dst);
        if (ChecksEveryFrame) _pipe.ThrowIf(await _pipe.ReadDamageAsync());
        return format;
    }

    /// <summary>Measurements only: whether a picture that stays on the accelerator is given only when the accelerator has said that its data were whole (a readback of one int a frame).</summary>
    internal bool ChecksEveryFrame { get; set; } = true;

    /// <summary>For <see cref="DecodePacketOnDeviceAsync"/>, which does not look: throws when the data of any frame since the last look ended early or were not valid. Once behind the last packet of a file.</summary>
    internal async Task ThrowIfDamagedAsync() => _pipe.ThrowIf(await _pipe.ReadDamageAsync());

    /// <summary>
    /// Decode one packet; its picture (tight planar Y, U, V) stays on the accelerator in a buffer of the decoder's, as large as it has to be, which the next packet overwrites.
    /// Null when the packet shows nothing. Nothing says here that a frame's data ended early: <see cref="ThrowIfDamagedAsync"/> does.
    /// </summary>
    internal async Task<(Vp9PictureFormat Format, ArrayView1D<byte, Stride1D.Dense> Planes)?> DecodePacketOnDeviceAsync(ReadOnlyMemory<byte> packet)
    {
        int show = await DecodePacketCoreAsync(_pipe, packet);
        if (show < 0) return null;
        var format = Format(_pipe, show);
        if (_out == null || _out.Length < format.PlanarBytes)
        {
            if (_out != null) await _acc.SynchronizeAsync();   // nothing queued may still read the smaller one
            _out?.Dispose();
            _out = _acc.Allocate1D<byte>(format.PlanarBytes);
        }
        Pack(_pipe, show, _out.View);
        return (format, _out.View);
    }

    /// <summary>
    /// Decode one packet held in a JS typed array (browser accelerators only). The compressed packet is read into .NET
    /// for the host's metadata parse (frame headers, superframe index, tile sizes); the decoded picture comes back as a
    /// JS <see cref="Uint8Array"/> and never enters the .NET heap. The caller disposes the result. Returns null when the
    /// packet shows nothing.
    /// </summary>
    /// <exception cref="NotSupportedException">The accelerator is not a browser accelerator.</exception>
    [SupportedOSPlatform("browser")]
    public async Task<Vp9VideoFrameJS?> DecodePacketAsync(TypedArray packet)
    {
        ArgumentNullException.ThrowIfNull(packet);
        int show = await DecodeCheckedAsync(_pipe, packet.ReadBytes());
        if (show < 0) return null;
        var format = Format(_pipe, show);
        using var dst = _acc.Allocate1D<byte>(format.PlanarBytes);
        Pack(_pipe, show, dst.View);
        var damage = _pipe.ReadDamageAsync();
        var planes = await DeviceTransfer.DownloadUint8ArrayAsync(dst.View, format.PlanarBytes);
        try { _pipe.ThrowIf(await damage); }
        catch
        {
            planes.Dispose();
            throw;
        }
        return new Vp9VideoFrameJS(format, planes);
    }

    /// <summary>
    /// Decode one packet of the WebM alpha stream held in a JS typed array (browser accelerators only); returns its
    /// picture's luma (the alpha plane, Width x Height) as a JS <see cref="Uint8Array"/>, or null. The caller disposes it.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array?> DecodeAlphaPacketAsync(TypedArray alphaPacket)
    {
        ArgumentNullException.ThrowIfNull(alphaPacket);
        _alphaPipe ??= new Vp9DecodePipeline(_acc) { Limits = _limits };
        int show = await DecodeCheckedAsync(_alphaPipe, alphaPacket.ReadBytes());
        if (show < 0) return null;
        var l = _alphaPipe.Frames.Layout(show);
        using var dst = _acc.Allocate1D<byte>(Format(_alphaPipe, show).PlanarBytes);
        Pack(_alphaPipe, show, dst.View);
        var damage = _alphaPipe.ReadDamageAsync();
        var plane = await DeviceTransfer.DownloadUint8ArrayAsync(dst.View, (long)l.Width * l.Height);   // the luma plane comes first
        try { _alphaPipe.ThrowIf(await damage); }
        catch
        {
            plane.Dispose();
            throw;
        }
        return plane;
    }

    /// <summary>Decodes a packet; one that shows nothing has no picture whose readback could ask for its damage, so that is asked for here: the exception belongs to its packet.</summary>
    private async Task<int> DecodeCheckedAsync(Vp9DecodePipeline pipe, ReadOnlyMemory<byte> packet)
    {
        int show = await DecodePacketCoreAsync(pipe, packet);
        if (show < 0 && !packet.IsEmpty) pipe.ThrowIf(await pipe.ReadDamageAsync());
        return show;
    }

    private async Task<int> DecodePacketCoreAsync(Vp9DecodePipeline pipe, ReadOnlyMemory<byte> packet)
    {
        if (packet.IsEmpty) return -1;
        await EnsurePackAsync();
        if (_packet == null || _packet.Length < packet.Length)
        {
            _packet?.Dispose();
            _packet = _acc.Allocate1D<byte>(Math.Max(packet.Length, 1 << 16));
        }
        DeviceTransfer.Upload(_packet.View, packet.Span);   // the compressed packet (necessary input)
        int show = -1;
        try
        {
            foreach (var (offset, length) in Vp9Packets.Split(packet.Span))
            {
                var h = await pipe.DecodeFrameAsync(packet.Slice(offset, length), _packet.View, offset);
                if (h.ShowExistingFrame) show = h.FrameToShowBuffer;
                else if (h.ShowFrame) show = h.NewBuffer;
            }
        }
        catch
        {
            pipe.Abandon();
            throw;
        }
        return show;
    }

    private static Vp9PictureFormat Format(Vp9DecodePipeline pipe, int buffer)
    {
        var l = pipe.Frames.Layout(buffer);
        var (space, fullRange) = pipe.Frames.Colour(buffer);
        return new Vp9PictureFormat(l.Width, l.Height, l.SsX, l.SsY, l.BitDepth, space, fullRange);
    }

    private void Pack(Vp9DecodePipeline pipe, int buffer, ArrayView<byte> dst)
    {
        var l = pipe.Frames.Layout(buffer);
        long b = pipe.Frames.Offset(buffer);
        var f = Format(pipe, buffer);
        _pack!(checked((int)f.PlanarBytes), pipe.Frames.Pool, dst, l.Width, l.Height, f.ChromaWidth, f.ChromaHeight, l.YStride, l.UvStride,
            b, b + l.UOffset, b + l.VOffset, l.SampleShift);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _pipe.Dispose();
        _alphaPipe?.Dispose();
        _packet?.Dispose();
        _out?.Dispose();
    }
}
