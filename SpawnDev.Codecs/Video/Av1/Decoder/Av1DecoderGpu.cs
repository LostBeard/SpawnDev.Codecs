// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// AV1 decoder on the accelerator: 8-bit and 10-bit, 4:2:0 / 4:2:2 / 4:4:4 / monochrome, intra and inter frames with every
// inter tool (compound, scaled references, OBMC, warped motion, inter-intra, masks), all loop filters, superres and
// film grain, screen content (palette, intra block copy). Every frame of libaom's conformance vectors decodes to libaom
// v3.15.3's output bit for bit (Plans/PLAN-AV1-Decoder.md, CodecsTestBase.Av1DecoderVectorTests.cs).
//
// Host = coordinator: OBU and frame headers (metadata) on the host; the entropy decode, reconstruction, prediction, loop
// filters and film grain are kernels; pictures stay on the accelerator until the caller takes them (one readback per
// output picture for the managed overload, none for the ArrayView overload). One picture per packet, as aomdec: the
// temporal unit's last shown frame.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>Size and layout of a decoded AV1 picture.</summary>
/// <param name="Width">Luma width (the frame's upscaled size).</param>
/// <param name="Height">Luma height.</param>
/// <param name="SubsamplingX">1 for 4:2:0 / 4:2:2.</param>
/// <param name="SubsamplingY">1 for 4:2:0.</param>
/// <param name="BitDepth">8, 10 or 12.</param>
/// <param name="Monochrome">No chroma in the stream (the output's chroma planes are neutral grey).</param>
/// <param name="MatrixCoefficients">The sequence header's matrix_coefficients (ISO 23091-4: 1 BT.709, 2 unspecified, 5 / 6 BT.601, 9 BT.2020 ...).</param>
/// <param name="FullRange">color_range: full-range samples (0..255) rather than studio range (16..235).</param>
/// <param name="TransferCharacteristics">The sequence header's transfer_characteristics (ISO 23091-4: 1 BT.709, 2 unspecified, 13 sRGB, 16 PQ, 18 HLG ...).</param>
public readonly record struct Av1PictureFormat(int Width, int Height, int SubsamplingX, int SubsamplingY, int BitDepth, bool Monochrome,
    int MatrixCoefficients = 2, bool FullRange = false, int TransferCharacteristics = 2)
{
    /// <summary>The sequence header's color_primaries (ISO 23091-2: 1 BT.709, 2 unspecified, 9 BT.2020, 12 Display P3 ...).</summary>
    public int ColorPrimaries { get; init; } = 2;
    /// <summary>Chroma plane width ((Width + SubsamplingX) &gt;&gt; SubsamplingX).</summary>
    public int ChromaWidth => (Width + SubsamplingX) >> SubsamplingX;
    /// <summary>Chroma plane height.</summary>
    public int ChromaHeight => (Height + SubsamplingY) >> SubsamplingY;
    /// <summary>Bytes a sample: 1 for 8-bit, 2 (little endian) deeper.</summary>
    public int BytesPerSample => BitDepth > 8 ? 2 : 1;
    /// <summary>Bytes of the tight planar picture: Y (Width x Height), then U, then V (ChromaWidth x ChromaHeight each).</summary>
    public long PlanarBytes => ((long)Width * Height + 2L * ChromaWidth * ChromaHeight) * BytesPerSample;
}

/// <summary>A decoded AV1 picture: tight planar Y, U, V (aomdec --rawvideo layout) in <see cref="Planes"/>.</summary>
public sealed record Av1VideoFrame(Av1PictureFormat Format, byte[] Planes);

/// <summary>
/// A decoded AV1 picture as a JS <see cref="Uint8Array"/> (browser): tight planar Y, U, V. The caller disposes it; the
/// picture never entered the .NET heap.
/// </summary>
[SupportedOSPlatform("browser")]
public sealed class Av1VideoFrameJS : IDisposable
{
    /// <summary>Size and layout.</summary>
    public Av1PictureFormat Format { get; }
    /// <summary>Y, then U, then V (<see cref="Av1PictureFormat.PlanarBytes"/> bytes).</summary>
    public Uint8Array Planes { get; }

    internal Av1VideoFrameJS(Av1PictureFormat format, Uint8Array planes)
    {
        Format = format; Planes = planes;
    }

    /// <summary>Dispose the array.</summary>
    public void Dispose() => Planes.Dispose();
}

/// <summary>AV1 decoder whose whole pipeline runs on an ILGPU accelerator.</summary>
public sealed class Av1DecoderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Av1DecodePipelineGpu _pipe;

    /// <summary>What the last frame was decoded from (tests).</summary>
    internal Av1DecodePipelineGpu Pipeline => _pipe;
    private Av1ObuParser _parser = new();
    private MemoryBuffer1D<byte, Stride1D.Dense>? _out;
    private bool _damaged;   // a frame did not decode, and no key frame or intra-only frame came since

    /// <summary>How large a frame may be (<see cref="DecodeLimits.MaxPixels"/>). A larger one is refused with a <see cref="DecodeLimitException"/> before memory is taken for it.</summary>
    public DecodeLimits Limits { get; set; } = DecodeLimits.Default;

    /// <summary>Whether the pictures get the film grain their stream describes, as players show them. False: the decoded pictures themselves.</summary>
    public bool ApplyFilmGrain { get; set; } = true;

    /// <summary>A decoder on <paramref name="accelerator"/>. Compiles no kernels: they load (awaited) with the first packet.</summary>
    public Av1DecoderGpu(Accelerator accelerator)
    {
        _acc = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
        _pipe = new Av1DecodePipelineGpu(_acc);
    }

    /// <summary>
    /// Whether AV1 can be decoded, and encoded, on <paramref name="accelerator"/>: not with WebGL, and not where the OpenCL compiler makes wrong code for AV1's kernels, as AMD's for the Radeon RX 590
    /// does. There every call throws a <see cref="NotSupportedException"/>. On an OpenCL device the first question runs a small kernel.
    /// </summary>
    public static Task<bool> IsSupportedAsync(Accelerator accelerator) => Av1Support.IsSupportedAsync(accelerator ?? throw new ArgumentNullException(nameof(accelerator)));

    /// <summary>
    /// Forget the stream: the next packet starts a new one (it needs a sequence header and a key frame). The kernels and buffers stay. Also after a packet that threw.
    /// </summary>
    public void Reset()
    {
        _parser = new Av1ObuParser { OperatingPoint = _parser.OperatingPoint, MaxSpatialLayer = _parser.MaxSpatialLayer };
        _pipe.ForgetReferences();
        _damaged = false;
    }

    /// <summary>
    /// Which of a layered stream's operating points is decoded, as its sequence header numbers them: 0, the default, has all layers; each one after it usually fewer. A packet that has nothing for it
    /// gives no picture.
    /// </summary>
    public int OperatingPoint
    {
        get => _parser.OperatingPoint;
        set { ArgumentOutOfRangeException.ThrowIfNegative(value); _parser.OperatingPoint = value; }
    }

    /// <summary>Which layers of a scalable stream are decoded: AVIF's a1op and lsel properties.</summary>
    internal void SelectLayers(int operatingPoint, int maxSpatialLayer) => (_parser.OperatingPoint, _parser.MaxSpatialLayer) = (operatingPoint, maxSpatialLayer);

    /// <summary>
    /// Compile and load the kernels common streams use (not the parser for rare tools: <see cref="WarmUpAsync(bool)"/>), so the
    /// first packet does not wait for them. On browser backends the first compile of the shaders can take tens of seconds; call
    /// this early. The loads start together (WebGPU builds the pipelines in parallel) and yield to the browser's event loop
    /// before each compile, so the page keeps painting meanwhile.
    /// </summary>
    public async Task WarmUpAsync()
    {
        using var kernelLoads = KernelLoadBatch.Scope(_acc);
        await _pipe.EnsureKernelsAsync();
    }

    /// <summary>
    /// <see cref="WarmUpAsync()"/>, and with <paramref name="everyTool"/> also the parser with every AV1 tool. Common streams do not
    /// need it (segmentation, loop filter deltas, screen content tools, filter intra, masked or distance-weighted compound and
    /// dual filters do); it is otherwise built when a stream first uses one of them, in a browser for tens of seconds.
    /// </summary>
    public async Task WarmUpAsync(bool everyTool)
    {
        await WarmUpAsync();
        if (everyTool) await _pipe.EnsureFullParserAsync();
    }

    /// <summary>Decode the packets of an IVF, WebM / Matroska (first V_AV1 track) or MP4 (first av01 track) file; one picture per shown packet.</summary>
    public async IAsyncEnumerable<Av1VideoFrame> DecodeFileAsync(byte[] file)
    {
        foreach (var packet in Av1Packets.ReadFile(file))
        {
            var frame = await DecodePacketAsync(packet);
            if (frame != null) yield return frame;
        }
    }

    /// <summary>Decode one packet (a temporal unit: an IVF frame, WebM block or MP4 sample). Returns its picture, or null
    /// when the packet shows nothing.</summary>
    /// <exception cref="InvalidDataException">The packet is damaged. Behind a packet that threw, inter frames throw too until the next key frame or intra-only frame.</exception>
    public async Task<Av1VideoFrame?> DecodePacketAsync(ReadOnlyMemory<byte> packet)
    {
        var format = await DecodeCoreAsync(packet);
        if (format == null) return null;
        return new Av1VideoFrame(format.Value, await DeviceTransfer.DownloadAsync(_out!.View, format.Value.PlanarBytes));
    }

    /// <summary>
    /// Decode one packet and write its picture (tight planar Y, U, V; see <see cref="Av1PictureFormat.PlanarBytes"/>) into
    /// <paramref name="dst"/> on the accelerator. Returns the picture's format, or null when the packet shows nothing.
    /// </summary>
    public async Task<Av1PictureFormat?> DecodePacketAsync(ReadOnlyMemory<byte> packet, ArrayView1D<byte, Stride1D.Dense> dst)
    {
        var format = await DecodeCoreAsync(packet);
        if (format == null) return null;
        if (dst.Length < format.Value.PlanarBytes) throw new ArgumentException($"dst holds {dst.Length} bytes, the picture needs {format.Value.PlanarBytes}.", nameof(dst));
        dst.SubView(0, format.Value.PlanarBytes).CopyFrom(_out!.View.SubView(0, format.Value.PlanarBytes));
        return format;
    }

    /// <summary>
    /// Decode one packet; its picture (tight planar Y, U, V) stays on the accelerator in a buffer of the decoder's, which the next packet overwrites. Null when the packet shows
    /// nothing.
    /// </summary>
    internal async Task<(Av1PictureFormat Format, ArrayView1D<byte, Stride1D.Dense> Planes)?> DecodePacketOnDeviceAsync(ReadOnlyMemory<byte> packet)
        => await DecodeCoreAsync(packet) is { } format ? (format, _out!.View) : null;

    /// <summary>
    /// Decode one packet held in a JS typed array (browser accelerators only). The compressed packet is read into .NET
    /// for the host's metadata parse (OBU and frame headers); the picture comes back as a JS <see cref="Uint8Array"/> and
    /// never enters the .NET heap. The caller disposes the result. Returns null when the packet shows nothing.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Av1VideoFrameJS?> DecodePacketAsync(TypedArray packet)
    {
        ArgumentNullException.ThrowIfNull(packet);
        var format = await DecodeCoreAsync(packet.ReadBytes());
        if (format == null) return null;
        return new Av1VideoFrameJS(format.Value, await DeviceTransfer.DownloadUint8ArrayAsync(_out!.View, format.Value.PlanarBytes));
    }

    /// <summary>Decode a temporal unit; the last shown picture is packed into _out. Returns its format, or null.</summary>
    private async Task<Av1PictureFormat?> DecodeCoreAsync(ReadOnlyMemory<byte> tu)
    {
        if (tu.IsEmpty) return null;
        await _pipe.EnsureKernelsAsync();
        try { return await DecodeFramesAsync(tu); }
        catch
        {
            _damaged = true;
            throw;
        }
    }

    /// <summary>
    /// A frame behind one that did not decode. Inter frames would predict from pictures that are not those of their stream, and are refused; a key frame or an intra-only frame begins anew: what the
    /// slots held before is forgotten (libaom: need_resync).
    /// </summary>
    private void Resync(Av1FrameHeader h)
    {
        if (h.FrameType is not (Av1FrameType.Key or Av1FrameType.IntraOnly) || h.PrimaryRefFrame != Av1FrameHeader.PrimaryRefNone)
            throw new InvalidDataException("AV1: a frame before this one did not decode; the stream goes on at the next key frame or intra-only frame.");
        _pipe.ForgetReferences();
        var slots = _parser.References.Slots;
        for (int i = 0; i < slots.Length; i++) slots[i] = new Av1RefSlot();
    }

    private async Task<Av1PictureFormat?> DecodeFramesAsync(ReadOnlyMemory<byte> tu)
    {
        Av1PictureFormat? shown = null;
        // frames one at a time: a frame header reads the reference state its predecessors left
        foreach (var f in _parser.ParseTemporalUnit(tu))
        {
            var sh = _parser.Sequence!;
            var h = f.Header;
            if (h.ShowExistingFrame)
            {
                _pipe.ShowExistingFrame(h.FrameToShowMapIdx);
                if (h.FrameType == Av1FrameType.Key)
                {
                    _pipe.ShowExistingKeyFrame(h.FrameToShowMapIdx);
                    _damaged = false;   // every slot has the key frame now
                }
                if (ApplyFilmGrain) await _pipe.FilmGrainAsync(h.FilmGrain, sh);
                shown = Pack(sh);
            }
            else
            {
                if (_damaged) Resync(h);
                Limits.CheckPixels("AV1 frame", Math.Max(h.UpscaledWidth, h.FrameWidth), h.FrameHeight);
                int err = await _pipe.ParseFrameAsync(tu, f, sh, _parser.References);
                if (err == 0) err = await _pipe.ReconstructAsync();
                if (err != 0) throw new InvalidDataException(err == Av1DecodeError.TileTruncated ? "AV1: the data of a tile end before its blocks do." : $"AV1: the frame did not decode (error {err}).");
                // each stage returns at once when the frame header turns it off
                await _pipe.DeblockAsync();
                await _pipe.CdefAsync();
                await _pipe.SuperresAsync();
                await _pipe.LoopRestorationAsync();
                _pipe.EndFrame();
                _damaged = false;
                if (h.ShowFrame)
                {
                    if (ApplyFilmGrain) await _pipe.FilmGrainAsync(h.FilmGrain, sh);
                    shown = Pack(sh);
                }
            }
            Av1FrameHeaderReader.UpdateReferences(_parser.References, sh, h);
        }
        if (shown != null) await _acc.SynchronizeAsync();
        return shown;
    }

    /// <summary>The current output picture packed into _out (a later shown frame of the temporal unit replaces it).</summary>
    private Av1PictureFormat Pack(Av1SequenceHeader sh)
    {
        var (_, _, w, h) = _pipe.Plane(0);
        var format = new Av1PictureFormat(w, h, sh.SubsamplingX, sh.SubsamplingY, sh.BitDepth, sh.NumPlanes == 1,
            sh.MatrixCoefficients, sh.ColorRangeFull, sh.TransferCharacteristics) { ColorPrimaries = sh.ColorPrimaries };
        if (_out == null || _out.Length < format.PlanarBytes)
        {
            _out?.Dispose();
            _out = _acc.Allocate1D<byte>(format.PlanarBytes);
        }
        _pipe.PackOutput(_out.View, sh.BitDepth, sh.NumPlanes == 1);
        return format;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _pipe.Dispose();
        _out?.Dispose();
    }
}
