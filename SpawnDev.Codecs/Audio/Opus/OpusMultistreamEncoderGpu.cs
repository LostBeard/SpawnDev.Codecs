// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Opus packets with more than one stream: surround sound, ambisonics and separate channels (RFC 7845 section 5.1.1, RFC 8486; libopus opus_multistream_encode,
// opus_projection_encode). Every stream has an encoder of its own (OpusEncoderGpu); here is what libopus does around them. The host splits the bits and picks the bandwidth from the
// settings alone. Kernels take a stream's channels out of the input (or mix them, for ambisonics with a matrix), measure how much the channels of a surround sound mask each other, and
// put the streams behind one another in the self-delimited framing. The lengths of the streams stay on the accelerator, unless the packet comes near its limit: then a stream's bytes
// depend on those of the streams before it, and the host reads how many there are.
//
// Upstream: libopus src/opus_multistream_encoder.c, src/opus_projection_encoder.c, src/mapping_matrix.c, src/repacketizer.c. BSD 3-Clause, NOTICE.md.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus.Celt;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio.Opus;

/// <summary>
/// Encoder for Opus packets of more than one Opus stream. <see cref="CreateSurround"/> makes the ones of a channel mapping family (1: surround sound of up to 8 channels, 2: ambisonics,
/// 255: separate channels), <see cref="CreateProjection"/> those of ambisonics with a matrix (3), the constructor any other layout. CELT only, as <see cref="OpusEncoderGpu"/>: byte-identical
/// to a fixed-point libopus 1.5.2 multistream encoder with OPUS_SET_FORCE_MODE(MODE_CELT_ONLY) (or OPUS_APPLICATION_RESTRICTED_LOWDELAY) at the same settings, complexity 0..9. One instance
/// per sound. The input is interleaved int16 PCM; the channels of a surround sound are in the order of Vorbis (5.1: left, centre, right, left and right behind, low frequencies) or,
/// if <see cref="CreateSurround"/> is told so, in that of a WAVE file.
/// </summary>
public sealed class OpusMultistreamEncoderGpu : IDisposable
{
    private const int Nb = CeltModeTables.NbEBands, Overlap = 120, MaxFrame = 5760;
    private const int SurroundStateInts = Overlap + 1;                                      // the last samples of a channel, and the memory of its pre-emphasis
    private const int SurroundWorkInts = MaxFrame + Overlap + 960 + 2 * Nb + 2 * 960;       // the samples, a spectrum, the bands of a frame and the most of them, the MDCT's scratch
    private const int StreamBytes = 6 * 1275 + 12;                                          // libopus MS_FRAME_TMP

    private enum Kind { Separate, Surround, Ambisonics }

    // libopus vorbis_mappings: streams, stereo ones, mapping; by the number of channels
    private static readonly (int Streams, int Coupled, byte[] Mapping)[] s_surround =
    {
        (1, 0, new byte[] { 0 }), (1, 1, new byte[] { 0, 1 }), (2, 1, new byte[] { 0, 2, 1 }), (2, 2, new byte[] { 0, 1, 2, 3 }), (3, 2, new byte[] { 0, 4, 1, 2, 3 }),
        (4, 2, new byte[] { 0, 4, 1, 2, 3, 5 }), (4, 3, new byte[] { 0, 4, 1, 2, 3, 5, 6 }), (5, 3, new byte[] { 0, 6, 1, 2, 3, 4, 5, 7 }),
    };

    private readonly Accelerator _accelerator;
    private readonly OpusEncoderGpu[] _streams;
    private readonly Kind _kind;
    private readonly int _family, _lfeStream = -1;
    private readonly byte[] _mapping;
    private readonly int[] _order;                                                          // which channel of the input each one of the mapping is
    private readonly short[]? _demixing;
    private readonly int _demixingGainQ8;
    private readonly LaunchPacer _pacer;
    private readonly StageBuffer<short> _input;
    private readonly StageBuffer<byte> _packet;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _length;                           // [0]: the bytes of the packet so far
    private readonly MemoryBuffer1D<int, Stride1D.Dense>? _mixing;                          // a row of factors for each coded channel
    // surround sound
    private readonly MemoryBuffer1D<int, Stride1D.Dense>? _surroundState, _surroundWork, _bandLogE;
    private readonly CeltModeGpu _mode;
    private readonly IDisposable? _modeBuffer;
    private readonly int _positions, _packedOrder, _maskOffset;

    private Task? _kernelsLoad;
    private Action<Index1D, ArrayView<short>, ArrayView<short>, int, int, int, int>? _takeKernel;
    private Action<Index1D, ArrayView<short>, ArrayView<short>, ArrayView<int>, int, int, int, int>? _mixKernel;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, CeltModeGpu, int, int, int, int>? _analysisKernel;
    private Action<Index1D, ArrayView<int>, int, int, int>? _maskKernel;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int>? _maskToStreamKernel;

    /// <summary>
    /// An encoder for <paramref name="streamCount"/> streams, the first <paramref name="coupledCount"/> of which are stereo (libopus opus_multistream_encoder_create).
    /// <paramref name="mapping"/> says for each input channel which coded one it is (two of each stereo stream, then one of each mono stream) or 255: not coded. Each coded channel needs an
    /// input channel; if it has several, it is the first of them.
    /// </summary>
    public OpusMultistreamEncoderGpu(Accelerator accelerator, int sampleRateHz, int channelCount, int streamCount, int coupledCount, ReadOnlySpan<byte> mapping,
        OpusEncoderApplication application)
        : this(accelerator, sampleRateHz, channelCount, streamCount, coupledCount, Checked(channelCount, streamCount, coupledCount, mapping), application, Kind.Separate,
            channelCount <= 2 && streamCount == 1 && coupledCount == channelCount - 1 && mapping[0] == 0 ? 0 : 255, null, null, 0, false)
    {
    }

    /// <summary>
    /// An encoder for the channels of a mapping family (libopus opus_multistream_surround_encoder_create): 0 for mono and stereo, 1 for surround sound of 1 to 8 channels, 2 for ambisonics
    /// (all channels of an order, and perhaps a stereo pair beside them), 255 for channels that have nothing to do with each other. Surround sound gives its channels bits by how much they
    /// mask each other. Set its <see cref="Bitrate"/>: without one libopus codes it narrowband, and so does this.
    /// With <paramref name="waveOrder"/> the input of family 1 has its channels in the order of a WAVE file (5.1: left, right, centre, low frequencies, left and right behind), which is
    /// also the order of a <see cref="SpawnDev.Codecs.Video.LoadedAudio"/>; the packets are the same as from Vorbis's order.
    /// </summary>
    public static OpusMultistreamEncoderGpu CreateSurround(Accelerator accelerator, int sampleRateHz, int channelCount, int mappingFamily, OpusEncoderApplication application,
        bool waveOrder = false)
    {
        if (channelCount is < 1 or > 255) throw new ArgumentOutOfRangeException(nameof(channelCount));
        int streams, coupled;
        byte[] mapping;
        switch (mappingFamily)
        {
            case 0 when channelCount <= 2:
            case 1 when channelCount <= 8:
                (streams, coupled, mapping) = s_surround[channelCount - 1];
                break;
            case 2 when IsAmbisonics(channelCount, out int order):
                coupled = channelCount - order * order == 2 ? 1 : 0;
                streams = order * order + coupled;
                mapping = Enumerable.Range(0, channelCount).Select(i => (byte)(i < order * order ? i + 2 * coupled : i - order * order)).ToArray();
                break;
            case 255:
                (streams, coupled) = (channelCount, 0);
                mapping = Enumerable.Range(0, channelCount).Select(i => (byte)i).ToArray();
                break;
            default:
                throw new ArgumentException($"Channel mapping family {mappingFamily} does not have {channelCount} channels.", nameof(mappingFamily));
        }
        var kind = mappingFamily == 1 && channelCount > 2 ? Kind.Surround : mappingFamily == 2 ? Kind.Ambisonics : Kind.Separate;
        return new OpusMultistreamEncoderGpu(accelerator, sampleRateHz, channelCount, streams, coupled, mapping, application, kind, mappingFamily, null, null, 0,
            waveOrder && mappingFamily == 1);
    }

    /// <summary>
    /// An encoder for ambisonics whose channels are mixed before they are coded (channel mapping family 3, RFC 8486 section 3.2; libopus opus_projection_ambisonics_encoder_create), of the
    /// first to the fifth order: 4, 9, 16, 25 or 36 channels, and perhaps a stereo pair beside them. <see cref="GetOpusHead"/> has the matrix that a decoder needs
    /// (<see cref="OpusMultistreamDecoderGpu.CreateProjection"/>), <see cref="DemixingMatrix"/> too.
    /// </summary>
    public static OpusMultistreamEncoderGpu CreateProjection(Accelerator accelerator, int sampleRateHz, int channelCount, OpusEncoderApplication application)
    {
        if (!IsAmbisonics(channelCount, out int order) || order is < 2 or > 6) throw new ArgumentOutOfRangeException(nameof(channelCount), "4, 9, 16, 25 or 36 channels, or two more.");
        var (size, gain, mixing, demixing) = OpusAmbisonicsMatrices.Of(order);
        int coupled = channelCount / 2, streams = channelCount - coupled;
        // the tables go column by column and may have two channels more than there are
        var mix = new int[channelCount * channelCount];
        var demix = new short[channelCount * channelCount];
        for (int row = 0; row < channelCount; row++)
            for (int column = 0; column < channelCount; column++)
            {
                mix[row * channelCount + column] = mixing[column * size + row];
                demix[column * channelCount + row] = demixing[column * size + row];
            }
        var mapping = Enumerable.Range(0, channelCount).Select(i => (byte)i).ToArray();
        return new OpusMultistreamEncoderGpu(accelerator, sampleRateHz, channelCount, streams, coupled, mapping, application, Kind.Separate, 3, mix, demix, gain, false);
    }

    private OpusMultistreamEncoderGpu(Accelerator accelerator, int sampleRateHz, int channelCount, int streamCount, int coupledCount, byte[] mapping, OpusEncoderApplication application,
        Kind kind, int family, int[]? mixing, short[]? demixing, int demixingGainQ8, bool waveOrder)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        ChannelCount = channelCount;
        CoupledCount = coupledCount;
        _mapping = mapping;
        _order = Enumerable.Range(0, channelCount).ToArray();
        if (waveOrder)
            for (int c = 0; c < channelCount; c++) _order[SpawnDev.Codecs.Video.SoundLoaderGpu.VorbisOrder(channelCount) >> (c << 2) & 15] = c;
        _kind = kind;
        _family = family;
        _demixing = demixing;
        _demixingGainQ8 = demixingGainQ8;
        if (kind == Kind.Surround && channelCount >= 6) _lfeStream = streamCount - 1;
        _streams = new OpusEncoderGpu[streamCount];
        for (int s = 0; s < streamCount; s++)
            _streams[s] = new OpusEncoderGpu(accelerator, sampleRateHz, s < coupledCount ? 2 : 1, application) { Lfe = s == _lfeStream, HasEnergyMask = kind == Kind.Surround };
        _pacer = new LaunchPacer(accelerator, 2, 8);   // a frame of a stream is about seven launches
        _input = new StageBuffer<short>(accelerator);
        _packet = new StageBuffer<byte>(accelerator);
        _length = accelerator.Allocate1D<int>(1);
        if (mixing != null) _mixing = accelerator.Allocate1D(mixing);
        if (kind != Kind.Surround) return;
        _surroundState = accelerator.Allocate1D<int>(SurroundStateInts * channelCount);
        _surroundState.MemSetToZero();
        _surroundWork = accelerator.Allocate1D<int>(SurroundWorkInts * channelCount);
        _bandLogE = accelerator.Allocate1D<int>(Nb * channelCount);
        (_mode, _modeBuffer) = CeltModeGpu.Upload(accelerator);
        // libopus channel_pos, two bits a channel: 0 does not mask (low frequencies), 1 left, 2 centre, 3 right
        int[] positions = channelCount switch
        {
            4 => new[] { 1, 3, 1, 3 },
            7 => new[] { 1, 2, 3, 1, 3, 2, 0 },
            8 => new[] { 1, 2, 3, 1, 3, 1, 3, 0 },
            _ => new[] { 1, 2, 3, 1, 3, 0 },
        };
        for (int c = 0; c < channelCount; c++)
        {
            _positions |= positions[c] << 2 * c;
            _packedOrder |= _order[c] << 4 * c;
        }
        _maskOffset = CeltOps.HALF16(CeltOps.celt_log2((2 << 14) / (channelCount - 1)));
    }

    // validate_layout and validate_encoder_layout
    private static byte[] Checked(int channelCount, int streamCount, int coupledCount, ReadOnlySpan<byte> mapping)
    {
        if (channelCount is < 1 or > 255) throw new ArgumentOutOfRangeException(nameof(channelCount));
        bool fits = streamCount + coupledCount <= channelCount && OpusMultistreamDecoderGpu.IsLayout(channelCount, streamCount, coupledCount, mapping);
        for (int coded = 0; fits && coded < streamCount + coupledCount; coded++) fits = mapping[..channelCount].Contains((byte)coded);
        if (!fits)
            throw new ArgumentException($"{channelCount} channels do not make {streamCount} streams, {coupledCount} of them stereo, with this mapping.", nameof(mapping));
        return mapping[..channelCount].ToArray();
    }

    // validate_ambisonics: (order + 1)^2 channels, or two more
    private static bool IsAmbisonics(int channels, out int orderPlusOne)
    {
        orderPlusOne = 0;
        if (channels is < 1 or > 227) return false;
        while ((orderPlusOne + 1) * (orderPlusOne + 1) <= channels) orderPlusOne++;
        return channels - orderPlusOne * orderPlusOne is 0 or 2;
    }

    /// <summary>Input sample rate in Hz.</summary>
    public int SampleRateHz => _streams[0].SampleRateHz;

    /// <summary>Input channels.</summary>
    public int ChannelCount { get; }

    /// <summary>Opus streams in a packet.</summary>
    public int StreamCount => _streams.Length;

    /// <summary>The first streams, which are stereo.</summary>
    public int CoupledCount { get; }

    /// <summary>The channel mapping family for a container (<see cref="GetOpusHead"/>).</summary>
    public int MappingFamily => _family;

    /// <summary>For each input channel the coded one that it is (255: none), in the order of the OpusHead: Vorbis's for surround sound.</summary>
    public ReadOnlySpan<byte> Mapping => _mapping;

    /// <summary>What makes the channels of the coded ones again (channel mapping family 3; empty for the others): a column of <see cref="ChannelCount"/> factors (1.0 = 32768) for each coded
    /// channel (OPUS_PROJECTION_GET_DEMIXING_MATRIX).</summary>
    public ReadOnlySpan<short> DemixingMatrix => _demixing;

    /// <summary>The gain that belongs to <see cref="DemixingMatrix"/>, in 1/256 dB (OPUS_PROJECTION_GET_DEMIXING_MATRIX_GAIN): the output gain of the OpusHead.</summary>
    public int DemixingGainQ8 => _demixingGainQ8;

    /// <summary>The application the encoder was created for.</summary>
    public OpusEncoderApplication Application => _streams[0].Application;

    /// <summary>One stream's encoder (OPUS_MULTISTREAM_GET_ENCODER_STATE), for a setting that only this stream is to have. Its bitrate is set anew for each packet; so are the bandwidth and,
    /// for a stereo stream, the forced channels and the coder of a surround sound.</summary>
    public OpusEncoderGpu GetStreamEncoder(int stream) => _streams[stream];

    /// <summary>Bits per second of all streams together (OPUS_SET_BITRATE): 500..300000 for each channel, <see cref="OpusEncoderGpu.BitrateAuto"/> (the default) or
    /// <see cref="OpusEncoderGpu.BitrateMax"/>. For surround sound libopus takes the bandwidth from this number, and from neither of the last two: both are narrowband.</summary>
    public int Bitrate
    {
        get => _bitrate;
        set
        {
            if (value is OpusEncoderGpu.BitrateAuto or OpusEncoderGpu.BitrateMax) _bitrate = value;
            else if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value));
            else _bitrate = Math.Clamp(value, 500 * ChannelCount, 300000 * ChannelCount);
        }
    }
    private int _bitrate = OpusEncoderGpu.BitrateAuto;

    /// <summary>Variable bitrate of every stream (<see cref="OpusEncoderGpu.Vbr"/>).</summary>
    public bool Vbr { get => _streams[0].Vbr; set => Set(s => s.Vbr = value); }

    /// <summary>Constrained VBR of every stream (<see cref="OpusEncoderGpu.VbrConstraint"/>).</summary>
    public bool VbrConstraint { get => _streams[0].VbrConstraint; set => Set(s => s.VbrConstraint = value); }

    /// <summary>
    /// How much of the input a packet holds, in milliseconds (2.5, 5, 10, 20, 40, 60, 80, 100 or 120; OPUS_SET_EXPERT_FRAME_DURATION), or null for all of it (the default). With a number
    /// the input can be longer: at complexity 10 the encoder hears up to 1.9 s of it before it decides, and the next call starts right behind the packet's samples.
    /// </summary>
    public double? PacketDurationMs { get => _streams[0].PacketDurationMs; set => Set(s => s.PacketDurationMs = value); }

    /// <summary>Complexity of every stream, 0..10 (<see cref="OpusEncoderGpu.Complexity"/>).</summary>
    public int Complexity { get => _streams[0].Complexity; set => Set(s => s.Complexity = value); }

    /// <summary>The coded bandwidth of every stream (<see cref="OpusEncoderGpu.Bandwidth"/>), or null for automatic. Surround sound has its own by the bitrate, whatever is set here.</summary>
    public OpusBandwidth? Bandwidth { get => _streams[0].Bandwidth; set => Set(s => s.Bandwidth = value); }

    /// <summary>The widest automatic bandwidth of every stream (<see cref="OpusEncoderGpu.MaxBandwidth"/>).</summary>
    public OpusBandwidth MaxBandwidth { get => _streams[0].MaxBandwidth; set => Set(s => s.MaxBandwidth = value); }

    /// <summary>The signal type hint for every stream (<see cref="OpusEncoderGpu.Signal"/>).</summary>
    public OpusEncoderSignal Signal { get => _streams[0].Signal; set => Set(s => s.Signal = value); }

    /// <summary>The coder of every stream (<see cref="OpusEncoderGpu.Mode"/>). Ambisonics and the stereo streams of a surround sound are CELT whatever is set here: the place of a sound
    /// would not survive another.</summary>
    public OpusEncoderMode Mode { get => _streamMode; set => Set(s => s.Mode = _streamMode = value); }
    private OpusEncoderMode _streamMode;

    /// <summary>Redundant frames against packet loss in every stream that is SILK (<see cref="OpusEncoderGpu.InbandFec"/>).</summary>
    public OpusInbandFec InbandFec { get => _streams[0].InbandFec; set => Set(s => s.InbandFec = value); }

    /// <summary>Discontinuous transmission for every stream that is SILK (<see cref="OpusEncoderGpu.Dtx"/>).</summary>
    public bool Dtx { get => _streams[0].Dtx; set => Set(s => s.Dtx = value); }

    /// <summary>Forced channels of every stream (<see cref="OpusEncoderGpu.ForceChannels"/>): null for automatic, 1, or 2 if all streams are stereo. The stereo streams of a surround sound
    /// stay stereo.</summary>
    public int? ForceChannels
    {
        get => _streams[0].ForceChannels;
        set
        {
            if (value == 2 && CoupledCount < StreamCount) throw new ArgumentOutOfRangeException(nameof(value), "There are mono streams.");
            Set(s => s.ForceChannels = value);
        }
    }

    /// <summary>Expected packet loss in percent, for every stream (<see cref="OpusEncoderGpu.PacketLossPercent"/>).</summary>
    public int PacketLossPercent { get => _streams[0].PacketLossPercent; set => Set(s => s.PacketLossPercent = value); }

    /// <summary>Frames independent of the previous ones, in every stream (<see cref="OpusEncoderGpu.PredictionDisabled"/>).</summary>
    public bool PredictionDisabled { get => _streams[0].PredictionDisabled; set => Set(s => s.PredictionDisabled = value); }

    /// <summary>No stereo phase inversion, in every stream (<see cref="OpusEncoderGpu.PhaseInversionDisabled"/>).</summary>
    public bool PhaseInversionDisabled { get => _streams[0].PhaseInversionDisabled; set => Set(s => s.PhaseInversionDisabled = value); }

    /// <summary>The input's significant bits (<see cref="OpusEncoderGpu.LsbDepth"/>).</summary>
    public int LsbDepth { get => _streams[0].LsbDepth; set => Set(s => s.LsbDepth = value); }

    /// <summary>The encoder's lookahead in samples per channel at <see cref="SampleRateHz"/> (<see cref="OpusEncoderGpu.Lookahead"/>).</summary>
    public int Lookahead => _streams[0].Lookahead;

    private void Set(Action<OpusEncoderGpu> set)
    {
        foreach (var s in _streams) set(s);
    }

    /// <summary>Start over as freshly created, keeping the settings (OPUS_RESET_STATE).</summary>
    public void Reset()
    {
        _surroundState?.MemSetToZero();
        foreach (var s in _streams) s.Reset();
    }

    /// <summary>The OpusHead of the sound (RFC 7845 section 5.1, RFC 8486), which a container has in front of the packets: a decoder leaves out <see cref="Lookahead"/> samples.</summary>
    public byte[] GetOpusHead()
    {
        using var head = new MemoryStream();
        using var w = new BinaryWriter(head);
        w.Write("OpusHead"u8);
        w.Write((byte)1);
        w.Write((byte)ChannelCount);
        w.Write((ushort)(Lookahead * (48000 / SampleRateHz)));
        w.Write(SampleRateHz);
        w.Write((short)_demixingGainQ8);
        w.Write((byte)_family);
        if (_family != 0)
        {
            w.Write((byte)StreamCount);
            w.Write((byte)CoupledCount);
            if (_demixing == null) w.Write(_mapping);
            else foreach (short factor in _demixing) w.Write(factor);
        }
        w.Flush();
        return head.ToArray();
    }

    private Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        if (_mixing == null)
            _takeKernel = KernelLoadBatch.Keep(a, "OpusMultistreamEncoder.Take", await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<short>, int, int, int, int>(TakeKernel));
        else
            _mixKernel = KernelLoadBatch.Keep(a, "OpusMultistreamEncoder.Mix", await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<short>, ArrayView<int>, int, int, int, int>(MixKernel));
        if (_kind != Kind.Surround) return;
        _analysisKernel = KernelLoadBatch.Keep(a, "OpusMultistreamEncoder.SurroundAnalysis",
            await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, CeltModeGpu, int, int, int, int>(SurroundAnalysisKernel));
        _maskKernel = KernelLoadBatch.Keep(a, "OpusMultistreamEncoder.SurroundMask", await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, int>(SurroundMaskKernel));
        _maskToStreamKernel = KernelLoadBatch.Keep(a, "OpusMultistreamEncoder.MaskToStream", await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(MaskToStreamKernel));
    }

    /// <summary>
    /// Encode one packet of <paramref name="frameSize"/> samples per channel (2.5, 5, 10, 20, 40, 60, 80, 100 or 120 ms) of interleaved int16 PCM. The packet never exceeds
    /// <paramref name="maxPacketBytes"/> (libopus' max_data_bytes), and at a constant bitrate of <see cref="OpusEncoderGpu.BitrateMax"/> it fills them; 0 is the most that the frames of
    /// all streams can need. Returns the packet; only its bytes come back from the accelerator.
    /// </summary>
    public async Task<byte[]> EncodePacketAsync(ReadOnlyMemory<short> pcm, int frameSize, int maxPacketBytes = 0)
    {
        if (frameSize <= 0 || pcm.Length < (long)frameSize * ChannelCount) throw new ArgumentException("pcm holds fewer than frameSize samples per channel.", nameof(pcm));
        int count = frameSize * ChannelCount;
        var input = _input.Ensure(count);
        input.SubView(0, count).CopyFromCPU(pcm.Span[..count].ToArray());
        int length = await EncodeDeviceAsync(input, frameSize, maxPacketBytes);
        return await DeviceTransfer.DownloadAsync(_packet.View, length);
    }

    /// <summary>
    /// Encode one packet whose interleaved int16 PCM is already on the accelerator (<paramref name="frameSize"/> samples per channel at the start of <paramref name="pcm"/>). The packet stays
    /// there, at the start of <paramref name="packetOut"/>; returns its length.
    /// </summary>
    public async Task<int> EncodePacketAsync(ArrayView1D<short, Stride1D.Dense> pcm, int frameSize, ArrayView1D<byte, Stride1D.Dense> packetOut, int maxPacketBytes = 0)
    {
        if (frameSize <= 0 || pcm.Length < (long)frameSize * ChannelCount) throw new ArgumentException("pcm holds fewer than frameSize samples per channel.", nameof(pcm));
        int length = await EncodeDeviceAsync(pcm, frameSize, maxPacketBytes);
        if (packetOut.Length < length) throw new ArgumentException($"packetOut must hold {length} bytes.", nameof(packetOut));
        packetOut.SubView(0, length).CopyFrom(_packet.View.SubView(0, length));
        return length;
    }

    /// <summary>The final ranges of all streams, exclusive-or'ed (OPUS_GET_FINAL_RANGE): a decoder's on the same packet must equal it.</summary>
    public async Task<uint> GetFinalRangeAsync()
    {
        uint range = 0;
        foreach (var s in _streams) range ^= await s.GetFinalRangeAsync();
        return range;
    }

    // opus_multistream_encode_native. Leaves the packet in _packet; returns its length.
    private async Task<int> EncodeDeviceAsync(ArrayView<short> pcm, int frameSize, int maxPacketBytes)
    {
        int fs = SampleRateHz, streams = _streams.Length, given = frameSize;
        frameSize = _streams[0].PacketSamples(given);
        if (!_streams[0].ValidFrameSize(frameSize)) throw new ArgumentOutOfRangeException(nameof(frameSize), "2.5, 5, 10, 20, 40, 60, 80, 100 or 120 ms.");
        int perSecond = fs / frameSize, own = perSecond == 10 ? 1 : 0;                       // 100 ms need another byte a stream
        int smallest = 2 * streams - 1 + own * streams;
        int maxBytes = maxPacketBytes > 0 ? maxPacketBytes : streams * (Math.Max(1, frameSize / (fs / 50)) * 1275 + 12);
        if (maxBytes < smallest) throw new ArgumentException($"{streams} streams need {smallest} bytes.", nameof(maxPacketBytes));
        await EnsureKernelsAsync();
        if (_kind == Kind.Surround)
        {
            _analysisKernel!(ChannelCount, pcm, _surroundState!.View, _surroundWork!.View, _bandLogE!.View, _mode, frameSize, ChannelCount, _packedOrder, 48000 / fs);
            _maskKernel!(Nb, _bandLogE.View, ChannelCount, _positions, _maskOffset);
        }
        bool vbr = Vbr;
        int[] rates = Rates(frameSize);
        if (!vbr)
        {
            int bytesOf(int rate) => 3 * rate / (3 * 8 * fs / frameSize);
            if (_bitrate == OpusEncoderGpu.BitrateAuto) maxBytes = Math.Min(maxBytes, bytesOf(rates.Sum()));
            else if (_bitrate != OpusEncoderGpu.BitrateMax) maxBytes = Math.Min(maxBytes, Math.Max(smallest, bytesOf(_bitrate)));
        }
        for (int s = 0; s < streams; s++)
        {
            _streams[s].Bitrate = rates[s];
            if (_kind == Kind.Ambisonics || _kind == Kind.Surround && s < CoupledCount) _streams[s].Mode = OpusEncoderMode.Celt;
            if (_kind != Kind.Surround) continue;
            int equivRate = _bitrate;
            if (perSecond > 50) equivRate -= 60 * (perSecond - 50) * ChannelCount;
            _streams[s].Bandwidth = equivRate > 10000 * ChannelCount ? OpusBandwidth.Fullband : equivRate > 7000 * ChannelCount ? OpusBandwidth.Superwideband
                : equivRate > 5000 * ChannelCount ? OpusBandwidth.Wideband : OpusBandwidth.Narrowband;
            if (s < CoupledCount) _streams[s].ForceChannels = 2;                             // the place of a sound survives in stereo only
        }

        var packet = _packet.Ensure(vbr ? Math.Min(maxBytes, streams * (StreamBytes + 2)) : maxBytes);
        int least = 0, most = 0;                                                             // the bytes of the streams so far are between these
        for (int s = 0; s < streams; s++)
        {
            var enc = _streams[s];
            bool last = s == streams - 1;
            // what the streams after this one need at least stays free, and the length this one gets in front
            int Limit(int soFar)
            {
                int free = Math.Min(StreamBytes, maxBytes - soFar - Math.Max(0, 2 * (streams - s - 1) - 1) - own * (streams - s - 1));
                return last ? free : free - (free > 253 ? 2 : 1);
            }
            int limit = Limit(most);
            if (limit != Limit(least) && limit < enc.UnlimitedBytes(frameSize))
            {
                least = most = await LengthAsync();
                limit = Limit(most);
            }
            if (!vbr && last) enc.Bitrate = limit * (8 * fs / frameSize);

            bool coupled = s < CoupledCount;
            int left = Array.IndexOf(_mapping, (byte)(coupled ? 2 * s : s + CoupledCount)), right = coupled ? Array.IndexOf(_mapping, (byte)(2 * s + 1)) : left;
            int width = coupled ? 2 : 1;
            var input = enc.EnsureInput(frameSize * width);
            if (_mixing == null) _takeKernel!(frameSize * width, pcm, input, ChannelCount, width, _order[left], _order[right]);
            else _mixKernel!(frameSize * width, pcm, input, _mixing.View, ChannelCount, width, left, right);
            if (_kind == Kind.Surround) _maskToStreamKernel!(Nb * width, _bandLogE!.View, enc.CeltWork, left, right);
            var frames = await enc.EncodeFramesAsync(input, frameSize, limit,
                _mixing == null ? new OpusEncoderGpu.HeardInput(pcm, ChannelCount, _order[left], _order[right], given) : new OpusEncoderGpu.HeardInput(pcm, ChannelCount, left, right, given));
            enc.Append(frames, packet, _length.View, maxBytes, s == 0, last);

            int header = frames.Count <= 2 ? 1 : 2, bytes = frames.FrameBytes;
            if (bytes >= 0)
            {
                int length = header + frames.Count * bytes + (bytes >= 252 ? 2 : 1);
                least += length;
                most += length;
            }
            else
            {
                least += 2;
                most += Math.Min(limit, 2 * frames.Count + frames.Count * Math.Min(1275, frames.SlotBytes - 1)) + 2;
            }
            for (int f = 0; f < frames.Count; f++) await _pacer.LaunchedAsync();
        }
        return await LengthAsync();
    }

    private async Task<int> LengthAsync()
    {
        int length = (await _length.View.SubView(0, 1).CopyToHostAsync())[0];
        return length > 0 ? length : throw new InvalidOperationException($"Opus packet assembly failed ({length}).");
    }

    // rate_allocation: the bits per second of each stream
    private int[] Rates(int frameSize)
    {
        int fs = SampleRateHz, streams = _streams.Length, coupled = CoupledCount;
        var rate = new int[streams];
        if (_kind == Kind.Ambisonics)
        {
            int total = _bitrate == OpusEncoderGpu.BitrateAuto ? (coupled + streams) * (fs + 60 * fs / frameSize) + streams * 15000
                : _bitrate == OpusEncoderGpu.BitrateMax ? (streams + coupled) * 320000 : _bitrate;
            Array.Fill(rate, total / streams);
        }
        else
        {
            int lfe = _lfeStream != -1 ? 1 : 0, uncoupled = streams - coupled - lfe, normal = 2 * coupled + uncoupled;
            // each channel but that of low frequencies gets enough for the energies of its bands
            int channelOffset = 40 * Math.Max(50, fs / frameSize);
            int bitrate = _bitrate == OpusEncoderGpu.BitrateAuto ? normal * (channelOffset + fs + 10000) + 8000 * lfe
                : _bitrate == OpusEncoderGpu.BitrateMax ? normal * 300000 + lfe * 128000 : _bitrate;
            int lfeOffset = Math.Min(bitrate / 20, 3000) + 15 * Math.Max(50, fs / frameSize);
            // what a stream needs whether it is stereo or not
            int streamOffset = Math.Clamp((bitrate - channelOffset * normal - lfeOffset * lfe) / normal / 2, 0, 20000);
            const int CoupledRatio = 512, LfeRatio = 32;                                     // Q8, of a mono stream
            int total = (uncoupled << 8) + CoupledRatio * coupled + lfe * LfeRatio;
            int channelRate = (int)(256L * (bitrate - lfeOffset * lfe - streamOffset * (coupled + uncoupled) - channelOffset * normal) / total);
            for (int s = 0; s < streams; s++)
                rate[s] = s < coupled ? 2 * channelOffset + Math.Max(0, streamOffset + (channelRate * CoupledRatio >> 8))
                    : s != _lfeStream ? channelOffset + Math.Max(0, streamOffset + channelRate)
                    : Math.Max(0, lfeOffset + (channelRate * LfeRatio >> 8));
        }
        for (int s = 0; s < streams; s++) rate[s] = Math.Max(rate[s], 500);
        return rate;
    }

    // ---- kernels ----

    // opus_copy_channel_in_short: one thread a sample of a stream's input
    private static void TakeKernel(Index1D i, ArrayView<short> pcm, ArrayView<short> input, int channels, int width, int first, int second)
    {
        int n = i, sample = n / width;
        input[n] = pcm[sample * channels + (n == sample * width ? first : second)];
    }

    // mapping_matrix_multiply_channel_in_short: one thread a sample of a stream's input
    private static void MixKernel(Index1D i, ArrayView<short> pcm, ArrayView<short> input, ArrayView<int> mixing, int channels, int width, int first, int second)
    {
        int n = i, sample = n / width, row = n == sample * width ? first : second, sum = 0;
        for (int c = 0; c < channels; c++) sum += (mixing[row * channels + c] * pcm[sample * channels + c]) >> 8;
        input[n] = (short)((sum + 64) >> 7);
    }

    /// <summary>The first half of surround_analysis, one thread a channel: the energy of its bands (for more than 20 ms the most of any 20 ms), spread over the bands beside them.
    /// <paramref name="order"/> has four bits for where the input has each channel.</summary>
    private static void SurroundAnalysisKernel(Index1D channel, ArrayView<short> pcm, ArrayView<int> state, ArrayView<int> work, ArrayView<int> bandLogE, CeltModeGpu mode, int samples,
        int channels, int order, int upsample)
    {
        int c = channel, frameSize = samples * upsample, freqSize = CeltOps.IMIN(960, frameSize), lm = 0;
        while (lm < 3 && 120 << lm != frameSize) lm++;
        int memory = c * SurroundStateInts, inAt = c * SurroundWorkInts, freqAt = inAt + MaxFrame + Overlap, bandsAt = freqAt + 960, mostAt = bandsAt + Nb, scratch = mostAt + Nb;
        for (int i = 0; i < Overlap; i++) work[inAt + i] = state[memory + i];
        CeltEncoderAnalysisGpu.Preemphasis(pcm, order >> 4 * c & 15, channels, work, inAt + Overlap, frameSize, upsample, state, memory + Overlap);
        for (int i = 0; i < Nb; i++) work[mostAt + i] = 0;
        for (int at = 0; at < frameSize; at += freqSize)
        {
            CeltEncoderAnalysisGpu.ComputeMdcts(mode, 0, work, inAt + at, freqAt, 1, 1, lm, upsample, scratch);
            CeltEncoderAnalysisGpu.ComputeBandEnergies(mode, work, freqAt, work, bandsAt, Nb, 1, lm);
            for (int i = 0; i < Nb; i++) work[mostAt + i] = CeltOps.IMAX(work[mostAt + i], work[bandsAt + i]);
        }
        int e = Nb * c;
        CeltEncoderAnalysisGpu.Amp2Log2(mode, Nb, Nb, work, mostAt, bandLogE, e, 1);
        // -6 dB a band upwards, -12 dB a band downwards
        for (int i = 1; i < Nb; i++) bandLogE[e + i] = CeltOps.S16(CeltOps.IMAX(bandLogE[e + i], bandLogE[e + i - 1] - 1024));
        for (int i = Nb - 2; i >= 0; i--) bandLogE[e + i] = CeltOps.S16(CeltOps.IMAX(bandLogE[e + i], bandLogE[e + i + 1] - 2048));
        for (int i = 0; i < Overlap; i++) state[memory + i] = work[inAt + frameSize + i];
    }

    /// <summary>The second half of surround_analysis, one thread a band: what all channels together mask on the left and on the right (in the centre: the lesser of the two), then for each
    /// channel how far it is above that. <paramref name="positions"/> has two bits for the place of each channel.</summary>
    private static void SurroundMaskKernel(Index1D band, ArrayView<int> bandLogE, int channels, int positions, int offset)
    {
        int b = band, left = -28672, right = -28672;                                         // -QCONST16(28.f, DB_SHIFT)
        for (int c = 0; c < channels; c++)
        {
            int place = positions >> 2 * c & 3, energy = bandLogE[Nb * c + b];
            if (place == 2) energy = CeltOps.S16(energy - 512);
            if (place is 1 or 2) left = LogSum(left, energy);
            if (place is 2 or 3) right = LogSum(right, energy);
        }
        int centre = CeltOps.IMIN(left, right);
        for (int c = 0; c < channels; c++)
        {
            int place = positions >> 2 * c & 3, mask = place == 1 ? left : place == 2 ? centre : right;
            bandLogE[Nb * c + b] = place == 0 ? 0 : CeltOps.S16(bandLogE[Nb * c + b] - CeltOps.S16(mask + offset));
        }
    }

    // logSum: about log2(2^a + 2^b), DB_SHIFT
    private static int LogSum(int a, int b)
    {
        int most = CeltOps.IMAX(a, b), diff = most - CeltOps.IMIN(a, b);
        if (diff >= 8192) return most;
        int low = diff >> 9, part = diff - (low << 9) << 6, from = LogSumStep(low);
        return CeltOps.S16(most + from + (part * (LogSumStep(low + 1) - from) >> 15));
    }

    private static int LogSumStep(int i) => i switch { 0 => 512, 1 => 300, 2 => 165, 3 => 87, 4 => 45, 5 => 23, 6 => 11, 7 => 6, 8 => 3, _ => 0 };

    // OPUS_SET_ENERGY_MASK: the bands of a stream's one or two channels into its encoder's work
    private static void MaskToStreamKernel(Index1D i, ArrayView<int> bandLogE, ArrayView<int> work, int left, int right)
    {
        int n = i;
        work[CeltEncoderGpu.WMask + n] = bandLogE[n < Nb ? Nb * left + n : Nb * right + n - Nb];
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var s in _streams) s.Dispose();
        _input.Dispose();
        _packet.Dispose();
        _length.Dispose();
        _mixing?.Dispose();
        _surroundState?.Dispose();
        _surroundWork?.Dispose();
        _bandLogE?.Dispose();
        _modeBuffer?.Dispose();
    }
}
