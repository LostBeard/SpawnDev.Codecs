// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Host orchestrator for the SILK per-frame decode pipeline. Mirror of
// CPU SilkDecodeFrame.Decode.
//
// Currently implements **Phase A**: Indices + Pulses (range-coded
// bitstream consumption). The range decoder state crosses the two
// kernel dispatches via a 1-element `ArrayView<OpusRangeDecoderGpuState>`
// buffer, exercising cross-kernel state visibility.
//
// Phase B (Parameters dequant + DecodeCore synthesis + state shift +
// scalar state update) lives in a follow-up commit once Phase A is
// validated bit-exact. Splitting the work this way keeps each
// orchestrator increment testable: Phase A's correctness can be checked
// by comparing the decoded indices + pulses against a CPU oracle that
// drives `SilkIndicesDecoder.Decode` + `SilkPulsesDecoder.Decode` on the
// same bitstream.
//
// Multi-kernel host orchestration matches the SpawnDev codec pattern
// (Vorbis v2, etc.). Each kernel runs as a single thread (sequential
// per-stream entropy decode); cross-stream parallelism happens across
// channels in higher-level orchestration. Every launch covers ONE SILK
// frame (at most 20 ms at 16 kHz: 320 samples, 20 shell blocks, LPC order
// <= 16), so its serial work is bounded by the format, never by the
// stream. The tables + scratch reach the kernels as one buffer per element
// type plus offsets (SilkIndicesInputs, SilkPulsesInputs, ...): at most 7
// storage bindings per kernel.
//
// Upstream Copyright (c) 2006-2011 Skype Limited. BSD 3-Clause.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

/// <summary>
/// Host orchestrator for SILK per-frame decode (Phase A: indices +
/// pulses; Phase B pending). Owns 5 kernel handles and
/// dispatches them in sequence over GPU-resident buffers.
/// </summary>
public sealed class SilkDecodeFrameGpuOrchestrator : IDisposable
{
    private readonly Accelerator _accelerator;

    // Kernels load on first use: awaited by WarmUpAsync (each compile yields to the browser's event loop first); the
    // synchronous Decode* methods load the ones they launch synchronously when nothing has loaded them yet.
    private Action<
        Index1D,
        ArrayView<byte>, int, int,
        SilkIndicesInputs,
        SilkIndicesScalars,
        ArrayView<OpusRangeDecoderGpuState>,
        ArrayView<int>>? _indicesKernel;

    private Action<
        Index1D,
        ArrayView<byte>, int, int,
        SilkPulsesInputs,
        ArrayView<int>,
        int,
        ArrayView<OpusRangeDecoderGpuState>,
        ArrayView<short>>? _pulsesKernel;

    private Action<
        Index1D,
        ArrayView<int>,
        SilkParametersInputs,
        SilkParametersState,
        SilkParametersScalars,
        ArrayView<int>,
        ArrayView<short>>? _parametersKernel;

    private Action<
        Index1D,
        SilkDecodeCoreInputs,
        SilkDecodeCoreScalars>? _decodeCoreKernel;

    private Action<
        Index1D,
        ArrayView<short>,
        int, int,
        int, int>? _finalizeKernel;

    private Task? _kernelsLoad;

    /// <summary>An orchestrator bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public SilkDecodeFrameGpuOrchestrator(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
    }

    /// <summary>
    /// Compile and load the 5 phase kernels, awaited (on browser backends each compile yields to the event loop first and
    /// WebGPU builds its pipelines asynchronously). Call it early in a browser, before the synchronous Decode* methods,
    /// which would otherwise compile on the page's thread.
    /// </summary>
    public Task WarmUpAsync()
    {
        if (_indicesKernel != null && _pulsesKernel != null && _parametersKernel != null && _decodeCoreKernel != null &&
            _finalizeKernel != null)
            return Task.CompletedTask;
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    // Each kernel a synchronous call has not loaded meanwhile.
    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        // (??= after the wait: a synchronous call may have loaded the kernel meanwhile)
        await KernelLoadBatch.TogetherAsync(a,
            async () =>
            {
                var kernel = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D,
                    ArrayView<byte>, int, int,
                    SilkIndicesInputs,
                    SilkIndicesScalars,
                    ArrayView<OpusRangeDecoderGpuState>,
                    ArrayView<int>>(SilkFrameIndicesKernel);
                _indicesKernel ??= kernel;
            },
            async () =>
            {
                var kernel = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D,
                    ArrayView<byte>, int, int,
                    SilkPulsesInputs,
                    ArrayView<int>,
                    int,
                    ArrayView<OpusRangeDecoderGpuState>,
                    ArrayView<short>>(SilkFramePulsesKernel);
                _pulsesKernel ??= kernel;
            },
            async () =>
            {
                var kernel = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D,
                    ArrayView<int>,
                    SilkParametersInputs,
                    SilkParametersState,
                    SilkParametersScalars,
                    ArrayView<int>,
                    ArrayView<short>>(SilkFrameParametersKernel);
                _parametersKernel ??= kernel;
            },
            async () =>
            {
                var kernel = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D,
                    SilkDecodeCoreInputs,
                    SilkDecodeCoreScalars>(SilkFrameDecodeCoreKernel);
                _decodeCoreKernel ??= kernel;
            },
            async () =>
            {
                var kernel = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D,
                    ArrayView<short>,
                    int, int,
                    int, int>(SilkFrameFinalizeKernel);
                _finalizeKernel ??= kernel;
            });
    }

    // The launchers of the synchronous methods: each loads synchronously when nothing has loaded it.
    private Action<Index1D, ArrayView<byte>, int, int, SilkIndicesInputs, SilkIndicesScalars, ArrayView<OpusRangeDecoderGpuState>, ArrayView<int>> IndicesLauncher
        => _indicesKernel ??= KernelLoadBatch.Run(_accelerator, () => _accelerator.LoadAutoGroupedStreamKernel<
            Index1D,
            ArrayView<byte>, int, int,
            SilkIndicesInputs,
            SilkIndicesScalars,
            ArrayView<OpusRangeDecoderGpuState>,
            ArrayView<int>>(SilkFrameIndicesKernel));

    private Action<Index1D, ArrayView<byte>, int, int, SilkPulsesInputs, ArrayView<int>, int, ArrayView<OpusRangeDecoderGpuState>, ArrayView<short>> PulsesLauncher
        => _pulsesKernel ??= KernelLoadBatch.Run(_accelerator, () => _accelerator.LoadAutoGroupedStreamKernel<
            Index1D,
            ArrayView<byte>, int, int,
            SilkPulsesInputs,
            ArrayView<int>,
            int,
            ArrayView<OpusRangeDecoderGpuState>,
            ArrayView<short>>(SilkFramePulsesKernel));

    private Action<Index1D, ArrayView<int>, SilkParametersInputs, SilkParametersState, SilkParametersScalars, ArrayView<int>, ArrayView<short>> ParametersLauncher
        => _parametersKernel ??= KernelLoadBatch.Run(_accelerator, () => _accelerator.LoadAutoGroupedStreamKernel<
            Index1D,
            ArrayView<int>,
            SilkParametersInputs,
            SilkParametersState,
            SilkParametersScalars,
            ArrayView<int>,
            ArrayView<short>>(SilkFrameParametersKernel));

    private Action<Index1D, SilkDecodeCoreInputs, SilkDecodeCoreScalars> DecodeCoreLauncher
        => _decodeCoreKernel ??= KernelLoadBatch.Run(_accelerator, () => _accelerator.LoadAutoGroupedStreamKernel<
            Index1D,
            SilkDecodeCoreInputs,
            SilkDecodeCoreScalars>(SilkFrameDecodeCoreKernel));

    private Action<Index1D, ArrayView<short>, int, int, int, int> FinalizeLauncher
        => _finalizeKernel ??= KernelLoadBatch.Run(_accelerator, () => _accelerator.LoadAutoGroupedStreamKernel<
            Index1D,
            ArrayView<short>,
            int, int,
            int, int>(SilkFrameFinalizeKernel));

    /// <summary>
    /// Phase A: dispatch the indices + pulses decode. Range decoder state
    /// is initialized in <paramref name="stateBuf"/>[0] and threaded through
    /// the 2 dispatches; on return <paramref name="indicesOut"/> holds the
    /// decoded indices (per <see cref="SilkDecodedIndicesLayout"/>) and
    /// <paramref name="pulsesOut"/> holds the decoded pulse train.
    /// </summary>
    public void DecodeIndicesAndPulses(
        ArrayView<byte> packet, int packetStart, int packetStorage,
        SilkIndicesInputs indicesInputs,
        SilkIndicesScalars indicesScalars,
        SilkPulsesInputs pulsesInputs,
        int frameLength,
        ArrayView<OpusRangeDecoderGpuState> stateBuf,
        ArrayView<int> indicesOut,
        ArrayView<short> pulsesOut)
    {
        // IndicesAdapterKernel inits state from packet at the start of the
        // first dispatch, so a separate InitStateKernel is unnecessary.
        IndicesLauncher(1, packet, packetStart, packetStorage,
            indicesInputs, indicesScalars, stateBuf, indicesOut);
        PulsesLauncher(1, packet, packetStart, packetStorage,
            pulsesInputs, indicesOut, frameLength, stateBuf, pulsesOut);
    }

    /// <summary>
    /// Phase A + P: dispatch indices + pulses + parameters dequant. Same as
    /// <see cref="DecodeIndicesAndPulses"/> followed by a parameters kernel
    /// that reads the indices buffer and writes <paramref name="paramsIntOut"/> +
    /// <paramref name="paramsShortOut"/> per <see cref="SilkDecodedParametersLayout"/>.
    /// </summary>
    public void DecodeIndicesPulsesAndParameters(
        ArrayView<byte> packet, int packetStart, int packetStorage,
        SilkIndicesInputs indicesInputs,
        SilkIndicesScalars indicesScalars,
        SilkPulsesInputs pulsesInputs,
        int frameLength,
        SilkParametersInputs parametersInputs,
        SilkParametersState parametersState,
        SilkParametersScalars parametersScalars,
        ArrayView<OpusRangeDecoderGpuState> stateBuf,
        ArrayView<int> indicesOut,
        ArrayView<short> pulsesOut,
        ArrayView<int> paramsIntOut,
        ArrayView<short> paramsShortOut)
    {
        DecodeIndicesAndPulses(
            packet, packetStart, packetStorage,
            indicesInputs, indicesScalars, pulsesInputs,
            frameLength, stateBuf, indicesOut, pulsesOut);
        ParametersLauncher(1,
            indicesOut, parametersInputs, parametersState, parametersScalars,
            paramsIntOut, paramsShortOut);
    }

    /// <summary>
    /// Phase A + P + C: full SILK frame decode bitstream-to-PCM. Composes
    /// indices + pulses + parameters + synthesis (decode_core) into one
    /// orchestration. Mirrors the bulk of CPU
    /// <c>SilkDecodeFrame.Decode</c>; the OutBuf shift + scalar state
    /// updates that follow synthesis live in a separate kernel/finalizer
    /// step (caller's responsibility, or future Phase F).
    ///
    /// All buffers + scalars are GPU-resident (cardinal rule). The decode
    /// core kernel reads gainsQ16 + pitchL from <paramref name="paramsIntOut"/>,
    /// reads predCoefQ12 + ltpCoefQ14 + ltpScaleQ14 from <paramref name="paramsShortOut"/>,
    /// reads pulses from <paramref name="pulsesOut"/>, and writes PCM to the
    /// orchestrator-internal XqOut view inside
    /// <paramref name="decodeCoreInputs"/>.
    /// </summary>
    public void DecodeFullFrame(
        ArrayView<byte> packet, int packetStart, int packetStorage,
        SilkIndicesInputs indicesInputs,
        SilkIndicesScalars indicesScalars,
        SilkPulsesInputs pulsesInputs,
        int frameLength,
        SilkParametersInputs parametersInputs,
        SilkParametersState parametersState,
        SilkParametersScalars parametersScalars,
        SilkDecodeCoreInputs decodeCoreInputs,
        int signalType, int quantOffsetType, int seed,
        int lpcOrder, int nbSubfr, int subfrLength, int ltpMemLength,
        int nlsfInterpEnabled,
        ArrayView<OpusRangeDecoderGpuState> stateBuf,
        ArrayView<int> indicesOut,
        ArrayView<short> pulsesOut,
        ArrayView<int> paramsIntOut,
        ArrayView<short> paramsShortOut)
    {
        DecodeIndicesPulsesAndParameters(
            packet, packetStart, packetStorage,
            indicesInputs, indicesScalars,
            pulsesInputs, frameLength,
            parametersInputs, parametersState, parametersScalars,
            stateBuf, indicesOut, pulsesOut, paramsIntOut, paramsShortOut);

        var decodeCoreScalars = new SilkDecodeCoreScalars
        {
            SignalType = signalType,
            QuantOffsetType = quantOffsetType,
            Seed = seed,
            LpcOrder = lpcOrder,
            NbSubfr = nbSubfr,
            SubfrLength = subfrLength,
            FrameLength = frameLength,
            LtpMemLength = ltpMemLength,
            // LtpScaleQ14 is read from the parameters (inputs.ParamsShort) by the kernel adapter.
            LtpScaleQ14 = 0,
            NlsfInterpEnabled = nlsfInterpEnabled,
        };
        // The core reads exactly what the parameters stage just wrote. Those views travel ONLY inside the inputs struct:
        // passing paramsShortOut as its own argument as well bound one buffer to two read_write slots, which WebGPU
        // rejects ("Storage buffer aliasing detected in kernel 'Kernel_SilkFrameDecodeCoreKernel'").
        decodeCoreInputs.ParamsShort = paramsShortOut;
        decodeCoreInputs.ParamsInt = paramsIntOut;
        DecodeCoreLauncher(1, decodeCoreInputs, decodeCoreScalars);
    }

    /// <summary>
    /// Phase A + P + C + F: full SILK frame decode with finalize.
    /// Same as <see cref="DecodeFullFrame"/> but also runs the OutBuf
    /// shift kernel afterward, leaving <paramref name="decodeCoreInputs"/>'s
    /// OutBufInOut in the post-decode-frame layout: history shifted left
    /// by frameLength, with the freshly-decoded xq stamped into the tail
    /// at <c>OutBufInOut[ltpMemLength - frameLength..ltpMemLength)</c>.
    /// This is the state the next frame's decode_core sees as LTP history.
    /// </summary>
    public void DecodeFullFrameWithFinalize(
        ArrayView<byte> packet, int packetStart, int packetStorage,
        SilkIndicesInputs indicesInputs,
        SilkIndicesScalars indicesScalars,
        SilkPulsesInputs pulsesInputs,
        int frameLength,
        SilkParametersInputs parametersInputs,
        SilkParametersState parametersState,
        SilkParametersScalars parametersScalars,
        SilkDecodeCoreInputs decodeCoreInputs,
        int signalType, int quantOffsetType, int seed,
        int lpcOrder, int nbSubfr, int subfrLength, int ltpMemLength,
        int nlsfInterpEnabled,
        ArrayView<OpusRangeDecoderGpuState> stateBuf,
        ArrayView<int> indicesOut,
        ArrayView<short> pulsesOut,
        ArrayView<int> paramsIntOut,
        ArrayView<short> paramsShortOut)
    {
        DecodeFullFrame(
            packet, packetStart, packetStorage,
            indicesInputs, indicesScalars,
            pulsesInputs, frameLength,
            parametersInputs, parametersState, parametersScalars,
            decodeCoreInputs,
            signalType, quantOffsetType, seed,
            lpcOrder, nbSubfr, subfrLength, ltpMemLength,
            nlsfInterpEnabled,
            stateBuf, indicesOut, pulsesOut, paramsIntOut, paramsShortOut);
        FinalizeLauncher(1,
            decodeCoreInputs.Shorts, decodeCoreInputs.OutBufInOutAt, decodeCoreInputs.XqOutAt,
            ltpMemLength, frameLength);
    }

    /// <summary>Release.</summary>
    public void Dispose() { /* auto-grouped kernels owned by accelerator */ }

    // -------- Kernel bodies --------

    /// <summary>Phase A.1: init the range-decoder state from the packet
    /// bytes, call <see cref="SilkIndicesDecoderGpu.Decode"/>, save state
    /// to <paramref name="stateBuf"/>[0]. Init is folded in here (vs a
    /// separate InitStateKernel dispatch) to keep the orchestrator's kernel
    /// count down on backends with cold-start compile pressure.</summary>
    private static void SilkFrameIndicesKernel(
        Index1D _,
        ArrayView<byte> packet, int packetStart, int packetStorage,
        SilkIndicesInputs inputs,
        SilkIndicesScalars scalars,
        ArrayView<OpusRangeDecoderGpuState> stateBuf,
        ArrayView<int> indicesOut)
    {
        var state = OpusRangeDecoderGpu.Init(packet, packetStart, (uint)packetStorage);
        SilkIndicesDecoderGpu.Decode(
            ref state, packet, packetStart, (uint)packetStorage,
            inputs,
            scalars.NVectors, scalars.Order, scalars.NbSubfr, scalars.FsKHz,
            scalars.VadFlag, scalars.DecodeLbrr, scalars.Conditional,
            scalars.PrevLagIndex, scalars.PrevSignalTypeWasVoiced,
            scalars.FirstFrameAfterReset,
            indicesOut, 0);
        stateBuf[0] = state;
    }

    /// <summary>Phase F: finalize-frame state slide. Mirrors CPU
    /// SilkDecodeFrame.Decode's outBuf rotation:
    ///   outBuf[frameLength..ltpMemLength) -> outBuf[0..mvLen)
    ///   xq[0..frameLength)               -> outBuf[mvLen..ltpMemLength)
    /// where mvLen = ltpMemLength - frameLength. Single-thread kernel.</summary>
    private static void SilkFrameFinalizeKernel(
        Index1D _,
        ArrayView<short> shorts,
        int outBufAt, int xqAt,
        int ltpMemLength, int frameLength)
    {
        int mvLen = ltpMemLength - frameLength;
        // Slide history left.
        for (int i = 0; i < mvLen; i++)
            shorts[outBufAt + i] = shorts[outBufAt + frameLength + i];
        // Stamp freshly-decoded xq into the tail.
        for (int i = 0; i < frameLength; i++)
            shorts[outBufAt + mvLen + i] = shorts[xqAt + i];
    }

    /// <summary>Phase C: read per-frame parameters from the
    /// SilkDecodedParametersLayout buffers, populate the SilkDecodeCoreInputs
    /// scalar fields that came from those parameter buffers (gainsQ16,
    /// predCoefQ12, etc. are already wired as ArrayView fields on the
    /// inputs struct), and call <see cref="SilkDecodeCoreGpu.Decode"/>.
    /// LtpScaleQ14 is read from the short parameter output and pushed into
    /// the local scalars copy used by the synthesis chain.</summary>
    private static void SilkFrameDecodeCoreKernel(
        Index1D _,
        SilkDecodeCoreInputs inputs,
        SilkDecodeCoreScalars scalars)
    {
        // Pull the scalar LTP scale Q14 out of the short parameter buffer and
        // patch it into the local scalars (host code pre-zeroed it).
        var localScalars = scalars;
        localScalars.LtpScaleQ14 = inputs.ParamsShort[SilkDecodedParametersLayout.ShortLtpScaleQ14Offset];
        SilkDecodeCoreGpu.Decode(inputs, localScalars);
    }

    /// <summary>Phase P: dequantize per-frame parameters from the
    /// <paramref name="indicesIn"/> buffer. No range-decoder state crosses;
    /// pure data-flow kernel that reads indices and writes parameters.</summary>
    private static void SilkFrameParametersKernel(
        Index1D _,
        ArrayView<int> indicesIn,
        SilkParametersInputs inputs,
        SilkParametersState state,
        SilkParametersScalars scalars,
        ArrayView<int> intOut,
        ArrayView<short> shortOut)
    {
        SilkParametersDecoderGpu.Decode(
            indicesIn, 0,
            inputs, scalars.ContourCbSize,
            state,
            scalars.QuantStepSizeQ16,
            scalars.Order, scalars.NbSubfr, scalars.FsKHz, scalars.Conditional,
            intOut, 0,
            shortOut, 0);
    }

    /// <summary>Phase A.2: load state from buffer, read SignalType +
    /// QuantOffsetType from the indices buffer, call
    /// <see cref="SilkPulsesDecoderGpu.Decode"/>, save state back.</summary>
    private static void SilkFramePulsesKernel(
        Index1D _,
        ArrayView<byte> packet, int packetStart, int packetStorage,
        SilkPulsesInputs inputs,
        ArrayView<int> indicesIn,
        int frameLength,
        ArrayView<OpusRangeDecoderGpuState> stateBuf,
        ArrayView<short> pulsesOut)
    {
        var state = stateBuf[0];
        int signalType = indicesIn[SilkDecodedIndicesLayout.SignalTypeOffset];
        int quantOffsetType = indicesIn[SilkDecodedIndicesLayout.QuantOffsetTypeOffset];
        SilkPulsesDecoderGpu.Decode(
            ref state, packet, packetStart, (uint)packetStorage,
            inputs,
            signalType, quantOffsetType, frameLength,
            pulsesOut, 0);
        stateBuf[0] = state;
    }
}
