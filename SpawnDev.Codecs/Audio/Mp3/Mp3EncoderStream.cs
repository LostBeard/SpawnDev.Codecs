// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// An MP3 file of a sound that comes in parts (Mp3EncoderGpu.OpenStreamAsync), constant bit rate.
//
// Each part goes behind the samples that are still needed, and the encoder's stages run over a run of frames that begins a
// few before the first new one (the filters and the block types look back, main data goes into earlier frames' unused
// bytes) and ends some after the last that can be finished (block types look at the next attack, the bit reservoir's plan
// at the next 7 frames). Everything a frame gets depends on the sound up to there and on nothing else, so the file is the
// same however the sound was divided. Without the bit reservoir it is also the one that EncodeAsync makes of the whole
// sound; with it, that one knows the mean frame of the whole sound beforehand, and this one that of the frames so far.

using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using K = SpawnDev.Codecs.Audio.Mp3.Mp3EncodeKernels;

namespace SpawnDev.Codecs.Audio.Mp3;

/// <summary>
/// An MP3 file of a sound that comes in parts, such as speech while it is being made, or one too long to be in memory at once (<see cref="Mp3EncoderGpu.OpenStreamAsync"/>). The parts may have
/// any length and different ones, and the file does not depend on them. Every call returns the frames that are finished, to be written one after the other; those of about the last 14 frames of
/// sound (a third of a second) come with later parts, and the rest with <see cref="FinishAsync"/>. A part and the working memory stay on the accelerator; only finished frames leave it.
/// <para>
/// What comes before the frames in a file is known at the end: the tag and the Info frame, which players need to show the length and to leave out the encoder's silence at both ends. Either keep
/// <see cref="OpeningLength"/> bytes free at the start and write <see cref="Opening"/> there after <see cref="FinishAsync"/>, or put it before the frames when they are put together, or leave it
/// out: the frames alone play too, as when they are sent while the sound is made.
/// </para>
/// </summary>
public sealed class Mp3EncoderStream : IDisposable
{
    /// <summary>The most frames of new sound that go through the encoder together; longer parts are divided.</summary>
    internal int FramesPerRun = 512;

    private readonly Mp3EncoderGpu _encoder;
    private readonly Accelerator _accelerator;
    private readonly Mp3EncoderGpu.Plan _plan;
    private readonly int _history;      // frames before the first new one that a run begins with
    private readonly byte[] _tag;
    private readonly MemoryBuffer1D<long, Stride1D.Dense> _budget, _mainData;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _crc, _crcPart;
    private readonly StageBuffer<byte> _result;
    private StageBuffer<float> _pcm, _pcmNext;       // the run's samples, and those of the next
    private StageBuffer<byte> _frames, _framesNext;  // the run's frames, and those of the next
    private Mp3EncoderGpu.FrameWork? _work;

    private long _samples;       // of each channel so far
    private long _next;          // the first frame that is not encoded yet
    private long _start;         // the first frame that has not been handed out: the next run's first
    private long _pcmStart, _framesStart;   // the frames that _pcm and _frames begin with
    private bool _busy, _failed, _disposed;

    internal Mp3EncoderStream(Mp3EncoderGpu encoder, Accelerator accelerator, Mp3EncoderGpu.Plan plan)
    {
        (_encoder, _accelerator, _plan) = (encoder, accelerator, plan);
        // the block types look two granules back, their attacks and the filters two more; main data goes back MaxBack bytes, into frames of at least this many
        int area = Math.Max(1, (int)(plan.Num / plan.SampleRate) - 4 - plan.SideBytes);
        _history = Math.Max(4 / plan.GranulesPerFrame, (plan.MaxBack + area - 1) / area);
        _tag = plan.Options.WriteId3 ? Mp3EncoderGpu.Id3Tag(plan.Options) : System.Array.Empty<byte>();
        _budget = accelerator.Allocate1D<long>(K.BudgetLongs);
        _mainData = accelerator.Allocate1D<long>(1);
        _crc = accelerator.Allocate1D<int>(1);
        _crcPart = accelerator.Allocate1D<int>(1);
        _budget.MemSetToZero();
        _mainData.MemSetToZero();
        _crc.MemSetToZero();
        (_pcm, _pcmNext) = (new(accelerator), new(accelerator));
        (_frames, _framesNext, _result) = (new(accelerator), new(accelerator), new(accelerator));
    }

    /// <summary>Channels of the sound (1 or 2).</summary>
    public int Channels => _plan.Channels;

    /// <summary>Samples of each channel a second.</summary>
    public int SampleRate => _plan.SampleRate;

    /// <summary>Samples of each channel handed over so far.</summary>
    public long Samples => _samples;

    /// <summary>Bytes of <see cref="Opening"/>, known from the start.</summary>
    public int OpeningLength => _tag.Length + _plan.InfoBytes;

    /// <summary>
    /// What goes before the frames in a file: the ID3 tag (<see cref="Mp3EncodeOptions.WriteId3"/>) and the Info frame (<see cref="Mp3EncodeOptions.WriteInfoFrame"/>). null until
    /// <see cref="FinishAsync"/> has run.
    /// </summary>
    public byte[]? Opening { get; private set; }

    /// <summary>The next part of the sound: interleaved float samples (full scale +-1) on the accelerator, whole ones of every channel. Returns the frames that are finished (often none after a short part).</summary>
    public async Task<byte[]> EncodeAsync(ArrayView<float> part) => await ToBytesAsync(await EncodePartAsync(part, false));

    /// <summary>The next part of the sound from the host.</summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<float> part)
    {
        using var view = _accelerator.Allocate1D<float>(Math.Max(1, part.Length));
        if (part.Length > 0) view.View.SubView(0, part.Length).CopyFromCPU(ref MemoryMarshal.GetReference(part.Span), part.Length);
        return await EncodeAsync(view.View.SubView(0, part.Length));
    }

    /// <summary>As <see cref="EncodeAsync(ArrayView{float})"/>, with the frames in a new JS array that never enters the .NET heap; the caller disposes it.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeToUint8ArrayAsync(ArrayView<float> part) => await ToUint8ArrayAsync(await EncodePartAsync(part, false));

    /// <summary>The sound is over: returns the frames that are left. <see cref="Opening"/> is there from now on.</summary>
    public async Task<byte[]> FinishAsync() => await ToBytesAsync(await EncodePartAsync(default, true));

    /// <summary>As <see cref="FinishAsync"/>, with the frames in a new JS array that never enters the .NET heap; the caller disposes it.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> FinishToUint8ArrayAsync() => await ToUint8ArrayAsync(await EncodePartAsync(default, true));

    // (after the part is encoded: that may have replaced the result's buffer)
    private Task<byte[]> ToBytesAsync(long bytes) => bytes == 0 ? Task.FromResult(System.Array.Empty<byte>()) : DeviceTransfer.DownloadAsync(_result.View, bytes);

    [SupportedOSPlatform("browser")]
    private async Task<Uint8Array> ToUint8ArrayAsync(long bytes) => bytes == 0 ? new Uint8Array(0) : await DeviceTransfer.DownloadUint8ArrayAsync(_result.View, bytes);

    /// <summary>
    /// Frames that so many samples are enough for: the last one's plan looks at the <see cref="K.FramesAhead"/> after it, whose block types look at the attacks of two more granules, and an
    /// attack in a granule may be found up to 192 samples behind its start.
    /// </summary>
    private long Ready(long samples) => Math.Max(0, (samples - 768) / _plan.FrameSamples - K.FramesAhead);

    /// <summary>Takes a part, and with <paramref name="last"/> the end of the sound; the finished frames are in the result's buffer. Returns their bytes.</summary>
    private async Task<long> EncodePartAsync(ArrayView<float> part, bool last)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_busy) throw new InvalidOperationException("The part before is still being encoded: await it first.");
        if (_failed) throw new InvalidOperationException("An earlier part could not be encoded, so the file cannot go on.");
        if (Opening is not null) throw new InvalidOperationException("The stream is finished.");
        if (part.Length % Channels != 0) throw new ArgumentException($"A part has whole samples of all {Channels} channels, not {part.Length} values.", nameof(part));
        _busy = true;
        try
        {
            long samples = part.Length / Channels, total = _samples + samples, first = _start;
            long end = last ? _plan.Frames(total) : Math.Max(_start, Ready(total) - _history);
            long bytes = _plan.Offset(end) - _plan.Offset(first), most = (long)FramesPerRun * _plan.FrameSamples;
            _result.Ensure(bytes);
            for (long at = 0; at < samples || (last && at == 0); at += most)
            {
                long take = Math.Min(most, samples - at);
                await EncodeRunAsync(take == 0 ? default : part.SubView(at * Channels, take * Channels), take, last && at + take == samples, first);
            }
            if (_plan.InfoBytes > 0 && bytes > 0) await _encoder.AppendCrcAsync(_result.View, bytes, _crc.View, _crcPart.View);
            if (last) Opening = await OpeningAsync();
            await _accelerator.SynchronizeAsync();   // the caller's part is his again
            return bytes;
        }
        catch
        {
            _failed = true;
            throw;
        }
        finally
        {
            _busy = false;
        }
    }

    /// <summary>
    /// One run: <paramref name="take"/> more samples, and the frames that they finish. Those that no later one can reach into go into the result, whose first frame is
    /// <paramref name="resultStart"/>.
    /// </summary>
    private async Task EncodeRunAsync(ArrayView<float> part, long take, bool end, long resultStart)
    {
        var p = _plan;
        // what is still needed of the samples goes to the front of the other buffer, the new ones behind it
        long held = (_samples - _start * p.FrameSamples) * Channels, from = (_start - _pcmStart) * p.FrameSamples * Channels;
        var pcm = _pcmNext.Ensure(held + take * Channels);
        if (held > 0) pcm.SubView(0, held).CopyFrom(_pcm.View.SubView(from, held));
        if (take > 0) ((ArrayView<float>)pcm).SubView(held, take * Channels).CopyFrom(part);
        (_pcm, _pcmNext) = (_pcmNext, _pcm);
        _pcmStart = _start;
        _samples += take;
        long ready = end ? p.Frames(_samples) : Ready(_samples);
        if (ready > _next)
        {
            int run = (int)((end ? ready : ready + K.FramesAhead) - _start), firstNew = (int)(_next - _start), to = (int)(ready - _start);
            if (_work is null || _work.Capacity < run)
            {
                _work?.Dispose();
                _work = null;
                _work = new Mp3EncoderGpu.FrameWork(_encoder, p, run);
            }
            var w = _work;
            await w.AnalyzeAsync(pcm, _samples - _start * p.FrameSamples, run, firstNew, end ? 0 : 2);
            await w.LayOutAsync(_start, 0);
            if (p.MaxBack > 0) await w.BudgetAsync(_budget.View, _start, firstNew, to);
            await w.QuantizeAsync(firstNew, to, 0);
            await w.PackAsync(firstNew, to);

            // the frames that later main data may still go into, then the new ones
            long at = p.Offset(_start), before = at - p.Offset(_framesStart), carried = p.Offset(_next) - at;
            var frames = _framesNext.Ensure(p.Offset(ready) - at);
            frames.MemSetToZero();
            if (carried > 0) await _encoder.MoveBytesAsync(_frames.View, frames, before, 0, carried, w.Pacer);
            await w.WriteAsync(frames, _mainData.View, firstNew, to, before - (_start - _framesStart) * (4 + p.SideBytes));
            (_frames, _framesNext) = (_framesNext, _frames);
            _framesStart = _start;
            _next = ready;
            _start = end ? ready : Math.Max(_start, ready - _history);
            long done = p.Offset(_start) - at;
            if (done > 0) await _encoder.MoveBytesAsync(frames, _result.View, 0, at - p.Offset(resultStart), done, w.Pacer);
        }
        await _accelerator.SynchronizeAsync();   // the buffers may grow in the next run
    }

    private async Task<byte[]> OpeningAsync()
    {
        if (_plan.InfoBytes == 0) return _tag;
        using var info = _accelerator.Allocate1D<byte>(_plan.InfoBytes);
        long frames = _plan.Frames(_samples);
        await _encoder.InfoFrameAsync(_plan, info.View, _mainData.View, frames, _samples, _plan.InfoBytes + _plan.Offset(frames), _crc.View);
        var bytes = await info.View.CopyToHostAsync();
        var opening = new byte[_tag.Length + bytes.Length];
        _tag.CopyTo(opening, 0);
        bytes.CopyTo(opening, _tag.Length);
        return opening;
    }

    /// <summary>Releases the stream's memory on the accelerator. The encoder stays.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _work?.Dispose();
        foreach (var b in new IDisposable[] { _budget, _mainData, _crc, _crcPart, _pcm, _pcmNext, _frames, _framesNext, _result }) b.Dispose();
    }
}
