// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Grow-only device staging buffer used by the managed and TypedArray overloads of every GPU codec.
// The ArrayView1D overload never needs one: its caller already owns the device buffers.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs;

/// <summary>
/// A device buffer that only ever grows. <see cref="Ensure"/> is called at the START of a public
/// codec call, when every earlier call has already awaited <c>SynchronizeAsync</c>, so replacing the
/// buffer cannot free memory a pending dispatch still reads (which the browser backends turn into
/// reads of freed memory).
/// </summary>
internal sealed class StageBuffer<T> : IDisposable where T : unmanaged
{
    private readonly Accelerator _accelerator;
    private MemoryBuffer1D<T, Stride1D.Dense>? _buffer;
    private List<MemoryBuffer1D<T, Stride1D.Dense>>? _outgrown;

    public StageBuffer(Accelerator accelerator)
    {
        _accelerator = accelerator;
    }

    /// <summary>The whole buffer. Valid after <see cref="Ensure"/>.</summary>
    public ArrayView1D<T, Stride1D.Dense> View =>
        (_buffer ?? throw new InvalidOperationException("Ensure() has not been called.")).View;

    /// <summary>Make the buffer at least <paramref name="length"/> elements; returns the view.</summary>
    public ArrayView1D<T, Stride1D.Dense> Ensure(long length)
    {
        if (length <= 0) length = 1;
        if (_buffer is null || _buffer.Length < length)
        {
            _buffer?.Dispose();
            _buffer = _accelerator.Allocate1D<T>(length);
        }
        return _buffer.View;
    }

    /// <summary>
    /// Like <see cref="Ensure"/>, for a buffer a kernel class owns across calls (e.g. the resumable-launch state of
    /// an entropy kernel): when the buffer must grow it first drains the accelerator, so dispatches of an earlier
    /// call that were never awaited cannot read the freed buffer.
    /// </summary>
    public async ValueTask<ArrayView1D<T, Stride1D.Dense>> EnsureDrainedAsync(long length)
    {
        if (length <= 0) length = 1;
        if (_buffer is null || _buffer.Length < length)
        {
            if (_buffer is not null) await _accelerator.SynchronizeAsync();
            _buffer?.Dispose();
            _buffer = _accelerator.Allocate1D<T>(length);
        }
        return _buffer.View;
    }

    /// <summary>
    /// Like <see cref="Ensure"/>, for the scratch of a launcher that cannot await: launches of an earlier call may still be
    /// queued, so a buffer that has become too small is kept until <see cref="Dispose"/>. It grows by half at least.
    /// </summary>
    public ArrayView1D<T, Stride1D.Dense> EnsureQueued(long length)
    {
        if (_buffer is not null && _buffer.Length < length)
        {
            (_outgrown ??= new()).Add(_buffer);
            length = Math.Max(length, _buffer.Length + _buffer.Length / 2);
            _buffer = null;
        }
        return Ensure(length);
    }

    public void Dispose()
    {
        if (_outgrown is not null)
            foreach (var old in _outgrown) old.Dispose();
        _outgrown = null;
        _buffer?.Dispose();
        _buffer = null;
    }
}
