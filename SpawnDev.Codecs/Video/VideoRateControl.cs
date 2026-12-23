// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// One pass rate control for the file encoder: a quantizer index for each frame, so that a file has the bitrate asked for on average.
//
// The model of a frame: bytes = complexity / step^Exponent, step the codec's AC quantizer step. The complexity of key frames and of inter frames is
// measured on the frames already coded; what the exponent gets wrong for a clip ends up in the complexity, which follows from frame to frame. A frame's
// share: the file's bytes for one frame, plus or minus what the file is behind or ahead, spread over the next two seconds; a key frame gets more, as much
// as its complexity says it needs at a somewhat finer quantizer than the inter frames built on it, and those before and after it pay for that.
// Plain arithmetic on the host (a few operations a frame); no pictures.

namespace SpawnDev.Codecs.Video;

internal sealed class VideoRateControl
{
    private const double Exponent = 1.2;
    /// <summary>A key frame's step is this much finer than the inter frames': its error stays in every frame predicted from it.</summary>
    private const double KeyFiner = 1.25;
    /// <summary>The most the step changes from one inter frame to the next.</summary>
    private const double LargestChange = 1.3;

    private readonly double[] _steps;
    private readonly int _finest, _frames, _interval, _window;
    private readonly double _frameBytes, _pixels;
    // of key frames, of inter frames; 0: none coded yet
    private double _keyComplexity, _interComplexity, _lastStep, _spent;
    private int _done;

    /// <param name="bitrate">Bits per second, on average over the file.</param>
    /// <param name="framesPerSecond">Frames shown a second.</param>
    /// <param name="frames">Frames in the file.</param>
    /// <param name="keyInterval">Frames from one key frame to the next.</param>
    /// <param name="pixels">Luma samples of a frame.</param>
    /// <param name="steps">The codec's AC quantizer step for each quantizer index.</param>
    /// <param name="finest">The smallest quantizer index to use: content that needs fewer bytes than the bitrate allows gets no finer one.</param>
    public VideoRateControl(long bitrate, double framesPerSecond, int frames, int keyInterval, long pixels, IEnumerable<int> steps, int finest)
    {
        if (bitrate < 1) throw new ArgumentOutOfRangeException(nameof(bitrate), "The bitrate must be positive.");
        _steps = steps.Select(s => (double)s).ToArray();
        _finest = finest;
        _frames = frames;
        _interval = Math.Min(keyInterval, frames);
        _window = Math.Max(8, (int)Math.Min(1000, framesPerSecond * 2));
        _frameBytes = bitrate / 8.0 / framesPerSecond;
        _pixels = pixels;
    }

    /// <summary>The bytes the last <see cref="Next"/> aimed at.</summary>
    public double Target { get; private set; }

    /// <summary>True until a frame has been measured: the first key frame's quantizer is a guess, worth a second try when it misses (<see cref="Missed"/>).</summary>
    public bool Guessing => _keyComplexity == 0;

    /// <summary>Whether <paramref name="bytes"/> is far from what the last <see cref="Next"/> aimed at.</summary>
    public bool Missed(int bytes) => bytes < 0.7 * Target || bytes > 1.4 * Target;

    /// <summary>The next frame's quantizer index.</summary>
    public int Next(bool key)
    {
        int left = Math.Max(1, _frames - _done);
        double saved = _frameBytes * _done - _spent;
        double share = _frameBytes + Math.Clamp(saved / Math.Min(left, _window), -0.75 * _frameBytes, 2 * _frameBytes);
        // a key frame and the inter frames after it: `boost` of an inter frame's bytes and `length - 1` times those
        double boost = Math.Clamp((_keyComplexity > 0 && _interComplexity > 0 ? _keyComplexity / _interComplexity : 8) * Math.Pow(KeyFiner, Exponent), 1, 40);
        int length = key ? Math.Min(_interval, left) : _interval;
        double inter = share * length / (boost + length - 1);
        Target = key ? inter * boost : inter;
        double complexity = key ? _keyComplexity : _interComplexity;
        if (complexity == 0) complexity = !key && _keyComplexity > 0 ? _keyComplexity / 8 : _pixels * (key ? 1.5 : 0.1875);
        double step = Math.Pow(complexity / Target, 1 / Exponent);
        if (!key && _lastStep > 0) step = Math.Clamp(step, _lastStep / LargestChange, _lastStep * LargestChange);
        return IndexOf(step);
    }

    /// <summary>The first key frame came out at <paramref name="bytes"/> and is coded again: what it says about the next try.</summary>
    public void Retry(int index, int bytes) => _keyComplexity = Complexity(index, bytes);

    /// <summary>A frame went into the file. Hidden frames count as bytes only (<paramref name="shown"/> false).</summary>
    public void Coded(bool key, int index, int bytes, bool shown = true)
    {
        _spent += bytes;
        if (!shown) return;
        _done++;
        double measured = Complexity(index, bytes);
        if (key) _keyComplexity = _keyComplexity == 0 ? measured : Math.Sqrt(_keyComplexity * measured);
        else
        {
            _interComplexity = _interComplexity == 0 ? measured : Math.Sqrt(_interComplexity * measured);
            _lastStep = _steps[index];
        }
    }

    /// <summary>The bytes of a frame at another quantizer index than the one it was coded at.</summary>
    public double BytesAt(int bytes, int index, int otherIndex) => bytes * Math.Pow(_steps[index] / _steps[otherIndex], Exponent);

    private double Complexity(int index, int bytes) => Math.Max(1, bytes) * Math.Pow(_steps[index], Exponent);

    /// <summary>The index whose step is closest to <paramref name="step"/>, by ratio.</summary>
    private int IndexOf(double step)
    {
        int best = _finest;
        for (int i = _finest + 1; i < _steps.Length; i++)
            if (Math.Abs(Math.Log(_steps[i] / step)) < Math.Abs(Math.Log(_steps[best] / step))) best = i;
        return best;
    }
}
