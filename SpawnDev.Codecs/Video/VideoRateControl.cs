// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// One pass rate control for the file encoder: a quantizer index for each frame, so that a file has the bitrate asked for on average.
//
// The model of a frame: bytes = complexity / step^Exponent, step the codec's AC quantizer step. The complexity of key frames and of inter frames is
// measured on the frames already coded; what the exponent gets wrong for a clip ends up in the complexity, which follows from frame to frame. A frame's
// share: the file's bytes for one frame, plus or minus what the file is behind or ahead, spread over the next two seconds; a key frame gets more, as much
// as its complexity says it needs at a somewhat finer quantizer than the inter frames built on it, and those before and after it pay for that.
// With a buffer (streaming): the player holds up to that many seconds of the stream, starts when it is full, gets `bitrate` bits a second and takes each
// frame out whole when it is due. No frame may be larger than what is in the buffer then (Fits); the caller codes one that is again (Coarser).
// Plain arithmetic on the host (a few operations a frame); no pictures.
// The frames coded are kept in Log: what a second pass (VideoTwoPassRateControl) plans from.

namespace SpawnDev.Codecs.Video;

/// <summary>
/// A frame as it went into the file, in coding order. <paramref name="Shown"/> false: a hidden frame, which takes no time of its own. <paramref name="Again"/>: only a
/// few bytes that show a hidden frame.
/// </summary>
internal readonly record struct CodedFrame(bool Key, int QIndex, int Bytes, bool Shown, bool Again = false);

internal class VideoRateControl
{
    /// <summary>How fast a frame's bytes fall with its step, where nothing was measured.</summary>
    public const double UsualExponent = 1.2;
    /// <summary>
    /// The same for a key frame by itself, whose bytes fall more slowly: 0.52 to 1.02 between AV1's quantizer indices 60, 100, 140 and 192 on four clips (foreman, mobile, news, bbb), 0.78 on
    /// average, where the inter frames had 1.1.
    /// </summary>
    public const double KeyFrameExponent = 0.8;
    /// <summary>A key frame's step is this much finer than the inter frames': its error stays in every frame predicted from it.</summary>
    public const double UsualKeyFiner = 1.25;
    /// <summary>The most the step changes from one inter frame to the next.</summary>
    private const double LargestChange = 1.3;

    private readonly double[] _steps;
    private readonly List<CodedFrame> _log = new();
    private readonly int _finest, _frames, _interval, _window;
    private readonly double _frameBytes, _pixels, _capacity;
    // of key frames, of inter frames; 0: none coded yet
    private double _keyComplexity, _interComplexity, _lastStep, _spent;
    /// <summary>The bytes in the player's buffer when the next frame is due; without a buffer: no limit.</summary>
    private double _buffered = double.PositiveInfinity;
    private int _done;
    /// <summary>The frame being coded did not fit at first (<see cref="Coarser"/>): the content changed, and the frames before it say little about the next.</summary>
    private bool _again;

    /// <param name="bitrate">Bits per second, on average over the file.</param>
    /// <param name="framesPerSecond">Frames shown a second.</param>
    /// <param name="frames">Frames in the file.</param>
    /// <param name="keyInterval">Frames from one key frame to the next.</param>
    /// <param name="pixels">Luma samples of a frame.</param>
    /// <param name="steps">The codec's AC quantizer step for each quantizer index.</param>
    /// <param name="finest">The smallest quantizer index to use: content that needs fewer bytes than the bitrate allows gets no finer one.</param>
    /// <param name="bufferSeconds">The player's buffer in seconds of <paramref name="bitrate"/>. Null: none, only the average counts.</param>
    /// <param name="exponent">How fast a frame's bytes fall with its step.</param>
    /// <param name="keyFiner">How many times finer a key frame's step is than the inter frames'.</param>
    public VideoRateControl(long bitrate, double framesPerSecond, int frames, int keyInterval, long pixels, IEnumerable<double> steps, int finest, double? bufferSeconds = null,
        double exponent = UsualExponent, double keyFiner = UsualKeyFiner)
    {
        if (bufferSeconds is <= 0) throw new ArgumentOutOfRangeException(nameof(bufferSeconds), "The buffer must hold something.");
        if (bitrate < 1) throw new ArgumentOutOfRangeException(nameof(bitrate), "The bitrate must be positive.");
        Exponent = exponent;
        KeyFiner = keyFiner;
        _steps = steps.ToArray();
        _finest = finest;
        _frames = frames;
        _interval = Math.Min(keyInterval, frames);
        _window = Math.Max(8, (int)Math.Min(1000, framesPerSecond * 2));
        _frameBytes = bitrate / 8.0 / framesPerSecond;
        _pixels = pixels;
        if (bufferSeconds is { } seconds) _buffered = _capacity = Math.Max(bitrate / 8.0 * seconds, _frameBytes);
    }

    protected double Exponent { get; }
    protected double KeyFiner { get; }
    protected double[] Steps => _steps;
    protected int Finest => _finest;
    protected double FrameBytes => _frameBytes;
    protected double Capacity => _capacity;
    protected double Buffered => _buffered;
    protected double Spent => _spent;

    /// <summary>The frames coded so far.</summary>
    public IReadOnlyList<CodedFrame> Log => _log;

    /// <summary>In a second pass: whether the next frame is a key frame, as it was in the first. Null: the encoder decides.</summary>
    public virtual bool? PlannedKey => null;

    /// <summary>In a second pass: whether the next frame is a hidden one, as it was in the first. Null: the encoder decides.</summary>
    public virtual bool? PlannedHidden => null;

    /// <summary>The bytes the last <see cref="Next"/> aimed at.</summary>
    public double Target { get; protected set; }

    /// <summary>True until a frame has been measured: the first key frame's quantizer is a guess, worth a second try when it misses (<see cref="Missed"/>).</summary>
    public virtual bool Guessing => _keyComplexity == 0;

    /// <summary>Whether <paramref name="bytes"/> is far from what the last <see cref="Next"/> aimed at.</summary>
    public bool Missed(int bytes) => bytes < 0.7 * Target || bytes > 1.4 * Target;

    /// <summary>The next frame's quantizer index.</summary>
    public virtual int Next(bool key)
    {
        int left = Math.Max(1, _frames - _done);
        double saved = _frameBytes * _done - _spent;
        double share = _frameBytes + Math.Clamp(saved / Math.Min(left, _window), -0.75 * _frameBytes, 2 * _frameBytes);
        // a key frame and the inter frames after it: `boost` of an inter frame's bytes and `length - 1` times those
        double boost = Math.Clamp((_keyComplexity > 0 && _interComplexity > 0 ? _keyComplexity / _interComplexity : 8) * Math.Pow(KeyFiner, Exponent), 1, 40);
        int length = key ? Math.Min(_interval, left) : _interval;
        double inter = share * length / (boost + length - 1);
        Target = key ? inter * boost : inter;
        // what is in the buffer bounds the frame, with room for a miss; an inter frame leaves some for those after it
        double most = Math.Max(1, _buffered * (key ? 0.8 : 0.5));
        bool tight = Target > most;
        if (tight) Target = most;
        double complexity = key ? _keyComplexity : _interComplexity;
        if (complexity == 0) complexity = !key && _keyComplexity > 0 ? _keyComplexity / 8 : _pixels * (key ? 1.5 : 0.1875);
        double step = Math.Pow(complexity / Target, 1 / Exponent);
        if (!key && _lastStep > 0) step = Math.Clamp(step, _lastStep / LargestChange, tight ? double.PositiveInfinity : _lastStep * LargestChange);
        return IndexOf(step);
    }

    /// <summary>Whether a frame of <paramref name="bytes"/> is in the player's buffer when it is due. Always true without a buffer.</summary>
    public bool Fits(int bytes) => bytes <= _buffered;

    /// <summary>The next quantizer index to try for a frame that does not fit (<see cref="Fits"/>), coarser than <paramref name="index"/>; null: there is none.</summary>
    public int? Coarser(int index, int bytes)
    {
        if (index >= _steps.Length - 1) return null;
        _again = true;
        // at least a sixth coarser a try: content whose bytes hardly follow the step does not take one try for each index
        double step = Math.Max(Math.Pow(Complexity(index, bytes) / Math.Max(1, 0.8 * _buffered), 1 / Exponent), _steps[index] * 7 / 6);
        return Math.Max(index + 1, IndexOf(step));
    }

    /// <summary>The first key frame came out at <paramref name="bytes"/> and is coded again: what it says about the next try.</summary>
    public void Retry(int index, int bytes) => _keyComplexity = Complexity(index, bytes);

    /// <summary>
    /// A frame went into the file. Hidden frames count as bytes only (<paramref name="shown"/> false), and one that shows such a frame (<paramref name="again"/>) says
    /// nothing about what the others need.
    /// </summary>
    public virtual void Coded(bool key, int index, int bytes, bool shown = true, bool again = false)
    {
        _log.Add(new CodedFrame(key, index, bytes, shown, again));
        _spent += bytes;
        _buffered -= bytes;
        if (!shown) return;
        if (_capacity > 0) _buffered = Math.Min(_capacity, _buffered + _frameBytes);
        _done++;
        if (again) return;
        double measured = Complexity(index, bytes);
        bool anew = _again;
        _again = false;
        if (key) _keyComplexity = _keyComplexity == 0 || anew ? measured : Math.Sqrt(_keyComplexity * measured);
        else
        {
            _interComplexity = _interComplexity == 0 || anew ? measured : Math.Sqrt(_interComplexity * measured);
            _lastStep = _steps[index];
        }
    }

    /// <summary>The last frame, a hidden one, does not go into the file after all.</summary>
    public virtual void Dropped()
    {
        var last = _log[^1];
        _spent -= last.Bytes;
        _buffered += last.Bytes;
        _log[^1] = last with { Bytes = 0 };
    }

    /// <summary>The bytes of a key frame at another quantizer step than the one it was coded at.</summary>
    public static double KeyBytesAt(int bytes, double step, double otherStep) => bytes * Math.Pow(step / otherStep, KeyFrameExponent);

    protected double Complexity(int index, int bytes) => Math.Max(1, bytes) * Math.Pow(_steps[index], Exponent);

    /// <summary>The index whose step is closest to <paramref name="step"/>, by ratio.</summary>
    protected int IndexOf(double step)
    {
        int best = _finest;
        for (int i = _finest + 1; i < _steps.Length; i++)
            if (Math.Abs(Math.Log(_steps[i] / step)) < Math.Abs(Math.Log(_steps[best] / step))) best = i;
        return best;
    }
}
