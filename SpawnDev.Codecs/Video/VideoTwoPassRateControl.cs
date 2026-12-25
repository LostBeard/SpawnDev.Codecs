// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The second of two passes: the first coded every frame once (VideoRateControl, whose log this reads), so what each one needs is known, and the bytes can be
// divided over the whole file before the second pass begins.
//
// The plan: one step for the file, the one at which the frames take the file's bytes; key frames finer (KeyFiner), and calm content finer than busy content,
// which pays little for it. With a buffer (streaming) the frames between two moments at which the player's buffer is full or empty share one factor: a burst
// is paid for by the frames before it, evenly. While coding, the plan follows what the frames really take: a slow turn of every step so that the rest of the
// plan ends at the rest of the bytes.
// Which frames are key frames is the first pass's decision (PlannedKey): the second pass codes the same frames in the same order.
// A short file ends before its plan is corrected. When it misses its bytes (Miss), another pass follows, planned from the last one: it was coded near the
// right steps, and between two passes every frame shows how its bytes follow the step (MeasuredExponent), which one pass has to assume.

namespace SpawnDev.Codecs.Video;

internal sealed class VideoTwoPassRateControl : VideoRateControl
{
    /// <summary>
    /// A frame's step grows with what the inter frames around it need, to this power. 0: the same step everywhere. The least squared error is at 0.36 if a step
    /// gives every content the same error; busy content has more, and 0.2 has nearly all the gain (simulated clips: 0.8 - 1 dB of 0.8 - 1.1).
    /// </summary>
    private const double BusyCoarser = 0.2;
    /// <summary>The part of the player's buffer the plan leaves alone, for frames that take more than planned.</summary>
    private const double Reserve = 0.1;
    /// <summary>The most every step turns from one frame to the next, and in all, when the frames take other bytes than planned.</summary>
    private const double LargestTurn = 1.05, LargestCorrection = 1.4;
    /// <summary>How much of what earlier frames said about the plan's errors is left after each frame.</summary>
    private const double Memory = 0.95;

    private readonly IReadOnlyList<CodedFrame> _first;
    // of each frame: its complexity, its step against the file's, the bytes planned; the shown frames before it
    private readonly double[] _complexity, _ratio, _plan;
    private readonly int[] _shown;
    // the bytes planned from each frame to the end, of inter frames and of key frames
    private readonly double[] _interAhead, _keyAhead;
    private readonly double _total, _possible;
    // what the frames so far took and what the first pass said they would, inter frames and key frames
    private readonly double[] _took = new double[2], _said = new double[2], _scale = { 1, 1 };
    private double _turn = 1;
    private int _at;

    /// <inheritdoc cref="VideoRateControl(long, double, int, int, long, IEnumerable{double}, int, double?, double, double)"/>
    /// <param name="first">The frames of the pass before this one, in coding order.</param>
    public VideoTwoPassRateControl(long bitrate, double framesPerSecond, int frames, int keyInterval, long pixels, IEnumerable<double> steps, int finest,
        double? bufferSeconds, IReadOnlyList<CodedFrame> first, double exponent = UsualExponent, double keyFiner = UsualKeyFiner)
        : base(bitrate, framesPerSecond, frames, keyInterval, pixels, steps, finest, bufferSeconds, exponent, keyFiner)
    {
        int n = first.Count;
        _first = first;
        _complexity = first.Select(f => Complexity(f.QIndex, f.Bytes)).ToArray();
        _shown = new int[n + 1];
        for (int f = 0; f < n; f++) _shown[f + 1] = _shown[f] + (first[f].Shown ? 1 : 0);
        _ratio = Ratios(Math.Max(1, (int)(framesPerSecond / 2)));
        _plan = new double[n];
        double total = FrameBytes * _shown[n];
        // the finest step for the file whose frames are not larger than the file: a bisection on its logarithm
        double low = Math.Log(Steps[Finest] / _ratio.DefaultIfEmpty(1).Max()), high = Math.Log(Steps[^1] / _ratio.DefaultIfEmpty(1).Min());
        for (int i = 0; i < 40; i++)
        {
            double middle = (low + high) / 2;
            if (Plan(Math.Exp(middle)) > total) low = middle;
            else high = middle;
        }
        double planned = Plan(Math.Exp(high));
        // with a buffer the plan may not be able to spend everything: time in which the full buffer takes nothing is lost
        _total = Capacity > 0 ? Math.Min(total, planned) : total;
        _possible = Math.Min(total, planned);
        _interAhead = new double[n + 1];
        _keyAhead = new double[n + 1];
        for (int f = n - 1; f >= 0; f--)
        {
            _interAhead[f] = _interAhead[f + 1] + (first[f].Key ? 0 : _plan[f]);
            _keyAhead[f] = _keyAhead[f + 1] + (first[f].Key ? _plan[f] : 0);
        }
    }

    /// <summary>After the last frame: the bytes over (or, below 0, under) what the file could take, as a part of that. Not the bitrate's bytes where the finest quantizer needs fewer.</summary>
    public double Miss => Spent / Math.Max(1, _possible) - 1;

    /// <summary>
    /// After the last frame: how fast the bytes fell with the step from the pass before to this one, by least squares on the logarithms, frames weighted with their bytes.
    /// Where the steps hardly changed that says little, and the exponent stays near this pass's.
    /// </summary>
    public double MeasuredExponent()
    {
        double bytes = 0, square = 0, product = 0;
        for (int f = 0; f < _at; f++) bytes += Math.Max(_first[f].Bytes, Log[f].Bytes);
        for (int f = 0; f < _at; f++)
        {
            double finer = Math.Log(Steps[_first[f].QIndex] / Steps[Log[f].QIndex]), more = Math.Log((double)Math.Max(1, Log[f].Bytes) / Math.Max(1, _first[f].Bytes));
            double weight = Math.Max(_first[f].Bytes, Log[f].Bytes) / bytes;
            square += weight * finer * finer;
            product += weight * finer * more;
        }
        const double Doubt = 0.01;   // the weight of what was assumed: that of a tenth of a step's change (e-fold) in every frame
        return Math.Clamp((product + Doubt * Exponent) / (square + Doubt), 0.5, 1.8);
    }

    /// <inheritdoc/>
    public override bool? PlannedKey => _at < _first.Count ? _first[_at].Key : null;

    /// <inheritdoc/>
    public override bool? PlannedHidden => _at < _first.Count ? !_first[_at].Shown : null;

    /// <summary>False: the first pass measured every frame.</summary>
    public override bool Guessing => false;

    /// <inheritdoc/>
    public override int Next(bool key)
    {
        if (_at >= _first.Count || _first[_at].Key != key) throw new InvalidOperationException($"The second pass codes other frames than the first (frame {_at} of {_first.Count}).");
        int kind = key ? 1 : 0;
        // the plan's steps times `_turn` end at the bytes that are left
        double rest = Math.Max(_total - Spent, 0.02 * _total / _first.Count);
        double wanted = Math.Pow((_interAhead[_at] * _scale[0] + _keyAhead[_at] * _scale[1]) / rest, 1 / Exponent);
        _turn = Math.Clamp(Math.Clamp(wanted, 1 / LargestCorrection, LargestCorrection), _turn / LargestTurn, _turn * LargestTurn);
        Target = Math.Min(_plan[_at] * _scale[kind] / Math.Pow(_turn, Exponent), Math.Max(1, Buffered * (key ? 0.9 : 0.8)));
        return IndexOf(Math.Pow(_complexity[_at] * _scale[kind] / Target, 1 / Exponent));
    }

    /// <inheritdoc/>
    public override void Coded(bool key, int index, int bytes, bool shown = true, bool again = false)
    {
        base.Coded(key, index, bytes, shown, again);
        // by bytes, not by the ratios of single frames: a still frame is nearly all header, whatever its step
        int kind = key ? 1 : 0;
        _took[kind] = _took[kind] * Memory + bytes;
        _said[kind] = _said[kind] * Memory + _complexity[_at] / Math.Pow(Steps[index], Exponent);
        Scale(kind);
        _at++;
    }

    /// <inheritdoc/>
    public override void Dropped()
    {
        _took[0] -= Log[^1].Bytes;   // hidden frames are inter frames
        Scale(0);
        base.Dropped();
    }

    private void Scale(int kind) => _scale[kind] = (_took[kind] + 4 * FrameBytes) / (_said[kind] + 4 * FrameBytes);

    /// <summary>Each frame's step against the file's: by the mean complexity of the shown inter frames up to <paramref name="reach"/> frames away.</summary>
    private double[] Ratios(int reach)
    {
        int n = _first.Count;
        var sum = new double[n + 1];
        var count = new int[n + 1];
        for (int f = 0; f < n; f++)
        {
            bool counts = !_first[f].Key && _first[f].Shown && !_first[f].Again;
            sum[f + 1] = sum[f] + (counts ? _complexity[f] : 0);
            count[f + 1] = count[f] + (counts ? 1 : 0);
        }
        var ratio = new double[n];
        for (int f = 0; f < n; f++)
        {
            int from = Math.Max(0, f - reach), to = Math.Min(n, f + reach + 1), near = count[to] - count[from];
            // no more than a hundred times calmer than the file
            ratio[f] = near == 0 ? 1 : Math.Pow(Math.Max((sum[to] - sum[from]) / near / (sum[n] / count[n]), 0.01), BusyCoarser);
            if (_first[f].Key) ratio[f] /= KeyFiner;
        }
        return ratio;
    }

    /// <summary>Fills <c>_plan</c> for the file's step <paramref name="step"/>; returns the bytes of all frames.</summary>
    private double Plan(double step)
    {
        int n = _plan.Length;
        for (int f = 0; f < n; f++) _plan[f] = _complexity[f] / Math.Pow(Math.Clamp(step * _ratio[f], Steps[Finest], Steps[^1]), Exponent);
        if (Capacity > 0) FitBuffer();
        return _plan.Sum();
    }

    /// <summary>
    /// Makes the planned frames smaller where the player's buffer would run empty. Since the buffer was last full, the frames form stretches that each end with
    /// it empty; a stretch has one factor, what comes in over what it needs, and one that has relatively less than the stretch before it is joined to it, so
    /// that the factors never fall: the frames before a burst save for it.
    /// </summary>
    private void FitBuffer()
    {
        double full = Capacity * (1 - Reserve), held = full, has = full, need = 0;
        int start = 0;
        var stretches = new List<(int From, int To, double Has, double Need)>();
        for (int f = 0; f < _plan.Length; f++)
        {
            double income = _first[f].Shown ? FrameBytes : 0;
            need += _plan[f];
            if (_plan[f] > held)
            {
                var stretch = (From: start, To: f + 1, Has: has + FrameBytes * (_shown[f] - _shown[start]), Need: need);
                while (stretches.Count > 0 && stretch.Has * stretches[^1].Need < stretches[^1].Has * stretch.Need)
                {
                    var before = stretches[^1];
                    stretches.RemoveAt(stretches.Count - 1);
                    stretch = (before.From, stretch.To, before.Has + stretch.Has, before.Need + stretch.Need);
                }
                stretches.Add(stretch);
                held = need = 0;
                has = income;
                start = f + 1;
            }
            else held -= _plan[f];
            held += income;
            if (held >= full)
            {
                Shrink(stretches);
                held = has = full;
                need = 0;
                start = f + 1;
            }
        }
        Shrink(stretches);
    }

    private void Shrink(List<(int From, int To, double Has, double Need)> stretches)
    {
        foreach (var (from, to, has, need) in stretches)
            for (int f = from; f < to; f++) _plan[f] *= has / need;
        stretches.Clear();
    }
}
