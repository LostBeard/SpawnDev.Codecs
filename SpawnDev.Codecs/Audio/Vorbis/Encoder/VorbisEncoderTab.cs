// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// Everything the Vorbis encoder's kernels look up, in one int and one float table: what libvorbis derives from a setup before it encodes (BSD-3-Clause: mdct_init, drfti1, _vp_psy_init with
// setup_tone_curves, _ve_envelope_init, floor1_look, res0_look, vorbis_book_init_encode). The arithmetic is C's, float where C has float and double where it has double, for these numbers decide
// what the encoder writes.

using System.Numerics;

namespace SpawnDev.Codecs.Audio.Vorbis;

internal sealed class VorbisEncoderTab
{
    // ---- the int table ----

    // the start of it: numbers of the encoder, and where its parts are in the views (VorbisEncoderGpu sets those from PcmStride on)
    public const int Channels = 0, ModeBits = 1, MaskCurves = 2, PcmStride = 3, StepStride = 4, Lines = 5, MaxBlocks = 6,
        FAmp = 7, FPeak = 8, FScratch = 9, FScratchStride = 10, QPosts = 11, QFloor = 12, QNonzero = 13, QClass = 14, QSize = 15, QBits = 16, QWordsPerLine = 17, QScratch = 18, QScratchStride = 19,
        EEnergy = 20, EDecay = 21, EAmp = 22, EScratch = 23, BMarks = 24, BTriggers = 25, BRecords = 26,
        BitsPerShortAvg = 27, BitsPerShortMin = 28, BitsPerShortMax = 29, ShortPerLong = 30, ReservoirBits = 31, DesiredFill = 32,
        EnvelopeF = 33, BitrateF = 34;

    // a block size (0 short, 1 long, 2 the envelope's 128): where its tables are
    public const int Block = 40, BlockStride = 8, BlockN = 0, BlockLog2 = 1, BlockWindow = 2, BlockTrig = 3, BlockBitRev = 4, BlockTwiddle = 5, BlockMapping = 6;

    // the four kinds of block: impulse, padding, transition, long
    public const int Psy = 64, PsyStride = 16, PsyNormalStart = 0, PsyNormalPartition = 1, PsyWindowFixed = 2, PsyShiftOc = 3, PsyFirstOc = 4, PsyOctaveLines = 5, PsyOctave = 6, PsyBark = 7,
        PsyFloats = 8, PsyEighthLines = 9;

    // [long][variant] the line from which stereo is coded as one channel and an angle of 0, and the line where coupling ends
    public const int PointLimit = 128, SlidingLowpass = 160;

    // where the records of floors, residues and codebooks start
    public const int Floors = 192, Residues = 200, Books = 208, HeaderInts = 216;

    public const int FloorPartitions = 0, FloorMult = 1, FloorN = 2, FloorPosts = 3, FloorQuantQ = 4, FloorQuantBits = 5, FloorFloats = 6,
        FloorClass = 8, FloorClassDim = 40, FloorClassSubs = 56, FloorClassBook = 72, FloorSubBook = 88, FloorPost = 216, FloorSorted = 281, FloorForward = 346, FloorReverse = 411, FloorLow = 476,
        FloorHigh = 541, FloorInts = 606;

    public const int MapSubmaps = 0, MapSteps = 1, MapMux = 4, MapFloor = 260, MapResidue = 276, MapMag = 292, MapAng = 548,
        MapFirst = 804, MapOrder = 824, MapInts = 1080;                        // the channels in the order of their submaps, and where each submap starts among them

    public const int ResType = 0, ResBegin = 1, ResEnd = 2, ResGrouping = 3, ResClasses = 4, ResPhraseBook = 5, ResStages = 6, ResScale = 7, ResSecond = 16, ResMetric1 = 80, ResMetric2 = 144,
        ResPartBooks = 208, ResInts = 720;

    public const int BookDim = 0, BookEntries = 1, BookQuantVals = 2, BookMin = 3, BookDelta = 4, BookCodes = 5, BookLengths = 6, BookStride = 8;

    // ---- the float table ----

    // of a kind of block, from PsyFloats on
    public const int PfAthAdjAtt = 0, PfAthMaxAtt = 1, PfToneMasterAtt = 2, PfToneAbsLimit = 5, PfNoiseMaxSupp = 6, PfMaxCurveDb = 7, PfMix = 8, PfNormalThreshold = 16, PfCompand = 24,
        PfCurves = 64, CurveStride = 58, PfAth = PfCurves + VorbisEncoderSetup.Bands * Levels * CurveStride;                                     // then ath[n], noise offset[3][n]

    public const int FfMaxOver = 0, FfMaxUnder = 1, FfMaxErr = 2, FfWeight = 3, FfAtten = 4;

    // of the envelope: window[128], bands[7][8], totals[7], thresholds before and after an attack[7] each, penalty, lowest energy
    public const int EfWindow = 0, EfBands = 128, EfTotals = 184, EfPre = 191, EfPost = 198, EfPenalty = 205, EfMinEnergy = 206, EfCount = 208;
    // of a held bitrate: the most the variant may move a second, a double as the sum of three floats
    public const int BfSlewLimit = 0, BfRate = 3;

    /// <summary>In the float table from its start: the floor's 256 steps (FLOOR1_fromdB_LOOKUP), then [long][variant][2] the levels up to which a value may be coded in one channel.</summary>
    public const int FromDb = 0, CouplingPoints = 256, FloatHeader = CouplingPoints + 2 * VorbisEncoderSetup.Blobs * 2;

    public const int Levels = 8;                    // P_LEVELS
    public const int EnvelopeBands = 7;             // VE_BANDS
    public const int FirstEnergyLine = 2, EnergyLines = 28;
    private const int EhmerMax = 56, EhmerOffset = 16;

    // VE: first line and lines of the envelope's bands
    public static readonly int[] BandBegin = { 2, 4, 6, 9, 13, 17, 22 }, BandLines = { 4, 5, 6, 8, 8, 8, 8 };

    private readonly VorbisEncoderSetup _setup;
    private readonly List<int> _i = new();
    private readonly List<float> _f = new();

    public readonly int[] Ints;
    public readonly float[] Floats;
    /// <summary>The most lines in eighths of octaves a kind of block has (total_octave_lines): what the tone masks need of working memory.</summary>
    public int MaxOctaveLines { get; private set; }
    /// <summary>The most 32-bit words a packet of the short and the long size can take.</summary>
    public readonly int[] PacketWords = new int[2];

    public VorbisEncoderTab(VorbisEncoderSetup setup)
    {
        _setup = setup;
        _i.AddRange(new int[HeaderInts]);
        _f.AddRange(new float[FloatHeader]);
        _i[Channels] = setup.Channels;
        _i[ModeBits] = Ilog(setup.Modes - 1);
        _i[MaskCurves] = setup.HoldsBitrate ? 3 : 1;
        var fromDb = VorbisFloor1InverseDbGpu.BuildInverseDbTable();
        for (int i = 0; i < 256; i++) _f[FromDb + i] = fromDb[i];

        var tables = VorbisEncoderTables.Instance;
        for (int w = 0; w < 3; w++)
        {
            int n = w == 2 ? 128 : setup.BlockSizes[w], at = Block + w * BlockStride;
            _i[at + BlockN] = n;
            _i[at + BlockLog2] = BitOperations.Log2((uint)n);
            if (w < 2)
            {
                _i[at + BlockWindow] = Add(tables.Window(n));
                _i[at + BlockTwiddle] = Add(Twiddles(n));
                _i[at + BlockMapping] = AddMapping(setup.Mappings[Math.Min(w, setup.Mappings.Count - 1)]);
            }
            var (trig, bitrev) = Mdct(n);
            _i[at + BlockTrig] = Add(trig);
            _i[at + BlockBitRev] = Add(bitrev);
        }
        for (int k = 0; k < 4; k++) AddPsy(k, setup.Psys[Math.Min(k, setup.Psys.Length - 1)]);
        Coupling();
        _i[Floors] = _i.Count;
        foreach (var floor in setup.Floors) AddFloor(floor);
        _i[Books] = _i.Count;
        AddBooks();
        _i[Residues] = _i.Count;
        foreach (var residue in setup.Residues) AddResidue(residue);
        AddEnvelope();
        AddBitrate();
        for (int w = 0; w < 2; w++) PacketWords[w] = (MostBits(Math.Min(w, setup.Modes - 1)) + 31) / 32 + 1;
        Ints = _i.ToArray();
        Floats = _f.ToArray();
    }

    private static int Ilog(int v) => 32 - BitOperations.LeadingZeroCount((uint)v);

    private int Add(float[] values)
    {
        _f.AddRange(values);
        return _f.Count - values.Length;
    }

    private int Add(int[] values)
    {
        _i.AddRange(values);
        return _i.Count - values.Length;
    }

    // scales.h; the argument of the functions is a double or a float as in the caller there
    private static double ToOc(double hz) => Math.Log(hz) * 1.442695f - 5.965784f;
    private static double FromOc(double octave) => Math.Exp((octave + 5.965784f) * .693147f);
    private static double ToBark(long hz) => 13.1f * Math.Atan(.00074f * hz) + 2.24f * Math.Atan(hz * hz * 1.85e-8f) + 1e-4f * hz;

    private static (float[] Trig, int[] BitRev) Mdct(int n)
    {
        var t = new float[n + n / 4];
        int n2 = n >> 1, log2 = BitOperations.Log2((uint)n);
        for (int i = 0; i < n / 4; i++)
        {
            t[i * 2] = (float)Math.Cos(Math.PI / n * (4 * i));
            t[i * 2 + 1] = (float)-Math.Sin(Math.PI / n * (4 * i));
            t[n2 + i * 2] = (float)Math.Cos(Math.PI / (2 * n) * (2 * i + 1));
            t[n2 + i * 2 + 1] = (float)Math.Sin(Math.PI / (2 * n) * (2 * i + 1));
        }
        for (int i = 0; i < n / 8; i++)
        {
            t[n + i * 2] = (float)(Math.Cos(Math.PI / n * (4 * i + 2)) * .5);
            t[n + i * 2 + 1] = (float)(-Math.Sin(Math.PI / n * (4 * i + 2)) * .5);
        }
        var bitrev = new int[n / 4];
        int mask = (1 << log2 - 1) - 1, msb = 1 << log2 - 2;
        for (int i = 0; i < n / 8; i++)
        {
            int acc = 0;
            for (int j = 0; msb >> j != 0; j++)
                if ((msb >> j & i) != 0) acc |= 1 << j;
            bitrev[i * 2] = (~acc & mask) - 1;
            bitrev[i * 2 + 1] = acc;
        }
        return (t, bitrev);
    }

    // drfti1 for a power of two: the factors are fours, with a two before them if there has to be one. The kernels go through them from the last to the first.
    private static float[] Twiddles(int n)
    {
        int log2 = BitOperations.Log2((uint)n), factors = (log2 + 1) / 2;
        var wa = new float[n];
        float argh = 6.28318530717958648f / n;
        for (int k = 0, at = 0, l1 = 1; k < factors - 1; k++)
        {
            int ip = k == 0 && (log2 & 1) != 0 ? 2 : 4, l2 = l1 * ip, ido = n / l2;
            for (int j = 0, ld = 0; j < ip - 1; j++, at += ido)
            {
                ld += l1;
                float argld = ld * argh, fi = 0;
                for (int ii = 2, i = at; ii < ido; ii += 2)
                {
                    fi += 1;
                    float arg = fi * argld;
                    wa[i++] = (float)Math.Cos(arg);
                    wa[i++] = (float)Math.Sin(arg);
                }
            }
            l1 = l2;
        }
        return wa;
    }

    private int AddMapping(VorbisEncoderSetup.Mapping m)
    {
        var r = new int[MapInts];
        r[MapSubmaps] = m.Submaps;
        r[MapSteps] = m.CouplingSteps;
        for (int c = 0; c < _setup.Channels; c++) r[MapMux + c] = m.Submaps > 1 ? m.Mux[c] : 0;
        for (int s = 0; s < m.Submaps; s++) (r[MapFloor + s], r[MapResidue + s]) = (m.FloorSubmap[s], m.ResidueSubmap[s]);
        for (int s = 0; s < m.CouplingSteps; s++) (r[MapMag + s], r[MapAng + s]) = (m.CouplingMag[s], m.CouplingAng[s]);
        for (int s = 0, at = 0; s < m.Submaps; s++)
        {
            for (int c = 0; c < _setup.Channels; c++)
                if (r[MapMux + c] == s) r[MapOrder + at++] = c;
            r[MapFirst + s + 1] = at;
        }
        return Add(r);
    }

    // _vp_psy_init
    private void AddPsy(int kind, VorbisEncoderSetup.Psy p)
    {
        int n = _setup.BlockSizes[p.BlockFlag] / 2, at = Psy + kind * PsyStride, lines = _setup.Global.EighthOctaveLines;
        long rate = _setup.SampleRate;
        int shiftOc = (int)Math.Round(Math.Log(lines * 8f) / Math.Log(2f)) - 1, scale = 1 << shiftOc + 1;
        int firstOc = (int)(ToOc(.25f * rate * .5 / n) * scale - lines), maxOc = (int)(ToOc((n + .25f) * rate * .5 / n) * scale + .5f);
        _i[at + PsyNormalStart] = p.NormalP != 0 ? p.NormalStart : int.MaxValue;
        _i[at + PsyNormalPartition] = p.NormalP != 0 ? p.NormalPartition : 16;
        _i[at + PsyWindowFixed] = p.NoiseWindowFixed;
        _i[at + PsyShiftOc] = shiftOc;
        _i[at + PsyFirstOc] = firstOc;
        _i[at + PsyOctaveLines] = maxOc - firstOc + 1;
        _i[at + PsyEighthLines] = lines;
        MaxOctaveLines = Math.Max(MaxOctaveLines, maxOc - firstOc + 1);

        var octave = new int[n];
        for (int i = 0; i < n; i++) octave[i] = (int)(ToOc((i + .25f) * .5 * rate / n) * scale + .5f);
        _i[at + PsyOctave] = Add(octave);

        var bark = new int[n];
        long step = rate / (2 * n);
        for (int i = 0, lo = -99, hi = 1; i < n; i++)
        {
            float b = (float)ToBark(step * i), low = b - p.NoiseWindowLo, high = b + p.NoiseWindowHi;
            while (lo + p.NoiseWindowLoMin < i && ToBark(step * lo) < low) lo++;
            while (hi <= n && (hi < i + p.NoiseWindowHiMin || ToBark(step * hi) < high)) hi++;
            bark[i] = (lo - 1 << 16) + (hi - 1);
        }
        _i[at + PsyBark] = Add(bark);

        var f = new float[PfAth + 4 * n];
        f[PfAthAdjAtt] = p.AthAdjAtt;
        f[PfAthMaxAtt] = p.AthMaxAtt;
        for (int j = 0; j < 3; j++) f[PfToneMasterAtt + j] = p.ToneMasterAtt[j];
        f[PfToneAbsLimit] = p.ToneAbsLimit;
        f[PfNoiseMaxSupp] = p.NoiseMaxSupp;
        f[PfMaxCurveDb] = p.MaxCurveDb;
        // the slopes of _vp_offset_and_mix above and below its corner, each a double in two floats, the first also in two halves whose products are exact
        float mix = rate < 26000 ? 0 : rate < 38000 ? .94f : rate > 46000 ? 1.275f : 1;
        for (int j = 0; j < 2; j++)
        {
            double slope = (j == 0 ? 0.005 : 0.0003) * mix;
            float high = (float)slope, big = 4097f * high, half = big - (big - high);
            (f[PfMix + j * 4], f[PfMix + j * 4 + 1], f[PfMix + j * 4 + 2], f[PfMix + j * 4 + 3]) = (high, (float)(slope - high), half, high - half);
        }
        // compared with a float: the smallest float that is not below it decides the same
        float threshold = (float)p.NormalThreshold;
        f[PfNormalThreshold] = threshold < p.NormalThreshold ? MathF.BitIncrement(threshold) : threshold;
        p.NoiseCompand.CopyTo(f, PfCompand);
        Curves(p.ToneAtt, (float)(rate * .5 / n), n, p.ToneCenterBoost, p.ToneDecay, f);

        var ath = VorbisEncoderTables.Instance.Ath;
        int k = 0;
        for (int i = 0; i < ath.Length - 1; i++)
        {
            int end = (int)Math.Round(FromOc((i + 1) * .125 - 2.0) * 2 * n / rate);
            float v = ath[i];
            if (k >= end) continue;
            float delta = (ath[i + 1] - v) / (end - k);
            for (; k < end && k < n; k++)
            {
                f[PfAth + k] = (float)(v + 100.0);
                v += delta;
            }
        }
        for (; k < n; k++) f[PfAth + k] = f[PfAth + k - 1];

        for (int i = 0; i < n; i++)
        {
            float half = Math.Clamp((float)(ToOc((i + .5) * rate / (2.0 * n)) * 2.0), 0, VorbisEncoderSetup.Bands - 1);
            int whole = (int)half;
            float del = half - whole;
            for (int j = 0; j < VorbisEncoderSetup.NoiseCurves; j++)
            {
                var off = p.NoiseOff[j];
                float next = whole + 1 < off.Length ? off[whole + 1] * del : 0;
                f[PfAth + (1 + j) * n + i] = (float)(off[whole] * (1.0 - del) + next);
            }
        }
        _i[at + PsyFloats] = Add(f);
    }

    // setup_tone_curves
    private static void Curves(float[] att, float binHz, int n, float centerBoost, float centerDecay, float[] result)
    {
        const int bands = VorbisEncoderSetup.Bands;
        var masks = VorbisEncoderTables.Instance.ToneMasks;
        var allAth = VorbisEncoderTables.Instance.Ath;
        var work = new float[bands * Levels * EhmerMax];
        var ath = new float[EhmerMax];
        var athc = new float[Levels * EhmerMax];
        for (int i = 0; i < bands; i++)
        {
            for (int j = 0; j < EhmerMax; j++)
            {
                float min = 999;
                for (int k = 0; k < 4; k++) min = Math.Min(min, allAth[Math.Min(j + k + i * 4, allAth.Length - 1)]);
                ath[j] = min;
            }
            for (int j = 0; j < Levels; j++)
                for (int k = 0; k < EhmerMax; k++)
                {
                    float adj = centerBoost + Math.Abs(EhmerOffset - k) * centerDecay;
                    if ((adj < 0 && centerBoost > 0) || (adj > 0 && centerBoost < 0)) adj = 0;
                    int at = (i * Levels + j) * EhmerMax + k;
                    work[at] = masks[(i * 6 + Math.Max(0, j - 2)) * EhmerMax + k] + adj;
                    work[at] += (float)(att[i] + 100.0 - Math.Max(2, j) * 10.0 - 30.0);
                    athc[j * EhmerMax + k] = Math.Max(ath[k] + (float)(100.0 - j * 10f - 30.0), work[at]);
                }
            // the lower a level, the lower its curve
            for (int j = 1; j < Levels; j++)
                for (int k = 0; k < EhmerMax; k++)
                {
                    athc[j * EhmerMax + k] = Math.Min(athc[j * EhmerMax + k], athc[(j - 1) * EhmerMax + k]);
                    int at = (i * Levels + j) * EhmerMax + k;
                    work[at] = Math.Min(work[at], athc[j * EhmerMax + k]);
                }
        }

        var brute = new float[n];
        for (int i = 0; i < bands; i++)
        {
            int bin = (int)Math.Floor(FromOc(i * .5) / binHz);
            int lo = Math.Max(Math.Min((int)Math.Ceiling(ToOc(bin * binHz + 1) * 2), i), 0), hi = Math.Min((int)Math.Floor(ToOc((bin + 1) * binHz) * 2), bands - 1);
            for (int m = 0; m < Levels; m++)
            {
                Array.Fill(brute, 999f);
                for (int k = lo; k <= hi; k++) Lower(k, k);
                if (i + 1 < bands) Lower(i + 1, i);
                int to = PfCurves + (i * Levels + m) * CurveStride;
                for (int j = 0; j < EhmerMax; j++)
                {
                    int b = (int)(FromOc(j * .125 + i * .5 - 2.0) / binHz);
                    result[to + 2 + j] = b < 0 || b >= n ? -999 : brute[b];
                }
                int first = 0, last = EhmerMax - 1;
                while (first < EhmerOffset && !(result[to + 2 + first] > -200f)) first++;
                while (last > EhmerOffset + 1 && !(result[to + 2 + last] > -200f)) last--;
                (result[to], result[to + 1]) = (first, last);

                // The curve of band `curve`, drawn where that of band `place` is
                void Lower(int curve, int place)
                {
                    int l = 0, from = (curve * Levels + m) * EhmerMax;
                    for (int j = 0; j < EhmerMax; j++)
                    {
                        int loBin = Math.Clamp((int)(FromOc(j * .125 + place * .5 - 2.0625) / binHz), 0, n), hiBin = Math.Clamp((int)(FromOc(j * .125 + place * .5 - 1.9375) / binHz + 1), 0, n);
                        if (loBin < l) l = loBin;
                        for (; l < hiBin; l++) brute[l] = Math.Min(brute[l], work[from + j]);
                    }
                    for (; l < n; l++) brute[l] = Math.Min(brute[l], work[from + EhmerMax - 1]);
                }
            }
        }
    }

    // stereo_threshholds, stereo_threshholds_limited
    private static readonly float[] s_points = { 0, .5f, 1, 1.5f, 2.5f, 4.5f, 8.5f, 16.5f, 9e10f }, s_pointsLimited = { 0, .5f, 1, 1.5f, 2, 2.5f, 4.5f, 8.5f, 9e10f };

    private void Coupling()
    {
        var g = _setup.Global;
        for (int w = 0; w < 2; w++)
            for (int k = 0; k < VorbisEncoderSetup.Blobs; k++)
            {
                _i[PointLimit + w * 16 + k] = g.CouplingPointLimit[w][k];
                _i[SlidingLowpass + w * 16 + k] = g.SlidingLowpass[w][k];
                int at = CouplingPoints + (w * VorbisEncoderSetup.Blobs + k) * 2;
                _f[at] = s_points[g.CouplingPrePointAmp[k]];
                _f[at + 1] = (_setup.BlockSizes[w] / 2 > 1000 ? s_pointsLimited : s_points)[g.CouplingPostPointAmp[k]];
            }
    }

    // floor1_look
    private void AddFloor(VorbisEncoderSetup.Floor f)
    {
        var r = new int[FloorInts];
        int posts = f.PostCount;
        r[FloorPartitions] = f.Partitions;
        r[FloorMult] = f.Mult;
        r[FloorN] = f.Posts[1];
        r[FloorPosts] = posts;
        r[FloorQuantQ] = f.Mult switch { 1 => 256, 2 => 128, 3 => 86, _ => 64 };
        r[FloorQuantBits] = Ilog(r[FloorQuantQ] - 1);
        r[FloorFloats] = Add(new[] { f.MaxOver, f.MaxUnder, f.MaxErr, f.TwoFitWeight, f.TwoFitAtten });
        for (int i = 0; i < f.Partitions; i++)
        {
            int k = r[FloorClass + i] = f.PartitionClass[i];
            (r[FloorClassDim + k], r[FloorClassSubs + k], r[FloorClassBook + k]) = (f.ClassDim[k], f.ClassSubs[k], f.ClassBook[k]);
            for (int s = 0; s < 1 << f.ClassSubs[k]; s++) r[FloorSubBook + k * 8 + s] = f.ClassSubBook[k][s];
        }
        var order = Enumerable.Range(0, posts).OrderBy(i => f.Posts[i]).ToArray();
        for (int i = 0; i < posts; i++)
        {
            r[FloorPost + i] = f.Posts[i];
            r[FloorForward + i] = order[i];
            r[FloorReverse + order[i]] = i;
            r[FloorSorted + i] = f.Posts[order[i]];
        }
        for (int i = 2; i < posts; i++)
        {
            int lo = 0, hi = 1, lx = 0, hx = f.Posts[1], current = f.Posts[i];
            for (int j = 0; j < i; j++)
            {
                int x = f.Posts[j];
                if (x > lx && x < current) (lo, lx) = (j, x);
                if (x < hx && x > current) (hi, hx) = (j, x);
            }
            (r[FloorLow + i], r[FloorHigh + i]) = (lo, hi);
        }
        Add(r);
    }

    // vorbis_book_init_encode
    private void AddBooks()
    {
        int at = Add(new int[_setup.Books.Count * BookStride]);
        foreach (var b in _setup.Books)
        {
            _i[at + BookDim] = b.Dim;
            _i[at + BookEntries] = b.Entries;
            _i[at + BookQuantVals] = QuantVals(b);
            _i[at + BookMin] = (int)Math.Round(Unpack(b.QuantMin));
            _i[at + BookDelta] = (int)Math.Round(Unpack(b.QuantDelta));
            _i[at + BookCodes] = Add(Words(b.Lengths));
            _i[at + BookLengths] = Add(Array.ConvertAll(b.Lengths, l => (int)l));
            at += BookStride;
        }
    }

    // _float32_unpack
    private static float Unpack(int v)
    {
        double mantissa = v & 0x1fffff;
        if (v < 0) mantissa = -mantissa;
        return (float)Math.ScaleB(mantissa, Math.Clamp((v & 0x7fe00000) >> 21, 788 - 63, 788 + 63) - 788);
    }

    // _book_maptype1_quantvals: the largest number whose power to the dimensions is not above the entries
    private static int QuantVals(VorbisStaticBook b)
    {
        if (b.Entries < 1) return 0;
        int vals = 1;
        while (Power(vals + 1) <= b.Entries) vals++;
        return vals;

        long Power(long v)
        {
            long p = 1;
            for (int i = 0; i < b.Dim && p <= b.Entries; i++) p *= v;
            return p;
        }
    }

    // _make_words: the codewords, first bit lowest
    private static int[] Words(byte[] lengths)
    {
        var marker = new uint[33];
        var words = new int[lengths.Length];
        for (int i = 0; i < lengths.Length; i++)
        {
            int length = lengths[i];
            if (length == 0) continue;
            uint entry = marker[length], word = 0;
            for (int j = 0; j < length; j++) word = word << 1 | entry >> j & 1;
            words[i] = (int)word;
            for (int j = length; j > 0; j--)
            {
                if ((marker[j] & 1) != 0)
                {
                    if (j == 1) marker[1]++;
                    else marker[j] = marker[j - 1] << 1;
                    break;
                }
                marker[j]++;
            }
            for (int j = length + 1; j < 33 && marker[j] >> 1 == entry; j++)
            {
                entry = marker[j];
                marker[j] = marker[j - 1] << 1;
            }
        }
        return words;
    }

    // res0_look
    private void AddResidue(VorbisEncoderSetup.Residue res)
    {
        var r = new int[ResInts];
        r[ResType] = res.Type;
        r[ResBegin] = res.Begin;
        r[ResEnd] = res.End;
        r[ResGrouping] = res.Grouping;
        r[ResClasses] = res.Partitions;
        r[ResPhraseBook] = res.GroupBook;
        r[ResScale] = Add(new[] { (float)(100.0 / res.Grouping) });
        Array.Fill(r, -1, ResPartBooks, 64 * 8);
        for (int j = 0, book = 0; j < res.Partitions; j++)
        {
            r[ResSecond + j] = res.SecondStages[j];
            r[ResStages] = Math.Max(r[ResStages], Ilog(res.SecondStages[j]));
            if (j < res.Metric1.Length) r[ResMetric1 + j] = res.Metric1[j];
            if (j < res.Metric2.Length) r[ResMetric2 + j] = res.Metric2[j];
            for (int k = 0; k < 8; k++)
                if ((res.SecondStages[j] >> k & 1) != 0) r[ResPartBooks + j * 8 + k] = res.Books[book++];
        }
        Add(r);
    }

    // _ve_envelope_init
    private void AddEnvelope()
    {
        var f = new float[EfCount];
        for (int i = 0; i < 128; i++)
        {
            float s = (float)Math.Sin(i / 127.0 * Math.PI);
            f[EfWindow + i] = s * s;
        }
        for (int j = 0; j < EnvelopeBands; j++)
        {
            float total = 0;
            for (int i = 0; i < BandLines[j]; i++) total += f[EfBands + j * 8 + i] = (float)Math.Sin((i + .5) / BandLines[j] * Math.PI);
            f[EfTotals + j] = (float)(1.0 / total);
            f[EfPre + j] = _setup.Global.PreEchoThreshold[j];
            f[EfPost + j] = _setup.Global.PostEchoThreshold[j];
        }
        f[EfPenalty] = _setup.Global.StretchPenalty;
        f[EfMinEnergy] = _setup.Global.PreEchoMinEnergy;
        _i[EnvelopeF] = Add(f);
    }

    // vorbis_bitrate_init
    private void AddBitrate()
    {
        double half = _setup.BlockSizes[0] >> 1;
        int PerShort(int rate) => (int)Math.Round(1.0 * rate * half / _setup.SampleRate);
        _i[ShortPerLong] = _setup.BlockSizes[1] / _setup.BlockSizes[0];
        _i[BitsPerShortAvg] = PerShort(_setup.BitrateAverage);
        _i[BitsPerShortMin] = PerShort(_setup.BitrateMin);
        _i[BitsPerShortMax] = PerShort(_setup.BitrateMax);
        _i[ReservoirBits] = _setup.ReservoirBits;
        _i[DesiredFill] = (int)(_setup.ReservoirBits * _setup.ReservoirBias);
        double limit = 15.0 / (_setup.AverageDamping == 0 ? 1 : _setup.AverageDamping), rest = limit - (float)limit;
        _i[BitrateF] = Add(new[] { (float)limit, (float)rest, (float)(rest - (float)rest), _setup.SampleRate });
    }

    // What a packet of a size can take at the most, in bits
    private int MostBits(int w)
    {
        int Longest(int book) => _setup.Books[book].Lengths.Max();
        var map = _setup.Mappings[w];
        long bits = 1 + 1 + 2;
        for (int c = 0; c < _setup.Channels; c++)
        {
            var f = _setup.Floors[map.FloorSubmap[map.Submaps > 1 ? map.Mux[c] : 0]];
            bits += 1 + 2 * 8;
            for (int i = 0; i < f.Partitions; i++)
            {
                int k = f.PartitionClass[i];
                if (f.ClassSubs[k] != 0) bits += Longest(f.ClassBook[k]);
                bits += f.ClassDim[k] * Enumerable.Range(0, 1 << f.ClassSubs[k]).Max(s => f.ClassSubBook[k][s] < 0 ? 0 : Longest(f.ClassSubBook[k][s]));
            }
        }
        for (int s = 0; s < map.Submaps; s++)
        {
            var r = _setup.Residues[map.ResidueSubmap[s]];
            int vectors = r.Type == 2 ? 1 : Enumerable.Range(0, _setup.Channels).Count(c => map.Submaps == 1 || map.Mux[c] == s), partitions = (r.End - r.Begin) / r.Grouping, most = 0;
            for (int j = 0, book = 0; j < r.Partitions; j++)
            {
                int sum = 0;
                for (int k = 0; k < 8; k++)
                    if ((r.SecondStages[j] >> k & 1) != 0)
                    {
                        int id = r.Books[book++];
                        sum += r.Grouping / _setup.Books[id].Dim * Longest(id);
                    }
                most = Math.Max(most, sum);
            }
            int dim = _setup.Books[r.GroupBook].Dim;
            bits += (long)vectors * ((partitions + dim - 1) / dim * Longest(r.GroupBook) + (long)partitions * most);
        }
        return checked((int)bits);
    }
}
