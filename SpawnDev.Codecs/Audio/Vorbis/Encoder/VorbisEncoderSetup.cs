// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// What libvorbis's encoder works with (codec_setup_info), from the settings: a port of vorbisenc.c (BSD-3-Clause), with the same arithmetic in float and in double, for the numbers end up in
// the headers and in every decision of the encoder. And the three header packets (info.c, codebook.c and the pack functions of floor 1, residue and mapping).

using System.Numerics;
using System.Text;
using Field = SpawnDev.Codecs.Audio.Vorbis.VorbisTemplateField;
using Value = SpawnDev.Codecs.Audio.Vorbis.VorbisEncoderTables.Value;

namespace SpawnDev.Codecs.Audio.Vorbis;

internal sealed class VorbisEncoderSetup
{
    public const int Blobs = 15;                    // PACKETBLOBS: the variants of a packet that a managed bitrate chooses from
    public const int Bands = 17;                    // P_BANDS
    public const int NoiseCurves = 3;               // P_NOISECURVES
    public const int CompandLevels = 40;            // NOISE_COMPAND_LEVELS

    /// <summary>vorbis_info_floor1.</summary>
    public sealed class Floor
    {
        public int Partitions, Mult, N;
        public int[] PartitionClass = null!, ClassDim = null!, ClassSubs = null!, ClassBook = null!, Posts = null!;
        public int[][] ClassSubBook = null!;
        public float MaxOver, MaxUnder, MaxErr, TwoFitWeight, TwoFitAtten;
        /// <summary>The number of posts, with the two at the ends.</summary>
        public int PostCount;
    }

    /// <summary>vorbis_info_residue0.</summary>
    public sealed class Residue
    {
        public int Type, Begin, End, Grouping, Partitions, GroupBook;
        public int[] SecondStages = new int[64], Metric1 = null!, Metric2 = null!;
        public List<int> Books = new();
    }

    /// <summary>vorbis_info_mapping0.</summary>
    public sealed class Mapping
    {
        public int Submaps, CouplingSteps;
        public int[] Mux = null!, FloorSubmap = null!, ResidueSubmap = null!, CouplingMag = null!, CouplingAng = null!;
    }

    /// <summary>vorbis_info_psy: the model of one of the four kinds of block (impulse, padding, transition, long).</summary>
    public sealed class Psy
    {
        public int BlockFlag, NoiseMaskP, NoiseWindowLoMin, NoiseWindowHiMin, NoiseWindowFixed, NormalP, NormalStart, NormalPartition;
        public float AthAdjAtt, AthMaxAtt, ToneCenterBoost, ToneDecay, ToneAbsLimit, NoiseMaxSupp, NoiseWindowLo, NoiseWindowHi, MaxCurveDb;
        public float[] ToneMasterAtt = new float[NoiseCurves], ToneAtt = new float[Bands], NoiseCompand = new float[CompandLevels];
        public float[][] NoiseOff = { new float[Bands], new float[Bands], new float[Bands] };
        public double NormalThreshold;
    }

    /// <summary>vorbis_info_psy_global.</summary>
    public sealed class PsyGlobal
    {
        public int EighthOctaveLines;
        public float[] PreEchoThreshold = null!, PostEchoThreshold = null!;
        public float StretchPenalty, PreEchoMinEnergy, AmpMaxAttPerSec;
        public int[] CouplingPkHz = null!, CouplingPrePointAmp = null!, CouplingPostPointAmp = null!;
        public int[][] CouplingPointLimit = null!, SlidingLowpass = null!;
    }

    public readonly int Channels, SampleRate;
    public readonly int[] BlockSizes = new int[2];
    public readonly List<VorbisStaticBook> Books = new();
    public readonly List<Floor> Floors = new();
    public readonly List<Residue> Residues = new();
    public readonly List<Mapping> Mappings = new();
    public readonly Psy[] Psys;
    public readonly PsyGlobal Global;
    /// <summary>Modes and mappings: 2, or 1 if there is one block size only. Mode 1 is the long one.</summary>
    public readonly int Modes;

    // highlevel_encode_setup and vorbis_info
    public readonly bool Managed;
    /// <summary>Whether the encoder chooses among the variants of a packet: a held bitrate without a reservoir is set up as one, but then it is not held (vorbis_bitrate_init).</summary>
    public bool HoldsBitrate => Managed && ReservoirBits > 0;
    public readonly int BitrateMin, BitrateAverage, BitrateMax, BitrateNominal, ReservoirBits;
    public readonly double ReservoirBias, AverageDamping, LowpassKHz, BaseSetting;

    private readonly List<int> _bookIds = new();
    private readonly VorbisEncoderTables _tables = VorbisEncoderTables.Instance;
    private readonly Value _template;

    public VorbisEncoderSetup(int sampleRate, int channels, VorbisEncodeOptions options)
    {
        if (channels is < 1 or > 255) throw new ArgumentOutOfRangeException(nameof(channels), "Vorbis has 1 to 255 channels.");
        Channels = channels;
        SampleRate = sampleRate;

        // vorbis_encode_setup_vbr, vorbis_encode_setup_managed
        double request;
        bool byRate = options.Bitrate != null || options.MaxBitrate != null || options.MinBitrate != null;
        if (byRate)
        {
            int nominal = options.Bitrate ?? -1, max = options.MaxBitrate ?? -1, min = options.MinBitrate ?? -1;
            BitrateAverage = nominal;
            if (nominal <= 0)
                nominal = max > 0 ? min > 0 ? (int)(((long)max + min) * .5) : (int)(max * .875) : min > 0 ? min : throw new ArgumentException("A bitrate has to be above 0.", nameof(options));
            BitrateMin = min;
            BitrateMax = max;
            request = nominal;
            ReservoirBits = checked(nominal * 2);
            if (options.ReservoirBits != null || options.ReservoirBias != .1 || options.AverageDamping != 1.5)
            {
                // OV_ECTL_RATEMANAGE2_SET takes the bitrates in kb/s
                (int low, int average, int high) = (min / 1000, BitrateAverage / 1000, max / 1000);
                if ((low > 0 && average > 0 && low > average) || (high > 0 && average > 0 && high < average) || (low > 0 && high > 0 && low > high))
                    throw new ArgumentException("The lowest bitrate is above the average or the highest, or the highest below the average.", nameof(options));
                (BitrateMin, BitrateAverage, BitrateMax) = (low * 1000, average * 1000, high * 1000);
                ReservoirBits = options.ReservoirBits ?? ReservoirBits;
            }
            if (options.AverageDamping <= 0) throw new ArgumentOutOfRangeException(nameof(options), "AverageDamping has to be above 0.");
            if (options.ReservoirBias is < 0 or > 1) throw new ArgumentOutOfRangeException(nameof(options), "ReservoirBias is from 0 to 1.");
            if (ReservoirBits < 0) throw new ArgumentOutOfRangeException(nameof(options), "ReservoirBits cannot be below 0.");
            ReservoirBias = options.ReservoirBias;
            AverageDamping = options.AverageDamping;
            Managed = options.ManageBitrate;
        }
        else
        {
            float quality = (float)(options.Quality + .0000001);
            if (quality >= 1) quality = .9999f;
            request = quality;
        }
        _template = Template(options.Coupling ? channels : -1, channels, sampleRate, request, byRate, out double setting);
        if (_template.IsNull)
            throw new NotSupportedException(byRate ? $"libvorbis has no setting for {request:F0} b/s with {channels} channels at {sampleRate} Hz." : $"The quality is from -0.1 to 1.0, the sample rate from 8000 to 200000 Hz.");
        BaseSetting = setting;

        // vorbis_encode_setup_setting
        int s = (int)setting;
        double ds = setting - s;
        LowpassKHz = options.LowpassKHz is double lowpass ? Math.Clamp(lowpass, 2, 99) : Between(F(Field.Lowpass), s, ds);
        double athFloat = Math.Clamp(Between(F(Field.AthFloat), s, ds), -200, -80), athAbs = Between(F(Field.AthAbs), s, ds);
        double impulse = Math.Clamp(options.ImpulseNoiseTune, -15, 0);

        // vorbis_encode_setup_init
        BlockSizes[0] = F(Field.BlockSizeShort)[s].Int;
        BlockSizes[1] = F(Field.BlockSizeLong)[s].Int;
        Modes = BlockSizes[0] == BlockSizes[1] ? 1 : 2;
        for (int i = 0; i < F(Field.FloorMappings).Int; i++) AddFloor(F(Field.FloorMappingList)[i][s].Int);
        Global = GlobalPsy(s, ds);
        Stereo((float)setting);

        Psys = new Psy[Modes == 1 ? 2 : 4];
        for (int block = 0; block < Psys.Length; block++)
        {
            var p = Psys[block] = PsyOf(block, s);
            ToneMask(p, s, ds, F(block == 0 ? Field.ToneAdjImpulse : block == 3 ? Field.ToneAdjLong : Field.ToneAdjOther));
            Compand(p, s, ds, F(block < 2 ? Field.NoiseCompandShortMapping : Field.NoiseCompandLongMapping));
            p.ToneAbsLimit = (float)Between(F(Field.ToneSuppress), s, ds);
            NoiseBias(p, block, s, ds, F(Field.NoiseBiasImpulse + block), block == 0 ? impulse : 0);
            p.AthAdjAtt = (float)athFloat;
            p.AthMaxAtt = (float)athAbs;
        }
        AddMappings(s);
        BitrateNominal = BitrateAverage > 0 ? BitrateAverage : F(Field.RateMapping).IsNull ? -1 : (int)(Between(F(Field.RateMapping), s, ds) * channels);
    }

    private Value F(Field field) => _template[(int)field];

    private static double Between(Value table, int s, double ds) => table[s].Number * (1.0 - ds) + table[s + 1].Number * ds;

    // get_setup_template. (libvorbis divides a bitrate by the -1 that asks for a template without coupling, and so has none for a bitrate; here it is the rate of a channel there too.)
    private Value Template(int coupling, int channels, int sampleRate, double request, bool byRate, out double setting)
    {
        if (byRate) request /= channels;
        for (int t = 0; t < _tables.Templates.Count; t++)
        {
            var f = _tables.Templates[t];
            int restriction = f[(int)Field.CouplingRestriction].Int;
            if ((restriction != -1 && restriction != coupling) || sampleRate < f[(int)Field.MinSampleRate].Int || sampleRate > f[(int)Field.MaxSampleRate].Int) continue;
            int mappings = f[(int)Field.Mappings].Int, j = 0;
            var map = f[(int)(byRate ? Field.RateMapping : Field.QualityMapping)];
            if (request < map[0].Number || request > map[mappings].Number) continue;
            while (j < mappings && !(request >= map[j].Number && request < map[j + 1].Number)) j++;
            if (j == mappings) setting = j - .001;
            else
            {
                float low = map[j].Float, high = map[j + 1].Float, del = (float)((request - low) / (high - low));
                setting = (float)(j + del);
            }
            return f;
        }
        setting = 0;
        return default;
    }

    // vorbis_encode_floor_setup
    private void AddFloor(int x)
    {
        var f = F(Field.FloorParams)[x];
        var floor = new Floor
        {
            Partitions = f[0].Int, PartitionClass = f[1].Ints, ClassDim = f[2].Ints, ClassSubs = f[3].Ints, ClassBook = (int[])f[4].Ints.Clone(), Mult = f[6].Int, Posts = f[7].Ints,
            ClassSubBook = Enumerable.Range(0, 16).Select(i => (int[])f[5][i].Ints.Clone()).ToArray(),
            MaxOver = f[8].Float, MaxUnder = f[9].Float, MaxErr = f[10].Float, TwoFitWeight = f[11].Float, TwoFitAtten = f[12].Float, N = f[13].Int, PostCount = 2,
        };
        int classes = 0, books = -1;
        for (int i = 0; i < floor.Partitions; i++)
        {
            classes = Math.Max(classes, floor.PartitionClass[i] + 1);
            floor.PostCount += floor.ClassDim[floor.PartitionClass[i]];
        }
        for (int i = 0; i < classes; i++)
        {
            books = Math.Max(books, floor.ClassBook[i]);
            floor.ClassBook[i] += Books.Count;
            for (int k = 0; k < 1 << floor.ClassSubs[i]; k++)
            {
                books = Math.Max(books, floor.ClassSubBook[i][k]);
                if (floor.ClassSubBook[i][k] >= 0) floor.ClassSubBook[i][k] += Books.Count;
            }
        }
        for (int i = 0; i <= books; i++) AddBook(F(Field.FloorBooks)[x][i].Int);
        Floors.Add(floor);
    }

    private int AddBook(int id)
    {
        _bookIds.Add(id);
        Books.Add(_tables.Books[id]);
        return Books.Count - 1;
    }

    // book_dup_or_new
    private int Book(int id)
    {
        int at = _bookIds.IndexOf(id);
        return at >= 0 ? at : AddBook(id);
    }

    // The place between two entries of a table that another table maps the setting to
    private static (int, double) Mapped(Value map, int s, double ds)
    {
        ds = Between(map, s, ds);
        s = (int)ds;
        ds -= s;
        return ds == 0 && s > 0 ? (s - 1, 1.0) : (s, ds);
    }

    // vorbis_encode_global_psych_setup
    private PsyGlobal GlobalPsy(int s, double ds)
    {
        var all = F(Field.GlobalParams);
        var g = all[(int)F(Field.GlobalMapping)[s].Number];
        (int i, double di) = Mapped(F(Field.GlobalMapping), s, ds);
        float[] Thresholds(int field)
        {
            var t = Array.ConvertAll(g[field].Doubles, v => (float)v);
            for (int k = 0; k < 4; k++) t[k] = (float)(all[i][field][k].Float * (1.0 - di) + all[i + 1][field][k].Float * di);
            return t;
        }
        return new PsyGlobal
        {
            EighthOctaveLines = g[0].Int, PreEchoThreshold = Thresholds(1), PostEchoThreshold = Thresholds(2), StretchPenalty = g[3].Float, PreEchoMinEnergy = g[4].Float, AmpMaxAttPerSec = -6,
            CouplingPkHz = (int[])g[6].Ints.Clone(), CouplingPointLimit = new[] { (int[])g[7][0].Ints.Clone(), (int[])g[7][1].Ints.Clone() }, CouplingPrePointAmp = g[8].Ints,
            CouplingPostPointAmp = g[9].Ints, SlidingLowpass = new[] { (int[])g[10][0].Ints.Clone(), (int[])g[10][1].Ints.Clone() },
        };
    }

    // vorbis_encode_global_stereo
    private void Stereo(float setting)
    {
        var modes = F(Field.StereoModes);
        if (modes.IsNull)
        {
            for (int i = 0; i < Blobs; i++) (Global.SlidingLowpass[0][i], Global.SlidingLowpass[1][i]) = (BlockSizes[0], BlockSizes[1]);
            return;
        }
        int s = (int)setting;
        double ds = setting - s;
        Global.CouplingPrePointAmp = modes[s][0].Ints;
        Global.CouplingPostPointAmp = modes[s][1].Ints;
        for (int i = 0; i < Blobs; i++)
        {
            int blob = Managed ? i : Blobs / 2;
            float kHz = (float)(modes[s][2][blob].Float * (1.0 - ds) + modes[s + 1][2][blob].Float * ds), lowpass = (float)(modes[s][3][blob].Float * (1.0 - ds) + modes[s + 1][3][blob].Float * ds);
            Global.CouplingPkHz[i] = (int)kHz;
            for (int w = 0; w < 2; w++)
            {
                Global.CouplingPointLimit[w][i] = (int)(kHz * 1000.0 / SampleRate * BlockSizes[w]);
                Global.SlidingLowpass[w][i] = (int)(lowpass * 1000.0 / SampleRate * BlockSizes[w]);
            }
        }
    }

    // vorbis_encode_psyset_setup
    private Psy PsyOf(int block, int s)
    {
        var t = _tables.PsyTemplate;
        int w = block >> 1;
        return new Psy
        {
            BlockFlag = w, NoiseMaskP = t[8].Int, NoiseWindowLo = t[10].Float, NoiseWindowHi = t[11].Float,
            NormalP = 1, NormalStart = F(Field.NoiseNormalStart)[w][s].Int, NormalPartition = F(Field.NoiseNormalPartition)[w][s].Int, NormalThreshold = F(Field.NoiseNormalThreshold)[s].Number,
        };
    }

    // vorbis_encode_tonemask_setup
    private void ToneMask(Psy p, int s, double ds, Value adjust)
    {
        var att = F(Field.ToneMasterAtt);
        for (int i = 0; i < NoiseCurves; i++) p.ToneMasterAtt[i] = (float)(att[s][i].Number * (1.0 - ds) + att[s + 1][i].Number * ds);
        p.ToneCenterBoost = (float)(att[s][3].Float * (1.0 - ds) + att[s + 1][3].Float * ds);
        p.ToneDecay = (float)(att[s][4].Float * (1.0 - ds) + att[s + 1][4].Float * ds);
        p.MaxCurveDb = (float)Between(F(Field.Tone0dB), s, ds);
        for (int i = 0; i < Bands; i++) p.ToneAtt[i] = (float)(adjust[s][i].Number * (1.0 - ds) + adjust[s + 1][i].Number * ds);
    }

    // vorbis_encode_compand_setup
    private void Compand(Psy p, int s, double ds, Value map)
    {
        (s, ds) = Mapped(map, s, ds);
        var compand = F(Field.NoiseCompand);
        // the second of two entries counts with a share of 0 where there is none (a mapping to the last entry)
        for (int i = 0; i < CompandLevels; i++) p.NoiseCompand[i] = (float)(compand[s][i].Number * (1.0 - ds) + (ds == 0 ? 0 : compand[s + 1][i].Number * ds));
    }

    // vorbis_encode_noisebias_setup
    private void NoiseBias(Psy p, int block, int s, double ds, Value bias, double userBias)
    {
        p.NoiseMaxSupp = (float)Between(F(Field.NoiseSuppress), s, ds);
        var guard = F(Field.NoiseGuards)[block];
        (p.NoiseWindowLoMin, p.NoiseWindowHiMin, p.NoiseWindowFixed) = (guard[0].Int, guard[1].Int, guard[2].Int);
        for (int j = 0; j < NoiseCurves; j++)
        {
            var off = p.NoiseOff[j];
            for (int i = 0; i < Bands; i++) off[i] = (float)(bias[s][j][i].Number * (1.0 - ds) + bias[s + 1][j][i].Number * ds);
            float min = off[0] + 6;
            for (int i = 0; i < Bands; i++) off[i] = Math.Max((float)(off[i] + userBias), min);
        }
    }

    // vorbis_encode_map_n_res_setup
    private void AddMappings(int s)
    {
        var maps = F(Field.Maps)[s];
        for (int i = 0; i < Modes; i++)
        {
            var m = maps[0][i];
            Mappings.Add(new Mapping { Submaps = m[0].Int, Mux = m[1].Ints, FloorSubmap = m[2].Ints, ResidueSubmap = m[3].Ints, CouplingSteps = m[4].Int, CouplingMag = m[5].Ints, CouplingAng = m[6].Ints });
            for (int j = 0; j < m[0].Int; j++) SetResidue(m[3][j].Int, i, maps[1][m[3][j].Int]);
        }
    }

    // vorbis_encode_residue_setup
    private void SetResidue(int number, int block, Value res)
    {
        var info = res[3];
        var r = new Residue { Type = res[0].Int, Begin = info[0].Int, Grouping = res[2].Int, Partitions = info[3].Int, Metric1 = info[6].Ints, Metric2 = info[7].Ints };
        while (Residues.Count <= number) Residues.Add(null!);
        Residues[number] = r;
        var books = res[Managed ? 7 : 6];
        r.GroupBook = Book(res[Managed ? 5 : 4].Int);
        for (int i = 0; i < r.Partitions; i++)
            for (int k = 0; k < 4; k++)
                if (books[i][k].Int >= 0)
                {
                    r.SecondStages[i] |= 1 << k;
                    r.Books.Add(Book(books[i][k].Int));
                }

        // the lowpass and the point where the coupling ends set how far the residue goes
        double nyquist = SampleRate / 2.0, freq = Math.Min(LowpassKHz * 1000, nyquist);
        int half = BlockSizes[block] >> 1;
        Floors[block].N = (int)(freq / nyquist * half);
        if (res[1].Int == 1) freq = Math.Min(Global.CouplingPkHz[Managed ? Blobs - 1 : Blobs / 2] * 1000.0, nyquist);
        else if (res[1].Int == 2) freq = 250;
        int channels = 1;
        if (r.Type == 2)
        {
            // the channels of the first submap with this residue, interleaved
            channels = 0;
            foreach (var m in Mappings)
                for (int j = 0; j < m.Submaps && channels == 0; j++)
                    if (m.ResidueSubmap[j] == number)
                        for (int k = 0; k < Channels; k++) channels += m.Mux[k] == j ? 1 : 0;
        }
        r.End = r.Type == 2 ? (int)(freq / nyquist * half * channels / r.Grouping + .9) * r.Grouping : (int)(freq / nyquist * half / r.Grouping + .9) * r.Grouping;
        if (r.End > half * channels) r.End = half * channels / r.Grouping * r.Grouping;
        if (r.End == 0) r.End = r.Grouping;
    }

    // ---- the header packets ----

    private static int Ilog(int v) => 32 - BitOperations.LeadingZeroCount((uint)v);

    private static VorbisBitWriter Packet(int type)
    {
        var w = new VorbisBitWriter();
        w.WriteBits((uint)type, 8);
        foreach (char c in "vorbis") w.WriteBits(c, 8);
        return w;
    }

    /// <summary>The identification header (_vorbis_pack_info).</summary>
    public byte[] IdentificationPacket()
    {
        var w = Packet(1);
        w.WriteBits(0, 32);
        w.WriteBits((uint)Channels, 8);
        w.WriteBits((uint)SampleRate, 32);
        w.WriteBits((uint)BitrateMax, 32);
        w.WriteBits((uint)BitrateNominal, 32);
        w.WriteBits((uint)BitrateMin, 32);
        w.WriteBits((uint)Ilog(BlockSizes[0] - 1), 4);
        w.WriteBits((uint)Ilog(BlockSizes[1] - 1), 4);
        w.WriteBits(1, 1);
        return w.ToArray();
    }

    /// <summary>The comment header (_vorbis_pack_comment).</summary>
    public static byte[] CommentPacket(string vendor, IReadOnlyList<string>? comments)
    {
        var w = Packet(3);
        void Text(string text)
        {
            var bytes = Encoding.UTF8.GetBytes(text);
            w.WriteBits((uint)bytes.Length, 32);
            foreach (byte b in bytes) w.WriteBits(b, 8);
        }
        Text(vendor);
        w.WriteBits((uint)(comments?.Count ?? 0), 32);
        foreach (string comment in comments ?? Array.Empty<string>()) Text(comment);
        w.WriteBits(1, 1);
        return w.ToArray();
    }

    /// <summary>The setup header (_vorbis_pack_books).</summary>
    public byte[] SetupPacket()
    {
        var w = Packet(5);
        void Put(int value, int bits) => w.WriteBits((uint)value, bits);
        Put(Books.Count - 1, 8);
        foreach (var book in Books) PackBook(book, Put);
        Put(0, 6);
        Put(0, 16);
        Put(Floors.Count - 1, 6);
        foreach (var floor in Floors)
        {
            Put(1, 16);
            PackFloor(floor, Put);
        }
        Put(Residues.Count - 1, 6);
        foreach (var r in Residues)
        {
            Put(r.Type, 16);
            Put(r.Begin, 24);
            Put(r.End, 24);
            Put(r.Grouping - 1, 24);
            Put(r.Partitions - 1, 6);
            Put(r.GroupBook, 8);
            for (int j = 0; j < r.Partitions; j++)
            {
                int stages = r.SecondStages[j];
                Put(stages & 7, 3);
                Put(stages > 7 ? 1 : 0, 1);
                if (stages > 7) Put(stages >> 3, 5);
            }
            foreach (int book in r.Books) Put(book, 8);
        }
        Put(Mappings.Count - 1, 6);
        foreach (var m in Mappings)
        {
            Put(0, 16);
            Put(m.Submaps > 1 ? 1 : 0, 1);
            if (m.Submaps > 1) Put(m.Submaps - 1, 4);
            Put(m.CouplingSteps > 0 ? 1 : 0, 1);
            if (m.CouplingSteps > 0) Put(m.CouplingSteps - 1, 8);
            for (int i = 0; i < m.CouplingSteps; i++)
            {
                Put(m.CouplingMag[i], Ilog(Channels - 1));
                Put(m.CouplingAng[i], Ilog(Channels - 1));
            }
            Put(0, 2);
            if (m.Submaps > 1)
                for (int i = 0; i < Channels; i++) Put(m.Mux[i], 4);
            for (int i = 0; i < m.Submaps; i++)
            {
                Put(0, 8);
                Put(m.FloorSubmap[i], 8);
                Put(m.ResidueSubmap[i], 8);
            }
        }
        Put(Modes - 1, 6);
        for (int i = 0; i < Modes; i++)
        {
            Put(i, 1);
            Put(0, 16);
            Put(0, 16);
            Put(i, 8);
        }
        Put(1, 1);
        return w.ToArray();
    }

    // vorbis_staticbook_pack
    private static void PackBook(VorbisStaticBook c, Action<int, int> put)
    {
        var lengths = c.Lengths;
        put(0x564342, 24);
        put(c.Dim, 16);
        put(c.Entries, 24);
        int i = 1;
        while (i < c.Entries && lengths[i - 1] != 0 && lengths[i] >= lengths[i - 1]) i++;
        if (i == c.Entries)
        {
            // ordered: how many codewords there are of each length
            int count = 0;
            put(1, 1);
            put(lengths[0] - 1, 5);
            for (i = 1; i < c.Entries; i++)
                for (int j = lengths[i - 1]; j < lengths[i]; j++)
                {
                    put(i - count, Ilog(c.Entries - count));
                    count = i;
                }
            put(c.Entries - count, Ilog(c.Entries - count));
        }
        else
        {
            bool sparse = Array.IndexOf(lengths, (byte)0) >= 0;
            put(0, 1);
            put(sparse ? 1 : 0, 1);
            foreach (byte length in lengths)
            {
                if (sparse) put(length == 0 ? 0 : 1, 1);
                if (length != 0) put(length - 1, 5);
            }
        }
        put(c.MapType, 4);
        if (c.MapType == 0) return;
        put(c.QuantMin, 32);
        put(c.QuantDelta, 32);
        put(c.QuantBits - 1, 4);
        put(c.SequenceP ? 1 : 0, 1);
        foreach (int value in c.QuantList) put(Math.Abs(value), c.QuantBits);
    }

    // floor1_pack
    private static void PackFloor(Floor f, Action<int, int> put)
    {
        int classes = 0;
        put(f.Partitions, 5);
        for (int j = 0; j < f.Partitions; j++)
        {
            put(f.PartitionClass[j], 4);
            classes = Math.Max(classes, f.PartitionClass[j] + 1);
        }
        for (int j = 0; j < classes; j++)
        {
            put(f.ClassDim[j] - 1, 3);
            put(f.ClassSubs[j], 2);
            if (f.ClassSubs[j] != 0) put(f.ClassBook[j], 8);
            for (int k = 0; k < 1 << f.ClassSubs[j]; k++) put(f.ClassSubBook[j][k] + 1, 8);
        }
        int bits = Ilog(f.Posts[1] - 1);
        put(f.Mult - 1, 2);
        put(bits, 4);
        for (int k = 2; k < f.PostCount; k++) put(f.Posts[k], bits);
    }
}
