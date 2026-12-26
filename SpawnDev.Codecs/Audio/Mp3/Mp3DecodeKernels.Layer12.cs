// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// Layers I and II of MPEG audio (MP1, MP2): the kernels between the frame walk and the synthesis both share with Layer III.
// Port of minimp3's L12_* functions (CC0 / public domain, github.com/lieff/minimp3): the bit allocation tables, the scale
// factors and the quantizers, with the same float operations.
//
// These frames stand alone: no reservoir, no overlap. A frame has 12 (Layer I) or 36 (Layer II) time slots of 32 subbands,
// coded as 12 groups of 1 or 3 slots, and every group of a frame takes the same number of bits:
//   Layer12Info      one thread per frame: bit allocation, scale factors, where the groups begin and how long they are.
//   Layer12Samples   one thread per (frame, group): its samples of every subband and channel, scaled, into the slots that
//                    DctKernel reads.
// A frame that is lost, or whose groups would pass its end, comes out as zeros and keeps its time.

using ILGPU;
using T = SpawnDev.Codecs.Audio.Mp3.Mp3DecodeTables;

namespace SpawnDev.Codecs.Audio.Mp3;

public static partial class Mp3DecodeKernels
{
    /// <summary>Ints per Layer I / II frame of a batch: status (the Status* values), the first group's first bit behind the header, bits per group, coded subbands,
    /// subbands with samples of their own for the second channel; then for each (subband, channel) its quantizer and its three scale factor codes.</summary>
    public const int LStatus = 0, LFirstBit = 1, LGroupBits = 2, LBands = 3, LStereoBands = 4, LAlloc = 8, LScale = LAlloc + 64, Layer12Ints = LScale + 192;

    /// <summary>Groups of time slots in a Layer I / II frame.</summary>
    public const int Layer12Groups = 12;

    /// <summary>Bits of a group of a subband's samples: 1 to 16 bits each, or three samples of 3, 5 or 9 steps in one number.</summary>
    private static int GroupBits(int alloc, int slots) => alloc < 17 ? alloc * slots : alloc == 17 ? 5 : alloc == 18 ? 7 : 10;

    /// <summary>One thread per frame of a batch (<paramref name="firstFrame"/>: its first): L12_read_scale_info into info[index * Layer12Ints ..].</summary>
    public static void Layer12InfoKernel(Index1D index, ArrayView<byte> d, ArrayView<int> fOff, ArrayView<int> fBytes, ArrayView<int> info, ArrayView<int> meta,
        ArrayView<int> ints, int firstFrame)
    {
        int f = firstFrame + index;
        long at = (long)index.X * Layer12Ints;
        int off = fOff[f];
        info[at + LStatus] = StatusLost;
        if (off < 0) return;
        uint h = HdrAt(d, off, meta[MLen]);
        if (IsMono(h) != (meta[MChannels] == 1))
        {
            info[at + LStatus] = StatusMismatch;
            return;
        }
        long data = off + 4;
        int limit = (fBytes[f] - 4) * 8, pos = IsCrc(h) ? 16 : 0;
        int mode = B3(h) >> 6;
        int stereo = mode == 3 ? 0 : mode == 1 ? ((B3(h) >> 4) & 3) * 4 + 4 : 32;

        // the allocation table: up to four runs of subbands (their ends), each with a width of the codes and their meanings
        int bands, end0, end1, end2, tab0, tab1, tab2, tab3, width0, width1, width2, width3;
        if (IsLayer1(h))
        {
            bands = 32;
            end0 = end1 = end2 = 32;
            tab0 = tab1 = tab2 = tab3 = 76;
            width0 = width1 = width2 = width3 = 4;
        }
        else if (!TestMpeg1(h))
        {
            bands = 30;
            end0 = 4; end1 = 11; end2 = 30;
            tab0 = 60; tab1 = 44; tab2 = tab3 = 44;
            width0 = 4; width1 = 3; width2 = width3 = 2;
        }
        else
        {
            int kbps = BitrateKbps(h, ints) >> (mode != 3 ? 1 : 0);
            if (kbps == 0) kbps = 192;   // free format
            int sr = GetSampleRate(h);
            if (kbps < 56)
            {
                bands = sr == 2 ? 12 : 8;
                end0 = 2; end1 = end2 = 12;
                tab0 = tab1 = tab2 = tab3 = 44;
                width0 = 4; width1 = width2 = width3 = 3;
            }
            else
            {
                bands = kbps >= 96 && sr != 1 ? 30 : 27;
                end0 = 3; end1 = 11; end2 = 23;
                tab0 = 0; tab1 = 16; tab2 = 32; tab3 = 40;
                width0 = width1 = 4; width2 = 3; width3 = 2;
            }
        }
        if (stereo > bands) stereo = bands;

        int alloc = 0;
        for (int n = 0; n < 2 * bands; n++)
        {
            int band = n >> 1, second = n & 1;
            int tab = band < end0 ? tab0 : band < end1 ? tab1 : band < end2 ? tab2 : tab3;
            int width = band < end0 ? width0 : band < end1 ? width1 : band < end2 ? width2 : width3;
            // a subband without samples of its own for the second channel has the first one's quantizer
            if (second == 0 || band < stereo) alloc = ints[T.IAllocL12 + tab + GetBits(d, data, ref pos, limit, width)];
            info[at + LAlloc + n] = second == 1 && stereo == 0 ? 0 : alloc;
        }
        bool layer1 = IsLayer1(h);
        for (int n = 0; n < 2 * bands; n++)
        {
            int which = 2;
            if (info[at + LAlloc + n] != 0 && !layer1) which = GetBits(d, data, ref pos, limit, 2);
            info[at + LScale + 3 * n] = which;
        }
        int slots = layer1 ? 1 : 3, bits = 0;
        for (int n = 0; n < 2 * bands; n++)
        {
            int a = info[at + LAlloc + n], which = info[at + LScale + 3 * n];
            // which of the three parts of the frame have a scale factor of their own: the others keep the one before
            int own = a != 0 ? 4 + ((19 >> which) & 3) : 0, scale = 0;
            for (int part = 0; part < 3; part++)
            {
                if (((own << part) & 4) != 0) scale = GetBits(d, data, ref pos, limit, 6);
                info[at + LScale + 3 * n + part] = scale;
            }
            if ((n & 1) == 0 || (n >> 1) < stereo) bits += GroupBits(a, slots);
        }
        info[at + LFirstBit] = pos;
        info[at + LGroupBits] = bits;
        info[at + LBands] = bands;
        info[at + LStereoBands] = stereo;
        info[at + LStatus] = pos + Layer12Groups * bits > limit ? StatusBadSide : StatusOk;
    }

    /// <summary>
    /// One thread per (frame of the batch, group of time slots): L12_dequantize_granule and L12_apply_scf_384 for the group,
    /// into tbuf[((slot / 18) * nch + ch) * 576 + subband * 18 + slot % 18], slots counted from the batch's first frame.
    /// </summary>
    public static void Layer12SamplesKernel(Index1D index, ArrayView<byte> d, ArrayView<int> fOff, ArrayView<int> info, ArrayView<float> tbuf, ArrayView<float> floats,
        ArrayView<int> meta, int firstFrame, int first)
    {
        int id = first + index;
        int frame = id / Layer12Groups, group = id - frame * Layer12Groups;
        int nch = meta[MChannels];
        bool layer1 = meta[MLayer] == 1;
        int slots = layer1 ? 1 : 3, part = layer1 ? 0 : group >> 2;
        long at = (long)frame * Layer12Ints;
        long data = (long)fOff[firstFrame + frame] + 4;
        bool good = info[at + LStatus] == StatusOk;
        int bands = 0, stereo = 0, pos = 0;
        if (good)
        {
            bands = info[at + LBands];
            stereo = info[at + LStereoBands];
            pos = info[at + LFirstBit] + group * info[at + LGroupBits];
        }
        int slot = id * slots;
        long to = (long)(slot / 18) * nch * 576 + slot % 18;
        int shared = 0;   // where the first channel's samples of the subband begin
        for (int n = 0; n < 64; n++)
        {
            int band = n >> 1, ch = n & 1;
            if (ch < nch)
            {
                int alloc = band < bands ? info[at + LAlloc + n] : 0;
                float scale = 0;
                if (alloc != 0)
                {
                    int code = info[at + LScale + 3 * n + part];
                    scale = floats[T.FStepL12 + alloc * 3 - 6 + code % 3] * ((1 << 21) >> (code / 3));
                }
                if (ch == 0) shared = pos;
                bool again = ch == 1 && band >= stereo;
                int from = again ? shared : pos;
                int width = alloc < 17 ? alloc : GroupBits(alloc, 3);
                int steps = alloc < 17 ? 1 : (2 << (alloc - 17)) + 1;
                int packed = 0;
                for (int k = 0; k < slots; k++)
                {
                    int value = 0;
                    if (alloc != 0)
                    {
                        if (alloc < 17 || k == 0) packed = GetBits(d, data, ref from, int.MaxValue, width);
                        if (alloc < 17) value = packed - ((1 << (alloc - 1)) - 1);
                        else
                        {
                            value = packed % steps - (steps >> 1);
                            packed /= steps;
                        }
                    }
                    tbuf[to + (long)ch * 576 + band * 18 + k] = value * scale;
                }
                if (!again) pos = from;
            }
        }
    }

    /// <summary>One thread: adds a batch's frames that came out as zeros to meta[MUndecoded].</summary>
    public static void Layer12LostKernel(Index1D index, ArrayView<int> info, ArrayView<int> meta, int frames)
    {
        int lost = 0;
        for (int f = 0; f < frames; f++)
            if (info[(long)f * Layer12Ints + LStatus] != StatusOk) lost++;
        meta[MUndecoded] = meta[MUndecoded] + lost;
    }
}
