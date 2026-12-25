// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 range decoder, GPU-callable form. Bit-exact mirror of
// Av1RangeDecoder. Symmetric companion to Av1RangeEncoderGpu under
// the v3 host-as-pure-coordinator rule.
//
// State holds the running (dif, rng, cnt, bptr) quartet plus the
// buffer end. Static helper methods take state by ref and the input
// buffer as ArrayView<byte>. Same pattern as Vp8BoolDecoderGpu.
//
// AV1 spec note: end-of-stream is handled by stuffing virtual zero
// bits when the buffer runs out (cnt gets bumped by LotsOfBits),
// matching libaom od_ec_dec_init refill semantics.

using ILGPU;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>
/// In-kernel state for the AV1 range decoder. Mirrors the internal
/// fields of <see cref="Av1RangeDecoder"/>.
/// </summary>
public struct Av1RangeDecoderGpuState
{
    /// <summary>Current input buffer offset (absolute).</summary>
    public int Bptr;

    /// <summary>Buffer start offset (the value passed to Init).</summary>
    public int BufStart;

    /// <summary>Buffer end offset (exclusive).</summary>
    public int BufEnd;

    /// <summary>Virtual-zero bits past end of stream.</summary>
    public int TellOffs;

    /// <summary>Bit window (high 16 bits feed the next symbol).</summary>
    public uint Dif;

    /// <summary>Current range, normalized to [32768, 65535].</summary>
    public uint Rng;

    /// <summary>Bits remaining in dif.</summary>
    public int Cnt;
}

/// <summary>
/// Static GPU-callable helpers for the AV1 range decoder. Mirrors
/// <see cref="Av1RangeDecoder"/> bit-for-bit.
/// </summary>
public static class Av1RangeDecoderGpu
{
    // AV1 spec entropy-coder constants. Defined here in main so the GPU
    // primitives don't depend on the CPU reference encoder + decoder
    // (which live in SpawnDev.Codecs.References). The CPU class
    // Av1RangeDecoder reads these back via Av1RangeDecoderGpu.X.
    /// <summary>EC_PROB_SHIFT.</summary>
    public const int EcProbShift = 6;
    /// <summary>EC_MIN_PROB.</summary>
    public const int EcMinProb = 4;
    /// <summary>OD_EC_WINDOW_SIZE.</summary>
    public const int OdEcWindowSize = 32;
    /// <summary>OD_BITRES.</summary>
    public const int OdBitRes = 3;
    /// <summary>OD_EC_LOTS_OF_BITS.</summary>
    public const int OdEcLotsOfBits = 0x4000;
    /// <summary>q15 CDF top.</summary>
    public const int CdfProbTop = 1 << 15;

    /// <summary>
    /// Initialize the decoder state to read <paramref name="length"/>
    /// bytes from <paramref name="buf"/> starting at <paramref name="offset"/>.
    /// Mirrors libaom <c>od_ec_dec_init</c>.
    /// </summary>
    public static Av1RangeDecoderGpuState Init(
        ArrayView<byte> buf, int offset, int length)
    {
        var state = new Av1RangeDecoderGpuState
        {
            BufStart = offset,
            BufEnd = offset + length,
            Bptr = offset,
            TellOffs = 10 - (OdEcWindowSize - 8),
            Dif = (1u << (OdEcWindowSize - 1)) - 1u,
            Rng = 0x8000,
            Cnt = -15,
        };
        Refill(ref state, buf);
        return state;
    }

    /// <summary>
    /// Decode one binary value with q15 probability of 1 = <paramref name="f"/> / 32768.
    /// Mirrors libaom <c>od_ec_decode_bool_q15</c>.
    /// </summary>
    public static int DecodeBoolQ15(
        ref Av1RangeDecoderGpuState state,
        ArrayView<byte> buf,
        uint f)
    {
        uint dif = state.Dif;
        uint r = state.Rng;
        uint v = ((r >> 8) * (f >> EcProbShift)) >> (7 - EcProbShift);
        v += EcMinProb;
        uint vw = v << (OdEcWindowSize - 16);
        int ret = 1;
        uint rNew = v;
        if (dif >= vw)
        {
            rNew = r - v;
            dif -= vw;
            ret = 0;
        }
        Normalize(ref state, buf, dif, rNew);
        return ret;
    }

    /// <summary>
    /// Decode a symbol given an inverse CDF table in q15. Mirrors
    /// <see cref="Av1RangeDecoder.DecodeCdfQ15"/>. The icdf table
    /// must be monotonically non-increasing with
    /// <c>icdf[icdfBase + nsyms - 1] == 0</c>.
    /// </summary>
    public static int DecodeCdfQ15(
        ref Av1RangeDecoderGpuState state,
        ArrayView<byte> buf,
        ArrayView<ushort> icdf, long icdfBase, int nsyms)
    {
        uint dif = state.Dif;
        uint r = state.Rng;
        int N = nsyms - 1;
        uint c = dif >> (OdEcWindowSize - 16);
        uint v = r;
        uint u;
        int ret = -1;
        do
        {
            u = v;
            ret++;
            uint icdfVal = icdf[icdfBase + ret];
            v = ((r >> 8) * (icdfVal >> EcProbShift)) >> (7 - EcProbShift);
            v += (uint)(EcMinProb * (N - ret));
        } while (c < v);

        r = u - v;
        dif -= v << (OdEcWindowSize - 16);
        Normalize(ref state, buf, dif, r);
        return ret;
    }

    /// <summary>
    /// Read <paramref name="ftb"/> raw bits at uniform probability.
    /// Mirrors <see cref="Av1RangeDecoder.DecodeBits"/>.
    /// </summary>
    public static uint DecodeBits(
        ref Av1RangeDecoderGpuState state,
        ArrayView<byte> buf,
        int ftb)
    {
        uint result = 0;
        for (int i = 0; i < ftb; i++)
        {
            uint dif = state.Dif;
            uint r = state.Rng;
            uint v = ((r >> 8) * (16384u >> EcProbShift)) >> (7 - EcProbShift);
            v += EcMinProb;
            uint vw = v << (OdEcWindowSize - 16);
            uint bit;
            uint rNew;
            if (dif >= vw)
            {
                rNew = r - v;
                dif -= vw;
                bit = 0;
            }
            else
            {
                rNew = v;
                bit = 1;
            }
            Normalize(ref state, buf, dif, rNew);
            result = (result << 1) | bit;
        }
        return result;
    }

    /// <summary>Ints <see cref="Save"/> writes (Bptr, BufStart, BufEnd, TellOffs, Dif, Rng, Cnt).</summary>
    public const int StateInts = 7;

    /// <summary>
    /// Store the decoder state in <c>st[off .. off + StateInts)</c> so a later launch can resume it with
    /// <see cref="Load"/> (resumable walkers keep their coder between launches in device memory).
    /// </summary>
    public static void Save(ArrayView<int> st, long off, ref Av1RangeDecoderGpuState state)
    {
        st[off] = state.Bptr;
        st[off + 1] = state.BufStart;
        st[off + 2] = state.BufEnd;
        st[off + 3] = state.TellOffs;
        st[off + 4] = (int)state.Dif;
        st[off + 5] = (int)state.Rng;
        st[off + 6] = state.Cnt;
    }

    /// <summary>The decoder state stored by <see cref="Save"/>.</summary>
    public static Av1RangeDecoderGpuState Load(ArrayView<int> st, long off) => new Av1RangeDecoderGpuState
    {
        Bptr = st[off],
        BufStart = st[off + 1],
        BufEnd = st[off + 2],
        TellOffs = st[off + 3],
        Dif = (uint)st[off + 4],
        Rng = (uint)st[off + 5],
        Cnt = st[off + 6],
    };

    private static void Refill(ref Av1RangeDecoderGpuState state, ArrayView<byte> buf)
    {
        // libaom's byte loop (shift s, s - 8, ... while it is not negative and bytes remain) without a loop: Cnt is -15 .. -1
        // here (Init, or a normalization by at most 15 bits), so s is 9 .. 23 and the window takes 2 or 3 bytes. A shader
        // compiler inlines every symbol read of the AV1 parser, and nested loops cost it far more than straight code.
        int s = OdEcWindowSize - 9 - (state.Cnt + 15);
        int take = (s >> 3) + 1;
        int left = state.BufEnd - state.Bptr;
        if (take > left) take = left;
        uint dif = state.Dif;
        if (take > 0) dif ^= ((uint)buf[state.Bptr]) << s;
        if (take > 1) dif ^= ((uint)buf[state.Bptr + 1]) << (s - 8);
        if (take > 2) dif ^= ((uint)buf[state.Bptr + 2]) << (s - 16);
        if (take > 0)
        {
            state.Dif = dif;
            state.Bptr += take;
            state.Cnt += 8 * take;
        }
        if (state.Bptr >= state.BufEnd)
        {
            state.TellOffs += OdEcLotsOfBits - state.Cnt;
            state.Cnt = OdEcLotsOfBits;
        }
    }

    /// <summary>More bits were read than the data have (libaom aom_daala_reader_has_overflowed: od_ec_dec_tell in bytes against the length).</summary>
    internal static bool HasOverrun(ref Av1RangeDecoderGpuState state)
        => ((state.Bptr - state.BufStart) * 8 - state.Cnt + state.TellOffs + 7) >> 3 > state.BufEnd - state.BufStart;

    /// <summary>od_ec_dec_normalize: the shared tail of every symbol decode (used by the AV1 decoder's int-context reads).</summary>
    internal static void NormalizeState(ref Av1RangeDecoderGpuState state, ArrayView<byte> buf, uint dif, uint rng)
        => Normalize(ref state, buf, dif, rng);

    private static void Normalize(
        ref Av1RangeDecoderGpuState state,
        ArrayView<byte> buf,
        uint dif, uint rng)
    {
        int d = 16 - IlogNz(rng);
        state.Cnt -= d;
        state.Dif = ((dif + 1u) << d) - 1u;
        state.Rng = rng << d;
        if (state.Cnt < 0) Refill(ref state, buf);
    }

    /// <summary>
    /// OD_ILOG_NZ(v) = position of the highest set bit of v + 1 (v != 0).
    /// One count-leading-zeros instruction on every backend (see Av1RangeEncoderGpu.IlogNz); 0 for v == 0.
    /// </summary>
    private static int IlogNz(uint v) => 32 - System.Numerics.BitOperations.LeadingZeroCount(v);
}
