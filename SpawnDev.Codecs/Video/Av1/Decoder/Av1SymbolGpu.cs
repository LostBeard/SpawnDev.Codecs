// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// Device-side AV1 symbol reads over an int entropy context in libaom's FRAME_CONTEXT layout (Av1ContextLayout: each CDF is
// libaom's inverse CDF, 32768 - cdf, with the adaptation counter in the slot after the last symbol):
//   ReadSymbol  = aom_read_symbol: od_ec_decode_cdf_q15, then (unless the frame disables CDF updates) update_cdf with
//                 rate 4 + (count >> 4) + (nsymbs > 3), the counter saturating at 32 (libaom aom_dsp/prob.h).
//   ReadBool    = a 2-symbol aom_read_symbol.
//   ReadLiteral = aom_read_literal: bits MSB first, each aom_read_bit = od_ec_decode_bool_q15(16384).
// The context is int (not ushort) so every backend (WebGPU, WebGL) reads and writes it directly.

using ILGPU;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

internal static class Av1SymbolGpu
{
    private const int WindowSize = 32;
    private const int ProbShift = 6;
    private const int MinProb = 4;

    /// <summary>
    /// Diagnosis switch (constant false: compiled out): every CDF read is written to the context buffer after 64 tile
    /// contexts as (symbol, nsyms, range before, icdf[0] before, CDF offset in the context or -1), for av1hdr_dump.c's
    /// AV1_SYM_TRACE (single-tile frames).
    /// </summary>
    internal const bool Trace = false;
    /// <summary>Trace region: count, then 5 ints a read.</summary>
    internal const int TraceBase = 64 * Av1ContextLayout.Size, TraceEntries = 1 << 21, TraceInts = 1 + 5 * TraceEntries;

    /// <summary>Decode one symbol of <paramref name="nsyms"/> with the CDF at ctx[at..]; adapt it when <paramref name="update"/> != 0.</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    public static int ReadSymbol(ref Av1RangeDecoderGpuState s, ArrayView<byte> buf, ArrayView<int> ctx, int at, int nsyms, int update)
    {
        uint dif = s.Dif;
        uint r = s.Rng;
        int n = nsyms - 1;
        uint c = dif >> (WindowSize - 16);
        uint v = r;
        uint u;
        int ret = -1;
        do
        {
            u = v;
            ret++;
            uint icdf = (uint)ctx[at + ret];
            v = ((r >> 8) * (icdf >> ProbShift)) >> (7 - ProbShift);
            v += (uint)(MinProb * (n - ret));
        } while (c < v);
        r = u - v;
        dif -= v << (WindowSize - 16);
        if (Trace && ctx.Length > TraceBase) TraceRead(ctx, ret, nsyms, s.Rng, ctx[at], at % Av1ContextLayout.Size);   // before the update
        Av1RangeDecoderGpu.NormalizeState(ref s, buf, dif, r);

        if (update != 0)
        {
            int count = ctx[at + nsyms];
            int rate = 4 + (count >> 4) + (nsyms > 3 ? 1 : 0);
            for (int i = 0; i < nsyms - 1; i++)
            {
                int p = ctx[at + i];
                if (i < ret) p += (32768 - p) >> rate;
                else p -= p >> rate;
                ctx[at + i] = p;
            }
            if (count < 32) ctx[at + nsyms] = count + 1;
        }
        return ret;
    }

    /// <summary>Records a read in the trace (<see cref="Trace"/>); reads from a local CDF call it with the context buffer.</summary>
    public static void TraceRead(ArrayView<int> ctx, int ret, int nsyms, uint rng, int icdf0, int offset)
    {
        int k = ctx[TraceBase];
        if (k >= TraceEntries) return;
        int e = TraceBase + 1 + k * 5;
        ctx[e] = ret; ctx[e + 1] = nsyms; ctx[e + 2] = (int)rng; ctx[e + 3] = icdf0; ctx[e + 4] = offset;
        ctx[TraceBase] = k + 1;
    }

    /// <summary>A 2-symbol adaptive read.</summary>
    public static int ReadBool(ref Av1RangeDecoderGpuState s, ArrayView<byte> buf, ArrayView<int> ctx, int at, int update)
        => ReadSymbol(ref s, buf, ctx, at, 2, update);

    /// <summary>aom_read_literal: <paramref name="bits"/> equiprobable bits, MSB first.</summary>
    public static int ReadLiteral(ref Av1RangeDecoderGpuState s, ArrayView<byte> buf, int bits)
    {
        int v = 0;
        for (int i = bits - 1; i >= 0; i--) v |= Av1RangeDecoderGpu.DecodeBoolQ15(ref s, buf, 16384u) << i;
        return v;
    }
}
