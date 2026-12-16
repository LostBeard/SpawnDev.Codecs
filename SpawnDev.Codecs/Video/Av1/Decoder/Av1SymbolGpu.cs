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
    /// <remarks>
    /// libaom searches the CDF, then adapts it, in two loops over the same entries. One pass does both: entry i adapts up
    /// exactly when i &lt; symbol, which is when the search has not stopped at entry i. Shader compilers inline every read of the
    /// parser, so each loop here is one at every call site (Chrome built the parse kernel's pipeline in 51 s with three).
    /// </remarks>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    public static int ReadSymbol(ref Av1RangeDecoderGpuState s, ArrayView<byte> buf, ArrayView<int> ctx, int at, int nsyms, int update)
    {
        uint dif = s.Dif, r = s.Rng;
        uint c = dif >> (WindowSize - 16);
        int n = nsyms - 1;
        int count = ctx[at + nsyms], rate = 4 + (count >> 4) + (nsyms > 3 ? 1 : 0);
        int icdf0 = Trace ? ctx[at] : 0;
        uint u = r, v = 0;       // the symbol's range is [v, u); the last symbol's lower end is 0 (its inverse CDF entry is 0)
        int ret = 0;
        bool searching = true;
        for (int i = 0; i < n && (searching || update != 0); i++)
        {
            int p = ctx[at + i];
            if (searching)
            {
                uint vi = (((r >> 8) * ((uint)p >> ProbShift)) >> (7 - ProbShift)) + (uint)(MinProb * (n - i));
                if (c < vi) { u = vi; ret = i + 1; }
                else { v = vi; searching = false; }
            }
            if (update != 0) ctx[at + i] = searching ? p + ((32768 - p) >> rate) : p - (p >> rate);
        }
        if (update != 0 && count < 32) ctx[at + nsyms] = count + 1;
        if (Trace && ctx.Length > TraceBase) TraceRead(ctx, ret, nsyms, r, icdf0, at % Av1ContextLayout.Size);
        Av1RangeDecoderGpu.NormalizeState(ref s, buf, dif - (v << (WindowSize - 16)), u - v);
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

    /// <summary>A 2-symbol adaptive read: <see cref="ReadSymbol"/> with its one CDF entry written out (no loop).</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    public static int ReadBool(ref Av1RangeDecoderGpuState s, ArrayView<byte> buf, ArrayView<int> ctx, int at, int update)
    {
        uint dif = s.Dif, r = s.Rng;
        int p = ctx[at];
        uint v = (((r >> 8) * ((uint)p >> ProbShift)) >> (7 - ProbShift)) + MinProb;
        bool one = (dif >> (WindowSize - 16)) < v;
        if (Trace && ctx.Length > TraceBase) TraceRead(ctx, one ? 1 : 0, 2, r, p, at % Av1ContextLayout.Size);
        if (update != 0)
        {
            int count = ctx[at + 2], rate = 4 + (count >> 4);
            ctx[at] = one ? p + ((32768 - p) >> rate) : p - (p >> rate);
            if (count < 32) ctx[at + 2] = count + 1;
        }
        // symbol 0: the range [v, r); symbol 1: [0, v)
        Av1RangeDecoderGpu.NormalizeState(ref s, buf, one ? dif : dif - (v << (WindowSize - 16)), one ? v : r - v);
        return one ? 1 : 0;
    }

    /// <summary>aom_read_literal: <paramref name="bits"/> equiprobable bits, MSB first.</summary>
    public static int ReadLiteral(ref Av1RangeDecoderGpuState s, ArrayView<byte> buf, int bits)
    {
        int v = 0;
        for (int i = bits - 1; i >= 0; i--) v |= Av1RangeDecoderGpu.DecodeBoolQ15(ref s, buf, 16384u) << i;
        return v;
    }
}
