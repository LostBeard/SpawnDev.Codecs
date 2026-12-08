// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's entropy above 65535 (FastLog2Slow_C / FastSLog2Slow_C):
//   (uint32)(C * log(v) + .5)        and        (uint64)(C * v * log(v) + .5),   C = LOG_2_RECIPROCAL_FIXED_DOUBLE,
// evaluated as IEEE binary64 in C's order (fl(fl(C * v) * L), then + .5, then truncation), with L = ln(v) correctly
// rounded to a double (what Vp8lCrLog computes; libwebp's CRT log differs from it only at the values the exception
// table lists). Done here in INTEGER arithmetic alone, so the entropy kernels need no f64 (on WebGPU / WebGL the IEEE f64
// emulation they otherwise need takes D3D's shader compiler minutes per kernel):
//   ln v = e ln 2 + ln t + ln(1 + r):  v = 2^e m, t = 1 + i / 64 <= m the table point below m, r = (m - t) / t in
//   [0, 1/64); ln 2 and ln t as 128-bit fixed point with 122 fraction bits (Q122, rounded, from
//   scripts/images/make_vp8l_intlog_table.py), ln(1 + r) by its alternating series in Q127 to r^21 (r^22 / 22 < 2^-136),
//   every partial sum positive; the sum (absolute error below 2^-116, L >= 11) rounded once to 53 bits, nearest-even;
//   then the products and the + .5 as positive normal binary64 operations (53-bit significand, exponent), each rounded
//   to nearest-even, and the truncation. vp8l-gpu-check intlog compares it with the double path over [65536, 2^29).

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>libwebp's slow FastLog2 / FastSLog2 in integer arithmetic (see the file header).</summary>
internal static class Vp8lIntLog
{
    /// <summary>ln(1 + i / 64), i = 0..63, then ln 2: Q122 as (hi, lo) halves (scripts/images/make_vp8l_intlog_table.py).</summary>
    internal static readonly ulong[] LnTable =
    {
        0x0000000000000000UL, 0x0000000000000000UL,   // ln(1 + 0 / 64)
        0x000FE054587E01F1UL, 0xE7CF6D3A69BD5EABUL,   // ln(1 + 1 / 64)
        0x001F829B0E783300UL, 0x4CF8FC13C7BC8A7FUL,   // ln(1 + 2 / 64)
        0x002EE8B1EC65B9F8UL, 0x8C69E543DC94B059UL,   // ln(1 + 3 / 64)
        0x003E14618022C54CUL, 0xC2F992E2DDD665E2UL,   // ln(1 + 4 / 64)
        0x004D075E586F4742UL, 0x4A660DD841344DD4UL,   // ln(1 + 5 / 64)
        0x005BC34A2B95AD2EUL, 0x6F9266E7B466D903UL,   // ln(1 + 6 / 64)
        0x006A49B4E92B558DUL, 0x942F48AA70EA931EUL,   // ln(1 + 7 / 64)
        0x00789C1DB8ABCB97UL, 0xA7AA1FFF87FA7855UL,   // ln(1 + 8 / 64)
        0x0086BBF3E68472CBUL, 0x34BB8BD206157471UL,   // ln(1 + 9 / 64)
        0x0094AA97C0FFA91AUL, 0x602EE3880FB7D344UL,   // ln(1 + 10 / 64)
        0x00A2695B665BE8F3UL, 0x3E9ECA87C3F0F062UL,   // ln(1 + 11 / 64)
        0x00AFF983853C9E9EUL, 0x439F105039091DD8UL,   // ln(1 + 12 / 64)
        0x00BD5C481086C848UL, 0xDF1B596B50304032UL,   // ln(1 + 13 / 64)
        0x00CA92D4E7A2B5A3UL, 0xB20983A9C5C4B3B1UL,   // ln(1 + 14 / 64)
        0x00D79E4A7405FF96UL, 0xC67300C9BE67AE5EUL,   // ln(1 + 15 / 64)
        0x00E47FBE3CD4D10DUL, 0x612EC0F797FDCD12UL,   // ln(1 + 16 / 64)
        0x00F1383B7157972FUL, 0x4F543FFF0FF4F0ABUL,   // ln(1 + 17 / 64)
        0x00FDC8C36AF1F154UL, 0x6AAA3361BCA69650UL,   // ln(1 + 18 / 64)
        0x010A324E27390E35UL, 0xF73F7A018700C38AUL,   // ln(1 + 19 / 64)
        0x011675CABABA60E0UL, 0x39CC7D57106E2E09UL,   // ln(1 + 20 / 64)
        0x0122941FBCF7965AUL, 0x242853DA75D432F5UL,   // ln(1 + 21 / 64)
        0x012E8E2BAE11D309UL, 0xC2CC91A85081B3CEUL,   // ln(1 + 22 / 64)
        0x013A64C556945E9CUL, 0x72F35CD740D08DF6UL,   // ln(1 + 23 / 64)
        0x014618BC21C5EC27UL, 0xD0B7B37B33C73441UL,   // ln(1 + 24 / 64)
        0x0151AAD872DF82D0UL, 0x9C93D60CFAAF188FUL,   // ln(1 + 25 / 64)
        0x015D1BDBF5809CA5UL, 0x08D8E0F71FF84568UL,   // ln(1 + 26 / 64)
        0x01686C81E9B14AECUL, 0x442BE1014E386965UL,   // ln(1 + 27 / 64)
        0x01739D7F6BBD0069UL, 0xCE24C53FAD3EF797UL,   // ln(1 + 28 / 64)
        0x017EAF83B82AFC36UL, 0x4B3A5E7B4A5410DCUL,   // ln(1 + 29 / 64)
        0x0189A3386C1425ABUL, 0x5A71881103C156D0UL,   // ln(1 + 30 / 64)
        0x01947941C2116FABUL, 0xA4CDD147D106EAEAUL,   // ln(1 + 31 / 64)
        0x019F323ECBF984BFUL, 0x2B68D766F4052218UL,   // ln(1 + 32 / 64)
        0x01A9CEC9A9A08498UL, 0xD484FF52F25435F0UL,   // ln(1 + 33 / 64)
        0x01B44F77BCC8F628UL, 0xCBEEDAAE98E1E3BDUL,   // ln(1 + 34 / 64)
        0x01BEB4D9DA71B7BFUL, 0x7861D37ABBC1AC97UL,   // ln(1 + 35 / 64)
        0x01C8FF7C79A9A21AUL, 0xC25D81EF2FFB9A25UL,   // ln(1 + 36 / 64)
        0x01D32FE7E00EBD56UL, 0x1DEC8CBEBE8DBF46UL,   // ln(1 + 37 / 64)
        0x01DD46A04C1C4A0BUL, 0xEE626A49D1DB87FAUL,   // ln(1 + 38 / 64)
        0x01E744261D68787EUL, 0x37DA36F3CBB46ED0UL,   // ln(1 + 39 / 64)
        0x01F128F5FAF06ECBUL, 0x35C83B1131CF5D74UL,   // ln(1 + 40 / 64)
        0x01FAF588F78F31EDUL, 0x9AFB3E4EA86BFB1BUL,   // ln(1 + 41 / 64)
        0x0204AA54B4BA1FD8UL, 0xD38D2BAFDCFFF8D2UL,   // ln(1 + 42 / 64)
        0x020E47CB839BE809UL, 0xCAF2C71222DD56CBUL,   // ln(1 + 43 / 64)
        0x0217CE5C84A55056UL, 0xD312F7667BFF9A6EUL,   // ln(1 + 44 / 64)
        0x02213E73C5A992DFUL, 0xBC7D93616F2317C9UL,   // ln(1 + 45 / 64)
        0x022A987A5E9ABD35UL, 0x31E67472CBC50154UL,   // ln(1 + 46 / 64)
        0x0233DCD68CF92DD9UL, 0x8B97BAEF03BCF55CUL,   // ln(1 + 47 / 64)
        0x023D0BEBCE081A07UL, 0xBD8B34BE7C78D7CCUL,   // ln(1 + 48 / 64)
        0x0246261AF7D7E850UL, 0x5BC6D0E459490292UL,   // ln(1 + 49 / 64)
        0x024F2BC25136235DUL, 0x6F07E7B72D0E3FF0UL,   // ln(1 + 50 / 64)
        0x02581D3DA891D177UL, 0x2F538637453CC4A9UL,   // ln(1 + 51 / 64)
        0x0260FAE669E217C3UL, 0xF6B2143EACDB37B8UL,   // ln(1 + 52 / 64)
        0x0269C513B39C3A62UL, 0xDD725B10B9C9D5C9UL,   // ln(1 + 53 / 64)
        0x02727C1A6AC54335UL, 0x38884C06DBE30E3EUL,   // ln(1 + 54 / 64)
        0x027B204D4E2ADF54UL, 0x8084C7A15A4F3DAEUL,   // ln(1 + 55 / 64)
        0x0283B1FD08CE55CCUL, 0x8C97985E8C02EF2AUL,   // ln(1 + 56 / 64)
        0x028C3178438BD84FUL, 0xA16F66F6678E6883UL,   // ln(1 + 57 / 64)
        0x02949F0BB607D760UL, 0x44F7E8F4DD86D8C6UL,   // ln(1 + 58 / 64)
        0x029CFB0236EB7613UL, 0x96130AC8B0ABB868UL,   // ln(1 + 59 / 64)
        0x02A545A4CB78B55DUL, 0xCEF915E2B65EBA9FUL,   // ln(1 + 60 / 64)
        0x02AD7F3AB67E7328UL, 0x238C42E6C7F96737UL,   // ln(1 + 61 / 64)
        0x02B5A80986B3E59FUL, 0x653554BE04735021UL,   // ln(1 + 62 / 64)
        0x02BDC0552482CEAEUL, 0x1AC12BFA4840FBD3UL,   // ln(1 + 63 / 64)
        0x02C5C85FDF473DE6UL, 0xAF278ECE600FCBDBUL,   // ln 2
    };

    /// <summary>Longs of LnTable in the entropy tables buffer.</summary>
    public const int LnTableLongs = 2 * 65;

    // C = LOG_2_RECIPROCAL_FIXED_DOUBLE as significand * 2^exponent
    private const ulong CBits = 0x41671547652B82FEUL;   // BitConverter.DoubleToInt64Bits(12102203.161561485...)

    /// <summary>(uint32)(C * log(v) + .5) for v &gt;= 65536. lnAt: LnTable's offset in tables.</summary>
    public static uint FastLog2(ArrayView<long> tables, int lnAt, uint v)
    {
        LnDouble(tables, lnAt, v, out ulong lm, out int le);
        SoftMul(CMant(), CExp(), lm, le, out ulong ym, out int ye);
        AddHalf(ref ym, ref ye);
        return (uint)Trunc(ym, ye);
    }

    /// <summary>(uint64)(C * v * log(v) + .5) for v &gt;= 65536 (before libwebp's CRT exceptions).</summary>
    public static ulong FastSLog2(ArrayView<long> tables, int lnAt, uint v)
    {
        LnDouble(tables, lnAt, v, out ulong lm, out int le);
        int ve = 31 - System.Numerics.BitOperations.LeadingZeroCount(v);
        ulong vm = (ulong)v << (52 - ve);
        SoftMul(CMant(), CExp(), vm, ve - 52, out ulong xm, out int xe);   // fl(C * v)
        SoftMul(xm, xe, lm, le, out ulong ym, out int ye);                // fl(fl(C * v) * L)
        AddHalf(ref ym, ref ye);
        return Trunc(ym, ye);
    }

    private static ulong CMant() => (CBits & 0xFFFFFFFFFFFFFUL) | (1UL << 52);
    private static int CExp() => (int)((CBits >> 52) & 0x7FF) - 1075;

    // ------------------------------------------------------------------ ln(v) as a double

    /// <summary>ln(v) rounded to nearest-even binary64, as significand (2^52..2^53) * 2^exponent.</summary>
    private static void LnDouble(ArrayView<long> tables, int lnAt, uint v, out ulong mant, out int exp)
    {
        int e = 31 - System.Numerics.BitOperations.LeadingZeroCount(v);    // 16..31
        int i = (int)(v >> (e - 6)) - 64;                    // t = 1 + i / 64 <= m
        // r = (m - t) / t = d / ((64 + i) 2^(e - 6)), d = v - ((64 + i) << (e - 6)) < 2^(e - 6); in Q127: (d << (133 - e)) / (64 + i)
        ulong d = v - ((ulong)(64 + i) << (e - 6));
        int sh = 133 - e;                                     // 102..117: d << sh < 2^127
        ulong rh = sh >= 64 ? d << (sh - 64) : (d >> (64 - sh)), rl = sh >= 64 ? 0 : d << sh;
        DivSmall(ref rh, ref rl, (uint)(64 + i));
        // ln(1 + r) = r - r^2 / 2 + r^3 / 3 - ...: every partial sum positive (terms decrease, r < 1/64)
        ulong sh_ = 0, sl = 0;
        ulong ph = rh, pl = rl;
        for (int k = 1; k <= 21; k++)
        {
            ulong th = ph, tl = pl;
            DivSmall(ref th, ref tl, (uint)k);
            if ((k & 1) == 1) Add(ref sh_, ref sl, th, tl);
            else Sub(ref sh_, ref sl, th, tl);
            MulQ127(ph, pl, rh, rl, out ph, out pl);
        }
        // L = e ln 2 + ln t + (series >> 5), Q122
        ulong lh = (ulong)tables[lnAt + 2 * 64], ll = (ulong)tables[lnAt + 2 * 64 + 1];
        MulSmall(ref lh, ref ll, (uint)e);
        Add(ref lh, ref ll, (ulong)tables[lnAt + 2 * i], (ulong)tables[lnAt + 2 * i + 1]);
        Add(ref lh, ref ll, sh_ >> 5, (sl >> 5) | (sh_ << 59));
        // round to 53 significant bits, nearest-even (L in [11, 23): the top bit is 125 or 126)
        int top = lh >> 62 != 0 ? 126 : 125;
        int drop = top - 52;                                  // 73 or 74: the kept bits are in lh
        ulong kept = lh >> (drop - 64);
        ulong remHi = lh & ((1UL << (drop - 64)) - 1), half = 1UL << (drop - 65);
        bool up = remHi > half || (remHi == half && (ll != 0 || (kept & 1) == 1));
        mant = kept + (up ? 1UL : 0UL);
        exp = drop - 122;
        if (mant >> 53 != 0)
        {
            mant >>= 1;
            exp++;
        }
    }

    // ------------------------------------------------------------------ positive normal binary64

    /// <summary>fl(a * b) of positive normal doubles given as significand * 2^exponent: the product rounded to nearest-even.</summary>
    private static void SoftMul(ulong am, int ae, ulong bm, int be, out ulong m, out int e)
    {
        Mul64(am, bm, out ulong ph, out ulong pl);           // 2^104 <= p < 2^106
        int shift = (ph >> 41) != 0 ? 53 : 52;               // bit 105 set: keep bits 105..53, else 104..52
        ulong kept = (ph << (64 - shift)) | (pl >> shift);
        ulong rem = pl & ((1UL << shift) - 1), half = 1UL << (shift - 1);
        bool up = rem > half || (rem == half && (kept & 1) == 1);
        m = kept + (up ? 1UL : 0UL);
        e = ae + be + shift;
        if (m >> 53 != 0)
        {
            m >>= 1;
            e++;
        }
    }

    /// <summary>a := fl(a + 0.5) for a positive normal double a &gt;= 1.</summary>
    private static void AddHalf(ref ulong m, ref int e)
    {
        if (e <= -1)
        {
            // 0.5 is 2^(-1 - e) units of a's last place: exact, then at most one bit to round away
            m += 1UL << (-1 - e);
            if (m >> 53 != 0)
            {
                bool dropped = (m & 1) == 1;
                m >>= 1;
                e++;
                // a dropped 1 is exactly half an ulp of the result: nearest-even
                if (dropped && (m & 1) == 1) m++;
                if (m >> 53 != 0)
                {
                    m >>= 1;
                    e++;
                }
            }
        }
        else if (e == 0)
        {
            // the last place is 1: 0.5 is a tie, to even
            if ((m & 1) == 1)
            {
                m++;
                if (m >> 53 != 0)
                {
                    m >>= 1;
                    e++;
                }
            }
        }
        // e >= 1: 0.5 is below half an ulp, a unchanged
    }

    /// <summary>The truncation of significand * 2^exponent to an integer (the value is below 2^64).</summary>
    private static ulong Trunc(ulong m, int e) => e >= 0 ? m << e : (e <= -64 ? 0UL : m >> (-e));

    // ------------------------------------------------------------------ 128-bit helpers (hi, lo)

    private static void Mul64(ulong a, ulong b, out ulong hi, out ulong lo)
    {
        ulong a0 = a & 0xFFFFFFFFUL, a1 = a >> 32, b0 = b & 0xFFFFFFFFUL, b1 = b >> 32;
        ulong p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
        ulong mid = (p00 >> 32) + (p01 & 0xFFFFFFFFUL) + (p10 & 0xFFFFFFFFUL);
        lo = (p00 & 0xFFFFFFFFUL) | (mid << 32);
        hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    }

    /// <summary>(a * b) &gt;&gt; 127 of two Q127 numbers below 2^127.</summary>
    private static void MulQ127(ulong ah, ulong al, ulong bh, ulong bl, out ulong rh, out ulong rl)
    {
        Mul64(al, bl, out ulong llh, out _);
        Mul64(al, bh, out ulong lhh, out ulong lhl);
        Mul64(ah, bl, out ulong hlh, out ulong hll);
        Mul64(ah, bh, out ulong hhh, out ulong hhl);
        // word 1 (bits 64..127) and its carries into word 2
        ulong w1 = llh + lhl;
        ulong c1 = w1 < llh ? 1UL : 0UL;
        ulong w1b = w1 + hll;
        c1 += w1b < w1 ? 1UL : 0UL;
        // word 2 (bits 128..191)
        ulong w2 = lhh + hlh;
        ulong c2 = w2 < lhh ? 1UL : 0UL;
        ulong w2b = w2 + hhl;
        c2 += w2b < w2 ? 1UL : 0UL;
        ulong w2c = w2b + c1;
        c2 += w2c < w2b ? 1UL : 0UL;
        ulong w3 = hhh + c2;
        // >> 127: (w3:w2c:w1b) >> 63
        rh = (w3 << 1) | (w2c >> 63);
        rl = (w2c << 1) | (w1b >> 63);
    }

    /// <summary>
    /// (hi, lo) /= d for d below 2^16, by 16-bit limbs: every step is a 32-bit division (rem &lt; d, so rem &lt;&lt; 16 | limb
    /// &lt; 2^32), native on every backend (a 64-bit division is an emulated loop on WebGPU / WebGL).
    /// </summary>
    private static void DivSmall(ref ulong hi, ref ulong lo, uint d)
    {
        uint rem = 0;
        ulong qh = 0, ql = 0;
        for (int k = 7; k >= 0; k--)
        {
            ulong word = k >= 4 ? hi : lo;
            uint limb = (uint)(word >> (16 * (k & 3))) & 0xFFFFu;
            uint cur = (rem << 16) | limb;
            uint q = cur / d;
            rem = cur - q * d;
            if (k >= 4) qh |= (ulong)q << (16 * (k & 3));
            else ql |= (ulong)q << (16 * (k & 3));
        }
        hi = qh;
        lo = ql;
    }

    /// <summary>(hi, lo) *= k (the product below 2^128).</summary>
    private static void MulSmall(ref ulong hi, ref ulong lo, uint k)
    {
        Mul64(lo, k, out ulong ch, out ulong cl);
        hi = hi * k + ch;
        lo = cl;
    }

    private static void Add(ref ulong hi, ref ulong lo, ulong bh, ulong bl)
    {
        ulong l = lo + bl;
        hi = hi + bh + (l < lo ? 1UL : 0UL);
        lo = l;
    }

    private static void Sub(ref ulong hi, ref ulong lo, ulong bh, ulong bl)
    {
        ulong l = lo - bl;
        hi = hi - bh - (lo < bl ? 1UL : 0UL);
        lo = l;
    }
}
