// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// A correctly rounded natural log of an unsigned integer, for libwebp 1.6.0's entropy (FastSLog2Slow_C / FastLog2Slow_C
// compute (uint64)(C * v * log(v) + .5) / (uint32)(C * log(v) + .5) for v >= 65536 with the C library's log). Libm logs
// differ (the Windows CRT's is not correctly rounded: log(177420) is one ulp off), and accelerators have none that any of
// them match, so every path here uses THIS log: the correctly rounded result, identical on every backend given IEEE
// binary64 add / multiply / FMA (CUDA, the CPU, and SpawnDev.ILGPU's F64EmulationMode.Ieee on WebGPU / WebGL).
//
// Method: v = 2^e * m (m in [1, 2), exact), m = t * (1 + r) with t = 1 + i / 64 the nearest table point (|r| < 1 / 128),
// ln v = e ln 2 + ln t + ln(1 + r), everything in double-double (an unevaluated sum hi + lo, ~106 bits): the table and ln 2
// as double-double constants (mpmath, 200 bits), ln(1 + r) by its series to r^16 (|r|^17 / 17 < 2^-123), then hi + lo
// rounded once. Checked against mpmath's log rounded to nearest (vp8l-gpu-check crlog).

using ILGPU;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>A correctly rounded log of an unsigned integer (see the file header).</summary>
internal static class Vp8lCrLog
{
    private const ulong Ln2Hi = 0x3FE62E42FEFA39EFUL, Ln2Lo = 0x3C7ABC9E3B39803FUL;

    /// <summary>ln(v) rounded to the nearest double (v &gt;= 1).</summary>
    public static double Log(uint v)
    {
        int e = 31 - System.Numerics.BitOperations.LeadingZeroCount(v);
        // m = v / 2^e, exact (a power-of-two scaling of an integer below 2^32)
        double m = (double)v * Interop.IntAsFloat((ulong)(1023 - e) << 52);
        int i = (int)Math.Floor((m - 1.0) * 64.0 + 0.5);
        double t = 1.0 + i * (1.0 / 64.0);
        // r = (m - t) / t as a double-double: m - t is exact (t / 2 <= m <= 2 t), the division's remainder by FMA
        double num = m - t;
        double rh = num / t;
        double rl = Math.FusedMultiplyAdd(-rh, t, num) / t;
        TwoSum(rh, rl, out rh, out rl);

        // ln(1 + r) = r - r^2/2 + r^3/3 - ... : Horner from the 16th term, s = 1/k - r * s
        double sh = Recip(16, out double sl);
        sh = -sh; sl = -sl;   // the 16th coefficient carries (-1)^(16+1) = -1 relative to the k = 1 term
        for (int k = 15; k >= 1; k--)
        {
            // s = c_k + r * s with c_k = (-1)^(k+1) / k
            Mul(rh, rl, sh, sl, out double ph, out double pl);
            double ch = Recip(k, out double cl);
            if ((k & 1) == 0) { ch = -ch; cl = -cl; }
            Add(ch, cl, ph, pl, out sh, out sl);
        }
        Mul(rh, rl, sh, sl, out double lh, out double ll);   // ln(1 + r) = r * s

        // e * ln 2 (e exact) + ln t + ln(1 + r)
        double l2h = Interop.IntAsFloat(Ln2Hi), l2l = Interop.IntAsFloat(Ln2Lo);
        double eh = e * l2h;
        double el = Math.FusedMultiplyAdd(e, l2h, -eh) + e * l2l;
        TwoSum(eh, el, out eh, out el);
        Table(i, out ulong thb, out ulong tlb);
        Add(eh, el, Interop.IntAsFloat(thb), Interop.IntAsFloat(tlb), out double ah, out double al);
        Add(ah, al, lh, ll, out double zh, out double zl);
        return zh + zl;
    }

    /// <summary>1 / k as a double-double.</summary>
    private static double Recip(int k, out double lo)
    {
        double hi = 1.0 / k;
        lo = Math.FusedMultiplyAdd(-hi, k, 1.0) / k;
        return hi;
    }

    /// <summary>TwoSum: s + err = a + b exactly.</summary>
    private static void TwoSum(double a, double b, out double s, out double err)
    {
        s = a + b;
        double bb = s - a;
        err = (a - (s - bb)) + (b - bb);
    }

    /// <summary>Double-double addition (accurate form).</summary>
    private static void Add(double ah, double al, double bh, double bl, out double rh, out double rl)
    {
        TwoSum(ah, bh, out double s, out double e);
        TwoSum(al, bl, out double t, out double f);
        e += t;
        TwoSum(s, e, out s, out e);
        e += f;
        TwoSum(s, e, out rh, out rl);
    }

    /// <summary>Double-double multiplication (FMA product).</summary>
    private static void Mul(double ah, double al, double bh, double bl, out double rh, out double rl)
    {
        double p = ah * bh;
        double e = Math.FusedMultiplyAdd(ah, bh, -p);
        e += ah * bl + al * bh;
        TwoSum(p, e, out rh, out rl);
    }

    /// <summary>ln(1 + i / 64) as a double-double (bit patterns).</summary>
    private static void Table(int i, out ulong hi, out ulong lo)
    {
        switch (i)
        {
            case 0: hi = 0x0000000000000000UL; lo = 0x0000000000000000UL; return; case 1: hi = 0x3F8FC0A8B0FC03E4UL; lo = 0xBC183092C59642A1UL; return;
            case 2: hi = 0x3F9F829B0E783300UL; lo = 0x3C333E3F04F1EF23UL; return; case 3: hi = 0x3FA77458F632DCFCUL; lo = 0x3C418D3CA87B9296UL; return;
            case 4: hi = 0x3FAF0A30C01162A6UL; lo = 0x3C485F325C5BBACDUL; return; case 5: hi = 0x3FB341D7961BD1D1UL; lo = 0xBC5B599F227BECBBUL; return;
            case 6: hi = 0x3FB6F0D28AE56B4CUL; lo = 0xBC5906D99184B992UL; return; case 7: hi = 0x3FBA926D3A4AD563UL; lo = 0x3C5942F48AA70EA9UL; return;
            case 8: hi = 0x3FBE27076E2AF2E6UL; lo = 0xBC361578001E0162UL; return; case 9: hi = 0x3FC0D77E7CD08E59UL; lo = 0x3C69A5DC5E9030ACUL; return;
            case 10: hi = 0x3FC29552F81FF523UL; lo = 0x3C6301771C407DBFUL; return; case 11: hi = 0x3FC44D2B6CCB7D1EUL; lo = 0x3C69F4F6543E1F88UL; return;
            case 12: hi = 0x3FC5FF3070A793D4UL; lo = 0xBC5BC60EFAFC6F6EUL; return; case 13: hi = 0x3FC7AB890210D909UL; lo = 0x3C4BE36B2D6A0608UL; return;
            case 14: hi = 0x3FC9525A9CF456B4UL; lo = 0x3C6D904C1D4E2E26UL; return; case 15: hi = 0x3FCAF3C94E80BFF3UL; lo = 0xBC5398CFF3641985UL; return;
            case 16: hi = 0x3FCC8FF7C79A9A22UL; lo = 0xBC64F689F8434012UL; return; case 17: hi = 0x3FCE27076E2AF2E6UL; lo = 0xBC461578001E0162UL; return;
            case 18: hi = 0x3FCFB9186D5E3E2BUL; lo = 0xBC6CAAAE64F21ACBUL; return; case 19: hi = 0x3FD0A324E27390E3UL; lo = 0x3C77DCFDE8061C03UL; return;
            case 20: hi = 0x3FD1675CABABA60EUL; lo = 0x3C2CE63EAB883717UL; return; case 21: hi = 0x3FD22941FBCF7966UL; lo = 0xBC776F5EB09628AFUL; return;
            case 22: hi = 0x3FD2E8E2BAE11D31UL; lo = 0xBC78F4CDB95EBDF9UL; return; case 23: hi = 0x3FD3A64C556945EAUL; lo = 0xBC6C68651945F97CUL; return;
            case 24: hi = 0x3FD4618BC21C5EC2UL; lo = 0x3C7F42DECDECCF1DUL; return; case 25: hi = 0x3FD51AAD872DF82DUL; lo = 0x3C43927AC19F55E3UL; return;
            case 26: hi = 0x3FD5D1BDBF5809CAUL; lo = 0x3C74236383DC7FE1UL; return; case 27: hi = 0x3FD686C81E9B14AFUL; lo = 0xBC6DDEA0F7F58E3DUL; return;
            case 28: hi = 0x3FD739D7F6BBD007UL; lo = 0xBC78C76CEB014B04UL; return; case 29: hi = 0x3FD7EAF83B82AFC3UL; lo = 0x3C792CE979ED2950UL; return;
            case 30: hi = 0x3FD89A3386C1425BUL; lo = 0xBC729639DFBBF0FBUL; return; case 31: hi = 0x3FD947941C2116FBUL; lo = 0xBC716CC8BAE0BBE4UL; return;
            case 32: hi = 0x3FD9F323ECBF984CUL; lo = 0xBC4A92E513217F5CUL; return; case 33: hi = 0x3FDA9CEC9A9A084AUL; lo = 0xBC7CADEC02B436AFUL; return;
            case 34: hi = 0x3FDB44F77BCC8F63UL; lo = 0xBC7CD04495459C78UL; return; case 35: hi = 0x3FDBEB4D9DA71B7CUL; lo = 0xBC40F3C590A887CAUL; return;
            case 36: hi = 0x3FDC8FF7C79A9A22UL; lo = 0xBC74F689F8434012UL; return; case 37: hi = 0x3FDD32FE7E00EBD5UL; lo = 0x3C7877B232FAFA37UL; return;
            case 38: hi = 0x3FDDD46A04C1C4A1UL; lo = 0xBC70467656D8B892UL; return; case 39: hi = 0x3FDE744261D68788UL; lo = 0xBC5C825C90C344B9UL; return;
            case 40: hi = 0x3FDF128F5FAF06EDUL; lo = 0xBC7328DF13BB38C3UL; return; case 41: hi = 0x3FDFAF588F78F31FUL; lo = 0xBC6328260D8ABCA0UL; return;
            case 42: hi = 0x3FE02552A5A5D0FFUL; lo = 0xBC7CB1CB51408C00UL; return; case 43: hi = 0x3FE0723E5C1CDF40UL; lo = 0x3C8395E58E2445BBUL; return;
            case 44: hi = 0x3FE0BE72E4252A83UL; lo = 0xBC8259DA11330801UL; return; case 45: hi = 0x3FE109F39E2D4C97UL; lo = 0xBC30E09B27A4373AUL; return;
            case 46: hi = 0x3FE154C3D2F4D5EAUL; lo = 0xBC859C33171A6876UL; return; case 47: hi = 0x3FE19EE6B467C96FUL; lo = 0xBC79D1A11443F10CUL; return;
            case 48: hi = 0x3FE1E85F5E7040D0UL; lo = 0x3C7EF62CD2F9F1E3UL; return; case 49: hi = 0x3FE23130D7BEBF43UL; lo = 0xBC8F48725E374D6EUL; return;
            case 50: hi = 0x3FE2795E1289B11BUL; lo = 0xBC6487C0C246978EUL; return; case 51: hi = 0x3FE2C0E9ED448E8CUL; lo = 0xBC81A158F3917586UL; return;
            case 52: hi = 0x3FE307D7334F10BEUL; lo = 0x3C6FB590A1F566DAUL; return; case 53: hi = 0x3FE34E289D9CE1D3UL; lo = 0x3C66EB92D885CE4FUL; return;
            case 54: hi = 0x3FE393E0D3562A1AUL; lo = 0xBC858EEF67F2483AUL; return; case 55: hi = 0x3FE3D9026A7156FBUL; lo = 0xBC86FEF670BD4B62UL; return;
            case 56: hi = 0x3FE41D8FE84672AEUL; lo = 0x3C89192F30BD1806UL; return; case 57: hi = 0x3FE4618BC21C5EC2UL; lo = 0x3C8F42DECDECCF1DUL; return;
            case 58: hi = 0x3FE4A4F85DB03EBBUL; lo = 0x3C313DFA3D3761B6UL; return; case 59: hi = 0x3FE4E7D811B75BB1UL; lo = 0xBC88D3D9EA6E9EA9UL; return;
            case 60: hi = 0x3FE52A2D265BC5ABUL; lo = 0xBC61883750EA4D0AUL; return; case 61: hi = 0x3FE56BF9D5B3F399UL; lo = 0x3C80471885CD8FF3UL; return;
            case 62: hi = 0x3FE5AD404C359F2DUL; lo = 0xBC435955683F7196UL; return; case 63: hi = 0x3FE5EE02A9241675UL; lo = 0x3C8C358257F49082UL; return;
            case 64: hi = 0x3FE62E42FEFA39EFUL; lo = 0x3C7ABC9E3B39803FUL; return;
            default: hi = 0; lo = 0; return;
        }
    }
}
