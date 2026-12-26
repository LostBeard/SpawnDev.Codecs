// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What the two BC7 encoders share (Bc7EncoderGpu after bc7enc, Bc7AllModesEncoderGpu after bc7e; both by Richard Geldreich, Jr., see NOTICE.md): for the pixels of one cell (a block or
// one part of it) the ends of its colours along their main axis, the ends that fit given selectors best, and small helpers. Every float step is rounded as IEEE 754 says (ExactFloat).

using ILGPU;
using ILGPU.Algorithms;
using static SpawnDev.Codecs.ExactFloat;

namespace SpawnDev.Codecs.Images.Texture;

internal static class Bc7CellKernels
{
    // ---- float tables ----
    internal const int FW2 = 0, FW3 = FW2 + 16, FW4 = FW3 + 32;     // least-squares weights x4
    internal const int F255 = FW4 + 64;                  // i / 255 [256]
    internal const int FInverse = F255 + 256;            // 1 / n [17]
    internal const int FInverse255 = FInverse + 17;      // 1 / (255 n) [17]
    internal const int FAxis = FInverse255 + 17;         // the axis of a cell without one: perceptual or not, without or with alpha [2][2][4]
    internal const int CellFloats = FAxis + 16;

    /// <summary>Fills in the first <see cref="CellFloats"/> of <paramref name="tf"/>.</summary>
    internal static void PutCellFloats(float[] tf)
    {
        Bc7EncTables.Weights2x.CopyTo(tf, FW2);
        Bc7EncTables.Weights3x.CopyTo(tf, FW3);
        Bc7EncTables.Weights4x.CopyTo(tf, FW4);
        for (int i = 0; i < 256; i++) tf[F255 + i] = i / 255.0f;
        for (int n = 1; n <= 16; n++)
        {
            tf[FInverse + n] = 1.0f / (float)n;
            tf[FInverse255 + n] = 1.0f / (float)(n * 255.0f);
        }
        for (int k = 0; k < 4; k++)
        {
            var axis = k < 2 ? new[] { .213f, .715f, .072f, k == 1 ? .715f : 0 } : new[] { 1.0f, 1.0f, 1.0f, k == 3 ? 1.0f : 0 };
            float s = (float)((float)((float)((float)(axis[0] * axis[0]) + (float)(axis[1] * axis[1])) + (float)(axis[2] * axis[2])) + (float)(axis[3] * axis[3]));
            s = 1.0f / MathF.Sqrt(s);
            for (int c = 0; c < 4; c++) tf[FAxis + 4 * k + c] = (float)(axis[c] * s);
        }
    }

    internal static int Abs(int v) => v < 0 ? -v : v;
    internal static int Clamp(int v, int lo, int hi) => v < lo ? lo : (v > hi ? hi : v);
    internal static float Saturate(float v) => v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);

    /// <summary>vec4F_dot.</summary>
    internal static float Dot(float a0, float a1, float a2, float a3, float b0, float b1, float b2, float b3, uint z)
        => Add(Add(Add(Mul(a0, b0, z), Mul(a1, b1, z), z), Mul(a2, b2, z), z), Mul(a3, b3, z), z);

    /// <summary>scale_color for one channel: an n-bit value (p-bit included) to 8 bits.</summary>
    internal static int Scale(int v, int n)
    {
        int s = v << (8 - n);
        return s | (s >> n);
    }

    /// <summary>
    /// The beginning of color_cell_compression: the ends (0 to 1) of the n pixels px[idx[0 .. n - 1]] along the axis in which they differ most. s0 to s3 are their mean, mc0 to mc3 the
    /// mean from 0 to 1.
    /// </summary>
    internal static void Ends(int n, bool hasAlpha, bool perceptual, ArrayView<int> px, ArrayView<int> idx, ArrayView<float> tf, float s0, float s1, float s2, float s3,
        float mc0, float mc1, float mc2, float mc3, uint z, out float lo0, out float lo1, out float lo2, out float lo3, out float hi0, out float hi1, out float hi2, out float hi3)
    {
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        if (!hasAlpha)
        {
            // the covariances, then three steps of the power method
            float c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
            for (int i = 0; i < n; i++)
            {
                int pi = idx[i] * 4;
                float r = Sub(px[pi], s0, z), g = Sub(px[pi + 1], s1, z), b = Sub(px[pi + 2], s2, z);
                c00 = Add(c00, Mul(r, r, z), z); c01 = Add(c01, Mul(r, g, z), z); c02 = Add(c02, Mul(r, b, z), z);
                c11 = Add(c11, Mul(g, g, z), z); c12 = Add(c12, Mul(g, b, z), z); c22 = Add(c22, Mul(b, b, z), z);
            }
            a0 = .9f; a1 = 1.0f; a2 = .7f;
            for (int iter = 0; iter < 3; iter++)
            {
                float r = Add(Add(Mul(a0, c00, z), Mul(a1, c01, z), z), Mul(a2, c02, z), z);
                float g = Add(Add(Mul(a0, c01, z), Mul(a1, c11, z), z), Mul(a2, c12, z), z);
                float b = Add(Add(Mul(a0, c02, z), Mul(a1, c12, z), z), Mul(a2, c22, z), z);
                float m = XMath.Max(XMath.Max(XMath.Abs(r), XMath.Abs(g)), XMath.Abs(b));
                if (m > 1e-10f)
                {
                    m = Div(1.0f, m);
                    r = Mul(r, m, z); g = Mul(g, m, z); b = Mul(b, m, z);
                }
                a0 = r; a1 = g; a2 = b;
            }
        }
        // With alpha: each pixel turns the axis a little (incremental PCA). The last round, and without alpha the only one, makes it a unit vector.
        for (int i = hasAlpha ? 0 : n; i <= n; i++)
        {
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            if (i < n)
            {
                int pi = idx[i] * 4;
                c0 = Sub(px[pi], s0, z); c1 = Sub(px[pi + 1], s1, z); c2 = Sub(px[pi + 2], s2, z); c3 = Sub(px[pi + 3], s3, z);
            }
            float n0 = i != 0 ? a0 : c0, n1 = i != 0 ? a1 : c1, n2 = i != 0 ? a2 : c2, n3 = i != 0 ? a3 : c3;
            float ss = Dot(n0, n1, n2, n3, n0, n1, n2, n3, z);
            if (hasAlpha ? ss != 0.0f : ss >= 1e-10f)
            {
                ss = Div(1.0f, Sqrt(ss));
                n0 = Mul(n0, ss, z); n1 = Mul(n1, ss, z); n2 = Mul(n2, ss, z); n3 = Mul(n3, ss, z);
            }
            else if (!hasAlpha) { n0 = 0; n1 = 0; n2 = 0; n3 = 0; }
            if (i < n)
            {
                float c01 = Mul(c0, c1, z), c02 = Mul(c0, c2, z), c03 = Mul(c0, c3, z), c12 = Mul(c1, c2, z), c13 = Mul(c1, c3, z), c23 = Mul(c2, c3, z);
                a0 = Add(a0, Dot(Mul(c0, c0, z), c01, c02, c03, n0, n1, n2, n3, z), z);
                a1 = Add(a1, Dot(c01, Mul(c1, c1, z), c12, c13, n0, n1, n2, n3, z), z);
                a2 = Add(a2, Dot(c02, c12, Mul(c2, c2, z), c23, n0, n1, n2, n3, z), z);
                a3 = Add(a3, Dot(c03, c13, c23, Mul(c3, c3, z), n0, n1, n2, n3, z), z);
            }
            else { a0 = n0; a1 = n1; a2 = n2; a3 = n3; }
        }
        if (Dot(a0, a1, a2, a3, a0, a1, a2, a3, z) < .5f)
        {
            int at = FAxis + (perceptual ? 0 : 8) + (hasAlpha ? 4 : 0);
            a0 = tf[at]; a1 = tf[at + 1]; a2 = tf[at + 2]; a3 = tf[at + 3];
        }

        float l = 1e+9f, h = -1e+9f;
        for (int i = 0; i < n; i++)
        {
            int pi = idx[i] * 4;
            float d = Dot(Sub(px[pi], s0, z), Sub(px[pi + 1], s1, z), Sub(px[pi + 2], s2, z), Sub(px[pi + 3], s3, z), a0, a1, a2, a3, z);
            l = d < l ? d : l;
            h = d > h ? d : h;
        }
        l = Mul(l, 1.0f / 255.0f, z);
        h = Mul(h, 1.0f / 255.0f, z);
        lo0 = Saturate(Add(mc0, Mul(a0, l, z), z)); lo1 = Saturate(Add(mc1, Mul(a1, l, z), z)); lo2 = Saturate(Add(mc2, Mul(a2, l, z), z)); lo3 = Saturate(Add(mc3, Mul(a3, l, z), z));
        hi0 = Saturate(Add(mc0, Mul(a0, h, z), z)); hi1 = Saturate(Add(mc1, Mul(a1, h, z), z)); hi2 = Saturate(Add(mc2, Mul(a2, h, z), z)); hi3 = Saturate(Add(mc3, Mul(a3, h, z), z));
        if (Add(Add(Add(lo0, lo1, z), lo2, z), lo3, z) > Add(Add(Add(hi0, hi1, z), hi2, z), hi3, z))
        {
            float t0 = lo0, t1 = lo1, t2 = lo2, t3 = lo3;
            lo0 = hi0; lo1 = hi1; lo2 = hi2; lo3 = hi3;
            hi0 = t0; hi1 = t1; hi2 = t2; hi3 = t3;
        }
    }

    /// <summary>
    /// A selector of the uber levels' attempts: 2, the least one goes up; 3, the greatest one goes down; 4, both; from 5 on they are stretched as if they had begun at
    /// <paramref name="ly"/> and spanned <paramref name="span"/>. The references' floats give what these integers do.
    /// </summary>
    internal static int Varied(int s, int attempt, int least, int most, int top, int ly, int span)
    {
        int v = s;
        if (attempt >= 5)
        {
            int a = top * (s - ly);
            v = a <= 0 ? 0 : (2 * a + span) / (2 * span);
            v = v > top ? top : v;
        }
        else if ((attempt != 3) & (s == least) & (s < top)) v = s + 1;
        else if ((attempt != 2) & (s == most) & (s > 0)) v = s - 1;
        return v;
    }

    /// <summary>
    /// compute_least_squares_endpoints_rgb / _rgba: the best ends (0 to 255) for the selectors sel[0 .. n - 1], whose weights are at <paramref name="weights"/>. bc7enc has a
    /// <paramref name="repair"/> for channels of one value, bc7e has none.
    /// </summary>
    internal static void LeastSquares(int weights, bool repair, int n, bool hasAlpha, ArrayView<int> px, ArrayView<int> idx, ArrayView<int> sel, ArrayView<float> tf, uint z,
        out float l0, out float l1, out float l2, out float l3, out float h0, out float h1, out float h2, out float h3)
    {
        float z00 = 0, z10 = 0, z11 = 0;
        float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int i = 0; i < n; i++)
        {
            int at = weights + sel[i] * 4;
            z00 = Add(z00, tf[at], z);
            z10 = Add(z10, tf[at + 1], z);
            z11 = Add(z11, tf[at + 2], z);
            float w = tf[at + 3];
            int pi = idx[i] * 4;
            q0 = Add(q0, Mul(w, px[pi], z), z); t0 += px[pi];
            q1 = Add(q1, Mul(w, px[pi + 1], z), z); t1 += px[pi + 1];
            q2 = Add(q2, Mul(w, px[pi + 2], z), z); t2 += px[pi + 2];
            if (hasAlpha) { q3 = Add(q3, Mul(w, px[pi + 3], z), z); t3 += px[pi + 3]; }
        }
        float r0 = Sub(t0, q0, z), r1 = Sub(t1, q1, z), r2 = Sub(t2, q2, z), r3 = Sub(t3, q3, z);
        float det = Sub(Mul(z00, z11, z), Mul(z10, z10, z), z);
        if (det != 0.0f) det = Div(1.0f, det);
        float iz00 = Mul(z11, det, z), iz01 = Mul(-z10, det, z), iz11 = Mul(z00, det, z);
        l0 = Add(Mul(iz00, q0, z), Mul(iz01, r0, z), z); h0 = Add(Mul(iz01, q0, z), Mul(iz11, r0, z), z);
        l1 = Add(Mul(iz00, q1, z), Mul(iz01, r1, z), z); h1 = Add(Mul(iz01, q1, z), Mul(iz11, r1, z), z);
        l2 = Add(Mul(iz00, q2, z), Mul(iz01, r2, z), z); h2 = Add(Mul(iz01, q2, z), Mul(iz11, r2, z), z);
        l3 = 255.0f;
        h3 = 255.0f;
        if (hasAlpha) { l3 = Add(Mul(iz00, q3, z), Mul(iz01, r3, z), z); h3 = Add(Mul(iz01, q3, z), Mul(iz11, r3, z), z); }
        int channels = !repair ? 0 : (hasAlpha ? 4 : 3);
        for (int c = 0; c < channels; c++)
        {
            float lc = c == 0 ? l0 : (c == 1 ? l1 : (c == 2 ? l2 : l3));
            float hc = c == 0 ? h0 : (c == 1 ? h1 : (c == 2 ? h2 : h3));
            if ((lc < 0.0f) | (hc > 255.0f))
            {
                int loV = int.MaxValue, hiV = 0;
                for (int i = 0; i < n; i++)
                {
                    int v = px[idx[i] * 4 + c];
                    loV = v < loV ? v : loV;
                    hiV = v > hiV ? v : hiV;
                }
                if (loV == hiV)
                {
                    if (c == 0) { l0 = loV; h0 = hiV; }
                    else if (c == 1) { l1 = loV; h1 = hiV; }
                    else if (c == 2) { l2 = loV; h2 = hiV; }
                    else { l3 = loV; h3 = hiV; }
                }
            }
        }
    }

    /// <summary>fixDegenerateEndpoints: a channel collapsed to one value while the float endpoints differ.</summary>
    internal static void FixDegenerate(ref int lo, ref int hi, float xl, float xh, int iscale)
    {
        if ((lo == hi) & (xl != xh))
        {
            if (lo > (iscale >> 1)) lo--;
            else hi++;
        }
    }
}
