/* itx_dump: libaom's inverse transforms on deterministic coefficient blocks, the oracle of
 * CodecsTestBase.Av1InverseTransform_EverySizeTypeAndDepth_MatchesLibaom (libaom v3.15.3, BSD-2-Clause + AV1 Patent
 * License 1.0). For bit depth 8 / 10 / 12, every TX_SIZE and every 2-D type whose 1-D transforms exist for the size
 * (av1_txfm_type_ls), plus the lossless 4x4 Walsh-Hadamard (type 16), TRIALS blocks each: the coefficients (libaom's input
 * layout: column-major, the coded <= 32x32 part) from the LCG below, added by libaom to a mid-grey block. Prints
 * "tx type bd trial hash" with hash = FNV-1a over the w x h output pixels, row-major.
 * The C# test regenerates the same coefficients (same LCG, same loop) and must produce the same hashes.
 *   cl /MD itx_dump.c aom.lib   (build_libaom_ref.sh)        itx_dump > libaom_itx.txt
 */
#include <stdint.h>
#include <stdio.h>
#include "av1/common/av1_txfm.h"
#include "av1/common/enums.h"
#include "av1/common/common_data.h"

typedef void (*itx_fn)(const int32_t *input, uint16_t *output, int stride, TX_TYPE tx_type, int bd);
void av1_inv_txfm2d_add_4x4_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_8x8_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_16x16_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_32x32_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_64x64_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_4x8_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_8x4_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_8x16_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_16x8_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_16x32_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_32x16_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_32x64_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_64x32_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_4x16_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_16x4_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_8x32_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_32x8_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_16x64_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_inv_txfm2d_add_64x16_c(const int32_t *, uint16_t *, int, TX_TYPE, int);
void av1_highbd_iwht4x4_16_add_c(const int32_t *input, uint8_t *dest8, int stride, int bd);

static const itx_fn fns[TX_SIZES_ALL] = {
  av1_inv_txfm2d_add_4x4_c,   av1_inv_txfm2d_add_8x8_c,   av1_inv_txfm2d_add_16x16_c, av1_inv_txfm2d_add_32x32_c,
  av1_inv_txfm2d_add_64x64_c, av1_inv_txfm2d_add_4x8_c,   av1_inv_txfm2d_add_8x4_c,   av1_inv_txfm2d_add_8x16_c,
  av1_inv_txfm2d_add_16x8_c,  av1_inv_txfm2d_add_16x32_c, av1_inv_txfm2d_add_32x16_c, av1_inv_txfm2d_add_32x64_c,
  av1_inv_txfm2d_add_64x32_c, av1_inv_txfm2d_add_4x16_c,  av1_inv_txfm2d_add_16x4_c,  av1_inv_txfm2d_add_8x32_c,
  av1_inv_txfm2d_add_32x8_c,  av1_inv_txfm2d_add_16x64_c, av1_inv_txfm2d_add_64x16_c,
};
#define tw tx_size_wide
#define th tx_size_high
#define vt vtx_tab   /* 1-D types of each 2-D type: DCT 0, ADST 1, FLIPADST 2, IDTX 3 */
#define ht htx_tab

#define TRIALS 6
static uint32_t lcg = 12345u;
static uint32_t next(void) { lcg = lcg * 1103515245u + 12345u; return lcg >> 8; }

static int valid_1d(int n, int t) {  /* av1_txfm_type_ls has the transform */
  if (t == 0) return 1;
  if (t == 1 || t == 2) return n <= 16;
  return n <= 32;
}

int main(void) {
  static int32_t in[32 * 32];
  static uint16_t out[64 * 64];
  for (int bd = 8; bd <= 12; bd += 2) {
    const int maxv = (1 << (7 + bd)) - 1;
    for (int tx = 0; tx < TX_SIZES_ALL; tx++) {
      for (int type = 0; type <= 16; type++) {
        if (type == 16 ? tx != 0 : !(valid_1d(th[tx], vt[type]) && valid_1d(tw[tx], ht[type]))) continue;
        const int aw = tw[tx] > 32 ? 32 : tw[tx], ah = th[tx] > 32 ? 32 : th[tx];
        for (int trial = 0; trial < TRIALS; trial++) {
          /* coefficients: column-major (index col * ah + row), mostly zero, larger toward the low frequencies,
           * now and then the dequantizer's extremes */
          const int density = 1 + (trial & 3);   /* 1/4 .. 4/4 of the positions coded */
          for (int c = 0; c < aw; c++)
            for (int r = 0; r < ah; r++) {
              int v = 0;
              if ((int)(next() & 3) < density) {
                const uint32_t n = next();
                const int sh = (r + c) > 12 ? 12 : (r + c);
                const int range = ((bd == 8 ? 1500 : bd == 10 ? 6000 : 24000) >> (sh >> 1)) + 1;
                v = (int)(n % (uint32_t)(2 * range + 1)) - range;
                if (((n >> 18) & 31) == 0) v = (n & 1) ? maxv : -maxv - 1;
              }
              in[c * ah + r] = v;
            }
          const uint16_t grey = (uint16_t)(1 << (bd - 1));
          for (int i = 0; i < 64 * 64; i++) out[i] = grey;
          if (type == 16) av1_highbd_iwht4x4_16_add_c(in, CONVERT_TO_BYTEPTR(out), 64, bd);
          else fns[tx](in, out, 64, (TX_TYPE)type, bd);
          uint32_t h = 2166136261u;
          for (int r = 0; r < th[tx]; r++)
            for (int c = 0; c < tw[tx]; c++) { h ^= out[r * 64 + c]; h *= 16777619u; }
          printf("%d %d %d %d %08x\n", tx, type, bd, trial, h);
        }
      }
    }
  }
  return 0;
}
