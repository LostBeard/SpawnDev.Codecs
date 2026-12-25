// Reference for our grain estimation, with libaom v3.15.3's own functions: gm <in.yuv> <w> <h> <420|422|444> <depth> <level*10> <out prefix>
// Writes <prefix>.clean.yuv (aom_wiener_denoise_2d), <prefix>.flat (a line of 0/1 a picture), <prefix>.tbl (one table over all pictures as examples/noise_model.c makes it)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "aom_dsp/noise_model.h"
#include "aom_dsp/noise_util.h"
#include "aom_dsp/grain_table.h"
#include "aom/internal/aom_codec_internal.h"
int main(int c, char **v) {
  int w = atoi(v[2]), h = atoi(v[3]), f = atoi(v[4]), depth = atoi(v[5]); float level = atoi(v[6]) / 10.0f;
  int sx = f != 444, sy = f == 420, hb = depth > 8, B = 32;
  int cw = (w + sx) >> sx, ch = (h + sy) >> sy;
  size_t n[3] = { (size_t)w * h << hb, (size_t)cw * ch << hb, (size_t)cw * ch << hb };
  int stride[3] = { w, cw, cw }, sub[2] = { sx, sy };
  uint8_t *a[3], *d[3]; float *psd[3];
  for (int i = 0; i < 3; i++) {
    a[i] = malloc(n[i]); d[i] = malloc(n[i]); psd[i] = malloc(sizeof(float) * B * B);
    float p = aom_noise_psd_get_default_value(i ? B >> sx : B, level);
    for (int k = 0; k < B * B; k++) psd[i][k] = p;
  }
  char name[400];
  FILE *in = fopen(v[1], "rb");
  sprintf(name, "%s.clean.yuv", v[7]); FILE *clean = fopen(name, "wb");
  sprintf(name, "%s.flat", v[7]); FILE *fl = fopen(name, "w");
  sprintf(name, "%s.one.tbl", v[7]);
  aom_flat_block_finder_t finder; aom_flat_block_finder_init(&finder, B, depth, hb);
  aom_noise_model_t model; aom_noise_model_params_t params = { AOM_NOISE_SHAPE_SQUARE, 3, depth, hb };
  aom_noise_model_init(&model, params);
  int bw = (w + B - 1) / B, bh = (h + B - 1) / B; uint8_t *flat = calloc(bw * bh, 1);
  aom_film_grain_table_t table = { 0, 0 };
  int64_t prev = 0; int count = 0; int16_t seed = 7391;
  while (fread(a[0], 1, n[0], in) == n[0]) {
    fread(a[1], 1, n[1], in); fread(a[2], 1, n[2], in);
    memset(flat, 0, bw * bh);
    aom_flat_block_finder_run(&finder, a[0], w, h, w, flat);
    for (int k = 0; k < bw * bh; k++) fputc(flat[k] ? '1' : '0', fl);
    fputc('\n', fl);
    int is_given = c > 8;
    if (sx == sy && !is_given) {
      if (!aom_wiener_denoise_2d((const uint8_t *const *)a, d, w, h, stride, sub, psd, B, depth, hb)) return 3;
    } else {
      // (libaom's denoiser has no 4:2:2: the picture from <prefix>.given.yuv)
      static FILE *given = 0; if (!given) { sprintf(name, "%s.given.yuv", v[7]); given = fopen(name, "rb"); }
      for (int i = 0; i < 3; i++) if (fread(d[i], 1, n[i], given) != n[i]) return 4;
    }
    for (int i = 0; i < 3; i++) fwrite(d[i], 1, n[i], clean);
    aom_noise_status_t s = aom_noise_model_update(&model, (const uint8_t *const *)a, (const uint8_t *const *)d, w, h, stride, sub, flat, B);
    int64_t now = count * 10000000LL / 25;
    printf("picture %d: status %d\n", count, s);
    if (s == AOM_NOISE_STATUS_DIFFERENT_NOISE_TYPE) {
      aom_film_grain_t g; memset(&g, 0, sizeof g);
      aom_noise_model_get_grain_parameters(&model, &g); g.random_seed = seed; seed = 0;
      aom_film_grain_table_append(&table, prev, now, &g);
      aom_noise_model_save_latest(&model); prev = now;
    }
    count++;
  }
  aom_film_grain_t g; memset(&g, 0, sizeof g);
  aom_noise_model_get_grain_parameters(&model, &g); g.random_seed = seed;
  aom_film_grain_table_append(&table, prev, INT64_MAX, &g);
  struct aom_internal_error_info e; sprintf(name, "%s.tbl", v[7]);
  return aom_film_grain_table_write(&table, name, &e);
}
