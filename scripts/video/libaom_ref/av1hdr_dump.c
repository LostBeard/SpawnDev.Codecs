/* av1hdr_dump: libaom (BSD-2-Clause) as the frame-header oracle for our AV1 decoder. Decodes an IVF file with libaom built
 * with CONFIG_INSPECTION and, through the inspection callback (after every decoded frame, show-existing frames excluded),
 * prints ONE canonical line per frame with every uncompressed-header field our Av1FrameHeaderReader reads, in libaom's
 * values converted to the specification's (same order and format as the C# side's Av1FrameHeaderDump).
 *   av1hdr_dump <file.ivf>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aom/aom_decoder.h"
#include "aom/aomdx.h"
#include "av1/decoder/decoder.h"
#include "av1/common/av1_common_int.h"

static char line[16384];
static int pos;
static void put(const char *k, int v) { pos += snprintf(line + pos, sizeof(line) - pos, "%s=%d ", k, v); }
static void puta(const char *k, const int *v, int n) {
  pos += snprintf(line + pos, sizeof(line) - pos, "%s=", k);
  for (int i = 0; i < n; i++) pos += snprintf(line + pos, sizeof(line) - pos, i ? ",%d" : "%d", v[i]);
  pos += snprintf(line + pos, sizeof(line) - pos, " ");
}

/* Pixel hashes per decode stage from libaom's stage hook (stage_hooks.patch): FNV-1a over every visible sample of every
 * plane, row-major, plane after plane (as int: 8-bit and high-bitdepth alike). Printed as rec= (reconstruction, before any
 * in-loop filter), lf= (deblocked), cdef=, sr= (superres upscaled), lr= (loop restored), out= (the decoded frame); a stage
 * libaom skips is not printed. Same as the C# Av1PlaneHash. */
extern FILE *od_ec_trace_fp;   /* stage_hooks.patch, aom_dsp/entdec.c: AV1_SYM_TRACE=<file> traces every symbol */
extern void (*av1_ref_stage_hook)(int stage, const AV1_COMMON *cm, const YV12_BUFFER_CONFIG *buf);
static unsigned int stage_hash[6];
static int stage_seen[6];
static void on_stage(int stage, const AV1_COMMON *cm, const YV12_BUFFER_CONFIG *b) {
  unsigned int h = 2166136261u;
  const int planes = cm->seq_params->monochrome ? 1 : 3;
  for (int p = 0; p < planes; p++) {
    const int w = p ? b->uv_crop_width : b->y_crop_width, ht = p ? b->uv_crop_height : b->y_crop_height;
    const int stride = p ? b->uv_stride : b->y_stride;
    const uint8_t *base = p == 0 ? b->y_buffer : (p == 1 ? b->u_buffer : b->v_buffer);
    for (int y = 0; y < ht; y++)
      for (int x = 0; x < w; x++) {
        unsigned int v = (b->flags & YV12_FLAG_HIGHBITDEPTH) ? CONVERT_TO_SHORTPTR(base)[y * stride + x] : base[y * stride + x];
        h ^= v; h *= 16777619u;
      }
  }
  stage_hash[stage] = h;
  stage_seen[stage] = 1;
  /* AV1_REC_DUMP=<file>: the reconstruction (stage 0) of every frame appended as int32 samples, plane by plane, crop
   * size (diagnosis: the C# test writes ours with AV1_REC_DUMP_DIR) */
  if (stage == 0 && getenv("AV1_REC_DUMP")) {
    FILE *rf = fopen(getenv("AV1_REC_DUMP"), "ab");
    if (rf) {
      for (int p = 0; p < planes; p++) {
        const int w = p ? b->uv_crop_width : b->y_crop_width, ht = p ? b->uv_crop_height : b->y_crop_height;
        const int stride = p ? b->uv_stride : b->y_stride;
        const uint8_t *base = p == 0 ? b->y_buffer : (p == 1 ? b->u_buffer : b->v_buffer);
        for (int y = 0; y < ht; y++)
          for (int x = 0; x < w; x++) {
            int v = (b->flags & YV12_FLAG_HIGHBITDEPTH) ? CONVERT_TO_SHORTPTR(base)[y * stride + x] : base[y * stride + x];
            fwrite(&v, 4, 1, rf);
          }
      }
      fclose(rf);
    }
  }
}

static void on_frame(void *decoder, void *ctx) {
  (void)ctx;
  AV1Decoder *pbi = (AV1Decoder *)decoder;
  AV1_COMMON *cm = &pbi->common;
  const FeatureFlags *f = &cm->features;
  const CommonQuantParams *q = &cm->quant_params;
  const struct segmentation *seg = &cm->seg;
  const struct loopfilter *lf = &cm->lf;
  const CdefInfo *cdef = &cm->cdef_info;
  const aom_film_grain_t *g = &cm->film_grain_params;
  int tmp[64];
  pos = 0;
  put("type", cm->current_frame.frame_type);
  put("show", cm->show_frame);
  put("showable", cm->showable_frame);
  put("er", f->error_resilient_mode);
  put("nocdf", f->disable_cdf_update);
  put("sct", f->allow_screen_content_tools);
  if (!frame_is_intra_only(cm)) put("intmv", f->cur_frame_force_integer_mv);
  put("oh", cm->current_frame.order_hint);
  put("pri", f->primary_ref_frame);
  put("refresh", cm->current_frame.refresh_frame_flags);
  const int inter = !frame_is_intra_only(cm);
  if (inter) {
    for (int i = 0; i < 7; i++) tmp[i] = cm->remapped_ref_idx[i];
    puta("refidx", tmp, 7);
  }
  put("w", cm->width); put("h", cm->height); put("uw", cm->superres_upscaled_width);
  put("rw", cm->render_width); put("rh", cm->render_height);
  if (cm->superres_scale_denominator > SCALE_NUMERATOR) put("denom", cm->superres_scale_denominator);
  put("mic", cm->mi_params.mi_cols); put("mir", cm->mi_params.mi_rows);
  put("ibc", f->allow_intrabc);
  if (inter) {
    put("hpmv", f->allow_high_precision_mv); put("refmvs", f->allow_ref_frame_mvs);
    put("mmsw", f->switchable_motion_mode); put("interp", f->interp_filter);
  }
  put("noend", f->refresh_frame_context == REFRESH_FRAME_CONTEXT_DISABLED);
  put("tc", cm->tiles.cols); put("tr", cm->tiles.rows); put("tcl", cm->tiles.log2_cols); put("trl", cm->tiles.log2_rows);
  puta("tcs", cm->tiles.col_start_sb, cm->tiles.cols + 1);
  puta("trs", cm->tiles.row_start_sb, cm->tiles.rows + 1);
  put("ctxid", pbi->context_update_tile_id);
  put("qidx", q->base_qindex); put("dqydc", q->y_dc_delta_q); put("dqudc", q->u_dc_delta_q); put("dquac", q->u_ac_delta_q);
  put("dqvdc", q->v_dc_delta_q); put("dqvac", q->v_ac_delta_q); put("qm", q->using_qmatrix);
  if (q->using_qmatrix) { put("qmy", q->qmatrix_level_y); put("qmu", q->qmatrix_level_u); put("qmv", q->qmatrix_level_v); }
  put("seg", seg->enabled);
  if (seg->enabled) {
    put("segmap", seg->update_map); put("segtmp", seg->temporal_update); put("segdata", seg->update_data);
    for (int s = 0; s < 8; s++) tmp[s] = seg->feature_mask[s];
    puta("segmask", tmp, 8);
    for (int s = 0; s < 8; s++) for (int j = 0; j < 8; j++) tmp[s * 8 + j] = seg->feature_data[s][j];
    puta("segval", tmp, 64);
    put("segpre", seg->segid_preskip); put("seglast", seg->last_active_segid);
  }
  put("dq", cm->delta_q_info.delta_q_present_flag); put("dqres", cm->delta_q_info.delta_q_res);
  put("dlf", cm->delta_q_info.delta_lf_present_flag); put("dlfres", cm->delta_q_info.delta_lf_res);
  put("dlfmulti", cm->delta_q_info.delta_lf_multi);
  put("lossless", f->coded_lossless); put("alllossless", f->all_lossless);
  /* the chroma levels are only coded (and only used) when a luma level is non-zero; libaom keeps stale ones otherwise */
  tmp[0] = lf->filter_level[0]; tmp[1] = lf->filter_level[1]; tmp[2] = lf->filter_level_u; tmp[3] = lf->filter_level_v;
  puta("lf", tmp, (tmp[0] || tmp[1]) ? 4 : 2);
  put("sharp", lf->sharpness_level); put("lfd", lf->mode_ref_delta_enabled);
  for (int i = 0; i < 8; i++) tmp[i] = lf->ref_deltas[i];
  puta("lfref", tmp, 8);
  tmp[0] = lf->mode_deltas[0]; tmp[1] = lf->mode_deltas[1];
  puta("lfmode", tmp, 2);
  if (cm->seq_params->enable_cdef && !f->coded_lossless && !f->allow_intrabc) put("cdefdamp", cdef->cdef_damping);
  put("cdefbits", cdef->cdef_bits);
  puta("cdefy", cdef->cdef_strengths, 1 << cdef->cdef_bits);
  puta("cdefuv", cdef->cdef_uv_strengths, 1 << cdef->cdef_bits);
  for (int p = 0; p < 3; p++) tmp[p] = cm->rst_info[p].frame_restoration_type;
  puta("lr", tmp, 3);
  for (int p = 0; p < 3; p++) tmp[p] = cm->rst_info[p].frame_restoration_type ? cm->rst_info[p].restoration_unit_size : 0;
  puta("lrsize", tmp, 3);
  put("txmode", f->tx_mode); put("refsel", cm->current_frame.reference_mode == REFERENCE_MODE_SELECT);
  put("skipmode", cm->current_frame.skip_mode_info.skip_mode_flag);
  if (cm->current_frame.skip_mode_info.skip_mode_flag) {
    put("skip0", cm->current_frame.skip_mode_info.ref_frame_idx_0 + 1);   /* LAST_FRAME + idx */
    put("skip1", cm->current_frame.skip_mode_info.ref_frame_idx_1 + 1);
  }
  put("warp", f->allow_warped_motion); put("rtx", f->reduced_tx_set_used);
  for (int r = 1; r <= 7 && inter; r++) {
    char k[8];
    tmp[0] = cm->global_motion[r].wmtype;
    for (int i = 0; i < 6; i++) tmp[1 + i] = cm->global_motion[r].wmmat[i];
    snprintf(k, sizeof(k), "gm%d", r);
    puta(k, tmp, 7);
  }
  put("grain", g->apply_grain);
  if (g->apply_grain) {
    put("gseed", g->random_seed); put("gupd", g->update_parameters);
    put("gny", g->num_y_points);
    for (int i = 0; i < g->num_y_points; i++) { tmp[2 * i] = g->scaling_points_y[i][0]; tmp[2 * i + 1] = g->scaling_points_y[i][1]; }
    puta("gy", tmp, 2 * g->num_y_points);
    put("gcfl", g->chroma_scaling_from_luma);
    put("gncb", g->num_cb_points);
    for (int i = 0; i < g->num_cb_points; i++) { tmp[2 * i] = g->scaling_points_cb[i][0]; tmp[2 * i + 1] = g->scaling_points_cb[i][1]; }
    puta("gcb", tmp, 2 * g->num_cb_points);
    put("gncr", g->num_cr_points);
    for (int i = 0; i < g->num_cr_points; i++) { tmp[2 * i] = g->scaling_points_cr[i][0]; tmp[2 * i + 1] = g->scaling_points_cr[i][1]; }
    puta("gcr", tmp, 2 * g->num_cr_points);
    put("gshift", g->scaling_shift); put("glag", g->ar_coeff_lag);
    int nl = 2 * g->ar_coeff_lag * (g->ar_coeff_lag + 1);
    puta("gary", g->ar_coeffs_y, g->num_y_points ? nl : 0);
    int nc = g->num_y_points ? nl + 1 : nl;
    puta("garcb", g->ar_coeffs_cb, (g->chroma_scaling_from_luma || g->num_cb_points) ? nc : 0);
    puta("garcr", g->ar_coeffs_cr, (g->chroma_scaling_from_luma || g->num_cr_points) ? nc : 0);
    put("garshift", g->ar_coeff_shift); put("gscale", g->grain_scale_shift);
    put("gcbm", g->cb_mult); put("gcblm", g->cb_luma_mult); put("gcbo", g->cb_offset);
    put("gcrm", g->cr_mult); put("gcrlm", g->cr_luma_mult); put("gcro", g->cr_offset);
    put("goverlap", g->overlap_flag); put("gclip", g->clip_to_restricted_range);
  }
  /* mode-info grid hash (intra frames: what the phase-2 parse kernel produces): FNV-1a over every 4x4 cell, row-major, of
   * bsize, mode, uv_mode, skip_txfm, tx_size, segment_id, angle_delta[0..1] (uv: directional uv modes only), cfl (alpha idx | signs << 8, only for CFL),
   * palette_size[0..1], use_filter_intra, filter_intra_mode (only when used). Same as the C# Av1MiHash. */
  if (frame_is_intra_only(cm)) {
    unsigned int h = 2166136261u;
    const CommonModeInfoParams *mp = &cm->mi_params;
    for (int r = 0; r < mp->mi_rows; r++)
      for (int c = 0; c < mp->mi_cols; c++) {
        const MB_MODE_INFO *m = mp->mi_grid_base[r * mp->mi_stride + c];
        int v[14];
        v[0] = m->bsize; v[1] = m->mode; v[2] = m->uv_mode; v[3] = m->skip_txfm; v[4] = m->tx_size; v[5] = m->segment_id;
        v[6] = m->angle_delta[0];
        /* libaom leaves angle_delta[1] stale (the previous frame's) where it is not read: blocks that are no chroma reference
         * (uv_mode is UV_DC_PRED there) and non-directional uv modes; only a directional uv mode's delta is coded */
        v[7] = (m->uv_mode >= UV_V_PRED && m->uv_mode <= UV_D67_PRED) ? m->angle_delta[1] : 0;
        v[8] = m->uv_mode == UV_CFL_PRED ? (m->cfl_alpha_idx | (m->cfl_alpha_signs << 8)) : 0;
        v[9] = m->palette_mode_info.palette_size[0]; v[10] = m->palette_mode_info.palette_size[1];
        v[11] = m->filter_intra_mode_info.use_filter_intra;
        v[12] = m->filter_intra_mode_info.use_filter_intra ? m->filter_intra_mode_info.filter_intra_mode : 0;
        v[13] = 0;
        for (int i = 0; i < 14; i++) { h ^= (unsigned int)v[i]; h *= 16777619u; }
        /* AV1_MI_DUMP=1: every cell to stderr (diagnosis; the C# test writes the same with AV1_MI_DUMP_DIR) */
        if (getenv("AV1_MI_DUMP")) {
          fprintf(stderr, "%d %d", r, c);
          for (int i = 0; i < 13; i++) fprintf(stderr, " %d", v[i]);
          fprintf(stderr, " ibc %d %d\n", m->use_intrabc, m->use_intrabc ? (int)m->mv[0].as_int : 0);   /* not hashed */
        }
      }
    pos += snprintf(line + pos, sizeof(line) - pos, "mi=%08x ", h);
    if (getenv("AV1_MI_DUMP")) fprintf(stderr, "end mi=%08x\n", h);
  } else {
    /* inter frames: mii= over every 4x4 cell of the fields libaom sets for the block's kind (the rest is stale):
     * all blocks bsize, mode, skip_txfm, skip_mode, segment_id, ref_frame[0..1]; intra blocks (ref_frame[0] == INTRA)
     * uv_mode, angle deltas (uv only for directional uv), cfl (uv CFL only), palette sizes, filter intra; inter blocks
     * mv[0..1] (as_int; mv[1] only compound), interp filters (as_int), motion_mode, inter-intra (ref_frame[1] == INTRA:
     * interintra_mode, use_wedge, wedge index if used), compound (ref_frame[1] > INTRA: type, wedge index + sign for
     * WEDGE, mask_type for DIFFWTD, compound_idx, comp_group_idx). Same as the C# Av1InterMiHash. */
    unsigned int h = 2166136261u;
    const CommonModeInfoParams *mp = &cm->mi_params;
    for (int r = 0; r < mp->mi_rows; r++)
      for (int c = 0; c < mp->mi_cols; c++) {
        const MB_MODE_INFO *m = mp->mi_grid_base[r * mp->mi_stride + c];
        int v[24];
        int n = 0;
        v[n++] = m->bsize; v[n++] = m->mode; v[n++] = m->skip_txfm; v[n++] = m->skip_mode; v[n++] = m->segment_id;
        v[n++] = m->ref_frame[0]; v[n++] = m->ref_frame[1];
        if (m->ref_frame[0] <= INTRA_FRAME) {
          v[n++] = m->uv_mode; v[n++] = m->angle_delta[0];
          v[n++] = (m->uv_mode >= UV_V_PRED && m->uv_mode <= UV_D67_PRED) ? m->angle_delta[1] : 0;
          v[n++] = m->uv_mode == UV_CFL_PRED ? (m->cfl_alpha_idx | (m->cfl_alpha_signs << 8)) : 0;
          v[n++] = m->palette_mode_info.palette_size[0]; v[n++] = m->palette_mode_info.palette_size[1];
          v[n++] = m->filter_intra_mode_info.use_filter_intra;
          v[n++] = m->filter_intra_mode_info.use_filter_intra ? m->filter_intra_mode_info.filter_intra_mode : 0;
        } else {
          v[n++] = (int)m->mv[0].as_int;
          v[n++] = m->ref_frame[1] > INTRA_FRAME ? (int)m->mv[1].as_int : 0;
          v[n++] = (int)m->interp_filters.as_int; v[n++] = m->motion_mode;
          if (m->ref_frame[1] == INTRA_FRAME) {
            v[n++] = m->interintra_mode; v[n++] = m->use_wedge_interintra;
            v[n++] = m->use_wedge_interintra ? m->interintra_wedge_index : 0;
          } else if (m->ref_frame[1] > INTRA_FRAME) {
            v[n++] = m->interinter_comp.type;
            v[n++] = m->interinter_comp.type == COMPOUND_WEDGE ? m->interinter_comp.wedge_index : 0;
            v[n++] = m->interinter_comp.type == COMPOUND_WEDGE ? m->interinter_comp.wedge_sign : 0;
            v[n++] = m->interinter_comp.type == COMPOUND_DIFFWTD ? m->interinter_comp.mask_type : 0;
            v[n++] = m->compound_idx; v[n++] = m->comp_group_idx;
          }
        }
        for (int i = 0; i < n; i++) { h ^= (unsigned int)v[i]; h *= 16777619u; }
        if (getenv("AV1_MI_DUMP")) {
          fprintf(stderr, "%d %d", r, c);
          for (int i = 0; i < n; i++) fprintf(stderr, " %d", v[i]);
          fprintf(stderr, "\n");
        }
      }
    pos += snprintf(line + pos, sizeof(line) - pos, "mii=%08x ", h);
    if (getenv("AV1_MI_DUMP")) fprintf(stderr, "end mii=%08x\n", h);
  }
  /* AV1_FC_DUMP=<file>: the frame's saved entropy context (cm->fc after the frame, counters reset) appended per decoded
   * frame (diagnosis: the C# test writes ours with AV1_FC_DUMP_DIR) */
  if (getenv("AV1_FC_DUMP")) {
    FILE *fc = fopen(getenv("AV1_FC_DUMP"), "ab");
    if (fc) { fwrite(cm->fc, 1, sizeof(*cm->fc), fc); fclose(fc); }
  }
  if (od_ec_trace_fp) fprintf(od_ec_trace_fp, "end frame\n");
  static const char *const stage_name[6] = { "rec", "lf", "cdef", "sr", "lr", "out" };
  for (int i = 0; i < 6; i++)
    if (stage_seen[i]) pos += snprintf(line + pos, sizeof(line) - pos, "%s=%08x ", stage_name[i], stage_hash[i]);
  memset(stage_seen, 0, sizeof(stage_seen));
  if (pos > 0) line[pos - 1] = 0;
  printf("%s\n", line);
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: av1hdr_dump file.ivf\n"); return 2; }
  FILE *fp = fopen(argv[1], "rb");
  if (!fp) return 1;
  unsigned char hdr[32];
  if (fread(hdr, 1, 32, fp) != 32 || memcmp(hdr, "DKIF", 4)) { fprintf(stderr, "not IVF\n"); return 1; }
  int hlen = hdr[6] | (hdr[7] << 8);
  fseek(fp, hlen, SEEK_SET);
  aom_codec_ctx_t codec;
  if (aom_codec_dec_init(&codec, aom_codec_av1_dx(), NULL, 0)) { fprintf(stderr, "init failed\n"); return 1; }
  aom_inspect_init ii = { on_frame, NULL };
  av1_ref_stage_hook = on_stage;
  if (getenv("AV1_SYM_TRACE")) od_ec_trace_fp = fopen(getenv("AV1_SYM_TRACE"), "w");
  aom_codec_control(&codec, AV1_SET_INSPECTION_CALLBACK, &ii);
  unsigned char fh[12];
  while (fread(fh, 1, 12, fp) == 12) {
    unsigned int size = fh[0] | (fh[1] << 8) | (fh[2] << 16) | ((unsigned)fh[3] << 24);
    unsigned char *buf = malloc(size ? size : 1);
    if (fread(buf, 1, size, fp) != size) { free(buf); break; }
    /* libaom calls the inspection callback only on its one-frame-at-a-time inspection path (decoder_inspect, taken when
     * user_priv is an Av1DecodeReturn): decode the temporal unit frame by frame, as examples/inspect.c does. */
    const unsigned char *p = buf, *end = buf + size;
    while (p < end) {
      Av1DecodeReturn adr;
      if (aom_codec_decode(&codec, p, (unsigned int)(end - p), &adr)) {
        fprintf(stderr, "decode failed: %s\n", aom_codec_error_detail(&codec)); free(buf); return 1;
      }
      if (adr.buf <= p) break;
      p = adr.buf;
      aom_codec_iter_t it = NULL;
      while (aom_codec_get_frame(&codec, &it)) {}
    }
    free(buf);
  }
  aom_codec_destroy(&codec);
  return 0;
}
