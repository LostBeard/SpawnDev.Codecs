/* Dumps libaom's default AV1 entropy context (FRAME_CONTEXT, BSD-2-Clause libaom) for our decoder: the raw struct for each
 * of the 4 coefficient q contexts (av1_default_coef_probs picks by base_qindex: <= 20, <= 60, <= 120, else), and every
 * field's byte offset and size, so the GPU context uses libaom's exact layout.
 *   cdf_dump <out.bin>    (fields on stdout: "F <name> <offset> <bytes>", then "S <sizeof FRAME_CONTEXT>")
 */
#include <stdio.h>
#include <stddef.h>
#include <string.h>
#include "av1/common/av1_common_int.h"
#include "av1/common/entropy.h"
#include "av1/common/entropymode.h"
#include "av1/common/entropymv.h"

#define F(x) printf("F %s %u %u\n", #x, (unsigned)offsetof(FRAME_CONTEXT, x), (unsigned)sizeof(((FRAME_CONTEXT *)0)->x))
#define MVC(c, k) \
  F(c.comps[k].classes_cdf); F(c.comps[k].class0_fp_cdf); F(c.comps[k].fp_cdf); F(c.comps[k].sign_cdf); \
  F(c.comps[k].class0_hp_cdf); F(c.comps[k].hp_cdf); F(c.comps[k].class0_cdf); F(c.comps[k].bits_cdf)

static AV1_COMMON cm;
static FRAME_CONTEXT fc;

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: cdf_dump out.bin\n"); return 2; }
  F(txb_skip_cdf); F(eob_extra_cdf); F(dc_sign_cdf);
  F(eob_flag_cdf16); F(eob_flag_cdf32); F(eob_flag_cdf64); F(eob_flag_cdf128); F(eob_flag_cdf256); F(eob_flag_cdf512);
  F(eob_flag_cdf1024); F(coeff_base_eob_cdf); F(coeff_base_cdf); F(coeff_br_cdf);
  F(newmv_cdf); F(zeromv_cdf); F(refmv_cdf); F(drl_cdf); F(inter_compound_mode_cdf); F(compound_type_cdf); F(wedge_idx_cdf);
  F(interintra_cdf); F(wedge_interintra_cdf); F(interintra_mode_cdf); F(motion_mode_cdf); F(obmc_cdf);
  F(palette_y_size_cdf); F(palette_uv_size_cdf); F(palette_y_color_index_cdf); F(palette_uv_color_index_cdf);
  F(palette_y_mode_cdf); F(palette_uv_mode_cdf); F(comp_inter_cdf); F(single_ref_cdf); F(comp_ref_type_cdf);
  F(uni_comp_ref_cdf); F(comp_ref_cdf); F(comp_bwdref_cdf); F(txfm_partition_cdf); F(compound_index_cdf);
  F(comp_group_idx_cdf); F(skip_mode_cdfs); F(skip_txfm_cdfs); F(intra_inter_cdf);
  F(nmvc.joints_cdf); MVC(nmvc, 0); MVC(nmvc, 1);
  F(ndvc.joints_cdf); MVC(ndvc, 0); MVC(ndvc, 1);
  F(intrabc_cdf); F(seg.pred_cdf); F(seg.spatial_pred_seg_cdf); F(filter_intra_cdfs); F(filter_intra_mode_cdf);
  F(switchable_restore_cdf); F(wiener_restore_cdf); F(sgrproj_restore_cdf); F(y_mode_cdf); F(uv_mode_cdf); F(partition_cdf);
  F(switchable_interp_cdf); F(kf_y_cdf); F(angle_delta_cdf); F(tx_size_cdf); F(delta_q_cdf); F(delta_lf_multi_cdf);
  F(delta_lf_cdf); F(intra_ext_tx_cdf); F(inter_ext_tx_cdf); F(cfl_sign_cdf); F(cfl_alpha_cdf);
  printf("S %u\n", (unsigned)sizeof(FRAME_CONTEXT));

  FILE *out = fopen(argv[1], "wb");
  if (!out) return 1;
  static const int qindex[4] = { 0, 40, 100, 200 };   /* one per q context */
  for (int i = 0; i < 4; i++) {
    memset(&fc, 0, sizeof(fc));
    cm.fc = &fc;
    cm.quant_params.base_qindex = qindex[i];
    av1_init_mode_probs(&fc);
    av1_init_mv_probs(&cm);
    av1_default_coef_probs(&cm);
    fwrite(&fc, sizeof(fc), 1, out);
  }
  fclose(out);
  return 0;
}
