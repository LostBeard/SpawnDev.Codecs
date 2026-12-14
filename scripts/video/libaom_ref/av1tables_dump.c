/* av1tables_dump: libaom's (BSD-2-Clause) constant AV1 tables, written as C# for our decoder so none is transcribed by hand.
 * Output: the packed int32 tables to <out.bin> (scan / iscan of every tx size x tx type at ScanOffset[tx * 16 + type], the
 * quantizer lookups, ...) and, on stdout, Av1Tables.g.cs with every table's offset.
 *   av1tables_dump <out.bin> > Av1Tables.g.cs   (then gzip out.bin -> Av1Tables.bin.gz)
 */
#include <stdio.h>
#include <string.h>
#include "av1/common/av1_common_int.h"
#include "av1/common/blockd.h"
#include "av1/common/common_data.h"
#include "av1/common/quant_common.h"
#include "av1/common/reconintra.h"
#include "av1/common/scan.h"
#include "av1/common/txb_common.h"
#include "av1/common/entropymode.h"
#include "av1/common/restoration.h"

static int data[1 << 20];
static int n;
static char names[1 << 16];
static int npos;

static void begin(const char *name) { npos += snprintf(names + npos, sizeof(names) - npos, "    public const int %s = %d;\n", name, n); }
/* Every table is read at its real element size (sizeof(table) / count), so an enum's storage width cannot be misread. */
static void put(const void *arr, size_t total, int count, int is_signed) {
  size_t es = total / (size_t)count;
  for (int i = 0; i < count; i++) {
    const unsigned char *p = (const unsigned char *)arr + es * i;
    int v;
    if (es == 1) v = is_signed ? (int)*(const int8_t *)p : (int)*(const uint8_t *)p;
    else if (es == 2) v = is_signed ? (int)*(const int16_t *)p : (int)*(const uint16_t *)p;
    else v = *(const int *)p;
    data[n++] = v;
  }
}
#define U8(name, arr, count) do { begin(#name); put(arr, sizeof(arr), (count), 0); } while (0)
#define I8(name, arr, count) do { begin(#name); put(arr, sizeof(arr), (count), 1); } while (0)
#define I16 I8
#define U16 U8
#define I32 I8
#define E8 U8

int main(int argc, char **argv) {
  U8(MiSizeWideLog2, mi_size_wide_log2, BLOCK_SIZES_ALL);
  U8(MiSizeHighLog2, mi_size_high_log2, BLOCK_SIZES_ALL);
  U8(MiSizeWide, mi_size_wide, BLOCK_SIZES_ALL);
  U8(MiSizeHigh, mi_size_high, BLOCK_SIZES_ALL);
  U8(BlockSizeWide, block_size_wide, BLOCK_SIZES_ALL);
  U8(BlockSizeHigh, block_size_high, BLOCK_SIZES_ALL);
  U8(SizeGroupLookup, size_group_lookup, BLOCK_SIZES_ALL);
  U8(NumPelsLog2Lookup, num_pels_log2_lookup, BLOCK_SIZES_ALL);
  E8(SubsizeLookup, subsize_lookup, EXT_PARTITION_TYPES * SQR_BLOCK_SIZES);
  E8(MaxTxsizeLookup, max_txsize_lookup, BLOCK_SIZES_ALL);
  E8(MaxTxsizeRectLookup, max_txsize_rect_lookup, BLOCK_SIZES_ALL);
  E8(VtxTab, vtx_tab, TX_TYPES);
  E8(HtxTab, htx_tab, TX_TYPES);
  E8(SubTxSizeMap, sub_tx_size_map, TX_SIZES_ALL);
  E8(TxsizeHorzMap, txsize_horz_map, TX_SIZES_ALL);
  E8(TxsizeVertMap, txsize_vert_map, TX_SIZES_ALL);
  I32(TxSizeWide, tx_size_wide, TX_SIZES_ALL);
  I32(TxSizeHigh, tx_size_high, TX_SIZES_ALL);
  I32(TxSizeWideUnit, tx_size_wide_unit, TX_SIZES_ALL);
  I32(TxSizeHighUnit, tx_size_high_unit, TX_SIZES_ALL);
  I32(TxSizeWideLog2, tx_size_wide_log2, TX_SIZES_ALL);
  I32(TxSizeWideUnitLog2, tx_size_wide_unit_log2, TX_SIZES_ALL);
  I32(TxSizeHighLog2, tx_size_high_log2, TX_SIZES_ALL);
  I32(TxSizeHighUnitLog2, tx_size_high_unit_log2, TX_SIZES_ALL);
  I32(TxSize2d, tx_size_2d, TX_SIZES_ALL + 1);
  E8(TxsizeToBsize, txsize_to_bsize, TX_SIZES_ALL);
  E8(TxsizeSqrMap, txsize_sqr_map, TX_SIZES_ALL);
  E8(TxsizeSqrUpMap, txsize_sqr_up_map, TX_SIZES_ALL);
  I8(TxsizeLog2Minus4, txsize_log2_minus4, TX_SIZES_ALL);
  E8(TxModeToBiggestTxSize, tx_mode_to_biggest_tx_size, TX_MODES);
  E8(SsSizeLookup, av1_ss_size_lookup, BLOCK_SIZES_ALL * 4);
  I32(IntraModeContext, intra_mode_context, INTRA_MODES);
  I32(QuantDistWeight, quant_dist_weight, 8);
  I32(QuantDistLookupTable, quant_dist_lookup_table, 8);
  E8(FimodeToIntradir, fimode_to_intradir, FILTER_INTRA_MODES);
  I32(NumExtTxSet, av1_num_ext_tx_set, EXT_TX_SET_TYPES);
  I32(ExtTxUsed, av1_ext_tx_used, EXT_TX_SET_TYPES * TX_TYPES);
  U16(DerivedIntraTxUsedFlag, av1_derived_intra_tx_used_flag, INTRA_MODES);
  U16(ReducedIntraTxUsedFlag, av1_reduced_intra_tx_used_flag, INTRA_MODES);
  U16(ExtTxUsedFlag, av1_ext_tx_used_flag, EXT_TX_SET_TYPES);
  E8(ExtTxSetLookup, av1_ext_tx_set_lookup, 4);
  I32(ExtTxSetIndex, ext_tx_set_index, 2 * EXT_TX_SET_TYPES);
  U8(ModeToAngleMap, mode_to_angle_map, INTRA_MODES);
  I16(EobGroupStart, av1_eob_group_start, 12);
  I16(EobOffsetBits, av1_eob_offset_bits, 12);
  I32(BaseLevelCountToIndex, base_level_count_to_index, 13);
  E8(TxTypeToClass, tx_type_to_class, TX_TYPES);
  U8(ClipMax3, clip_max3, 256);
  I32(NzMapCtxOffset1d, nz_map_ctx_offset_1d, 32);
  I8(TxbCtxDcSignContexts, kTxbCtxDcSignContexts, 4 * 16 + 1);   /* MAX_TX_SIZE_UNIT is #undef'd after txb_common.h uses it */
  U8(TxbCtxSkipContexts, kTxbCtxSkipContexts, 25);
  E8(InterintraToIntraMode, interintra_to_intra_mode, INTERINTRA_MODES);
  I8(FilterIntraTaps, av1_filter_intra_taps, FILTER_INTRA_MODES * 8 * 8);
  I16(DrIntraDerivative, dr_intra_derivative, 90);
  I32(ExtTxInv, av1_ext_tx_inv, EXT_TX_SET_TYPES * TX_TYPES);
  I32(PaletteColorIndexContextLookup, av1_palette_color_index_context_lookup, MAX_COLOR_CONTEXT_HASH + 1);
  /* intra_mode_to_tx_type (a function-local table): through libaom's own function with a dummy block */
  {
    MB_MODE_INFO mb;
    memset(&mb, 0, sizeof(mb));
    begin("YModeToTxType");
    for (int m = 0; m < INTRA_MODES; m++) { mb.mode = (PREDICTION_MODE)m; data[n++] = intra_mode_to_tx_type(&mb, PLANE_TYPE_Y); }
    begin("UvModeToTxType");
    for (int m = 0; m < UV_INTRA_MODES; m++) { mb.uv_mode = (UV_PREDICTION_MODE)m; data[n++] = intra_mode_to_tx_type(&mb, PLANE_TYPE_UV); }
  }
  /* loop restoration: av1_sgr_params[16] {r0, e0, r1, e1}; Wiener / sgrproj coding bounds (libaom's macros) */
  begin("SgrParams");
  for (int i = 0; i < (1 << SGRPROJ_PARAMS_BITS); i++) {
    data[n++] = av1_sgr_params[i].r[0]; data[n++] = av1_sgr_params[i].s[0];
    data[n++] = av1_sgr_params[i].r[1]; data[n++] = av1_sgr_params[i].s[1];
  }
  begin("LrConsts");   /* tap0/1/2 MINV, MAXV, SUBEXP_K, MIDV; then PRJ MIN0, MAX0, MIN1, MAX1, SUBEXP_K, PARAMS_BITS */
  {
    const int lc[] = { WIENER_FILT_TAP0_MINV, WIENER_FILT_TAP0_MAXV, WIENER_FILT_TAP0_SUBEXP_K, WIENER_FILT_TAP0_MIDV,
                       WIENER_FILT_TAP1_MINV, WIENER_FILT_TAP1_MAXV, WIENER_FILT_TAP1_SUBEXP_K, WIENER_FILT_TAP1_MIDV,
                       WIENER_FILT_TAP2_MINV, WIENER_FILT_TAP2_MAXV, WIENER_FILT_TAP2_SUBEXP_K, WIENER_FILT_TAP2_MIDV,
                       SGRPROJ_PRJ_MIN0, SGRPROJ_PRJ_MAX0, SGRPROJ_PRJ_MIN1, SGRPROJ_PRJ_MAX1, SGRPROJ_PRJ_SUBEXP_K,
                       SGRPROJ_PARAMS_BITS };
    for (int i = 0; i < (int)(sizeof(lc) / sizeof(lc[0])); i++) data[n++] = lc[i];
  }
  /* partition_context_lookup[bsize]: above, left */
  begin("PartitionContextLookup");
  for (int b = 0; b < BLOCK_SIZES_ALL; b++) { data[n++] = partition_context_lookup[b].above; data[n++] = partition_context_lookup[b].left; }
  /* nz_map_ctx_offset per tx size (each is tx_size_2d entries) */
  begin("NzMapCtxOffsetOffset");
  int nzBase = n;
  n += TX_SIZES_ALL;
  for (int t = 0; t < TX_SIZES_ALL; t++) {
    data[nzBase + t] = n;
    int cnt = tx_size_2d[t] > 1024 ? 1024 : tx_size_2d[t];
    for (int i = 0; i < cnt; i++) data[n++] = av1_nz_map_ctx_offset[t][i];
  }
  /* scan orders: ScanOffset[tx * 16 + type] -> scan (count entries) then iscan (count entries) */
  begin("ScanOffset");
  int scanBase = n;
  n += TX_SIZES_ALL * TX_TYPES;
  for (int t = 0; t < TX_SIZES_ALL; t++) {
    int cnt = tx_size_2d[t] > 1024 ? 1024 : tx_size_2d[t];
    for (int ty = 0; ty < TX_TYPES; ty++) {
      const SCAN_ORDER *so = &av1_scan_orders[t][ty];
      data[scanBase + t * TX_TYPES + ty] = n;
      for (int i = 0; i < cnt; i++) data[n++] = so->scan[i];
      for (int i = 0; i < cnt; i++) data[n++] = so->iscan[i];
    }
  }
  /* quantizers: [bitdepth 8/10/12][qindex 0..255] */
  begin("DcQ");
  for (int b = 0; b < 3; b++) for (int q = 0; q < 256; q++) data[n++] = av1_dc_quant_QTX(q, 0, (aom_bit_depth_t)(8 + 2 * b));
  begin("AcQ");
  for (int b = 0; b < 3; b++) for (int q = 0; q < 256; q++) data[n++] = av1_ac_quant_QTX(q, 0, (aom_bit_depth_t)(8 + 2 * b));

  /* argv[1]: the packed tables as little-endian int32 (gen: gzip -> Av1Tables.bin.gz, embedded). stdout: the offsets class. */
  if (argc > 1) {
    FILE *bf = fopen(argv[1], "wb");
    if (!bf) return 1;
    fwrite(data, sizeof(int), (size_t)n, bf);
    fclose(bf);
  }
  printf("// <auto-generated> by scripts/video/libaom_ref/av1tables_dump.c from libaom v3.15.3 (BSD-2-Clause + AV1 Patent\n");
  printf("// License 1.0; see NOTICE.md): offsets of libaom's constant AV1 tables in Av1Tables.bin.gz (int32, embedded).\n");
  printf("// Do not edit. </auto-generated>\n\n");
  printf("namespace SpawnDev.Codecs.Video.Av1.Decoder;\n\n");
  printf("/// <summary>Offsets of libaom's constant AV1 tables in the packed table data (Av1TableData).</summary>\n");
  printf("internal static class Av1Tables\n{\n%s", names);
  printf("    /// <summary>Entries of the packed data.</summary>\n    public const int Total = %d;\n}\n", n);
  return 0;
}
