#include <stdio.h>
#include <string.h>
#include <malloc.h>
#include "vorbis/codec.h"
#include "vorbis/vorbisenc.h"
#include "codec_internal.h"
#include "psy.h"

void vref_qsort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *))
{
    char *b = base, t[64];
    size_t i, j;
    for (i = 1; i < n; i++) {
        memcpy(t, b + i * size, size);
        for (j = i; j > 0 && cmp(b + (j - 1) * size, t) > 0; j--) memcpy(b + j * size, b + (j - 1) * size, size);
        memcpy(b + j * size, t, size);
    }
}

static FILE *taps;
static void tap(char *base, int i, const void *v, int n, int isInt)
{
    char name[16] = { 0 };
    int head[3];
    if (!taps) return;
    strncpy(name, base, 15);
    head[0] = i; head[1] = n; head[2] = isInt;
    fwrite(name, 1, 16, taps); fwrite(head, 4, 3, taps); fwrite(v, 4, n, taps);
}
void _analysis_output(char *base, int i, float *v, int n, int bark, int dB, ogg_int64_t off) { tap(base, i, v, n, 0); }
void vref_ints(char *base, int i, int *v, int n) { tap(base, i, v, n, 1); }
extern long vref_seq;

typedef struct {
    int channels, rate, managed_setup;          /* 0: by quality */
    float quality;
    int max, nominal, min;                      /* b/s, -1: none */
    int manage;                                 /* 0: RATEMANAGE2_SET with no argument, 1: as set up, 2: with the numbers below */
    int reservoir;
    double bias, damping, lowpass, iblock;      /* lowpass 0: not set */
    int coupling, piece;
} vref_config;

/* returns the packets, the three headers first; or below 0. info: 4 ints a packet: bytes, granule, last, 0 */
__declspec(dllexport) int vref_encode(const vref_config *c, const float *pcm, long long samples, unsigned char *out, long long cap, int *info, int most, const char *tapFile)
{
    vorbis_info vi; vorbis_dsp_state vd; vorbis_block vb; vorbis_comment vc;
    ogg_packet op, h[3];
    long long at = 0, used = 0;
    int packets = 0, r, i, ended = 0;
    vorbis_info_init(&vi);
    r = c->managed_setup ? vorbis_encode_setup_managed(&vi, c->channels, c->rate, c->max, c->nominal, c->min) : vorbis_encode_setup_vbr(&vi, c->channels, c->rate, c->quality);
    if (r) return r;
    if (c->manage == 0) r = vorbis_encode_ctl(&vi, OV_ECTL_RATEMANAGE2_SET, NULL);
    if (c->manage == 2) {
        struct ovectl_ratemanage2_arg a;
        vorbis_encode_ctl(&vi, OV_ECTL_RATEMANAGE2_GET, &a);
        a.management_active = 1;
        a.bitrate_limit_reservoir_bits = c->reservoir;
        a.bitrate_limit_reservoir_bias = c->bias;
        a.bitrate_average_damping = c->damping;
        r = vorbis_encode_ctl(&vi, OV_ECTL_RATEMANAGE2_SET, &a);
    }
    if (r) return r;
    if (c->lowpass) { double v = c->lowpass; if ((r = vorbis_encode_ctl(&vi, OV_ECTL_LOWPASS_SET, &v)) != 0) return r; }
    if (c->iblock) { double v = c->iblock; if ((r = vorbis_encode_ctl(&vi, OV_ECTL_IBLOCK_SET, &v)) != 0) return r; }
    if (!c->coupling) { int v = 0; if ((r = vorbis_encode_ctl(&vi, OV_ECTL_COUPLING_SET, &v)) != 0) return r; }
    if ((r = vorbis_encode_setup_init(&vi)) != 0) return r;
    vorbis_comment_init(&vc);
    if (vorbis_analysis_init(&vd, &vi)) return -1000;
    vorbis_block_init(&vd, &vb);
    vorbis_analysis_headerout(&vd, &vc, &h[0], &h[1], &h[2]);
    taps = tapFile && *tapFile ? fopen(tapFile, "wb") : NULL;
    vref_seq = 0;
    if (taps) {
        codec_setup_info *ci = vi.codec_setup;
        private_state *b = vd.backend_state;
        int j, k;
        for (i = 0; i < ci->psys; i++) {
            vorbis_look_psy *look = b->psy + i;
            float *all = malloc(P_BANDS * P_LEVELS * (EHMER_MAX + 2) * sizeof(*all));
            for (j = 0; j < P_BANDS; j++) for (k = 0; k < P_LEVELS; k++) memcpy(all + (j * P_LEVELS + k) * (EHMER_MAX + 2), look->tonecurves[j][k], (EHMER_MAX + 2) * sizeof(*all));
            tap("curves", i, all, P_BANDS * P_LEVELS * (EHMER_MAX + 2), 0);
            tap("ath", i, look->ath, look->n, 0);
            for (j = 0; j < P_NOISECURVES; j++) { char name[16]; sprintf(name, "noiseoffset%d", j); tap(name, i, look->noiseoffset[j], look->n, 0); }
            tap("toneatt", i, look->vi->toneatt, P_BANDS, 0);
            { float few[7]; few[0] = look->vi->ath_adjatt; few[1] = look->vi->ath_maxatt; few[2] = look->vi->tone_masteratt[0]; few[3] = look->vi->tone_masteratt[1]; few[4] = look->vi->tone_masteratt[2];
              few[5] = look->vi->tone_abs_limit; few[6] = look->vi->noisemaxsupp; tap("few", i, few, 7, 0); }
            { float few[3]; few[0] = look->vi->tone_centerboost; few[1] = look->vi->tone_decay; few[2] = look->vi->max_curve_dB; tap("tone3", i, few, 3, 0); }
            free(all);
        }
    }
    for (i = 0; i < 3; i++) {
        memcpy(out + used, h[i].packet, h[i].bytes); used += h[i].bytes;
        info[packets * 4] = h[i].bytes; info[packets * 4 + 1] = 0; info[packets * 4 + 2] = 0; packets++;
    }
    while (!ended) {
        int n = samples - at < c->piece ? (int)(samples - at) : c->piece, k;
        if (n == 0) ended = 1;
        else {
            float **b = vorbis_analysis_buffer(&vd, n);
            for (k = 0; k < n; k++) for (i = 0; i < c->channels; i++) b[i][k] = pcm[(at + k) * c->channels + i];
        }
        vorbis_analysis_wrote(&vd, n);
        at += n;
        while (vorbis_analysis_blockout(&vd, &vb) == 1) {
            vorbis_analysis(&vb, NULL);
            vorbis_bitrate_addblock(&vb);
            while (vorbis_bitrate_flushpacket(&vd, &op)) {
                if (packets == most || used + op.bytes > cap) return -1001;
                memcpy(out + used, op.packet, op.bytes); used += op.bytes;
                info[packets * 4] = op.bytes; info[packets * 4 + 1] = (int)op.granulepos; info[packets * 4 + 2] = op.e_o_s; packets++;
            }
        }
    }
    if (taps) fclose(taps);
    taps = NULL;
    vorbis_block_clear(&vb); vorbis_dsp_clear(&vd); vorbis_comment_clear(&vc); vorbis_info_clear(&vi);
    return packets;
}
