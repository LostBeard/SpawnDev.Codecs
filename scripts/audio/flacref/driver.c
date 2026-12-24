/* flacref.dll: libFLAC (Xiph, BSD licence, not part of this repository) in memory, as the yardstick of our FLAC encoder:
   its encoder with every option, its decoder with MD5 and metadata checks, its seeking, its metadata blocks.
   Built by build.bat; used by ../check_flac_encoder.py. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "FLAC/stream_encoder.h"
#include "FLAC/stream_decoder.h"
#include "FLAC/metadata.h"
#define API __declspec(dllexport)

typedef struct { unsigned char *d; size_t cap, len, pos; } Mem;
static FLAC__StreamEncoderWriteStatus wr(const FLAC__StreamEncoder *e, const FLAC__byte b[], size_t n, uint32_t s, uint32_t f, void *u)
{
    Mem *m = u;
    if (m->pos + n > m->cap) return FLAC__STREAM_ENCODER_WRITE_STATUS_FATAL_ERROR;
    memcpy(m->d + m->pos, b, n);
    m->pos += n;
    if (m->pos > m->len) m->len = m->pos;
    return FLAC__STREAM_ENCODER_WRITE_STATUS_OK;
}
static FLAC__StreamEncoderSeekStatus sk(const FLAC__StreamEncoder *e, FLAC__uint64 o, void *u) { ((Mem*)u)->pos = (size_t)o; return FLAC__STREAM_ENCODER_SEEK_STATUS_OK; }
static FLAC__StreamEncoderTellStatus tl(const FLAC__StreamEncoder *e, FLAC__uint64 *o, void *u) { *o = ((Mem*)u)->pos; return FLAC__STREAM_ENCODER_TELL_STATUS_OK; }

/* o: level, block size, max order, precision, min partition order, max partition order, mid-side, loose, exhaustive, precision search,
   subset, limit bitrate, escape (each -1: the level's). Returns the file's bytes or a negative status. */
static long long encode(const int *pcm, long long samples, int channels, int bits, int rate, const int *o, const char *apod, unsigned char *out, long long cap,
    FLAC__StreamMetadata **blocks, int count)
{
    Mem m = { out, (size_t)cap, 0, 0 };
    long long r = -1, at = 0;
    int ok = 1, s;
    FLAC__StreamEncoder *e = FLAC__stream_encoder_new();
    FLAC__stream_encoder_set_channels(e, channels);
    FLAC__stream_encoder_set_bits_per_sample(e, bits);
    FLAC__stream_encoder_set_sample_rate(e, rate);
    FLAC__stream_encoder_set_total_samples_estimate(e, samples);
    if (o[0] >= 0) FLAC__stream_encoder_set_compression_level(e, o[0]);
    if (o[1] >= 0) FLAC__stream_encoder_set_blocksize(e, o[1]);
    if (o[2] >= 0) FLAC__stream_encoder_set_max_lpc_order(e, o[2]);
    if (o[3] >= 0) FLAC__stream_encoder_set_qlp_coeff_precision(e, o[3]);
    if (o[4] >= 0) FLAC__stream_encoder_set_min_residual_partition_order(e, o[4]);
    if (o[5] >= 0) FLAC__stream_encoder_set_max_residual_partition_order(e, o[5]);
    if (o[6] >= 0) FLAC__stream_encoder_set_do_mid_side_stereo(e, o[6]);
    if (o[7] >= 0) FLAC__stream_encoder_set_loose_mid_side_stereo(e, o[7]);
    if (o[8] >= 0) FLAC__stream_encoder_set_do_exhaustive_model_search(e, o[8]);
    if (o[9] >= 0) FLAC__stream_encoder_set_do_qlp_coeff_prec_search(e, o[9]);
    if (o[10] >= 0) FLAC__stream_encoder_set_streamable_subset(e, o[10]);
    if (o[11] >= 0) FLAC__stream_encoder_set_limit_min_bitrate(e, o[11]);
    if (o[12] >= 0) FLAC__stream_encoder_set_do_escape_coding(e, o[12]);
    if (apod && *apod) FLAC__stream_encoder_set_apodization(e, apod);
    if (count) FLAC__stream_encoder_set_metadata(e, blocks, count);
    s = FLAC__stream_encoder_init_stream(e, wr, sk, tl, NULL, &m);
    if (s != FLAC__STREAM_ENCODER_INIT_STATUS_OK) { FLAC__stream_encoder_delete(e); return -100 - s; }
    while (ok && at < samples)
    {
        unsigned n = samples - at > 65536 ? 65536 : (unsigned)(samples - at);
        ok = FLAC__stream_encoder_process_interleaved(e, pcm + at * channels, n);
        at += n;
    }
    if (FLAC__stream_encoder_finish(e) && ok) r = (long long)m.len;
    FLAC__stream_encoder_delete(e);
    return r;
}
API long long flacref_encode(const int *pcm, long long samples, int channels, int bits, int rate, const int *o, const char *apod, unsigned char *out, long long cap)
{
    return encode(pcm, samples, channels, bits, rate, o, apod, out, cap, NULL, 0);
}

/* A file with one of each metadata block, for CodecsTestBase.FlacEncoderOptions2Tests' FlacBlocks_AsLibflac (the same contents there). */
API long long flacref_blocks(const int *pcm, long long samples, int channels, int bits, int rate, const int *o, unsigned char *out, long long cap)
{
    FLAC__StreamMetadata *b[7];
    FLAC__StreamMetadata_VorbisComment_Entry t;
    FLAC__StreamMetadata_CueSheet_Track *k;
    unsigned char data[300];
    int i, n = 0;
    long long r;
    for (i = 0; i < 300; i++) data[i] = (unsigned char)(i * 7 + (i >> 8));
    b[n] = FLAC__metadata_object_new(FLAC__METADATA_TYPE_SEEKTABLE);
    FLAC__metadata_object_seektable_template_append_spaced_points_by_samples(b[n], 10000, samples);
    FLAC__metadata_object_seektable_template_append_point(b[n], 12345);
    FLAC__metadata_object_seektable_template_sort(b[n], 1);
    FLAC__metadata_object_seektable_template_append_placeholders(b[n++], 3);
    b[n] = FLAC__metadata_object_new(FLAC__METADATA_TYPE_VORBIS_COMMENT);
    FLAC__metadata_object_vorbiscomment_entry_from_name_value_pair(&t, "TITLE", "Blocks");
    FLAC__metadata_object_vorbiscomment_append_comment(b[n], t, 0);
    FLAC__metadata_object_vorbiscomment_entry_from_name_value_pair(&t, "ARTIST", "Gr\xC3\xBC\xC3\x9F" "e");
    FLAC__metadata_object_vorbiscomment_append_comment(b[n++], t, 0);
    b[n] = FLAC__metadata_object_new(FLAC__METADATA_TYPE_PICTURE);
    b[n]->data.picture.type = FLAC__STREAM_METADATA_PICTURE_TYPE_FRONT_COVER;
    FLAC__metadata_object_picture_set_mime_type(b[n], "image/png", 1);
    FLAC__metadata_object_picture_set_description(b[n], (FLAC__byte*)"Vorn \xE2\x82\xAC", 1);
    b[n]->data.picture.width = 640; b[n]->data.picture.height = 480; b[n]->data.picture.depth = 8; b[n]->data.picture.colors = 200;
    FLAC__metadata_object_picture_set_data(b[n++], data, 300, 1);
    b[n] = FLAC__metadata_object_new(FLAC__METADATA_TYPE_PICTURE);
    b[n]->data.picture.type = FLAC__STREAM_METADATA_PICTURE_TYPE_ILLUSTRATION;
    FLAC__metadata_object_picture_set_mime_type(b[n], "-->", 1);
    FLAC__metadata_object_picture_set_data(b[n++], (FLAC__byte*)"cover.jpg", 9, 1);
    b[n] = FLAC__metadata_object_new(FLAC__METADATA_TYPE_CUESHEET);
    strcpy(b[n]->data.cue_sheet.media_catalog_number, "1234567890123");
    b[n]->data.cue_sheet.lead_in = 88200;
    b[n]->data.cue_sheet.is_cd = 1;
    FLAC__metadata_object_cuesheet_resize_tracks(b[n], 3);
    k = b[n]->data.cue_sheet.tracks;
    k[0].offset = 0; k[0].number = 1; strcpy(k[0].isrc, "DEA123456789");
    FLAC__metadata_object_cuesheet_track_resize_indices(b[n], 0, 1);
    k[0].indices[0].offset = 0; k[0].indices[0].number = 1;
    k[1].offset = 588 * 20; k[1].number = 2; k[1].type = 1; k[1].pre_emphasis = 1;
    FLAC__metadata_object_cuesheet_track_resize_indices(b[n], 1, 2);
    k[1].indices[0].offset = 0; k[1].indices[0].number = 0; k[1].indices[1].offset = 588 * 3; k[1].indices[1].number = 1;
    k[2].offset = 588 * 50; k[2].number = 170;
    n++;
    b[n] = FLAC__metadata_object_new(FLAC__METADATA_TYPE_APPLICATION);
    memcpy(b[n]->data.application.id, "riff", 4);
    FLAC__metadata_object_application_set_data(b[n++], data, 77, 1);
    b[n] = FLAC__metadata_object_new(FLAC__METADATA_TYPE_PADDING);
    b[n++]->length = 100;
    r = encode(pcm, samples, channels, bits, rate, o, NULL, out, cap, b, n);
    for (i = 0; i < n; i++) FLAC__metadata_object_delete(b[i]);
    return r;
}

typedef struct { const unsigned char *d; size_t len, pos; int *out; long long cap, n; int *info; int one; } Dec;
static FLAC__StreamDecoderReadStatus rd(const FLAC__StreamDecoder *d, FLAC__byte b[], size_t *n, void *u)
{
    Dec *m = u;
    size_t k = m->len - m->pos;
    if (k > *n) k = *n;
    *n = k;
    if (!k) return FLAC__STREAM_DECODER_READ_STATUS_END_OF_STREAM;
    memcpy(b, m->d + m->pos, k);
    m->pos += k;
    return FLAC__STREAM_DECODER_READ_STATUS_CONTINUE;
}
static FLAC__StreamDecoderSeekStatus ds(const FLAC__StreamDecoder *d, FLAC__uint64 o, void *u) { ((Dec*)u)->pos = (size_t)o; return FLAC__STREAM_DECODER_SEEK_STATUS_OK; }
static FLAC__StreamDecoderTellStatus dt(const FLAC__StreamDecoder *d, FLAC__uint64 *o, void *u) { *o = ((Dec*)u)->pos; return FLAC__STREAM_DECODER_TELL_STATUS_OK; }
static FLAC__StreamDecoderLengthStatus dl(const FLAC__StreamDecoder *d, FLAC__uint64 *o, void *u) { *o = ((Dec*)u)->len; return FLAC__STREAM_DECODER_LENGTH_STATUS_OK; }
static FLAC__bool de(const FLAC__StreamDecoder *d, void *u) { return ((Dec*)u)->pos >= ((Dec*)u)->len; }
static FLAC__StreamDecoderWriteStatus dw(const FLAC__StreamDecoder *d, const FLAC__Frame *f, const FLAC__int32 *const b[], void *u)
{
    Dec *m = u;
    unsigned i, c;
    m->info[2] = f->header.bits_per_sample; m->info[3] = f->header.sample_rate; m->info[4] = f->header.channels;
    for (i = 0; i < f->header.blocksize; i++)
        for (c = 0; c < f->header.channels; c++) { if (m->n < m->cap) m->out[m->n] = b[c][i]; m->n++; }
    return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
}
/* counts what libFLAC's rules for the blocks refuse (info[5]) and notes the types seen (info[6]) */
static void md(const FLAC__StreamDecoder *d, const FLAC__StreamMetadata *b, void *u)
{
    Dec *m = u;
    const char *why = NULL;
    m->info[6] |= 1 << b->type;
    if (b->type == FLAC__METADATA_TYPE_SEEKTABLE && !FLAC__format_seektable_is_legal(&b->data.seek_table)) m->info[5]++;
    if (b->type == FLAC__METADATA_TYPE_CUESHEET && !FLAC__format_cuesheet_is_legal(&b->data.cue_sheet, b->data.cue_sheet.is_cd, &why)) m->info[5]++;
    if (b->type == FLAC__METADATA_TYPE_PICTURE && !FLAC__format_picture_is_legal(&b->data.picture, &why)) m->info[5]++;
}
static void er(const FLAC__StreamDecoder *d, FLAC__StreamDecoderErrorStatus s, void *u) { ((Dec*)u)->info[0]++; }

/* seek < 0: the whole stream; else from that sample to the end of its frame.
   info: errors, MD5 right, bits, rate, channels, illegal blocks, types of blocks (a bit each). Returns the count of values. */
API long long flacref_decode(const unsigned char *in, long long len, long long seek, int *out, long long cap, int *info)
{
    Dec m = { in, (size_t)len, 0, out, cap, 0, info, 0 };
    int ok;
    FLAC__StreamDecoder *d = FLAC__stream_decoder_new();
    memset(info, 0, 7 * sizeof(int));
    FLAC__stream_decoder_set_md5_checking(d, seek < 0);
    FLAC__stream_decoder_set_metadata_respond_all(d);
    if (FLAC__stream_decoder_init_stream(d, rd, ds, dt, dl, de, dw, md, er, &m) != FLAC__STREAM_DECODER_INIT_STATUS_OK) return -1;
    if (seek < 0) ok = FLAC__stream_decoder_process_until_end_of_stream(d);
    else ok = FLAC__stream_decoder_process_until_end_of_metadata(d) && FLAC__stream_decoder_seek_absolute(d, seek);
    info[0] += !ok;
    info[1] = FLAC__stream_decoder_finish(d);
    FLAC__stream_decoder_delete(d);
    return m.n;
}

/* libFLAC opens files through this; the driver works in memory only */
FILE *fopen_utf8(const char *name, const char *mode) { return fopen(name, mode); }
