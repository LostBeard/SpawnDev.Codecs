/* Decodes an Ogg Vorbis file with libvorbis and writes its samples as interleaved 32-bit floats.
   Built by make_vorbis_floor0_fixtures.py from the sources of libvorbis 1.3.7 and libogg 1.3.5.
   usage: vdec in.ogg out.f32 */
#include <stdio.h>
#include <vorbis/codec.h>

int main(int argc, char **argv)
{
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
    ogg_sync_state oy; ogg_stream_state os; ogg_page og; ogg_packet op;
    vorbis_info vi; vorbis_comment vc; vorbis_dsp_state vd; vorbis_block vb;
    int packets = 0, open = 0;
    if (!in || !out) return 2;
    ogg_sync_init(&oy); vorbis_info_init(&vi); vorbis_comment_init(&vc);
    for (;;) {
        char *b = ogg_sync_buffer(&oy, 65536);
        int n = (int)fread(b, 1, 65536, in);
        ogg_sync_wrote(&oy, n);
        while (ogg_sync_pageout(&oy, &og) == 1) {
            if (!open) { ogg_stream_init(&os, ogg_page_serialno(&og)); open = 1; }
            ogg_stream_pagein(&os, &og);
            while (ogg_stream_packetout(&os, &op) == 1) {
                if (packets < 3) {
                    int e = vorbis_synthesis_headerin(&vi, &vc, &op);
                    if (e) { fprintf(stderr, "header %d refused: %d\n", packets, e); return 3; }
                    if (++packets == 3) {
                        if (vorbis_synthesis_init(&vd, &vi)) { fprintf(stderr, "setup refused\n"); return 4; }
                        vorbis_block_init(&vd, &vb);
                    }
                } else {
                    float **pcm; int s;
                    if (vorbis_synthesis(&vb, &op) == 0) vorbis_synthesis_blockin(&vd, &vb);
                    while ((s = vorbis_synthesis_pcmout(&vd, &pcm)) > 0) {
                        int i, c;
                        for (i = 0; i < s; i++) for (c = 0; c < vi.channels; c++) fwrite(&pcm[c][i], 4, 1, out);
                        vorbis_synthesis_read(&vd, s);
                    }
                }
            }
        }
        if (n == 0) break;
    }
    fclose(out);
    printf("%d %ld\n", vi.channels, vi.rate);
    return packets < 3 ? 5 : 0;
}
