/* SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
 *
 * A thin door to libavif's gain map code (avifRGBImageApplyGainMap), for make_avif_gainmap_fixtures.py. Buffers are RGBA with 16 bits a sample.
 * It needs neither an AV1 codec nor libyuv's colour path. With libavif 1.4.2's sources in %S%, from a Visual Studio command prompt:
 *   cl /c /O2 /MT /I %S%\third_party\libyuv\include /Foobjyuv\ %S%\third_party\libyuv\source\*.c
 *   cl /LD /O2 /fp:precise /MT /I %S%\include /I %S%\third_party\libyuv\include /Foobj\ /Feavif_gainmap_ref.dll avif_gainmap_ref.c <%S%\src\*.c without codec_*.c> objyuv\*.obj
 */
#include "avif/avif.h"
#include <string.h>
#include <stdlib.h>
#define API __declspec(dllexport)
/* n: 5 x 3 numerators (min, max, gamma, base offset, alternate offset), d: their denominators, h: base and alternate headroom (numerator, denominator) */
API int ref_apply(const uint16_t* base, int w, int h, int basePrimaries, int baseTransfer, const uint16_t* map, int mw, int mh, const int32_t* n, const uint32_t* d, const uint32_t* head,
                  int useBase, int altPrimaries, float headroom, int outPrimaries, int outTransfer, uint16_t* out, char* why, int whyLength)
{
    avifDiagnostics diag; avifResult r; avifRGBImage b, o; int c, i;
    avifGainMap* g = avifGainMapCreate();
    memset(&b, 0, sizeof b); memset(&o, 0, sizeof o); memset(&diag, 0, sizeof diag);
    for (c = 0; c < 3; c++) {
        g->gainMapMin[c].n = n[c]; g->gainMapMin[c].d = d[c]; g->gainMapMax[c].n = n[3 + c]; g->gainMapMax[c].d = d[3 + c];
        g->gainMapGamma[c].n = (uint32_t)n[6 + c]; g->gainMapGamma[c].d = d[6 + c];
        g->baseOffset[c].n = n[9 + c]; g->baseOffset[c].d = d[9 + c]; g->alternateOffset[c].n = n[12 + c]; g->alternateOffset[c].d = d[12 + c];
    }
    g->baseHdrHeadroom.n = head[0]; g->baseHdrHeadroom.d = head[1]; g->alternateHdrHeadroom.n = head[2]; g->alternateHdrHeadroom.d = head[3];
    g->useBaseColorSpace = useBase; g->altColorPrimaries = (avifColorPrimaries)altPrimaries;
    /* the map as planes G, B, R of 16 bits: what the RGB values are, comes out again */
    g->image = avifImageCreate(mw, mh, 16, AVIF_PIXEL_FORMAT_YUV444);
    g->image->matrixCoefficients = AVIF_MATRIX_COEFFICIENTS_IDENTITY; g->image->yuvRange = AVIF_RANGE_FULL;
    r = avifImageAllocatePlanes(g->image, AVIF_PLANES_YUV);
    if (r == AVIF_RESULT_OK) {
        for (i = 0; i < mw * mh; i++) {
            int y = i / mw, x = i % mw;
            ((uint16_t*)(g->image->yuvPlanes[0] + (size_t)y * g->image->yuvRowBytes[0]))[x] = map[4 * i + 1];
            ((uint16_t*)(g->image->yuvPlanes[1] + (size_t)y * g->image->yuvRowBytes[1]))[x] = map[4 * i + 2];
            ((uint16_t*)(g->image->yuvPlanes[2] + (size_t)y * g->image->yuvRowBytes[2]))[x] = map[4 * i];
        }
        b.width = w; b.height = h; b.depth = 16; b.format = AVIF_RGB_FORMAT_RGBA; b.maxThreads = 1; b.pixels = (uint8_t*)base; b.rowBytes = (uint32_t)w * 8;
        o.depth = 16; o.format = AVIF_RGB_FORMAT_RGBA; o.maxThreads = 1;
        r = avifRGBImageApplyGainMap(&b, (avifColorPrimaries)basePrimaries, (avifTransferCharacteristics)baseTransfer, g, headroom, (avifColorPrimaries)outPrimaries,
                                     (avifTransferCharacteristics)outTransfer, &o, NULL, &diag);
        if (r == AVIF_RESULT_OK) for (i = 0; i < h; i++) memcpy(out + (size_t)i * w * 4, o.pixels + (size_t)i * o.rowBytes, (size_t)w * 8);
        avifRGBImageFreePixels(&o);
    }
    if (why && whyLength > 0) { strncpy_s(why, whyLength, diag.error[0] ? diag.error : avifResultToString(r), _TRUNCATE); }
    avifGainMapDestroy(g);
    return (int)r;
}
/* a transfer curve alone: to linear (way 0) or back (way 1), SDR white = 1 */
typedef float (*curve)(float);
curve avifTransferCharacteristicsGetGammaToLinearFunction(avifTransferCharacteristics); curve avifTransferCharacteristicsGetLinearToGammaFunction(avifTransferCharacteristics);
API void ref_curve(int transfer, int way, const float* in, float* out, int n)
{
    curve f = way ? avifTransferCharacteristicsGetLinearToGammaFunction((avifTransferCharacteristics)transfer) : avifTransferCharacteristicsGetGammaToLinearFunction((avifTransferCharacteristics)transfer);
    for (int i = 0; i < n; i++) out[i] = f(in[i]);
}
