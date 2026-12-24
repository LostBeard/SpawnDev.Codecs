/* SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
 *
 * A thin door to libavif's sample transforms (avifImageApplyOperations), for make_avif_sato_fixtures.py. Built like avif_gainmap_ref.c, with -I %S%\src besides.
 */
#include "avif/internal.h"
#include <string.h>
#define API __declspec(dllexport)
/* Three inputs of n samples in one row, with their depths; tokens as in the file, constants beside them */
API int ref_sato(const uint16_t* inputs, const int* depths, int n, const uint8_t* types, const int32_t* constants, int count, int depth, uint16_t* out)
{
    avifImage* in[3]; avifImage* o = avifImageCreate(n, 1, depth, AVIF_PIXEL_FORMAT_YUV400); avifSampleTransformToken t[256]; int k, i; avifResult r = avifImageAllocatePlanes(o, AVIF_PLANES_YUV);
    for (k = 0; k < 3; k++) {
        in[k] = avifImageCreate(n, 1, depths[k], AVIF_PIXEL_FORMAT_YUV400);
        if (r == AVIF_RESULT_OK) r = avifImageAllocatePlanes(in[k], AVIF_PLANES_YUV);
        if (r != AVIF_RESULT_OK) return (int)r;
        for (i = 0; i < n; i++) if (depths[k] > 8) ((uint16_t*)in[k]->yuvPlanes[0])[i] = inputs[k * n + i]; else in[k]->yuvPlanes[0][i] = (uint8_t)inputs[k * n + i];
    }
    memset(t, 0, sizeof t);
    for (i = 0; i < count; i++) {
        if (types[i] >= 1 && types[i] <= 32) { t[i].type = AVIF_SAMPLE_TRANSFORM_INPUT_IMAGE_ITEM_INDEX; t[i].inputImageItemIndex = types[i]; }
        else { t[i].type = (avifSampleTransformTokenType)types[i]; t[i].constant = constants[i]; }
    }
    /* (one row of luma alone: the planes flag for colour would ask for chroma, which YUV400 does not have; its planes are 0 wide) */
    r = avifImageApplyOperations(o, AVIF_SAMPLE_TRANSFORM_BIT_DEPTH_32, (uint32_t)count, t, 3, (const avifImage**)in, AVIF_PLANES_YUV);
    if (r == AVIF_RESULT_OK) for (i = 0; i < n; i++) out[i] = depth > 8 ? ((uint16_t*)o->yuvPlanes[0])[i] : o->yuvPlanes[0][i];
    for (k = 0; k < 3; k++) avifImageDestroy(in[k]);
    avifImageDestroy(o);
    return (int)r;
}
