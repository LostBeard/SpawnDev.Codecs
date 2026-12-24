/* LZ4 1.10.0 (BSD 2-Clause) with every setting of its frame and block compressors, for scripts/compression/lz4_reference.py. */
#define LZ4F_STATIC_LINKING_ONLY
#define LZ4_STATIC_LINKING_ONLY
#define LZ4_HC_STATIC_LINKING_ONLY
#include <stdlib.h>
#include <string.h>
#include "lz4.h"
#include "lz4hc.h"
#include "lz4frame.h"

#define API __declspec(dllexport)

typedef struct { int level, blockSizeId, linked, blockChecksum, contentChecksum, contentSize, favorDecSpeed; unsigned dictId; } Settings;

API const char* lz4ref_version(void) { return LZ4_versionString(); }

/* One frame in one call; the dictionary may be missing. Returns the size, or -1. */
API long long lz4ref_frame(const char* src, long long size, const Settings* s, const char* dict, long long dictSize, char* out, long long capacity)
{
    LZ4F_preferences_t p;
    LZ4F_cctx* cctx = NULL;
    LZ4F_CDict* cdict = NULL;
    size_t n;
    memset(&p, 0, sizeof(p));
    p.compressionLevel = s->level;
    p.favorDecSpeed = (unsigned)s->favorDecSpeed;
    p.frameInfo.blockSizeID = (LZ4F_blockSizeID_t)s->blockSizeId;
    p.frameInfo.blockMode = s->linked ? LZ4F_blockLinked : LZ4F_blockIndependent;
    p.frameInfo.blockChecksumFlag = s->blockChecksum ? LZ4F_blockChecksumEnabled : LZ4F_noBlockChecksum;
    p.frameInfo.contentChecksumFlag = s->contentChecksum ? LZ4F_contentChecksumEnabled : LZ4F_noContentChecksum;
    p.frameInfo.contentSize = s->contentSize ? (unsigned long long)size : 0;
    p.frameInfo.dictID = s->dictId;
    if (dictSize > 0) cdict = LZ4F_createCDict(dict, (size_t)dictSize);
    if (LZ4F_isError(LZ4F_createCompressionContext(&cctx, LZ4F_VERSION))) return -1;
    n = LZ4F_compressFrame_usingCDict(cctx, out, (size_t)capacity, src, (size_t)size, cdict, &p);
    LZ4F_freeCompressionContext(cctx);
    if (cdict) LZ4F_freeCDict(cdict);
    return LZ4F_isError(n) ? -1 : (long long)n;
}

API long long lz4ref_frame_bound(long long size, int blockSizeId)
{
    LZ4F_preferences_t p;
    memset(&p, 0, sizeof(p));
    p.frameInfo.blockSizeID = (LZ4F_blockSizeID_t)blockSizeId;
    p.frameInfo.blockChecksumFlag = LZ4F_blockChecksumEnabled;
    p.frameInfo.contentChecksumFlag = LZ4F_contentChecksumEnabled;
    return (long long)LZ4F_compressFrameBound((size_t)size, &p);
}

/* One block without a frame. level < 2: the fast compressor, with acceleration -level + 1 below 0. */
API int lz4ref_block(const char* src, int size, int level, int favorDecSpeed, char* out, int capacity)
{
    if (level < 2) return LZ4_compress_fast(src, out, size, capacity, level < 0 ? -level + 1 : 1);
    {
        LZ4_streamHC_t* st = LZ4_createStreamHC();
        int n;
        LZ4_resetStreamHC_fast(st, level);
        LZ4_favorDecompressionSpeed(st, favorDecSpeed);
        n = LZ4_compress_HC_continue(st, src, out, size, capacity);
        LZ4_freeStreamHC(st);
        return n;
    }
}

/* The same with a dictionary, prepared as for a frame: LZ4_loadDictSlow, or LZ4_loadDictHC at the same level. */
API int lz4ref_block_dict(const char* src, int size, int level, int favorDecSpeed, const char* dict, int dictSize, char* out, int capacity)
{
    int n;
    if (level < 2)
    {
        LZ4_stream_t* st = LZ4_createStream();
        LZ4_loadDictSlow(st, dict, dictSize);
        n = LZ4_compress_fast_continue(st, src, out, size, capacity, level < 0 ? -level + 1 : 1);
        LZ4_freeStream(st);
    }
    else
    {
        LZ4_streamHC_t* st = LZ4_createStreamHC();
        LZ4_resetStreamHC_fast(st, level);
        LZ4_favorDecompressionSpeed(st, favorDecSpeed);
        LZ4_loadDictHC(st, dict, dictSize);
        LZ4_favorDecompressionSpeed(st, favorDecSpeed);
        n = LZ4_compress_HC_continue(st, src, out, size, capacity);
        LZ4_freeStreamHC(st);
    }
    return n;
}

/* Returns the size of the data, or something below 0. */
API int lz4ref_unblock(const char* src, int size, const char* dict, int dictSize, char* out, int capacity)
{
    return LZ4_decompress_safe_usingDict(src, out, size, capacity, dict, dictSize);
}

API int lz4ref_block_bound(int size) { return LZ4_compressBound(size); }

/* Returns the size of the data, or -1. */
API long long lz4ref_unframe(const char* src, long long size, const char* dict, long long dictSize, char* out, long long capacity)
{
    LZ4F_dctx* d = NULL;
    size_t in = 0, done = 0, r = 1;
    if (LZ4F_isError(LZ4F_createDecompressionContext(&d, LZ4F_VERSION))) return -1;
    while (in < (size_t)size && r != 0)
    {
        size_t a = (size_t)size - in, b = (size_t)capacity - done;
        r = LZ4F_decompress_usingDict(d, out + done, &b, src + in, &a, dict, (size_t)dictSize, NULL);
        if (LZ4F_isError(r)) { LZ4F_freeDecompressionContext(d); return -1; }
        in += a;
        done += b;
        if (a == 0 && b == 0) break;
    }
    LZ4F_freeDecompressionContext(d);
    return r == 0 ? (long long)done : -1;
}
