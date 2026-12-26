// One call of zlib's deflate with every setting it has, for the tests' reference files. Built with zlib's own sources (build.bat).
#include <string.h>
#include "zlib.h"

typedef struct {
    int level, windowBits, memLevel, strategy;   // as deflateInit2 takes them: windowBits negative = raw, 16 more = gzip
    int tuned, good, lazy, nice, chain;          // deflateTune when tuned is not 0
    int hasHeader, text, os, hcrc, extraLength;  // deflateSetHeader when hasHeader is not 0 (gzip)
    unsigned int time;
} zlibref_settings;

__declspec(dllexport) const char *zlibref_version(void) { return zlibVersion(); }

// The compressed size, or zlib's error (negative). All the input and room for the whole output are given at once.
__declspec(dllexport) long long zlibref_encode(const unsigned char *src, unsigned int length, const zlibref_settings *s,
    const unsigned char *dictionary, unsigned int dictionaryLength, const char *name, const char *comment, const unsigned char *extra,
    unsigned char *dst, unsigned int capacity)
{
    z_stream z;
    gz_header h;
    int r;
    memset(&z, 0, sizeof z);
    r = deflateInit2(&z, s->level, Z_DEFLATED, s->windowBits, s->memLevel, s->strategy);
    if (r != Z_OK) return r;
    if (s->hasHeader) {
        memset(&h, 0, sizeof h);
        h.text = s->text; h.time = s->time; h.os = s->os; h.hcrc = s->hcrc;
        h.extra = (Bytef *)extra; h.extra_len = (uInt)s->extraLength;
        h.name = (Bytef *)name; h.comment = (Bytef *)comment;
        r = deflateSetHeader(&z, &h);
    }
    if (r == Z_OK && dictionaryLength) r = deflateSetDictionary(&z, dictionary, dictionaryLength);
    if (r == Z_OK && s->tuned) r = deflateTune(&z, s->good, s->lazy, s->nice, s->chain);
    if (r == Z_OK) {
        if (deflateBound(&z, length) > capacity) r = Z_BUF_ERROR;
        else {
            z.next_in = (Bytef *)src; z.avail_in = length;
            z.next_out = dst; z.avail_out = capacity;
            r = deflate(&z, Z_FINISH);
            if (r == Z_STREAM_END) r = Z_OK;
            else if (r == Z_OK) r = Z_BUF_ERROR;
        }
    }
    {
        long long size = (long long)z.total_out;
        deflateEnd(&z);
        return r == Z_OK ? size : r;
    }
}
