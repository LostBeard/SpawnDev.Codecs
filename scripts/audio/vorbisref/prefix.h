/* Forced before every file, so that libvorbis computes as on Linux: Microsoft's math.h has M_PI only on demand (libvorbis would take a float instead), and libvorbis defines rint as
   floor(x + .5) on Windows. qsort is stable, as glibc's is for small arrays. */
#define _USE_MATH_DEFINES
#include <math.h>
#include <stdlib.h>
#include <ogg/ogg.h>
#include "os.h"
#undef rint
void vref_qsort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *));
#define qsort vref_qsort
void _analysis_output(char *base, int i, float *v, int n, int bark, int dB, ogg_int64_t off);
void vref_ints(char *base, int i, int *v, int n);
