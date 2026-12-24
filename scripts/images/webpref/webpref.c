// libwebp's lossy encoder with every field of WebPConfig, for make_webp_lossy_option_fixtures.py. Links with libwebp's own Windows build (build.bat).
#include <stdint.h>
#include <string.h>
#include "webp/encode.h"

#define API __declspec(dllexport)

API int webpref_version(void) { return WebPGetEncoderVersion(); }

API int webpref_config_size(void) { return (int)sizeof(WebPConfig); }

API int webpref_config(WebPConfig* config, int preset, float quality) { return WebPConfigPreset(config, (WebPPreset)preset, quality); }

API int webpref_valid(const WebPConfig* config) { return WebPValidateConfig(config); }

typedef struct { uint8_t* data; size_t size, capacity; } Sink;

static int Write(const uint8_t* data, size_t size, const WebPPicture* picture) {
  Sink* const sink = (Sink*)picture->custom_ptr;
  if (sink->size + size > sink->capacity) return 0;
  memcpy(sink->data + sink->size, data, size);
  sink->size += size;
  return 1;
}

static int Encode(WebPPicture* picture, const WebPConfig* config, uint8_t* out, int capacity, WebPAuxStats* stats) {
  Sink sink = { out, 0, (size_t)capacity };
  picture->writer = Write;
  picture->custom_ptr = &sink;
  picture->stats = stats;
  const int ok = WebPEncode(config, picture);
  return ok ? (int)sink.size : -(int)picture->error_code;
}

// The size of the file, or minus the WebPEncodingError.
API int webpref_encode(const uint8_t* rgba, int width, int height, const WebPConfig* config, uint8_t* out, int capacity, WebPAuxStats* stats) {
  WebPPicture picture;
  if (!WebPPictureInit(&picture)) return -1000;
  picture.width = width;
  picture.height = height;
  picture.use_argb = 1;
  int size = -1001;
  if (WebPPictureImportRGBA(&picture, rgba, width * 4)) size = Encode(&picture, config, out, capacity, stats);
  WebPPictureFree(&picture);
  return size;
}

// The same from planes (Y, U, V without gaps).
API int webpref_encode_yuv(const uint8_t* yuv, int width, int height, const WebPConfig* config, uint8_t* out, int capacity, WebPAuxStats* stats) {
  WebPPicture picture;
  if (!WebPPictureInit(&picture)) return -1000;
  const int half = (width + 1) / 2;
  picture.width = width;
  picture.height = height;
  picture.use_argb = 0;
  picture.y = (uint8_t*)yuv;
  picture.u = picture.y + (size_t)width * height;
  picture.v = picture.u + (size_t)half * ((height + 1) / 2);
  picture.y_stride = width;
  picture.uv_stride = half;
  return Encode(&picture, config, out, capacity, stats);
}

// The planes that WebPEncode makes of a picture: how = 0 plain, 1 sharp, 2 with noise of the given strength. The alpha plane too (255 if there is none).
API int webpref_import(const uint8_t* rgba, int width, int height, int how, float dithering, uint8_t* y, uint8_t* u, uint8_t* v, uint8_t* a) {
  WebPPicture picture;
  if (!WebPPictureInit(&picture)) return 0;
  picture.width = width;
  picture.height = height;
  picture.use_argb = 1;
  int ok = WebPPictureImportRGBA(&picture, rgba, width * 4);
  if (ok) ok = how == 1 ? WebPPictureSharpARGBToYUVA(&picture) : WebPPictureARGBToYUVADithered(&picture, WEBP_YUV420, how == 2 ? dithering : 0.f);
  if (ok) {
    const int half = (width + 1) / 2;
    for (int row = 0; row < height; ++row) {
      memcpy(y + (size_t)row * width, picture.y + (size_t)row * picture.y_stride, width);
      if (picture.a != NULL) memcpy(a + (size_t)row * width, picture.a + (size_t)row * picture.a_stride, width);
      else memset(a + (size_t)row * width, 255, width);
    }
    for (int row = 0; row < (height + 1) / 2; ++row) {
      memcpy(u + (size_t)row * half, picture.u + (size_t)row * picture.uv_stride, half);
      memcpy(v + (size_t)row * half, picture.v + (size_t)row * picture.uv_stride, half);
    }
  }
  WebPPictureFree(&picture);
  return ok;
}
