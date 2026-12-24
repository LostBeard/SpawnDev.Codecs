# NOTICE

SpawnDev.Codecs is licensed under the MIT License (see `LICENSE.txt`).

This project incorporates, consults, or is structurally inspired by the following open-source works. Their licenses and copyright notices are reproduced below and acknowledged here.

---

## Opus reference implementation - libopus

**Copyright:** © 2001-2011 Xiph.Org, Skype Limited, Octasic, Jean-Marc Valin, Timothy B. Terriberry, CSIRO, Gregory Maxwell, Mark Borgerding, Erik de Castro Lopo
**License:** BSD 3-Clause (Xiph.Org license)
**Source:** https://github.com/xiph/opus

When SpawnDev.Codecs consults or ports structure from libopus (e.g. the SILK layer, range coder, or CELT reference algorithms), this notice and the upstream license apply to the ported portions.

```
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

- Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

- Neither the name of Internet Society, IETF or IETF Trust, nor the
names of specific contributors, may be used to endorse or promote
products derived from this software without specific prior written
permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## Concentus - pure-C# libopus port (runtime dependency for the CELT path)

**Copyright:** © 2016 Logan Stromberg (and libopus original copyright holders)
**License:** BSD 3-Clause (inherited from libopus)
**Source:** https://github.com/lostromb/concentus

Concentus is a BSD-3-Clause pure-C# port of libopus 1.1.2.

**Status:** Concentus is a dependency of `SpawnDev.Codecs.References` only (`<PackageReference Include="Concentus" Version="2.2.2" />`),
not of the `SpawnDev.Codecs` package. The CPU Opus reference decoder and encoder in `SpawnDev.Codecs.References/Audio/Opus` use it
(CELT decode; Opus encode with SILK / CELT / hybrid mode selection, rate control and packet framing). They are the
oracle that the GPU classes `OpusDecoderGpu` and `OpusEncoderGpu` are checked against. BSD-3 terms apply to consumers of
`SpawnDev.Codecs.References`.

```
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
- Neither the name of Internet Society, IETF or IETF Trust, nor the names of
  specific contributors, may be used to endorse or promote products derived
  from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

---

## RFC 6716 (Opus codec specification)

**Authors:** Jean-Marc Valin (Mozilla), Koen Vos (Skype), Timothy B. Terriberry (Mozilla)
**Publisher:** IETF (Internet Engineering Task Force)
**URL:** https://datatracker.ietf.org/doc/rfc6716/

SpawnDev.Codecs.Opus is an independent implementation of the Opus codec as defined by RFC 6716 and its updates (RFC 8251).

---

## RFC 6386 (VP8 codec specification)

**Authors:** Jim Bankoski, Paul Wilkins, Yaowu Xu
**Publisher:** IETF
**URL:** https://datatracker.ietf.org/doc/rfc6386/

---

## libvpx - reference VP8/VP9 implementation (VP9 decoder port)

**Source:** https://github.com/webmproject/libvpx, tag v1.17.0
**License:** BSD 3-Clause, plus Google's Additional IP Rights Grant (Patents). Verbatim copies ship with this package:
`ThirdPartyLicenses/libvpx-LICENSE.txt` and `ThirdPartyLicenses/libvpx-PATENTS.txt`.

**Ported into SpawnDev.Codecs** (C# / ILGPU kernels; each file's header names the libvpx files it follows):
`Video/Vp9/Decoder/` Vp9HeaderReader, Vp9FrameContextsGpu, Vp9ParseContexts, Vp9ParseKernels (+ .Inter, .Tiles),
Vp9AdaptKernels, Vp9ReconKernels, Vp9InverseTransforms, Vp9IntraPredict, Vp9InterPredict, Vp9LoopFilter,
Vp9LoopFilterKernels, Vp9Packets, Vp9DecoderTables (constant tables generated from libvpx). From vp9/decoder,
vp9/common, vpx_dsp and vpx_dsp/prob.

libvpx's copyright notice and licence, as required by its clause 1 and 2:

```
Copyright (c) 2010, The WebM Project authors. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in
    the documentation and/or other materials provided with the
    distribution.

  * Neither the name of Google, nor the WebM Project, nor the names
    of its contributors may be used to endorse or promote products
    derived from this software without specific prior written
    permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

Test data: libvpx's VP9 conformance vectors (WebM Project test data) in
`SpawnDev.Codecs.Demo.Shared/TestData/Vp9Conformance*` are test fixtures only, not part of the package.

Test data: Big Buck Bunny, (c) copyright 2008, Blender Foundation / www.bigbuckbunny.org, Creative Commons Attribution 3.0
(https://creativecommons.org/licenses/by/3.0/): `Big_Buck_Bunny_180_10s.webm`, the `bbb_*` files made from it, and the four seconds of its
music in `OpusEncSpeech/music48.s16` (all in `SpawnDev.Codecs.Demo.Shared/TestData`; cut and converted, not part of the package).

---

## zlib - DEFLATE compression library

**Copyright:** (C) 1995-2024 Jean-loup Gailly and Mark Adler
**License:** zlib License
**Source:** https://zlib.net (version 1.3.1)

Ported portions, altered (this is not the original software): `SpawnDev.Codecs/Compression/Deflate/*` (deflate.c, trees.c: the choice of matches and the codes
of the compressor, rearranged for many threads) and `SpawnDev.Codecs/Compression/InflateGpu.cs` (contrib/puff/puff.c, Copyright (C) 2002-2013 Mark Adler, under
the same terms).

```
  Copyright (C) 1995-2024 Jean-loup Gailly and Mark Adler

  This software is provided 'as-is', without any express or implied
  warranty.  In no event will the authors be held liable for any damages
  arising from the use of this software.

  Permission is granted to anyone to use this software for any purpose,
  including commercial applications, and to alter it and redistribute it
  freely, subject to the following restrictions:

  1. The origin of this software must not be misrepresented; you must not
     claim that you wrote the original software. If you use this software
     in a product, an acknowledgment in the product documentation would be
     appreciated but is not required.
  2. Altered source versions must be plainly marked as such, and must not be
     misrepresented as being the original software.
  3. This notice may not be removed or altered from any source distribution.

  Jean-loup Gailly        Mark Adler
  jloup@gzip.org          madler@alumni.caltech.edu
```

---

## LZ4 - compression library (lib/)

**Copyright:** (c) 2011-2020, Yann Collet
**License:** BSD 2-Clause
**Source:** https://github.com/lz4/lz4 (version 1.10.0, the files in `lib/`)

Ported portions, rearranged for many threads: `SpawnDev.Codecs/Compression/Lz4/*` (lz4.c, lz4hc.c, lz4frame.c: which matches the compressor takes at each level, and
when a block is stored as it is). Nothing of LZ4's command line programs (GPL) was read or used.

```
LZ4 Library
Copyright (c) 2011-2020, Yann Collet
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## libwebp - WebP reference implementation

**Copyright:** © 2010, Google Inc.
**License:** BSD 3-Clause
**Source:** https://github.com/webmproject/libwebp (version 1.6.0)

Ported portions: `SpawnDev.Codecs.References/Images/WebP/Lossy/*` (the lossy VP8 encoder: webp_enc.c, analysis_enc.c,
quant_enc.c, iterator_enc.c, cost_enc.c, frame_enc.c, token_enc.c, tree_enc.c, filter_enc.c, syntax_enc.c, dsp/enc.c,
dsp/cost.c, utils/bit_writer_utils.c, and the constant tables extracted by `scripts/images/gen_vp8enc_tables.py`),
`SpawnDev.Codecs/Images/Yuv/WebPRgbaToYuvGpu.cs` (picture_csp_enc.c import, picture_tools_enc.c cleanup) and
`SpawnDev.Codecs/Images/Yuv/WebPYuvToRgbaGpu.cs` (upsampling.c, yuv.h). The WebP decoders follow the WebP specification and are
checked against libwebp's output.

```
Copyright (c) 2010, Google Inc. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in
    the documentation and/or other materials provided with the
    distribution.

  * Neither the name of Google nor the names of its contributors may
    be used to endorse or promote products derived from this software
    without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## libaom - reference AV1 implementation

**Copyright:** © 2016-present, Alliance for Open Media
**License:** BSD 2-Clause, with the Alliance for Open Media Patent License 1.0
**Source:** https://aomedia.googlesource.com/aom/ (v3.15.3)

`Video/Av1/Decoder` (`Av1DecoderGpu` and its kernels) ports libaom's AV1 decoding process to ILGPU kernels: the entropy
decoder and every mode-info, motion-vector and coefficient read (decodemv.c, decodetxb.c, mvref_common.c,
pred_common.c), the inverse transforms, intra and inter prediction (reconintra.c, reconinter.c, convolve.c,
warped_motion.c), the loop filter, CDEF, loop restoration, superres and film grain. Its constant tables are not typed by
hand: `scripts/video/libaom_ref` dumps them from libaom's sources and objects (`Av1Tables.g.cs` / `Av1Tables.bin.gz`,
`Av1ContextLayout.g.cs`, `Av1Itx1d.g.cs`). libaom's aomdec and a patched libaom build (stage hooks, symbol trace) are
the test oracles. AV1 is royalty-free under the Alliance for Open Media Patent License 1.0.

```
Copyright (c) 2016, Alliance for Open Media. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

```
Alliance for Open Media Patent License 1.0

1. License Terms.

1.1. Patent License. Subject to the terms and conditions of this License, each
     Licensor, on behalf of itself and successors in interest and assigns,
     grants Licensee a non-sublicensable, perpetual, worldwide, non-exclusive,
     no-charge, royalty-free, irrevocable (except as expressly stated in this
     License) patent license to its Necessary Claims to make, use, sell, offer
     for sale, import or distribute any Implementation.

1.2. Conditions.

1.2.1. Availability. As a condition to the grant of rights to Licensee to make,
       sell, offer for sale, import or distribute an Implementation under
       Section 1.1, Licensee must make its Necessary Claims available under
       this License, and must reproduce this License with any Implementation
       as follows:

       a. For distribution in source code, by including this License in the
          root directory of the source code with its Implementation.

       b. For distribution in any other form (including binary, object form,
          and/or hardware description code (e.g., HDL, RTL, Gate Level Netlist,
          GDSII, etc.)), by including this License in the documentation, legal
          notices, and/or other written materials provided with the
          Implementation.

1.2.2. Additional Conditions. This license is directly from Licensor to
       Licensee.  Licensee acknowledges as a condition of benefiting from it
       that no rights from Licensor are received from suppliers, distributors,
       or otherwise in connection with this License.

1.3. Defensive Termination. If any Licensee, its Affiliates, or its agents
     initiates patent litigation or files, maintains, or voluntarily
     participates in a lawsuit against another entity or any person asserting
     that any Implementation infringes Necessary Claims, any patent licenses
     granted under this License directly to the Licensee are immediately
     terminated as of the date of the initiation of action unless 1) that suit
     was in response to a corresponding suit regarding an Implementation first
     brought against an initiating entity, or 2) that suit was brought to
     enforce the terms of this License (including intervention in a third-party
     action by a Licensee).

1.4. Disclaimers. The Reference Implementation and Specification are provided
     "AS IS" and without warranty. The entire risk as to implementing or
     otherwise using the Reference Implementation or Specification is assumed
     by the implementer and user. Licensor expressly disclaims any warranties
     (express, implied, or otherwise), including implied warranties of
     merchantability, non-infringement, fitness for a particular purpose, or
     title, related to the material. IN NO EVENT WILL LICENSOR BE LIABLE TO
     ANY OTHER PARTY FOR LOST PROFITS OR ANY FORM OF INDIRECT, SPECIAL,
     INCIDENTAL, OR CONSEQUENTIAL DAMAGES OF ANY CHARACTER FROM ANY CAUSES OF
     ACTION OF ANY KIND WITH RESPECT TO THIS LICENSE, WHETHER BASED ON BREACH
     OF CONTRACT, TORT (INCLUDING NEGLIGENCE), OR OTHERWISE, AND WHETHER OR
     NOT THE OTHER PARTY HAS BEEN ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

2. Definitions.

2.1. Affiliate.  "Affiliate" means an entity that directly or indirectly
     Controls, is Controlled by, or is under common Control of that party.

2.2. Control. "Control" means direct or indirect control of more than 50% of
     the voting power to elect directors of that corporation, or for any other
     entity, the power to direct management of such entity.

2.3. Decoder.  "Decoder" means any decoder that conforms fully with all
     non-optional portions of the Specification.

2.4. Encoder.  "Encoder" means any encoder that produces a bitstream that can
     be decoded by a Decoder only to the extent it produces such a bitstream.

2.5. Final Deliverable.  "Final Deliverable" means the final version of a
     deliverable approved by the Alliance for Open Media as a Final
     Deliverable.

2.6. Implementation.  "Implementation" means any implementation, including the
     Reference Implementation, that is an Encoder and/or a Decoder. An
     Implementation also includes components of an Implementation only to the
     extent they are used as part of an Implementation.

2.7. License. "License" means this license.

2.8. Licensee. "Licensee" means any person or entity who exercises patent
     rights granted under this License.

2.9. Licensor.  "Licensor" means (i) any Licensee that makes, sells, offers
     for sale, imports or distributes any Implementation, or (ii) a person
     or entity that has a licensing obligation to the Implementation as a
     result of its membership and/or participation in the Alliance for Open
     Media working group that developed the Specification.

2.10. Necessary Claims.  "Necessary Claims" means all claims of patents or
      patent applications, (a) that currently or at any time in the future,
      are owned or controlled by the Licensor, and (b) (i) would be an
      Essential Claim as defined by the W3C Policy as of February 5, 2004
      (https://www.w3.org/Consortium/Patent-Policy-20040205/#def-essential)
      as if the Specification was a W3C Recommendation; or (ii) are infringed
      by the Reference Implementation.

2.11. Reference Implementation. "Reference Implementation" means an Encoder
      and/or Decoder released by the Alliance for Open Media as a Final
      Deliverable.

2.12. Specification. "Specification" means the specification designated by
      the Alliance for Open Media as a Final Deliverable for which this
      License was issued.
```

---

## libavif - reference AVIF implementation

**Copyright:** 2019 Joe Drago
**License:** BSD 2-Clause
**Source:** https://github.com/AOMediaCodec/libavif (version 1.4.2)

`Images/Avif/AvifGainMap.cs`, `AvifToneMapper.cs` and `AvifFile.cs` follow its `read.c`, `gainmap.c` and `colr.c`: which gain maps count, what is refused in them, and how they are applied; `AvifGainMapMaker.cs` follows `gainmap.c` in how one is made of two pictures;
`AvifSampleTransform.cs` follows its `sampletransform.c`. Files of its `tests/data` are test files here (`TestData/AvifGainMap`, `TestData/AvifSato`), and its code computes what the tests compare
with (`scripts/images/avif_gainmap_ref.c`, `avif_sato_ref.c`).

```
Copyright 2019 Joe Drago. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## libFLAC / libvorbis - reference FLAC and Vorbis implementations

**Copyright:** © Xiph.Org Foundation
**License:** BSD 3-Clause
**Source:** https://gitlab.xiph.org/xiph/flac - https://gitlab.xiph.org/xiph/vorbis

`Audio/Flac/FlacWindow.cs` has the window shapes of libFLAC 1.5.0 (`window.c`) and the notation of its encoder's option for them.
`Audio/Vorbis/Encoder` is a port of libvorbis 1.3.7's encoder: its setup templates, codebooks and masking curves (copied by `scripts/audio/make_vorbis_encoder_tables.py` into
`VorbisEncoderTables.bin.gz`), the way a setting chooses among them, and its algorithms.

```
Copyright (c) 2002-2020 Xiph.org Foundation

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

- Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

- Neither the name of the Xiph.org Foundation nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## etcpak - BC1 / BC3 / BC4 / BC5 block compression

`Images/Texture` ports etcpak's DXTC block compressors (ProcessDxtc.cpp: the range-and-inset endpoint choice, the
summed-channel projection and its division tables, copied by `scripts/texture/extract_etcpak_tables.py` into
`EtcpakDxtcTables.g.cs`) so that our encoder writes the blocks etcpak writes. Source: https://github.com/wolfpld/etcpak
(the version the Python package etcpak 0.9.15 builds).

```
etcpak, an extremely fast ETC compression utility (https://github.com/wolfpld/etcpak)

Copyright (c) 2013-2026, Bartosz Taudul <wolf@nereid.pl>
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the <organization> nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL <COPYRIGHT HOLDER> BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## bc7enc - BC7 block compression

`Images/Texture/Bc7EncoderGpu.cs` ports bc7enc's BC7 search (modes 1 and 6 for opaque blocks, 5, 6 and 7 for blocks
with alpha, with all its settings) so that our encoder writes the blocks bc7enc writes. Its least-squares weights,
partition order and partition predictors are copied by `scripts/texture/extract_bc7enc_tables.py` into
`Bc7EncTables.g.cs`. Source: the bc7enc.cpp that etcpak 0.9.15 builds (https://github.com/wolfpld/etcpak, after
https://github.com/richgel999/bc7enc), and for the settings the one of https://github.com/richgel999/bc7enc_rdo. bc7enc is offered under two licenses (MIT or public domain); we take the MIT one:

```
MIT License
Copyright(c) 2020-2021 Richard Geldreich, Jr.
Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files(the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and / or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions :
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## rgbcx (bc7enc_rdo) - BC1 to BC5 quality levels

`Images/Texture/RgbcxKernels.cs` and `RgbcxEncoderGpu.cs` port rgbcx's BC1 and BC4 encoders (levels 0 to 18, version 1.13) so that our encoder
writes the blocks rgbcx writes. Its trained orderings and midpoints are copied by `scripts/texture/extract_rgbcx_tables.py` into
`RgbcxTables.bin`. Source: https://github.com/richgel999/bc7enc_rdo (rgbcx.cpp, rgbcx.h, rgbcx_table4.h). It is offered under two licenses
(MIT or public domain); we take the MIT one:

```
MIT License
Copyright(c) 2020-2021 Richard Geldreich, Jr.
Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files(the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and / or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions :
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ert and rdo_bc_encoder (bc7enc_rdo) - rate-distortion for BCn blocks

`Images/Texture/BcnRateDistortionKernels.cs` and `BcnRateDistortionGpu.cs` are a port of bc7enc_rdo's rate-distortion pass so that our pass writes the blocks it writes. Source:
https://github.com/richgel999/bc7enc_rdo (ert.cpp, ert.h, rdo_bc_encoder.cpp, rdo_bc_encoder.h). It is offered under two licenses (MIT or public domain); we take the MIT one, whose text
is above with rgbcx (Copyright (c) 2020-2021 Richard Geldreich, Jr.).

## bc7e (bc7enc_rdo) - BC7 with all eight modes

`Images/Texture/Bc7AllModesKernels.cs`, `Bc7AllModesEncoderGpu.cs`, `Bc7AllModesEncodeOptions.cs` and parts of `Bc7CellKernels.cs` are a port of bc7e (bc7e.ispc) so that
our encoder writes the blocks bc7e writes. What was changed: it is rewritten in C# as ILGPU kernels, each try of a mode a launch of its own; each float step is rounded as
IEEE 754 says; errors are counted in 32 bits; the settings are named differently.
Source: https://github.com/richgel999/bc7enc_rdo (bc7e.ispc). Copyright (C) 2018-2021 Binomial LLC. Licensed under the Apache License, Version 2.0 (its text is at the end of
this file).

## libdeflate with GDeflate - GDeflate compressor

`Compression/GDeflate/GDeflateMatchKernels.cs`, `GDeflateParseKernels.cs`, `GDeflateBlockKernels.cs` and `GDeflateMeta.cs` are a port of the compressor in NVIDIA's version of
libdeflate, which Microsoft's DirectStorage builds, so that our encoder writes the streams it writes. What was changed: it is rewritten in C# as ILGPU kernels that work on many tiles
and positions at once.
Source: https://github.com/NVIDIA/libdeflate. Copyright 2016 Eric Biggers (MIT); the changes for GDeflate: Copyright (c) 2020, 2021, 2022 NVIDIA CORPORATION & AFFILIATES, licensed
under the Apache License, Version 2.0 (its text is at the end of this file).

```
Copyright 2016 Eric Biggers

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation files
(the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software,
and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## DirectXTex - BC6H tables

`scripts/texture/extract_bc6h_tables.py` copies the mode descriptions of BC6H (the bits of every endpoint in the block, their widths, the
modes' codes) from DirectXTex's BC6HBC7.cpp into `Images/Texture/Bc6hTables.g.cs`; the unquantization in `Bc6hFormat.cs` and the error the
encoder measures follow the same file. The encoder's search is our own. Source: https://github.com/microsoft/DirectXTex (release dec2026).

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE
```

## libjpeg-turbo - JPEG reference implementation

**Copyright:** (C) 1991-2020, Thomas G. Lane, Guido Vollbeding; (C) 2009-2026 D. R. Commander and other libjpeg-turbo contributors
**License:** IJG (Independent JPEG Group) License
**Source:** https://github.com/libjpeg-turbo/libjpeg-turbo

This software is based in part on the work of the Independent JPEG Group.

The JPEG decoder and encoder follow libjpeg-turbo's arithmetic so that pixels and files are the same: the integer transforms, the
upsampling filters, the colour conversion, the scaling of the quantization tables and the scan scripts. `JpegArithmeticKernels.cs` is
derived from `jdarith.c` and `jaricom.c` (Guido Vollbeding), changed to C# kernels that decode the restart segments side by side
and stop after a bounded number of blocks. `JpegArithmeticEncoderKernels.cs`, `JpegWideEncoderKernels.cs` and `JpegLosslessEncoderKernels.cs` do in kernels what
`jcarith.c`, `jccolor.c`, `jcsample.c`, `jcprepct.c`, `jfdctint.c`, `jcdctmgr.c`, `jclossls.c` and `jclhuff.c` do. The Group's README with its copyright and no-warranty notice is unaltered in
`ThirdPartyLicenses/libjpeg-turbo-README-IJG.txt`.

---

## minimp3 - MP3 decoder (CC0 / public domain)

Source: https://github.com/lieff/minimp3

The MP3 decoder (`SpawnDev.Codecs/Audio/Mp3/Mp3DecoderGpu.cs`, `Mp3DecodeKernels.cs`, and `Mp3DecodeTables.cs`,
minimp3's tables verbatim, generated by `scripts/audio/make_mp3_decoder_tables.py`) is a port of minimp3, and the
encoder's Layer III Huffman code tables and scalefactor band tables
(`SpawnDev.Codecs/Audio/Mp3/Mp3HuffmanTables.cs`, `Mp3Tables.cs`, generated by `scripts/audio/make_mp3_tables.py`) are
recovered from its tables. minimp3's notice: "To the extent possible under law, the author(s) have dedicated all
copyright and related and neighboring rights to this software to the public domain worldwide. This software is
distributed without any warranty." (CC0 1.0, http://creativecommons.org/publicdomain/zero/1.0/)

## PDMP3 - public domain MP3 decoder (Unlicense)

Source: https://github.com/technosaurus/PDMP3

The Layer III synthesis window (`Mp3Tables.WindowQ16`; the analysis window is the same table divided by 32) is taken
from PDMP3's `g_synth_dtbl`. PDMP3: "This is free and unencumbered software released into the public domain."
(www.unlicense.org)

The MP3 encoder is written from ISO/IEC 11172-3 and 13818-3 and public literature; it contains no LAME code (LAME is
licensed under the GNU Library GPL).

## Final notes

All codecs SpawnDev.Codecs implements are **patent-clean** - Opus, VP8, VP9, AV1, FLAC, Vorbis, and MP3 (whose patents
expired in 2017). Patent-encumbered codecs (H.264, H.265, AAC) are out of scope for this library and are delegated to
platform encoders via SpawnDev.MultiMedia.

For license questions or corrections, open an issue at https://github.com/LostBeard/SpawnDev.Codecs/issues.

No FFmpeg or LAME code is included. ffmpeg is used only as a black-box oracle (its output is observed, never its source).
Code that had been ported from FFmpeg 8.1 (LGPL) was removed on 2026-11-08; the Ogg Opus writer and encoder, the WebM
writer and the FLAC encoder were rewritten clean-room from the public specifications, and the MP3 encoder is written from
ISO/IEC 11172-3 and 13818-3.

## Apache License, Version 2.0

For the parts that name it above.

```
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS
```
