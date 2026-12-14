"""libaom_headers.tsv.gz: av1hdr_dump's line for every decoded frame of every IVF vector in TestData/Av1Conformance
(file name, tab, line), the frame-header oracle of CodecsTestBase.Av1DecoderVectorTests.
Usage: py -3 make_headers_tsv.py <av1hdr_dump.exe> <TestData/Av1Conformance dir>
"""
import glob, gzip, os, subprocess, sys
exe, d = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(d, '*.ivf'))):
    out = subprocess.run([exe, f], capture_output=True, text=True, check=True).stdout
    rows += [os.path.basename(f) + '\t' + l for l in out.splitlines() if l.strip()]
with gzip.open(os.path.join(d, 'libaom_headers.tsv.gz'), 'wt', newline='\n') as g:
    g.write('\n'.join(rows) + '\n')
print(len(rows), 'frames')
