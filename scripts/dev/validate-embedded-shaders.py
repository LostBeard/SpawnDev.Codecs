"""Validates every WebGPU shader embedded in SpawnDev.Codecs.dll, without a GPU or a browser.

    py -3.13 scripts/dev/validate-embedded-shaders.py [SpawnDev.Codecs.dll or .nupkg]

Each shader goes through naga's WGSL validator (cargo install naga-cli) and must bind at most 10 storage buffers (what Chrome
allows on Macs). Exits 1 when one fails. Finds what no test on our own GPUs can: the variants only other devices load
(2026-12-16: 6 of the 14 Apple variants were invalid, SpawnDev.ILGPU 5.4.80-local.2).
Default: the Release build in this repo. naga: on PATH, in ~/.cargo/bin, or NAGA=<path>.
"""
import collections, json, os, re, shutil, subprocess, sys, tempfile, zipfile

MAX_STORAGE_BINDINGS = 10
MARKER = b'{"CodegenVersion"'


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, 'SpawnDev.Codecs', 'bin', 'Release', 'net10.0', 'SpawnDev.Codecs.dll')
    naga = os.environ.get('NAGA') or shutil.which('naga') or shutil.which('naga', path=os.path.expanduser('~/.cargo/bin'))
    if not naga:
        sys.exit('naga not found (cargo install naga-cli, or NAGA=<path>)')
    if path.lower().endswith('.nupkg'):
        with zipfile.ZipFile(path) as z:
            data = z.read('lib/net10.0/SpawnDev.Codecs.dll')
    else:
        with open(path, 'rb') as f:
            data = f.read()
    at = data.find(MARKER)
    if at < 0:
        sys.exit(f'no embedded shader bundle in {path}')
    bundle, _ = json.JSONDecoder().raw_decode(data[at:].decode('utf-8', 'ignore'))
    entries = bundle['Entries']
    variants, bad = collections.Counter(), []
    with tempfile.TemporaryDirectory() as folder:
        file = os.path.join(folder, 'shader.wgsl')
        for e in entries:
            meta = e['Meta']
            name = meta['KernelId'].split('(')[0].replace('SpawnDev.Codecs.', '')
            features = meta['ProfileCacheKey'].split('feat=')[-1]
            variants[features] += 1
            source = e['Source']
            count = len(re.findall(r'var<storage', source))
            if count > MAX_STORAGE_BINDINGS:
                bad.append(f'{name} [{features}]: {count} storage bindings')
            # naga does not know these directives' extensions; the code they allow is still checked where it can be
            source = re.sub(r'^\s*(enable (f16|subgroups);|diagnostic\(.*\);)\s*$', '', source, flags=re.M)
            with open(file, 'w', encoding='utf-8', newline='\n') as f:
                f.write(source)
            run = subprocess.run([naga, file], capture_output=True, text=True, encoding='utf-8', errors='replace')
            if run.returncode != 0:
                text = run.stderr + run.stdout
                error = next((l.strip() for l in text.splitlines() if 'error' in l.lower()), 'naga failed')
                where = re.search(r'wgsl:(\d+)', text)
                bad.append(f'{name} [{features}]: {error}' + (f' (line {where[1]})' if where else ''))
    print(f'{path}\n{len(data):,} bytes, codegen {bundle["CodegenVersion"]}, {len(entries)} shaders, '
          f'{len({e["Meta"]["KernelId"] for e in entries})} kernels')
    for features, n in variants.most_common():
        print(f'  {n:4} for [{features}]')
    for line in bad:
        print('BAD ', line)
    print(f'{len(entries) - len({b.split(":")[0] for b in bad})} valid, {len(bad)} problems')
    return 1 if bad or not entries else 0


if __name__ == '__main__':
    sys.exit(main())
