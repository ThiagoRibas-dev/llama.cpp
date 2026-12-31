#!/usr/bin/env python3
"""Optional Linux CPU differential check against the pinned lookahead example.

Requires a previously built shared-library CPU build, a local model, patch and a
C++ compiler. No model is downloaded. The patch applies to a temporary copy;
the reference example and the working tree are never modified. This exercises
real reference batches, verification selections, and staged sampler/window
traces, but does not test server integration or independent logits.
"""
import argparse
import hashlib
import os
import re
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent


def run(cmd, **kwargs):
    return subprocess.run(cmd, check=True, **kwargs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build-dir', required=True, type=Path, help='configured/built CMake directory')
    ap.add_argument('--model', required=True, type=Path, help='local compatible GGUF (no download)')
    ap.add_argument('--cxx', default=os.environ.get('CXX', 'c++'), help='C++ compiler command')
    args = ap.parse_args()
    reference = ROOT / 'examples/lookahead/lookahead.cpp'
    reference_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
    if reference_hash != '41100941a2a5930482e527130e0c891d50d27c3da04451e51109856b16653ac2':
        ap.error(f'reference example changed (sha256 {reference_hash}); review and update the test patch')
    build = args.build_dir.resolve()
    model = args.model.resolve(strict=True)
    bin_dir = build / 'bin'
    libraries = []
    for name in ('llama-common', 'llama', 'ggml', 'ggml-base'):
        paths = sorted({p.resolve() for p in bin_dir.glob(f'lib{name}.so.*') if p.is_file()})
        if len(paths) != 1:
            ap.error(f'expected one shared lib{name} in {bin_dir}; found {paths}')
        libraries.append(str(paths[0]))
    with tempfile.TemporaryDirectory(prefix='lookahead-diff-') as temp:
        source = Path(temp) / 'instrumented.cpp'
        executable = Path(temp) / 'lookahead-diff'
        run(['patch', '--batch', '--silent', '-o', str(source),
             str(ROOT / 'examples/lookahead/lookahead.cpp'), str(ROOT / 'tests/lookahead-reference-differential.patch')])
        cmd = shlex.split(args.cxx) + ['-std=c++17', '-O2']
        cmd += ['-I' + str(ROOT / p) for p in ('common', 'include', 'ggml/include', 'vendor', 'tools/server')]
        cmd += [str(source)] + libraries + ['-Wl,-rpath,' + str(bin_dir), '-o', str(executable)]
        run(cmd)
        configs = ((1, 3, 1), (3, 3, 4), (4, 5, 1), (7, 8, 5), (15, 5, 15))
        for w, j, g in configs:
            for label, extra in (('ordinary', []), ('biased', ['-l', '100+1000']),
                                 ('penalty', ['-l', '100+8', '--repeat-penalty', '1.4'])):
                env = dict(os.environ, LA_W=str(w), LA_J=str(j), LA_G=str(g))
                cmd = [str(executable), '-m', str(model), '-p', 'Audit this small model', '-n', '80',
                       '--temp', '0', '--seed', '42', '-c', '512', '-b', '256', '-ub', '256', '-t', '2'] + extra
                result = run(cmd, env=env, capture_output=True, text=True, errors='replace')
                match = re.search(r'DIFFERENTIAL rounds=\d+ accepted=\d+', result.stderr)
                if match is None:
                    raise RuntimeError(f'missing differential result for {w}/{j}/{g}: {result.stderr[-2000:]}')
                print(f'W/J/G={w}/{j}/{g} {label}: {match.group()}', flush=True)


if __name__ == '__main__':
    main()
