#!/usr/bin/env python3
"""Model-backed regression for prompts larger than the logical batch size."""
import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', required=True)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--swa-full', action='store_true')
    parser.add_argument('--min-tokens', type=int, default=48)
    args = parser.parse_args()
    n_ctx = max(512, args.min_tokens + 256)
    prompt = 'a ' * args.min_tokens
    common = ['-m', args.model, '-p', prompt, '-c', str(n_ctx), '-b', '32', '-ub', '32', '-t', '2']
    if args.swa_full:
        common.append('--swa-full')
    for binary, extra, marker in ((args.rounds, ['-n', '8'], 'greedy parity passed:'),
                                  (args.serial, [], 'serial oracle passed:')):
        result = subprocess.run([binary, *common, *extra], capture_output=True, text=True, errors='replace', timeout=600)
        if result.returncode or marker not in result.stdout or 'chunked prompt:' not in result.stderr:
            raise RuntimeError(f'{binary} failed ({result.returncode}):\n{result.stdout}\n{result.stderr}')
        print(next(line for line in result.stderr.splitlines() if 'chunked prompt:' in line), flush=True)
        print(result.stdout.strip(), flush=True)


if __name__ == '__main__':
    main()
