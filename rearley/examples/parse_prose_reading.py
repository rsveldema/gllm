"""Parse every question and context extracted from prose_reading_*.jsonl.

Each item lives in its own file under prose_reading_N/questions/ and
prose_reading_N/contexts/ (0001.txt, 0002.txt, ...). Every file is parsed
one after the other with the full simple_english grammar. Input is
lower-cased first, matching the prose patcher in the real pipeline.

Run:  python rearley/examples/parse_prose_reading.py
Pass --quiet to suppress per-file output and only print the summary.
Exit status is 1 when any file fails to parse.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gllm.english_syntax import _patch_text
from gllm.parser import load_bnf
from gllm.rearley_backend import RearleyBackend

GRAMMAR = Path(__file__).resolve().parents[2] / 'grammars' / 'simple_english.bnf'
CORPUS_ROOT = Path(__file__).resolve().parent


def corpus_files() -> list[Path]:
    files: list[Path] = []
    for source in sorted(CORPUS_ROOT.glob('prose_reading_*')):
        for kind in ('questions', 'contexts'):
            files.extend(sorted((source / kind).glob('*.txt')))
    return files


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quiet', action='store_true', help='only print the summary')
    parser.add_argument('--failures', type=Path, metavar='PATH',
                        help='write one line per failed parse: <path>\\t<error>\\t<text>')
    options = parser.parse_args(argv[1:])

    backend = RearleyBackend(load_bnf(GRAMMAR))
    files = corpus_files()
    failures = 0
    failure_lines: list[str] = []
    for path in files:
        text = path.read_text(encoding='utf-8').strip()
        if not text:
            continue
        try:
            backend.parse(_patch_text(text)).tree(resolve_ambiguity=True)
        except Exception as error:  # noqa: BLE001
            failures += 1
            failure_lines.append(f'{path.relative_to(CORPUS_ROOT)}\t{type(error).__name__}: {error}\t{text}')
            if not options.quiet:
                rel = path.relative_to(CORPUS_ROOT)
                print(f'{rel} FAIL: {type(error).__name__}: {error}')
                print(f'  {text}')
    if options.failures:
        options.failures.write_text('\n'.join(failure_lines) + ('\n' if failure_lines else ''), encoding='utf-8')
    print(f'total: {len(files) - failures}/{len(files)} parsed, {failures} failures')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
