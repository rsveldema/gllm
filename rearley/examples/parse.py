"""Smoke-test the rearley parser on the bundled tiny arithmetic grammar.

Run from anywhere:  python rearley/examples/parse.py ["1 + 2 * 3" ...]

Each input is parsed with the generated LALR/GLR binary; ambiguous inputs
such as "1 + 2 + 3" fork the stack and pack into one forest, and the resolved
tree is printed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gllm.parser import load_bnf
from gllm.rearley_backend import RearleyBackend

GRAMMAR = Path(__file__).resolve().parent / 'tiny.bnf'

DEFAULTS = {
    GRAMMAR: ('1 + 2 * 3', '1 + 2 + 3', '(1 + 2) * 3', '7'),
    Path(__file__).resolve().parent / 'example2.bnf': ('what are fossils?',),
    Path(__file__).resolve().parent / 'example3.bnf': (
        ('fossils are the preserved remains or traces of ancient life. '
        'most form when an organism is quickly buried in sediment, which '
        'hardens into rock around it. bones, shells, and leaves can all '
        'become fossils, and so can footprints or burrows. fossils give '
        'scientists direct evidence of life on earth millions of years ago.'),
        'fossils are the preserved remains or traces of ancient life.',
        ('most form when an organism is quickly buried in sediment, which '
        'hardens into rock around it.'),
        ('bones, shells, and leaves can all become fossils, and so can '
        'footprints or burrows.'),
        ('fossils give scientists direct evidence of life on earth millions '
        'of years ago.'),
    ),
    Path(__file__).resolve().parent / 'example4.bnf': (
        ('the water cycle describes how water moves continuously between '
        'oceans, air, and land. the sun evaporates water, which rises, '
        'cools, and condenses into clouds. precipitation in the form of '
        'rain or snow returns water to the surface, where it flows back '
        'toward the sea or soaks into the ground. the cycle has no '
        'beginning or end.'),
        ('the water cycle describes how water moves continuously between '
        'oceans, air, and land.'),
        ('the sun evaporates water, which rises, cools, and condenses into '
        'clouds.'),
        ('precipitation in the form of rain or snow returns water to the '
        'surface, where it flows back toward the sea or soaks into the '
        'ground.'),
        'the cycle has no beginning or end.',
    ),
}


def main(argv: list[str]) -> int:
    args = argv[1:]
    grammar = GRAMMAR
    if args and args[0].endswith('.bnf'):
        grammar = Path(args[0]).resolve()
        args = args[1:]
    inputs = args or list(DEFAULTS.get(grammar, ('7',)))
    backend = RearleyBackend(load_bnf(grammar))
    failures = 0
    for text in inputs:
        try:
            forest = backend.parse(text)
            tree = forest.tree(resolve_ambiguity=True)
        except Exception as error:  # noqa: BLE001
            failures += 1
            print(f'{text!r} -> {type(error).__name__}: {error}')
            continue
        print(f'{text!r} -> {tree}')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
