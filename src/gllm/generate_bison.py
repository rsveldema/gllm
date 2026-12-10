"""Precompile the Bison binaries used for repository BNF grammars."""

import argparse
import json
from pathlib import Path

from .bison_backend import BisonBackend
from .parser import Grammar, GrammarParser, Production, Symbol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grammar", nargs="+", type=Path, help="BNF files to combine as one grammar")
    parser.add_argument("--start", help="Entry rule for explicitly selected grammars")
    parser.add_argument("--emit-source", nargs=2, type=Path, metavar=("GRAMMAR_JSON", "BISON_SOURCE"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.emit_source:
        spec_path, output = args.emit_source
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        grammar = Grammar(tuple(
            Production(item["lhs"], tuple(Symbol(**symbol) for symbol in item["rhs"]))
            for item in spec["productions"]
        ), spec["start"])
        output.write_text(BisonBackend(grammar).generate_source(), encoding="utf-8")
        return
    if args.start and not args.grammar:
        parser.error("--start requires --grammar")
    root = Path(__file__).resolve().parents[2]
    groups = [args.grammar] if args.grammar else [[p] for p in sorted((root / "grammars").glob("*.bnf"))]
    for paths in groups:
        grammar = GrammarParser.from_file(paths, start_symbol=args.start)
        print(f"{', '.join(path.name for path in paths)}: {grammar.prepare()}", flush=True)


if __name__ == "__main__":
    main()
