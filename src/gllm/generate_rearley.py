"""Compile a repository BNF grammar into a standalone C++ Earley parser.

The generator reads the BNF with the repository's own loader (one dialect
implementation), keeps only productions reachable from the start symbol, and
emits a C++ source file: an Earley engine with a shared-packed parse forest
plus grammar tables baked in as arrays.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .parser import Grammar, Production, Symbol, load_bnf

_TEMPLATE = Path(__file__).resolve().parent / "earley.cpp.in"


class GrammarTables:
    """Reachable, renumbered grammar ready for C array emission."""

    def __init__(self, grammar: Grammar):
        self.grammar = grammar
        by_head: dict[str, list[int]] = {}
        for index, rule in enumerate(grammar.productions):
            by_head.setdefault(rule.lhs, []).append(index)
        pending = [grammar.start_symbol]
        reachable: set[str] = set()
        while pending:
            name = pending.pop()
            if name in reachable:
                continue
            reachable.add(name)
            pending.extend(
                symbol.name
                for index in by_head.get(name, ())
                for symbol in grammar.productions[index].rhs
                if not symbol.terminal
            )
        self.productions = [
            index for index, rule in enumerate(grammar.productions) if rule.lhs in reachable
        ]
        # Nonterminals and terminals numbered by first appearance in production
        # order, so the tables are a deterministic function of the BNF.
        self.nonterminals: list[str] = []
        nonterminal_ids: dict[str, int] = {}
        for index in self.productions:
            rule = grammar.productions[index]
            if rule.lhs not in nonterminal_ids:
                nonterminal_ids[rule.lhs] = len(self.nonterminals)
                self.nonterminals.append(rule.lhs)
        self.terminals: list[tuple[str, bool]] = []
        terminal_ids: dict[tuple[str, bool], int] = {}
        for index in self.productions:
            for symbol in grammar.productions[index].rhs:
                if not symbol.terminal:
                    continue
                key = (symbol.name, symbol.regex)
                if key not in terminal_ids:
                    terminal_ids[key] = len(self.terminals)
                    self.terminals.append(key)
        self.nonterminal_ids = nonterminal_ids
        self.terminal_ids = terminal_ids
        self.start_id = nonterminal_ids[grammar.start_symbol]

        self.prod_orig = list(self.productions)
        self.prod_lhs = [nonterminal_ids[grammar.productions[index].lhs] for index in self.productions]
        self.prod_syms: list[list[int]] = []
        for index in self.productions:
            symbols = []
            for symbol in grammar.productions[index].rhs:
                if symbol.terminal:
                    symbols.append(len(self.nonterminals) + terminal_ids[(symbol.name, symbol.regex)])
                else:
                    symbols.append(nonterminal_ids[symbol.name])
            self.prod_syms.append(symbols)

        self.nullable = self._nullable()

    def _nullable(self) -> list[bool]:
        nullable = [False] * len(self.nonterminals)
        changed = True
        while changed:
            changed = False
            for position in range(len(self.productions)):
                lhs = self.prod_lhs[position]
                if nullable[lhs]:
                    continue
                if all(
                    symbol < len(self.nonterminals) and nullable[symbol]
                    for symbol in self.prod_syms[position]
                ):
                    nullable[lhs] = True
                    changed = True
        return nullable

    def flattened(self, rows: list[list[int]]) -> tuple[list[int], list[int]]:
        offsets = [0]
        flat: list[int] = []
        for row in rows:
            flat.extend(row)
            offsets.append(len(flat))
        return flat, offsets

    def emit_cpp(self) -> str:
        flat_syms, sym_offsets = self.flattened(self.prod_syms)
        terminal_is_regex = [int(is_regex) for _, is_regex in self.terminals]
        terminal_text: list[int] = []
        terminal_text_offsets = [0]
        for text, _ in self.terminals:
            terminal_text.extend(ord(char) for char in text)
            terminal_text_offsets.append(len(terminal_text))

        def numbers(values: list[int]) -> str:
            return ", ".join(str(value) for value in values) or "0"

        template = _TEMPLATE.read_text(encoding="utf-8")
        replacements = {
            "@@NONTERMINALS@@": str(len(self.nonterminals)),
            "@@TERMINALS@@": str(len(self.terminals)),
            "@@PRODUCTIONS@@": str(len(self.productions)),
            "@@PROD_ORIG@@": numbers(self.prod_orig),
            "@@PROD_LHS@@": numbers(self.prod_lhs),
            "@@PROD_OFFSET@@": numbers(sym_offsets),
            "@@PROD_SYM_COUNT@@": str(len(flat_syms)),
            "@@PROD_SYMS@@": numbers(flat_syms),
            "@@TERM_IS_REGEX@@": numbers(terminal_is_regex),
            "@@TERM_TEXT_OFFSET@@": numbers(terminal_text_offsets),
            "@@TERM_TEXT_COUNT@@": str(len(terminal_text)),
            "@@TERM_TEXT@@": numbers(terminal_text),
        }
        for marker, value in replacements.items():
            template = template.replace(marker, value)
        lalr = LalrTables(self).flattened()
        lalr_replacements = {
            f"@@LR_{name}@@": numbers(values) if isinstance(values, list) else str(values)
            for name, values in lalr.items()
        }
        for marker, value in lalr_replacements.items():
            template = template.replace(marker, value)
        return template


def grammar_from_spec(spec: dict) -> Grammar:
    productions = tuple(
        Production(item["lhs"], tuple(Symbol(**symbol) for symbol in item["rhs"]))
        for item in spec["productions"]
    )
    return Grammar(productions, spec["start"])


class LalrTables:
    """LALR(1) ACTION/GOTO tables over the renumbered grammar.

    Symbol spaces: nonterminals 0..N-1, terminals N..N+T-1 in combined ids;
    the ACTION table is keyed by terminal 0..T-1 plus EOF = T, and the
    augmented start nonterminal is N+T. A cell holds every action its items
    imply: 0 = error, odd = shift to (value-1)//2, even = reduce by
    production value//2 - 1. Multiple actions in one cell (S/R or R/R) are
    kept side by side so the runtime can fork one stack per action when the
    cell is reached; the augmented production's reduction is the accept.
    """

    def __init__(self, tables: GrammarTables):
        self.tables = tables
        nt_count = len(tables.nonterminals)
        term_count = len(tables.terminals)
        self.eof = term_count
        self.aug_lhs = nt_count + term_count
        prods = list(zip(tables.prod_lhs, tables.prod_syms))
        self.aug_prod = len(prods)
        prods.append((self.aug_lhs, (tables.start_id,)))
        self.prods = prods
        by_lhs: dict[int, list[int]] = {}
        for index, (lhs, _) in enumerate(prods):
            by_lhs.setdefault(lhs, []).append(index)
        self.by_lhs = by_lhs

        first: list[set[int]] = [set() for _ in range(nt_count)]
        nullable = tables.nullable
        changed = True
        while changed:
            changed = False
            for lhs, rhs in prods:
                if lhs >= nt_count:
                    continue
                for symbol in rhs:
                    if symbol < nt_count:
                        if not first[symbol] <= first[lhs]:
                            first[lhs] |= first[symbol]
                            changed = True
                        if not nullable[symbol]:
                            break
                    else:
                        if symbol - nt_count not in first[lhs]:
                            first[lhs].add(symbol - nt_count)
                            changed = True
                        break
                else:
                    pass
        self.first = first

        # LR(0) automaton over kernel item sets. The closure a kernel item
        # generates is memoized per (production, dot), so states dedup by
        # their small kernel instead of the full closure.
        prod_len = [len(rhs) for _, rhs in prods]
        gen_cache: dict[tuple[int, int], frozenset[tuple[int, int]]] = {}

        def item_gen(prod: int, dot: int) -> frozenset[tuple[int, int]]:
            found = gen_cache.get((prod, dot))
            if found is not None:
                return found
            result: set[tuple[int, int]] = set()
            symbol = prods[prod][1][dot]
            if symbol < nt_count:
                frontier = list(by_lhs[symbol])
                seen: set[int] = set()
                while frontier:
                    candidate = frontier.pop()
                    if candidate in seen:
                        continue
                    seen.add(candidate)
                    result.add((candidate, 0))
                    candidate_rhs = prods[candidate][1]
                    if candidate_rhs and candidate_rhs[0] < nt_count:
                        frontier.extend(by_lhs[candidate_rhs[0]])
                result = frozenset(result)
            gen_cache[(prod, dot)] = result
            return result

        def full_items(kernel: frozenset) -> set[tuple[int, int]]:
            items = set(kernel)
            for prod, dot in kernel:
                if dot < prod_len[prod]:
                    items |= item_gen(prod, dot)
            return items

        states: list[frozenset] = []
        state_index: dict[frozenset, int] = {}
        transitions: list[dict[int, int]] = []
        expanded: set[int] = set()

        def state_of(kernel: frozenset) -> int:
            found = state_index.get(kernel)
            if found is None:
                found = len(states)
                state_index[kernel] = found
                states.append(kernel)
                transitions.append({})
            return found

        pending_states = [state_of(frozenset({(self.aug_prod, 0)}))]
        while pending_states:
            index = pending_states.pop()
            if index in expanded:
                continue
            expanded.add(index)
            moves: dict[int, set[tuple[int, int]]] = {}
            for prod, dot in full_items(states[index]):
                if dot < prod_len[prod]:
                    moves.setdefault(prods[prod][1][dot], set()).add((prod, dot + 1))
            for symbol, moved in moves.items():
                for prod, dot in moved:
                    if dot < prod_len[prod]:
                        item_gen(prod, dot)
                target = state_of(frozenset(moved))
                transitions[index][symbol] = target
                if target not in expanded:
                    pending_states.append(target)
        self.states = states
        self.transitions = transitions

        # LALR(1) lookaheads as a fixpoint over (state, item) pairs, each
        # lookahead set packed as a terminal bitmask and each pair packed as
        # (state << 40) | (prod << 20) | dot:
        #   closure: [A->a.Bb] with lookahead l in state s gives [B->.g] in s
        #            the lookaheads FIRST(b) plus l when b is nullable;
        #   shift:   shifting the dot propagates the item's lookahead to
        #            (prod, dot+1) in the target state.
        # Completed items' sets become the reduce actions.
        eof_bit = 1 << self.eof
        first_masks = [0] * nt_count
        for symbol, terminals in enumerate(first):
            for terminal in terminals:
                first_masks[symbol] |= 1 << terminal

        def first_mask(symbols: tuple[int, ...]) -> tuple[int, bool]:
            mask = 0
            for symbol in symbols:
                if symbol < nt_count:
                    mask |= first_masks[symbol]
                    if not nullable[symbol]:
                        return mask, False
                else:
                    return mask | (1 << (symbol - nt_count)), False
            return mask | eof_bit, True

        spont: dict[tuple[int, int], tuple[int, bool]] = {}
        for prod, (_, rhs) in enumerate(prods):
            for dot in range(len(rhs)):
                spont[prod, dot] = first_mask(rhs[dot + 1:])

        def pack(state: int, prod: int, dot: int) -> int:
            return (state << 40) | (prod << 20) | dot

        lookaheads: dict[int, int] = {pack(0, self.aug_prod, 0): eof_bit}
        pending_pairs = [pack(0, self.aug_prod, 0)]
        while pending_pairs:
            key = pending_pairs.pop()
            state = key >> 40
            prod = (key >> 20) & 0xFFFFF
            dot = key & 0xFFFFF
            lookahead = lookaheads[key]
            rhs = prods[prod][1]
            if dot < len(rhs):
                # Shift: the lookahead follows the item into the target state.
                target = transitions[state][rhs[dot]]
                moved_key = pack(target, prod, dot + 1)
                moved = lookaheads.setdefault(moved_key, 0)
                if lookahead & ~moved:
                    lookaheads[moved_key] = moved | lookahead
                    pending_pairs.append(moved_key)
                # Closure: generate lookaheads for the dot symbol's productions.
                symbol = rhs[dot]
                if symbol < nt_count:
                    rest_mask, rest_nullable = spont[prod, dot]
                    generated = rest_mask & ~eof_bit
                    if rest_nullable:
                        generated |= lookahead
                    if generated:
                        for next_prod in by_lhs[symbol]:
                            cell_key = pack(state, next_prod, 0)
                            existing = lookaheads.setdefault(cell_key, 0)
                            if generated & ~existing:
                                lookaheads[cell_key] = existing | generated
                                pending_pairs.append(cell_key)
        self.lookaheads = lookaheads

        self._build_action_tables()

    def _build_action_tables(self) -> None:
        nt_count = len(self.tables.nonterminals)
        actions: list[dict[int, list[int]]] = []
        for index in range(len(self.states)):
            state_actions: dict[int, list[int]] = {}
            for symbol, target in self.transitions[index].items():
                if symbol >= nt_count:
                    state_actions.setdefault(symbol - nt_count, []).append(target * 2 + 1)
            actions.append(state_actions)
        for key, lookahead in self.lookaheads.items():
            state = key >> 40
            prod = (key >> 20) & 0xFFFFF
            dot = key & 0xFFFFF
            if dot < len(self.prods[prod][1]):
                continue
            value = (prod + 1) * -2
            while lookahead:
                low = lookahead & -lookahead
                terminal = low.bit_length() - 1
                lookahead ^= low
                cell = actions[state].setdefault(terminal, [])
                if value not in cell:
                    cell.append(value)
        self.actions = actions

    def flattened(self) -> dict[str, list[int]]:
        nt_count = len(self.tables.nonterminals)
        action_terms: list[int] = []
        action_counts: list[int] = []
        action_values: list[int] = []
        action_offsets = [0]
        term_offsets = [0]
        goto_symbols: list[int] = []
        goto_targets: list[int] = []
        goto_offsets = [0]
        start_state = None
        for index, items in enumerate(self.states):
            if (self.aug_prod, 0) in items and start_state is None:
                start_state = index
            pairs = sorted(self.actions[index].items())
            for term, values in pairs:
                action_terms.append(term)
                action_counts.append(len(values))
                action_values.extend(values)
            action_offsets.append(len(action_values))
            term_offsets.append(len(action_terms))
            moves = sorted(
                (symbol, target) for symbol, target in self.transitions[index].items()
                if symbol < nt_count
            )
            goto_symbols.extend(symbol for symbol, _ in moves)
            goto_targets.extend(target for _, target in moves)
            goto_offsets.append(len(goto_symbols))
        return {
            "STATES": len(self.states),
            "START": start_state,
            "ACTION_OFFSET": action_offsets,
            "ACTION_TERM": action_terms,
            "ACTION_TERM_COUNT": len(action_terms),
            "ACTION_COUNT": action_counts,
            "ACTION_VALUE": action_values,
            "ACTION_VALUE_COUNT": len(action_values),
            "TERM_OFFSET": term_offsets,
            "GOTO_OFFSET": goto_offsets,
            "GOTO_SYM": goto_symbols,
            "GOTO_TARGET": goto_targets,
            "GOTO_COUNT": len(goto_symbols),
            "AUG_LHS": self.aug_lhs,
            "EOF": self.eof,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grammar", nargs="+", type=Path, help="BNF files to compile")
    parser.add_argument("--start", help="Start symbol override for --grammar mode")
    parser.add_argument(
        "--emit-source", nargs=2, type=Path, metavar=("GRAMMAR_JSON", "CPP_SOURCE"),
        help="Emit the C++ parser for a frozen grammar spec",
    )
    args = parser.parse_args()
    if args.emit_source:
        spec_path, output = args.emit_source
        grammar = grammar_from_spec(json.loads(spec_path.read_text(encoding="utf-8")))
        output.write_text(GrammarTables(grammar).emit_cpp(), encoding="utf-8")
        return
    if not args.grammar:
        parser.error("--grammar is required unless --emit-source is used")
    from .rearley_backend import RearleyBackend

    grammar = load_bnf(args.grammar[0], start_symbol=args.start) if len(args.grammar) == 1 else None
    if grammar is None:
        raise SystemExit("multi-file grammars are not supported yet; pass one BNF file")
    print(RearleyBackend(grammar).build())


if __name__ == "__main__":
    main()
