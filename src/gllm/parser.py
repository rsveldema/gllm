from __future__ import annotations

import ast
import json
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from lark import Lark, Token, Tree
from lark.exceptions import UnexpectedEOF, UnexpectedInput
from lark.parsers.earley_forest import ForestToParseTree


class GrammarError(ValueError):
    """Raised when a BNF grammar is malformed or has unresolved symbols."""


class ParseError(ValueError):
    """Raised when source text does not match the loaded grammar."""

    def __init__(self, message: str, expected_at_eof: tuple[Symbol, ...] = ()) -> None:
        super().__init__(message)
        self.expected_at_eof = expected_at_eof


@dataclass(frozen=True)
class Symbol:
    name: str
    terminal: bool
    alias: str | None = None
    regex: bool = False


@dataclass(frozen=True)
class AttributeReference:
    child: str
    attribute: str | None = None


@dataclass(frozen=True)
class AttributeAssignment:
    name: str
    value: AttributeReference


@dataclass(frozen=True)
class RelationAnnotation:
    name: str | AttributeReference
    source: AttributeReference
    target: AttributeReference
    probability: float = 1.0


@dataclass(frozen=True)
class Production:
    lhs: str
    rhs: tuple[Symbol, ...]
    attributes: tuple[AttributeAssignment, ...] = ()
    relations: tuple[RelationAnnotation, ...] = ()


@dataclass(frozen=True)
class Grammar:
    productions: tuple[Production, ...]
    start_symbol: str


@dataclass(frozen=True)
class RelationEdge:
    name: str
    source: Tree | Token
    target: Tree | Token
    probability: float = 1.0

    @property
    def source_text(self) -> str:
        return _node_text(self.source)

    @property
    def target_text(self) -> str:
        return _node_text(self.target)


def _node_text(node: Tree | Token) -> str:
    if isinstance(node, Token):
        return str(node)
    return "".join(_node_text(child) for child in node.children)


@dataclass(frozen=True)
class ParseForest:
    """A packed Earley parse forest; alternatives remain shared until expanded."""

    root: Any
    start_symbol: str
    source: str
    _rule_names: Mapping[str, str] = field(repr=False)
    _production_names: Mapping[str, Production] = field(repr=False)
    _callbacks: Mapping[Any, Any] = field(repr=False)
    _comment_parser: GrammarParser | None = field(default=None, repr=False)

    def to_ambiguous_tree(self, resolve_ambiguity: bool = False) -> Tree:
        """Expand the forest, optionally selecting one parse instead of `_ambig` nodes."""
        tree = ForestToParseTree(
            callbacks=self._callbacks,
            resolve_ambiguity=resolve_ambiguity,
        ).transform(self.root)

        def restore_rule_names(node: Tree | Token) -> Tree | Token:
            if not isinstance(node, Tree):
                return node

            name = str(node.data)
            children = [restore_rule_names(child) for child in node.children]
            production = self._production_names.get(name)
            if production is not None:
                if (
                    self._comment_parser is not None
                    and production.lhs == "block_comment"
                    and len(children) == 1
                    and isinstance(children[0], Token)
                ):
                    return _parse_block_comment(children[0], self._comment_parser, resolve_ambiguity)
                restored = Tree(production.lhs, children, meta=node.meta)
                restored.meta.production = production
                return restored

            if name in self._rule_names:
                if len(children) == 1:
                    return children[0]
                return Tree(self._rule_names[name], children, meta=node.meta)

            data = self._rule_names.get(name, name)
            return Tree(data, children, meta=node.meta)

        if not isinstance(tree, Tree):
            raise ParseError("the parse forest did not produce a tree")
        return restore_rule_names(tree)

    def to_relations(self, resolve_ambiguity: bool = False) -> tuple[RelationEdge, ...]:
        """Return relation edges, optionally selecting one ambiguous parse."""
        tree = self.to_annotated_tree(resolve_ambiguity=resolve_ambiguity)
        relations: list[RelationEdge] = []

        def collect(node: Tree | Token) -> None:
            if not isinstance(node, Tree):
                return
            relations.extend(getattr(node.meta, "relations", ()))
            for child in node.children:
                collect(child)

        collect(tree)
        return tuple(relations)

    def to_annotated_tree(self, resolve_ambiguity: bool = False) -> Tree:
        """Return a tree with synthesized attributes and relation edges attached."""
        tree = self.to_ambiguous_tree(resolve_ambiguity=resolve_ambiguity)
        return _annotate_tree(tree, self.source)


def _parse_block_comment(token: Token, parser: GrammarParser, resolve_ambiguity: bool) -> Tree:
    assert token.start_pos is not None
    body = str(token)[2:-2]
    # Preserve offsets while removing the leading stars used in doc comments.
    prose = re.sub(r"(?m)^[ \t]*\*+(?=[ \t]|$)", lambda m: " " * len(m[0]), body)
    parts: list[Tree | Token] = []
    parsed_any = False

    separators = re.finditer(r"(?<=[.!?])(?=\s)|\n[ \t]*\n", prose)
    boundaries = [0, *(match.end() for match in separators), len(prose)]
    for start, end in zip(boundaries, boundaries[1:]):
        chunk = prose[start:end]
        text = chunk.strip()
        if not text:
            continue
        start += len(chunk) - len(chunk.lstrip())
        absolute_start = token.start_pos + 2 + start
        try:
            subtree = parser.parse(text).to_ambiguous_tree(resolve_ambiguity)
        except ParseError:
            parts.append(Token(
                "COMMENT_TEXT", text,
                start_pos=absolute_start,
                end_pos=absolute_start + len(text),
            ))
            continue
        parsed_any = True
        # Tokens are local to the embedded parse. Rebase their source offsets
        # so callers can locate them in the original C/C++ input.
        for node in subtree.iter_subtrees():
            for index, child in enumerate(node.children):
                if isinstance(child, Token):
                    node.children[index] = Token(
                        child.type, str(child),
                        start_pos=absolute_start + child.start_pos,
                        end_pos=absolute_start + child.end_pos,
                    )
        parts.append(subtree)
    tree = Tree("block_comment", parts if parsed_any else [token])
    tree.meta.start_pos = token.start_pos
    tree.meta.end_pos = token.end_pos
    return tree


def _annotate_tree(tree: Tree, source: str) -> Tree:
    def contains_ambiguity(node: Tree | Token) -> bool:
        if not isinstance(node, Tree):
            return False
        if str(node.data) == "_ambig":
            return True
        return any(contains_ambiguity(child) for child in node.children)

    if contains_ambiguity(tree):
        raise ParseError(
            "attribute evaluation requires an unambiguous parse; resolve the _ambig node first"
        )

    has_comment = False

    def evaluate(node: Tree | Token) -> None:
        nonlocal has_comment
        if not isinstance(node, Tree):
            return
        if node.data == "comment":
            has_comment = True
        for child in node.children:
            evaluate(child)
        production = getattr(node.meta, "production", None)
        if production is None:
            return

        child_nodes = {
            symbol.alias or symbol.name: child
            for symbol, child in zip(production.rhs, node.children)
            if not symbol.terminal
        }

        def resolve(reference: AttributeReference) -> Tree | Token:
            child = child_nodes[reference.child]
            if reference.attribute is None:
                return child
            return _get_attribute(child, reference.attribute)

        node.meta.attributes = {
            assignment.name: resolve(assignment.value)
            for assignment in production.attributes
        }
        node_relations = tuple(
            RelationEdge(
                (
                    _node_text(resolve(relation.name))
                    if isinstance(relation.name, AttributeReference)
                    else relation.name
                ),
                resolve(relation.source),
                resolve(relation.target),
                relation.probability,
            )
            for relation in production.relations
        )
        node.meta.relations = node_relations

    evaluate(tree)
    if has_comment:
        _link_code_comments(tree, source)
    return tree


@dataclass
class _CodeScope:
    parent: _CodeScope | None
    local: bool = False
    symbols: dict[str, list[Token]] = field(default_factory=lambda: defaultdict(list))
    declarations: list[tuple[int, Token]] = field(default_factory=list)
    comments: list[Tree] = field(default_factory=list)

    def resolve(self, name: str, position: int, documented: Token | None) -> Token | None:
        scope: _CodeScope | None = self
        while scope is not None:
            candidates = scope.symbols.get(name, [])
            if scope.local:
                candidates = [
                    token for token in candidates
                    if token.start_pos < position or token is documented
                ]
            if candidates:
                return candidates[0] if len(candidates) == 1 else None
            scope = scope.parent
        return None


_CODE_SCOPES = {
    "namespace_definition", "class_declaration", "function_definition",
    "function_declaration", "constructor_definition", "block", "lambda_expression",
}
_COMMENT_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*\b")


def _link_code_comments(tree: Tree, source: str) -> None:
    """Attach documentation and resolve exact mentions against C/C++ declarations."""
    root = _CodeScope(None)
    scopes = [root]

    def is_token(node: Tree | Token) -> bool:
        return isinstance(node, Token)

    def collect(node: Tree, scope: _CodeScope, declaration_start: int | None = None) -> None:
        if node.data == "comment":
            if len(node.children) == 1:
                scope.comments.append(node)
            return

        if node.data == "template_parameters_opt":
            return
        if node.data in {"declaration", "template_declaration"} and declaration_start is None:
            first = next(node.scan_values(is_token), None)
            declaration_start = first.start_pos if first is not None else None
        symbol = getattr(node.meta, "attributes", {}).get("symbol")
        if isinstance(symbol, Token):
            name_node = node.meta.attributes.get("symbol_path", symbol)
            scope.symbols[_node_text(name_node)].append(symbol)
            start = declaration_start
            if start is None and node.data != "declarator":
                first = next(node.scan_values(is_token), None)
                start = first.start_pos if first is not None else None
            if start is not None:
                scope.declarations.append((start, symbol))

        production = getattr(node.meta, "production", None)
        scoped_statement = (
            node.data == "statement" and production is not None and production.rhs
            and production.rhs[0].terminal and production.rhs[0].name in {"for", "if", "while", "switch"}
        )
        if node.data in _CODE_SCOPES or scoped_statement:
            scope = _CodeScope(
                scope, local=scoped_statement or node.data not in {"namespace_definition", "class_declaration"},
            )
            scopes.append(scope)
            declaration_start = None
        for child in node.children:
            if isinstance(child, Tree):
                collect(child, scope, declaration_start)

    collect(tree, root)
    for scope in scopes:
        scope.declarations.sort(key=lambda declaration: declaration[0])
        positions = [position for position, _ in scope.declarations]
        for comment in scope.comments:
            body = comment.children[0]
            if isinstance(body, Tree) and not hasattr(body.meta, "start_pos"):
                body = next(body.scan_values(is_token), None)
                if body is None:
                    continue
            span = body.meta if isinstance(body, Tree) else body
            start, end = span.start_pos, span.end_pos
            if start is None or end is None:
                continue
            raw = source[start:end]
            edges = list(getattr(comment.meta, "relations", ()))

            documented = None
            index = bisect_left(positions, end)
            if index < len(positions) and raw.startswith(("/*", "///", "//!")):
                before = source[source.rfind("\n", 0, start) + 1:start]
                gap = source[end:positions[index]]
                if not before.strip() and not gap.strip() and gap.count("\n") <= 1:
                    documented = scope.declarations[index][1]
                    edges.extend((
                        RelationEdge("documents", comment, documented),
                        RelationEdge("documented_by", documented, comment),
                    ))

            tokens = {
                (token.start_pos, token.end_pos): token for token in comment.scan_values(is_token)
            }
            for match in _COMMENT_IDENTIFIER.finditer(raw):
                name = match[0]
                backticked = (
                    raw[match.start() - 1:match.start()] == "`"
                    and raw[match.end():match.end() + 1] == "`"
                )
                if name in {"a", "A", "I"} and not backticked:
                    continue
                declaration = scope.resolve(name, start, documented)
                if declaration is None:
                    continue
                bounds = (start + match.start(), start + match.end())
                mention = tokens.get(bounds)
                if mention is None:
                    mention = Token("COMMENT_IDENTIFIER", name, start_pos=bounds[0], end_pos=bounds[1])
                    comment.children.append(mention)
                edges.extend((
                    RelationEdge("mentions_symbol", mention, declaration),
                    RelationEdge("mentioned_in", declaration, mention),
                ))
            comment.meta.relations = tuple(edges)


def _get_attribute(node: Tree | Token, name: str) -> Tree | Token:
    if name == "head":
        if isinstance(node, Token):
            return node
        attributes = getattr(node.meta, "attributes", {})
        if name in attributes:
            return attributes[name]
        if len(node.children) == 1:
            child = node.children[0]
            if isinstance(child, (Tree, Token)):
                return _get_attribute(child, "head")
    elif isinstance(node, Tree):
        attributes = getattr(node.meta, "attributes", {})
        if name in attributes:
            return attributes[name]
    raise ParseError(f"attribute {name!r} is not defined on {node!s}")


_BNF_TOKEN = re.compile(
    r"""(?P<quoted>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"""
    r"""|(?P<regex>/(?:\\.|[^/\\])+/)"""
    r"""|(?P<arrow>::=|->)"""
    r"""|(?P<bar>\|)"""
    r"""|(?P<epsilon>ε)"""
    r"""|(?P<number>[0-9]+(?:\.[0-9]+)?)"""
    r"""|(?P<bracketed><[A-Za-z_][A-Za-z0-9_]*>)"""
    r"""|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"""
    r"""|(?P<punctuation>[${}:;(),.=])"""
    r"""|(?P<invalid>\S+)"""
)


def _tokenize_rule(line: str, line_number: int) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    while position < len(line):
        if line[position].isspace():
            position += 1
            continue
        if line[position] == "#":
            break
        match = _BNF_TOKEN.match(line, position)
        if match is None:
            raise GrammarError(f"invalid token on line {line_number} at column {position + 1}")
        kind = match.lastgroup
        value = match.group()
        if kind == "invalid":
            raise GrammarError(f"invalid token {value!r} on line {line_number}")
        tokens.append((kind or "", value))
        position = match.end()
    return tokens


def _symbol_name(kind: str, value: str, line_number: int) -> Symbol:
    if kind == "quoted":
        try:
            literal = ast.literal_eval(value)
        except (SyntaxError, ValueError) as exc:
            raise GrammarError(f"invalid quoted terminal on line {line_number}") from exc
        if not isinstance(literal, str) or not literal:
            raise GrammarError(f"terminals must be non-empty strings on line {line_number}")
        return Symbol(literal, terminal=True)
    if kind == "regex":
        pattern = value[1:-1]
        try:
            re.compile(pattern)
        except re.error as exc:
            raise GrammarError(f"invalid regex terminal on line {line_number}") from exc
        return Symbol(pattern, terminal=True, regex=True)
    if kind == "bracketed":
        return Symbol(value[1:-1], terminal=False)
    if kind == "name":
        return Symbol(value, terminal=False)
    raise GrammarError(f"expected a non-terminal or quoted terminal on line {line_number}")


def _parse_reference(tokens: list[tuple[str, str]], position: int, line_number: int) -> tuple[AttributeReference, int]:
    if position >= len(tokens) or tokens[position][0] != "name":
        raise GrammarError(f"expected an attribute reference on line {line_number}")
    child = tokens[position][1]
    position += 1
    attribute: str | None = None
    if position < len(tokens) and tokens[position] == ("punctuation", "."):
        position += 1
        if position >= len(tokens) or tokens[position][0] != "name":
            raise GrammarError(f"expected an attribute name on line {line_number}")
        attribute = tokens[position][1]
        position += 1
    return AttributeReference(child, attribute), position


def _parse_annotations(
    tokens: list[tuple[str, str]],
    aliases: set[str],
    line_number: int,
) -> tuple[tuple[AttributeAssignment, ...], tuple[RelationAnnotation, ...]]:
    attributes: list[AttributeAssignment] = []
    relations: list[RelationAnnotation] = []
    position = 0

    def require_alias(reference: AttributeReference) -> None:
        if reference.child not in aliases:
            raise GrammarError(
                f"unknown child alias {reference.child!r} in annotation on line {line_number}"
            )

    while position < len(tokens):
        if tokens[position][0] != "name":
            raise GrammarError(f"expected an annotation on line {line_number}")
        name = tokens[position][1]
        position += 1
        if position < len(tokens) and tokens[position] == ("punctuation", "="):
            position += 1
            reference, position = _parse_reference(tokens, position, line_number)
            require_alias(reference)
            attributes.append(AttributeAssignment(name, reference))
        elif name == "edge" and position < len(tokens) and tokens[position] == ("punctuation", "("):
            position += 1
            if position < len(tokens) and tokens[position] == ("punctuation", "$"):
                relation_name, position = _parse_reference(tokens, position + 1, line_number)
                require_alias(relation_name)
            elif position < len(tokens) and tokens[position][0] == "name":
                relation_name = tokens[position][1]
                position += 1
            else:
                raise GrammarError(f"expected a relation name on line {line_number}")
            if position >= len(tokens) or tokens[position] != ("punctuation", ","):
                raise GrammarError(f"expected ',' after relation name on line {line_number}")
            source, position = _parse_reference(tokens, position + 1, line_number)
            if position >= len(tokens) or tokens[position] != ("punctuation", ","):
                raise GrammarError(f"expected ',' between relation endpoints on line {line_number}")
            target, position = _parse_reference(tokens, position + 1, line_number)
            probability = 1.0
            if position < len(tokens) and tokens[position] == ("punctuation", ","):
                position += 1
                if position >= len(tokens) or tokens[position][0] != "number":
                    raise GrammarError(f"expected a numeric relation probability on line {line_number}")
                try:
                    probability = float(tokens[position][1])
                except ValueError as exc:
                    raise GrammarError(f"invalid relation probability on line {line_number}") from exc
                if not 0.0 <= probability <= 1.0:
                    raise GrammarError(f"relation probability must be between 0 and 1 on line {line_number}")
                position += 1
            if position >= len(tokens) or tokens[position] != ("punctuation", ")"):
                raise GrammarError(f"expected ')' after relation endpoints on line {line_number}")
            position += 1
            require_alias(source)
            require_alias(target)
            relations.append(RelationAnnotation(relation_name, source, target, probability))
        else:
            raise GrammarError(f"expected '=' or edge(...) after annotation name on line {line_number}")

        if position < len(tokens):
            if tokens[position] != ("punctuation", ";"):
                raise GrammarError(f"expected ';' between annotations on line {line_number}")
            position += 1

    return tuple(attributes), tuple(relations)


def load_bnf(path: str | Path, start_symbol: str | None = None) -> Grammar:
    """Load BNF with optional synthesized attributes and relation annotations."""
    productions: list[Production] = []
    first_lhs: str | None = None

    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        tokens = _tokenize_rule(line, line_number)
        if not tokens:
            continue
        if (
            len(tokens) < 2
            or tokens[0][0] not in {"name", "bracketed"}
            or tokens[1][0] != "arrow"
        ):
            raise GrammarError(f"expected '<nonterminal> ::= ...' on line {line_number}")

        lhs_token = tokens[0]
        lhs = lhs_token[1][1:-1] if lhs_token[0] == "bracketed" else lhs_token[1]
        first_lhs = first_lhs or lhs
        alternatives: list[list[tuple[str, str]]] = [[]]
        for token in tokens[2:]:
            if token[0] == "bar":
                alternatives.append([])
            else:
                alternatives[-1].append(token)

        for alternative in alternatives:
            annotation_start = next(
                (index for index, token in enumerate(alternative) if token == ("punctuation", "{")),
                None,
            )
            annotation_tokens: list[tuple[str, str]] = []
            if annotation_start is not None:
                if alternative[-1] != ("punctuation", "}"):
                    raise GrammarError(f"annotation block must end the alternative on line {line_number}")
                if any(token == ("punctuation", "{") for token in alternative[annotation_start + 1 :]):
                    raise GrammarError(f"nested annotation blocks are not supported on line {line_number}")
                annotation_tokens = alternative[annotation_start + 1 : -1]
                alternative = alternative[:annotation_start]

            if len(alternative) == 1 and alternative[0][0] == "epsilon":
                alternative = []
            elif any(kind == "epsilon" for kind, _ in alternative):
                raise GrammarError(f"epsilon must be the only symbol in an alternative on line {line_number}")

            symbols: list[Symbol] = []
            position = 0
            while position < len(alternative):
                alias: str | None = None
                if (
                    alternative[position][0] == "name"
                    and position + 1 < len(alternative)
                    and alternative[position + 1] == ("punctuation", ":")
                ):
                    alias = alternative[position][1]
                    position += 2
                if position >= len(alternative):
                    raise GrammarError(f"expected a symbol after alias on line {line_number}")
                symbol = _symbol_name(*alternative[position], line_number)
                if alias is not None:
                    if symbol.terminal:
                        raise GrammarError(f"only non-terminals can have aliases on line {line_number}")
                    symbol = Symbol(symbol.name, symbol.terminal, alias)
                symbols.append(symbol)
                position += 1

            aliases = [
                symbol.alias or symbol.name
                for symbol in symbols
                if not symbol.terminal
            ]
            attributes, relations = _parse_annotations(
                annotation_tokens,
                set(aliases),
                line_number,
            )
            if (attributes or relations) and len(aliases) != len(set(aliases)):
                raise GrammarError(
                    f"repeated non-terminals need distinct aliases on line {line_number}"
                )
            attribute_names = [assignment.name for assignment in attributes]
            if len(attribute_names) != len(set(attribute_names)):
                raise GrammarError(
                    f"attributes must be assigned only once per production on line {line_number}"
                )
            productions.append(Production(lhs, tuple(symbols), attributes, relations))

    if not productions or first_lhs is None:
        raise GrammarError("grammar contains no production rules")

    defined = {production.lhs for production in productions}
    for production in productions:
        for symbol in production.rhs:
            if not symbol.terminal and symbol.name not in defined:
                raise GrammarError(
                    f"undefined non-terminal {symbol.name!r} in rule {production.lhs!r}"
                )
        aliases = {
            symbol.alias or symbol.name
            for symbol in production.rhs
            if not symbol.terminal
        }
        for action in production.attributes:
            if action.value.child not in aliases:
                raise GrammarError(
                    f"undefined child alias {action.value.child!r} in rule {production.lhs!r}"
                )
        for relation in production.relations:
            for reference in (relation.source, relation.target):
                if reference.child not in aliases:
                    raise GrammarError(
                        f"undefined child alias {reference.child!r} in rule {production.lhs!r}"
                    )

    selected_start = start_symbol or first_lhs
    if selected_start not in defined:
        raise GrammarError(f"start symbol {selected_start!r} has no production")
    return Grammar(tuple(productions), selected_start)


class GrammarParser:
    """Parses source text with a loaded BNF grammar and retains ambiguity."""

    def __init__(
        self,
        grammar: Grammar,
        *,
        comment_parser: GrammarParser | None = None,
        prose_parser: GrammarParser | None = None,
    ) -> None:
        self.grammar = grammar
        self._comment_parser = comment_parser
        self._prose_parser = prose_parser
        nonterminals = list(dict.fromkeys(p.lhs for p in grammar.productions))
        generated_names = {name: f"rule_{index}" for index, name in enumerate(nonterminals)}
        terminal_names: dict[tuple[str, bool], str] = {}
        terminal_patterns: dict[str, tuple[str, bool]] = {}
        rules: dict[str, list[str]] = defaultdict(list)
        production_names: dict[str, Production] = {}

        for index, production in enumerate(grammar.productions):
            rhs: list[str] = []
            for symbol in production.rhs:
                if symbol.terminal:
                    terminal_key = (symbol.name, symbol.regex)
                    terminal_name = terminal_names.get(terminal_key)
                    if terminal_name is None:
                        terminal_name = f"TERM_{len(terminal_names)}"
                        terminal_names[terminal_key] = terminal_name
                        terminal_patterns[terminal_name] = terminal_key
                    rhs.append(terminal_name)
                else:
                    rhs.append(generated_names[symbol.name])
            production_name = f"production_{index}"
            production_names[production_name] = production
            alternative = " ".join(rhs)
            rules[generated_names[production.lhs]].append(
                f"{alternative} -> {production_name}"
            )

        grammar_lines: list[str] = []
        for rule_name, alternatives in rules.items():
            grammar_lines.append(f"{rule_name}: {' | '.join(alternatives)}")
        grammar_lines.extend(
            (
                f"{terminal_name}: /{pattern}/"
                if is_regex
                else f"{terminal_name}: {json.dumps(pattern, ensure_ascii=False)}"
            )
            for terminal_name, (pattern, is_regex) in terminal_patterns.items()
        )
        grammar_lines.extend(["%import common.WS", "%ignore WS"])
        self._terminals = {
            name: Symbol(pattern, terminal=True, regex=is_regex)
            for name, (pattern, is_regex) in terminal_patterns.items()
        }
        self._parser = Lark(
            "\n".join(grammar_lines),
            parser="earley",
            ambiguity="forest",
            start=generated_names[grammar.start_symbol],
        )
        self._callbacks = {
            rule: (
                lambda children, name=str(rule.alias or rule.origin.name): Tree(name, children)
            )
            for rule in self._parser.parser.parser_conf.rules
        }
        self._rule_names = {
            generated: original for original, generated in generated_names.items()
        }
        self._production_names = production_names

    @classmethod
    def _technical_prose_parser(cls, grammar: Grammar | None) -> GrammarParser | None:
        if grammar is not None and grammar.start_symbol == "sentence" and any(
            rule.lhs == "technical_sentence" for rule in grammar.productions
        ):
            return cls(replace(grammar, start_symbol="technical_sentence"))
        return None

    @classmethod
    def from_file(
        cls, path: str | Path | Sequence[str | Path], start_symbol: str | None = None
    ) -> GrammarParser:
        """Load standalone grammars as alternatives, keeping their rules independent."""
        files = [path] if isinstance(path, (str, Path)) else list(path)
        if not files:
            raise GrammarError("at least one grammar file is required")
        if len(files) == 1:
            grammar = load_bnf(files[0], start_symbol)
            english_path = Path(files[0]).with_name("simple_english.bnf")
            comment_parser = None
            if any(rule.lhs == "block_comment" for rule in grammar.productions) and english_path.is_file():
                english = load_bnf(english_path)
                comment_parser = cls(english, prose_parser=cls._technical_prose_parser(english))
            return cls(
                grammar, comment_parser=comment_parser,
                prose_parser=cls._technical_prose_parser(grammar),
            )

        grammars = [load_bnf(path) for path in files]
        definitions = [{rule.lhs for rule in grammar.productions} for grammar in grammars]
        counts = Counter(name for names in definitions for name in names)
        used_names = set(counts)

        def unused_name(base: str) -> str:
            name = base
            while name in used_names:
                name = "_" + name
            used_names.add(name)
            return name

        combined_start = unused_name("grammar_start")
        entry_rules = []
        productions = []
        for index, (grammar, names) in enumerate(zip(grammars, definitions)):
            renamed = {
                name: unused_name(f"grammar_{index}_{name}")
                for name in sorted(names)
                if counts[name] > 1
            }
            entry = start_symbol if start_symbol is not None else grammar.start_symbol
            if entry in names:
                entry_rules.append(Production(
                    combined_start, (Symbol(renamed.get(entry, entry), terminal=False),)
                ))
            for rule in grammar.productions:
                rhs = tuple(
                    replace(symbol, name=renamed[symbol.name], alias=symbol.alias or symbol.name)
                    if not symbol.terminal and symbol.name in renamed else symbol
                    for symbol in rule.rhs
                )
                productions.append(replace(rule, lhs=renamed.get(rule.lhs, rule.lhs), rhs=rhs))
        if not entry_rules:
            raise GrammarError(f"start symbol {start_symbol!r} has no production")
        english = next((grammar for grammar in grammars if grammar.start_symbol == "sentence"), None)
        prose_parser = cls._technical_prose_parser(english)
        comment_parser = None
        if "block_comment" in counts and english is not None:
            comment_parser = cls(english, prose_parser=prose_parser)
        combined = Grammar(tuple(entry_rules + productions), combined_start)
        return cls(
            combined, comment_parser=comment_parser,
            prose_parser=prose_parser if start_symbol in (None, "sentence") else None,
        )

    def parse(self, source: str) -> ParseForest:
        try:
            return self._parse(source)
        except ParseError as primary_error:
            if self._prose_parser is None:
                raise
            try:
                forest = self._prose_parser._parse(source)
            except ParseError as prose_error:
                if prose_error.expected_at_eof:
                    expected = tuple(dict.fromkeys(primary_error.expected_at_eof + prose_error.expected_at_eof))
                    raise ParseError(str(prose_error), expected) from prose_error
                raise primary_error from None
            return replace(forest, start_symbol=self.grammar.start_symbol)

    def parse_cpp_excerpt(self, source: str, *, language: str = "cpp") -> Tree:
        """Parse C or C++ source with explicit recovery nodes."""
        from .cpp_recovery import recover_cpp_tree

        tree = recover_cpp_tree(source, self._comment_parser, language=language)
        return _annotate_tree(tree, source)

    def parse_source_excerpt(self, source: str, *, language: str) -> Tree:
        """Parse Python or Rust source into a Tree-sitter syntax tree."""
        from .tree_sitter_recovery import recover_source_tree

        return recover_source_tree(source, language=language)

    def _parse(self, source: str) -> ParseForest:
        try:
            root = self._parser.parse(source)
        except UnexpectedEOF as exc:
            expected = tuple(dict.fromkeys(self._terminals[name] for name in exc.expected))
            raise ParseError("input ended before the grammar matched", expected) from exc
        except UnexpectedInput as exc:
            location = f"line {exc.line}, column {exc.column}"
            raise ParseError(f"input does not match the grammar at {location}") from exc
        return ParseForest(
            root,
            self.grammar.start_symbol,
            source,
            self._rule_names,
            self._production_names,
            self._callbacks,
            self._comment_parser,
        )
