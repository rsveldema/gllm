# GLLM prototype

This prototype currently has a BNF grammar loader/parser and a PyTorch model
for message passing over fixed, labeled graph edges. Starter grammars for
simple English and a small C++ subset are in `grammars/`.

## BNF parser

The grammar file uses one production per line. Non-terminals can be bare names
or enclosed in angle brackets, quoted strings are literal terminals, and `|`
separates alternatives. An empty right-hand side or `ε` denotes epsilon. The
first left-hand side is the default start symbol.

```bnf
<expression> ::= <expression> "+" <expression> | <expression> "*" <expression> | "n"
```

```python
from gllm import GrammarParser

parser = GrammarParser.from_file("grammars/ambiguous_expression.bnf")
forest = parser.parse("n + n * n")
tree = forest.to_ambiguous_tree()
```

The parser uses Earley parsing and retains ambiguity in a packed parse forest.
`forest.root` is the packed forest; `to_ambiguous_tree()` expands it into a
tree containing `_ambig` nodes, which can be much larger for highly ambiguous
inputs. Grammars support quoted literal terminals and regex terminals written
as `/pattern/`; whitespace is ignored between matched tokens.

The starter English grammar uses a small explicit vocabulary. The C++ grammar
covers common declarations, templates, control flow, and expressions used in
the algorithm examples. It recognizes comments at declaration and statement
boundaries and supports common preprocessor directives. It covers a subset of
C++ and does not expand macros or compile the source.

Production attributes use child aliases, synthesized attributes, and `edge`
annotations. An edge can have an optional fixed probability, and `$child.attr`
uses an attribute value as its relation name. These are grammar-specified
weights, not learned or calibrated probabilities. `to_relations()` returns
typed edges whose endpoints are the referenced parse-tree nodes or tokens;
`source_text` and `target_text` provide their text. Ambiguous parses require an
explicit choice:

```bnf
clause ::= subject:noun_phrase predicate:verb_phrase { head=predicate.head; edge(agent, predicate.head, subject.head) }
sentence ::= main:clause "as" subordinate:clause { edge($subordinate.predicate, subordinate.object, main.target, 0.9); edge($subordinate.predicate, subordinate.object, main.subject, 0.1) }
```

```python
from pathlib import Path
from gllm import GrammarParser

english = GrammarParser.from_file("grammars/simple_english.bnf")
forest = english.parse(
    Path("tests/examples/english_relations.txt").read_text(encoding="utf-8")
)
edges = forest.to_relations()
```

For an ambiguous grammar, pass `resolve_ambiguity=True` to `to_relations()` to
use one resolved parse. In the example, the English grammar emits weighted
candidate readings `reading(book, John, 0.9)` and `reading(book, dog, 0.1)`.
These fixed weights demonstrate how to express ambiguity; they are not inferred
from the sentence.

```python
english = GrammarParser.from_file("grammars/simple_english.bnf")
english.parse("the curious child reads a book")

cpp = GrammarParser.from_file("grammars/cpp_subset.bnf")
cpp.parse("#include <iostream>\nclass Box { public: int size; };\nint main() { return 0; }")
```

## Graph model

Edges are directed from source to destination. Pass them as a mapping from
integer relation IDs to `torch.long` tensors shaped `[2, num_edges]`. Messages
flow from each source node to its destination. For a masked-node objective,
use a designated mask token in `node_ids` and compute cross-entropy only at the
masked node positions. `train.py` converts annotated parse trees into
parent/child, sibling, and grammar-defined relation edges; weighted grammar
relations scale their messages.

## Training

Pass a grammar and parseable corpus files (or directories) to `train.py`.
Each `.txt` file is treated as one sentence per non-empty line; other files
are parsed as one document each. At least two documents are required for the
held-out validation split.

```bash
./train_single_example.sh
```

`train_single_example.sh` runs the starter English examples without requiring
arguments. For a different corpus or grammar, invoke `train.py` directly with
the desired CLI options.

Training starts from scratch with the design defaults (128 hidden dimensions,
4 layers, 0.1 dropout), masks nodes for prediction, and stops after three
validation checks without a 0.5% improvement. It saves the best model and a
JSON report of validation loss grouped by parent rule and relation, including
the highest-loss nodes. Grammar mutation is not automatic: use the report to
refine the grammar, then rerun training with the updated grammar.

To try next-word prediction with a saved checkpoint, run:

```bash
uv run --no-sync python cli.py checkpoints/english-demo.pt
```

Enter a sentence prefix such as `the curious child reads a`. Enter `/quit` or
press Ctrl+D to exit. If the checkpoint's grammar has moved, pass
`--grammar path/to/grammar.bnf`.

The CLI searches for short grammatical completions using words from the
checkpoint vocabulary. It masks the unseen tokens and uses the model's score
for the first masked word. Prediction depends on the grammar, vocabulary, and
the bounded completion search.

To run separate models against the compatible files under `curriculum/`, use:

```bash
./train_curriculum.sh
```

It checks the two starter English examples and the curriculum `.txt` files
against the starter English grammar. It checks `.cpp` and `.c` files against the
C++ subset grammar. It reports and skips samples the grammars cannot parse and
files with unsupported extensions. Set
`TRAIN_EPOCHS` or `TRAIN_DEVICE` to override the default training settings
without command-line arguments.

For a CPU-only setup, install PyTorch first, then the project and run its tests:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
./run_tests.sh
```

For GPU support, install the PyTorch build matching your CUDA setup instead.
