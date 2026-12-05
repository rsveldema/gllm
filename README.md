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

The English grammar first tries the starter rules. Its technical prose rules
accept open-class terms in noun phrases and use explicit rules for predicates,
clause attachments, and punctuation. The C++ grammar
covers common declarations, templates, control flow, and expressions used in
the algorithm examples. It recognizes comments at declaration and statement
boundaries and supports common preprocessor directives. Recognized `/* ... */`
comments are parsed with the English grammar when it is available. Parsed
sentences contribute their nodes and relations to the C/C++ tree, and unmatched
prose stays as comment text. The C++ subset does not expand macros or compile
the source.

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

Set the input files or directories under `data` and the allowed suffixes
under `data_extensions` in `configs/train-config.json`. The same config uses
`output` for the best-model checkpoint and `omitted_log` for the skipped-sample
log. Set `omitted_log` to `null` to disable the log. Relative paths are resolved
from the repository root.
Each `.txt` file is treated as one sentence per non-empty line; other files
are parsed as one document each. At least two documents are required for the
held-out validation split.

```bash
./train_single_example.sh
```

`train_single_example.sh` uses `configs/train-single-example.json` and writes
`checkpoints/english-demo.pt`. To run another corpus, use
`train.py --config path/to/overrides.json` to override the default config.

Training starts from scratch. `configs/train-config.json` sets the default layer
count, hidden features per node, and maximum epochs. The flags `--layers`,
`--hidden-dim`, and `--epochs` override those values for a direct `train.py`
invocation. Training uses 0.1 dropout by default, masks nodes for prediction,
and stops after three
validation checks without a 0.5% improvement. It saves the best model and a
JSON report of validation loss grouped by parent rule and relation, including
the highest-loss nodes. Grammar mutation is not automatic: use the report to
refine the grammar, then rerun training with the updated grammar.

Training also writes a `*.metrics.csv` log next to the checkpoint and adds a row
after each completed epoch. It records elapsed time, epoch duration, loss,
masked-node perplexity, validation accuracy, and the learning rate used for
that epoch. Perplexity is the exponential of mean cross-entropy over masked
nodes, including grammar-rule nodes.

The trainer also saves `checkpoint-<UTC timestamp>.pt` snapshots beside the
best-model checkpoint. The `checkpoint_interval_seconds` setting in
`configs/train-config.json` defaults to 60. Snapshots are written at the next
completed training step or validation pass after the interval expires. Only
the three most recent timestamped snapshots are retained in the output directory.

```bash
python visualize.py checkpoints/curriculum.metrics.csv
```

This opens the Matplotlib report in a desktop window. If your Python has no
GUI toolkit, install the project's Qt extra with `python -m pip install -e '.[gui]'`.
Pass `--output checkpoints/curriculum.metrics.png` to export the plot on a
headless machine, or `--x-axis elapsed_seconds` to plot against elapsed time.
For the starter examples, pass `checkpoints/english-demo.metrics.csv` instead.

To try next-word prediction with a saved checkpoint, run:

```bash
uv run --no-sync python cli.py checkpoints/curriculum.pt
```

Enter a sentence prefix such as `the curious child reads a`. Enter `/quit` or
press Ctrl+D to exit. If the checkpoint's grammar has moved, pass
`--grammar path/to/grammar.bnf`.

The CLI searches for short grammatical completions using words from the
checkpoint vocabulary. It masks the unseen tokens and uses the model's score
for the first masked word. Prediction depends on the grammar, vocabulary, and
the bounded completion search.

To train one model from the BNF files listed in `configs/train-config.json`
and compatible curriculum samples, run:

```bash
./train_curriculum.sh
./cli.sh
```

The trainer uses the starter examples and curriculum `.txt`, `.cpp`, and `.c`
files. Each run refreshes `checkpoints/curriculum-omitted.log` with every skipped
file and rejected sample, including line numbers for text samples. The trainer saves the grammar list in
`checkpoints/curriculum.pt`, which the no-argument launcher opens.
Set `device` in the config to `auto`, `cpu`, or `cuda`. The
`skip_unparseable` setting controls whether parsing errors are logged and
skipped or stop training.
The `excluded_dirs` list in `configs/train-config.json` controls which
directories are skipped. Relative paths are resolved from the repository root.
Parsed graphs and rejected samples are cached per source file in
`checkpoints/parse-cache/`. Changes to a source file invalidate that entry.
When the parser or a grammar changes, the next run removes the old entries
for that grammar selection before parsing. Delete the cache directory to
force a fresh parse.
The `parse_workers` setting in `configs/train-config.json` defaults to four CPU
processes. Set it to one for serial parsing, or override it with
`train.py --parse-workers`.
To supply
grammar files explicitly, pass a list to `GrammarParser.from_file` or give
`train.py --grammar` multiple paths.

For a CPU-only setup, install PyTorch first, then the project and run its tests:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
./run_tests.sh
```

For GPU support, install the PyTorch build matching your CUDA setup instead.
