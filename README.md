# GLLM prototype

This prototype currently has a BNF grammar loader/parser and a PyTorch model
for message passing over fixed, labeled graph edges. Starter grammars for
English, a C++ subset, and math equations with prose are in `grammars/`.
Python and Rust source files use the corresponding Tree-sitter language
grammars.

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
prose stays as comment text. A block comment or documentation line directly
above a declaration contributes `documents` and `documented_by` edges.
Exact identifier mentions in comments contribute `mentions_symbol` and
`mentioned_in` edges when a declaration can be resolved in the same file.
Resolution uses the nearest scope and skips ambiguous names. The C++ subset
does not expand macros or compile the source.
Python `.py` and Rust `.rs` files use the `tree-sitter-python` and
`tree-sitter-rust` grammars. Their language-prefixed syntax trees preserve
source token positions, common control-flow and operand relations, and
explicit error or missing nodes.
The `cpp_excerpt_files` config setting selects sources such as the split
LLVM/BOLT files under `curriculum/large/llvm/`, the Effective C++ examples
under `curriculum/comments/effectivecpp/`, and the systems files for
Tree-sitter recovery. The trainer uses the C grammar for
`.c` files and the C++ grammar for `.cpp` files. Recognized code and English
comments stay in the graph, while unrecoverable syntax and missing tokens are
marked as `cpp_error` and `cpp_missing` nodes.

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
held-out validation split. Python and Rust files are parsed with Tree-sitter
and included by the default `.py` and `.rs` suffix settings.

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

When early stopping detects a plateau, the trainer writes `*.plateau.json`
beside the checkpoint. It ranks parent grammar rules by mean masked-node
validation loss at the stopping epoch and includes sample counts and
high-loss examples.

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

### Grounded questions about C++ code

The default curriculum trains masked-node prediction and answer selection
together in one checkpoint. It loads the JSONL files under `curriculum_qa`
through the `qa_data` setting. Set `qa_data` to an empty list in an override
config to run masked-node training alone.
Each C++ record contains source in `context` and a list of `questions`, each
with a `question` and its labeled `answer`. Validation holds out entire QA
contexts. The metrics CSV reports QA loss and validation accuracy
separately. Checkpoint selection uses the sum of the two validation losses.

```bash
./train_curriculum.sh
uv run --no-sync python cli.py checkpoints/curriculum.pt --context source.cpp
```

Ask `Which function returns int?` or `Which function takes int?`. The question
and supplied source file form one graph, and the model selects a function
name from that source. This profile starts with named C++ function definitions
and named parameters with a simple type such as `int` or `bool`. Use
`--question 'Which function returns int?'` to ask once and exit.
Previously parsed files and earlier questions are outside the current graph.

Ask `Parallelize foo using OpenMP` to print the source with
`#pragma omp parallel for` above the selected loop. The OpenMP QA examples
in `curriculum_qa/openmp.jsonl` label the answer as the one-based position
among the named function's top-level `for` loops. The C++ curriculum also
includes source examples with the directive already in place.

The refactoring currently covers loops shaped like
`for (int i = 0; i < N; i++) { data[i]++; }`. The edit assumes an ordinary
array or pointer to numeric elements with distinct, writable slots and a
stable bound. Build the result with OpenMP enabled, for example with
`g++ -fopenmp`.

### Math questions

Ask a math question in `./cli.sh` or pass it to `cli.py --question`.
Math questions use the arithmetic and geometry grammar and can be answered
without a source file. Example training targets include:

- `What is 2 + 3 * 4?` → `14`
- `Solve for x: 2x + 5 = 17` → `x = 6`
- `What is the area of a triangle with base 6 and height 4?` → `12`

The math grammar covers arithmetic, one-variable linear equations, side and
angle counts, interior angle sums, and specified dimensions for common shapes.
Math question–answer examples live in `curriculum_qa/math.jsonl`. Training
masks the labeled answer tokens so the model learns to predict them from each
question. The CLI generates answer tokens from the trained checkpoint; it
does not calculate answers with formulas. Answer quality depends on the
training data and checkpoint.

The addition and multiplication examples in `curriculum/math/commutativity.txt`
use the logic grammar to link swapped operands.

### Physics curriculum

`curriculum/physics.txt` covers mass, weight, velocity, acceleration, and
unit conversions. The grammar links amounts to units, units to the quantities
they measure, and formulas to their operands. It distinguishes exact
conversions from approximations.
Supervised questions in `curriculum_qa/physics.jsonl` ask about units and
formula results, grounded in the physics statements used as context.

### Logic curriculum

`curriculum/logic.txt` trains on transitive classifications and universal rules. A universal
rule can apply to a particular member or carry through a chain of categories.
Universal predicate examples include `for-all P: f(P)` and categories with
several shared traits, such as rectangles with four sides and four right angles.
Existential examples include `exists N: is_prime(N)` and “Some rectangles
have four equal sides.”
Category and group examples cover inclusion, overlap, disjointness,
membership, and properties that hold for all or some group members.
Categorical syllogisms combine universal classifications with existential
premises, such as “Every X is a Y. Some Z’s are X’s. Therefore Some Z’s are Y’s.”
Implication chains connect successive premises and derive either an
end-to-end conditional or a conclusion from a given fact.
Propositional examples also represent conjunction (`and`), disjunction (`or`),
exclusive disjunction (`xor`), and conditional implications.
Non-contradiction and excluded middle examples cover a proposition and its
negation. They show that the two cannot both hold and that at least one holds.
The logic grammar gives premises and conclusions explicit graph edges and
links the corresponding term positions. The default trainer uses these
examples for masked-node prediction.

For supervised logic QA, `curriculum_qa/logic.jsonl` asks the model which of
two named propositions follows from the given proposition. Each context
contains implication rules, with a second chain providing a distractor. For
answering, the graph follows the directed implication edges and requires
exactly one choice to be reachable. For example, put these premises in
`premises.txt`:

```text
If P holds then Q holds.
If Q holds then R holds.
If X holds then Y holds.
```

Train with `./train_curriculum.sh`, then ask:

```bash
uv run --no-sync python cli.py checkpoints/curriculum.pt --context premises.txt \
  --question 'Which follows from P, R or Y?'
```

### Tool calls

With `clang-format` on your PATH, ask “call clang format to format the example.”
The CLI formats the supplied C++ file using LLVM style and prints the result.

```bash
uv run --no-sync python cli.py checkpoints/curriculum.pt --context source.cpp \
  --question 'call clang format to format the example'
```

The equivalent tagged call is
`<tool>{"name":"clang_format","arguments":{}}</tool>`. The CLI also accepts
`parallelize_openmp` with a `function` argument.

`grep`, `find`, and `python` operate on repository-relative paths and do not
require `--context`. `grep` takes a Python regular-expression `pattern` and an
optional `path`; `find` takes a filename glob in `name` and an optional `path`.
Both search tools skip `.git`, `.venv`, `__pycache__`, `.pytest_cache`, and
`checkpoints`, and return at most 100 results. `grep` reports when it skips
non-UTF-8 files.

Natural-language requests also route directly: `git status --short` calls the
read-only Git tool; “Does this project use PyTorch?” searches with `grep`; and
“Does the project contain Java code?” searches for `*.java` with `find`. The
Git tool accepts read-only `status`, `diff`, `log`, `show`, `branch`, and
`ls-files` commands, with a restricted set of options. The
`curriculum_qa/tool_routing.jsonl` examples train these request-to-tool-call
patterns as masked tool-call answers.

```bash
uv run --no-sync python cli.py checkpoints/curriculum.pt \
  --question '<tool>{"name":"grep","arguments":{"pattern":"TODO","path":"src"}}</tool>'
uv run --no-sync python cli.py checkpoints/curriculum.pt \
  --question '<tool>{"name":"find","arguments":{"name":"*.py","path":"src"}}</tool>'
```

The `python` tool takes a `.py` file path under the repository root and runs it
with the current Python interpreter, from the repository root, with a 30-second
timeout. It does not invoke a shell; the script still runs with the current
user's permissions, so only run trusted scripts.

```bash
uv run --no-sync python cli.py checkpoints/curriculum.pt \
  --question '<tool>{"name":"python","arguments":{"path":"scripts/report.py"}}</tool>'
```

To train one model from the BNF files listed in `configs/train-config.json`
and compatible curriculum samples, run:

```bash
./train_curriculum.sh
./cli.sh
```

The trainer parses each nonblank line in a `.txt` file as its own sample. It
parses each `.md`, `.cpp`, and `.c` file as one sample. The worked long
division, addition, and multiplication examples use `.md` files, and the
math grammar links each step to the next within each file.
For prose such as the `curriculum/english/explain-*.md` files, the trainer can
parse individual lines and link adjacent sentences in a single document graph.

Each run refreshes `checkpoints/curriculum-omitted.log` with every skipped
file and rejected sample, including line numbers for `.txt` samples. The trainer saves the grammar list in
`checkpoints/curriculum.pt`, which the no-argument launcher opens.
Set `device` in the config to `auto`, `cpu`, or `cuda`. The
`skip_unparseable` setting controls whether parsing errors are logged and
skipped or stop training.
The `excluded_dirs` list in `configs/train-config.json` controls which
directories are skipped. Relative paths are resolved from the repository root.
Parsed graphs and rejected samples are cached per source file in
`checkpoints/parse-cache/<grammar-checksum>/`. The trainer computes the
checksum from the ordered grammar files before building the parser.
Changes to a source file invalidate that entry.
Each run removes all other checksum directories before parsing. Parser
changes also invalidate entries in the current directory. Delete the cache
directory to force a fresh parse.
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
