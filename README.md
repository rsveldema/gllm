# GLLM prototype

This prototype currently has a BNF grammar loader/parser and a PyTorch model
for message passing over fixed, labeled graph edges. Starter grammars for
English, JSON, a C++ subset, and math equations with prose are in `grammars/`.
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

The parser uses a Bison-generated GLR binary and retains ambiguity in a packed parse forest.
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
Normal Tree-sitter parsing and recovery share named-field relations for C,
C++, Python, and Rust. They connect visible endpoints for operations such as
calls, assignments, arithmetic operands, and control flow.
Resolution uses the nearest scope and skips ambiguous names. The C++ subset
does not expand macros or compile the source.
Python `.py` and Rust `.rs` files use the `tree-sitter-python` and
`tree-sitter-rust` grammars. Their language-prefixed syntax trees preserve
source token positions, common control-flow and operand relations, and
explicit error or missing nodes.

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

json_parser = GrammarParser.from_file("grammars/json.bnf")
json_parser.parse('{"name": "GLLM", "values": [1, true, null]}')
```

GNU Make, Bison, and a C++17 compiler (`g++`) are required to build the parser
binaries. On first use the trainer writes the resolved BNF input as `grammar.json`
and generates a Makefile under `build/bison/<hash>/`. Make creates a local
`build/` directory and builds `grammar.y`, `grammar.cpp`, and `parser` in
dependency order. The repository's entire `build/` tree is ignored by Git.
To prebuild the parsers, run `python -m gllm.generate_bison`. Python consumes a
JSON forest from each process and attaches the grammar attributes and relations.

## Graph model

Run `python benchmarks/english_bison.py --samples 48` to compare the production
Bison backend with a benchmark-only Lark reference on addition and multiplication
prose. The benchmark includes lexical matching, JSON transfer for Bison, and
grammar annotation. It also reports recognition and production-tree agreement.

Edges are directed from source to destination. Pass them as a mapping from
integer relation IDs to `torch.long` tensors shaped `[2, num_edges]`. Messages
flow from each source node to its destination. For a masked-node objective,
use a designated mask token in `node_ids` and compute cross-entropy only at the
masked node positions. The completion trainer uses forward-only edges so
answer tokens can inform later predictions.

## Training

Set the input files or directories under `data` and the allowed suffixes
under `data_extensions` in `configs/train-config.json`. The same config uses
`output` for the best-model checkpoint and `omitted_log` for the skipped-sample
log. Set `omitted_log` to `null` to disable the log. Relative paths are resolved
from the repository root.
Nonempty `.txt` lines and source documents become JSONL completion records in
memory. The trainer uses `grammars/json.bnf` to parse `.json` documents.
The only training objective is predicting the next token in the
`answer` field, including the end-of-answer marker. At least two groups
are needed for the train and validation split.

```bash
./train_single_example.sh
```

`train_single_example.sh` uses `configs/train-single-example.json` and writes
`checkpoints/english-demo.pt`. To run another corpus, use
`train.py --config path/to/overrides.json` to override the default config.

Training starts from scratch unless `base_checkpoint` names an existing model. When a base is
used, its weights, BPE tokenizer, vocabulary, relations, width, and depth are reused exactly;
new topic labels and relations map to the checkpoint's unknown entries. This keeps independently
fine-tuned checkpoints tensor-compatible for merging. `configs/train-config.json` sets the default layer
count, hidden features per node, and maximum epochs. The flags `--layers`,
`--hidden-dim`, and `--epochs` override those values for a direct `train.py`
invocation. Training uses 0.1 dropout by default, masks answer prediction slots,
and stops after three
validation checks without a 0.5% improvement. It saves the best model and a
JSON report of validation loss grouped by parent rule and relation, including
the highest-loss answer tokens.

When early stopping detects a plateau, the trainer writes `*.plateau.json`
beside the checkpoint. It ranks parent grammar rules by mean masked-node
validation loss at the stopping epoch and includes sample counts and
high-loss examples.

Training also writes a `*.metrics.csv` log next to the checkpoint and adds a row
after each completed epoch. It records elapsed time, epoch duration, loss,
answer-token perplexity, validation accuracy, and the learning rate used for
that epoch. Perplexity is the exponential of mean answer-token cross-entropy.
The CSV also records training and validation loss and target counts for
document completion and QA separately, plus validation accuracy for each.
Loss is averaged per target token, including repeats from workload balancing.
A workload with zero targets has empty loss and accuracy fields.

The trainer saves `<output filename>.resume-<UTC timestamp>.pt` snapshots
after each validation pass and after a completed batch when the checkpoint
interval expires. The default interval is 60 seconds. The trainer keeps the
three newest snapshots for each configured output filename.

Run `./continue_curriculum.sh` (with the same `--config`, if used) to
resume from the latest snapshot. It restores the optimizer, scheduler,
precision scaler, random state, and completed batch and metric history.
`--epochs` sets the total epoch limit, including completed epochs. The
corpus, device type, and model and training settings must match. You can
change the epoch limit, patience, and checkpoint interval. Older weights-only
checkpoints can still be scored, but lack the state required to resume.

```bash
python visualize.py checkpoints/curriculum.metrics.csv
```

This opens the Matplotlib report in a desktop window, with separate
training and validation loss panels for document completion and QA.
The validation accuracy panel shows a separate answer-token accuracy curve
for each workload. A workload with no validation targets has a gap.
If your Python has no
GUI toolkit, install the project's Qt extra with `python -m pip install -e '.[gui]'`.
Pass `--output checkpoints/curriculum.metrics.png` to export the plot on a
headless machine, or `--x-axis elapsed_seconds` to plot against elapsed time.
For the starter examples, pass `checkpoints/english-demo.metrics.csv` instead.

To try next-word prediction with a saved checkpoint, run:

```bash
uv run --no-sync python cli.py checkpoints/curriculum.pt
```

The CLI parses a JSONL record and extends its answer one byte-level BPE token
at a time. The trainer learns merges from training answers after the split and
stores them in the checkpoint. All 256 bytes are available, so held-out
identifiers, whitespace, and Unicode remain representable. Context and
questions use the same subword vocabulary alongside their grammar nodes.
Grammar parsing uses the original text or the decoded answer prefix.
The answer graph connects each prediction to the previous eight visible tokens.
Their shared relation rotates messages by relative token distance. Grammar and
other graph edges retain their usual weighted aggregation. Checkpoints
from before this graph change require retraining, including the shared base.
It adds syntax trees for context entries and the question, and parses visible
answer prefixes and completed fragments during generation. Tree-sitter parses
JSON, prose, mathematical expressions, and code. For English spans that match
`grammars/simple_english.bnf`, the model also receives parts of speech, phrase
nodes, the exact production used at each node, and the grammar's annotated
relations. Other valid Markdown spans keep their Tree-sitter structure. A complete
context entry, question, or answer that cannot be parsed raises an error.
While an answer is still being generated, only successfully parsed portions
contribute syntax features.
In an interactive session, each completed question and answer is included
in the next record's `context`. Enter `/quit` or press Ctrl+D to exit.
The CLI appends model input records, selected output tokens, completions, and
tool requests and results to `cli.log` in the working directory. The log can
contain full prompts, conversation history, and context file contents.

### Grounded questions

Pass a context file and a question. The CLI puts the file contents in the
JSONL `context` array as a `text`, `code`, or `json` entry, based on the file extension.
JSON context files use `grammars/json.bnf`.
The prompt goes in `question`. Each prior question and answer is appended as
an `exchange` entry. Related examples that share a context stay together in
the train or validation split.

```json
{"context":[{"type":"code","text":"int x = 1;"},{"type":"exchange","question":"Which variable?","answer":"x"}],"question":"What is its initial value?","answer":"1"}
```

```bash
uv run --no-sync python cli.py checkpoints/curriculum.pt --context source.cpp \
  --question 'Which function returns int?'
```

OpenMP examples train the model to emit a loop number as text.

### Math questions

Ask a math question in `./cli.sh` or pass it to `cli.py --question`.
Math questions can be answered without a source file. Example training targets include:

- `What is 2 + 3 * 4?` → `14`
- `Solve for x: 2x + 5 = 17` → `x = 6`
- `What is the area of a triangle with base 6 and height 4?` → `12`

Math question–answer examples live in `curriculum_qa/math.jsonl`; the
`curriculum_qa/arithmetic_addition.jsonl` file adds every ordered pair of
single-digit addends, with both punctuation forms and no context, irrelevant
prose context, or unrelated numeric context. The same sums are used in each.
`curriculum_qa/arithmetic_multidigit_addition.jsonl` and
`curriculum_qa/arithmetic_multidigit_multiplication.jsonl` each contain 240
distinct operand pairs, with a direct answer and a worked solution per pair.
Addition covers carry and no-carry cases across operand widths. Multiplication
shows partial products by place value. The arithmetic scoring pairs and their
reversed forms are excluded from both files.
The trainer keeps direct and worked requests for the same operand pair in one
train or validation group, including reordered operands and equivalent operator spellings.
For recognized two-operand addition and multiplication questions, training and
inference rewrite each operand of up to ten digits into reserved Unicode input
tokens. The token for digit `d` at decimal place `p` is `U+E000 + 10*p + d`,
so 42 becomes U+E00E followed by U+E002. The tokenizer keeps each symbol atomic
and the graph uses its ordinary question edges. Original text drives syntax
parsing, and generated answers use the ordinary byte-level vocabulary.
Checkpoints from before this input representation require retraining.
`curriculum_qa/context_recall.jsonl` contains multi-turn variable assignments,
unique irrelevant statements, and follow-up lookups. Numeric assignments use
addition; string assignments use concatenation.
Training and the CLI use the Tree-sitter JSON grammar to parse a record
containing the context, question, and answer prefix. Standalone questions use
`"context":[]`.
At inference the answer prefix starts empty. The
model predicts the next answer token or stops. All training steps from one
question stay in the same split. The grammar constrains the record format,
so question text can use arbitrary wording. Answer quality depends on the
examples and checkpoint.

Score a checkpoint on arithmetic and read-only tool calling with:

```bash
./score.sh checkpoints/focused_merged.pt --count 5
```

By default, the pytest scorer uses `checkpoints/curriculum.pt` and scores the
first ten questions in `tests/score_questions.jsonl`. Use `--checkpoint`,
`--count`, or `--questions` to change those defaults. Each question becomes
one JUnit testcase. Wrong answers and CLI errors fail the test and make the
suite exit nonzero. The report also includes ten separately named tool-calling
cases that check the exact tool and arguments and require successful execution.
`--count` limits arithmetic questions only.
The report goes to `checkpoints/score.junit.xml` by
default. Pass `--junitxml=PATH` to choose another location.
Each scoring run also writes `checkpoints/score.trace.jsonl`. It includes
case IDs, model input records and answer-prefix token IDs, each predicted
token, raw completions, and CLI or tool results. The trace is replaced on
each run. Use `--score-log PATH` to keep it at a different location.

Run `./score_experts.sh` to score the focused checkpoints per topic. Math and
tool use each have ten cases. Logic, coding, and physics each have five exact-answer
QA cases. Reports and traces go to `checkpoints/score-<expert>.junit.xml` and
`checkpoints/score-<expert>.trace.jsonl`. The launcher runs all available suites
and exits nonzero if any case fails or a checkpoint is missing.

The records in `curriculum_qa/squad_reading.jsonl` come from the training split
of [SQuAD v1.1](https://huggingface.co/datasets/rajpurkar/squad) by Pranav
Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang. This subset is
licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The records were converted to the repository's JSONL schema using the first
annotated answer. This subset contains only ASCII text, and some questions
were copyedited for spelling, clarity, or agreement with the passage. The
source Wikipedia passages and original question IDs are listed below.

- [Human Development Index](https://en.wikipedia.org/wiki/Human_Development_Index) · `56de2c7c4396321400ee2625`, `56de2c7c4396321400ee2626`
- [Arena Football League](https://en.wikipedia.org/wiki/Arena_Football_League) · `56e67802de9d371400067ea2`, `56e67802de9d371400067ea3`
- [Hanover](https://en.wikipedia.org/wiki/Hanover) · `5709f59f4103511400d594c4`, `5709f59f4103511400d594c5`
- [Buckingham Palace](https://en.wikipedia.org/wiki/Buckingham_Palace) · `5725bed7ec44d21400f3d4af`, `5725bed7ec44d21400f3d4b0`
- [Law of the United States](https://en.wikipedia.org/wiki/Law_of_the_United_States) · `572665dff1498d1400e8de44`, `572665dff1498d1400e8de45`
- [Bermuda](https://en.wikipedia.org/wiki/Bermuda) · `5726bd08dd62a815002e8eda`, `5726bd08dd62a815002e8edb`
- [Philadelphia](https://en.wikipedia.org/wiki/Philadelphia) · `572a8d2834ae481900deab79`, `572a8d2834ae481900deab7a`
- [The Times](https://en.wikipedia.org/wiki/The_Times) · `5705ef7375f01819005e779f`, `5705ef7375f01819005e77a0`
- [List of numbered streets in Manhattan](https://en.wikipedia.org/wiki/List_of_numbered_streets_in_Manhattan) · `56f9429c9b226e1400dd12da`, `56f9429c9b226e1400dd12db`
- [BBC Television](https://en.wikipedia.org/wiki/BBC_Television) · `56de61a3cffd8e1900b4b838`, `56de61a3cffd8e1900b4b83a`
- [New York City](https://en.wikipedia.org/wiki/New_York_City) · `56d005d9234ae51400d9c283`, `56d005d9234ae51400d9c284`
- [Paper](https://en.wikipedia.org/wiki/Paper) · `56e763f737bdd419002c3f2d`, `56e763f737bdd419002c3f2e`
- [Royal Institute of British Architects](https://en.wikipedia.org/wiki/Royal_Institute_of_British_Architects) · `56e77bc037bdd419002c4018`, `56e77bc037bdd419002c4019`
- [Saint Helena](https://en.wikipedia.org/wiki/Saint_Helena) · `56e067e7231d4119001ac0af`, `56e067e7231d4119001ac0b0`
- [2008 Summer Olympics torch relay](https://en.wikipedia.org/wiki/2008_Summer_Olympics_torch_relay) · `56d9670fdc89441400fdb3f8`, `56db2ce6e7c41114004b4ec0`
- [Bird migration](https://en.wikipedia.org/wiki/Bird_migration) · `5705fae575f01819005e7817`, `5705fae575f01819005e7818`
- [Szlachta](https://en.wikipedia.org/wiki/Szlachta) · `56f803c3a6d7ea1400e17382`, `56f803c3a6d7ea1400e17383`
- [Hydrogen](https://en.wikipedia.org/wiki/Hydrogen) · `56e0b0667aa994140058e6a6`, `56e0b0667aa994140058e6a7`
- [Marshall Islands](https://en.wikipedia.org/wiki/Marshall_Islands) · `56f977939b226e1400dd1480`, `56f977939b226e1400dd1481`
- [Dog](https://en.wikipedia.org/wiki/Dog) · `56d47d7d2ccc5a1400d8314e`, `56d99788dc89441400fdb580`
- [Genome](https://en.wikipedia.org/wiki/Genome) · `56dc604614d3a41400c2683b`, `56dc604614d3a41400c2683c`
- [Guinea-Bissau](https://en.wikipedia.org/wiki/Guinea-Bissau) · `56f8eee09e9bad19000a0722`, `56f8eee09e9bad19000a0725`
- [Estonian language](https://en.wikipedia.org/wiki/Estonian_language) · `56e3bca239bdeb14003478e2`, `56e3bca239bdeb14003478e3`
- [Architecture](https://en.wikipedia.org/wiki/Architecture) · `56e48f5d39bdeb140034799d`, `56e48f5d39bdeb140034799e`
- [Sony Music Entertainment](https://en.wikipedia.org/wiki/Sony_Music_Entertainment) · `56df24ce3277331400b4d9a5`, `56df24ce3277331400b4d9a6`
- [Wood](https://en.wikipedia.org/wiki/Wood) · `56fa43e9f34c681400b0c043`, `56fa43e9f34c681400b0c044`
- [Southampton](https://en.wikipedia.org/wiki/Southampton) · `56f8c9c59e9bad19000a04ea`, `56f8c9c59e9bad19000a04eb`
- [Comprehensive school](https://en.wikipedia.org/wiki/Comprehensive_school) · `56dc7e9a14d3a41400c26927`, `56dc7e9a14d3a41400c26928`
- [Communications in Somalia](https://en.wikipedia.org/wiki/Communications_in_Somalia) · `56e1c5f1cd28a01900c67b60`, `56e1c5f1cd28a01900c67b61`
- [United Nations Population Fund](https://en.wikipedia.org/wiki/United_Nations_Population_Fund) · `56df787656340a1900b29bf9`, `56df787656340a1900b29bfa`
- [Nanjing](https://en.wikipedia.org/wiki/Nanjing) · `56e791fe37bdd419002c4167`, `56e791fe37bdd419002c4169`
- [Daylight saving time](https://en.wikipedia.org/wiki/Daylight_saving_time) · `56e793ad00c9c71400d772f7`, `56e793ad00c9c71400d772fa`

Short code completion samples use the same schema. Save them in
`code_completion.jsonl`, with the full source snippet in `"answer"`.
Escape line breaks as `\n` in the file. The training encoder preserves code
punctuation, indentation, and line breaks. See `curriculum_qa/code_completion.jsonl`.
Questions can include Markdown. A fenced block tagged `cpp`, `c++`, or
`cxx` contributes C++ syntax, `python` or `py` contributes Python syntax, and
`rust` or `rs` contributes Rust syntax. The surrounding prose contributes
English grammar features.
See `curriculum_qa/code_translation.jsonl`.

All training inputs are JSONL records. The trainer converts plain corpus text
and source files into JSONL records in memory, putting their content in
`"answer"`. Long documents are split into 128-token windows that stay in the
same train or validation split. Retrain before using the CLI with this format.
Use `cli.py CHECKPOINT --complete-code PREFIX` to complete code.
Enter `/help` or `/?` to list the interactive commands.
In an interactive session without a context file, enter `/complete PREFIX`
for text continuation. Ordinary input, including greetings and requests
without a question mark, goes to the model as a question.

The addition and multiplication examples in `curriculum/math/commutativity.txt`
use the logic grammar to link swapped operands.

The math completion corpus includes 100 short worked stories in
`curriculum/math/gsm8k/` from the [GSM8K main training split on Hugging Face](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet).
Filenames record the zero-based source row. The Markdown preserves the worked solutions
with calculator annotations removed. The directory includes the upstream MIT license.

The focused math run also uses `curriculum_qa/math_gsm8k.jsonl`, with 100 distinct
short problems from the same training split and numeric final-answer targets.
The selection covers fractions and percentages, money, time and rates, measurement,
and counting. It excludes the rows used for the completion stories.

### Physics curriculum

`curriculum/physics.txt` covers mass, weight, velocity, acceleration, and
unit conversions. The grammar links amounts to units, units to the quantities
they measure, and formulas to their operands. It distinguishes exact
conversions from approximations.
Supervised questions in `curriculum_qa/physics.jsonl` ask about units and
formula results, grounded in the physics statements used as context.
The physics expert also uses `physics_mechanics.jsonl` for formulas and numeric
applications, and `physics_predictions.jsonl` for five worked predictions in plain English.

### Logic curriculum

`curriculum/logic.txt` trains on transitive classifications and universal rules. A universal
rule can apply to a particular member or carry through a chain of categories.
Universal predicate examples include `for-all P: f(P)` and categories with
several shared traits, such as rectangles with four sides and four right angles.
Existential examples include `exists N: is_prime(N)` and “Some rectangles
have four equal sides.”
Category and group examples cover inclusion, overlap, disjointness,
membership, and properties that hold for all or some group members.
The focused logic run also uses `logic_conditionals.jsonl`, `logic_quantifiers.jsonl`, and
`logic_constraints.jsonl` for implication, quantified inference, and reasoning about constraints.
The three `logic_ruletaker_depth*.jsonl` files add 100 distinct theories from the
[RuleTaker training split on Hugging Face](https://huggingface.co/datasets/tasksource/ruletaker/blob/a3e0880baeb6ec3d478f4c4d85afe04b21b6cf7f/data/train-00000-of-00001-52adaa842dd7ed92.parquet).
The import wraps the original claims as entailment questions and maps the source labels to
yes and no. A no answer means the claim does not follow from the supplied premises.
The upstream Apache 2.0 license is in `curriculum_qa/licenses/RuleTaker-LICENSE`.

The two `logic_folio_*.jsonl` files add 100 short examples from the
[FOLIO training split on Hugging Face](https://huggingface.co/datasets/tasksource/folio/blob/295b95fb4fe9be4ff3f933b73142d142cf6b2c97/folio_v2_train.jsonl)
by Han et al. The import selects one claim per distinct story, formats the premises
as context, and maps the original labels to entailed, contradicted, and undetermined.
These adapted examples are distributed under CC BY-SA 4.0, with the upstream license
in `curriculum_qa/licenses/FOLIO-LICENSE`.
Categorical syllogisms combine universal classifications with existential
premises, such as “Every X is a Y. Some Z’s are X’s. Therefore Some Z’s are Y’s.”
Implication chains connect successive premises and derive either an
end-to-end conditional or a conclusion from a given fact.
Propositional examples also represent conjunction (`and`), disjunction (`or`),
exclusive disjunction (`xor`), and conditional implications.
Non-contradiction and excluded middle examples cover a proposition and its
negation. They show that the two cannot both hold and that at least one holds.
The logic dataset puts implication premises in the JSONL `context` field. Use
`--context premises.txt --question 'Which follows from P, R or Y?'` to ask
the model about your own premises.

### Tool calls

The model can emit a tool call such as
`<tool>{"name":"git","arguments":{"args":["status"]}}</tool>`.
The CLI validates the generated call, runs the tool, and prints its result.

```bash
uv run --no-sync python cli.py checkpoints/curriculum.pt \
  --question 'git status'
```

`cat`, `grep`, and `find` operate on repository-relative paths and do not
require `--context`. `grep` takes a Python regular-expression `pattern` and an
optional `path`; `find` takes a filename glob in `name` and an optional `path`.
`cat` takes a file `path` and returns bounded UTF-8 text.
`awk` takes a file `path` and a one-based `field` number and prints that
whitespace-delimited field from each line.
With `--allow-edits`, a model-generated `sed` call takes a workspace file
`path`, an `old` string, and a `new` string. It replaces all literal matches
in the UTF-8 file. For example, ask “replace foo with bar in foo.txt.”
Both search tools skip `.git`, `.venv`, `__pycache__`, `.pytest_cache`, and
`checkpoints`, and return at most 100 results. `grep` reports when it skips
non-UTF-8 files.

The Git tool accepts read-only `status`, `diff`, `log`, `show`, `branch`, and
`ls-files` commands, with a restricted set of options. The
`curriculum_qa/tool_routing.jsonl` examples train these request-to-tool-call
patterns as masked tool-call answers.

The general and tool-routing training profiles also include
`curriculum_qa/tool_routing_nl2bash.jsonl`, adapted from the
[NL2Bash training split on Hugging Face](https://huggingface.co/datasets/dilkushsingh/NL2Bash/blob/92e658b3784e9841571949cb5490ab55c4cd79c3/NL2bash_train.csv).
The dataset card lists an MIT license and credits NL2SH-ALFA, InterCode-Bash,
and tldr-pages among its sources. The subset paraphrases requests, replaces
placeholder refs with concrete examples, and converts supported read-only Git
commands into the CLI's JSON tool-call format.

The focused tool-use corpus also adapts the same pinned training split into 100 QA records
in `curriculum_qa/tool_hf_nl2bash_*.jsonl` and 50 completion documents in
`curriculum/tools/huggingface/`. The examples rewrite the requests for this workspace and
use structured calls for read-only file and Git operations. Some search templates are adapted
to multiple workspace queries.
The focused tool-use corpus also includes 50 regex searches in
`curriculum_qa/tool_hf_nl2bash_regex.jsonl`, adapted from the same training split.
These examples use Python-compatible expressions and read-only searches of repository files.

Both profiles also include `curriculum_qa/tool_routing_linux_readonly.jsonl`.
Its 1,000 examples were generated using existing repository paths and cover
bounded file reads, whitespace field extraction, regex searches, and filename
glob searches through the CLI's read-only workspace tools.

To train a checkpoint focused on tool routing and try it with the CLI, run:

```bash
uv run --no-sync python train.py --config configs/train-tool-routing.json --dropout 0
uv run --no-sync python cli.py checkpoints/tool-routing.pt --question 'git status'
```

This profile trains on the tool-routing examples and saves a separate
checkpoint from the general curriculum model.

To train one model from the curriculum listed in `configs/train-config.json`,
run:

```bash
./train_curriculum.sh
./cli.sh
```

### Focused topic learning and merging

`focused_learning.py` starts every topic from the same base checkpoint, trains one checkpoint per
topic, and merges the resulting task vectors with MergeKit. It never trains topic B on top of topic
A. The default launcher runs six base epochs on mixed QA, including single-digit addition and
multi-digit addition and multiplication. This gives the shared vocabulary arithmetic graph labels
before fine-tuning. The base run is followed by forty epochs
per specialist in the order tool use, math, logic, coding, and physics. The specialists use topic corpora covering
tool routing, tool history, and completion documents in `curriculum/tools/`; math QA and documents
(including arithmetic and circle formulas);
logic QA and documents, coding QA and algorithm source files, and physics QA and documents.
The physics run also includes conversation, context recall, and reading comprehension, so the five
specialists cover every JSONL dataset in `curriculum_qa/`. Each specialist also uses
its own 50-example `*_practice.jsonl` file. The coding expert also uses
`coding_python_arithmetic.jsonl` for arithmetic functions that print, log,
append to a global list, or remove a value from it. To run the workflow:

```bash
uv sync
./train_MoE.sh
./cli.sh checkpoints/focused_merged.pt
```

The optional `base_training` section supplies the mixed corpus and base-specific training settings.
Omit it to use an existing base checkpoint. The default merge is TIES with the original checkpoint as its base. The manifest's `training`
object applies to every topic; a topic-specific `training` object overrides it. Paths in the
manifest are relative to the manifest. Generated, fully resolved training configs are retained in
`<merged output directory>/.focused-configs/` for reproducibility. To repeat only the merge after
changing its method or parameters, use `--skip-training`.

The merged `.pt` is a normal GLLM inference checkpoint. It records the MergeKit method, base,
inputs, and parameters under its `merge` metadata key. MergeKit combines model weights only; the
merged checkpoint is not a resumable optimizer snapshot.

The trainer uses each nonblank `.txt` line as its own sample and validates
each Markdown or source file before splitting it into completion windows.
Set `batch_size` in the training config or pass `--batch-size` to `train.py`
to control how many graphs share an optimizer step. Each epoch reports
training graphs per second before validation.
Training runs for the configured number of epochs by default and saves the
best validation checkpoint. Set `"patience": null` in the training config to
disable early stopping, or set it to a positive integer to stop after that
many validation checks without sufficient improvement.
It splits document-completion and JSONL question-answer groups separately,
then balances both workloads during training and validation so a large source
corpus does not drown out conversational answers and tool routing.
The `excluded_dirs` list controls which corpus directories are skipped.
The `cpp_excerpt_dirs` list enables C++ syntax recovery for incomplete source
files such as the Effective C++ excerpts. Recovered trees retain explicit error
and missing nodes.
The `c_excerpt_files` list enables Tree-sitter recovery for selected C
documents such as the liburing amalgamation, which contains conditional C++
and macros that require preprocessing. Other C documents use strict parsing.
The `cpp_bnf_dirs` list validates complete C++ documents with
`grammars/cpp_subset.bnf`. Partial training windows use Tree-sitter.
The `omitted_log` records skipped input files. Set `device` in the config
to `auto`, `cpu`, or `cuda`.
Set `"precision": "float16"` in `configs/train-config.json` or in a JSON
override passed via `--config` to enable mixed precision on CUDA or ROCm.
Matrix products use FP16 while graph reductions,
cross-entropy, model parameters, and AdamW state use FP32. The trainer scales
gradients and unscales them before clipping. Compare peak allocated GPU memory
in the diagnostics JSON at the same width, depth, and batch size before
increasing model size. FP32 is the default.

For a CPU-only setup, install PyTorch first, then the project before running
the tests:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
./run_tests.sh
```

For GPU support, install the PyTorch build matching your CUDA setup instead.
