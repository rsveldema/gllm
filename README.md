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

The parser uses a generated C++ Earley binary and retains ambiguity in a packed parse forest.
`forest.root` is the packed forest; `to_ambiguous_tree()` expands it into a
tree containing `_ambig` nodes, which can be much larger for highly ambiguous
inputs. Grammars support quoted literal terminals and regex terminals written
as `/pattern/`; whitespace is ignored between matched tokens.

The English grammar first tries the starter rules. Its technical prose rules
accept open-class terms in noun phrases and use explicit rules for predicates,
clause attachments, and punctuation. Before parsing, the text is patched:
clock abbreviations (`6 p.m.`) become `6 PM` so their periods never act as
sentence boundaries, and common misspellings are corrected from the from-to
table in `grammars/typo_fixes.csv` (`teh` → `the`) so they need no grammar
rules of their own. Explicit coverage keeps everyday prose parseable when it
contains prepositions missing from the explicit inventory, or greeting prefixes (`Hello, how can I
help you?`); a finite-verb-shaped content word between a subject and a
determiner-marked object acts as an unknown transitive predicate so agent and
patient relations still form. Arithmetic belongs to the math grammar, which
must stay in charge of equation tokenization. A prose span that does not match
the English grammar is rejected; training data must extend the grammar rather
than silently degrading to raw text. The C++ grammar
covers common declarations, templates, control flow, and expressions used in
the algorithm examples. C++ `code` context entries are parsed with this BNF
grammar, so their trees carry `returns_type`, `takes_parameters`, and
`parameter_type` relations; Python, Rust, and Java code contexts use
Tree-sitter. If the C++ BNF grammar rejects a `code` entry, parsing falls back
to Tree-sitter, emits a warning naming the rejected text, and records a
`tree_sitter_fallback` warning. Earley parse timeouts likewise record a
`parse_timeout` warning. Both kinds are appended as JSON-line records
(timestamp, kind, language, message, text, error) to `parser_warnings.log`
(override with `GLLM_PARSER_WARNING_LOG`); `train.py` emits them and includes
them under `parser_warnings` in the generated diagnostics JSON. It recognizes comments at declaration and statement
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
`grammars/python_stack_trace.bnf` parses pasted Python tracebacks, including
frame headers, source lines, caret columns, chained-exception notes, and the
final exception line. `gllm.stack_trace.parse_stack_trace` exposes parsed
`StackFrame` and `StackTrace` records; a `stack_trace` context entry uses the
same grammar to add traceback syntax nodes to the model graph.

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
from gllm.english_syntax import english_spans

english = GrammarParser.from_file("grammars/simple_english.bnf")
forest = english.parse(
    english_spans(Path("tests/examples/english_relations.txt").read_text(encoding="utf-8"))[0]
)
edges = forest.to_relations(resolve_ambiguity=True)
```

For an ambiguous grammar, pass `resolve_ambiguity=True` to `to_relations()` to
use one resolved parse. In the example, the English grammar emits weighted
candidate readings `reading(book, john, 0.9)` and `reading(book, dog, 0.1)`.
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

GNU Make, a C++17 compiler (`g++`), and PCRE2 (`libpcre2-32`) are required to
build the parser binaries. On first use the trainer writes the resolved BNF
input as `grammar.json` and generates a Makefile under `build/rearley/<hash>/`.
Make creates a local `build/` directory and builds `grammar.cpp` and `parser` in
dependency order. The generated parser embeds the grammar's literal and regex
terminal tables and tokenizes each input into grammar terminal tokens before
parsing over that token list; Python consumes a JSON forest from each process
and attaches the grammar attributes and relations.
Word-like terminals cannot end inside an alphanumeric or underscore-delimited
word. Ambiguity resolution first requires a derivation that supplies the
attributes referenced by its grammar annotations, then prefers recognized
grammatical categories over open-vocabulary fallback categories.
When no parse action accepts the next recognized token, the generated parser
deletes that token and continues from the following lattice position. Recovered
parses expose the deleted tokens as `ParseForest.errors` and as
`tree.meta.parse_errors`; an incomplete parse at end of input still raises
`ParseError`. A parse that runs longer than five seconds prints a warning to
stderr including the requested source string, records a `parse_timeout`
parser warning, and still writes its forest response; override the threshold
with `parser --timeout SECONDS` (or `--timeout=SECONDS`).

## Graph model

Run `python benchmarks/english_rearley.py --samples 48` to compare the production
generated Earley backend with a benchmark-only Lark reference on addition and multiplication
prose. The benchmark includes lexical matching, process transfer for Rearley, and
grammar annotation. It also reports recognition and production-tree agreement.

Edges are directed from source to destination. Pass them as a mapping from
integer relation IDs to `torch.long` tensors shaped `[2, num_edges]`. Messages
flow from each source node to its destination. For a masked-node objective,
use a designated mask token in `node_ids` and compute cross-entropy only at the
masked node positions. Answer-side edges flow forward so an answer token can
inform later predictions. The logic subgraph can contain directed cycles
within the inputs, with no edges from answer tokens into that subgraph.

An edge's fourth value is its payload. For most relations it scales the
message. Relations registered as rotary instead rotate the message by that
payload, which carries a one-based token position. Only byte-token nodes emit
copy edges; parse nodes repeat the same characters at unrelated node indices,
so their positions would be meaningless, and they reach the prediction slots
through the ordinary scaled `question_syntax` and `context_syntax` relations
instead. The rotary payloads share one number line per record so rotations
never alias: `answer_history` occupies 1..`answer_history_width` (the offset
from the prediction slot, default 8), `question_input` continues after it with
the token offset in the question, and `context_input` continues after that.
Set `answer_history_width` in the training config (or pass
`--answer-history-width`) to change the answer look-back distance. Without
those positions, averaging the fan-out from every source token into every
prediction slot makes the question an unordered bag, and copied operands such
as calculator arguments get transposed or dropped.

`pause_tokens` in the training config inserts that many `<PAUSE>` token nodes
at the end of each question, before the answer boundary. `<PAUSE>` is a
reserved special token in the byte BPE tokenizer, and the inserted nodes
participate in the question-input and question-sequence relations without
appearing in the prediction targets, so they never contribute to the loss.
Pass `--pause-tokens` to override the configured count for one run.

Long answers also maintain a bounded, grammar-filtered `answer_memory` cache
of selected earlier answer tokens. `answer_memory_slots` in the training config
sets its capacity (default 32; `0` disables it). Cache entries are represented
as answer-token nodes connected to prediction slots by the rotary
`answer_memory` relation, after the question/context positions on the shared
position line. The `memory_write_head` learns a retention score from each
prediction state, trained with an auxiliary future-reuse objective; inference
keeps the highest-scoring grammar candidates within the configured capacity.
Training chunks carry the same compact cache state across sliding windows, and
inference likewise only exposes cached tokens after each completed 128-token
window to match the training graph.

Code records (declared `output_type: code` or carrying a `code` context entry)
add sparse relations that approximate attention without Q/K/V scores:
`question_syntax_token` and `context_syntax_token` connect every parsed syntax
leaf directly to the answer targets, `answer_syntax_token` connects visible
answer-prefix leaves to later targets, `same_symbol` links matching
identifiers/literals across input syntax and byte-token nodes (with
language-specific resolution matching C++ receiver members such as `a->p` to
the declaration in `A`, and Python variables, attributes, functions, and
classes to their Jedi-resolved declarations, rather than every same-named
symbol when resolution succeeds; unresolved names fall back to all same-named
symbols), and
`syntax_relation_forward`/`syntax_relation_backward` add shortcuts across
grammar relations such as `returns_type` and `indexes` (C++ BNF and Python
subscripts link the index expression to the indexed object). `symbol_copy`
follows the visible answer prefix: once it ends in an identifier or numeric
literal prefix that
matches a question or context name/number, the matching source token nodes are
wired into the prediction slot. Decimal, hexadecimal, octal, and binary literals
are eligible copy candidates alongside identifiers, so digit-by-digit answer
tokens come from the input rather than from memorized training values.
`question_sequence_*` and `context_sequence_*` bidirectional edges let question
information propagate along token sequences. These relations stay input-scoped
or forward-only relative to the answer, so they cannot leak future answer tokens.

## Training

Set the input files or directories under `data` as `path`/`priority` objects
and the allowed suffixes under `data_extensions` in `configs/train-config.json`.
Priorities define cumulative curriculum phases: training starts with the
highest priority and progressively introduces lower priorities while retaining
the earlier material. Active examples are shuffled together each epoch.
Validation is restricted to priorities active in the current phase. Introducing
a new phase restores the configured learning rate and resets plateau tracking,
so unseen future tasks cannot prematurely reduce the rate. Each object also requires a
`split` of `random`, `train`, or `validation`; the latter two bypass the random
split and force the source into the selected partition. The same config uses
`output` for the best-model checkpoint and `omitted_log` for the skipped-sample
log. Set `omitted_log` to `null` to disable the log. Relative paths are resolved
from the repository root.

The optional `epoch_generators` array appends freshly generated training groups
on every epoch without changing the fixed validation split. Each object requires
`name` (`coding_algorithms`, `coding_basics`, `coding_sorting`, `file_io`, `design_patterns`,
`code_classes`, `logic_reasoning`, `logic_chain_of_thought`, `math`, `math_practice`,
`physics_expert`, `physics_narrative`, `physics_file_measurements`, `physics_mechanics`,
`physics_predictions`, `physics_practice`, `code_refactorings`, `code_translations`,
`networking`, `unit_tests`, `stack_trace_fixes`, `code_run_requests`, or
`code_composition`), `priority`, `grammar`,
and
`variants`
(positive variants per family). Generated names are seeded from `--seed` and the
epoch number, and are tokenized with the tokenizer fitted on the static training
corpus, so their identifiers exercise the same subword segmentation as held-out
validation names. Set `bpe_exclude` to file paths whose training answers should
not change the BPE merge table, such as specialized file I/O examples.
Training inputs must be `.jsonl` QA records with `context`, `question`, and
`answer` fields. Plain documents and source files are not training inputs.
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
fine-tuned checkpoints tensor-compatible for merging. Checkpoints also record
`trained_answer_tokens` so continued training can accept validation answer tokens
already trained by the base model. Validation target tokens must occur in training
answers or in that record; random-split validation groups with uncovered tokens
move into training, while explicit validation sources are rejected. `configs/train-config.json` sets the default layer
count, hidden features per node, maximum epochs, and `dropout` (0.1). Every
graph layer pre-normalizes its graph and feed-forward branches with RMSNorm,
uses full-strength initialized learnable residual scales, and applies a gated
SiLU feed-forward network; a final RMSNorm normalizes the readout so feature
scale stays independent of depth;
set `ffn_multiplier` (default 2) in the config to choose its hidden expansion. The flags `--layers`,
`--hidden-dim`, `--ffn-multiplier`, `--epochs`, and `--dropout` override those
values for a direct `train.py` invocation. Training masks answer prediction slots,
and stops after three epochs in which neither the training loss nor the
validation checkpoint improves by the configured minimum improvement. It selects the checkpoint
to save on validation answer-token accuracy, with validation loss as the
tie-break, and writes a JSON report of validation loss grouped by parent rule
and relation, including the highest-loss answer tokens and any captured parser
warnings (Tree-sitter fallbacks and parse timeouts) under `parser_warnings`.

When early stopping detects a plateau, the trainer writes `*.plateau.json`
beside the checkpoint. It ranks parent grammar rules by mean masked-node
validation loss at the stopping epoch and includes sample counts and
high-loss examples.

Training also writes a `*.metrics.csv` log next to the checkpoint and adds a row
after each timed checkpoint and completed epoch. Timed checkpoints record the
running training metrics at a fractional epoch position, with validation fields
empty until the validation pass. It records elapsed time, epoch duration, loss,
answer-token perplexity, validation accuracy, the learning rate used for that
epoch, and cumulative `parser_warnings`, `tree_sitter_fallbacks`, and
`parse_timeout_warnings` counts. It also records model statistics: `layers`,
configured data type (`dtype`), `hidden_dim`, total `parameters`, and
`ffn_multiplier`. Perplexity is the exponential of mean answer-token
cross-entropy. The CSV also records QA training and validation loss, target
counts, and validation accuracy. Loss is averaged per answer target token.
Each row also records `interval_train_loss`, the mean loss over only the
targets seen since the previous row: skipped non-finite batches never enter
the cumulative average, so the interval loss is what exposes a divergence
within one logging interval. `visualize.py` displays a red warning on the chart and prints a warning to
stderr when metrics report Tree-sitter fallbacks or parser parse timeout
warnings.

The trainer saves `<output filename>.resume-<UTC timestamp>.pt` snapshots
after each validation pass and after a completed batch when the checkpoint
interval expires. The default interval is 60 seconds. The trainer keeps the
three newest snapshots for each configured output filename.
Each timed checkpoint logs epoch progress, elapsed time, and the estimated
remaining training time until validation.

Run `./continue_curriculum.sh` (with the same `--config`, if used) to
resume from the latest snapshot. It restores the optimizer, scheduler,
precision scaler, random state, and completed batch and metric history.
`--epochs` sets the total epoch limit, including completed epochs. The
corpus, device type, and model and training settings must match. You can
change the epoch limit, patience, and checkpoint interval. Older weights-only
checkpoints can still be scored, but lack the state required to resume.

Run `./validate_checkpoint.sh` to check model parameters in every `.pt` file
in `checkpoints/`, including resume snapshots, for NaN and infinity. It also
checks every graph layer for independent, nonzero relation bases, near-collinear
basis pairs (absolute cosine similarity of 0.999 or greater), and full numerical
rank of the relation coefficient matrix. The report includes the maximum absolute
basis cosine and the smallest-to-largest coefficient singular value ratio for
each layer. To check a specific file, use `.venv/bin/python validate_checkpoint.py PATH`.
The validator exits nonzero if any checkpoint fails.

```bash
python visualize.py checkpoints/curriculum.config.json
```

Training writes a `.config.json` file beside each model with its effective model
configuration and metrics CSV filename. The visualizer loads that file and shows
the layers, hidden dimension, optimizer, FFN multiplier, generation limit and
number of alternatives.
This opens the Matplotlib report in a desktop window with QA training and
validation loss, perplexity, answer-token accuracy, and learning rate.
If your Python has no
GUI toolkit, install the project's Qt extra with `python -m pip install -e '.[gui]'`.
Pass `--output checkpoints/curriculum.metrics.png` to export the plot on a
headless machine, or `--x-axis elapsed_seconds` to plot against elapsed time.
Use `python visualize.py --all-experts` to discover the shared base and expert
metric logs specified by `configs/focused-learning-MoE.json` and show one row of
metric charts per checkpoint. Pass another directory as
the positional argument when the logs are elsewhere. The interactive dashboard discovers new
expert logs and reloads existing logs automatically every 10 seconds or when you click **Reload**.
It adds a row as soon as a new log has metric samples. Use `--output checkpoints/experts.png` for a static
dashboard image.
For the starter examples, pass `checkpoints/english-demo.config.json` instead.

To try next-word prediction with a saved checkpoint, run:

```bash
uv run --no-sync python cli.py checkpoints/curriculum.pt
```

The CLI parses a JSONL record and extends its answer one byte-level BPE token
at a time. Generation defaults to `max_generated_tokens: 8192` from the
checkpoint configuration; pass `--max-generated-tokens` to override it for one
run. `num_alternatives` and `beam_width` select how many likely direct answers
the CLI prints and how many graph-decoding branches it retains; override them
with `--num-alternatives` and `--beam-width`. Tool and fork requests execute
only through the primary branch. Long answers use a 128-token sliding answer window so each generation step
keeps the graph bounded. The trainer learns merges from training answers after
the split and stores them in the checkpoint. BPE remains the finite vocabulary for answer
targets and copy labels; grammar parsing and input tokenization come from the
generated parser's grammar terminals, not from BPE. All 256 bytes are available, so held-out
identifiers, whitespace, and Unicode remain representable. Chunks that contain a
digit never take part in a merge, so numbers and digit-bearing identifiers stay
one token per digit. Decimal, hexadecimal, octal, and binary literals are copy
candidates alongside identifiers, so answers copy digits from the question or
context instead of recalling familiar numbers from training.
Tool envelopes, JSON punctuation, fork/join markers, and the `<PAUSE>` token
have reserved token IDs whose internal labels use the `gllm_` prefix (for
example, `gllm_json_key_expression` and `gllm_pause`). Their decoded text
remains standard tool-call JSON or the original marker text.
During training those template tokens receive `0.2` loss weight,
while tool names and argument values retain weight `1.0`. Weighted losses are
normalized by the sum of weights, and validation diagnostics report template
and content categories separately.
Context and questions use the same subword vocabulary alongside their grammar
nodes.
Grammar parsing uses the original text or the decoded answer prefix.
The answer graph connects each prediction to the previous
`answer_history_width` visible tokens (default 8). Their shared relation rotates
messages by relative token distance. Grammar and
other graph edges retain their usual weighted aggregation. Checkpoints
from before this graph change require retraining, including the shared base.
It adds syntax trees for context entries and the question, and parses visible
answer prefixes and completed fragments during generation. Tree-sitter parses
JSON, prose, mathematical expressions, and code. For English spans that match
`grammars/simple_english.bnf`, the model also receives parts of speech, phrase
nodes, the exact production used at each node, and the grammar's annotated
relations. Other valid Markdown spans keep their Tree-sitter structure. Text
records without a logic or physics subgraph also receive the cross-sentence
prose entity graph (`src/gllm/prose_graph.py`): one node per context entity
mention, sentence nodes that collect the sentence's lexical tokens,
`prose_sentence` edges that send that content to each mention,
`prose_coreference` edges from the nearest preceding mention to each pronoun,
`prose_bridge` edges from every matching context occurrence to the question
term, and `prose_query` edges into a shared query root. Thus the query receives
the predicates and answer-bearing words from each relevant sentence rather
than only a generic entity-match signal. It stays absent when the question
shares no entity with the context. A complete
context entry, question, or answer that cannot be parsed raises an error.
The standalone basic-prose and all-in-one configurations also use the generated
`prose_grounding_{train,validation}.jsonl` corpus. Validation entities and
labels do not occur in training, so it tests whether the prose graph retrieves
unseen values through its relations instead of memorizing passages. Regenerate
the fixed 3,000/450 record splits with `python generate_prose_grounding.py`.
The all-in-one configuration includes the context-recall, SQuAD reading, prose
reading, grounding, and prose-bridge corpora, with fixed grounding and bridge
validation splits. World-history scoring questions remain held out.
`generate_prose_explanations.py` adds 1,464 full-sentence training answers and
252 held-out answers. Paired fictional project reports describe different
causes, methods, and outcomes for competing places, so graph-based entity
matching must select the relevant evidence. Additional questions over existing
history and science passages practice longer explanatory answers. The reading
validation questions use only the held-out prose-bridge passages.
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
JSON context files use `grammars/json.bnf`. A `stack_trace` entry parses a
pasted Python traceback with `grammars/python_stack_trace.bnf`; the
`gllm.stack_trace.parse_stack_trace` helper returns its frames, failing frame,
exception type, and chained exceptions.
The prompt goes in `question`. Each prior question and answer is appended as
an `exchange` entry. After execution, a tool request is replaced by a
`tool_reply` entry holding the result in `text`; raw requests are not retained
in context. Related
examples that share a context stay together in the train or validation split.
Context entries use the markers `<CONTEXT_TEXT>`, `<CONTEXT_CODE>`, `<CONTEXT_JSON>`,
`<CONTEXT_STACK_TRACE>`, `<HISTORY_QUESTION>`, `<HISTORY_ANSWER>`, and
`<CONTEXT_TOOL_REPLY>`.

```json
{"context":[{"type":"code","text":"int x = 1;"},{"type":"exchange","question":"Which variable?","answer":"x"}],"question":"What is its initial value?","answer":"1","output_type":"prose","epoch":-1}
```

A tool exchange uses the same array, so the model sees the result in place of
the request before producing the answer:

```json
{"context":[{"type":"tool_reply","text":"<reply><stdout>128 cli.log</stdout><stderr></stderr><code>0</code></reply>"}],"question":"Count the lines in cli.log and tell me the total.","answer":"cli.log has 128 lines.","output_type":"prose","epoch":-1}
```

```bash
uv run --no-sync python cli.py checkpoints/curriculum.pt --context source.cpp \
  --question 'Which function returns int?'
```

Pass `--output-type code`, `logic`, or `prose` (default) to select the output
control node used during generation; question wording can still override it.
Inference uses CUDA automatically when PyTorch exposes a device, otherwise CPU;
pass `--device cpu` or `--device cuda` to force one. The CLI prints the selected
device to stderr on startup (`Using device: ...`). It also appends JSON-line
timing records to `profile.log` (override with `GLLM_PROFILE_LOG`) with
`parsing_seconds`, `gpu_seconds`, `cpu_seconds`, and `total_seconds` per
generation call.

OpenMP examples train the model to emit a loop number as text.

### Math questions

Ask a math question in `./cli.sh` or pass it to `cli.py --question`.
Math questions can be answered without a source file. Example training targets include:

- `What is 2 + 3 * 4?` → `14`
- `Solve for x: 2x + 5 = 17` → `x = 6`
- `What is the area of a triangle with base 6 and height 4?` → `12`

Basic math question–answer examples are rendered fresh each epoch from
Jinja2 templates under `templates/math/` by the `math` epoch generator in
`generate_math.py`, which varies operands, wording, distractor contexts, and
equation variable names (`x`, `y`, `z`, and others). Every arithmetic question
is paired: the first record targets a structured `calculate` tool request and
the second shows the tool's reply as the answer after the reply is added to
context; only shape facts such as side counts stay direct prose. Circle
circumferences use the symbolic `pi` support, so `2 * 3 * pi` replies
`6 * pi`; the
`curriculum_qa/arithmetic_addition.jsonl` file adds every ordered pair of
single-digit addends, with both punctuation forms and no context, irrelevant
prose context, or unrelated numeric context. The same sums are used in each.
`curriculum_qa/arithmetic_multidigit_addition.jsonl` and
`curriculum_qa/arithmetic_multidigit_multiplication.jsonl` cover varied operand
widths and operator spellings. Multi-digit addition is balanced across 2+1,
2+2, 3+2, and 3+3 digit shapes; regenerate it deterministically with
`generate_multidigit_addition.py`. Arithmetic examples are paired: the first target
is a structured `calculate` tool request and the second shows the numeric answer
after the tool reply is added to context. The trainer keeps both records in the
same train or validation group. The calculator evaluates bounded integer
expressions (`+`, `-`, `*`, `/`, `//`, `%`, and nonnegative powers), literal
sequences, and `sorted(...)` over int, float, or string lists without executing
Python code. The constant `pi` stays symbolic: `2 * 3 * pi` replies `6 * pi`,
and pi terms support `+`, `-`, `*`, and `/` with numbers or other pi terms. The model must choose and construct the tool call; the CLI only
validates and executes that request. The CLI returns a successful calculator
reply as the answer, so the arithmetic result never passes through the model a
second time. Arithmetic scoring enables this calculator
while denying other tools. The held-out scoring operands and their reversed
forms are excluded from the arithmetic curricula.
Checkpoints from before this tool-call representation require retraining.
`curriculum_qa/arithmetic_language.jsonl` additionally teaches number-word
normalization and calculator routing for operator words, operator paraphrases,
mixed digit/word operands, compound expressions with precedence, and percentage
questions written with either `%` or `percent`, percentages from 1 through 99,
and values spanning one through three digits. Percentage language is converted
to multiplication and division; the calculator's `%` operator remains modulo.
Regenerate the dataset deterministically with `generate_arithmetic_language.py`.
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
examples and checkpoint. Context and question nodes connect directly to every
answer prediction slot, allowing exact values such as calculator operands to
remain available throughout a generated tool call.

Score a checkpoint on fixed QA and tool calling with:

```bash
./score.sh checkpoints/focused_merged.pt --count 5
```

By default, the pytest scorer uses `checkpoints/curriculum.pt` and scores the
first ten fixed questions in `curriculum_qa/world_history.jsonl`, which is not
included in the training or validation configuration. The training corpus should
teach the underlying facts queried by these questions through independent
examples, including facts required by the expected answer that are absent from
the supplied context. The score questions themselves remain held out.
The focused math scoring
script scores all fourteen questions in `tests/score_questions.jsonl`, including
four held-out percentage questions using both `%` and `percent`. Use
`--checkpoint`, `--count`, or `--questions` to change those defaults. Each
question becomes one JUnit testcase. The CLI runs inference on CUDA automatically when
available (or CPU otherwise); scoring prints the selected device before pytest
starts and each CLI process reports it to stderr. Wrong
answers and CLI errors fail the test and make the suite exit nonzero. The report also includes twenty-four separately named
tool-calling cases that check the exact tool name and arguments the model
requested. They never execute the requested program, so destructive and
external commands are scored the same way as the file tools.
`--count` limits direct-answer questions only. The `test_checkpoint_multiple_answers`
case requests several alternatives from the checkpoint and fails unless the model
returns more than one distinct valid answer; run it alone with
`-k test_checkpoint_multiple_answers`.
The report goes to `checkpoints/score.junit.xml` by
default. Pass `--junitxml=PATH` to choose another location.
Each scoring run also writes `checkpoints/score.trace.jsonl`. It includes
case IDs, model input records and answer-prefix token IDs, each predicted
token, raw completions with their generated token counts, and CLI or tool
results. Each final `score.result`
record repeats the expected answer, model completion, tool arguments and
tool reply or error so failures can be inspected without reconstructing the
token stream. Pytest failure messages include the same concise observation.
The trace is replaced on
each run. Use `--score-log PATH` to keep it at a different location.

Run `./score_experts.sh` to score all focused checkpoints per topic, or use
`./score_experts.sh --expert math` to score only one checkpoint. `--expert`
can be combined with `--latest`. Math has
ten direct-answer and five exact worked-addition cases, coding has ten cases
plus a stack-trace fix check and a long-generation check that requires the
model to generate more than 200 tokens,
agent and tool orchestration has thirty-three, logic has seven, and physics has five exact-answer
QA cases. Reports and traces go to `checkpoints/score-<suite>.junit.xml` and
`checkpoints/score-<suite>.trace.jsonl`, where the suite is the expert name
except for math, which writes separate `score-math-questions` and
`score-math-physics` reports so its two runs do not overwrite each other. The launcher runs all available suites
and exits nonzero if any case fails or a checkpoint is missing. For every
direct-answer case it prints six live phases covering CLI startup, checkpoint
loading, model initialization, inference preparation, token generation, and
exit. The completed generation phase reports generated tokens, elapsed time,
and tokens per second.

The tool suite uses fixed questions and labels exact corpus examples as
`reproduction`, held-out questions about real commands as `novel`, and held-out
paraphrases of invented commands as `invented`. Reproduction cases may overlap
the training corpus; all other cases are held out. The scorer itself does not
generate training records. The long-generation case likewise uses the fixed
record in `tests/score_long_generation.jsonl`, not a fresh training example.

The coding suite starts with five exact training-set reproduction cases, one
for each basic pattern in `coding_basics.jsonl`, followed by five unseen basic
cases and a held-out concrete-list sorting question. Numeric value questions are trained as
calculator tool calls: the model emits a `calculate` call and the CLI places
the computed result in the tool reply for scoring. These cases declare
`output_type: code`, and the scorer passes it to the CLI with `--output-type`
so the model sees the same output control token it was trained with. More
complex coding patterns should only be added after the expert reproduces these
basics reliably. The coding scorer also checks that a pasted Python stack trace
is recognized and that the answer suggests a dictionary-membership bug fix.

The coding expert also trains on `coding_dynamic_programming.jsonl`: recursive
and constant-space iterative Fibonacci, followed by eight small dynamic-programming
variations covering stairs, coin combinations, nonadjacent sums, grid paths,
maximum subarrays, 0/1 knapsack, and longest common subsequences. The file is
rendered from external Jinja2 templates under `templates/coding_dynamic_programming/`,
and the `coding_dynamic_programming` epoch generator regenerates function,
parameter, and local names every epoch.

`coding_algorithms_validation.jsonl` covers quick sort, merge sort, binary
search, heap search, breadth-first search, depth-first search, B+ leaf search,
binary tree, min-heap, and B+ tree in both Python and C++. Each family has a
validation variant whose names are disjoint from all training names. Every
question names the function or class, fields, methods, and local variables used
by its answer so held-out identifiers can be copied rather than guessed.
`generate_coding_algorithms.py` regenerates the validation file deterministically
and renders randomized training variants from external Jinja2 templates under
`templates/coding_algorithms/`. The focused coding config attaches an
`epoch_generators` entry for `coding_algorithms`, so every epoch re-renders the
training examples with fresh class, method, parameter, field, and local names
that never appear in the validation file or earlier epochs.
Generated identifiers mix plain, snake_case, camelCase, and PascalCase styles so
their subword tokenization matches held-out names. Separate candidate-slot copy
pointers for identifier and number starts and continuations score source
identifier/numeric occurrences from the question and context and add those
scores to the prediction logits; a trained no-copy option suppresses matches
that merely share a prefix.
The start pointer also has a hashed structural-context embedding keyed by the
question's word/punctuation shape and the answer prefix with copied source
identifiers replaced by a marker, so slot choices transfer across freshly named
epoch variants. An auxiliary pointer objective trains the slot choice and
no-copy gate directly, so identifier copying is the skill under test instead of
memorized token identities. The same epoch generator also produces training-only variants for
hash-map, unordered hash-set, stack, and double-ended-queue implementations and
standard-library wrappers, with fresh class, field, method, and local names each
epoch.

`coding_file_io_train.jsonl` and `coding_file_io_validation.jsonl` provide
Python and C++ examples for reading, writing, appending, creating empty files,
creating empty JSON files, reading and writing JSON, and opening, reading, and
writing CSV files. The validation file includes JSON and CSV read/write cases.
`generate_file_io.py` regenerates both files deterministically and produces
fresh function/local names, filenames, and file contents on every epoch through
the focused coding config's `file_io` epoch generator. The static training file
is listed in `bpe_exclude` so these examples do not perturb the BPE merges used
to tokenize validation identifiers.

`generate_design_patterns.py` adds a `design_patterns` epoch generator covering
visitor, decorator, factory, singleton, builder, prototype, map-reduce, adapter,
memento, state, strategy, proxy, facade, and template-method patterns in Python
and C++, plus abstract-interface examples with two or three concrete classes
that allocate instances and call their interface methods. Every epoch generates
new class, property, method, field, parameter, and contained type names.
`coding_design_patterns_validation.jsonl` contains the state-pattern validation
example; training examples are rendered fresh each epoch by the
`design_patterns` generator.

`generate_code_classes.py` adds a `code_classes` epoch generator whose external
Jinja2 templates under `templates/code_classes/` emit Python and C++ programs
that declare three classes and instantiate each class twice. Fresh class,
field, method, label, instance, and result names are generated every epoch.
The final instantiation reuses the earliest declared class more than
`TEXT_COMPLETION_WINDOW` (`128`) tokens after its declaration, forcing the
bounded `answer_memory` cache to carry the earlier class name across graph
windows.

`generate_code_run_requests.py` adds a `code_run_requests` epoch generator whose
external Jinja2 templates under `templates/code_run_requests/` train the model
to answer nested-function extraction requests such as “Given foo.py, write all
nested functions to their own file.” with a `run` tool request whose payload is
Python source code that extracts each nested function into its own `.py` file.
It also renders documentation checks such as “Do we have documentation for the
dummy feature?” where the payload searches `readme.md` (or `README.md`) for the
feature word. Fresh file, function, and feature names are rendered every epoch,
and the static `coding_run_requests.jsonl` corpus contains deterministic
examples including `foo.py` and the `dummy` documentation question.

`generate_code_composition.py` adds a `code_composition` epoch generator for
multi-part refactoring requests. Episodes ask for two through six ordered
refactorings, such as “Rename foo.py to bar.py and then rename its class
OldClass to NewClass.”, and train one tool request per step with accumulated
`tool_reply` context followed by a final summary. The static
`coding_composition.jsonl` corpus includes every length from 2 through 6, and
fresh file, class, method, parameter, and local names are rendered every epoch.

`generate_code_refactorings.py` adds a `code_refactorings` epoch generator whose
external Jinja2 templates under `templates/code_refactorings/` render fresh
class, method, field, property, parameter, local, and loop-variable names every
epoch. It teaches renaming a class property, method, class, local variable,
parameter, and loop variable in both Python and C++, renames one class and all
of its uses while leaving another class and its uses untouched, moves a C++
constructor plus one, two, or three tiny method definitions out of the class
body while keeping declarations in the class, changes a C++ parameter,
field, or local variable type from `int` to `double` or from `char` to the
`Character` class, flattens a nested C++ loop into a single loop with division
and modulo index recovery, unrolls a C++ loop by a factor of four with a
remainder loop, inlines a C++ helper function into its caller, converts a
Python or C++ for loop over a collection into a for-each call whose lambda
holds the loop body, converts a Python for loop over a list into a list
comprehension, splits multiple Python statements on one line onto separate
lines, and changes an array of C++ structs into a struct of separate
field arrays with the matching
`value.field[index]` usage updates, replaces a Python plain dictionary with a
`frozen_dict`, moves a C++ global variable and its
function into a class with private state and public methods, and changes a C++
global variable shared by two threads into `std::atomic<int>` while optionally
surrounding each global access with local-variable updates so the global access
can appear at an arbitrary position, changes a global C++ raw pointer to
`std::shared_ptr`, and changes a local `new`-allocated C++ raw pointer that is
passed to another function into `std::unique_ptr` with `std::move`.

`generate_code_translations.py` adds a `code_translations` epoch generator
whose external Jinja2 templates under `templates/code_translations/` render
fresh C++ to Python and Python to C++ translation examples every epoch. The
programs declare int functions, functions over lists of strings, classes with
int and list-of-string properties and methods, and int and list-of-string
globals used by simple functions.

`generate_stack_trace_fixes.py` adds a `stack_trace_fixes` epoch generator
whose external Jinja2 templates under `templates/stack_trace_fixes/` render a
pasted Python `KeyError` stack trace for an unguarded dictionary lookup and a
corrected program that checks membership before indexing. Fresh function,
dictionary, key, missing-key, caller, and filename names are generated every
epoch, and the stack trace is parsed with `grammars/python_stack_trace.bnf`.

`generate_coding_basics.py` adds a `coding_basics` epoch generator that emits
paired `calculate` tool-call and tool-reply records for Python `len`,
list/tuple indexing, constant-string indexing (with different string values,
local variable names, and indices), `range` (with literal bounds,
local-variable bounds, and steps), C++ for-loop iteration counts and vector
indexing (with literal and local limits, varied starts, and empty or populated
bodies), and C++ return-value questions, with fresh values and names every
epoch. Random numeric literals cycle through decimal, hexadecimal, octal, and
binary encodings (C++ uses decimal, hexadecimal, and binary), and every
question literal matches the expression in its calculator call so digit
copying is trained directly. Inline `[values][index]` questions and short
lists mixing single- and multi-digit values are included so copying complete
list literals, selecting an index, and closing the list after its final item
are all exercised with the scorer phrasing.

`generate_coding_sorting.py` adds a `coding_sorting` epoch generator whose
external Jinja2 templates under `templates/coding_sorting/` render Python list
and C++ `std::vector` sorting questions every epoch. Local variable names,
list lengths, and int, float, or string constants are regenerated each epoch,
paired with `calculate` tool calls using `sorted([...])` and the resulting tool
replies.

`generate_python_exceptions.py` and `generate_cpp_exceptions.py` use external
Jinja2 templates under `templates/python_exceptions/` and
`templates/cpp_exceptions/` to generate Python `try`/`except`/`raise` and C++
`try`/`catch`/`throw` examples. Every epoch varies the function, parameter,
local, and caught-exception variable names, the caught and raised exception
types, and 2-4 distinct dummy function calls (`foo`, `bar`, `zoo`, `dummy`,
and others) inside the `try` block.

`generate_networking.py` uses external Jinja2 templates under
`templates/networking/` to generate Python and C++ TCP clients that open a
socket and send a message, Python and C++ TCP servers that receive one message
and dispatch it to a printing handler, and Python Flask servers that pass a
posted message to a printing handler. Each epoch changes class, method, field,
function, parameter, and local names. `coding_networking_validation.jsonl`
uses disjoint held-out names.

`generate_unit_tests.py` uses Jinja2 templates under `templates/unit_tests/`
to generate Python linked-list iterators that use `yield`, pytest
parameterizations for empty and populated lists, and GoogleTest contract tests
that establish a precondition and check the corresponding postcondition.
Names are regenerated each epoch, with disjoint static validation names in
`coding_unit_tests_validation.jsonl`.

`static_code_generator.py` provides shared Jinja2 rendering for code-answer
families, with one template per family under
`templates/<package>/`. `generate_code_answers.py` renders contextual Python
and C++ answers from `templates/code_answers/`; `generate_code_generation.py`
renders C++, Python, and Rust test and memoization programs from
`templates/code_generation/`; `generate_code_translation_examples.py` renders
C++/Python and Rust/Python translations from
`templates/code_translation_examples/`; `generate_coding_dynamic_programming.py`
renders the dynamic-programming families; `generate_coding_functions.py` renders
small function examples; and `generate_coding_python_arithmetic.py` renders
arithmetic functions that print, log, append to a global list, or remove a
value from it. `generate_code_json_conversion.py` renders Python standard-library
and C++ nlohmann/json examples that serialize and deserialize integers, integer
lists, floating-point values, strings, and mixed-type objects. Its values, list
lengths, strings, object keys, and fields change each epoch. The `code_answers`,
`code_generation`, and
`code_translation_examples` datasets exist only as epoch generators; no static
`curriculum_qa/code*` corpus is retained. Each generator uses deterministic
epoch seeds and multiple variants per family so every epoch renders fresh
function, parameter, class, field, and local names.

By default each expert is scored from `checkpoints/focused-<expert>.pt`, which the
trainer only overwrites when validation accuracy improves, so it holds the
best-validation epoch. Pass `--latest` to score the newest training snapshot
instead (`checkpoints/focused-<expert>.pt.resume-<timestamp>.pt`, the same file
`train.py --resume` loads), which reports the final epoch even when validation
metrics later degraded.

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

Code-answer samples use the same QA schema. The coding expert renders them from
Jinja2 templates on every epoch, with an explicit request in `"question"` and
the full source snippet in `"answer"`. The training encoder preserves code
punctuation, indentation, and line breaks.
Questions can include Markdown. A fenced block tagged `cpp`, `c++`, or
`cxx` contributes C++ syntax, `python` or `py` contributes Python syntax, and
`rust` or `rs` contributes Rust syntax. The surrounding prose contributes
English grammar features.
Translation samples are likewise rendered from Jinja2 templates every epoch.

All training inputs are JSONL QA records. Retrain before using the CLI with
this format. Enter `/help` or `/?` to list the interactive commands. Ordinary
input, including greetings and requests without a question mark, goes to the
model as a question.

The focused math run also uses `curriculum_qa/math_gsm8k.jsonl`, with 200 distinct
short problems from the same training split and numeric final-answer targets.
The selection covers fractions and percentages, money, time and rates, measurement,
and counting.

`arithmetic_addition_generalization.jsonl` adds reversed operand pairs across
no-carry, carry, and mixed-width addition. The held-out score operands do not
occur in this file.

`math_practice.jsonl` contains 300 short arithmetic problems generated with
`python generate_math_practice.py`, covering addition, fractions, linear
equations, percentages, and rectangle perimeters with varied operands. The
focused math configuration also registers epoch generators for fresh basic
math questions with varied operands and equation variable names (`math`),
`math_practice`, Jinja-rendered fraction arithmetic, signed addition and
multiplication expressions, variable-length mean, average, and median sets,
scalar and matrix identity examples, physics formula, physics narrative,
physics mechanics, physics predictions, physics practice, and measurement-file
examples, so every epoch adds new operands, set sizes, expression lengths,
wording, subjects, matrices, and paths; fraction answers are always reduced
fractions for arithmetic questions, while fraction-conversion questions have
exact terminating decimal answers, and generated physics values avoid the fixed
validation holdouts. Signed arithmetic, mean/average/median, and decimal
fraction-conversion examples are paired `calculate` tool calls whose reply
records carry the tool's stdout as the answer; mean questions evaluate
`(a + b + ...) / n` and median questions evaluate `sorted([...])[i]`
expressions. `physics_practice` generates 50 general-prose examples per
epoch from Jinja2 templates with fresh distance, force, energy, voltage, and
kinetic-energy operands. `physics_narrative` generates 403 records per epoch,
`physics_file_measurements` generates 200 paired records, and the mechanics and
prediction generators produce their original 20 and 5 record patterns with fresh
numeric values.

### Physics curriculum

The combined mathematics and physics expert generates 507 physics training
examples per epoch from Jinja2 templates and uses 107 fixed validation examples
from `physics_expert_validation.jsonl`. The held-out numeric operands do not
occur in training. A physics grammar graph identifies formula
results, operands, operators, numeric bindings, and the requested quantity.
The corpus covers kinematics, mechanics, mass-energy equivalence, conservation
of energy, and Planck's relation.
Narrative physics records additionally cover constant-speed division, numerical
Newton's-second-law applications, kilogram-to-gram conversion, acceleration as
velocity change over time, and SI base-unit selection. Their grammar productions
create the same typed formula, binding, operation, and query relations as the
controlled formula records.
Training data sources declare either `"grammar": "general"` or
`"grammar": "physics"`. A physics source that does not construct a specialized
physics graph is rejected with its JSONL filename and line number; it cannot
silently fall back to the general prose graph.
It also contains paired file-tool examples: the model first requests a measurement
file with `cat`, then the returned bindings and formula are parsed by the physics
grammar graph before it produces a numerical conclusion. The held-out file cases
use paths and measurements absent from training.
`physics_context.jsonl` holds one large-context training example containing the
physics formulas, units, and conversion reference text. Its question asks for
25 lightseconds in kilometers and meters, 30 liters in milliliters, and a
Julian year in seconds.

### Logic curriculum

Logic training uses the supervised records in `curriculum_qa/logic*.jsonl`.
The separate `grammars/logic_qa.lark` grammar adds a logic subgraph alongside
the prose graph in training and inference. Repeated propositions share a
node. Directed relations distinguish facts, rule antecedents and
consequents, question assumptions, and candidate conclusions. The grammar
also marks quantifiers, ordering, and cardinality constraints. It represents
the supplied premises and queries, leaving entailment to the model.
For an isolated one-hop diagnostic, use `configs/train-focused-logic-one-hop.json`.
Each adjacent pair changes only the consequent of one implication, so the
same question must elicit different answers. Generate the fixed splits with
`python generate_logic_one_hop.py`. The held-out
`tests/score_logic_one_hop.jsonl` contains 12 pairs and uses exact letter
matching. Count a pair as correct only when both cases pass.
The two-hop follow-up in `configs/train-focused-logic-two-hop.json` inserts
an intermediate proposition and presents each chain in both premise orders.
Generate it with `python generate_logic_two_hop.py`. Each four-row group in
`tests/score_logic_two_hop.jsonl` contains both conclusions in both orders.
The reachability experiment keeps both candidate-concluding rules in every
case and changes which branch the assumption connects to. Generate its fixed
splits with `python generate_logic_reachability.py`. Each four-row group
in `tests/score_logic_reachability.jsonl` tests both connections in both orders.

```bash
./train_curriculum.sh --config configs/train-focused-logic-reachability.json
./score.sh checkpoints/focused-logic-reachability.pt --questions tests/score_logic_reachability.jsonl --count 48 -k test_checkpoint_answer
```

The balanced variant gives each candidate a two-hop chain. Swapping the
two entry edges changes the answer while preserving symbol frequencies.
Regenerate the splits with `python generate_logic_balanced.py`.

```bash
./train_curriculum.sh --config configs/train-focused-logic-balanced.json
./score.sh checkpoints/focused-logic-balanced.pt --questions tests/score_logic_balanced.jsonl --count 48 -k test_checkpoint_answer
```

Run `uv run python probe_logic_candidates.py` to fit a linear and a small
nonlinear readout over the frozen balanced checkpoint's candidate nodes.
The probe selects its epoch on validation and reports exact answers and
complete groups on the held-out split without using the answer decoder.

The joint experiment in `configs/train-focused-logic-candidate.json` trains
the graph encoder, candidate head, and token decoder together. The head
scores grammar-identified candidate nodes and supplies a weighted summary
to the answer slots. Exact candidate answers provide an auxiliary training
label. The model still generates the answer with its token decoder.

The all-in-one configuration enables the candidate head with loss weight `1.0`.
To add the head to an existing trained model, initialize a separate run from
that checkpoint. All existing model weights are reused, the candidate head is
initialized separately, and its feedback is initially zero. The new run starts
with fresh optimizer and epoch state. For example:

```bash
uv run --no-sync python train.py --config configs/train-all-in-one.json \
  --base-checkpoint checkpoints/all-in-one.pt \
  --output checkpoints/all-in-one-candidate.pt
```

To resume this new run, repeat the command with `--resume` and the same base
and output paths. The original head-disabled run cannot be directly resumed
with the candidate head enabled.

`candidate_objective` in the training config selects how the candidate head is
trained. `cross_entropy` (the default) trains directly on the exact candidate
label. `grpo` treats the candidates for one question as a group: each candidate
gets an exact-match reward, the group mean and standard deviation define the
advantage `(reward - group_mean) / group_std`, and the candidate head is updated
with the policy-gradient loss `-advantage * log_probability`. Candidates scoring
above the group average are reinforced while those below it are suppressed.
GRPO requires a positive `candidate_loss_weight`.

```bash
./train_curriculum.sh --config configs/train-focused-logic-candidate.json
./score.sh checkpoints/focused-logic-candidate.pt --questions tests/score_logic_balanced.jsonl --count 48 -k test_checkpoint_answer
```

```bash
./train_curriculum.sh --config configs/train-focused-logic-candidate-grpo.json
./score.sh checkpoints/focused-logic-candidate-grpo.pt --questions tests/score_logic_balanced.jsonl --count 48 -k test_checkpoint_answer
```

```bash
./train_curriculum.sh --config configs/train-focused-logic-two-hop.json
./score.sh checkpoints/focused-logic-two-hop.pt --questions tests/score_logic_two_hop.jsonl --count 48 -k test_checkpoint_answer
```

```bash
./train_curriculum.sh --config configs/train-focused-logic-one-hop.json
./score.sh checkpoints/focused-logic-one-hop.pt --questions tests/score_logic_one_hop.jsonl --count 24 -k test_checkpoint_answer
```
The standalone focused logic config runs the 12-layer graph stack once and
writes `checkpoints/focused-logic-basis.pt`. Each layer learns eight shared
basis matrices. Each relation learns its own coefficients for combining them
into the transformation used by its edges. Set `relation_bases` to vary the
size of the bank while keeping the grammar and data fixed.
The standalone config enables `checkpoint_activations_to_cpu`. During CUDA
training it keeps per-layer checkpoints in pinned system RAM and recomputes
layer intermediates during backpropagation.

The JSON Schemas in `schemas/` describe one record per line. Validate the
curriculum and the scorer inputs with:

```bash
uv run python validate_jsonl.py qa curriculum_qa/*.jsonl
uv run python validate_jsonl.py score tests/score_*.jsonl
```

The checker reports the file and line for invalid records and checks embedded
fork requests as well. Use the trainer's `--check-data` for grammar and
training-configuration checks.
Before graph construction, training also verifies once that every token used by
a validation answer occurs as a target in at least one training answer. This
prevents permanently untrained output rows from flattening validation loss;
the check is not repeated during epochs.
Scorer records use the same typed context array as training records, such as
`[{"type":"text","text":"If A holds then B holds."}]` or `[]`.
The scorer passes this array to the CLI through `--typed-context` and, when a
record declares `output_type`, passes it through `--output-type` (`prose` by
default).

Every QA record has one required `output_type`: `code`, `prose`, or `logic`.
Graph construction represents it with exactly one control node (`<OUTPUT_CODE>`,
`<OUTPUT_PROSE>`, or `<OUTPUT_LOGIC>`) connected to every answer prediction.
The question itself overrides the declared type: asking to "answer in code",
"answer in Java", or "answer in C++" selects `<OUTPUT_CODE>`, and asking to
"answer logically", "answer in logic", or "answer formally" selects
`<OUTPUT_LOGIC>`.

The model can delegate independent deductions with a response such as
`<fork>{"context":[],"question":"Does X follow?","output_type":"logic"}</fork><join>`.
Each fork contains a request with exactly `context`, `question`, and `output_type`.
The worker receives its declared output type, and its context entries
are appended to the parent's context. The CLI pushes up to
four questions onto a per-turn
stack. The tokenizer reserves one token each for `<fork>`, `</fork>`, and
`<join>`.
At the join, the CLI processes independent questions concurrently with the
same checkpoint and original context. After all questions have text answers,
the CLI adds their question–answer exchanges in plan order and asks the model
to answer the original question. A worker can fork its own questions, which
must finish before it returns to its parent. Each question can open one fork
round, with up to four levels and 32 forked questions per turn.
Fork episodes retain their intended answer type throughout the exchange:
`logic` for deductions and `prose` for knowledge questions. The structured
fork request identifies the action independently of that output type.
`logic_practice.jsonl` includes examples for planning, answering worker
questions, and combining their answers.
Workers can also request tools through the same CLI policy as the parent.
The archive and ferry episode in `logic_fork_train.jsonl` demonstrates
two separate curl calls against mock evidence feeds and a joined verdict.
A single fork can also be followed directly by a parent `<tool>…</tool>`
request. This form implicitly joins the worker and the parent tool reply.
The logic expert also uses `logic_fork_train.jsonl` for nested fork training
and `logic_fork_validation.jsonl` for fixed, separate validation episodes.
Its generated reasoning curriculum contains 630 worked logic checks and 140
seven-record nested fork episodes. Training uses the `logic_reasoning` epoch
generator, which renders these examples every epoch from external Jinja2
templates under `templates/logic_reasoning/` with fresh premise, entity, and
device names. No static logic reasoning training file is shipped. The held-out
`logic_reasoning_validation.jsonl` contains 322 records generated from the same
templates; regenerate it with `python generate_logic_expert.py`.
Logic training also uses the `logic_chain_of_thought` epoch generator, which
renders step-by-step arithmetic word-problem episodes from
`templates/logic_chain_of_thought/` with fresh places, purposes, items,
containers, people, prices, percentages, and numbers every epoch. Episodes
cover cafeteria inventory (subtract then add), grouped-item purchases (multiply
then add), and sequential percentage increase/discount problems that reconsider
whether the changes cancel out. Each episode routes its intermediate arithmetic
through `calculate` tool calls with accumulated replies, then finishes with a
chain-of-thought prose answer that states the intermediate results.
The logic scorer also includes a held-out multi-step chain question whose
conclusion requires following three implications from a supplied sensor fact to
the lamp conclusion.
The fork scorer checks the final answer and requires a completed multi-worker
join at both depths on held-out problems.
The main logic expert score also includes a held-out warehouse evacuation
scenario. It combines `not`, `and`, and `or`, requires three implication hops,
and sets `fork_depth` to 2, so the trace must contain multi-worker joins at both
the parent and nested worker levels before the exact conclusion is accepted.

```bash
./score.sh checkpoints/focused-logic-basis.pt --questions tests/score_logic_fork.jsonl --count 3 -k test_checkpoint_answer
```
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
Natural two-hop chains accept arbitrary entity and property text, including
multi-word states and an optional comma before `then`. Questions can introduce
the starting fact directly, as in `Given Mira is striped, is Mira cleared?`.
The graph canonicalizes wrappers such as `it holds that` so the wrapped
consequent connects to an identically worded antecedent in the next rule.
Conditions also have explicit Boolean graph structure. `not` binds most
tightly, followed by `and`, then `or`; their nodes use `logic_negation`,
`logic_conjunction`, and `logic_disjunction` relations instead of relying on
particular entity or property words.
The first shared-base stage includes five training-only records from
`logic_boolean_basics_train.jsonl`: two isolated conjunctions, two isolated
disjunctions, and one isolated negation. Composed Boolean chains remain in the
larger two-hop curriculum.
The advanced logic expert additionally trains on exactly 500 generated records
from `logic_boolean_multihop_train.jsonl`. Every record combines all three
Boolean operators across two to four implication hops; 125 queries are
deliberately not entailed. A separate 100-record validation split uses disjoint
entities, properties, and Boolean expression shapes. Regenerate both files with
`python generate_logic_boolean_multihop.py`.
Because these compositional graphs are substantially larger than the basic QA
graphs, the MoE manifest trains the logic expert with batch size 4 and CPU-backed
activation checkpointing. It fine-tunes at `1e-4` and stops after three validation
checks without improvement. Other experts retain their own optimization settings.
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
The CLI validates the generated call, runs the tool when it is allowed, and
replaces the call with the result as a reply envelope:

```text
<reply><stdout>On branch main</stdout><stderr></stderr><code>0</code></reply>
```

`<stdout>` and `<stderr>` may be empty and `<code>` holds the exit status, which
may be negative. The CLI appends the request and the reply to the record
`context` as a `tool_reply` entry and generates a second answer,
so the model reports the result or decides the next step. It repeats this at
most six times. A request the CLI must not run is printed back unchanged
instead of being executed. A successful `calculate` reply is the exception: its
`<stdout>` value is returned as the answer without a second model pass, because
regenerating it only gives the model another chance to change the digits.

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
A `sed` call takes a workspace file `path`, an `old` string, and a `new`
string. It replaces all literal matches in the UTF-8 file. For example, ask
“replace foo with bar in foo.txt.”
The `run` tool takes a Python source string in `code`, executes it with the
current interpreter in the workspace with a 30-second timeout, and returns its
standard streams and exit status. Model requests are subject to the same
approval policy as other non-read-only tools.

The read-only `wikipedia` tool takes a natural-language `query`, searches the
English Wikipedia API, and returns the leading page's title, URL, and a bounded
plain-text introduction. It runs without a permission prompt, like the
read-only `calculate` tool. The read-only `local_database` tool answers fact
lookups from the graph at `knowledge/graph.jsonl` (regenerate it with
`build_knowledge_graph.py`): it takes a `subject` and a `relation`, where the
relation is one of the seven interrogatives `who`, `what`, `when`, `where`,
`why`, `which`, `how`, and returns the matching triples' objects, or a nonzero
reply with `<stderr>not found</stderr>` when no triple matches. Subjects match
case-insensitively, ignoring extra whitespace and a leading “the”. The
`fact_lookup` generator trains the model to emit these lookups for independently
phrased fact questions and to restate the reply, so fact questions are answered
by retrieval rather than recall. The agent/tool expert uses fork/join episodes in
`curriculum_qa/knowledge_fork_qa.jsonl`: one worker routes the factual question
to Wikipedia while a second worker independently queries the local database.
Each worker receives its tool reply before summarizing its evidence. The parent
joins their findings and answers only from supported
evidence. A failed search is reported and prompts clarification rather than an
invented fact.
Both search tools skip `.git`, `.venv`, `__pycache__`, `.pytest_cache`, and
`checkpoints`, and return at most 100 results. `grep` reports when it skips
non-UTF-8 files.

The Git tool runs the requested `git` subcommand in the workspace with paging
disabled. Every executed workspace tool returns the program's standard output,
standard error, and exit status as a reply envelope; a nonzero status is
reported to the model rather than raised as an error. The `unix_routing` generator's examples train these request-to-tool-call
patterns as masked tool-call answers.

### Which tools the CLI runs

Any program name is a valid request. The CLI runs it with the argument vector
the model gave, in the workspace directory, with a 30-second timeout. Only
commands listed in `whitelist.json` in the project directory run without asking:

```json
[
  "cat",
  "git",
  "grep"
]
```

Every other request prompts first:

```text
Model requests: zip -r backup.zip reports
Allow this command? [y/N]
```

An allowed command is added to `whitelist.json`, so later sessions run it
without asking. Delete entries from that file to revoke the approvals. A refused
command is added to `denylist.json` as the argument vector that was refused, and
denied commands are never run or asked about again:

```json
[
  ["git", "restore"],
  ["rm", "-rf"]
]
```

The denylist is matched against the start of the requested argument vector and
checked before the whitelist, so `git restore src/app.py` is blocked even when
`git` is whitelisted while `git status` still runs. `git restore` and `rm -rf`
are denied in every session; delete entries from `denylist.json` to reconsider
the ones the CLI recorded. Any request in a session without a terminal is denied
and printed back unchanged. Pass `--no-execute` to disable execution entirely;
the scorer always uses it so scoring compares requests without running them.

The general and tool-routing training profiles also include
`curriculum_qa/tool_routing_nl2bash.jsonl`, adapted from the
[NL2Bash training split on Hugging Face](https://huggingface.co/datasets/dilkushsingh/NL2Bash/blob/92e658b3784e9841571949cb5490ab55c4cd79c3/NL2bash_train.csv).
The dataset card lists an MIT license and credits NL2SH-ALFA, InterCode-Bash,
and tldr-pages among its sources. The subset paraphrases requests, replaces
placeholder refs with concrete examples, and converts supported read-only Git
commands into the CLI's JSON tool-call format.

The focused tool-use corpus also adapts the same pinned training split into 100 QA records
in `curriculum_qa/tool_hf_nl2bash_*.jsonl`. The examples rewrite the requests for this workspace and
use structured calls for read-only file and Git operations. Some search templates are adapted
to multiple workspace queries.
The focused tool-use corpus also includes 50 regex searches in
`curriculum_qa/tool_hf_nl2bash_regex.jsonl`, adapted from the same training split.
These examples use Python-compatible expressions and read-only searches of repository files.

Both profiles also include the `routing_linux_readonly` generator, which
samples paths from the current repository every epoch and covers bounded file
reads, whitespace field extraction, regex searches, and filename glob searches
through the CLI's read-only workspace tools.

The focused tool-use topic also trains on the `unix_*` epoch generators,
which render the command shapes for `echo`, `printf`, `strings`, `locate`,
`uniq`, `tee`, `cmp`, `diff`, `zip`, `unzip`, `zcat`, `cp`, `mv`, `chown`,
`chgrp`, `shopt`, `type`, `trap`, `ulimit`, `cd`, `time`, `sleep`, `usleep`,
`xargs`, `yq`, `whoami`, `which`, and `busctl` from Jinja2 templates with
fresh file, directory, user, and group names every epoch. Like every other
tool corpus, each answer is a tool request with the program name and its
argument vector, for example
`<tool>{"name":"zip","arguments":{"args":["-r","backup.zip","reports"]}}</tool>`.
The `routing_generalization` generator keeps the 38 paraphrased routing
examples for the command shapes used by expert scoring as deterministic
anchors and adds fresh name-varied variants every epoch, so those shapes are
reinforced without copying the held-out scoring questions.

`generate_tool_routing.py` is an epoch generator for the synthetic routing
corpus: deterministic anchors plus freshly drawn expansion records every
epoch, covering 117 tools.
Scoring compares the emitted request and never
executes it, so the generator invents tool names freely: 97 names of one to ten
letters, some hyphenated, each paired with freshly drawn argument lists and
varied phrasings. Each invented call carries one to ten parameters in short
flag (`-x`), flag-with-value (`-y dummy`, `-w 123`), long flag (`--foobar`,
`--foobar value`), positional, POSIX absolute (`/foo/bar.txt`) and Windows
(`c:\a\b.md`) shapes, and every parameter is quoted verbatim in the question so
the answer is a copy task. Each epoch-specific base example is followed by a
variant that changes one argument or swaps two adjacent arguments in both the
question and expected call.
Fixed anchors stay active every epoch. The fixed `ulimit -n` examples stay
unpaired because their prompts have no variable argument. The scorer includes
held-out one-argument variants of five hand-written routing prompts, plus two
Git status prompts that check whether the requested flag order is preserved.
The same argv form is used throughout the generated tool corpora.
Shell syntax that has no single command, such as a
pipeline or a loop, uses `bash` with `["-c", "..."]`. The CLI runs any of these
requests once the user has approved the command. Scoring passes `--no-execute`,
so it compares the request without running anything.

The focused tool-use topic also trains the reply leg of the exchange through
the `reply_*` epoch generators. Each record replaces the call with its
matching `tool_reply` entry in `context` and asks for the answer after the
reply, including empty output, stderr-only failures, and nonzero exit
statuses, with file names resampled every epoch. The `wikipedia` epoch generator
renders fresh curl-based Wikipedia API requests with new arbitrary query phrases
on every epoch; it is enabled in the all-in-one and focused-tools configurations.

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

`focused_learning.py` first trains one shared base checkpoint. The default manifest combines
two-hop logic, basic fork/join dispatch, basic tool calls, tool-backed basic mathematics, basic
prose, context recall, reading, and coding foundations in that single training run, which writes
`focused-base-basic-prose.pt`.

Only after the base run does the workflow initialize independent experts from
`focused-base-basic-prose.pt`. The default experts cover advanced agent/tool orchestration, combined higher
mathematics and physics, higher logic, coding, and prose. Their task vectors are merged with MergeKit; no expert trains on
top of another expert. Each topic's `base_replay` list selects only its relevant prerequisite data:
logic replays basic two-hop and Boolean logic, agent orchestration replays dispatch and tools, math
replays basic math while training on the physics corpus from its first phase, and the prose expert
replays the prose prerequisites. Coding uses only its specialist data. Duplicate paths
already present in an expert are trained only once, and conflicting split declarations are rejected.
`base_replay_priority` keeps selected prerequisites active from the first expert curriculum phase;
its setting wins when an expert repeats the same path. Each specialist also uses its own practice corpus. The coding expert uses
`coding_python_arithmetic.jsonl` for arithmetic functions that print, log,
append to a global list, or remove a value from it, plus the Python and C++
algorithm and data-structure pairs generated by the coding-algorithms templates, file I/O
examples in `coding_file_io_train.jsonl`, concrete-list sorting examples
generated by the `coding_sorting` templates, nested-function extraction
run-request examples generated by the `code_run_requests` templates, two-to-six-step
composition episodes generated by the `code_composition` templates, design patterns
generated by the `design_patterns` templates, code refactorings generated by the
`code_refactorings` templates, C++/Python translation examples generated by the
`code_translations` templates, dynamic-programming, code-answer,
code-generation, translation-example, and function examples generated by the
`coding_dynamic_programming`, `code_answers`, `code_generation`,
`code_translation_examples`, and `coding_functions` templates, TCP/Flask
examples generated by the `networking` templates, unit-test examples generated
by the `unit_tests` templates, and fresh randomized identifier variants
regenerated every epoch by the coding topic's `epoch_generators` entries, held
out against `coding_algorithms_validation.jsonl`,
`coding_file_io_validation.jsonl`, and `coding_design_patterns_validation.jsonl`.
Networking and unit-test names are held out in
`coding_networking_validation.jsonl` and `coding_unit_tests_validation.jsonl`.
To run the workflow:

The base run uses a learning rate of `3e-4`. Experts inherit the lower
`1e-4` rate from the manifest's shared training settings, limiting destructive
changes to the shared graph representation and keeping merged task vectors smaller.
Experts stop after three validation checks without sufficient improvement. The base run uses the
same patience and runs for at most 12 epochs.

```bash
uv sync
./train_MoE.sh
./train_MoE.sh --resume
./cli.sh checkpoints/focused_merged.pt
```

After an interrupted run, `--resume` restores stages and experts that have training snapshots,
reuses existing outputs without snapshots, and trains later targets that have not started. It then
performs the merge normally. The manifest and training settings must remain compatible with the
snapshots under the same restrictions as `train.py --resume`.

The default `base_stages` array contains one shared base run with a name, output checkpoint, data,
and training overrides. Its output must equal `base_checkpoint`. Each topic must explicitly list
the relevant base paths under `base_replay`;
an empty list disables replay for that expert. A replay path that is not part of a base stage is
rejected. The default merge is
TIES with the base checkpoint as its base. The manifest's `training` object applies to every
base run and topic; run- or topic-specific `training` objects override it. A base run or topic
may also declare `epoch_generators`, which is forwarded to its generated training config. Paths in the
manifest are relative to the manifest. Generated, fully resolved training configs are retained in
`<merged output directory>/.focused-configs/` for reproducibility. To repeat only the merge after
changing its method or parameters, use `--skip-training`.

To retrain one expert without touching the others, pass `--expert`:

```bash
./train_MoE.sh --expert math
./train_MoE.sh configs/focused-learning-MoE.json --expert agents
```

The name may be the manifest topic name or the checkpoint name, so `math`,
`focused-math.pt`, and `focused-math` all select the math expert; `agents` selects
the agent-and-tool orchestration expert. The run reuses the existing base
checkpoint instead of retraining it, trains only that topic, and skips the merge,
leaving `checkpoints/focused-<expert>.pt` for `./score_experts.sh`. It fails if
the base checkpoint is missing; run the full workflow first. `--expert` cannot be
combined with `--skip-training`. Use `--resume --expert NAME` to resume only one expert.
`--resume` cannot be combined with `--skip-training`.

The merged `.pt` is a normal GLLM inference checkpoint. It records the MergeKit method, base,
inputs, and parameters under its `merge` metadata key. MergeKit combines model weights only; the
merged checkpoint is not a resumable optimizer snapshot.

The trainer validates each JSONL record before splitting grouped questions
between training and validation. Validation answers may only use target tokens
that occur in training answers (or in the base checkpoint's trained-token
record), so every validation token receives training signal; random-split
validation groups that violate this move into training.
Set `batch_size` in the training config or pass `--batch-size` to `train.py`
to control how many graphs share an optimizer step. Each epoch reports
training graphs per second before validation.
Every training config explicitly declares its initial `adamw_learning_rate`
and `muon_learning_rate`. `--adamw-learning-rate` and `--muon-learning-rate`
override those values for a single run; otherwise the trainer uses the merged
config values and records them in the checkpoint and metrics log. Every
training config also declares its `optimizer`: `adamw` (the default) or
`muon`. Muon uses momentum and Newton-Schulz orthogonalization for hidden
transformation matrices at `muon_learning_rate`, treating each relation basis
independently. Embeddings, relation coefficients, readout heads, biases and
normalization parameters use AdamW at `adamw_learning_rate`, preserving the
configured learning-rate multipliers for copy heads. The muon rate applies
only to muon runs; AdamW runs leave the muon metrics column empty.
The hybrid optimizer requires a fresh run after changing from the previous
Muon optimizer layout. `--optimizer` overrides the config value for a single run.
Every training config also sets `pause_tokens` to the number of masked
`<PAUSE>` tokens inserted at the end of each question.
Training runs for the configured number of epochs by default and saves the
best validation checkpoint. Set `"patience": null` in the training config to
disable early stopping, or set it to a positive integer to stop after that
many epochs in which neither training loss nor validation metrics improve
sufficiently. Early stopping is deferred until the final curriculum priority
stage so prerequisite-only epochs cannot terminate a run before its expert
data becomes active. Training aborts with an error after
`--max-nonfinite-streak` (default 50) consecutive non-finite losses: skipping
a diverged batch leaves the weights untouched, so a sustained streak cannot
recover on its own. An epoch whose validation loss or accuracy is non-finite
never becomes the best checkpoint, and the plateau scheduler scores it as the
worst possible loss.
Related QA variants remain in one split to prevent train/validation leakage.
The `omitted_log` records skipped input files. Set `device` in the config
to `auto`, `cpu`, or `cuda`.
Set `"precision": "float16"` in `configs/train-config.json` or in a JSON
override passed via `--config` to enable mixed precision on CUDA or ROCm.
Matrix products use FP16 while graph reductions,
cross-entropy, model parameters, and AdamW state use FP32. The trainer scales
gradients and unscales them before clipping. Compare peak allocated GPU memory
in the diagnostics JSON at the same width, depth, and batch size before
increasing model size. FP32 is the default.

The candidate head is disabled when `candidate_loss_weight` is zero. A positive
weight enables it, and `candidate_objective` chooses its loss: `cross_entropy`
or `grpo` (see the logic candidate experiment below).

For a CPU-only setup, install PyTorch first, then the project before running
the tests:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
./run_tests.sh
```

For GPU support, install the PyTorch build matching your CUDA setup instead.

For GPU training on this machine, run `./install.sh`: it syncs the uv
environment while skipping PyTorch (`uv sync --no-install-package torch`) and
then installs a GPU-enabled build separately — the ROCm nightly by default, or
the backend named by `ROCM_TORCH_BACKEND` — and verifies HIP/CUDA support.
PyTorch is deliberately installed outside the uv lockfile: never run a bare
`uv sync` or `uv run`, which would reinstall the lockfile's PyPI wheel over
the GPU build. Use `uv run --no-sync` or `.venv/bin/python` for one-off
commands, and re-run `./install.sh` after dependency changes.
