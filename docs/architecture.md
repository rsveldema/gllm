# Model architecture

This page explains the graph model in
[`src/gllm/model.py`](../src/gllm/model.py). It starts with the idea behind the
model and then describes the implementation.

## The idea in one minute

The parser already knows which pieces of the input are related. It turns those
relationships into a directed, labeled graph. The model uses that graph as its
communication map.

For example, a parser might represent “the dog barks” with relationships like
these:

```mermaid
flowchart LR
    THE["the"] -->|determines| DOG["dog"]
    DOG -->|agent-of| BARKS["barks"]
    BARKS -->|fills| SLOT["prediction slot"]

    classDef token fill:#e8f0fe,stroke:#3367d6,color:#174ea6
    classDef slot fill:#fce8e6,stroke:#d93025,color:#a50e0e
    class THE,DOG,BARKS token
    class SLOT slot
```

An edge says **where information may travel** and its label says **how to
interpret that information**. The model learns what an `agent-of` message
means, but it does not have to discover that `dog` and `barks` are connected.

This is the key difference from a Transformer:

- A Transformer computes query/key scores to decide which tokens should
  communicate.
- This model follows relationships supplied by the grammar and graph builder.

There is no query/key/value (Q/K/V) attention in this architecture.

## From input to prediction

The complete path is:

```mermaid
flowchart TB
    INPUT["Input text or code"]
    PATCHER["Prose patcher"]
    PARSER["Grammar and graph builder"]
    GRAPH["Nodes + labeled, directed edges"]
    EMBED["Node embeddings"]
    L1["Relational graph layer 1"]
    LN["Relational graph layer N"]
    HEAD["Prediction head"]
    RESULT["Next node label"]

    INPUT --> PATCHER
    PATCHER --> PARSER
    PARSER --> GRAPH
    GRAPH --> EMBED
    EMBED --> L1
    L1 --> LN
    LN --> HEAD
    HEAD --> RESULT

    classDef fixed fill:#e6f4ea,stroke:#188038,color:#137333
    classDef learned fill:#e8f0fe,stroke:#3367d6,color:#174ea6
    class PATCHER,PARSER,GRAPH fixed
    class EMBED,L1,LN,HEAD learned
```

The prose patcher, parser, and graph builder all run before the model. The
model receives:

- one vocabulary ID for each graph node;
- edges grouped by relationship type;
- optional edge values, used as weights or positions.

The model returns vocabulary scores for prediction nodes. Other heads support
copying identifiers and decimal, hexadecimal, octal, and binary literals and,
when enabled, ranking answer candidates.

## Why patch prose before parsing?

People express the same meaning with different surface forms. A grammar that
listed every contraction, spelling variation, and informal synonym would be
larger and would produce unnecessary distinctions in the graph. The prose
patcher rewrites recognized forms to one canonical form before the grammar
sees them.

For example:

```text
Yeah, I'm ready and you're welcome.
                |
                v
yes, i am ready and you are welcome.
                |
                v
grammar parse and relationship graph
```

The canonical replacements come from
[`grammars/prose_normalizations.csv`](../grammars/prose_normalizations.csv).
That table covers contractions such as `I'm` -> `i am`, informal forms such as
`yeah` -> `yes`, synonyms, and number words. Related CSV tables canonicalize
word forms and repair recognized typos:

- [`grammars/word_forms.csv`](../grammars/word_forms.csv) folds listed word
  variants and synonyms to the grammar's canonical vocabulary.
- [`grammars/typo_fixes.csv`](../grammars/typo_fixes.csv) repairs known
  misspellings such as `teh` -> `the`.

The patcher also normalizes prose case and punctuation that would otherwise
confuse sentence parsing. Technical fragments need different treatment: file
names, URLs, paths, glob patterns, inline calls, and similar fragments are
protected or turned into quoted mentions so their internal spelling is not
mistaken for English grammar.

This division is intentional:

- **The patcher handles lexical equivalence:** two recognized surface forms
  that should mean the same thing become the same parser input.
- **The grammar handles structure:** it decides how canonical words form
  phrases and which relationships become graph edges.
- **The model handles learned composition:** it learns how information should
  change as it travels over those supplied relationships.

Adding a synonym to a grammar production would give a lexical variation a
structural meaning. Instead, new recognized contractions, informal forms, and
synonyms belong in the CSV-backed patcher tables.

## What is a node?

A node is one item in the graph, not necessarily one word. Depending on the
grammar, nodes can represent source tokens, grammar structure, semantic labels,
or empty slots where a label must be predicted.

Every node starts as an integer vocabulary ID. `node_embedding` converts that
ID into a vector of `hidden_dim` numbers. These numbers are learned features;
they are the node's working memory while messages move through the graph.

All node vectors together have shape:

```text
[number of nodes, hidden_dim]
```

## What happens in one graph layer?

A `RelationalGraphLayer` performs two jobs: it exchanges information along
edges, then it refines each resulting node vector.

### 1. Send messages along known relationships

Consider an edge from node A to node B labeled `agent-of`. The layer:

1. reads A's current vector;
2. transforms it using the learned transform for `agent-of`;
3. adds the resulting message to B.

All edges with the same label use the same transform. Different labels can
therefore carry different meanings: an `agent-of` edge need not treat a vector
like a `determines` edge.

When several edges of the same relationship enter one node, their messages are
averaged. Results from different relationship types are then added together.
The layer also includes a transformed copy of the node's own vector, so a node
does not depend only on its neighbors.

Each relationship transforms every distinct source node once rather than once
per edge, and rotary tables are computed once per encode call and reused by
all layers. When a relationship connects every source to every destination
with weights that depend only on the source, all destinations receive the same
pooled message, so the layer computes that sum once and broadcasts it instead
of scattering one message per edge. This keeps inference forward cost roughly
constant as an answer prefix grows.

During training, a batched graph's size boundaries let the same broadcast apply
per graph component. Relation transform matrices are built for all active
relations in one operation, source transforms share a single normalized-node
gradient buffer, and weights of one are skipped instead of scaling every
message. These keep backward memory traffic and gradient allocations far lower
than scattering gradients per edge or per relation.

The whole layer can be pictured as:

```mermaid
flowchart TB
    X["Current vectors"]
    EDGES["Grammar edges"]
    PREGRAPH["RMSNorm"]
    REL["Relationship transform"]
    POOL["Average by destination"]
    SELF["Self transform"]
    ADD["Combine"]
    ACT["GELU and dropout"]
    GSCALE["Graph residual scale"]
    GRAPHADD["Add graph residual"]
    PREFFN["RMSNorm"]
    FFN["Gated feed-forward network"]
    FSCALE["FFN residual scale"]
    FFNADD["Add FFN residual"]
    OUT["Updated vectors"]

    EDGES --> REL
    X --> PREGRAPH
    PREGRAPH --> REL
    REL --> POOL
    PREGRAPH --> SELF
    POOL --> ADD
    SELF --> ADD
    ADD --> ACT
    ACT --> GSCALE
    X --> GRAPHADD
    GSCALE --> GRAPHADD
    GRAPHADD --> PREFFN
    PREFFN --> FFN
    FFN --> FSCALE
    GRAPHADD --> FFNADD
    FSCALE --> FFNADD
    FFNADD --> OUT

    classDef supplied fill:#e6f4ea,stroke:#188038,color:#137333
    classDef learned fill:#e8f0fe,stroke:#3367d6,color:#174ea6
    class EDGES supplied
    class PREGRAPH,REL,POOL,SELF,ADD,ACT,GSCALE,PREFFN,FFN,FSCALE learned
```

### 2. Refine the result

RMSNorm is applied before the graph update. The combined graph information
passes through GELU and dropout, is multiplied by a learned residual scale,
and is added to the unchanged layer input. A second RMSNorm prepares that
result for a gated feed-forward network. Its scaled output is added through a
second residual connection.

Inside that feed-forward stage, each node follows the same path:

```mermaid
flowchart LR
    INPUT["Graph-updated vector<br/>width H"]
    NORM["RMSNorm"]
    H["Normalized vector<br/>width H"]
    VALUE["Value projection<br/>H to mH"]
    GATE["Gate projection<br/>H to mH"]
    SILU["SiLU"]
    PRODUCT["Elementwise product"]
    INNERDROP["Dropout"]
    PROJECT["Output projection<br/>mH to H"]
    OUTERDROP["Dropout"]
    SCALE["Learned residual scale"]
    ADD["Add residual"]
    RESULT["Refined node vector<br/>width H"]

    INPUT --> NORM
    NORM --> H
    H --> VALUE
    H --> GATE
    GATE --> SILU
    VALUE --> PRODUCT
    SILU --> PRODUCT
    PRODUCT --> INNERDROP
    INNERDROP --> PROJECT
    PROJECT --> OUTERDROP
    OUTERDROP --> SCALE
    SCALE --> ADD
    INPUT --> ADD
    ADD --> RESULT

    classDef learned fill:#e8f0fe,stroke:#3367d6,color:#174ea6
    class VALUE,GATE,PROJECT,SCALE learned
```

Here `H` is `hidden_dim` and `m` is `ffn_multiplier`. Separate projections
create a value and a SiLU gate in the wider `mH` space. Their elementwise
product selects which expanded features pass through. The output projection
returns to `H`, allowing the scaled result to be added to the branch input.

The residual connections preserve the previous vector while new information
is added. Stacking layers lets information travel farther: after one layer a
node can use its direct neighbors; after two layers it can also use neighbors
of those neighbors.

For example, consider “John brought his dog to the vet.” A simplified grammar
graph could contain these relationships:

```mermaid
flowchart LR
    JOHN["John"] -->|agent| BROUGHT["brought"]
    DOG["dog"] -->|theme| BROUGHT
    JOHN -->|possessor| DOG
    VET["vet"] -->|destination| BROUGHT
    HIS["his"] -->|determines| DOG
    THE["the"] -->|determines| VET

    classDef person fill:#e8f0fe,stroke:#3367d6,color:#174ea6
    classDef action fill:#fef7e0,stroke:#f9ab00,color:#b06000
    class JOHN,VET person
    class BROUGHT action
```

After one layer, `brought` can combine information from the agent (`John`),
the thing moved (`dog`), and the destination (`vet`). The `dog` node can also
combine its noun meaning with its possessor and determiner. After another
layer, information such as “John's dog” can reach `brought` through `dog`.
The grammar supplies these routes; the learned relationship transforms decide
how each incoming role changes the destination node's features.

## How relationship transforms are stored

A separate full matrix for every relationship would use many parameters and
would give rare relationships little shared training signal. Instead, each
layer learns:

- a small bank of `relation_bases` matrices; and
- a short list of mixing coefficients for every relationship.

The transform for a relationship is a weighted mixture of the shared basis
matrices. Relationships can specialize through their coefficients while still
sharing the basis bank. Each graph layer owns a separate bank, so the meaning
of a relationship can be processed differently at different depths.

### Storage for the example

For “John brought his dog to the vet,” assign each graph node an index:

| Node index | Label |
| ---: | --- |
| `0` | `John` |
| `1` | `brought` |
| `2` | `his` |
| `3` | `dog` |
| `4` | `the` |
| `5` | `vet` |

The edges are not stored as one dense node-by-node matrix. They are grouped by
relationship in `edge_index_by_relation`. Each group has a source row and a
destination row:

```text
agent:      source [0]    destination [1]      # John -> brought
theme:      source [3]    destination [1]      # dog  -> brought
possessor:  source [0]    destination [3]      # John -> dog
destination: source [5]   destination [1]      # vet  -> brought
determines: source [2, 4] destination [3, 5]   # his -> dog, the -> vet
```

The names above become integer relationship IDs at runtime. For example, the
`agent` group is a tensor with shape `[2, 1]`, while `determines` has shape
`[2, 2]`. This sparse representation stores only relationships that exist.

The layer does not store a separate full transform for `agent`, `theme`, and
every other relationship. It constructs each transform from the same basis
bank:

```mermaid
flowchart LR
    BASES["Shared basis matrices<br/>B1, B2, ..., Bk"]
    COEFF["agent coefficients<br/>c1, c2, ..., ck"]
    MIX["Weighted mixture"]
    TRANSFORM["agent transform<br/>W_agent"]
    JOHN["John vector<br/>h_John"]
    MESSAGE["agent message<br/>h_John W_agent"]
    BROUGHT["brought node"]

    BASES --> MIX
    COEFF --> MIX
    MIX --> TRANSFORM
    TRANSFORM --> MESSAGE
    JOHN --> MESSAGE
    MESSAGE --> BROUGHT

    classDef learned fill:#e8f0fe,stroke:#3367d6,color:#174ea6
    class BASES,COEFF,TRANSFORM learned
```

In formula form, `W_agent = c1 B1 + c2 B2 + ... + ck Bk`. The `John` vector is
multiplied by `W_agent`, and that message is routed to node `1` (`brought`) by
the stored edge. The same basis matrices are mixed with different coefficients
to create `W_theme`, `W_possessor`, and the other relationship transforms.

## Edge values and position

Most edge values are ordinary weights: they scale a message before it reaches
the destination.

Some relationships are marked as rotary relationships. For these, the edge
value is a source position rather than a strength. The layer rotates pairs of
message channels according to that position. This preserves order when
several source nodes would otherwise be averaged into an unordered group.

In short:

| Edge kind | Meaning of edge value | Operation |
| --- | --- | --- |
| Ordinary | Message strength | Multiply the message |
| Rotary | Source position | Rotate channel pairs |

## How predictions are produced

After the final graph layer, a parameter-free RMSNorm normalizes each node
vector. The residual stream grows with the number of layers, so this final
normalization keeps the readout scale independent of depth. Different readout
heads use those vectors:

- `output_projection` maps a node vector to one score per vocabulary item. It
  is the normal next-label prediction path.
- `copy_start_head` chooses a source identifier or numeric literal when a
  copied value begins. `copy_context_head` can adjust that choice using its
  context.
- `copy_continuation_head` handles later pieces of a copied identifier or
  number, where the visible prefix limits the candidates.
- If `qa_enabled` is true, `answer_projection` scores candidate answers. A
  weighted candidate summary is passed through `candidate_feedback` and added
  to the relevant prediction slots before vocabulary prediction.

The copy and candidate paths do not change graph routing; they are alternative
ways to read the final node vectors.

## Code map

The main implementation is in
[`src/gllm/model.py`](../src/gllm/model.py):

| Code | Responsibility |
| --- | --- |
| `_rotate_messages` | Encodes source position by rotating channel pairs. |
| `RelationalGraphLayer` | Performs one round of relationship-based message passing and refinement. |
| `RelationalGraphPredictor.encode` | Embeds nodes and runs the graph-layer stack. |
| `RelationalGraphPredictor.forward` | Encodes all nodes and produces vocabulary scores. |
| `RelationalGraphPredictor.decode_answers` | Reads selected prediction nodes and optional answer candidates. |

## Main configuration fields

| Field | Default in base config | Meaning |
| --- | ---: | --- |
| `hidden_dim` | `1024` | Numbers in each node vector. |
| `layers` | `12` | Message-passing rounds. |
| `relation_bases` | `8` | Shared matrices used to build relationship transforms in each layer. |
| `ffn_multiplier` | `2` | Gated feed-forward inner width relative to `hidden_dim`. |
| `dropout` | `0.1` | Regularization used in graph updates and feed-forward networks. |

The focused coding configuration uses `hidden_dim = 512`. These values are
stored in checkpoint metadata. Training metrics also record `layers`, `dtype`,
`hidden_dim`, total `parameters`, and `ffn_multiplier`.

## A compact technical summary

For readers familiar with graph neural networks, this is a residual relational
graph network. Each layer builds a relation matrix from a learned basis
decomposition, transforms source features, mean-pools messages per relation and
destination, and sums the relation results. Pre-branch RMSNorm, full-strength
initialized learned residual scales, and a gated SiLU MLP complete the layer;
a parameter-free RMSNorm normalizes the readout after the stack. The graph is
fixed by the grammar pipeline; the feature transformations are learned.
