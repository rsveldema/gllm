"""Cross-sentence entity graph for reading-comprehension prose QA.

The per-sentence grammar relations in ``simple_english.bnf`` stay inside one
sentence, so questions whose answer requires linking a question term to a
context entity — or a pronoun to its antecedent — have no message-passing
path. This module adds that path: one node per entity mention, coreference
edges from each antecedent mention to the pronouns that follow it, and bridge
edges from context mentions to the question terms that repeat them.
"""

from __future__ import annotations

import re

from .bpe import ByteBPE


PROSE_RELATIONS = frozenset({
    "prose_lexeme", "prose_coreference", "prose_query", "prose_bridge",
})
PROSE_LABELS = frozenset({"prose:mention", "prose:pronoun", "prose:query"})

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*|\d+(?:[.:]\d+)?")
_PRONOUNS = frozenset({
    "he", "she", "it", "they", "him", "her", "hers", "his", "its", "their", "theirs", "them",
})
# Function words that never name an entity on their own.
_STOPWORDS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "and", "or", "but", "so", "if",
    "then", "than", "as", "at", "by", "for", "from", "in", "into", "of", "off", "on",
    "onto", "over", "to", "up", "with", "without", "about", "after", "before", "during",
    "near", "under", "above", "across", "against", "along", "among", "around",
    "because", "been", "being", "each", "either", "enough", "every", "few", "here",
    "how", "itself", "many", "more", "most", "much", "neither", "never", "not", "now",
    "often", "once", "only", "other", "out", "own", "per", "same", "several", "should",
    "since", "some", "such", "there", "through", "throughout", "too", "toward", "until",
    "very", "was", "well", "were", "what", "when", "where", "which", "while", "who",
    "whom", "whose", "why", "will", "within", "would", "your",
    "is", "are", "am", "be", "do", "does", "did", "has", "have", "had", "can",
    "could", "may", "might", "must", "shall", "get", "got", "make", "makes", "made",
})
_NON_ENTITY = re.compile(r"complete the (?:code|json)|<tool>|</reply>", re.IGNORECASE)


def _words(text: str) -> list[str]:
    return _WORD.findall(text)


def _is_name_word(word: str) -> bool:
    return (word[0].isupper() and word[1:].islower()) or (word.isupper() and len(word) > 1)


def _mentions(text: str) -> list[tuple[str, str]]:
    """Return (kind, key) mention candidates in text order.

    Kinds are "mention" for entity names and content words, and "pronoun" for
    personal pronouns, which coreference resolves separately.
    """
    words = _words(text)
    mentions: list[tuple[str, str]] = []
    index = 0
    while index < len(words):
        word = words[index]
        lowered = word.lower()
        if lowered in _PRONOUNS:
            mentions.append(("pronoun", lowered))
            index += 1
            continue
        if _is_name_word(word) and lowered not in _STOPWORDS:
            name = [lowered]
            while (
                index + 1 < len(words)
                and _is_name_word(words[index + 1])
                and words[index + 1].lower() not in _STOPWORDS
            ):
                index += 1
                name.append(words[index].lower())
            mentions.append(("mention", " ".join(name)))
            index += 1
            continue
        if lowered not in _STOPWORDS and len(lowered) > 2 and not lowered.isdigit():
            mentions.append(("mention", lowered))
        index += 1
    return mentions


def prose_graph(
    premises: list[str], question: str, tokenizer: ByteBPE,
) -> tuple[list[str], list[tuple[str, int, int, float]], int] | None:
    """Build the cross-sentence entity graph, or None when it has no bridges.

    Context mentions are the antecedents: repeated names share one node,
    pronouns receive a coreference edge from the nearest preceding mention,
    and each question term
    gets its own node with a bridge edge from the context mention it repeats.
    Returns None for records that are not prose QA — tool envelopes, code
    completion, or questions sharing no entity with the context — so grounded
    domains keep their purpose-built subgraphs.
    """
    if _NON_ENTITY.search(question):
        return None
    context_mentions = [
        (kind, key)
        for text in premises
        for kind, key in _mentions(text)
    ]
    question_mentions = _mentions(question)
    if not context_mentions or not question_mentions:
        return None

    labels: list[str] = []
    edges: list[tuple[str, int, int, float]] = []

    def node(label: str) -> int:
        labels.append(label)
        return len(labels) - 1

    def edge(name: str, source: int, target: int, weight: float = 1.0) -> None:
        edges.append((f"prose_{name}", source, target, weight))

    def lexemes(index: int, key: str) -> None:
        # The prose graph is not exempt from the forward-edge invariant, so
        # the mention node (created first) sources the lexeme edges.
        start = len(labels)
        for word in key.split():
            for token in tokenizer.encode(word):
                labels.append(f"answer_token:{tokenizer.token_label(token)}")
        edges.extend(("prose_lexeme", index, position, 1.0) for position in range(start, len(labels)))

    context_nodes: dict[str, int] = {}
    last_mention: int | None = None
    last_key: str | None = None
    for kind, key in context_mentions:
        if kind == "pronoun":
            if last_mention is not None:
                pronoun = node("prose:pronoun")
                lexemes(pronoun, key)
                edge("coreference", last_mention, pronoun, 0.8)
            continue
        if key not in context_nodes:
            context_nodes[key] = node("prose:mention")
            lexemes(context_nodes[key], key)
        if key != last_key:
            last_mention = context_nodes[key]
            last_key = key

    question_nodes: dict[str, int] = {}
    for kind, key in question_mentions:
        if kind == "pronoun":
            if last_mention is not None:
                pronoun = node("prose:pronoun")
                lexemes(pronoun, key)
                edge("coreference", last_mention, pronoun, 0.8)
            continue
        if key not in question_nodes:
            question_nodes[key] = node("prose:mention")
            lexemes(question_nodes[key], key)

    root = node("prose:query")
    bridged = 0
    for key, question_node in question_nodes.items():
        edge("query", question_node, root)
        if key in context_nodes:
            edge("bridge", context_nodes[key], question_node)
            bridged += 1
    if not bridged:
        return None
    return labels, edges, root
