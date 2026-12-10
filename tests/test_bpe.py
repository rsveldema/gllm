import unittest

from gllm.bpe import ByteBPE, PLACE_DIGIT_BASE
from train import ANSWER_HISTORY_RELATION, ANSWER_TOKEN_PREFIX, _qa_jsonl_record, _text_answer_graph


class ByteBPETests(unittest.TestCase):
    def test_private_use_digits_are_atomic_only_on_rewritten_input(self) -> None:
        tokenizer = ByteBPE.fit(["123 + 45"] * 4)
        digits = chr(PLACE_DIGIT_BASE + 14) + chr(PLACE_DIGIT_BASE + 2)
        self.assertEqual(tokenizer.encode_place_input(digits), [PLACE_DIGIT_BASE + 14, PLACE_DIGIT_BASE + 2])
        self.assertEqual(tokenizer.decode(tokenizer.encode(digits)), digits)

    def test_utf8_tail_accepts_split_characters_and_rejects_bad_continuations(self) -> None:
        tokenizer = ByteBPE()
        lead, continuation = tokenizer.encode("é")
        tail = tokenizer.utf8_tail(b"", lead)
        self.assertEqual(tail, bytes([lead]))
        self.assertIsNone(tokenizer.utf8_tail(b"", continuation))
        self.assertIsNone(tokenizer.utf8_tail(tail, ord("a")))
        self.assertEqual(tokenizer.utf8_tail(tail, continuation), b"")

    def test_round_trip_with_unseen_identifiers_and_unicode(self) -> None:
        tokenizer = ByteBPE.fit(["hello hello hello", "def lookup():\n    return 7\n"])
        self.assertLess(len(tokenizer.encode("hello")), len(b"hello"))
        restored = ByteBPE(tokenizer.merges)
        for text in (
            "def hashBlockCalls():\n    return 'café 🐱'\r\n",
            '<tool>{"name":"git","arguments":{"args":["status","--short"]}}</tool>',
        ):
            with self.subTest(text=text):
                self.assertEqual(restored.encode(text), tokenizer.encode(text))
                self.assertEqual(restored.decode(restored.encode(text)), text)

    def test_visible_token_ids_are_not_reencoded(self) -> None:
        tokenizer = ByteBPE.fit(["hello hello hello"])
        self.assertNotEqual(tokenizer.encode("hello"), list(b"hello"))
        record = _qa_jsonl_record([], "What should I say?", "")
        graph = _text_answer_graph(
            "<prefix>", record, complete_answer=False,
            tokenizer=tokenizer, answer_tokens=list(b"hello"),
        )
        self.assertEqual(
            [graph.labels[index] for index in graph.target_nodes[:-1]],
            [f"{ANSWER_TOKEN_PREFIX}{token}" for token in b"hello"],
        )

    def test_code_context_retains_grammar_and_subword_labels(self) -> None:
        tokenizer = ByteBPE.fit(["hello hello hello"])
        record = _qa_jsonl_record(
            [{"type": "code", "text": "int hello = 7;"}], "What is the variable name?", "hello",
        )
        graph = _text_answer_graph("<context>", record, tokenizer=tokenizer)
        context = graph.labels[:graph.labels.index("<QUESTION>")]
        self.assertIn("syntax:cpp_declaration", context)
        self.assertIn(f"{ANSWER_TOKEN_PREFIX}{tokenizer.encode('hello')[0]}", context)

    def test_answer_history_uses_causal_token_offsets(self) -> None:
        record = _qa_jsonl_record([], "What should I say?", "")
        tokens = list(b"one two three")
        for prefix in (tokens, tokens[4:]):
            graph = _text_answer_graph("<prefix>", record, complete_answer=False, answer_tokens=prefix)
            self.assertFalse(any(label.startswith("answer_position:") for label in graph.labels))
            edges = [(source, offset) for relation, source, target, offset in graph.edges
                     if relation == ANSWER_HISTORY_RELATION and target == graph.target_nodes[-1]]
            self.assertEqual(
                edges,
                [(target + 1, float(offset))
                 for offset, target in enumerate(reversed(graph.target_nodes[:-1][-8:]), 1)],
            )
            self.assertEqual(
                [(graph.labels[source], offset) for source, offset in edges],
                [(f"{ANSWER_TOKEN_PREFIX}{token}", float(offset))
                 for offset, token in enumerate(reversed(tokens[-8:]), 1)],
            )
