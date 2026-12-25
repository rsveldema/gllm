import json
import unittest

from gllm.bpe import ByteBPE, PAUSE_TOKEN_LABEL
from train import (
    ANSWER_HISTORY_RELATION,
    ANSWER_TOKEN_PREFIX,
    _qa_jsonl_record,
    _text_answer_graph,
)
import pytest

pytestmark = pytest.mark.smoke


class ByteBPETests(unittest.TestCase):
    def test_fork_and_join_markers_are_reserved_tokens(self) -> None:
        payload = json.dumps({"context": [], "question": "Does X follow?", "output_type": "logic"})
        plan = f"<fork>{payload}</fork><fork>{payload}</fork><join>"
        for tokenizer in (ByteBPE(), ByteBPE.fit([plan, plan])):
            expected = []
            for tag, label in (
                ("<fork>", "gllm_fork_open"),
                ("</fork>", "gllm_fork_close"),
                ("<join>", "gllm_join"),
            ):
                token = tokenizer.token_id(label)
                self.assertEqual(tokenizer.encode(tag), [token])
                self.assertEqual(tokenizer.token_label(token), label)
                expected.append(token)
            tokens = tokenizer.encode(plan)
            self.assertEqual([token for token in tokens if token in expected], expected[:2] * 2 + expected[2:])
            self.assertEqual(tokenizer.decode(tokens), plan)
            tool = '<tool>{"name":"calculate","arguments":{"expression":"2 + 3"}}</tool>'
            mixed = f"<fork>{payload}</fork>{tool}"
            mixed_tokens = tokenizer.encode(mixed)
            self.assertEqual(mixed_tokens[-len(tokenizer.encode(tool)):], tokenizer.encode(tool))
            self.assertEqual(tokenizer.decode(mixed_tokens), mixed)

    def test_pause_token_is_reserved_as_a_special_token(self) -> None:
        for tokenizer in (ByteBPE(), ByteBPE.fit(["hello hello <PAUSE>"])):
            pause = tokenizer.token_id(PAUSE_TOKEN_LABEL)
            self.assertEqual(tokenizer.token_label(pause), PAUSE_TOKEN_LABEL)
            self.assertEqual(tokenizer.pieces[pause], b"<PAUSE>")
            self.assertEqual(tokenizer.encode("<PAUSE>"), [pause])
            self.assertEqual(tokenizer.decode([pause]), "<PAUSE>")
            mixed = "hello <PAUSE> world"
            tokens = tokenizer.encode(mixed)
            self.assertEqual(tokens.count(pause), 1)
            self.assertEqual(tokenizer.decode(tokens), mixed)

    def test_utf8_tail_accepts_split_characters_and_rejects_bad_continuations(self) -> None:
        tokenizer = ByteBPE()
        lead, continuation = tokenizer.encode("é")
        tail = tokenizer.utf8_tail(b"", lead)
        self.assertEqual(tail, bytes([lead]))
        self.assertIsNone(tokenizer.utf8_tail(b"", continuation))
        self.assertIsNone(tokenizer.utf8_tail(tail, ord("a")))
        self.assertEqual(tokenizer.utf8_tail(tail, continuation), b"")

    def test_digit_containing_chunks_are_never_merged(self) -> None:
        # Repeated numbers would otherwise become single learned tokens, which lets
        # the model answer "34 + 56" with a familiar token such as "43".
        corpus = [f"What is {left} + {right}?\n<tool>{left} + {right}</tool> {left + right} multiplication"
                  for left in range(10, 60) for right in range(10, 60)]
        tokenizer = ByteBPE.fit(corpus)
        self.assertTrue(tokenizer.merges)
        for pair in tokenizer.merges:
            pieces = tokenizer.pieces
            merged = pieces[pair[0]] + pieces[pair[1]]
            self.assertFalse(any(byte in b"0123456789" for byte in merged), merged)
        for number in ("34", "56", "240", "117"):
            self.assertEqual(tokenizer.encode(number), list(number.encode()))
            self.assertEqual(tokenizer.decode(tokenizer.encode(number)), number)
        # Words and identifiers still merge.
        self.assertLess(len(tokenizer.encode("multiply")), len(b"multiply"))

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

    def test_tool_json_template_parts_have_reserved_token_ids(self) -> None:
        tokenizer = ByteBPE.fit(["calculate calculate expression expression"])
        text = '<tool>{"name":"calculate","arguments":{"expression":"34 + 56"}}</tool>'
        tokens = tokenizer.encode(text)
        pieces = [tokenizer.pieces[token] for token in tokens]

        for template in (b"<tool>", b"</tool>", b'"name"', b'"arguments"', b'"expression"'):
            self.assertEqual(pieces.count(template), 1)
            token = tokens[pieces.index(template)]
            self.assertIn(token, tokenizer.tool_template_token_ids)
            self.assertTrue(tokenizer.token_label(token).startswith("gllm_"))
            self.assertEqual(tokenizer.token_id(tokenizer.token_label(token)), token)
        expression = tokens[pieces.index(b'"expression"')]
        self.assertEqual(tokenizer.token_label(expression), "gllm_json_key_expression")
        self.assertEqual(tokenizer.decode(tokens), text)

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
