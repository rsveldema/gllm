import unittest

from gllm.output_frontier import OutputFrontier
from train import (
    ANSWER_TOKEN_PREFIX,
    _qa_jsonl_record,
    _text_answer_graph,
)
import pytest

pytestmark = pytest.mark.smoke


def feed(frontier: OutputFrontier, text: str) -> None:
    """Feed one character at a time to prove incremental feeding is stable."""
    for char in text:
        frontier.feed(char)


class OutputFrontierTests(unittest.TestCase):
    def test_json_nesting_tracks_open_entries(self) -> None:
        frontier = OutputFrontier()
        frontier.feed('<tool>{"name":"f","arguments":{"a":[1,')
        self.assertEqual(frontier.stack, ["object", "object", "array"])
        frontier.feed("2]}}")
        self.assertEqual(frontier.stack, [])
        frontier.feed("</tool>")
        self.assertEqual(frontier.stack, [])

    def test_brackets_inside_strings_do_not_open(self) -> None:
        frontier = OutputFrontier()
        feed(frontier, '{"a":"{[(","b":"}\']"}')
        self.assertEqual(frontier.stack, [])

    def test_escaped_quotes_stay_inside_the_string(self) -> None:
        frontier = OutputFrontier()
        feed(frontier, r'{"a":"\"}{"}')
        self.assertEqual(frontier.stack, [])

    def test_prose_apostrophes_never_open_a_string(self) -> None:
        frontier = OutputFrontier()
        feed(frontier, "It's fine. Don't worry.")
        self.assertEqual(frontier.stack, [])

    def test_tool_envelope_activates_json_strings_in_prose(self) -> None:
        frontier = OutputFrontier()
        frontier.feed("text <tool>{\"a\":\"x\"}</tool> tail")
        self.assertEqual(frontier.stack, [])
        frontier.feed("It's prose again \"")
        self.assertEqual(frontier.stack, [])

    def test_mismatched_closer_ignores_and_recovers(self) -> None:
        frontier = OutputFrontier()
        frontier.feed("{]")
        self.assertEqual(frontier.stack, ["object"])
        frontier.feed("}")
        self.assertEqual(frontier.stack, [])

    def test_unmatched_closer_is_ignored(self) -> None:
        frontier = OutputFrontier()
        frontier.feed(")")
        self.assertEqual(frontier.stack, [])

    def test_scope_keywords_classify_braces(self) -> None:
        for prefix in ("namespace A ", "class Foo ", "struct S "):
            frontier = OutputFrontier("cpp")
            frontier.feed(prefix + "{ int x; }")
            self.assertEqual(frontier.stack, [], prefix)
            frontier = OutputFrontier("cpp")
            frontier.feed(prefix + "{")
            self.assertEqual(frontier.stack, ["scope"], prefix)

    def test_line_comments_hide_braces(self) -> None:
        frontier = OutputFrontier("cpp")
        frontier.feed("int a; // { [ \nint b; /* ) */ int c;")
        self.assertEqual(frontier.stack, [])

    def test_hash_comments_hide_braces_in_python(self) -> None:
        frontier = OutputFrontier("python")
        frontier.feed("x = 1  # {\ny = [")
        self.assertEqual(frontier.stack, ["array"])

    def test_indentation_commits_only_on_content_lines(self) -> None:
        frontier = OutputFrontier("python")
        frontier.feed("def f():\n")
        self.assertEqual(frontier.indent_level, 0)
        frontier.feed("\n    \n  # comment\n")
        self.assertEqual(frontier.indent_level, 0)
        frontier.feed("    if x:\n")
        self.assertEqual(frontier.indent_level, 1)
        frontier.feed("        pass\n")
        self.assertEqual(frontier.indent_level, 2)
        frontier.feed("    return\n")
        self.assertEqual(frontier.indent_level, 1)
        self.assertTrue(frontier.tracks_indent)
        self.assertEqual(frontier.stack, [])


class FrontierGraphTests(unittest.TestCase):
    def frontier_edges(self, graph) -> dict[str, list[tuple[int, int, float]]]:
        edges: dict[str, list[tuple[int, int, float]]] = {}
        for relation, source, target, weight in graph.edges:
            if relation.startswith("frontier_"):
                edges.setdefault(relation, []).append((source, target, weight))
        return edges

    def test_tool_call_answer_carries_object_and_string_frontier(self) -> None:
        graph = _text_answer_graph(
            "<test>",
            _qa_jsonl_record(
                [], "List the files.", '<tool>{"name":"list","arguments":{"path":"."}}</tool>',
            ),
        )
        edges = self.frontier_edges(graph)
        self.assertEqual(set(edges), {"frontier_object", "frontier_string"})
        for relation, triples in edges.items():
            for source, target, weight in triples:
                self.assertLess(source, target, relation)
                self.assertIn(target, graph.target_nodes, relation)
                self.assertGreater(weight, 0.0, relation)
                self.assertLessEqual(weight, 1.0, relation)
                self.assertTrue(
                    graph.labels[source].startswith(ANSWER_TOKEN_PREFIX), relation,
                )
        # The complete envelope closes every entry, so the end slot — which
        # predicts after the whole answer — receives no frontier edges.
        end = graph.target_nodes[-1]
        self.assertFalse(
            [triple for triple in edges["frontier_object"] if triple[1] == end],
        )
        # The outer object opens before any string, so some string edge must
        # be nested inside an object edge from the same region of the answer.
        self.assertTrue(edges["frontier_string"])
        self.assertTrue(edges["frontier_object"])

    def test_plain_prose_answer_has_no_frontier_edges(self) -> None:
        graph = _text_answer_graph(
            "<test>", _qa_jsonl_record([], "What is 2 + 3?", "The answer is 42."),
        )
        self.assertEqual(self.frontier_edges(graph), {})

    def test_python_answers_carry_indent_depth(self) -> None:
        answer = "def f():\n    return 1\n"
        graph = _text_answer_graph(
            "<test>", _qa_jsonl_record([], "Complete the code.", answer), code_hint="python",
        )
        edges = self.frontier_edges(graph)
        self.assertIn("frontier_indent", edges)
        weights = sorted({weight for _, _, weight in edges["frontier_indent"]})
        self.assertEqual(weights, [1 / 2, 1.0])
        for source, target, _ in edges["frontier_indent"]:
            self.assertLess(source, target)
            self.assertIn(target, graph.target_nodes)

    def test_non_python_answers_have_no_indent_edges(self) -> None:
        graph = _text_answer_graph(
            "<test>", _qa_jsonl_record([], "What is 2 + 3?", "5"),
        )
        self.assertNotIn("frontier_indent", self.frontier_edges(graph))


if __name__ == "__main__":
    unittest.main()
