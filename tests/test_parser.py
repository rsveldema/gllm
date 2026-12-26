import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gllm import GrammarParser, ParseError
from gllm.completion_syntax import syntax_trees, unfinished_syntax_trees
from gllm.english_syntax import _patch_text, english_spans, english_syntax

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tests" / "examples"
import pytest

pytestmark = pytest.mark.comprehensive


def read_example(name: str) -> str:
    return (EXAMPLES / name).read_text(encoding="utf-8").strip()


class GrammarParserTests(unittest.TestCase):
    def test_unfinished_prose_retains_relations_from_grammatical_prefix(self) -> None:
        (tree,) = unfinished_syntax_trees("This means that the", language="prose")
        self.assertEqual(tree.data, "prose_unfinished")
        self.assertTrue(list(tree.find_data("sentence")))
        self.assertTrue(list(tree.scan_values(
            lambda node: getattr(node, "type", None) == "PROSE_UNFINISHED"
        )))

    def test_unfinished_code_uses_recovery_syntax(self) -> None:
        (python,) = unfinished_syntax_trees(
            "def add(value):\n    return value +", language="code",
        )
        self.assertEqual(python.data, "python_module")
        self.assertTrue(list(python.find_data("python_error")))
        relations = [
            edge.name for node in python.iter_subtrees()
            for edge in getattr(node.meta, "relations", ())
        ]
        self.assertIn("takes_parameters", relations)

        (cpp,) = unfinished_syntax_trees(
            "int add(int value) { return value +", language="cpp",
        )
        self.assertEqual(cpp.data, "translation_unit")
        self.assertTrue(list(cpp.find_data("cpp_error")))

    def test_terminal_regex_matching_runs_in_the_cpp_parser(self) -> None:
        with TemporaryDirectory() as directory:
            grammar_path = Path(directory) / "regex_test.bnf"
            grammar_path.write_text(
                'start ::= token\n'
                'token ::= /(?<![a-z0-9])[a-z]+(?![a-z0-9])/\n',
                encoding="utf-8",
            )
            parser = GrammarParser.from_file(grammar_path)
            tree = parser.parse("word").to_annotated_tree(resolve_ambiguity=True)
            self.assertEqual(tree.data, "start")
            with self.assertRaises(ParseError):
                parser.parse("123")
            self.assertFalse(hasattr(parser._parser, "regexes"))

    def test_parser_rejects_token_label_text(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "simple_english.bnf")
        with self.assertRaises(AssertionError):
            parser.parse("answer_token:the answer_token:ut")
        with self.assertRaises(AssertionError):
            parser.parse_cpp_excerpt("answer_token:int x;")
        self.assertTrue(parser.parse("is the button active?"))

    def test_knowledge_fork_questions_and_context_use_full_english_grammar(self) -> None:
        path = ROOT / "curriculum_qa" / "knowledge_fork_qa.jsonl"

        def assert_full_parse(text: str, line_number: int, field: str) -> None:
            with self.subTest(line=line_number, field=field):
                trees = english_syntax(text)
                self.assertTrue(trees, text)
                self.assertNotIn("degraded_sentence", {
                    getattr(tree, "data", None) for tree in trees
                }, text)

        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            record = json.loads(line)
            assert_full_parse(record["question"], line_number, "question")
            for index, entry in enumerate(record["context"]):
                if entry["type"] == "text":
                    assert_full_parse(entry["text"], line_number, f"context[{index}].text")
                elif entry["type"] == "exchange":
                    assert_full_parse(
                        entry["question"], line_number, f"context[{index}].question",
                    )
                    assert_full_parse(
                        entry["answer"], line_number, f"context[{index}].answer",
                    )
            for index, payload in enumerate(re.findall(r"<fork>(.*?)</fork>", record["answer"])):
                assert_full_parse(
                    json.loads(payload)["question"], line_number, f"fork[{index}].question",
                )

    def test_squad_passages_questions_and_answers_use_english_grammar(self) -> None:
        path = ROOT / "curriculum_qa" / "squad_reading.jsonl"
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            record = json.loads(line)
            for field, text in (
                ("passage", record["context"][0]["text"]),
                ("question", record["question"]),
                ("answer", record["answer"]),
            ):
                with self.subTest(line=line_number, field=field):
                    self.assertTrue(text.isascii())
                    spans = english_spans(text)
                    self.assertTrue(spans)
                    for span in spans:
                        self.assertTrue(english_syntax(span), span)

    def test_json_grammar_parses_json_values(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "json.bnf")
        examples = (
            '{}',
            '[]',
            '[1,2,3]',
            'null',
            'true',
            '-12.5e+2',
            '"escaped \\n \\t \\u263A"',
            '''{
                "name": "GLLM",
                "enabled": true,
                "values": [null, false, 0, -3.25e-2],
                "nested": {"empty": []}
            }''',
        )

        for source in examples:
            with self.subTest(source=source):
                forest = parser.parse(source)
                self.assertEqual(forest.start_symbol, "json_document")
                self.assertEqual(forest.to_ambiguous_tree().data, "json_document")

    def test_json_grammar_rejects_invalid_json(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "json.bnf")
        examples = (
            '',
            "{'single': true}",
            '{"trailing": true,}',
            '[1,]',
            '{"missing": value}',
            '01',
            '1.',
            '"unescaped\nnewline"',
            'True',
        )

        for source in examples:
            with self.subTest(source=source), self.assertRaises(ParseError):
                parser.parse(source)

    def test_multiple_grammar_files_keep_their_rules_and_annotations(self) -> None:
        parser = GrammarParser.from_file(sorted((ROOT / "grammars").glob("*.bnf")))

        relations = parser.parse(_patch_text(read_example("english_relations.txt"))).to_relations(
            resolve_ambiguity=True,
        )
        self.assertIn(("agent", "barked", "dog"), {
            (edge.name, edge.source_text, edge.target_text) for edge in relations
        })
        parser.parse(read_example("cpp_subset.cpp")).to_annotated_tree()
        parser.parse("n + n * n").to_annotated_tree(resolve_ambiguity=True)
        with self.assertRaises(ParseError):
            parser.parse("int value = 2 n;")

    def test_ambiguous_expression_returns_packed_forest_and_ambiguous_tree(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "ambiguous_expression.bnf")

        forest = parser.parse("n + n * n")
        tree = forest.to_ambiguous_tree()

        self.assertEqual(forest.start_symbol, "expression")
        self.assertGreaterEqual(len(forest.root.children), 2)
        self.assertEqual(str(tree.data), "_ambig")

    def test_unmatched_source_raises_parse_error(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "ambiguous_expression.bnf")

        with self.assertRaises(ParseError):
            parser.parse("n +")

        recovered = parser.parse("n + + n")
        self.assertEqual([str(token) for token in recovered.errors], ["+"])
        tree = recovered.to_annotated_tree(resolve_ambiguity=True)
        self.assertEqual([str(token) for token in tree.meta.parse_errors], ["+"])

    def test_relations_require_an_unambiguous_parse_by_default(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "ambiguous_expression.bnf")
        forest = parser.parse("n + n * n")

        with self.assertRaises(ParseError):
            forest.to_relations()

    def test_epsilon_production_accepts_empty_input(self) -> None:
        with TemporaryDirectory() as directory:
            grammar_file = Path(directory) / "empty.bnf"
            grammar_file.write_text("<start> ::= ε\n", encoding="utf-8")
            parser = GrammarParser.from_file(grammar_file)

            forest = parser.parse("")

        self.assertEqual(forest.start_symbol, "start")

    def test_simple_english_grammar_parses_a_sentence(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "simple_english.bnf")

        forest = parser.parse(read_example("english_basic.txt"))

        self.assertEqual(forest.start_symbol, "sentence")

    @pytest.mark.math
    def test_symbolic_equation_prose_emits_math_relations(self) -> None:
        trees = english_syntax(
            "By commutativity, if X + Y = Z, then Y + X = Z.\n"
            "a * a + b * b = c * c.\n"
            "Subtract 2 * x from both sides to get 3 * x - 4 = 11.\n"
            "The sum of a * a and b * b is c * c.\n"
            "Both sides equal 21 when x = 5.\n"
            "Write a Python function named pythagoras that accepts the two legs a and b and returns the hypotenuse."
        )
        self.assertEqual(len(trees), 6)
        self.assertTrue(all(tree.data == "sentence" for tree in trees))
        relations = [
            relation
            for tree in trees
            for node in tree.iter_subtrees()
            for relation in getattr(node.meta, "relations", ())
        ]
        self.assertTrue(any(relation.name == "logic_commutative" for relation in relations))
        self.assertTrue(any(relation.name == "logic_same_term" for relation in relations))

    @pytest.mark.math
    def test_math_word_problem_sentences_parse(self) -> None:
        for sentence in (
            "The second person lost 7 kilograms less than the first person.",
            "A pelican caught 13 fish and a kingfisher caught 7 more fish than the pelican.",
            "His detergent pods come 39 to a pack.",
            "Harris feeds his dog 1 large organic carrot over the course of 1 day.",
            "Jake can row at twice the speed he can swim.",
            "It takes dawn 2 hours to paint 1 watercolor painting.",
            "Each pair normally cost $10, but there's a discount of 10 percent on the total cost for people who purchase 3 or more pairs at once.",
            "Shop a normally sells him 150 bottles, shop b sells him 180 bottles and shop c sells him the rest.",
            "If 220 people ordered ice cream on saturday, and 20 percent of those ordered vanilla ice cream, how many people ordered chocolate ice cream?",
            "He gets 3 2s, 4 3s, a 4, and a 5.",
            "Pumpkin pie is $5 a slice.",
            "How much, in dollars, does diego save over the course of a year?",
            "His sister is 6 years older and their brother is half their combined age.",
            "She can earn $30 per day and can earn $15 more when she works a 2 hour overtime shift.",
            "Gunther can type 160 words every 3 minutes and he works 480 minutes per day.",
        ):
            with self.subTest(sentence=sentence):
                self.assertTrue(english_syntax(sentence))

    def test_logic_practice_conduct_questions_parse(self) -> None:
        for sentence in (
            "Does key X conduct electricity?",
            "Every copper key conducts electricity.",
            "Does key X or key Y conduct electricity?",
            "Key X conducts electricity and key Y does not. Therefore at least one of the keys conducts electricity.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(
                    [tree.data for tree in english_syntax(sentence)],
                    ["sentence"] * (2 if "Therefore" in sentence else 1),
                )

    def test_command_name_does_not_backtrack_through_plain_prose(self) -> None:
        trees = english_syntax(
            "Refactor the C++ class HoSeSiStack with field node by moving its "
            "constructor HoSeSiStack and methods node_zopiki and desi_input "
            "out of the class definition."
        )
        self.assertEqual([tree.data for tree in trees], ["sentence"])

    def test_english_example_emits_relations_for_the_dog_sentence(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "simple_english.bnf")
        forest = parser.parse(_patch_text(read_example("english_relations.txt")))

        edges = forest.to_relations(resolve_ambiguity=True)
        relations = {
            (edge.name, edge.source_text, edge.target_text)
            for edge in edges
        }
        weighted_relations = {
            (edge.name, edge.source_text, edge.target_text, edge.probability)
            for edge in edges
        }

        self.assertIn(("agent", "barked", "dog"), relations)
        self.assertIn(("target", "barked", "john"), relations)
        self.assertIn(("agent", "reading", "he"), relations)
        self.assertIn(("patient", "reading", "book"), relations)
        self.assertIn(("overlaps_in_time", "barked", "reading"), relations)
        self.assertIn(("reading", "book", "john", 0.9), weighted_relations)
        self.assertIn(("reading", "book", "dog", 0.1), weighted_relations)

    @pytest.mark.math
    def test_math_prose_parses_with_operator_precedence(self) -> None:
        parser = GrammarParser.from_file(sorted((ROOT / "grammars").glob("*.bnf")))
        relations = {
            (edge.name, edge.source_text, edge.target_text)
            for edge in parser.parse(_patch_text(
                "When x = 4, the expression 2 * x + 1 equals 9.",
            )).to_relations(
                resolve_ambiguity=True,
            )
        }
        self.assertIn(("operand", "+", "*"), relations)
        self.assertIn(("operand", "*", "2"), relations)
        self.assertIn(("logic_same_term", "2*x+1", "9"), relations)
        self.assertIn(("subordinate", "theexpression2*x+1is9", "x=4"), relations)
        remainder = parser.parse(_patch_text(
            "The remainder when 17 is divided by 5 is 2.",
        )).to_relations(resolve_ambiguity=True)
        self.assertIn(
            ("operand", "remainder", "5"),
            {(edge.name, edge.source_text, edge.target_text) for edge in remainder},
        )
        area = parser.parse(_patch_text(
            "The area of a rectangle with width 3 and height 5 is 15.",
        )).to_relations(resolve_ambiguity=True)
        self.assertIn(
            ("value", "area", "15"),
            {(edge.name, edge.source_text, edge.target_text) for edge in area},
        )

    def test_c_recovery_handles_c11_anonymous_unions(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "cpp_subset.bnf")
        source = "struct Record { union { int number; float fraction; }; };"
        tree = parser.parse_cpp_excerpt(source, language="c")
        self.assertEqual(tree.data, "translation_unit")
        self.assertFalse(list(tree.find_data("cpp_error")))
        self.assertFalse(list(tree.find_data("cpp_missing")))

    def test_cpp_excerpt_recovers_after_a_malformed_function(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "cpp_subset.bnf")
        source = (
            "// café\n/** You have an answer. */\n"
            "constexpr int size() noexcept\n// missing opening brace{\nreturn 1;\n}\n"
            "int after() { return 2; }\n"
        )
        with self.assertRaises(ParseError):
            parser.parse(source)
        tree = parser.parse_cpp_excerpt(source)
        self.assertTrue(list(tree.find_data("cpp_error")))
        edges = [edge for node in tree.iter_subtrees() for edge in getattr(node.meta, "relations", ())]
        self.assertTrue(any(edge.name == "has_body" and edge.source_text == "after" for edge in edges))
        answer = next(edge.target for edge in edges if edge.name == "patient" and edge.target_text == "answer")
        self.assertEqual(answer.start_pos, source.index("answer"))

    def test_cpp_block_comments_parse_english_and_preserve_unmatched_prose(self) -> None:
        grammars = ROOT / "grammars"
        source = (
            "/**\n * The device was tested by the engineer.\n"
            " * @unsupported.\n * You have an answer.\n */\n"
            'int /* I have a question. */ count;\n'
            '// I am here.\nconst char* text = "/* She has a red pen. */";'
        )
        for paths in (grammars / "cpp_subset.bnf", sorted(grammars.glob("*.bnf"))):
            with self.subTest(paths=paths):
                parser = GrammarParser.from_file(paths)
                forest = parser.parse(source)
                tree = forest.to_annotated_tree(resolve_ambiguity=True)
                relations = {
                    (edge.name, edge.source_text, edge.target_text)
                    for edge in forest.to_relations(resolve_ambiguity=True)
                }
                self.assertIn(("patient", "tested", "device"), relations)
                self.assertIn(("patient", "have", "answer"), relations)
                self.assertIn(("patient", "have", "question"), relations)
                self.assertNotIn(("patient", "has", "pen"), relations)
                comments = list(tree.find_data("block_comment"))
                self.assertEqual(len(comments), 2)
                tokens = list(tree.scan_values(lambda node: isinstance(node, str)))
                answer = next(token for token in tokens if token == "answer")
                self.assertEqual(answer.start_pos, source.index("answer"))
                self.assertIn("@unsupported.", tokens)

    def test_cpp_subset_parses_preprocessor_class_and_function(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "cpp_subset.bnf")

        forest = parser.parse(read_example("cpp_subset.cpp"))
        relations = {
            (edge.name, edge.source_text, edge.target_text)
            for edge in forest.to_relations()
        }

        self.assertEqual(forest.start_symbol, "translation_unit")
        self.assertTrue(
            any(
                name == "contains" and source == "Box" and "intsize" in target
                for name, source, target in relations
            )
        )
        self.assertIn(
            ("constructs", "Box", "{size=0;}"),
            relations,
        )
        self.assertIn(("returns_type", "main", "int"), relations)

    def test_cpp_generated_code_parses_without_tree_sitter_fallback(self) -> None:
        import warnings

        samples = (
            """#include <stdexcept>

int try_value(int input) {
    try {
        helper(input);
    } catch (const std::runtime_error& error) {
        throw std::logic_error("failed");
    }
    return input;
}
""",
            """#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

int main() {
    const auto value = nlohmann::json::parse(R"json({"count": 3})json");
    const int count = value["count"].get<int>();
    const auto items = value.get<std::vector<int>>();
    std::cout << count << '\\n';
    return 0;
}
""",
            """#include <gtest/gtest.h>

TEST(SampleSuite, SampleCase) {
    const int input = 10;
    ASSERT_GE(input, 0);
    EXPECT_EQ(input - 4, 6);
}
""",
            """class Counter {
public:
    Counter(int value);

    int value();

private:
    int stored;
};

Counter::Counter(int value) {
    this->stored = value;
}

int Counter::value() {
    return stored;
}
""",
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for sample in samples:
                syntax_trees(sample, language="code")
        self.assertFalse(
            [str(warning.message) for warning in caught if "Tree-sitter" in str(warning.message)],
        )

    def test_cpp_comments_link_to_documented_and_visible_declarations(self) -> None:
        parser = GrammarParser.from_file(sorted((ROOT / "grammars").glob("*.bnf")))
        source = (
            "int shared_value = 1;\n"
            "int lookup(int key);\n"
            "int lookup(bool key);\n"
            "void earlier() { int only_here; }\n"
            "/** The value uses shared_value, lookup, and only_here. */\n"
            "int read_value() { return shared_value; }\n"
            "void work() {\n"
            "    /* The global shared_value is ready. */\n\n"
            "    int shared_value = 2;\n"
            "    /* The local shared_value is ready. */\n\n"
            "    int other;\n"
            "}\n"
        )
        edges = parser.parse(source).to_relations(resolve_ambiguity=True)
        mentions = [edge for edge in edges if edge.name == "mentions_symbol"]
        self.assertEqual(
            {(edge.source.start_pos, edge.target.start_pos) for edge in mentions},
            {
                (source.index("shared_value, lookup"), source.index("shared_value = 1")),
                (source.index("shared_value is ready"), source.index("shared_value = 1")),
                (source.rindex("shared_value is ready"), source.index("shared_value = 2")),
            },
        )
        for edge in mentions:
            self.assertTrue(any(
                reverse.name == "mentioned_in"
                and reverse.source is edge.target and reverse.target is edge.source
                for reverse in edges
            ))
        documents = [edge for edge in edges if edge.name == "documents"]
        self.assertEqual([edge.target_text for edge in documents], ["read_value"])
        self.assertTrue(any(
            edge.name == "documented_by"
            and edge.source is documents[0].target and edge.target is documents[0].source
            for edge in edges
        ))


if __name__ == "__main__":
    unittest.main()
