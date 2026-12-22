import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gllm import GrammarParser, ParseError
from gllm.completion_syntax import syntax_trees
from gllm.english_syntax import english_spans, english_syntax

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tests" / "examples"


def read_example(name: str) -> str:
    return (EXAMPLES / name).read_text(encoding="utf-8").strip()


class GrammarParserTests(unittest.TestCase):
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

    def test_python_and_rust_tree_sitter_grammars_parse_curriculum_sources(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "cpp_subset.bnf")

        for language in ("python", "rust"):
            extension = ".py" if language == "python" else ".rs"
            paths = sorted((ROOT / "curriculum" / "algos").glob(f"*{extension}"))
            paths.extend(sorted((ROOT / "curriculum" / "grammar").glob(f"*{extension}")))
            self.assertTrue(paths)
            for path in paths:
                with self.subTest(path=path.relative_to(ROOT)):
                    tree = parser.parse_source_excerpt(
                        path.read_text(encoding="utf-8"), language=language,
                    )
                    self.assertTrue(tree.children)
                    self.assertFalse(list(tree.find_data(f"{language}_error")))
                    self.assertFalse(list(tree.find_data(f"{language}_missing")))
                    self.assertTrue(any(
                        edge.name == "controls"
                        for node in tree.iter_subtrees()
                        for edge in getattr(node.meta, "relations", ())
                    ))

    def test_multiple_grammar_files_keep_their_rules_and_annotations(self) -> None:
        parser = GrammarParser.from_file(sorted((ROOT / "grammars").glob("*.bnf")))

        relations = parser.parse(read_example("english_relations.txt")).to_relations()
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

    def test_command_name_does_not_backtrack_through_plain_prose(self) -> None:
        trees = english_syntax(
            "Refactor the C++ class HoSeSiStack with field node by moving its "
            "constructor HoSeSiStack and methods node_zopiki and desi_input "
            "out of the class definition."
        )
        self.assertEqual([tree.data for tree in trees], ["sentence"])

    def test_english_lessons_produce_annotated_trees(self) -> None:
        parser = GrammarParser.from_file(sorted((ROOT / "grammars").glob("*.bnf")))
        curriculum = ROOT / "curriculum" / "english"

        names = [
            "01-foundations.txt",
            "02-grammar.txt",
            "english.txt",
            *(
                str(path.relative_to(curriculum))
                for path in sorted(curriculum.glob("04-technical-explanations/*.md"))
            ),
            *(
                str(path.relative_to(curriculum))
                for path in sorted(curriculum.glob("progr2/*.md"))
            ),
            *(
                str(path.relative_to(curriculum))
                for path in sorted(curriculum.glob("03-dialogue/*.md"))
            ),
            *(path.name for path in sorted(curriculum.glob("explain*.md"))),
        ]
        for name in names:
            lines = (curriculum / name).read_text(encoding="utf-8").splitlines()
            for line_number, sentence in enumerate(lines, 1):
                if sentence.strip():
                    with self.subTest(file=name, line=line_number, sentence=sentence):
                        parser.parse(sentence.strip()).to_annotated_tree(resolve_ambiguity=True)

    def test_english_example_emits_relations_for_the_dog_sentence(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "simple_english.bnf")
        forest = parser.parse(read_example("english_relations.txt"))

        edges = forest.to_relations()
        relations = {
            (edge.name, edge.source_text, edge.target_text)
            for edge in edges
        }
        weighted_relations = {
            (edge.name, edge.source_text, edge.target_text, edge.probability)
            for edge in edges
        }

        self.assertIn(("agent", "barked", "dog"), relations)
        self.assertIn(("target", "barked", "John"), relations)
        self.assertIn(("agent", "reading", "he"), relations)
        self.assertIn(("patient", "reading", "book"), relations)
        self.assertIn(("overlaps_in_time", "barked", "reading"), relations)
        self.assertIn(("reading", "book", "John", 0.9), weighted_relations)
        self.assertIn(("reading", "book", "dog", 0.1), weighted_relations)

    def test_cpp_subset_parses_algorithm_and_grammar_curriculum(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "cpp_subset.bnf")
        curriculum = ROOT / "curriculum"
        paths = sorted((curriculum / "algos").glob("*.cpp"))
        paths.extend(sorted(curriculum.rglob("simple*.cpp")))

        for path in paths:
            with self.subTest(path=path.name):
                parser.parse(path.read_text(encoding="utf-8")).to_annotated_tree(
                    resolve_ambiguity=True
                )

    def test_math_curriculum_parses_with_operator_precedence(self) -> None:
        parser = GrammarParser.from_file(sorted((ROOT / "grammars").glob("*.bnf")))
        for name in (
            "algebra.txt",
            "arithmetic.txt",
            "geometry.txt",
        ):
            lesson = ROOT / "curriculum" / "math" / name
            for line in lesson.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    with self.subTest(file=name, line=line):
                        parser.parse(line).to_annotated_tree(resolve_ambiguity=True)

        relations = {
            (edge.name, edge.source_text, edge.target_text)
            for edge in parser.parse("When x = 4, the expression 2 * x + 1 equals 9.").to_relations()
        }
        self.assertIn(("operand", "+", "*"), relations)
        self.assertIn(("rhs", "equals", "9"), relations)
        self.assertIn(("condition", "equals", "="), relations)
        remainder = parser.parse("The remainder when 17 is divided by 5 is 2.").to_relations()
        self.assertIn(
            ("operand", "remainder", "5"),
            {(edge.name, edge.source_text, edge.target_text) for edge in remainder},
        )
        area = parser.parse("The area of a rectangle with width 3 and height 5 is 15.").to_relations()
        self.assertIn(
            ("value", "area", "15"),
            {(edge.name, edge.source_text, edge.target_text) for edge in area},
        )

    def test_pythagoras_code_examples_parse(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "cpp_subset.bnf")
        for path in (
            ROOT / "curriculum" / "math" / "pythagoras.cpp",
            ROOT / "curriculum" / "math" / "pythagoras.py",
        ):
            with self.subTest(path=path.name):
                text = path.read_text(encoding="utf-8")
                tree = (parser.parse_source_excerpt(text, language="python")
                        if path.suffix == ".py"
                        else parser.parse(text).to_annotated_tree(resolve_ambiguity=True))
                self.assertTrue(tree.children)
                self.assertFalse(list(tree.find_data("python_error")))
                self.assertFalse(list(tree.find_data("python_missing")))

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

    def test_split_llvm_sources_recover_as_bounded_cpp_graphs(self) -> None:
        paths = sorted((ROOT / "curriculum/large/llvm").rglob("*.cpp"))
        self.assertEqual(len(paths), 56)
        self.assertFalse((ROOT / "curriculum" / "large" / "llvm.cpp").exists())

        parser = GrammarParser.from_file(ROOT / "grammars" / "cpp_subset.bnf")
        for path in paths:
            with self.subTest(path=path.name):
                tree = parser.parse_cpp_excerpt(path.read_text(encoding="utf-8"))
                pending = [tree]
                node_count = 0
                while pending:
                    node = pending.pop()
                    node_count += 1
                    pending.extend(getattr(node, "children", ()))
                self.assertLess(node_count, 60_000)

    def test_split_effectivecpp_sources_recover_as_bounded_cpp_graphs(self) -> None:
        paths = sorted((ROOT / "curriculum/comments/effectivecpp").glob("*.cpp"))
        self.assertEqual(len(paths), 11)
        self.assertFalse(
            (ROOT / "curriculum" / "comments" / "effectivecpp.cpp").exists()
        )

        parser = GrammarParser.from_file(ROOT / "grammars" / "cpp_subset.bnf")
        for path in paths:
            with self.subTest(path=path.name):
                tree = parser.parse_cpp_excerpt(path.read_text(encoding="utf-8"))
                pending = [tree]
                node_count = 0
                while pending:
                    node = pending.pop()
                    node_count += 1
                    pending.extend(getattr(node, "children", ()))
                self.assertLess(node_count, 60_000)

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

    def test_cpp_subset_parses_preprocessor_curriculum_macros(self) -> None:
        parser = GrammarParser.from_file(ROOT / "grammars" / "cpp_subset.bnf")
        source = (ROOT / "curriculum" / "syntax" / "preprocessor.cpp").read_text(encoding="utf-8")
        tree = parser.parse(source).to_annotated_tree(resolve_ambiguity=True)
        macros = {
            str(node.children[0].children[0])
            for node in tree.find_data("macro_expansion")
        }
        self.assertTrue({"DEFINE_INT_TYPES", "STATIC_ASSERT", "ENUM_CLASS_OPERATORS"} <= macros)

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
