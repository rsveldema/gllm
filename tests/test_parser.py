import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gllm import GrammarParser, ParseError


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tests" / "examples"


def read_example(name: str) -> str:
    return (EXAMPLES / name).read_text(encoding="utf-8").strip()


class GrammarParserTests(unittest.TestCase):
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

    def test_english_lessons_produce_annotated_trees(self) -> None:
        parser = GrammarParser.from_file(sorted((ROOT / "grammars").glob("*.bnf")))
        curriculum = ROOT / "curriculum" / "english"

        names = [
            "01-foundations.txt",
            "02-grammar.txt",
            "03-dialogue.txt",
            "04-technical-explanations.txt",
            "english.txt",
            "progr2.txt",
            *(path.name for path in sorted(curriculum.glob("explain*.txt"))),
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
        paths.extend(curriculum / "grammar" / name for name in (
            "simple.cpp", "simple10.cpp", "simple11.cpp",
        ))

        for path in paths:
            with self.subTest(path=path.name):
                parser.parse(path.read_text(encoding="utf-8")).to_annotated_tree(
                    resolve_ambiguity=True
                )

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


if __name__ == "__main__":
    unittest.main()
