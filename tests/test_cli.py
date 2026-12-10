import io
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from cli import NextWordPredictor, main
from gllm.completion_syntax import syntax_trees
from gllm.cpp_recovery import recover_cpp_tree
from gllm.tree_sitter_recovery import recover_source_tree
from train import ANSWER_END, ANSWER_TOKEN_PREFIX, BYTE_TOKENIZER, MASK_LABEL, UNKNOWN_LABEL, UNKNOWN_RELATION
from train import _document_completion_graphs, _qa_jsonl_record, _text_answer_graph


class AutoregressiveGenerationTests(unittest.TestCase):
    def test_strict_and_recovery_trees_share_code_relations(self) -> None:
        cases = (
            ("python", "def f(x):\n    if x:\n        return g(x + 2)\n", recover_source_tree),
            ("cpp", "int f(int x) { if (x) { return g(x + 2); } return 0; }",
             lambda source, **kw: recover_cpp_tree(source, None, **kw)),
        )

        def relations(tree):
            return {(edge.name, edge.source_text, edge.target_text)
                    for node in tree.iter_subtrees() for edge in getattr(node.meta, "relations", ())}

        for language, source, recover in cases:
            with self.subTest(language=language):
                (strict,) = syntax_trees(source, language=language)
                expected = relations(strict)
                self.assertEqual(relations(recover(source, language=language)), expected)
                self.assertTrue({"calls", "controls", "operand", "has_body"} <= {name for name, *_ in expected})

    def test_interactive_help_lists_commands_without_calling_model(self) -> None:
        with (
            patch("sys.argv", ["cli.py", "checkpoint.pt"]),
            patch("builtins.input", side_effect=["/help", "/?", "/quit"]),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("cli.NextWordPredictor") as predictor_class,
        ):
            main()

        for command in ("/help, /?", "/complete PREFIX", "/quit"):
            self.assertEqual(stdout.getvalue().count(command), 2)
        predictor_class.return_value.answer.assert_not_called()
        predictor_class.return_value.generate.assert_not_called()

    def test_interactive_git_status_uses_workspace_tool(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        with (
            patch("sys.argv", ["cli.py", "checkpoint.pt"]),
            patch("builtins.input", side_effect=["git status", "/quit"]),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("cli.NextWordPredictor", return_value=predictor),
            patch("cli.run_workspace_tool", return_value="working tree clean") as run,
            patch.object(predictor, "_generate_completion", return_value=(
                'I can check. <tool>{"name":"git","arguments":{"args":["status"]}}</tool>'
            )) as complete,
        ):
            main()

        self.assertEqual(stdout.getvalue(), "working tree clean\n")
        self.assertEqual(run.call_args.args[:2], ("git", {"args": ["status"]}))
        self.assertEqual(complete.call_args.args[:3], ([], "git status", ""))

    def test_arithmetic_question_uses_model_generation(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        with patch.object(predictor, "_generate_completion", return_value="5") as complete:
            self.assertEqual(predictor.answer("What is 2 plus 3?"), "5")
        self.assertEqual(complete.call_args.args[:3], ([], "What is 2 plus 3?", ""))

    def test_incomplete_model_tool_call_is_rejected(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        with (
            patch.object(predictor, "_generate_completion", return_value="<tool>{}"),
            patch("cli.run_workspace_tool") as run,
            self.assertRaisesRegex(ValueError, "one complete tool call"),
        ):
            predictor.answer("git status")
        run.assert_not_called()

    def test_preprocessor_document_accepts_standalone_macro_expansions(self) -> None:
        path = Path(__file__).resolve().parents[1] / "curriculum/syntax/preprocessor.cpp"
        source = path.read_text(encoding="utf-8")
        (tree,) = syntax_trees(source, language="cpp")
        self.assertEqual(len(list(tree.find_data("cpp_macro_expansion"))), 2)
        self.assertTrue(_document_completion_graphs(str(path), source))
        with self.assertRaisesRegex(ValueError, "invalid cpp syntax"):
            syntax_trees("void f() { g() }", language="cpp")

    def test_systems_documents_parse_without_excerpt_recovery(self) -> None:
        systems = Path(__file__).resolve().parents[1] / "curriculum" / "systems"
        for name in ("esched.cpp", "iuring.cpp"):
            with self.subTest(name=name):
                path = systems / name
                self.assertTrue(_document_completion_graphs(str(path), path.read_text().strip()))
        with self.assertRaisesRegex(ValueError, "invalid cpp syntax"):
            syntax_trees("enum class [[nodiscard]] E { X = };", language="cpp")

    def test_c_excerpt_recovers_syntax_for_training(self) -> None:
        source = "int value = ;"
        with self.assertRaisesRegex(ValueError, "invalid c syntax"):
            _document_completion_graphs("excerpt.c", source)
        graphs = _document_completion_graphs("excerpt.c", source, c_excerpt=True)
        self.assertTrue(any("syntax:c_ERROR" in graph.labels for graph in graphs))

    def test_incomplete_cpp_excerpt_produces_training_graph(self) -> None:
        source = "int f() // missing opening brace{\nreturn 1;\n}\n"
        with self.assertRaisesRegex(ValueError, "invalid cpp syntax"):
            _document_completion_graphs("excerpt.cpp", source)
        graphs = _document_completion_graphs("excerpt.cpp", source, cpp_excerpt=True)
        self.assertTrue(any("cpp_error" in label for graph in graphs for label in graph.labels))

    def test_cpp_algorithm_documents_parse(self) -> None:
        algorithms = Path(__file__).resolve().parents[1] / "curriculum" / "algos"
        paths = sorted(algorithms.glob("*.cpp"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                graphs = _document_completion_graphs(str(path), path.read_text(encoding="utf-8"))
                self.assertTrue(graphs)

    def test_interactive_greeting_and_explicit_completion_use_distinct_paths(self) -> None:
        with (
            patch("sys.argv", ["cli.py", "checkpoint.pt"]),
            patch("builtins.input", side_effect=["hello", "/complete the child", "/quit"]),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("cli.NextWordPredictor") as predictor_class,
        ):
            predictor = predictor_class.return_value
            predictor.answer.return_value = "Hello!"
            predictor.generate.return_value = " reads."
            main()

        self.assertEqual(stdout.getvalue(), "Hello!\n reads.\n")
        self.assertEqual(predictor.answer.call_args.args, ("hello", None))
        self.assertEqual(predictor.generate.call_args.args, ("the child",))

    def test_interactive_triangle_question_uses_answer_path(self) -> None:
        question = "How many sides to a triangle?"
        with (
            patch("sys.argv", ["cli.py", "checkpoint.pt"]),
            patch("builtins.input", side_effect=[question, "/quit"]),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("cli.NextWordPredictor") as predictor_class,
        ):
            predictor = predictor_class.return_value
            predictor.answer.return_value = "3"
            main()

        self.assertEqual(stdout.getvalue(), "3\n")
        self.assertEqual(predictor.answer.call_args.args, (question, None))
        predictor.generate.assert_not_called()

    def test_jsonl_completion_uses_same_graph_for_training_and_inference(self) -> None:
        question = "Solve for x: x + 1 = 7?"
        context = [{"type": "text", "text": "x + 1 = 7."}]
        training = _text_answer_graph("<train>", _qa_jsonl_record(context, question, "x = 6"))
        inference = _text_answer_graph("<cli>", _qa_jsonl_record(context, question, "x = "), complete_answer=False)

        question_start = inference.labels.index("<QUESTION>")
        self.assertIn("<CONTEXT_TEXT>", inference.labels[:question_start])
        self.assertIn(f"{ANSWER_TOKEN_PREFIX}{ord('7')}", inference.labels[:question_start])
        self.assertIn("syntax:prose_paragraph", inference.labels[question_start:])
        self.assertEqual(training.labels[:len(inference.labels) - 1], inference.labels[:-1])
        self.assertEqual(training.target_nodes[:-1], inference.target_nodes)
        self.assertEqual(training.labels[inference.target_nodes[-1]], f"{ANSWER_TOKEN_PREFIX}{ord('6')}")

    def test_markdown_question_embeds_cpp_syntax(self) -> None:
        question = "Translate the following function to Python.\n\n```cpp\nint square(int x) { return x * x; }\n```"
        graph = _text_answer_graph("<test>", _qa_jsonl_record([], question, "def square(x):\n    return x * x\n"))
        start, end = graph.labels.index("<QUESTION>"), graph.labels.index("<ANSWER>")
        labels = graph.labels[start:end]
        self.assertIn("syntax:technical_sentence", labels)
        self.assertIn("syntax:cpp_function_definition", labels)
        self.assertIn("syntax:prose_fenced_code_block", labels)

    def test_code_answer_keeps_indentation_and_newlines(self) -> None:
        code = 'def f():\n    return "x"\n'
        record = _qa_jsonl_record([], "Complete the code.", code)
        graph = _text_answer_graph("<code>", record)
        tokens = [int(graph.labels[index].removeprefix(ANSWER_TOKEN_PREFIX))
                  for index in graph.target_nodes[:-1]]
        self.assertEqual(BYTE_TOKENIZER.decode(tokens), code)
        self.assertIn("syntax:python_function_definition", graph.labels)

    def test_markdown_translation_question_embeds_python_syntax(self) -> None:
        question = "Translate the following Python function to Rust.\n\n```python\ndef square(x):\n    return x * x\n```"
        graph = _text_answer_graph("<test>", _qa_jsonl_record([], question, "fn square(x: i32) -> i32 { x * x }"))
        start, end = graph.labels.index("<QUESTION>"), graph.labels.index("<ANSWER>")
        self.assertIn("syntax:python_function_definition", graph.labels[start:end])
        self.assertIn("syntax:prose_fenced_code_block", graph.labels[start:end])

    def test_markdown_translation_question_embeds_rust_syntax(self) -> None:
        question = "Translate the following Rust function to Python.\n\n```rust\nfn square(x: i64) -> i64 { x * x }\n```"
        graph = _text_answer_graph("<test>", _qa_jsonl_record([], question, "def square(x):\n    return x * x\n"))
        start, end = graph.labels.index("<QUESTION>"), graph.labels.index("<ANSWER>")
        self.assertIn("syntax:rust_function_item", graph.labels[start:end])
        self.assertIn("syntax:prose_fenced_code_block", graph.labels[start:end])

    def test_syntax_is_encoded_without_exposing_the_answer_suffix(self) -> None:
        context = [{"type": "code", "text": "int x = 1;"}]
        question = "She reads a book."
        training = _text_answer_graph("<train>", _qa_jsonl_record(context, question, "2 + 3"))
        inference = _text_answer_graph("<cli>", _qa_jsonl_record(context, question, "2"))
        target = inference.target_nodes[-1]
        self.assertIn("syntax:cpp_declaration", inference.labels[:inference.labels.index("<QUESTION>")])
        question_labels = inference.labels[inference.labels.index("<QUESTION>"):inference.labels.index("<ANSWER>")]
        for label in ("pronoun", "transitive_verb", "noun", "noun_phrase", "verb_phrase"):
            self.assertIn(f"syntax:{label}", question_labels)
        self.assertIn('production:pronoun -> "She"', question_labels)
        self.assertIn("production:verb_phrase -> verb:transitive_verb object:noun_phrase", question_labels)
        self.assertIn("grammar_relation:patient", question_labels)
        self.assertTrue(any(relation == "production_result" for relation, _, _, _ in inference.edges))
        self.assertIn("syntax:python_integer", inference.labels[inference.labels.index("<ANSWER>"):])
        self.assertEqual(training.labels[:target], inference.labels[:target])
        self.assertEqual(
            {edge for edge in training.edges if edge[2] <= target},
            {edge for edge in inference.edges if edge[2] <= target},
        )
        self.assertTrue(all(source < destination for _, source, destination, _ in training.edges))

    def test_document_completion_preserves_markdown_and_hides_future_tokens(self) -> None:
        markdown = "# Heading\n\nthe curious child reads a book."
        (graph,) = _document_completion_graphs("sample.md", markdown)
        tokens = [int(graph.labels[index].removeprefix(ANSWER_TOKEN_PREFIX))
                  for index in graph.target_nodes[:-1]]
        self.assertEqual(BYTE_TOKENIZER.decode(tokens), markdown)
        self.assertTrue(all(source < target for _, source, target, _ in graph.edges))

    def test_sentence_generation_dispatches_to_jsonl_completion(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        with patch.object(predictor, "_generate_completion", return_value=" child") as complete:
            self.assertEqual(predictor.generate("the", max_tokens=2), " child")
        complete.assert_called_once_with([], "Complete the text.", "the", 2)

    def test_grounded_question_passes_context_separately(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        exchange = {"type": "exchange", "question": "What is 2 + 3?", "answer": "5"}
        with patch.object(predictor, "_generate_completion", return_value="x") as complete:
            self.assertEqual(predictor.answer(
                "Which function returns int?", "int x;", source_type="code", history=[exchange],
            ), "x")
        context, question, prefix, _ = complete.call_args.args
        self.assertEqual(context, [{"type": "code", "text": "int x;"}, exchange])
        self.assertEqual((question, prefix), ("Which function returns int?", ""))
        graph = _text_answer_graph("<cli>", _qa_jsonl_record(context, question, prefix))
        markers = ("<CONTEXT_CODE>", "<HISTORY_QUESTION>", "<HISTORY_ANSWER>", "<QUESTION>")
        self.assertEqual([label for label in graph.labels if label in markers], list(markers))

    def test_completed_fields_without_a_grammar_raise(self) -> None:
        question = "What is 2 + 3?"
        invalid = "@@@ %%%"
        cases = (
            ("context text", [{"type": "text", "text": invalid}], question, "5"),
            ("context code", [{"type": "code", "text": "int = ;"}], question, "5"),
            ("question", [], invalid, "5"),
            ("answer", [], question, invalid),
        )
        for field, context, prompt, answer in cases:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"^{field}:"):
                _text_answer_graph("<test>", _qa_jsonl_record(context, prompt, answer))

    def test_unparseable_generated_answer_is_rejected(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        predictor.vocabulary = {label: index for index, label in enumerate(
            (UNKNOWN_LABEL, MASK_LABEL, ANSWER_END, f"{ANSWER_TOKEN_PREFIX}{ord('@')}")
        )}
        predictor.tokenizer = BYTE_TOKENIZER
        predictor.relations = {UNKNOWN_RELATION: 0}
        predictor.model = Mock()
        predictor.model.encode.return_value = torch.zeros(1, 1)
        predictor.model.output_projection.return_value = torch.tensor([0., 0., 0., 1.])
        with self.assertRaisesRegex(ValueError, "answer: no prose grammar matched"):
            predictor._generate_completion([], "What is 2 + 3?", "", 1)

    def test_interactive_questions_carry_successful_pairs_into_context(self) -> None:
        predictor = NextWordPredictor.__new__(NextWordPredictor)
        with (
            patch("cli.NextWordPredictor", return_value=predictor),
            patch("sys.argv", ["cli.py", "model.pt"]),
            patch("sys.stdout", new_callable=io.StringIO),
            patch("sys.stderr", new_callable=io.StringIO),
            patch("cli.torch.set_num_threads"),
            patch("builtins.input", side_effect=["First?", "Failed?", "Second?", "Third?", "/quit"]),
            patch.object(predictor, "_generate_completion",
                         side_effect=['Line one\n"Line two"', ValueError("failed"), "Two", "Three"]) as complete,
        ):
            main()

        calls = [call.args for call in complete.call_args_list]
        self.assertEqual(calls[0][:3], ([], "First?", ""))
        self.assertEqual(calls[-1][1:3], ("Third?", ""))
        first = {"type": "exchange", "question": "First?", "answer": 'Line one\n"Line two"'}
        self.assertEqual(calls[2][0], [first])
        self.assertEqual(calls[3][0], [first, {"type": "exchange", "question": "Second?", "answer": "Two"}])


if __name__ == "__main__":
    unittest.main()
