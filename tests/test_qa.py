import json
import unittest
from pathlib import Path

import generate_openmp
from gllm import GrammarParser
from gllm.english_syntax import prose_patch_sources
from gllm.qa import (
    ANSWER_CANDIDATE,
    OPENMP_ELIGIBLE,
    insert_openmp_directive,
    question_tree,
)

GRAMMARS = Path(__file__).resolve().parents[1] / "grammars"
import pytest

pytestmark = pytest.mark.smoke


class OpenMPQuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cpp = GrammarParser.from_file([GRAMMARS / "cpp_subset.bnf"])
        cls.questions = GrammarParser.from_file([GRAMMARS / "code_question.bnf"])

    def test_selects_loop_in_requested_function_and_reparses_edit(self) -> None:
        source = (
            "void other(int N) { for (int i=0;i<N;i++) { data[i]++; } }\n"
            "void foo(int N) { int total=0; for (int i=0;i<N;i++) { total++; }\n"
            "    for (int i=0;i<N;i++) { data[i]++; } }\n"
        )
        context = self.cpp.parse(source).to_annotated_tree(resolve_ambiguity=True)
        graph = question_tree("parallelize foo using openmp", context, self.questions)
        candidates = [
            edge.target for edge in graph.meta.relations if edge.name == ANSWER_CANDIDATE
        ]
        eligible = [
            edge.target for edge in graph.meta.relations if edge.name == OPENMP_ELIGIBLE
        ]
        self.assertEqual(len(candidates), 2)
        (loop,) = eligible
        self.assertIs(loop, candidates[1])
        result = insert_openmp_directive(source, loop.start_pos)
        self.assertIn("    #pragma omp parallel for\n    for", result)
        self.assertEqual(result.replace("    #pragma omp parallel for\n", ""), source)
        edited = self.cpp.parse(result).to_annotated_tree(resolve_ambiguity=True)
        with self.assertRaisesRegex(ValueError, "already contains"):
            question_tree("Parallelize foo using OpenMP", edited, self.questions)

    def test_shared_scalar_update_is_outside_supported_pattern(self) -> None:
        source = "void foo(int N) { int total=0; for (int i=0;i<N;i++) { total++; } }"
        context = self.cpp.parse(source).to_annotated_tree(resolve_ambiguity=True)
        with self.assertRaisesRegex(ValueError, "no supported elementwise loop"):
            question_tree("Parallelize foo using OpenMP", context, self.questions)

    def test_curriculum_answers_contain_parallelized_code(self) -> None:
        path = Path(__file__).resolve().parents[1] / "curriculum_qa" / "openmp.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(records), 8)
        for record in records:
            with self.subTest(question=record["question"]):
                source = record["context"][0]["text"]
                context = self.cpp.parse(source).to_annotated_tree(resolve_ambiguity=True)
                graph = question_tree(record["question"], context, self.questions)
                loops = [
                    edge.target for edge in graph.meta.relations
                    if edge.name == OPENMP_ELIGIBLE
                ]
                self.assertEqual(len(loops), 1)
                self.assertEqual(
                    record["answer"], insert_openmp_directive(source, loops[0].start_pos)
                )
                self.assertEqual(record["output_type"], "code")

    def test_curriculum_renders_from_templates(self) -> None:
        path = Path(__file__).resolve().parents[1] / "curriculum_qa" / "openmp.jsonl"
        committed = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(generate_openmp.records(), committed)

    def test_generator_regenerates_identifiers_each_epoch(self) -> None:
        first = generate_openmp.random_records(101, 6)
        second = generate_openmp.random_records(102, 6)
        self.assertEqual(first, generate_openmp.random_records(101, 6))
        self.assertNotEqual(first, second)
        generated_names = {
            str(variant[name]).casefold()
            for variant in generate_openmp.random_variants(101, 6)
            for name in generate_openmp._NAME_PLACEHOLDERS
        }
        self.assertFalse(generated_names & generate_openmp._FIXED_NAMES)
        self.assertFalse(
            generated_names & {source.casefold() for source in prose_patch_sources()},
        )
        variants = generate_openmp.random_variants(101, 20)
        self.assertEqual({variant["array_first"] for variant in variants}, {True, False})
        for record in first + second:
            with self.subTest(question=record["question"]):
                source = record["context"][0]["text"]
                context = self.cpp.parse(source).to_annotated_tree(resolve_ambiguity=True)
                graph = question_tree(record["question"], context, self.questions)
                loops = [
                    edge.target for edge in graph.meta.relations
                    if edge.name == OPENMP_ELIGIBLE
                ]
                self.assertEqual(len(loops), 1)
                self.assertEqual(
                    record["answer"], insert_openmp_directive(source, loops[0].start_pos),
                )
                self.assertEqual(record["output_type"], "code")
