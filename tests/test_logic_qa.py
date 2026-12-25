import json
import unittest
from pathlib import Path

from gllm import GrammarParser
from gllm.qa import ANSWER_CANDIDATE, LOGIC_SUPPORTED, question_tree
from train import _qa_jsonl_record, _text_answer_graph

GRAMMARS = Path(__file__).resolve().parents[1] / "grammars"
import pytest

pytestmark = pytest.mark.smoke


class LogicQuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        parser = GrammarParser.from_file([GRAMMARS / "logic.bnf"], start_symbol="logic_qa_context")
        cls.context = parser.parse(
            "If P holds then Q holds. If Q holds then R holds. If X holds then Y holds."
        ).to_annotated_tree(resolve_ambiguity=True)
        cls.questions = GrammarParser.from_file([GRAMMARS / "code_question.bnf"])

    def test_support_follows_implications_in_the_given_direction(self) -> None:
        result = question_tree("Which follows from P, Y or R?", self.context, self.questions)
        edges = result.meta.relations
        self.assertEqual([str(edge.target) for edge in edges if edge.name == ANSWER_CANDIDATE], ["Y", "R"])
        self.assertEqual([str(edge.target) for edge in edges if edge.name == LOGIC_SUPPORTED], ["R"])

    def test_requires_exactly_one_supported_choice(self) -> None:
        for question in ("Which follows from P, Q or R?", "Which follows from R, P or Y?"):
            with self.subTest(question=question), self.assertRaisesRegex(ValueError, "exactly one"):
                question_tree(question, self.context, self.questions)

    def test_scored_implications_bind_shared_propositions_without_solving(self) -> None:
        graph = _text_answer_graph("logic", _qa_jsonl_record(
            [{"type": "text", "text": "If A holds then C holds. If C holds then F holds. If B holds then E holds."}],
            "Which follows from A, E or F? Reply with just the letter.", "F",
        ))
        edges = graph.edges
        consequents = {target for name, _, target, _ in edges if name == "logic_consequent"}
        antecedents = {source for name, source, _, _ in edges if name == "logic_antecedent"}
        self.assertEqual(len(consequents & antecedents), 1)
        self.assertEqual(sum(name == "logic_candidate" for name, *_ in edges), 2)
        self.assertEqual(sum(name == "logic_assumption" for name, *_ in edges), 1)
        self.assertEqual(len(graph.candidate_nodes), 2)
        self.assertEqual(graph.candidate_target, 1)
        changed = _text_answer_graph("logic", _qa_jsonl_record(
            [{"type": "text", "text": "If A holds then C holds. If C holds then F holds. If B holds then E holds."}],
            "Which follows from A, E or F? Reply with just the letter.", "E",
        ))
        boundary = graph.target_nodes[0]
        self.assertEqual(changed.candidate_nodes, graph.candidate_nodes)
        self.assertEqual(changed.candidate_target, 0)
        self.assertEqual(graph.labels[:boundary], changed.labels[:boundary])
        self.assertEqual(
            [edge for edge in edges if edge[2] < boundary],
            [edge for edge in changed.edges if edge[2] < boundary],
        )

    def test_logic_scorer_families_add_semantic_edges(self) -> None:
        path = GRAMMARS.parent / "tests" / "score_logic.jsonl"
        for line, relation in zip(path.read_text().splitlines(), [
            "logic_candidate", "logic_candidate", "logic_quantified_subject",
            "logic_quantified_subject", "logic_order_before", "logic_consequent",
            "logic_conjunction",
        ], strict=True):
            row = json.loads(line)
            graph = _text_answer_graph("logic", _qa_jsonl_record(
                row["context"], row["question"], row["answer"], output_type=row["output_type"],
            ))
            with self.subTest(question=row["question"]):
                self.assertIn(relation, {edge[0] for edge in graph.edges})

    def test_real_world_boolean_score_requires_multihop_agents(self) -> None:
        row = json.loads((GRAMMARS.parent / "tests" / "score_logic.jsonl").read_text().splitlines()[-1])
        graph = _text_answer_graph("logic", _qa_jsonl_record(
            row["context"], row["question"], row["answer"], output_type=row["output_type"],
        ))
        relations = [name for name, *_ in graph.edges]
        self.assertEqual(row["fork_depth"], 2)
        self.assertTrue({
            "logic_conjunction", "logic_disjunction", "logic_negation",
        }.issubset(relations))
        self.assertEqual(relations.count("logic_consequent"), 3)

    def test_scoring_records_match_training_output_types(self) -> None:
        for path in sorted((GRAMMARS.parent / "tests").glob("score_logic*.jsonl")):
            for line_number, line in enumerate(path.read_text().splitlines(), 1):
                row = json.loads(line)
                with self.subTest(path=path.name, line=line_number):
                    self.assertEqual(row["output_type"], "logic")
