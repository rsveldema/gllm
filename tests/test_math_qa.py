import json
import math
import re
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from gllm.parse_warnings import take_parser_warnings
from gllm.tool_call import parse_tool_call, parse_tool_reply
from gllm.workspace_tools import run_workspace_tool
import generate_math
import generate_math_fractions
import generate_math_signed_arithmetic
import generate_math_simplification
import generate_math_statistics
from train import (
    ANSWER_END,
    ANSWER_TOKEN_PREFIX,
    BYTE_TOKENIZER,
    EpochGenerator,
    _generated_example_groups,
    _qa_example_groups,
    _qa_jsonl_record,
    _qa_training_groups,
    _text_answer_graph,
)

ROOT = Path(__file__).resolve().parents[1]
import pytest

pytestmark = [pytest.mark.comprehensive, pytest.mark.math]


class MathQuestionTests(unittest.TestCase):
    def test_fraction_generator_uses_exact_fraction_and_decimal_answers(self) -> None:
        records = generate_math_fractions.random_records(101, 40)
        self.assertEqual(records, generate_math_fractions.random_records(101, 40))
        self.assertNotEqual(records, generate_math_fractions.random_records(102, 40))
        decimal_calls = [record for record in records if record["output_type"] == "code"]
        fraction_records = [
            record for record in records
            if record["output_type"] == "prose" and not record["context"]
        ]
        self.assertEqual(len(decimal_calls), 40)
        self.assertEqual(len(fraction_records), 120)
        for record in fraction_records:
            answer = record["answer"].removeprefix("The result is ").removesuffix(".")
            numerator, denominator = map(int, answer.split("/"))
            self.assertGreater(denominator, 1)
            self.assertEqual(math.gcd(numerator, denominator), 1)
            self.assertEqual(str(Fraction(numerator, denominator)), answer)
        for index, record in enumerate(records):
            if record["output_type"] != "code":
                continue
            match = re.fullmatch(
                r"What is the value of (\d+)/(\d+) as a decimal number\?",
                record["question"],
            )
            self.assertIsNotNone(match)
            numerator, denominator = map(int, match.groups())
            call = parse_tool_call(record["answer"])
            self.assertEqual(call.name, "calculate")
            self.assertEqual(call.arguments["expression"], f"{numerator} / {denominator}")
            result = run_workspace_tool(call.name, call.arguments, ROOT)
            self.assertRegex(result.stdout, r"^0\.\d+$")
            self.assertEqual(Decimal(numerator) / Decimal(denominator), Decimal(result.stdout))
            reply = records[index + 1]
            self.assertEqual(reply["question"], record["question"])
            self.assertEqual(reply["answer"], result.stdout)
            self.assertEqual(parse_tool_reply(reply["context"][-1]["text"]), result)

    def test_signed_arithmetic_and_statistics_generators_route_through_calculator(self) -> None:
        for module in (generate_math_signed_arithmetic, generate_math_statistics):
            for seed in range(1, 6):
                records = module.random_records(seed, 3)
                self.assertEqual(len(records) % 2, 0)
                for request, reply in zip(records[::2], records[1::2], strict=True):
                    self.assertEqual(request["output_type"], "code")
                    self.assertEqual(reply["output_type"], "prose")
                    call = parse_tool_call(request["answer"])
                    self.assertEqual(call.name, "calculate")
                    result = run_workspace_tool(call.name, call.arguments, ROOT)
                    self.assertEqual(reply["question"], request["question"])
                    self.assertEqual(reply["answer"], result.stdout)
                    self.assertEqual(reply["context"][:-1], request["context"])
                    self.assertEqual(parse_tool_reply(reply["context"][-1]["text"]), result)

    def test_simplification_generator_teaches_rules_with_symbolic_and_numeric_letters(self) -> None:
        records = generate_math_simplification.random_records(101, 40)
        self.assertEqual(records, generate_math_simplification.random_records(101, 40))
        self.assertNotEqual(records, generate_math_simplification.random_records(102, 40))
        self.assertEqual(len(records), 40 * len(generate_math_simplification.FAMILIES))
        patterns = (
            (r"([a-z0-9]+)/([a-z0-9]+) \+ ([a-z0-9]+)/\2",
             lambda m: f"({m[1]} + {m[3]})/{m[2]}"),
            (r"([a-z0-9]+)/([a-z0-9]+) - ([a-z0-9]+)/\2",
             lambda m: f"({m[1]} - {m[3]})/{m[2]}"),
            (r"([a-z0-9]+)/([a-z0-9]+) \+ ([a-z0-9]+)/([a-z0-9]+)",
             lambda m: f"({m[1]} * {m[4]} + {m[3]} * {m[2]})/({m[2]} * {m[4]})"),
            (r"([a-z0-9]+)/([a-z0-9]+) - ([a-z0-9]+)/([a-z0-9]+)",
             lambda m: f"({m[1]} * {m[4]} - {m[3]} * {m[2]})/({m[2]} * {m[4]})"),
            (r"([a-z0-9]+)/([a-z0-9]+) \* ([a-z0-9]+)/([a-z0-9]+)",
             lambda m: f"({m[1]} * {m[3]})/({m[2]} * {m[4]})"),
            (r"([a-z0-9]+)\^2 ([+-]) \1",
             lambda m: f"{m[1]}*({m[1]} {m[2]} 1)"),
        )
        renderings = set()
        for record in records:
            self.assertEqual(record["context"], [])
            self.assertEqual(record["epoch"], -1)
            self.assertEqual(record["output_type"], "prose")
            expression = re.search(r"`([^`]+)`", record["question"]).group(1)
            result = re.search(r"`([^`]+)`", record["answer"]).group(1)
            for pattern, expected in patterns:
                match = re.fullmatch(pattern, expression)
                if match:
                    self.assertEqual(result, expected(match), expression)
                    for group in match.groups():
                        if group.isalnum():
                            renderings.add("number" if group.isdigit() else "symbol")
                    break
            else:
                self.fail(f"unrecognized simplification expression: {expression}")
        self.assertEqual(renderings, {"number", "symbol"})

    def test_simplification_records_build_graphs_without_parser_warnings(self) -> None:
        take_parser_warnings()
        try:
            for epoch in (1, 2):
                records = generate_math_simplification.random_records(epoch, 4)
                for index, record in enumerate(records, 1):
                    _text_answer_graph(
                        f"generated:math_simplification:{epoch}:{index}",
                        json.dumps(record),
                    )
            self.assertEqual(take_parser_warnings(), [])
        finally:
            take_parser_warnings()

    def test_percentage_score_questions_are_held_out_and_calculator_correct(self) -> None:
        scorer = [
            json.loads(line)
            for line in (ROOT / "tests" / "score_questions.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        percentage_cases = scorer[-4:]
        self.assertEqual(
            [item["answer"] for item in percentage_cases],
            ["36", "27", "300", "288"],
        )
        curriculum_questions = {
            item["question"]
            for path in (ROOT / "curriculum_qa").glob("*.jsonl")
            for item in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        }
        self.assertTrue(all(item["question"] not in curriculum_questions for item in percentage_cases))
        expressions = (
            "(15 * 240) // 100",
            "(30 * 90) // 100",
            "240 + (25 * 240) // 100",
            "360 - (20 * 360) // 100",
        )
        self.assertEqual(
            [run_workspace_tool("calculate", {"expression": expression}, ROOT).stdout
             for expression in expressions],
            [item["answer"] for item in percentage_cases],
        )

    def test_arithmetic_language_covers_normalization_paraphrases_and_compounds(self) -> None:
        path = ROOT / "curriculum_qa" / "arithmetic_language.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertGreaterEqual(len(records), 2_000)
        questions = [record["question"].lower() for record in records]
        self.assertIn("what is twentyone as a number?", questions)
        for phrase in (
            "sum of", "difference between", "product of", "quotient of", "then multiply",
            "% of", "percent of", "increase", "decrease",
        ):
            self.assertTrue(any(phrase in question for question in questions), phrase)
        self.assertTrue(any(re.search(r"\d+.*(?:one|two|three|four|five)", question)
                            for question in questions))

        routing_indexes = [
            index for index, item in enumerate(records) if item["answer"].startswith("<tool>")
        ]
        self.assertGreaterEqual(len(routing_indexes), 800)
        for index in routing_indexes:
            routing, final = records[index:index + 2]
            call = parse_tool_call(routing["answer"])
            result = run_workspace_tool(call.name, call.arguments, ROOT)
            self.assertEqual(final["question"], routing["question"])
            self.assertEqual(final["answer"], result.stdout)
            self.assertEqual(parse_tool_reply(final["context"][-1]["text"]), result)

    def test_percentage_curriculum_covers_broad_numeric_operands(self) -> None:
        records = [
            json.loads(line)
            for line in (ROOT / "curriculum_qa" / "arithmetic_language.jsonl").read_text().splitlines()
        ]
        operands = set()
        for item in records:
            if not item["answer"].startswith("<tool>"):
                continue
            expression = parse_tool_call(item["answer"]).arguments["expression"]
            direct = re.fullmatch(r"\((\d+) \* (\d+)\) // 100", expression)
            adjusted = re.fullmatch(
                r"(\d+) [+-] \((\d+) \* \1\) // 100", expression,
            )
            if direct:
                operands.add((int(direct[1]), int(direct[2])))
            elif adjusted:
                operands.add((int(adjusted[2]), int(adjusted[1])))

        percentages = {percentage for percentage, _ in operands}
        values = {value for _, value in operands}
        self.assertEqual(percentages, set(range(1, 100)))
        self.assertGreaterEqual(len(values), 90)
        self.assertLess(min(values), 10)
        self.assertGreater(max(values), 900)

    def test_percentage_curriculum_pairs_each_percentage_with_every_operand_shape(self) -> None:
        records = [
            json.loads(line)
            for line in (ROOT / "curriculum_qa" / "arithmetic_language.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        values_by_percentage: dict[int, set[int]] = {}
        for item in records:
            if not item["answer"].startswith("<tool>"):
                continue
            expression = parse_tool_call(item["answer"]).arguments["expression"]
            direct = re.fullmatch(r"\((\d+) \* (\d+)\) // 100", expression)
            adjusted = re.fullmatch(r"(\d+) [+-] \((\d+) \* \1\) // 100", expression)
            if direct:
                percentage, value = int(direct[1]), int(direct[2])
            elif adjusted:
                value, percentage = int(adjusted[1]), int(adjusted[2])
            else:
                continue
            values_by_percentage.setdefault(percentage, set()).add(value)

        self.assertEqual(set(values_by_percentage), set(range(1, 100)))
        for percentage, values in values_by_percentage.items():
            # A percentage practiced only against one operand magnitude does not
            # transfer to a fresh one, so each needs every operand magnitude that
            # can stay integral, plus a round three-digit value like the scorer's
            # 240. Integral results require a multiple of 100/gcd(p, 100), which
            # rules out the smallest magnitudes for percentages that share no
            # factor with 100.
            denominator = 100 // math.gcd(percentage, 100)
            for low, high in ((1, 9), (10, 99), (100, 999)):
                smallest = -(-low // denominator) * denominator
                if smallest > high:
                    continue
                digits = len(str(low))
                self.assertTrue(any(len(str(value)) == digits for value in values),
                                f"{percentage}% lacks a {digits}-digit value")
            self.assertTrue(any(len(str(value)) == 3 and value % 10 == 0 for value in values),
                            f"{percentage}% lacks a round three-digit value")

    def test_percentage_curriculum_mixes_digit_and_word_operand_forms(self) -> None:
        records = [
            json.loads(line)
            for line in (ROOT / "curriculum_qa" / "arithmetic_language.jsonl").read_text().splitlines()
        ]
        word = r"[A-Za-z][A-Za-z -]*"
        forms = {
            "digits percent sign": r"Increase \d+ by \d+%\.",
            "digits word percent": r"Increase \d+ by " + word + r" percent\.",
            "word value digits percent": r"Increase " + word + r" by \d+ percent\.",
            "word value word percent": r"Increase " + word + r" by " + word + r" percent\.",
            "word percent sign of digits": r"What is \d+% of " + word + r"\?",
            "word percent of digits": r"What is " + word + r" percent of \d+\?",
        }
        questions = [record["question"] for record in records]
        for name, pattern in forms.items():
            matches = [question for question in questions if re.fullmatch(pattern, question)]
            self.assertGreaterEqual(len(matches), 10, name)

    def test_arithmetic_examples_route_to_calculator_then_use_its_reply(self) -> None:
        names = (
            "arithmetic_addition.jsonl",
            "arithmetic_addition_generalization.jsonl",
            "arithmetic_multidigit_addition.jsonl",
            "arithmetic_multidigit_multiplication.jsonl",
        )
        for name in names:
            path = ROOT / "curriculum_qa" / name
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records) % 2, 0)
            for routing, final in zip(records[::2], records[1::2], strict=True):
                call = parse_tool_call(routing["answer"])
                self.assertEqual(call.name, "calculate")
                result = run_workspace_tool(call.name, call.arguments, ROOT)
                self.assertEqual(final["question"], routing["question"])
                self.assertEqual(final["answer"], result.stdout)
                self.assertEqual(final["context"][:-1], routing["context"])
                self.assertEqual(parse_tool_reply(final["context"][-1]["text"]), result)
            groups = _qa_example_groups([path])
            self.assertTrue(all(len(group) in {2, 4} for group in groups))
            self.assertTrue(all(
                sum(example.answer.startswith("<tool>") for example in group) * 2 == len(group)
                for group in groups
            ))

    def test_addition_generalization_pairs_are_correct_reversed_and_held_out(self) -> None:
        path = ROOT / "curriculum_qa" / "arithmetic_addition_generalization.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        score_questions = {
            json.loads(line)["question"]
            for line in (ROOT / "tests" / "score_questions.jsonl").read_text(encoding="utf-8").splitlines()
        }
        pairs = {}
        for record in records[::2]:
            match = re.fullmatch(r"What is (\d+) \+ (\d+)\?", record["question"])
            self.assertIsNotNone(match)
            assert match is not None
            left, right = int(match[1]), int(match[2])
            call = parse_tool_call(record["answer"])
            self.assertEqual(call.arguments["expression"], f"{left} + {right}")
            pairs[(left, right)] = record["answer"]

        self.assertEqual(len(records), 80)
        self.assertTrue(all((right, left) in pairs for left, right in pairs))
        self.assertFalse(score_questions & {record["question"] for record in records})
        self.assertEqual(len(_qa_training_groups([path])), 40)

    def test_multidigit_addition_balances_operand_shapes_and_carries(self) -> None:
        records = [
            json.loads(line)
            for line in (ROOT / "curriculum_qa" / "arithmetic_multidigit_addition.jsonl")
            .read_text(encoding="utf-8").splitlines()
        ]
        scorer_questions = {
            json.loads(line)["question"]
            for line in (ROOT / "tests" / "score_questions.jsonl").read_text().splitlines()
        }
        shape_counts: dict[tuple[int, int], int] = {}
        carries = 0
        for item in records[::2]:
            expression = parse_tool_call(item["answer"]).arguments["expression"]
            match = re.fullmatch(r"(\d+) \+ (\d+)", expression)
            self.assertIsNotNone(match, expression)
            assert match is not None
            left, right = int(match[1]), int(match[2])
            shape = (len(match[1]), len(match[2]))
            shape_counts[shape] = shape_counts.get(shape, 0) + 1
            carries += (left % 10 + right % 10) >= 10

        self.assertEqual(shape_counts, {(2, 1): 200, (2, 2): 200, (3, 2): 200, (3, 3): 200})
        self.assertGreaterEqual(carries, 300)
        self.assertFalse(scorer_questions & {item["question"] for item in records})

    def test_context_recall_examples_preserve_facts_across_irrelevant_turns(self) -> None:
        path = ROOT / "curriculum_qa" / "context_recall.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        groups = _qa_training_groups([path])
        episodes: dict[str, list[dict]] = {}

        self.assertEqual(len(groups), 48)
        self.assertTrue(all(len(group) == 7 for group in groups))
        for record in records:
            if record["context"]:
                root_question = record["context"][0]["question"]
            else:
                root_question = record["question"]
            episodes.setdefault(root_question, []).append(record)

        self.assertEqual(len(episodes), 48)
        irrelevant_statements = []
        assignments = set()
        for root_question, episode in episodes.items():
            match = re.fullmatch(r"Assume that X is (.+)\.", root_question)
            self.assertIsNotNone(match, root_question)
            assert match is not None
            x_value = match[1]
            self.assertEqual(len(episode), 7)

            history = []
            for record in episode[:4]:
                self.assertEqual(record["context"], history)
                self.assertEqual(record["answer"], "ok.")
                history.append({
                    "type": "exchange",
                    "question": record["question"],
                    "answer": record["answer"],
                })
            self.assertFalse(episode[1]["question"].startswith("Assume"))
            irrelevant_statements.append(episode[1]["question"])
            y_match = re.fullmatch(r"Assume that Y is (.+)\.", episode[2]["question"])
            self.assertIsNotNone(y_match, episode[2]["question"])
            assert y_match is not None
            y_value = y_match[1]
            assignments.add((x_value, y_value))
            self.assertFalse(episode[3]["question"].startswith("Assume"))
            irrelevant_statements.append(episode[3]["question"])

            expected_sum = (
                str(int(x_value) + int(y_value))
                if x_value.isdecimal() and y_value.isdecimal()
                else x_value + y_value
            )
            answers = {record["question"]: record["answer"] for record in episode[4:]}
            self.assertEqual(
                answers,
                {
                    "What is x?": x_value,
                    "What is y?": y_value,
                    "What is X + Y?": expected_sum,
                },
            )
            self.assertTrue(all(record["context"] == history for record in episode[4:]))
        self.assertIn(("123", "5"), assignments)
        self.assertEqual(len(irrelevant_statements), 96)
        self.assertEqual(len(set(irrelevant_statements)), 96)

    def test_addition_curriculum_covers_single_digit_pairs_and_contexts(self) -> None:
        path = ROOT / "curriculum_qa" / "arithmetic_addition.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        groups = _qa_training_groups([path])
        examples: dict[tuple[int, int], dict[str, set[str]]] = {}

        self.assertEqual(sum(len(group) for group in groups), len(records))
        for record in records[::2]:
            match = re.fullmatch(r"What is ([0-9]) \+ ([0-9])(\?)?", record["question"])
            self.assertIsNotNone(match, record["question"])
            assert match is not None
            left, right = int(match[1]), int(match[2])
            call = parse_tool_call(record["answer"])
            self.assertEqual(call.arguments["expression"], f"{left} + {right}")
            context = record["context"]
            if not context:
                context_type = "none"
            else:
                self.assertEqual(len(context), 1)
                entry = context[0]
                self.assertEqual(entry["type"], "text")
                if match := re.fullmatch(r"A (\w+) (\w+) rests in the garden\.", entry["text"]):
                    context_type = "plain"
                else:
                    distractors = re.fullmatch(
                        r"The shelf holds (\d+) books, and the clock shows (\d+) minutes\.",
                        entry["text"],
                    )
                    self.assertIsNotNone(distractors, entry["text"])
                    assert distractors is not None
                    self.assertGreaterEqual(int(distractors[1]), 20)
                    self.assertGreaterEqual(int(distractors[2]), 40)
                    context_type = "numeric"
            examples.setdefault((left, right), {}).setdefault(
                record["question"], set()
            ).add(context_type)

        self.assertEqual(set(examples), {(left, right) for left in range(10) for right in range(10)})
        for questions in examples.values():
            self.assertEqual(len(questions), 2)
            self.assertTrue(all(
                contexts == {"none", "plain", "numeric"}
                for contexts in questions.values()
            ))

    def test_math_generator_examples_supervise_answer_tokens(self) -> None:
        generator = EpochGenerator("math", 0, "general", 3)
        examples = [
            example
            for group in _generated_example_groups(generator, 1, 7)
            for example in group
        ]
        self.assertGreater(len(examples), 0)
        for example in examples:
            target_tokens = []
            for graph in example.graphs(BYTE_TOKENIZER):
                target_labels = [graph.labels[index] for index in graph.target_nodes[:-1]]
                target_tokens.extend(
                    BYTE_TOKENIZER.token_id(label.removeprefix(ANSWER_TOKEN_PREFIX))
                    for label in target_labels
                )
            self.assertEqual(BYTE_TOKENIZER.decode(target_tokens), example.answer)

    def test_math_generator_refreshes_values_and_variable_names(self) -> None:
        records = generate_math.random_records(101, 4)
        self.assertEqual(records, generate_math.random_records(101, 4))
        self.assertNotEqual(records, generate_math.random_records(102, 4))
        variables = set()
        for seed in range(1, 31):
            for record in generate_math.random_records(seed, 4):
                if record["question"].startswith("Solve"):
                    match = re.match(r"Solve(?: for)? \(?\d*([a-z])", record["question"])
                    self.assertIsNotNone(match, record["question"])
                    variables.add(match.group(1))
        self.assertEqual(variables, set(generate_math.VARIABLE_NAMES))
        for record in records:
            self.assertEqual(record["epoch"], -1)
            self.assertIn(record["output_type"], {"code", "prose"})

    def test_math_generator_routes_arithmetic_through_calculator(self) -> None:
        for seed in range(1, 11):
            records = generate_math.random_records(seed, 4)
            index = 0
            while index < len(records):
                record = records[index]
                if record["output_type"] == "prose":
                    index += 1
                    continue
                call = parse_tool_call(record["answer"])
                self.assertEqual(call.name, "calculate")
                result = run_workspace_tool(call.name, call.arguments, ROOT)
                reply = records[index + 1]
                self.assertEqual(reply["question"], record["question"])
                self.assertEqual(reply["answer"], result.stdout)
                self.assertEqual(reply["context"][:-1], record["context"])
                self.assertEqual(parse_tool_reply(reply["context"][-1]["text"]), result)
                index += 2

    def test_focused_math_epoch_generators_refresh_examples_and_build_graphs(self) -> None:
        config = json.loads(
            (ROOT / "configs" / "train-focused-math.json").read_text(encoding="utf-8")
        )
        manifest = json.loads(
            (ROOT / "configs" / "focused-learning-MoE.json").read_text(encoding="utf-8")
        )
        math_topic = next(topic for topic in manifest["topics"] if topic["name"] == "math")
        self.assertEqual(config["epoch_generators"], math_topic["epoch_generators"])
        generators = [EpochGenerator(**entry) for entry in config["epoch_generators"]]
        self.assertEqual(
            {generator.name for generator in generators},
            {
                "physics_expert",
                "physics_narrative",
                "physics_file_measurements",
                "physics_mechanics",
                "physics_predictions",
                "physics_practice",
                "math",
                "math_practice",
                "math_identities",
                "math_fractions",
                "math_signed_arithmetic",
                "math_simplification",
                "math_statistics",
            },
        )
        for generator in generators:
            first = [
                example
                for group in _generated_example_groups(generator, 1, 7)
                for example in group
            ]
            second = [
                example
                for group in _generated_example_groups(generator, 2, 7)
                for example in group
            ]
            self.assertGreater(len(first), 0, generator.name)
            self.assertNotEqual(
                {(example.question, example.answer) for example in first},
                {(example.question, example.answer) for example in second},
                generator.name,
            )
            for example in first:
                _text_answer_graph(
                    example.source,
                    _qa_jsonl_record(example.context, example.question, ""),
                    complete_answer=False,
                    required_grammar=example.required_grammar,
                )
                if generator.name == "physics_file_measurements" and example.output_type == "code":
                    call = parse_tool_call(example.answer)
                    self.assertEqual(call.name, "cat")
                    self.assertIn(call.arguments["path"], example.question)

    def test_measurement_epoch_generator_pairs_calls_with_replies(self) -> None:
        generator = EpochGenerator(
            "physics_file_measurements", 0, "physics", 2,
        )
        examples = [
            example
            for group in _generated_example_groups(generator, 1, 11)
            for example in group
        ]
        self.assertEqual(len(examples) % 2, 0)
        for request, conclusion in zip(examples[::2], examples[1::2], strict=True):
            call = parse_tool_call(request.answer)
            reply = parse_tool_reply(conclusion.context[0]["text"])
            self.assertEqual(call.name, "cat")
            self.assertEqual(request.question, conclusion.question)
            self.assertIn(call.arguments["path"], request.question)
            self.assertTrue(reply.stdout)
            self.assertEqual(reply.return_code, 0)

    def test_training_keeps_labeled_answers_without_calculating_them(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "math.jsonl"
            path.write_text(
                '{"context":[],"question":"What is 2 + 3?","answer":"6","output_type":"prose","epoch":-1}\n',
                encoding="utf-8",
            )
            [[graph]] = _qa_training_groups([path])
            self.assertEqual(
                [graph.labels[index] for index in graph.target_nodes],
                [f"{ANSWER_TOKEN_PREFIX}{BYTE_TOKENIZER.encode('6')[0]}", ANSWER_END],
            )
