import json
import unittest
from pathlib import Path

import generate_logic_chain_of_thought
from gllm.tool_call import parse_tool_call, parse_tool_reply
from gllm.workspace_tools import run_workspace_tool
from train import BYTE_TOKENIZER, EpochGenerator, _generated_example_groups

ROOT = Path(__file__).resolve().parents[1]
import pytest

pytestmark = pytest.mark.comprehensive


class LogicChainOfThoughtTests(unittest.TestCase):
    def test_seed_problem_is_template_rendered(self) -> None:
        variant = generate_logic_chain_of_thought._variant({
            "place": "cafeteria",
            "purpose": "lunch",
            "item": "apples",
            "initial": 23,
            "used": 20,
            "bought": 6,
        })
        self.assertEqual(
            variant["question"],
            "Answer the following question by reasoning step-by-step: the cafeteria "
            "had 23 apples and they used 20 for lunch and bought 6 more, how many "
            "apples do they have?",
        )
        self.assertEqual(
            variant["answer"],
            "The cafeteria had 23 apples originally. They used 20 to make lunch. "
            "So they had 23 - 20 = 3. They bought 6 more, so they have 3 + 6 = 9.",
        )
        self.assertEqual(variant["expressions"], ("23 - 20", "3 + 6"))
        self.assertEqual(variant["results"], (3, 9))

        tennis = generate_logic_chain_of_thought._tennis_variant({
            "person": "roger",
            "pronoun": "he",
            "item": "tennis balls",
            "container_singular": "can",
            "container_plural": "cans",
            "initial": 5,
            "containers": 2,
            "per_container": 3,
        })
        self.assertEqual(
            tennis["question"],
            "Answer the following question by reasoning step-by-step: roger has "
            "5 tennis balls. He buys 2 more cans of tennis balls. Each can has "
            "3 tennis balls. How many tennis balls does he have now?",
        )
        self.assertEqual(
            tennis["answer"],
            "Roger started with 5 tennis balls. 2 cans of 3 tennis balls each is "
            "6 tennis balls. So Roger has 5 + 6 = 11. Roger therefore has 11 "
            "tennis balls now.",
        )
        self.assertEqual(tennis["expressions"], ("2 * 3", "5 + 6"))
        self.assertEqual(tennis["results"], (6, 11))

        percentage = generate_logic_chain_of_thought._percentage_variant({
            "item": "jacket",
            "currency": "euros",
            "price": 10,
            "raise_percent": 25,
            "discount_percent": 25,
        })
        self.assertEqual(
            percentage["question"],
            "Answer the following question by reasoning step-by-step: A jacket "
            "costs 10 euros, the store raises the price with 25% then offers a "
            "25% discount on the new price. What is the new price? Think step-by-step",
        )
        self.assertEqual(
            percentage["answer"],
            "Adding 25% and subtracting 25% could cancel out at first, but the "
            "discount uses the new price. 25% of 10 euros is 2.5 euros, so the "
            "price after the increase is 12.5 euros. 25% of 12.5 euros is "
            "3.125 euros, so the price after the discount is 9.375 euros. So the "
            "changes do not cancel out, and the new price is 9.375 euros.",
        )
        self.assertEqual(
            percentage["expressions"],
            (
                "10 * 25 / 100",
                "10 * 125 / 100",
                "10 * 125 * 25 / 10000",
                "10 * 125 * 75 / 10000",
            ),
        )
        self.assertEqual(percentage["results"], (2.5, 12.5, 3.125, 9.375))

    def test_generator_pairs_calculator_calls_with_cumulative_replies_and_cot(self) -> None:
        first = generate_logic_chain_of_thought.random_variants(101, 12)
        second = generate_logic_chain_of_thought.random_variants(102, 12)
        self.assertEqual(
            first, generate_logic_chain_of_thought.random_variants(101, 12),
        )
        self.assertNotEqual(first, second)
        self.assertEqual(
            {variant["place"] for variant in first},
            set(generate_logic_chain_of_thought.PLACES),
        )
        self.assertEqual(
            {variant["purpose"] for variant in first},
            set(generate_logic_chain_of_thought.PURPOSES),
        )
        self.assertEqual(
            {variant["item"] for variant in first},
            set(generate_logic_chain_of_thought.ITEMS),
        )
        tennis = generate_logic_chain_of_thought.tennis_variants(101, 12)
        self.assertEqual(
            tennis, generate_logic_chain_of_thought.tennis_variants(101, 12),
        )
        self.assertNotEqual(
            tennis, generate_logic_chain_of_thought.tennis_variants(102, 12),
        )
        self.assertEqual(
            {variant["person"] for variant in tennis},
            {person for person, _pronoun in generate_logic_chain_of_thought.PEOPLE},
        )
        self.assertEqual(
            {variant["item"] for variant in tennis},
            set(generate_logic_chain_of_thought.TENNIS_ITEMS),
        )
        self.assertEqual(
            {
                (variant["container_singular"], variant["container_plural"])
                for variant in tennis
            },
            set(generate_logic_chain_of_thought.CONTAINERS),
        )
        self.assertTrue(
            {
                ("bag", "bags"), ("bucket", "buckets"), ("sack", "sacks"),
                ("tote", "totes"), ("barrel", "barrels"),
            }
            <= set(generate_logic_chain_of_thought.CONTAINERS)
        )
        percentage = generate_logic_chain_of_thought.percentage_variants(101, 12)
        self.assertEqual(
            percentage, generate_logic_chain_of_thought.percentage_variants(101, 12),
        )
        self.assertNotEqual(
            percentage, generate_logic_chain_of_thought.percentage_variants(102, 12),
        )
        self.assertEqual(
            {variant["item"] for variant in percentage},
            set(generate_logic_chain_of_thought.PRICE_ITEMS),
        )
        self.assertEqual(
            {variant["currency"] for variant in percentage},
            set(generate_logic_chain_of_thought.CURRENCIES),
        )
        self.assertEqual(
            {variant["raise_percent"] for variant in percentage},
            set(generate_logic_chain_of_thought.PERCENTAGES),
        )
        self.assertTrue(all(
            variant["discount_percent"] == variant["raise_percent"]
            for variant in percentage
        ))
        for variant in first:
            self.assertEqual(
                variant["expressions"],
                (f"{variant['initial']} - {variant['used']}",
                 f"{variant['remaining']} + {variant['bought']}"),
            )
            self.assertEqual(variant["remaining"], variant["initial"] - variant["used"])
            self.assertEqual(variant["total"], variant["remaining"] + variant["bought"])
            self.assertIn(str(variant["place"]), variant["question"])
            self.assertIn(str(variant["item"]), variant["question"])
            self.assertIn(str(variant["purpose"]), variant["question"])
        for variant in tennis:
            self.assertEqual(
                variant["expressions"],
                (f"{variant['containers']} * {variant['per_container']}",
                 f"{variant['initial']} + {variant['added']}"),
            )
            self.assertEqual(
                variant["added"], variant["containers"] * variant["per_container"],
            )
            self.assertEqual(variant["total"], variant["initial"] + variant["added"])
            self.assertIn(str(variant["person"]), variant["question"])
            self.assertIn(str(variant["item"]), variant["question"])
            self.assertIn(str(variant["container_singular"]), variant["question"])

        variants = [*first, *tennis, *percentage]
        records = generate_logic_chain_of_thought.random_records(101, 12)
        self.assertEqual(len(records), 132)
        offset = 0
        for variant in variants:
            call_count = len(variant["expressions"])
            episode = records[offset:offset + call_count + 1]
            offset += call_count + 1
            final = episode[-1]
            self.assertEqual(
                [record["output_type"] for record in episode],
                ["code"] * call_count + ["prose"],
            )
            self.assertEqual(episode[0]["context"], [])
            for record in episode:
                self.assertEqual(record["question"], variant["question"])
            if variant["family"] == "percentage":
                self.assertIn(variant["increase_amount"], variant["answer"])
                self.assertIn(variant["increased_price"], variant["answer"])
                self.assertIn(variant["discount_amount"], variant["answer"])
                self.assertIn(variant["final_price"], variant["answer"])
            for call_index, (expression, result) in enumerate(
                zip(variant["expressions"], variant["results"], strict=True),
            ):
                call_record = episode[call_index]
                reply_record = episode[call_index + 1]
                self.assertEqual(len(call_record["context"]), call_index)
                call = parse_tool_call(str(call_record["answer"]))
                self.assertEqual(call.name, "calculate")
                self.assertEqual(call.arguments, {"expression": expression})
                executed = run_workspace_tool(call.name, call.arguments, ROOT)
                self.assertEqual(executed.return_code, 0)
                self.assertEqual(
                    generate_logic_chain_of_thought._number_text(result),
                    executed.stdout.strip(),
                )
                self.assertEqual(
                    reply_record["context"][-1],
                    {"type": "tool_reply", "text": executed.envelope()},
                )
                self.assertEqual(
                    parse_tool_reply(reply_record["context"][-1]["text"]), executed,
                )
            self.assertEqual(len(final["context"]), call_count)
            self.assertEqual(final["answer"], variant["answer"])

        groups = _generated_example_groups(
            EpochGenerator("logic_chain_of_thought", 0, "general", 12), 1, 42,
        )
        self.assertEqual(len(groups), 132)
        self.assertTrue(all(
            group[0].source.startswith("generated:logic_chain_of_thought:1:")
            for group in groups
        ))
        for group in groups:
            for example in group:
                example.graphs(BYTE_TOKENIZER)

    def test_logic_expert_configs_add_chain_of_thought_each_epoch(self) -> None:
        expected = {
            "name": "logic_chain_of_thought",
            "priority": 0,
            "grammar": "general",
            "variants": 12,
        }
        for path in (
            ROOT / "configs" / "train-focused-logic.json",
            ROOT / "configs" / "focused-learning.example.json",
        ):
            config = json.loads(path.read_text(encoding="utf-8"))
            if "topics" in config:
                topic = next(
                    item for item in config["topics"] if item["name"] == "logic"
                )
                generators = topic["epoch_generators"]
            else:
                generators = config["epoch_generators"]
            self.assertIn(expected, generators)


if __name__ == "__main__":
    unittest.main()
