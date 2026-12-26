"""Tests for the cross-sentence prose graph and strict English parsing."""

import json
import unittest
from pathlib import Path

from gllm import ParseError
from gllm.english_syntax import english_spans, english_syntax
from gllm.prose_graph import PROSE_RELATIONS, prose_graph
from train import BYTE_TOKENIZER, _qa_jsonl_record, _text_answer_graph

ROOT = Path(__file__).resolve().parents[1]
import pytest

pytestmark = pytest.mark.smoke


def _prose_record(question: str, answer: str = "Mary.", epoch: int = -1) -> str:
    return _qa_jsonl_record(
        [
            {"type": "text", "text": "Mary is a student. She reads a book in the garden."},
        ],
        question,
        answer,
        epoch,
    )


class ProseGraphTests(unittest.TestCase):
    def test_coreference_edges_point_from_antecedent_to_pronoun(self) -> None:
        labels, edges, _root = prose_graph(
            ["Mary is a student. She reads a book."], "Who is Mary?", BYTE_TOKENIZER,
        )
        corefs = [(s, t) for name, s, t, _w in edges if name == "prose_coreference"]
        self.assertTrue(corefs)
        for source, target in corefs:
            self.assertLess(source, target)
            self.assertEqual(labels[target], "prose:pronoun")

    def test_repeated_names_keep_each_sentence_occurrence(self) -> None:
        labels, edges, _root = prose_graph(
            ["Mary met John.", "Mary reads a book."], "Who is Mary?", BYTE_TOKENIZER,
        )
        bridges = [(s, t) for name, s, t, _w in edges if name == "prose_bridge"]
        self.assertEqual(len(bridges), 2)
        self.assertTrue(all(labels[source] == "prose:mention" for source, _ in bridges))

    def test_context_words_have_a_forward_path_to_the_query(self) -> None:
        labels, edges, root = prose_graph(
            ["The Amazon River empties into the Atlantic Ocean."],
            "Where does the Amazon River empty?", BYTE_TOKENIZER,
        )
        incoming: dict[int, list[int]] = {}
        for _name, source, target, _weight in edges:
            incoming.setdefault(target, []).append(source)
        reachable = {root}
        pending = [root]
        while pending:
            for source in incoming.get(pending.pop(), ()):
                if source not in reachable:
                    reachable.add(source)
                    pending.append(source)
        atlantic_tokens = {
            f"answer_token:{BYTE_TOKENIZER.token_label(token)}"
            for token in BYTE_TOKENIZER.encode("Atlantic")
        }
        self.assertTrue(atlantic_tokens & {labels[index] for index in reachable})

    def test_bridge_edges_connect_context_mentions_to_question_terms(self) -> None:
        labels, edges, root = prose_graph(
            ["Mary is a student."], "Who is Mary?", BYTE_TOKENIZER,
        )
        bridges = [(s, t) for name, s, t, _w in edges if name == "prose_bridge"]
        self.assertTrue(bridges)
        for source, target in bridges:
            self.assertEqual(labels[source], "prose:mention")
            self.assertEqual(labels[target], "prose:mention")
        queries = [(s, t) for name, s, t, _w in edges if name == "prose_query"]
        self.assertTrue(queries)
        for _source, target in queries:
            self.assertEqual(labels[target], "prose:query")
        self.assertEqual(labels[root], "prose:query")

    def test_returns_none_without_a_shared_entity(self) -> None:
        self.assertIsNone(prose_graph(
            ["Mary is a student."], "What color is the sky?", BYTE_TOKENIZER,
        ))

    def test_returns_none_for_tool_and_code_questions(self) -> None:
        self.assertIsNone(prose_graph(
            ["Mary is a student."], "Complete the code to print <tool> output.", BYTE_TOKENIZER,
        ))

    def test_every_prose_edge_is_forward(self) -> None:
        labels, edges, _root = prose_graph(
            ["John went home. He was tired. Mary saw him there."],
            "Who was tired?", BYTE_TOKENIZER,
        )
        self.assertTrue(labels)
        for name, source, target, _weight in edges:
            self.assertIn(name, PROSE_RELATIONS)
            self.assertLess(source, target)


class ProseGraphWiringTests(unittest.TestCase):
    def test_text_answer_graph_splices_the_prose_graph_in(self) -> None:
        graph = _text_answer_graph("prose", _prose_record("Who is Mary?"))
        prose_indices = [
            index for index, label in enumerate(graph.labels) if label.startswith("prose:")
        ]
        self.assertTrue(prose_indices)
        for name, source, target, _weight in graph.edges:
            if name in PROSE_RELATIONS:
                self.assertLess(source, target)

    def test_successful_tool_reply_is_grounded_as_prose(self) -> None:
        record = _qa_jsonl_record(
            [{
                "type": "tool_reply",
                "text": (
                    "<reply><stdout>Title: Tungsten\nExtract: Tungsten has symbol W and "
                    "atomic number 74.</stdout><stderr></stderr><code>0</code></reply>"
                ),
            }],
            "What is the symbol for tungsten?",
            "W.",
        )
        graph = _text_answer_graph("prose", record)
        self.assertIn("prose:query", graph.labels)
        self.assertTrue(any(name == "prose_bridge" for name, *_ in graph.edges))

    def test_failed_tool_reply_is_not_grounded_as_prose(self) -> None:
        record = _qa_jsonl_record(
            [{
                "type": "tool_reply",
                "text": (
                    "<reply><stdout></stdout><stderr>Wikipedia has no result for xyz.</stderr>"
                    "<code>1</code></reply>"
                ),
            }],
            "What is xyz?",
            "Please clarify xyz.",
        )
        graph = _text_answer_graph("prose", record)
        self.assertNotIn("prose:query", graph.labels)

    def test_degraded_answer_text_still_carries_syntax_relations(self) -> None:
        # An answer fragment the grammar cannot fully parse must not lose the
        # question syntax edge: the degraded-span fallback keeps parseable
        # fragments as subtrees.
        record = _qa_jsonl_record(
            [{"type": "text", "text": "Mary is a student."}],
            "Who is Mary?",
            "Mary, who is a student of logic and also the garden keeper",
        )
        graph = _text_answer_graph("prose", record)
        answer_edges = [e for e in graph.edges if e[0] == "answer_syntax"]
        self.assertTrue(answer_edges)

    def test_unfinished_generated_answer_relations_reach_later_predictions(self) -> None:
        fragment = "This means that the"
        graph = _text_answer_graph(
            "prose",
            _qa_jsonl_record([], "Explain this.", "", output_type="prose"),
            complete_answer=False,
            answer_tokens=BYTE_TOKENIZER.encode(fragment),
            include_answer_end=False,
        )
        relation_nodes = {
            index for index, label in enumerate(graph.labels)
            if label.startswith("grammar_relation:")
        }
        syntax_roots = {
            source for name, source, _target, _weight in graph.edges
            if name == "answer_syntax"
        }
        self.assertTrue(relation_nodes)
        self.assertTrue(syntax_roots)
        relation_parents = {
            target for name, source, target, _weight in graph.edges
            if name == "grammar_relation" and source in relation_nodes
        }
        self.assertTrue(relation_parents)
        syntax_parents = {
            target for name, source, target, _weight in graph.edges
            if name == "syntax_parent" and source in relation_parents
        }
        self.assertTrue(relation_parents & syntax_roots or syntax_parents)

    def test_physics_records_do_not_receive_a_prose_graph(self) -> None:
        path = ROOT / "curriculum_qa" / "physics_narrative_validation.jsonl"
        with open(path, encoding="utf-8") as handle:
            record = json.loads(handle.readline())
        graph = _text_answer_graph(
            "physics", json.dumps(record), required_grammar="physics",
        )
        self.assertFalse(any(label.startswith("prose:") for label in graph.labels))


class StrictEnglishSpanTests(unittest.TestCase):
    def test_unparseable_sentence_is_rejected_without_degraded_fragments(self) -> None:
        with self.assertRaisesRegex(ParseError, "English prose does not match"):
            english_syntax("Mary reads a book, the of and.")

    def test_unparseable_single_clause_is_rejected(self) -> None:
        with self.assertRaisesRegex(ParseError, "English prose does not match"):
            english_syntax("the of and.")

    def test_clock_abbreviations_are_patched_before_parsing(self) -> None:
        # The periods inside "3 p.m." must not act as sentence boundaries:
        # the patcher rewrites them to PM/AM so the sentence stays whole and
        # parses with its time phrase intact.
        spans = english_spans("The talk starts at 3 p.m. today.")
        self.assertEqual(len(spans), 1)
        trees = english_syntax("The talk starts at 3 p.m. today.")
        self.assertEqual(len(trees), 1)

    def test_dr_abbreviation_fragments_parse(self) -> None:
        # The "Dr." split leaves "Who at 3 PM She smiled." as one span, which
        # parses whole instead of dropping the clock-time fragment.
        trees = english_syntax("Mary met Dr. Who at 3 p.m. She smiled.")
        self.assertEqual(len(trees), 2)

    def test_prose_patcher_shortens_leading_indentation(self) -> None:
        self.assertEqual(
            english_spans("First sentence.\n    second sentence."),
            ("first sentence.", "\tsecond sentence."),
        )

    def test_typos_from_the_csv_are_patched_before_parsing(self) -> None:
        # "teh" would be an unknown word with no grammar relations; patched to
        # "the" from grammars/typo_fixes.csv the sentence parses normally.
        self.assertEqual(english_spans("teh student reads taht book."), (
            "the student reads that book.",
        ))
        self.assertEqual(
            [tree.data for tree in english_syntax("Teh student reads taht book untill tommorow.")],
            ["sentence"],
        )

    def test_contractions_and_informal_synonyms_are_normalized_from_csv(self) -> None:
        self.assertEqual(
            english_spans("Yeah, I'm ready and you're welcome."),
            ("yes, i am ready and you are welcome.",),
        )
        self.assertEqual(
            english_spans("No worries!"),
            ("there is no problem!",),
        )
        self.assertEqual(
            english_spans("The United States of America signed."),
            ("the usa signed.",),
        )

    def test_coding_questions_with_expressions_and_code_parse(self) -> None:
        examples = (
            "In Python, what does len([7, 1, 8]) return? Reply with just the value.",
            "In Python, what is the value of [14, 21, 28][0]? Reply with just the value.",
            "In Python, what is the value of [0x12, 0x6, 0x11][0x3]? Reply with just the value.",
            "In Python, what is the value of [0o3, 0o7][0o1]? Reply with just the value.",
            "In Python, what is the value of [0b10, 0b11][0b1]? Reply with just the value.",
            "In C++, what value does this function return? int sample_a() { int value = 3; value += 2; return value; } Reply with just the value.",
            "Which Python keyword iterates over the items of a sequence? Reply with the quoted keyword.",
        )
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual(
                    [tree.data for tree in english_syntax(example)],
                    ["sentence", "sentence"],
                )

    def test_dynamic_programming_questions_parse(self) -> None:
        examples = (
            "Write a recursive Python function fibonacci_recursive(n) that returns the nth Fibonacci number, with fibonacci_recursive(0) equal to 0 and fibonacci_recursive(1) equal to 1.",
            "Write an iterative Python function fibonacci_iterative(n) that returns the nth Fibonacci number using constant extra space.",
            "Write a Python function min_cost_climbing_stairs(cost) that returns the minimum cost to move beyond the final stair when each move climbs one or two stairs.",
        )
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual(
                    [tree.data for tree in english_syntax(example)],
                    ["sentence"],
                )

    def test_generated_instruction_questions_keep_grammar_relations(self) -> None:
        examples = (
            "Rename the Python class Ocean to Harbor and rename its uses, leaving class Reef and its uses unchanged.",
            "Change the global C++ raw pointer active_item to a shared pointer.",
            "Given the JSON string '[4,-2,8]', write Python code that deserializes it and prints the contained list data.",
            "Answer the following question by reasoning step-by-step: the store had 40 apples and they used 12 for lunch and bought 6 more, how many apples do they have?",
            "A cart with mass 13 kilograms has acceleration 5 meters per second squared.",
            "Compare 'first.bin' with 'second.bin' 1 byte at a time.",
            "Read the fraction lesson so its worked examples can be explained.",
        )
        for question in examples:
            with self.subTest(question=question):
                trees = english_syntax(question)
                self.assertTrue(any(
                    getattr(node.meta, "relations", ())
                    for tree in trees for node in tree.iter_subtrees()
                ))
                graph = _text_answer_graph(
                    "generated-question",
                    _qa_jsonl_record([], question, ""),
                    complete_answer=False,
                )
                self.assertTrue(any(
                    name == "question_syntax" and graph.labels[source].startswith("syntax:")
                    for name, source, _target, _weight in graph.edges
                ))

    def test_cpp_language_name_is_normalized_for_prose(self) -> None:
        self.assertEqual(
            english_spans("Create a C++ class that contains a list of strings."),
            ("create a cpp class that contains a list of strings.",),
        )
        self.assertEqual(
            [tree.data for tree in english_syntax(
                "Create a C++ class that contains a list of strings."
            )],
            ["sentence"],
        )

    def test_em_dashes_are_normalized_to_commas(self) -> None:
        text = (
            "The estimate still needs defined expense categories—especially housing—"
            "and a historical source reporting prices in Dutch guilders."
        )
        self.assertEqual(english_spans(text), (
            ("the estimate still needs defined expense categories, especially housing, "
            "and a historical source reporting prices in dutch guilders."),
        ))
        self.assertEqual([tree.data for tree in english_syntax(text)], ["sentence"])

    def test_calendar_months_share_the_noun_category(self) -> None:
        months = (
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        )
        for month in months:
            with self.subTest(month=month):
                self.assertEqual(
                    [tree.data for tree in english_syntax(f"{month}.")],
                    ["sentence"],
                )

    def test_verified_names_are_distinct_from_unknown_nouns(self) -> None:
        known = english_syntax("Berlin.")[0]
        known_place = english_syntax("Theresienwiese.")[0]
        unknown = english_syntax("Quorvax.")[0]
        self.assertTrue(list(known.find_data("known_noun")))
        self.assertTrue(list(known_place.find_data("known_noun")))
        self.assertFalse(list(known.find_data("unknown_noun")))
        self.assertFalse(list(known_place.find_data("unknown_noun")))
        self.assertTrue(list(unknown.find_data("unknown_noun")))
        self.assertFalse(list(unknown.find_data("known_noun")))

    def test_dual_use_words_have_a_shared_lexical_category(self) -> None:
        noun_use = english_syntax("An adult.")[0]
        modifier_use = english_syntax("An adult person.")[0]
        for tree in (noun_use, modifier_use):
            self.assertTrue(list(tree.find_data("adjective_or_noun")))
            unknown_words = {
                str(node.children[0]) for node in tree.find_data("unknown_noun")
            }
            self.assertNotIn("adult", unknown_words)

    def test_verified_common_and_place_names_are_known_nouns(self) -> None:
        words = (
            "aurora", "arc", "bee", "bible", "body", "brain", "cable",
            "canal", "carnival", "cell", "chest", "city", "cloud", "country",
            "coin", "everest", "fish", "fist", "moon", "mouth", "nest", "nile",
            "octopus", "sahara", "un", "vaccine", "weather",
        )
        for word in words:
            with self.subTest(word=word):
                tree = english_syntax(f"The {word}.")[0]
                self.assertTrue(list(tree.find_data("known_noun")))
                self.assertFalse(list(tree.find_data("unknown_noun")))

    def test_geographic_names_have_specific_noun_categories(self) -> None:
        cases = (
            ("Amsterdam.", "city_name"),
            ("Seatle.", "city_name"),
            ("Nile.", "river_name"),
            ("USA.", "country_name"),
            ("Chechia.", "country_name"),
        )
        for text, category in cases:
            with self.subTest(text=text):
                tree = english_syntax(text)[0]
                self.assertTrue(list(tree.find_data(category)))
                self.assertFalse(list(tree.find_data("unknown_noun")))

    def test_person_names_have_a_specific_noun_category(self) -> None:
        names = (
            "Mary", "James",       # existing and English
            "Jürgen", "Hannah",   # German, including normalization
            "Daan", "Femke",      # Dutch
            "Björn", "Astrid",    # Swedish, including normalization
        )
        for name in names:
            with self.subTest(name=name):
                tree = english_syntax(f"{name}.")[0]
                self.assertTrue(list(tree.find_data("person_name")))
                self.assertFalse(list(tree.find_data("unknown_noun")))

    def test_bridge_answer_preposition_fragments_parse(self) -> None:
        trees = english_syntax("With any part of the body except the hands and arms.")
        self.assertEqual([tree.data for tree in trees], ["sentence"])

    def test_bridge_relational_constructions_parse(self) -> None:
        examples = (
            "The four most prestigious tournaments are called the Grand Slam events.",
            "Some of them.",
            "By pushing and pulling the bellows.",
            "Saxophones come in several sizes, from soprano to bass.",
            "It melts at a lower temperature.",
            "When wind lifts its tilted surface.",
            "In the leaves, inside chloroplasts.",
            "Because it produces the glucose and oxygen that sustain most life on earth.",
            "Because chlorophyll breaks down.",
            "In autumn, as the daylight hours grow shorter.",
            "Taking up water when conditions are warm enough.",
            "It can take several days to mount a full response.",
            "Because memory cells left from the first encounter speed up the response.",
            "Because antibiotics act only on bacteria, and viruses are not bacteria.",
            "Bacteria can evolve resistance, making infections harder to treat.",
            "Only when a bacterial infection is likely.",
            "Tasks such as movement, vision, or language.",
            "What enters and leaves the cell.",
            "Individuals with traits suited to their environment survive and reproduce, passing those traits on.",
            "The queen, or queens.",
            "They gather food, care for the young, and defend the nest.",
        )
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual(
                    [tree.data for tree in english_syntax(example)],
                    ["sentence"],
                )

    def test_tool_reply_numeric_lists_parse(self) -> None:
        examples = (
            "The two files together total 65 lines, 270 words, and 3072 bytes.",
            "The last four lines of cli.log are the log entries for steps 10, 20, 30, and 40, with losses 2.10, 1.94, 1.81, and 1.70.",
        )
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual([tree.data for tree in english_syntax(example)], ["sentence"])

    def test_typo_patching_uses_canonical_lowercase(self) -> None:
        self.assertEqual(english_spans("Teh cat sat. TEH dog ran.")[0], "the cat sat.")
        self.assertEqual(english_spans("Teh cat sat. TEH dog ran.")[1], "the dog ran.")

    def test_correctly_spelled_words_are_canonicalized(self) -> None:
        self.assertEqual(english_spans("The cat sat until tomorrow."), ("the cat sat until tomorrow.",))

    def test_fully_unparseable_text_is_rejected(self) -> None:
        with self.assertRaisesRegex(ParseError, "English prose does not match"):
            english_syntax(". , ; !")


if __name__ == "__main__":
    unittest.main()
