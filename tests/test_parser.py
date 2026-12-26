import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gllm import GrammarParser, ParseError
from gllm.completion_syntax import syntax_trees, unfinished_syntax_trees
from gllm.english_syntax import _patch_text, english_spans, english_syntax
from gllm.text_answer_graph import _validate_answer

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
            with self.subTest(line=line_number, field="answer"):
                _validate_answer(
                    record["question"], record["answer"],
                    code_hint="code" if record["output_type"] == "code" else None,
                )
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

    def test_umlaut_city_names_normalize_to_english_forms(self) -> None:
        for source, target in (
            ("Nürnberg", "nuremberg"), ("Nurnberg", "nuremberg"),
            ("München", "munich"), ("Munchen", "munich"),
        ):
            with self.subTest(source=source):
                sentence = f"{source} is a city in Germany."
                self.assertIn(target, _patch_text(sentence))
                self.assertTrue(english_syntax(sentence))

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

    def test_gsm8k_validation_texts_parse(self) -> None:
        # Verbatim question, answer, and context texts from math_gsm8k.jsonl and
        # prose_explanations_validation.jsonl that previously failed to parse.
        for text in (
        'Stefan goes to a restaurant to eat dinner with his family. They order an appetizer that costs $10 and 4 entrees that are $20 each. If they tip 20% of the total for the waiter, what is the total amount of money that they spend at the restaurant?',
        "Out of 804 senior high school students, 75% passed their exams and so got their degree. The rest failed. How many didn't pass their exams?",
        'A pack of pretzels costs $4, while a pack of chips is 75% more expensive. Maciek went and bought two packets of chips and two packets of pretzels. How much did he pay for his purchases?',
        'Tom opens an amusement park. It cost $100,000 to open initially. It also cost 1% of that to run per day. He sells 150 tickets per day for $10 each. How long will it take to make back his money?',
        'Mr. and Mrs. McPherson have to renew their rent by the end of the year. They agreed that Mrs. McPherson would raise 30% of the money. If their rent is $1200 per year, how much does Mr. McPherson need to raise to complete the rent?',
        'Bronson decides to collect Oak Leaves from around his Neighborhood. He collects 12 on Thursday and 13 on Friday. 20% are Brown and 20% are Green. The rest are yellow. How many yellow leaves does he collect?',
        'Darla needs to pay $4/watt of electricity for 300 watts of electricity, and a $150 late fee. How much does she pay in total?',
        'Brady will make $450 more in a year than Dwayne. If Dwayne makes $1,500 in a year, how much will Brady and Dwayne make combined in a year?',
        'Ivan had $10 and spent 1/5 of it on cupcakes. He then spent some money on a milkshake and had only $3 left. How much is the milkshake?',
        "John decides to buy a month's supply of dog treats. He gives his dog 2 treats a day and they cost $.1 each. How much does he spend on the treats if the month is 30 days long?",
        'One necklace is worth $34. Bob decided to buy one for his wife. But, he also bought a book, which is $5 more expensive than the necklace. Before he went shopping, Bob set a limit and decided not to spend more than $70. How many dollars over the "limit" did Bob spend?',
        'Tom plays an online trading card game. His deck has 19 rare cards, 11 uncommon, and 30 commons. The rare cards cost $1, the uncommon are $.50, and the commons are $.25 each. How much did his deck cost?',
        'A convenience store sells 180 gallons of soda a week. They buy syrup boxes that can make 30 gallons of soda, and each box costs $40. How much do they pay for syrup a week?',
        'An aqua park charges $12 admission and $6 for a tour. A group of 10 people goes to the aquarium and takes the tour. A group of 5 people only goes to the aquarium. How much does the aqua park earn?',
        'A housewife goes to the market. She spent 2/3 of her $150. How much does she have left?',
        'Ice cream costs $2.00 and toppings cost $0.50 per topping. How much does a sundae with 10 toppings cost?',
        'There have been 15 Where Is Waldo books published. Each book has 30 puzzles to find Waldo. The average person takes 3 minutes to find Waldo in a puzzle. How long would it take to find every Waldo?',
        'Aunt May milks her cows twice each day. This morning she got 365 gallons of milk. This evening she got 380 gallons. She sold 612 gallons to the local ice cream factory. She had 15 gallons left over from yesterday. How many gallons of milk does she have left?',
        'Bob is tilling a plot of his garden. The plot is 110 feet wide by 120 feet long. His tiller digs a swath two feet wide, and he can till 1 foot of ground in about 2 seconds. How long will it take him to till this plot of land, in minutes?',
        'A store owner repacked his oils into 200 mL bottles. He was able to make 20 bottles. How many liters of oil did the store owner have?',
        '36 liters of diesel fuel is worth €18. The tank of this pickup truck can hold 64 liters. How much does a full tank of diesel fuel cost?',
        'Nine members of the crafts club are making 2 necklaces each. It takes 50 beads to make each necklace. How many beads will they need in all?',
        'Beth had 150 students in her 10th-grade class. The following year 30 more students join. In her final year, 15 students left. How many students did Beth have in her class at the end of her final year?',
        'Chad sandwiches 2 crackers with a scoop of peanut butter. He has 5 of these crackers a night before bed. A box of crackers has 4 sleeves with each sleeve holding 28 crackers. How many nights will 5 boxes of crackers last him?',
        'There were sweets on the table. Jack came and took half of all the candies and 4 more candies. Then Paul came and took the remaining 7 sweets. How many sweets were on the table at first?',
        'Alison bought some storage tubs for her garage. She bought 3 large ones and 6 small ones, for $48 total. If the large tubs cost $6, how much do the small ones cost?',
        'John builds a model rocket that can travel 500 ft in the air.  He builds a second rocket that can travel twice as high.  What is the combined height of the two rockets?',
        'Annabelle collected a weekly allowance of $30. She spent a third of it buying junk food, then spent another $8 on sweets. Out of guilt she decides to save the rest. How much did she save?',
        'John has taken 10 pictures every day for the past 3 years.  He saves them in raw format so each memory card can store 50 images.  Each memory card costs $60.  How much does he spend on memory cards?',
        'A pelican caught 13 fish and a kingfisher caught 7 more fish than the pelican. If a fisherman caught 3 times the total amount of fish the pelican and kingfisher caught, how many more fish did the fisherman catch than the pelican?',
        'In a triangle with angles A, B, and C, A is 60 degrees, and B is two times as big as C. Calculate the angle of B.',
        "Stacy went to a store to buy some pairs of shorts. Each pair normally cost $10, but there's a discount of 10% on the total cost for people who purchase 3 or more pairs at once. How much can she save by buying 3 pairs at once as opposed to purchasing them individually at different times?",
        'Jed’s family wants to buy 6 different board games. Each board game costs $15 and Jed paid using a $100 bill. If the cashier gave Jed only $5 bills for his change, how many bills did Jed receive?',
        'Eduardo is a teacher. He taught 3 classes last week while his colleague Frankie taught double what Eduardo teaches. How many classes did Eduardo and Frankie teach in total?',
        'Mary brought 50 stickers to class. She gave 4 stickers to each of her 5 friends. She gave everyone else in class two stickers each. If she has 8 stickers left over, how many students are in the class, including Mary?',
        'Betsy won 5 games of Monopoly.  Helen won twice as many as Betsy and Susan won three times as many as Betsy.  Between them, how many games have they won?',
        'Three years ago, Rosie purchased an art piece for $4000. The same art piece will be three times as much in another three years. How much money will the art piece have increased by?',
        "Milo's parents tell him that he can win cash rewards for good grades. He will get $5 times the average grade he gets. He gets three 2s, four 3s, a 4, and a 5. How much cash does he get?",
        'Zane purchases 2 polo shirts from the 40% off rack at the men’s store.  The polo shirts are $50 each at the regular price.  How much did he pay for the shirts?',
        'Roy spends 2 hours on sports activities in school every day. He goes to school 5 days a week. If he missed 2 days within a week, how many hours did he spend on sports in school that week?',
        'Don throws 3 darts.  One is a bullseye worth 50 points.  One completely missed the target, so received no points. The third was worth half the points of the bullseye.  What is the final score from these 3 throws?',
        'Michael buys his suit for $430 and shoes for $190. So, if he gets a $100 discount, what was the amount that he paid to the seller?',
        'Running for 2 hours, Jonah burnt 30 calories every hour. How many more calories would he have lost if he would have run for five hours?',
        'Each month, Diego deposits his $5,000 paycheck into a bank account, which he then uses for all of his expenses, which amount to $4,600 per month. How much, in dollars, does Diego save over the course of a year?',
        'Johnny buys 15 packs of colored pencils for his class. Each pack has a red, yellow, and green pencil inside. When he gets home he notices that 3 of the packs have two extra red pencils inside. How many red colored pencils did Johnny buy?',
        "On Monday Elisa paints 30 square feet of her house's walls. On Tuesday she paints twice that amount. On Wednesday she finishes up by painting half as many square feet as she painted on Monday. How many square feet total does Elisa paint in her house?",
        "Lauren's social media channel makes $0.50 for every commercial that's viewed and $1.00 for every person who subscribes.  On Tuesday, 100 people watched commercials before viewing her content and 27 people subscribed.  How much money did she make?",
        "Jason waits on a customer whose check comes to $15.00. Jason's state applies a 20% tax to restaurant sales. If the customer gives Jason a $20 bill and tells him to keep the change, how much is Jason's tip?",
        'An opera house has 150 rows; each row has ten seats. The ticket costs $10 per show. How much did the opera house earn from one of the shows if 20% of the seats were not taken?',
        'Seven parrots and some crows are perched on a tree branch. There was a noise and the same number of parrots and crows flew away. If only 2 parrots and 1 crow are left on the tree branch now, how many birds were perched on the branch to begin with?',
        'Amara had 100 pieces of clothing but started donating her clothes to others. She donated 5 to one orphanage home and triple that to another orphanage home. If she decides to throw away 15 of her old clothes, how many pieces of clothing does she have remaining?',
        'Janice has been working part-time at a convenience store 5 days a week. She can earn $30 per day and can earn $15 more when she works a 2 hour overtime shift. If she works three overtime shifts this week, how much will she earn this week?',
        'Vicente bought 5 kilograms of rice and 3 pounds of meat. Each kilogram of rice is $2 and a pound of meat is $5. How much did Vicente spend in total?',
        'A boy squirrel gathers 6 walnuts and carries them to his burrow in the tree, adding to the 12 already there, and dropping 1 on the way. The girl squirrel brings 5 more walnuts to their burrow and eats 2.  How many walnuts are left?',
        'How does a harpist play the strings and what can a pedal harp do?',
        'What material is the saxophone made from and what kind of music is it known for?',
        'How were stained glass windows assembled and why were they used in medieval cathedrals?',
        'Fountains began as practical sources of drinking water. Roman aqueducts fed public fountains throughout the city. Baroque architects later staged fountains with sculptures. The Trevi Fountain in Rome draws millions of coins a year in wishes.',
        'How is a darts board arranged and how do players keep score?',
    ):
            with self.subTest(text=text):
                self.assertTrue(english_syntax(text))

    def test_training_corpus_texts_parse(self) -> None:
        # Verbatim question, answer, and context texts from context_recall.jsonl,
        # prose_reading_1.jsonl, prose_reading_2.jsonl, and
        # coding_python_arithmetic.jsonl that previously failed to parse.
        for text in (
        'Rain is expected near the coast this afternoon.',
        'A bright lamp illuminates the reading corner.',
        'The baker prepared 18 loaves before sunrise.',
        'Assume that X is A.',
        'A',
        'The weather forecast mentions light snow.',
        'The gardener trimmed the rose bushes.',
        'Antibiotics are medicines that kill bacteria or stop them from multiplying. They are useless against viruses, which are not bacteria. Overuse of antibiotics can let bacteria evolve resistance, making infections harder to treat. For this reason, doctors prescribe antibiotics only when a bacterial infection is likely.',
        'Whales are marine mammals, not fish, and they breathe air with lungs. Blue whales are the largest animals ever known to have lived on Earth. Instead of teeth, baleen whales such as blue whales filter tiny krill from the water through plates of baleen. Whales give birth to live young and nurse them with milk.',
        'Frogs are amphibians that live both in water and on land. They hatch from eggs as tadpoles, which breathe through gills and swim with tails. Over weeks or months, tadpoles undergo metamorphosis, growing legs and lungs and losing their tails. Adult frogs breathe partly through their skin as well as their lungs.',
        'What does water vapor condense into?',
        'Acids and bases are two classes of chemicals with opposite properties. Acids taste sour, and common examples include vinegar and lemon juice. Bases feel slippery and are found in substances such as soap and baking soda. Mixing an acid with a base can neutralize both, producing a salt and water.',
        'What must the electrical attraction overcome for lightning to strike?',
        'Name three countries that the Alps stretch across.',
        'The Caspian Sea is the largest enclosed inland body of water on Earth, sitting between Europe and Asia. Although it is called a sea, it is technically a huge salty lake. Five countries border it: Russia, Kazakhstan, Turkmenistan, Iran, and Azerbaijan. Its waters have long supported fishing and, more recently, oil and gas production.',
        'In which country did Gutenberg develop his printing press?',
        'Which government built the Berlin Wall, and when?',
        'Holi is a Hindu festival that welcomes spring, celebrated across India and Nepal. Its most famous tradition involves people throwing colored powder and water at one another. The night before, bonfires are lit to symbolize the burning away of evil. The joyful celebration temporarily dissolves social boundaries, as everyone joins in together in the streets.',
        'When and where were the modern Olympic Games first held?',
        'What other items besides produce might vendors sell?',
        'Write a Python function difference_and_print(a, b, c) to subtract b and then c from a, then print the result.',
        'Write a Python function difference_and_log(a, b) to subtract b from a, then log the result as a warning with the standard logging module.',
        'Write a Python function difference_and_append(a, b, c) to subtract b and then c from a, then append the result to the existing global list results.',
        'Write a Python function difference_and_remove(a, b) to subtract b from a, then remove the first occurrence of the result from the existing global list results if it is present.',
    ):
            with self.subTest(text=text):
                self.assertTrue(english_syntax(text))

    def test_prose_reading_3_teaches_scored_facts_with_independent_questions(self) -> None:
        path = ROOT / "curriculum_qa" / "prose_reading_3.jsonl"
        scoring_path = ROOT / "curriculum_qa" / "world_history.jsonl"
        scoring_questions = {
            json.loads(line)["question"].strip().lower()
            for line in scoring_path.read_text(encoding="utf-8").splitlines()
        }
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            record = json.loads(line)
            with self.subTest(line=line_number, field="question"):
                question = record["question"].strip().lower()
                self.assertNotIn(question, scoring_questions)
                self.assertTrue(english_syntax(record["question"]))
            with self.subTest(line=line_number, field="answer"):
                _validate_answer(record["question"], record["answer"])
            for index, entry in enumerate(record["context"]):
                if entry["type"] == "text":
                    with self.subTest(line=line_number, field=f"context[{index}].text"):
                        self.assertTrue(english_syntax(entry["text"]))

    def test_city_stories_teach_city_country_facts_with_independent_questions(self) -> None:
        path = ROOT / "curriculum_qa" / "city_stories.jsonl"
        scoring_path = ROOT / "curriculum_qa" / "world_history.jsonl"
        scoring_questions = {
            json.loads(line)["question"].strip().lower()
            for line in scoring_path.read_text(encoding="utf-8").splitlines()
        }
        text = path.read_text(encoding="utf-8")
        content = text.lower()
        for line_number, line in enumerate(text.splitlines(), 1):
            record = json.loads(line)
            with self.subTest(line=line_number, field="question"):
                question = record["question"].strip().lower()
                self.assertNotIn(question, scoring_questions)
                self.assertTrue(english_syntax(record["question"]))
            with self.subTest(line=line_number, field="answer"):
                _validate_answer(record["question"], record["answer"])
            for index, entry in enumerate(record["context"]):
                if entry["type"] == "text":
                    with self.subTest(line=line_number, field=f"context[{index}].text"):
                        self.assertTrue(english_syntax(entry["text"]))
        # Every canonical city and country name appears in the training data.
        for name in (
            "berlin", "prague", "amsterdam", "hamburg", "bremen", "hannover",
            "bielefeld", "utrecht", "grootebroek", "enkhuizen", "hoorn",
            "maastricht", "aachen", "dusseldorf", "koln", "rheine", "soest",
            "nuremberg", "munich", "germany", "netherlands", "belgium",
            "luxembourg", "france", "spain", "portugal", "italy", "czechia",
            "ukraine", "romania", "bulgaria", "russia", "china", "india",
            "pakistan", "iran", "iraq", "lebanon", "oman", "algeria",
            "morocco", "indonesia", "egypt", "australia", "new zealand",
            "brazil",
        ):
            with self.subTest(name=name):
                self.assertTrue(re.search(
                    r"(?<![a-z])" + re.escape(name) + r"(?![a-z])", content,
                ), name)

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

    def test_logic_conditional_and_quantifier_answers_validate(self) -> None:
        for name in (
            "logic_conditionals", "logic_quantifiers", "logic_practice",
            "logic_boolean_multihop_train", "logic_boolean_multihop_validation",
        ):
            path = ROOT / "curriculum_qa" / f"{name}.jsonl"
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                record = json.loads(line)
                with self.subTest(dataset=name, line=line_number):
                    _validate_answer(record["question"], record["answer"])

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
