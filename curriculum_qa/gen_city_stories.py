"""Generate city_stories.jsonl: per-country passages with independent questions.

The passages teach which cities belong to which country and which cities are
large or small, so the model can answer questions about the bigger and
smaller cities of each country. All names use canonical forms; variant
spellings normalize through grammars/prose_normalizations.csv and
grammars/typo_fixes.csv before parsing. Every sentence, question, and answer
is validated against the English grammar at generation time. No held-out
scoring question (world_history.jsonl) appears here verbatim.
"""
import json
from pathlib import Path

from gllm.english_syntax import english_syntax
from gllm.text_answer_graph import _validate_answer

# (country, display, continent, large, small, other, pair, largest)
# display is the in-sentence form ("the Netherlands"); pair is (larger, smaller).
# Size claims are limited to clear cases; mid-size cities appear as plain
# membership facts. Continent is None where a single continent would be wrong.
COUNTRIES = [
    ("Germany", "Germany", "Europe",
     ["Berlin", "Hamburg", "Munich", "Koln"],
     ["Soest", "Rheine"],
     ["Bremen", "Hannover", "Bielefeld", "Aachen", "Dusseldorf", "Nuremberg"],
     ("Hamburg", "Bremen"), "Berlin"),
    ("Netherlands", "the Netherlands", "Europe",
     ["Amsterdam"],
     ["Enkhuizen", "Hoorn", "Grootebroek"],
     ["Utrecht", "Maastricht"],
     ("Amsterdam", "Utrecht"), "Amsterdam"),
    ("Belgium", "Belgium", "Europe",
     ["Brussels", "Antwerp"],
     [],
     ["Ghent", "Bruges"],
     ("Brussels", "Ghent"), "Brussels"),
    ("Luxembourg", "Luxembourg", "Europe",
     ["Luxembourg"],
     ["Esch"],
     [],
     ("Luxembourg", "Esch"), "Luxembourg"),
    ("France", "France", "Europe",
     ["Paris"],
     [],
     ["Lyon", "Marseille"],
     ("Paris", "Lyon"), "Paris"),
    ("Spain", "Spain", "Europe",
     ["Madrid"],
     [],
     ["Barcelona", "Valencia"],
     ("Madrid", "Barcelona"), "Madrid"),
    ("Portugal", "Portugal", "Europe",
     ["Lisbon"],
     [],
     ["Porto"],
     ("Lisbon", "Porto"), "Lisbon"),
    ("Italy", "Italy", "Europe",
     ["Rome"],
     ["Siena"],
     ["Milan", "Naples"],
     ("Rome", "Milan"), "Rome"),
    ("Czechia", "Czechia", "Europe",
     ["Prague"],
     [],
     ["Brno", "Ostrava"],
     ("Prague", "Brno"), "Prague"),
    ("Ukraine", "Ukraine", "Europe",
     ["Kyiv"],
     [],
     ["Kharkiv", "Lviv"],
     ("Kyiv", "Kharkiv"), "Kyiv"),
    ("Romania", "Romania", "Europe",
     ["Bucharest"],
     [],
     ["Iasi", "Timisoara"],
     ("Bucharest", "Iasi"), "Bucharest"),
    ("Bulgaria", "Bulgaria", "Europe",
     ["Sofia"],
     [],
     ["Plovdiv", "Varna"],
     ("Sofia", "Plovdiv"), "Sofia"),
    ("Russia", "Russia", None,
     ["Moscow"],
     [],
     ["Novosibirsk", "Kazan"],
     ("Moscow", "Novosibirsk"), "Moscow"),
    ("China", "China", "Asia",
     ["Beijing", "Shanghai"],
     [],
     ["Guangzhou", "Shenzhen"],
     ("Shanghai", "Beijing"), "Shanghai"),
    ("India", "India", "Asia",
     ["Delhi", "Mumbai"],
     [],
     ["Kolkata", "Chennai", "Hyderabad"],
     None, None),
    ("Pakistan", "Pakistan", "Asia",
     ["Karachi", "Lahore"],
     [],
     ["Islamabad", "Quetta"],
     ("Karachi", "Lahore"), "Karachi"),
    ("Iran", "Iran", "Asia",
     ["Tehran"],
     [],
     ["Shiraz", "Isfahan", "Mashhad"],
     ("Tehran", "Shiraz"), "Tehran"),
    ("Iraq", "Iraq", "Asia",
     ["Baghdad"],
     [],
     ["Basra", "Mosul"],
     ("Baghdad", "Basra"), "Baghdad"),
    ("Lebanon", "Lebanon", "Asia",
     ["Beirut"],
     ["Sidon", "Tyre"],
     [],
     ("Beirut", "Sidon"), "Beirut"),
    ("Oman", "Oman", "Asia",
     ["Muscat"],
     ["Nizwa"],
     ["Salalah"],
     ("Muscat", "Nizwa"), "Muscat"),
    ("Algeria", "Algeria", "Africa",
     ["Algiers"],
     [],
     ["Oran", "Constantine"],
     ("Algiers", "Oran"), "Algiers"),
    ("Morocco", "Morocco", "Africa",
     ["Casablanca"],
     ["Chefchaouen"],
     ["Rabat", "Fez"],
     ("Casablanca", "Rabat"), "Casablanca"),
    ("Indonesia", "Indonesia", "Asia",
     ["Jakarta"],
     [],
     ["Surabaya", "Bandung", "Medan"],
     ("Jakarta", "Surabaya"), "Jakarta"),
    ("Egypt", "Egypt", "Africa",
     ["Cairo"],
     [],
     ["Alexandria", "Giza", "Luxor"],
     ("Cairo", "Alexandria"), "Cairo"),
    ("Australia", "Australia", "Oceania",
     ["Sydney", "Melbourne"],
     [],
     ["Canberra", "Perth", "Brisbane"],
     ("Sydney", "Canberra"), "Sydney"),
    ("New Zealand", "New Zealand", "Oceania",
     ["Auckland"],
     ["Taupo"],
     ["Wellington", "Christchurch", "Hamilton"],
     ("Auckland", "Wellington"), "Auckland"),
    ("Brazil", "Brazil", "South America",
     ["Sao Paulo"],
     [],
     ["Rio de Janeiro", "Brasilia", "Salvador"],
     ("Sao Paulo", "Rio de Janeiro"), "Sao Paulo"),
]


def passage_sentences(display, continent, large, small, other, pair, largest, country):
    sentences = []
    for city in large:
        sentences.append(f"{city} is a large city in {display}.")
    for city in small:
        sentences.append(f"{city} is a small city in {display}.")
    for city in other:
        sentences.append(f"{city} is a city in {display}.")
    if continent:
        sentences.append(f"{country} is a country in {continent}.")
    if pair:
        larger, smaller = pair
        sentences.append(f"{larger} is larger than {smaller}.")
    if largest:
        sentences.append(f"{largest} is the largest city in {display}.")
    return sentences


def questions_for(display, large, small, other, pair, largest):
    qas = []
    for city in large:
        qas.append((f"Name a large city in {display}.", f"{city}."))
    for city in small:
        qas.append((f"Name a small city in {display}.", f"{city}."))
    for city in other:
        qas.append((f"In which country is {city}?", f"In {display}."))
    if pair:
        larger, smaller = pair
        qas.append((f"Which city is larger, {larger} or {smaller}?", f"{larger}."))
        qas.append((f"Which city is bigger, {larger} or {smaller}?", f"{larger}."))
    if largest:
        qas.append((f"What is the largest city in {display}?", f"{largest}."))
    first = (other or small or large)[0]
    qas.append((f"Is {first} a city in {display}?", "Yes."))
    return qas


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    scoring_questions = {
        json.loads(line)["question"].strip().lower()
        for line in (root / "curriculum_qa" / "world_history.jsonl")
        .read_text(encoding="utf-8").splitlines()
    }

    records = []
    seen_qa = set()
    seen_passages = set()
    for country, display, continent, large, small, other, pair, largest in COUNTRIES:
        sentences = passage_sentences(
            display, continent, large, small, other, pair, largest, country,
        )
        passage = " ".join(sentences)
        assert passage not in seen_passages, "duplicate passage"
        seen_passages.add(passage)
        for sentence in sentences:
            english_syntax(sentence)
        english_syntax(passage)
        ctx = [{"type": "text", "text": passage}]
        for question, answer in questions_for(display, large, small, other, pair, largest):
            key = (question, answer)
            assert key not in seen_qa, "duplicate QA: " + question
            seen_qa.add(key)
            assert question.strip().lower() not in scoring_questions, question
            english_syntax(question)
            _validate_answer(question, answer)
            records.append({
                "context": ctx,
                "question": question,
                "answer": answer,
                "epoch": -1,
                "output_type": "prose",
            })

    path = Path(__file__).resolve().parent / "city_stories.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False)
            assert not line.endswith(" ")
            f.write(line + "\n")

    print("wrote", len(records), "records to", path)


if __name__ == "__main__":
    main()
