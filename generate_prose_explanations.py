"""Generate context-grounded explanatory answers with competing evidence.

Each passage describes two fictional places undertaking the same kind of
project for different reasons. Held-out passages use new combinations of
places and project variants rather than reusing the training passages.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_PASSAGES = 240
VALIDATION_PASSAGES = 40

PLACES = (
    "Alder", "Birch", "Cedar", "Dale", "Elm", "Fern", "Glen", "Haven",
    "Ivy", "Juniper", "Linden", "Maple", "Oak", "Pine", "River", "Willow",
)


@dataclass(frozen=True)
class Project:
    action: str
    past: str
    # Each variant records a purpose, method, and observed result.
    variants: tuple[tuple[str, str, str], ...]


PROJECTS = (
    Project("build a bridge", "built a bridge", (
        ("provide a safe crossing for farmers carrying goods to the market",
         "placed stone supports in the river and laid a wooden deck across them",
         "farmers could reach the market without waiting for the ferry"),
        ("shorten the journey for children who attended a school across the river",
         "used stone blocks for the supports and added a wide path for pedestrians",
         "children could walk to school without taking the long road around the river"),
        ("connect the two parts of the town after the old crossing was damaged",
         "removed the damaged wood and built a stronger crossing on new supports",
         "people could travel between the two parts of the town again"),
    )),
    Project("open a library", "opened a library", (
        ("give children access to books that their families could not afford",
         "collected donated books and arranged them on shelves in a public room",
         "children could borrow books and read them at home"),
        ("help adults learn new skills after the local factory closed",
         "bought books about practical work and provided tables where adults could study",
         "workers gained a quiet place to learn and prepare for new jobs"),
        ("preserve old documents that explained the history of the town",
         "placed the documents in protective boxes and created a public catalog",
         "visitors could find information about the town without damaging the original documents"),
    )),
    Project("restore a museum", "restored a museum", (
        ("protect the paintings from rain that was entering through the roof",
         "repaired the roof and moved the paintings into a dry room",
         "the paintings could be displayed without being exposed to rain"),
        ("make the building safe for visitors after cracks appeared in the walls",
         "repaired the damaged stairs and made the building safe for visitors",
         "visitors could return to the building and see the collection safely"),
        ("create more room for objects that had been kept in storage",
         "removed empty shelves and arranged new display cases in the main hall",
         "the public could see objects that had previously been hidden from view"),
    )),
    Project("build a lighthouse", "built a lighthouse", (
        ("guide fishing boats back to the harbor after the sun had set",
         "built a tall tower and installed a bright lamp at the top",
         "fishermen could find the harbor even when the coast was dark"),
        ("warn passing ships about the rocks near the entrance of the harbor",
         "placed a lamp on the rocky shore where sailors could see it",
         "ships could identify the dangerous area before approaching the shore"),
        ("help merchant ships locate the entrance during the long winter nights",
         "installed a large lamp and a glass cover that protected it from the wind",
         "merchant ships could identify the entrance from a distance"),
    )),
    Project("dig a canal", "dug a canal", (
        ("carry water to fields that received very little rain during the summer",
         "dug a narrow channel and connected it to the nearby river",
         "farmers could water their crops even during the dry season"),
        ("provide a route for boats carrying heavy goods between two towns",
         "cleared a path and brought water into the channel",
         "merchants could transport heavy goods by boat instead of carrying them by road"),
        ("remove excess water from land that was often covered by floods",
         "dug a channel from the wet land to a river at a lower level",
         "water could leave the land and the nearby roads stayed dry"),
    )),
    Project("open a school", "opened a school", (
        ("teach reading and writing to children who had never attended a school",
         "hired teachers and provided books and desks for the children",
         "children could learn to read books and write letters"),
        ("give young workers practical skills they could use in local workshops",
         "invited experienced workers to teach lessons using tools and simple machines",
         "young workers learned skills that helped them find work in the workshops"),
        ("help adults understand maps and written records used during their work",
         "arranged evening lessons and supplied maps and copies of written records",
         "adults could read the records and use maps more confidently at work"),
    )),
    Project("open a clinic", "opened a clinic", (
        ("give families access to medical care without a long journey to the city",
         "prepared rooms for examinations and hired nurses and doctors",
         "families could receive medical care close to their homes"),
        ("provide help for workers who were injured while working in the harbor",
         "set aside a room for emergency care and stocked it with medical supplies",
         "injured workers could receive help soon after an accident"),
        ("check the health of children before they started attending school",
         "arranged regular examinations and kept written records of the children's health",
         "families received information about their children's health before school began"),
    )),
    Project("create an archive", "created an archive", (
        ("protect letters and historical records that were being damaged by damp air",
         "moved the records into a dry building and stored them in protective boxes",
         "the original letters and records could be kept safely for future readers"),
        ("help researchers find records that had been scattered among different offices",
         "collected the documents in one building and organized them by subject",
         "researchers could find related documents without visiting several different offices"),
        ("allow residents to learn about earlier decisions made by the council",
         "copied the old records and arranged the copies in a public reading room",
         "residents could read the records without handling the fragile originals"),
    )),
)

# Extend existing reading passages with questions that require full explanations
# of multiple facts. The anchors identify passages, not target scoring questions.
READING_TRAIN = (
    ("prose_reading_1", "What do plants release as a by-product of photosynthesis?",
     "How do plants make food and where does the process take place?",
     "Plants use sunlight, water, and carbon dioxide to make glucose inside the chloroplasts of their leaves."),
    ("prose_reading_1", "What pigment gives leaves their green color?",
     "Why do leaves become yellow and orange when autumn arrives?",
     "The green pigment chlorophyll breaks down as days grow shorter, revealing the yellow and orange pigments."),
    ("prose_reading_1", "What does a seed store for the embryonic plant?",
     "How does a young plant begin to support itself after germination?",
     "Its root absorbs water, and its shoot reaches the light so that the plant can make food."),
    ("prose_reading_1", "Why do carnivorous plants catch insects?",
     "How do poor soils affect the way carnivorous plants obtain nutrients?",
     "Their soil contains little nitrogen, so the plants catch insects to obtain nutrients that their roots cannot supply."),
    ("prose_reading_1", "How can scientists estimate the age of a tree?",
     "How do growth rings reveal both the age of a tree and past growing conditions?",
     "Scientists count the rings to estimate age, and their widths reveal whether growing seasons were good or poor."),
    ("prose_reading_1", "How many chambers does the human heart have?",
     "How do the chambers and valves of the heart work together?",
     "The atria receive blood, the ventricles pump it out, and the valves keep it flowing in one direction."),
    ("prose_reading_1", "Which blood cells defend the body against infection?",
     "How do red blood cells carry oxygen from the lungs to the tissues?",
     "Hemoglobin in red blood cells binds oxygen in the lungs and releases it in the tissues."),
    ("prose_reading_1", "How many bones are in the adult human skeleton?",
     "How does the skeleton protect organs while allowing the body to move?",
     "The skull protects the brain, the rib cage protects the heart and lungs, and bones work with muscles."),
    ("prose_reading_1", "What does the immune system defend the body against?",
     "Why can the immune system respond faster when it meets a pathogen again?",
     "Memory cells remain after the first infection, allowing the immune system to recognize and destroy the pathogen more quickly."),
    ("prose_reading_1", "What does the immune system produce in response to a vaccine?",
     "How does a vaccine prepare the body for a future infection?",
     "A harmless form of the pathogen causes the immune system to produce antibodies and memory cells before an infection."),
    ("prose_reading_2", "When did the French Revolution begin?",
     "How did the French Revolution change political ideas in Europe?",
     "It ended the absolute monarchy in France and introduced ideas of liberty, equality, and citizenship that influenced Europe."),
    ("prose_reading_2", "Who founded the Mongol Empire?",
     "How did the Mongol Empire affect trade across Asia under later rulers?",
     "Its rulers protected trade routes across the empire, allowing merchants and travelers to move safely across Asia."),
    ("prose_reading_2", "Which government built the Berlin Wall, and when?",
     "How did the wall change the lives of people living in Berlin?",
     "It divided Berlin into two parts, separated families and friends for decades, and led people to attempt risky escapes."),
    ("prose_reading_2", "Where and when did the Renaissance begin?",
     "Why were Florence and printing important during the Renaissance?",
     "Florence became a center of painting, sculpture, and architecture, while printing spread the new ideas beyond Italy."),
    ("prose_reading_2", "Where did the Ottoman Empire begin?",
     "What change took place when Sultan Mehmed II conquered Constantinople?",
     "He conquered Constantinople in 1453 and made the city, which later became known as Istanbul, his capital."),
    ("prose_reading_2", "When was the United Nations founded?",
     "Why did the United Nations replace the League of Nations?",
     "The League of Nations failed to prevent the Second World War, so the United Nations was founded after the conflict."),
    ("prose_reading_2", "What kind of tea is used in the Japanese tea ceremony?",
     "How does the Japanese tea ceremony reflect the influence of Zen Buddhism?",
     "The ceremony values mindfulness and simplicity, and hosts and guests follow precise rules while preparing and serving tea."),
    ("prose_reading_2", "On which dates is Dia de los Muertos celebrated?",
     "How do Mexican families honor their relatives during the Day of the Dead?",
     "Families build home altars and decorate them with candles, flowers, food, and photographs to honor relatives who have died."),
    ("prose_reading_2", "Why does the date of Chinese New Year change each year?",
     "How do families celebrate Chinese New Year?",
     "Families gather for reunion dinners, decorate their homes in red, and give children red envelopes that contain money."),
    ("prose_reading_2", "Where were the ancient Olympic Games held?",
     "What was the relationship between the ancient Olympic Games and conflicts between city-states?",
     "Athletes from rival city-states competed in the games, while a sacred truce paused fighting between the states."),
    ("prose_reading_2", "From which language did Spanish develop?",
     "How did the Spanish language spread from Europe to the Americas?",
     "Spanish developed from Latin on the Iberian Peninsula and spread to the Americas through colonization from the sixteenth century."),
    ("prose_reading_2", "From which early network did the internet develop?",
     "How did the invention of the World Wide Web change the internet?",
     "The web made the network easier to navigate and turned the internet into a global platform for information and communication."),
    ("prose_reading_2", "Who received the first patent for the telephone?",
     "How did early telephones send sound and connect people who were far apart?",
     "Telephones converted sound into electrical signals that traveled along wires, and operators connected calls through switchboards."),
    ("prose_reading_2", "Where did the first steam railroads appear?",
     "How did steam railroads change journeys and the work of factories?",
     "Railways shortened journeys from days to hours and carried raw materials to factories on a much larger scale."),
)

READING_VALIDATION = (
    ("prose_bridges_validation", "How do players make sound on an accordion?",
     "How does an accordion player use both the bellows and the keys?",
     "The player pushes and pulls the bellows while pressing keys and buttons to make sound."),
    ("prose_bridges_validation", "How do harpists play the strings?",
     "How does a harpist play the strings and what can a pedal harp do?",
     "A harp player uses the fingers of both hands to play the strings. A pedal harp can play in every musical key."),
    ("prose_bridges_validation", "Who patented the saxophone?",
     "What material is the saxophone made from and what kind of music is it known for?",
     "The saxophone is a woodwind instrument with a brass body, and it became known for its jazz solos."),
    ("prose_bridges_validation", "What is origami?",
     "How do people make an origami figure and share ideas for new models?",
     "People shape one square sheet of paper into a figure without using glue. They share diagrams of new models."),
    ("prose_bridges_validation", "Where is kite fighting popular?",
     "How does a fighter prepare a kite line and defeat an opponent?",
     "The fighter coats the line with abrasive paste and crosses strings to cut the line of an opponent."),
    ("prose_bridges_validation", "What are mosaics assembled from?",
     "How did Roman and Byzantine artists use mosaics in different places?",
     "Roman artists made floors with geometric patterns, while Byzantine artists covered church ceilings with golden mosaics."),
    ("prose_bridges_validation", "What do stained glass windows color?",
     "How were stained glass windows assembled and why were they used in medieval cathedrals?",
     "Strips of lead held pieces of colored glass together, and the windows were used to tell Bible stories."),
    ("prose_bridges_validation", "What do weathervanes show?",
     "How did farmers use weathervanes to help them plan their work?",
     "The vane points into the wind, and farmers read its direction before planting or harvesting their crops."),
    ("prose_bridges_validation", "What began as sources of drinking water?",
     "How did the purpose and appearance of fountains change over time?",
     "Fountains began as sources of drinking water, and Baroque architects later decorated them with sculptures."),
    ("prose_bridges_validation", "What is darts a game of?",
     "How is a darts board arranged and how do players keep score?",
     "The board has twenty numbered segments, and players subtract the value of each hit from a running score."),
    ("prose_bridges_validation", "What may be the oldest toy in recorded history?",
     "What evidence shows that the yo-yo was played with in ancient Greece?",
     "Greek vases from 500 BC show children playing with discs and strings that resemble the modern toy."),
    ("prose_bridges_validation", "What are dominoes?",
     "How can dominoes be used in a game or arranged to create a cascade?",
     "Players match the pip counts on the tile ends, or they set the tiles on edge to topple in a chain."),
)


def reading_records(specifications: tuple[tuple[str, str, str, str], ...]) -> list[dict]:
    sources = {}
    result = []
    for source, anchor, question, answer in specifications:
        if source not in sources:
            path = ROOT / "curriculum_qa" / f"{source}.jsonl"
            sources[source] = {
                row["question"]: row["context"]
                for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
            }
        result.append({"context": sources[source][anchor], "question": question, "answer": answer,
                       "epoch": -1, "output_type": "prose"})
    return result


def passage(project: Project, place: str, variant: tuple[str, str, str], reverse_evidence: bool) -> str:
    purpose, method, result = variant
    evidence = (f"The council in {place} wanted to {purpose}.", f"The council in {place} {method}.")
    if reverse_evidence:
        evidence = evidence[::-1]
    return (
        f"The council in {place} {project.past}. "
        f"{' '.join(evidence)} "
        f"After the work in {place} was complete, {result}."
    )


def questions(project: Project, place: str, variant: tuple[str, str, str], style: int = 0) -> tuple[tuple[str, str], ...]:
    purpose, method, result = variant
    actor = f"The council in {place}"
    if style == 1:
        return (
            (f"What was the purpose of the project in {place}?",
             f"The purpose of the project in {place} was to {purpose}."),
            (f"What work did the council in {place} carry out?",
             f"{actor} {method}."),
            (f"What was the result of the project in {place}?",
             f"When the work in {place} was complete, {result}."),
        )
    return (
        (f"Why did the council in {place} {project.action}?",
         f"{actor} {project.past} because it wanted to {purpose}."),
        (f"How did the council in {place} {project.action}?",
         f"{actor} {method}."),
        (f"What changed after the council in {place} {project.past}?",
         f"After the council in {place} completed the project, {result}."),
    )


def records() -> tuple[list[dict], list[dict]]:
    rng = random.Random(20261226)
    train, validation = [], []
    for project in PROJECTS:
        variants = list(itertools.permutations(range(len(project.variants)), 2))
        combinations = list(itertools.product(itertools.combinations(PLACES, 2), variants))
        rng.shuffle(combinations)
        for index, ((left, right), (left_variant, right_variant)) in enumerate(
            combinations[:(TRAIN_PASSAGES + VALIDATION_PASSAGES) // len(PROJECTS)]
        ):
            entries = [(left, project.variants[left_variant]), (right, project.variants[right_variant])]
            if rng.getrandbits(1):
                entries.reverse()
            context = [
                {"type": "text", "text": passage(project, *entry, reverse_evidence=bool(rng.getrandbits(1)))}
                for entry in entries
            ]
            destination = train if index < TRAIN_PASSAGES // len(PROJECTS) else validation
            for entry in entries:
                for question, answer in questions(project, *entry, style=rng.randrange(2)):
                    destination.append({"context": context, "question": question, "answer": answer,
                                        "epoch": -1, "output_type": "prose"})
    train.extend(reading_records(READING_TRAIN))
    validation.extend(reading_records(READING_VALIDATION))
    return train, validation


if __name__ == "__main__":
    for split, rows in zip(("train", "validation"), records(), strict=True):
        path = ROOT / "curriculum_qa" / f"prose_explanations_{split}.jsonl"
        path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
