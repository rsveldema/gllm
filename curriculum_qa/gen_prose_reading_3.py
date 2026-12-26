"""Generate prose_reading_3.jsonl: 10 passages x 4 questions = 40 records.

The passages teach world-history facts that the held-out scoring file
(world_history.jsonl) queries, using independent questions and explanations.
No scoring question appears here verbatim; the scoring file stays held out.
"""
import json
from pathlib import Path

# (passage, [(question, answer) x 4])
DATA = [
    # ---------------- Pyramids ----------------
    ("The ancient Egyptians built the pyramids as tombs for their pharaohs. The tombs protected the bodies of the rulers and the treasures buried with them, because Egyptians believed the pharaohs would need both in the afterlife. The most famous pyramids stand at Giza near Cairo. The Great Pyramid was raised for the pharaoh Khufu around 2560 BC.",
     [("What did the ancient Egyptians build the pyramids to protect?", "They were built as tombs to protect the pharaohs and their treasures for the afterlife."),
      ("Where do the most famous pyramids stand?", "At Giza near Cairo."),
      ("Why did Egyptians bury treasures with their pharaohs?", "Because the pharaohs would need them in the afterlife."),
      ("Which pharaoh was the Great Pyramid raised for?", "The pharaoh Khufu.")]),
    # ---------------- Great Wall ----------------
    ("The Great Wall of China stretches across northern China. Chinese dynasties raised the wall over many centuries. The Great Wall of China was built to defend against invasions from northern nomadic peoples who raided the farming villages. Watchtowers along the wall let soldiers signal warnings with smoke and fire.",
     [("What did the wall defend the farming villages against?", "The Great Wall of China was built to defend against invasions from northern nomadic peoples."),
      ("Across which part of China does the Great Wall stretch?", "Across northern China."),
      ("How did soldiers on the wall signal warnings?", "With smoke and fire."),
      ("Who raided the farming villages?", "Northern nomadic peoples.")]),
    # ---------------- Alexander the Great ----------------
    ("Alexander the Great was the king of Macedon in the fourth century BCE. He conquered the Persian Empire by the age of thirty. His armies marched as far as Egypt and India. After his death, his generals divided his empire into several kingdoms.",
     [("Which king conquered the Persian Empire in the fourth century BCE?", "He was the king of Macedon who conquered the Persian Empire in the fourth century BCE."),
      ("By what age had Alexander conquered the Persian Empire?", "By the age of thirty."),
      ("How far did the armies of Alexander march?", "As far as Egypt and India."),
      ("What happened to the empire of Alexander after his death?", "His generals divided it into several kingdoms.")]),
    # ---------------- Colosseum ----------------
    ("The Colosseum stands in the city of Rome, in Italy. Completed in the first century CE, it is a large amphitheater that could hold tens of thousands of spectators. Romans watched gladiatorial contests and public spectacles there. Today it remains one of the most famous landmarks of the ancient world.",
     [("In which city does the Colosseum stand?", "In the city of Rome, Italy."),
      ("When was the Colosseum completed?", "In the first century CE."),
      ("How many spectators could the Colosseum hold?", "Tens of thousands."),
      ("What did Romans watch in the Colosseum?", "Gladiatorial contests and public spectacles.")]),
    # ---------------- Columbus ----------------
    ("Christopher Columbus was a Genoese navigator who sailed under the Spanish crown. In 1492 he crossed the Atlantic Ocean, hoping to reach Asia by sailing west. He landed in the Caribbean instead, reaching islands unknown to Europeans. His voyages opened lasting contact between Europe and the Americas.",
     [("In which year did Columbus sail west across the Atlantic?", "In 1492."),
      ("Under which crown did Columbus sail?", "The Spanish crown."),
      ("Where did Columbus hope to reach by sailing west?", "Asia."),
      ("Where did Columbus land instead of Asia?", "In the Caribbean.")]),
    # ---------------- Gutenberg ----------------
    ("Johannes Gutenberg was a German inventor working in the city of Mainz. Around 1440 he developed a printing press with movable metal type. His press made books much cheaper to produce. The Gutenberg Bible was among the first major books printed with it.",
     [("Who developed the printing press with movable metal type?", "Johannes Gutenberg invented it in Mainz around 1440."),
      ("In which city did Gutenberg work?", "In the city of Mainz."),
      ("What did the press of Gutenberg make cheaper to produce?", "Books."),
      ("Which book was among the first major books printed with his press?", "The Gutenberg Bible.")]),
    # ---------------- Magellan and Elcano ----------------
    ("In 1519 a Spanish expedition set out to find a western route to the Spice Islands. Ferdinand Magellan led the expedition across the Atlantic and around South America. Magellan was killed in the Philippines in 1521. Juan Sebastián Elcano finished the voyage, returning to Spain in 1522 with the last surviving ship.",
     [("Who led the Spanish expedition that sailed around the world?", "The Spanish expedition launched under Ferdinand Magellan and finished by Juan Sebastián Elcano in 1522."),
      ("When did the Spanish expedition set out?", "In 1519."),
      ("Where was Magellan killed?", "In the Philippines."),
      ("Who finished the voyage after Magellan died?", "Juan Sebastián Elcano.")]),
    # ---------------- World War I ----------------
    ("World War I lasted from 1914 to 1918. The war began after the assassination of Archduke Franz Ferdinand of Austria in Sarajevo. His killer was a young nationalist who wanted independence for his people. The assassination led Austria to declare war on Serbia, and the alliance system pulled the great powers into the conflict.",
     [("Which assassination led Austria to declare war on Serbia?", "The assassination of Archduke Franz Ferdinand of Austria in Sarajevo."),
      ("When did the First World War begin and end?", "It lasted from 1914 to 1918."),
      ("Where was the Archduke assassinated?", "In Sarajevo."),
      ("Which country declared war on Serbia?", "Austria.")]),
    # ---------------- World War II ----------------
    ("World War II was a global conflict fought from 1939 to 1945. It began with the invasion of Poland by Germany. The war in Europe ended with the surrender of Germany in May 1945. The war against Japan ended in September 1945 after the atomic bombings. In total the war caused tens of millions of deaths.",
     [("In which year did World War II end?", "In 1945."),
      ("When did the war in Europe end?", "With the surrender of Germany in May 1945."),
      ("How did the war against Japan end?", "After the atomic bombings, in September 1945."),
      ("When did World War II begin?", "In 1939, with the invasion of Poland by Germany.")]),
    # ---------------- Industrial Revolution ----------------
    ("The Industrial Revolution was a period of major change in manufacturing. It began in Great Britain in the late eighteenth century. Machines replaced hand production in factories. James Watt improved the steam engine, which powered the new machines. The changes later spread to other countries in Europe and to the United States.",
     [("In which country did the shift to machine manufacturing begin?", "In Great Britain."),
      ("When did the Industrial Revolution begin?", "In the late eighteenth century."),
      ("What powered the new machines in the factories?", "The improved steam engine."),
      ("What replaced hand production in factories?", "Machines.")]),
]

assert len(DATA) == 10, len(DATA)
assert all(len(qa) == 4 for _, qa in DATA)

records = []
seen_qa = set()
seen_passages = set()
for passage, qas in DATA:
    assert passage not in seen_passages, "duplicate passage"
    seen_passages.add(passage)
    ctx = [{"type": "text", "text": passage}]
    for q, a in qas:
        key = (q, a)
        assert key not in seen_qa, "duplicate QA: " + q
        seen_qa.add(key)
        records.append({
            "context": ctx,
            "question": q,
            "answer": a,
            "epoch": -1,
            "output_type": "prose",
        })

assert len(records) == 40, len(records)

path = Path(__file__).resolve().parent / "prose_reading_3.jsonl"
with path.open("w", encoding="utf-8") as f:
    for rec in records:
        line = json.dumps(rec, ensure_ascii=False)
        assert not line.endswith(" ")
        f.write(line + "\n")

print("wrote", len(records), "records to", path)
