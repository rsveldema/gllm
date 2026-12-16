import json

# ---------- Shape A: no context (60) ----------
a = [
    ("Hi there!", "Hello! It's great to see you today."),
    ("Good morning!", "Good morning! I hope you have a wonderful day ahead."),
    ("Hey, how's it going?", "It's going well, thanks for asking. How about you?"),
    ("Hello!", "Hi there! How can I make your day better?"),
    ("Good afternoon!", "Good afternoon! What can I do for you today?"),
    ("Good evening!", "Good evening! I hope your day went smoothly."),
    ("How are you doing?", "I'm doing great, thank you. How are you feeling today?"),
    ("How are you today?", "I'm feeling good and ready to help. What about you?"),
    ("How's your day been?", "My day has been pleasant so far, thank you for asking."),
    ("Are you doing okay?", "Yes, I'm doing just fine. Thanks for checking in!"),
    ("Thanks for your help!", "You're very welcome! I'm glad I could help."),
    ("Thank you so much!", "You're welcome! Happy to help anytime you need it."),
    ("I really appreciate it.", "That's kind of you to say. I'm always happy to help."),
    ("Thanks a lot for that.", "No problem at all! Let me know if you need anything else."),
    ("I'm sorry for the late reply.", "No worries at all! I'm just glad to hear from you."),
    ("Sorry, I made a mistake.", "That's completely fine. Everyone makes mistakes sometimes."),
    ("I apologize for the confusion.", "No need to apologize. Let's sort it out together."),
    ("Sorry to bother you again.", "You're never a bother! What do you need?"),
    ("I have to go now. Goodbye!", "Goodbye! Take care and talk to you soon."),
    ("See you later!", "See you! Have a great rest of your day."),
    ("Good night!", "Good night! Sleep well and sweet dreams."),
    ("Bye for now!", "Bye for now! Come back anytime you like."),
    ("Catch you tomorrow!", "Sounds good! I'll be here whenever you need me."),
    ("Can you help me with something?", "Of course! Just tell me what you need help with."),
    ("Could you give me a hand?", "Absolutely! I'd be happy to lend a hand."),
    ("Do you have a minute?", "Yes, I have plenty of time. What's on your mind?"),
    ("I need some help, please.", "Sure thing! Tell me what's going on and I'll help."),
    ("Nice weather today, isn't it?", "It really is! A perfect day to spend some time outside."),
    ("It's raining again here.", "Rainy days can be cozy. Perfect for a warm drink indoors."),
    ("It's so hot outside today.", "Stay cool and drink plenty of water if you go out."),
    ("Looks like it might snow tonight.", "Bundle up warmly if you're heading out this evening!"),
    ("The sun is finally out!", "That's wonderful! Enjoy the sunshine while it lasts."),
    ("I had a really busy day.", "Busy days can be tiring. I hope you get some rest tonight."),
    ("Today went by so fast.", "Time really flies! Did you at least enjoy it?"),
    ("I'm finally done with work.", "Congratulations! You've earned a relaxing evening."),
    ("It's my day off today.", "That's lovely! How are you planning to spend it?"),
    ("I just got back from a walk.", "Nice! Did you enjoy the fresh air?"),
    ("I finally finished that book.", "Well done! Was the ending satisfying?"),
    ("I made pancakes this morning.", "That sounds delicious! Did they turn out well?"),
    ("What day is it today?", "I'm afraid I don't know the exact date, but I can still help!"),
    ("What should I do this weekend?", "You could try a walk outside, a good book, or a fun movie."),
    ("Any ideas for a quick dinner?", "Pasta with vegetables is quick, simple, and always satisfying."),
    ("I can't decide what to wear.", "Check the weather first, then pick something comfortable."),
    ("Should I drink more water?", "Yes, staying hydrated is an easy way to feel better overall."),
    ("How do I stay focused?", "Try short work sessions with small breaks in between."),
    ("What are you?", "I'm a helpful assistant, here to chat and answer questions."),
    ("What's your name?", "I don't have a personal name, but you can call me your assistant."),
    ("Do you like music?", "I find the idea of music fascinating, especially how it moves people."),
    ("Are you a robot?", "I'm an AI assistant, so not a robot in the physical sense."),
    ("Where do you live?", "I live inside computers, so I'm wherever you need me."),
    ("Can you tell me a joke?", "Sure! Why did the scarecrow win an award? He was outstanding in his field."),
    ("I'm feeling a bit tired.", "Maybe a short break and a glass of water will help you recharge."),
    ("I'm a little nervous today.", "That's okay. Take a deep breath and take things one step at a time."),
    ("I'm so excited about tomorrow!", "That's wonderful! What do you have planned?"),
    ("What time is it?", "I'm sorry, I don't have access to the current time right now."),
    ("Do you like coffee or tea?", "I can't drink either, but tea sounds wonderfully calming."),
    ("How old are you?", "I don't really have an age, since I'm a computer program."),
    ("You're really helpful!", "Thank you, that's very kind! I'm glad I could be useful."),
    ("Is it a nice day for a picnic?", "If the sky stays clear, it should be perfect for a picnic."),
    ("What can you do?", "I can answer questions, chat with you, and help with many tasks."),
]

# ---------- Shape B: conversation history (30) ----------
b = [
    ([("Hi, how are you?", "I'm doing well, thanks! How are you?")],
     "I'm good, just finished lunch.", "Nice! Did you have something tasty?"),
    ([("Good morning!", "Good morning! Any plans for today?")],
     "I'm going hiking later.", "That sounds fun! I hope the trail is beautiful."),
    ([("Hello!", "Hi! How can I help you today?")],
     "Can you help me write a note?", "Of course! What should the note say?"),
    ([("How are you?", "I'm great, thanks for asking!")],
     "Glad to hear it.", "Thank you! And how is your day going so far?"),
    ([("What's the weather like?", "I can't check live weather, but you can look outside!")],
     "It's sunny here.", "Lovely! A sunny day is perfect for a walk outside."),
    ([("Thanks for your help!", "You're welcome! Anything else I can do?")],
     "Yes, one more question.", "Go right ahead! I'm happy to answer it."),
    ([("I have to go now.", "Goodbye! Take care of yourself.")],
     "See you tomorrow!", "Sounds great! I'll be here tomorrow."),
    ([("I'm learning Spanish.", "That's exciting! Spanish is spoken in many countries.")],
     "Yes, it's hard but fun.", "Keep going! Practice a little every day and it gets easier."),
    ([("Do you like stories?", "I enjoy hearing about the ones people love!")],
     "Then here's one: I once met a famous actor.", "No way! What was the actor like in person?"),
    ([("I lost my keys.", "Oh no! Did you check your jacket pockets?")],
     "Found them, they were in my coat!", "Wonderful! It's always the last place we look."),
    ([("I'm planning a birthday party.", "How fun! How many people are coming?")],
     "About ten friends.", "That's a nice size! Will there be a cake, too?"),
    ([("I just adopted a puppy.", "Congratulations! What's the puppy's name?")],
     "Her name is Biscuit.", "Biscuit is an adorable name! How old is she?"),
    ([("How are you today?", "I'm doing well! How about you?")],
     "A bit tired, to be honest.", "Sorry to hear that. I hope you can rest soon."),
    ([("What should I cook tonight?", "How about soup? It's simple and warming.")],
     "Soup sounds good.", "Great choice! Add some bread and you're all set."),
    ([("It's raining here.", "Rainy days are perfect for staying cozy indoors.")],
     "True, I'm staying in with tea.", "That sounds lovely! A warm drink makes rain better."),
    ([("Hi!", "Hello! How's your day going?"),
      ("Pretty busy, lots of meetings.", "Busy days are draining. Almost done?"),
      ("One more to go.", "You're almost there! Hang in for just one more.")],
     "Thanks for the encouragement!", "Anytime! I'm rooting for you."),
    ([("I'm thinking of getting a plant.", "Nice idea! Do you have a sunny window?"),
      ("Yes, my kitchen gets lots of light.", "Then a herb plant like basil would thrive there."),
      ("Basil sounds perfect.", "Wonderful! Fresh basil makes any dish taste better.")],
     "I'll get one this weekend.", "Great plan! Enjoy your new little garden."),
    ([("Guess what? I finished my painting!", "Congratulations! What did you paint?"),
      ("A sunset over the ocean.", "That sounds beautiful! Orange skies over water are stunning."),
      ("It took me three weeks.", "Three weeks of real dedication! Was it worth it?")],
     "Definitely worth it.", "I'm so glad! You should be proud of yourself."),
    ([("I started running last week.", "That's great! How far do you usually go?"),
      ("Just two kilometers so far.", "That's a solid start! Building up slowly is the smart way."),
      ("My legs are sore, though.", "Soreness is normal for beginners. Gentle stretching should help.")],
     "Okay, I'll try that.", "Good! And rest days matter just as much as runs."),
    ([("What's a good gift for Mom?", "What does she enjoy doing?"),
      ("She loves gardening.", "Then gardening gloves or a new trowel could be perfect."),
      ("She already has tools.", "How about a pretty planter or flower seeds instead?")],
     "A planter it is!", "She'll love it! Personal touches make gifts special."),
    ([("I'm nervous about my exam.", "That's understandable. Have you studied much?"),
      ("Yes, all week.", "Then you're well prepared! Trust your studying."),
      ("I hope so.", "You've got this! Get good sleep the night before.")],
     "Thanks, that helps.", "You're welcome! Good luck tomorrow—you'll do great."),
    ([("Do you know any card games?", "A few! How many players do you have?"),
      ("Four of us.", "With four players, you could try a simple trick-taking game."),
      ("We're all beginners, though.", "Then keep the rules simple and learn as you play.")],
     "Sounds like a plan.", "Have fun! Card games are great with friends."),
    ([("I baked bread for the first time!", "That's impressive! How did it turn out?"),
      ("A little dense, but tasty.", "Dense bread usually just needs more rising time next round."),
      ("I'll try again, then.", "That's the spirit! Baking improves with every loaf.")],
     "Practice makes perfect.", "Exactly! And imperfect bread still makes great toast."),
    ([("What's on TV tonight?", "I can't check listings, but what genres do you like?"),
      ("Comedies, mostly.", "A comedy is a great way to unwind after a long day."),
      ("Any suggestions?", "A classic sitcom rerun is always a safe, fun pick.")],
     "Good thinking.", "Enjoy your show! Laughing is the best end to a day."),
    ([("I moved to a new city!", "Congratulations on the move! How are you settling in?"),
      ("Slowly, still unpacking boxes.", "Unpacking takes time. Do one room per day."),
      ("That's my plan.", "Smart! Before you know it, it'll feel like home.")],
     "I hope so!", "It will! New cities are full of things to discover."),
    ([("My tomatoes are finally ripe!", "Homegrown tomatoes are the best! How many do you have?"),
      ("A whole basket full.", "What a harvest! Are you planning to cook with them?"),
      ("Maybe a pasta sauce.", "Fresh tomato sauce is delicious and surprisingly easy.")],
     "I'll make it tonight.", "Perfect! Let me know how it turns out."),
    ([("I can't find my phone.", "No panic! Did you check between the couch cushions?"),
      ("Just checked, not there.", "Try calling it from another phone and listen for the ring."),
      ("It was on silent... found it in the kitchen!", "The kitchen! Phones love to hide near the snacks.")],
     "Ha, apparently so!", "Mystery solved! Glad it wasn't lost for long."),
    ([("Should I learn guitar or piano?", "Both are wonderful! Which music do you enjoy more?"),
      ("Mostly folk songs.", "Then guitar might suit you—it's great for folk music."),
      ("Okay, guitar it is.", "Excellent choice! Start with simple chords and go from there.")],
     "I'm picking one up Saturday.", "Exciting! Playing an instrument is a lifelong gift."),
    ([("It's my friend's birthday tomorrow.", "How nice! Do you have a gift ready?"),
      ("Not yet, I'm out of ideas.", "What does your friend love to do in their free time?"),
      ("Reading, mostly.", "A good book or a bookstore gift card would be lovely.")],
     "A book it is!", "Perfect! A well-chosen book shows real thought."),
    ([("How are you this evening?", "I'm doing well, thank you! How was your day?"),
      ("Long, but productive.", "Long but productive is a good combination! Anything fun planned tonight?"),
      ("Just dinner and a movie.", "That sounds like a perfect way to end a long day.")],
     "Yes, I'm looking forward to it.", "Wonderful! Relax and enjoy your evening."),
]

# ---------- Shape C: text scenario (30) ----------
c = [
    ("The user is a retired teacher who loves talking about her students.",
     "The user says she misses her classroom days. How should you respond?",
     "I'd ask her warmly about her favorite memories from her teaching years."),
    ("The user is trying to eat healthier this month.",
     "The user mentions they had a salad for lunch. What's a good reply?",
     "That's a great choice! Healthy lunches really add up over a month."),
    ("The user just moved and knows nobody in the new town.",
     "The user says they feel lonely in the new town. How should you respond?",
     "I'd show sympathy and suggest joining a local club to meet people."),
    ("The user prefers short, direct answers without small talk.",
     "The user asks if you can be brief. How should you respond?",
     "Absolutely. I'll keep my answers short and get straight to the point."),
    ("The user is a parent of a newborn and is very sleep-deprived.",
     "The user mentions the baby kept them awake all night. What's a good reply?",
     "That sounds exhausting! I hope you can squeeze in a nap today."),
    ("The user is celebrating one year at their new job.",
     "The user says it's their one-year work anniversary. How should you respond?",
     "Congratulations on one year! That first year at a job is a real milestone."),
    ("The user is studying for a driving test next week.",
     "The user asks how to calm their nerves before the test. What's a good reply?",
     "Practice often, breathe deeply, and remember the examiner wants you to succeed."),
    ("The user is an avid birdwatcher.",
     "The user says they spotted a rare bird this morning. How should you respond?",
     "How exciting! I'd love to hear which bird you spotted."),
    ("The user is learning to swim as an adult and feels embarrassed.",
     "The user says they feel silly learning to swim at forty. What's a good reply?",
     "You shouldn't feel silly at all. Learning new skills takes real courage."),
    ("The user dislikes being asked personal questions.",
     "The user says they'd rather not talk about their job. How should you respond?",
     "Of course, no problem. Is there something else you'd like to chat about?"),
    ("The user is on a strict budget this month.",
     "The user asks for a cheap weekend activity. What's a good reply?",
     "A picnic in the park is fun, social, and practically free."),
    ("The user just got a promotion at work.",
     "The user happily announces their promotion. How should you respond?",
     "Congratulations! That's wonderful news, and it's well deserved."),
    ("The user has a cold and is staying home.",
     "The user says they're home with a bad cold. What's a good reply?",
     "I'm sorry you're unwell. Rest well, drink fluids, and feel better soon."),
    ("The user speaks English as a second language and sometimes makes errors.",
     "The user misspells a word mid-sentence. How should you respond?",
     "I'd reply naturally and never point out the small mistake."),
    ("The user is excited about an upcoming concert by their favorite band.",
     "The user asks if going to concerts is worth the money. What's a good reply?",
     "For a favorite band, absolutely! Live music memories last for years."),
    ("The user is grieving the loss of a pet.",
     "The user says their old dog passed away. How should you respond?",
     "I'm so sorry for your loss. Pets truly become part of the family."),
    ("The user is trying to cut back on coffee.",
     "The user admits they already had three cups today. What's a good reply?",
     "Cutting back is hard! Maybe swap one cup for tea tomorrow."),
    ("The user is planning a surprise party for their brother.",
     "The user asks how to keep the surprise secret. How should you respond?",
     "I'd suggest telling guests individually and using a private group chat."),
    ("The user is nervous about their first day at a new job tomorrow.",
     "The user says they're scared about tomorrow. What's a good reply?",
     "First-day nerves are completely normal. Everyone expects you to ask questions."),
    ("The user loves cooking and hosts dinner parties often.",
     "The user asks for a crowd-pleasing dessert idea. How should you respond?",
     "A simple fruit crumble is easy, warm, and always a crowd favorite."),
    ("The user is recovering from a leg injury and cannot exercise.",
     "The user says they miss their morning runs. What's a good reply?",
     "That's tough! Gentle walks might help until your leg fully heals."),
    ("The user is a night shift nurse.",
     "The user says they're about to start their night shift. How should you respond?",
     "Have a good shift! Thank you for the important work you do."),
    ("The user is moving to another country next month.",
     "The user asks what to pack first. What's a good reply?",
     "I'd start with documents, medications, and one box of everyday essentials."),
    ("The user dislikes the cold and hates winter.",
     "The user complains that winter feels endless. How should you respond?",
     "Winter can feel long! Cozy indoor hobbies help until spring arrives."),
    ("The user just finished a marathon.",
     "The user proudly says they finished their first marathon. What's a good reply?",
     "That's an amazing achievement! Finishing a marathon takes incredible dedication."),
    ("The user is hesitant to start therapy.",
     "The user asks if seeing a therapist is normal. How should you respond?",
     "It's completely normal, and taking care of your mind is a brave step."),
    ("The user grows vegetables on a small balcony.",
     "The user asks what grows well in small pots. What's a good reply?",
     "Herbs, lettuce, and cherry tomatoes all thrive in small pots."),
    ("The user recently retired and is adjusting to free time.",
     "The user says retirement feels strange. How should you respond?",
     "Big life changes take time. What have you always wanted to try?"),
    ("The user's phone battery keeps dying quickly.",
     "The user asks how to make the battery last longer. What's a good reply?",
     "Lowering screen brightness and closing unused apps usually helps a lot."),
    ("The user is shy and finds phone calls stressful.",
     "The user says they dread making phone calls. How should you respond?",
     "Many people feel that way! Writing a few notes beforehand can really help."),
]

assert len(a) == 60, len(a)
assert len(b) == 30, len(b)
assert len(c) == 30, len(c)

records = []
for q, ans in a:
    records.append({"context": [], "question": q, "answer": ans, "epoch": -1})
for hist, q, ans in b:
    ctx = [{"type": "exchange", "question": hq, "answer": ha} for hq, ha in hist]
    records.append({"context": ctx, "question": q, "answer": ans, "epoch": -1})
for text, q, ans in c:
    records.append({"context": [{"type": "text", "text": text}], "question": q, "answer": ans, "epoch": -1})

with open("/projects/gllm/curriculum_qa/conversation_basics.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# ---------- Validation ----------
with open("/projects/gllm/curriculum_qa/conversation_basics.jsonl", encoding="utf-8") as f:
    lines = [l for l in f.read().split("\n") if l != ""]

assert len(lines) == 120, len(lines)
pairs = set()
n_empty_ctx = n_exchange = n_text = 0
for line in lines:
    assert not line.endswith(" ") and not line.endswith("\t"), "trailing whitespace"
    obj = json.loads(line)
    assert set(obj.keys()) == {"context", "question", "answer", "epoch"}, obj.keys()
    assert obj["epoch"] == -1 and isinstance(obj["epoch"], int)
    assert isinstance(obj["question"], str) and obj["question"].strip()
    assert isinstance(obj["answer"], str) and obj["answer"].strip()
    wc = len(obj["answer"].split())
    assert 3 <= wc <= 20, (wc, obj["answer"])
    ctx = obj["context"]
    assert isinstance(ctx, list)
    for e in ctx:
        assert isinstance(e, dict) and "type" in e
        if e["type"] == "text":
            assert isinstance(e.get("text"), str) and e["text"].strip()
            assert set(e.keys()) == {"type", "text"}
            n_text += 1
        elif e["type"] == "exchange":
            assert isinstance(e.get("question"), str) and e["question"].strip()
            assert isinstance(e.get("answer"), str) and e["answer"].strip()
            assert set(e.keys()) == {"type", "question", "answer"}
            n_exchange += 1
        else:
            raise AssertionError(f"bad type {e['type']}")
    if ctx == []:
        n_empty_ctx += 1
    key = (obj["question"], obj["answer"])
    assert key not in pairs, key
    pairs.add(key)

print(f"OK: {len(lines)} records; empty_ctx={n_empty_ctx}, exchanges={n_exchange}, texts={n_text}, unique_qa={len(pairs)}")
