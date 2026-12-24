def pytest_addoption(parser):
    group = parser.getgroup("checkpoint scoring")
    group.addoption("--checkpoint", default="checkpoints/curriculum.pt", help="checkpoint to score")
    group.addoption("--count", type=int, default=10, help="number of scoring questions")
    group.addoption("--questions", default="curriculum_qa/world_history.jsonl", help="fixed scoring questions JSONL")
    group.addoption("--score-log", default="checkpoints/score.trace.jsonl", help="raw model trace JSONL")
