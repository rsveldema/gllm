from urllib.parse import parse_qs, urlparse

import pytest

import generate_wikipedia
from gllm.tool_call import parse_tool_call

pytestmark = pytest.mark.smoke


def _query(record: dict) -> str:
    call = parse_tool_call(record["answer"])
    assert call.name == "curl"
    args = call.arguments["args"]
    assert args[:3] == ["--fail", "--silent", "--show-error"]
    assert len(args) == 4
    url = urlparse(args[-1])
    assert (url.scheme, url.netloc, url.path) == (
        "https", "en.wikipedia.org", "/w/api.php",
    )
    parameters = parse_qs(url.query)
    assert parameters["action"] == ["query"]
    assert parameters["generator"] == ["search"]
    return parameters["gsrsearch"][0]


def _queries(records: list[dict]) -> list[str]:
    return [_query(record) for record in records]


def test_wikipedia_records_are_deterministic_and_vary_by_seed() -> None:
    first = generate_wikipedia.random_records(101, 3)
    assert first == generate_wikipedia.random_records(101, 3)
    second = generate_wikipedia.random_records(102, 3)
    assert len(first) == len(generate_wikipedia.KINDS) * 3
    assert _queries(first) != _queries(second)
    assert len(set(_queries(first))) == len(first)


def test_wikipedia_records_use_curl_and_fresh_queries() -> None:
    for record in generate_wikipedia.random_records(202, 2):
        assert set(record) == {"context", "question", "answer", "epoch", "output_type"}
        assert record["context"] == []
        assert record["epoch"] == -1
        assert record["output_type"] == "code"
        query = _query(record)
        assert 1 <= len(query.split()) <= 3
        assert query in record["question"]


def test_wikipedia_generator_rejects_nonpositive_variants() -> None:
    with pytest.raises(ValueError):
        generate_wikipedia.random_records(1, 0)
