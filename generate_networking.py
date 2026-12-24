"""Generate Python and C++ networking QA records from Jinja2 templates."""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
VALIDATION_PATH = ROOT / "curriculum_qa" / "coding_networking_validation.jsonl"
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "networking"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
_FAMILY_LANGUAGES = {
    "tcp_client": (("Python", "py"), ("C++", "cpp")),
    "tcp_server": (("Python", "py"), ("C++", "cpp")),
    "flask_server": (("Python", "py"),),
    "flask_sequence": (("Python", "py"),),
}
_RESERVED = frozenset({
    "and", "as", "assert", "async", "await", "bind", "break", "class",
    "close", "connect", "continue", "def", "del", "elif", "else", "except",
    "false", "finally", "for", "from", "global", "if", "import", "in", "int",
    "is", "lambda", "listen", "none", "nonlocal", "not", "or", "pass",
    "raise", "recv", "return", "self", "send", "socket", "str", "string",
    "true", "try", "void", "while", "with", "yield",
})
_MESSAGES = ("amber packet", "cedar notice", "quiet signal", "river update")
_PREFIXES = ("received", "message", "payload", "request")


def _name(
    rng: random.Random, used: set[str], *, pascal: bool = False,
) -> str:
    return random_identifier(rng, used, pascal=pascal, reserved=_RESERVED)


def _tcp_client_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "fn": _name(rng, used),
        "socket_local": _name(rng, used),
        "address_local": _name(rng, used),
        "host_local": _name(rng, used),
        "port_local": _name(rng, used),
        "message_local": _name(rng, used),
        "host": "127.0.0.1",
        "port": rng.randint(20000, 45000),
        "message": rng.choice(_MESSAGES),
    }


def _tcp_server_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "handler_class": _name(rng, used, pascal=True),
        "handler_method": _name(rng, used),
        "prefix_field": _name(rng, used),
        "handler_local": _name(rng, used),
        "server_fn": _name(rng, used),
        "server_socket": _name(rng, used),
        "connection_socket": _name(rng, used),
        "address_local": _name(rng, used),
        "buffer_local": _name(rng, used),
        "bytes_local": _name(rng, used),
        "message_local": _name(rng, used),
        "port": rng.randint(20000, 45000),
        "prefix": rng.choice(_PREFIXES),
    }


def _flask_server_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    return {
        "handler_class": _name(rng, used, pascal=True),
        "handler_method": _name(rng, used),
        "prefix_field": _name(rng, used),
        "handler_local": _name(rng, used),
        "app_local": _name(rng, used),
        "route_fn": _name(rng, used),
        "message_local": _name(rng, used),
        "prefix": rng.choice(_PREFIXES),
        "port": rng.randint(5000, 9000),
    }


def _flask_sequence_variant(rng: random.Random, used: set[str]) -> dict[str, object]:
    start = rng.randint(1, 20)
    end = start + rng.randint(4, 12)
    return {
        "app_local": _name(rng, used),
        "numbers_local": _name(rng, used),
        "route_fn": _name(rng, used),
        "start": start,
        "end": end,
        "port": rng.randint(5000, 9000),
    }


_VARIANT_BUILDERS = {
    "tcp_client": _tcp_client_variant,
    "tcp_server": _tcp_server_variant,
    "flask_server": _flask_server_variant,
    "flask_sequence": _flask_sequence_variant,
}


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, object]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_RESERVED)
    return {
        family: [
            builder(rng, used)
            for _ in range(variants_per_family)
        ]
        for family, builder in _VARIANT_BUILDERS.items()
    }


def _fixed_variants(seed: int, variants_per_family: int) -> dict[str, list[dict[str, object]]]:
    return random_variants(seed, variants_per_family)


TRAIN_VARIANTS = _fixed_variants(7101, 2)
VALIDATION_VARIANTS = _fixed_variants(9018, 1)
VALIDATION_VARIANTS["flask_sequence"] = [{
    "app_local": "sequence_app",
    "numbers_local": "numbers",
    "route_fn": "show_numbers",
    "start": 1,
    "end": 10,
    "port": 8000,
}]
_FIXED_NAMES = frozenset(
    str(value).casefold()
    for split in (TRAIN_VARIANTS, VALIDATION_VARIANTS)
    for variants in split.values()
    for variant in variants
    for key, value in variant.items()
    if key not in {"host", "port", "message", "prefix", "start", "end"}
)


def _render_records(
    variants: dict[str, list[dict[str, object]]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for family, family_variants in variants.items():
        question = _ENV.get_template(f"{family}.question.j2")
        for language, suffix in _FAMILY_LANGUAGES[family]:
            answer = _ENV.get_template(f"{family}.{suffix}.j2")
            for variant in family_variants:
                output.append({
                    "context": [],
                    "question": question.render(language=language, **variant).strip(),
                    "answer": answer.render(**variant),
                    "epoch": -1,
                    "output_type": "code",
                })
    return output


def records(split: str) -> list[dict[str, object]]:
    if split not in {"train", "validation"}:
        raise ValueError("split must be train or validation")
    return _render_records(
        TRAIN_VARIANTS if split == "train" else VALIDATION_VARIANTS,
    )


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return _render_records(random_variants(seed, variants_per_family))


def main() -> None:
    rows = records("validation")
    VALIDATION_PATH.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} records to {VALIDATION_PATH}")


if __name__ == "__main__":
    main()
