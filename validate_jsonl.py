"""Validate one JSON object per line against the repository's QA schemas."""

import argparse
import json
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError, validators
from referencing import Registry, Resource


ROOT = Path(__file__).resolve().parent
FORK_BLOCK = re.compile(r"<fork>(.*?)</fork>", re.DOTALL)
StrictValidator = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda checker, value: type(value) is int,
    ),
)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("qa", "score"))
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    schema = json.loads((ROOT / "schemas" / f"{args.kind}.schema.json").read_text(encoding="utf-8"))
    StrictValidator.check_schema(schema)
    qa_schema = json.loads((ROOT / "schemas" / "qa.schema.json").read_text(encoding="utf-8"))
    registry = Registry().with_resource(qa_schema["$id"], Resource.from_contents(qa_schema))
    validator = StrictValidator(schema, registry=registry)
    fork_validator = (
        StrictValidator({**schema, "$ref": "#/$defs/fork", "properties": {}})
        if args.kind == "qa" else None
    )
    count = 0
    failed = False
    for path in args.paths:
        try:
            with path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line, object_pairs_hook=unique_object)
                        validator.validate(record)
                        if fork_validator is not None and record["answer"].lstrip().startswith("<fork>"):
                            plan, join, trailing = record["answer"].partition("<join>")
                            tool = None
                            if not join and (match := re.search(r"<tool>(.*?)</tool>\s*$", plan, re.DOTALL)):
                                tool = json.loads(match[1], object_pairs_hook=unique_object)
                                if (
                                    not isinstance(tool, dict) or tool.keys() != {"name", "arguments"}
                                    or not isinstance(tool["name"], str) or not tool["name"]
                                    or not isinstance(tool["arguments"], dict)
                                ):
                                    raise ValueError("invalid tool request after fork")
                                plan = plan[:match.start()]
                            bodies = FORK_BLOCK.findall(plan)
                            if (
                                (not join and tool is None) or trailing.strip()
                                or not 1 <= len(bodies) <= 4 or (tool is not None and len(bodies) != 1)
                                or FORK_BLOCK.sub("", plan).strip(" .\t\r\n")
                            ):
                                raise ValueError("expected fork blocks followed by <join>, or one fork followed by a tool call")
                            for body in bodies:
                                fork_validator.validate(json.loads(body, object_pairs_hook=unique_object))
                    except (ValueError, ValidationError) as exc:
                        location = exc.json_path if isinstance(exc, ValidationError) else "$"
                        message = exc.message if isinstance(exc, ValidationError) else str(exc)
                        print(f"{path}:{number}: {location}: {message}", file=sys.stderr)
                        failed = True
                    else:
                        count += 1
        except (OSError, UnicodeError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            failed = True
    print(f"Validated {count} {args.kind} records.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
