"""Generate curl and wget tool-reply QA records from Jinja2 templates.

Host and output-file names are resampled every epoch; status codes, byte
counts, and other numeric constants stay fixed so each record keeps its
original semantics. Names are shared across the context reply, question, and
answer via one variant dict per record.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, file_name

KINDS = (
    "curl_save_ok",
    "curl_save_404",
    "curl_save_dns",
    "curl_headers",
    "curl_headers_body",
    "curl_timeout",
    "curl_urlencode",
    "curl_redirect",
    "wget_save",
    "wget_spider_ok",
    "wget_spider_404",
    "wget_body",
    "wget_timeout",
    "wget_headers",
    "wget_rate",
)


def _host(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"host": file_name(rng, used, "com")}


def _host_out(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "host": file_name(rng, used, "com"),
        "out": file_name(rng, used, "html"),
    }


def _out(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"out": file_name(rng, used, "html")}


_SAMPLERS = {
    "curl_save_ok": _host_out,
    "curl_save_404": _host_out,
    "curl_save_dns": _host_out,
    "curl_headers": _host,
    "curl_headers_body": _host,
    "curl_timeout": _host,
    "curl_urlencode": _host,
    "curl_redirect": _host_out,
    "wget_save": _host_out,
    "wget_spider_ok": _host,
    "wget_spider_404": _host,
    "wget_body": _host,
    "wget_timeout": _host_out,
    "wget_headers": _host,
    "wget_rate": _out,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("reply_network/question.j2")
    answer = ENV.get_template("reply_network/answer.j2")
    context = ENV.get_template("reply_network/context.j2")
    rows: list[dict] = []
    for kind in KINDS:
        for _ in range(variants_per_family):
            variant = _SAMPLERS[kind](rng, used)
            rows.append({
                "context": [{
                    "type": "tool_reply",
                    "text": context.render(kind=kind, **variant),
                }],
                "question": question.render(kind=kind, **variant).strip(),
                "answer": answer.render(kind=kind, **variant).strip(),
                "epoch": -1,
                "output_type": "prose",
            })
    return rows
