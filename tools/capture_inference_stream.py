"""Records what a real inference server streams, for the tests of the parser (external inference plan, C1b).

    python -m tools.capture_inference_stream --server lmstudio --version 0.4.2 --model phi-4-mini \\
        --base-url http://127.0.0.1:1234/v1 [--cases plain,sum] [--extra '{"reasoning_effort": "none"}' --tag no-reasoning]

One file for each case, ``<server>-<version>-<model>-<case>[-<tag>].sse``: a first line with what was asked, as an SSE
comment, then the reply's bytes as they came. The prompts are fixed and made up, and the server's address isn't kept, so
a capture holds nothing about whoever made it. A file that seems to anyway is not written.
"""
from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

FOLDER = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "inference_streams"
HEADER = b": qube-capture "

CASES: dict[str, dict[str, Any]] = {
    "plain": {  # letters outside ASCII, and a usage chunk
        "messages": [{"role": "system", "content": "You answer in one short sentence."},
                     {"role": "user", "content": "Describe a café in Zürich. Use both of those words."}],
        "max_tokens": 1500, "stream_options": {"include_usage": True},
    },
    "sum": {  # short enough for a reasoning model to finish
        "messages": [{"role": "user", "content": "What is 2 + 3? Answer in one short sentence."}],
        "max_tokens": 1500,
    },
    "cut": {  # ends for length, for a reasoning model while it still reasons
        "messages": [{"role": "user", "content": "Count from one to fifty in words."}],
        "max_tokens": 16,
    },
}
_PRIVATE = re.compile(rb"/home/|/Users/|[A-Za-z]:\\+Users|[\w.%+-]+@[\w.-]+\.[a-z]{2,}|Bearer ")


def short_model_name(model: str) -> str:
    """llama-server names a model by its file's path, and others by ``publisher/name``: the last part, for a file's name."""
    return re.sub(r"[^A-Za-z0-9._]+", "-", re.split(r"[/\\]", model)[-1]).strip("-")


def capture(base_url: str, body: dict[str, Any], timeout: float = 600) -> tuple[int, str, bytes]:
    """Status, content type and the reply's bytes. ``http.client`` undoes the chunking and nothing else."""
    url = urlsplit(base_url)
    kind = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    connection = kind(url.hostname or "", url.port, timeout=timeout)
    try:
        connection.request("POST", f"{url.path.rstrip('/')}/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.headers.get("Content-Type", ""), response.read()
    finally:
        connection.close()


def write_capture(folder: Path, name: str, meta: dict[str, Any], raw: bytes) -> Path:
    data = HEADER + json.dumps(meta, ensure_ascii=False).encode() + b"\n\n" + raw
    found = _PRIVATE.search(data)
    if found:
        raise ValueError(f"{name}: not written, it may hold something private: {found.group()!r}")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.sse"
    path.write_bytes(data)
    return path


def read_capture(path: Path) -> tuple[dict[str, Any], bytes]:
    """What was asked, and the reply's bytes."""
    first, _blank, raw = path.read_bytes().partition(b"\n\n")
    if not first.startswith(HEADER):
        raise ValueError(f"{path.name} is not a capture")
    return json.loads(first[len(HEADER):]), raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True, help="lmstudio, ollama, llama-server, vllm …")
    parser.add_argument("--version", required=True)
    parser.add_argument("--model", required=True, help="the name the server lists")
    parser.add_argument("--base-url", required=True, help="up to and including /v1")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--extra", type=json.loads, default={}, help="more fields for the request, as JSON")
    parser.add_argument("--tag", default="", help="ends the files' names; for captures with --extra")
    parser.add_argument("--out", type=Path, default=FOLDER)
    args = parser.parse_args(argv)
    model = short_model_name(args.model)
    for case in args.cases.split(","):
        body = {"model": args.model, "stream": True, "temperature": 0, **CASES[case], **args.extra}
        status, content_type, raw = capture(args.base_url, body)
        if status != 200:
            print(f"{case}: HTTP {status}: {raw[:300].decode('utf-8', 'replace')}", file=sys.stderr)
            return 1
        meta = {"server": args.server, "version": args.version, "model": model, "case": case, "captured": date.today().isoformat(),
                "content_type": content_type, "request": {**body, "model": model}}
        name = "-".join(filter(None, (args.server, args.version, model, case, args.tag)))
        # A path in the model's name says where the owner keeps their files. JSON writes a backslash twice.
        raw = raw.replace(json.dumps(args.model)[1:-1].encode(), model.encode())
        path = write_capture(args.out, name, meta, raw)
        print(f"{path.name}: {len(raw):,} bytes, {content_type}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
