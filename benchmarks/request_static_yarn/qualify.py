# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, black-box request-static YaRN smoke test for an isolated server."""

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

FACTORS = (1, 2, 4)
CASES = ((262144, 1, False), (262144, 1, True),
         (262145, 2, False), (524288, 2, True),
         (524289, 4, False), (1000000, 4, True))
METRIC = "vllm:request_static_yarn_factor_total"


def factor_counts(metrics):
    counts = {}
    for line in metrics.splitlines():
        if not line.startswith(METRIC + "{"):
            continue
        match = re.fullmatch(r"[^\{]+\{(.*)\}\s+(\S+)(?:\s+\d+)?", line)
        if match is None:
            raise ValueError("Malformed profile counter")
        label = re.search(r'(?:^|,)factor="([124])"(?:,|$)', match[1])
        value = float(match[2])
        if label is None or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid profile counter")
        if not value.is_integer():
            raise ValueError("Non-integer profile counter")
        factor = int(label[1])
        counts[factor] = counts.get(factor, 0) + int(value)
    if set(counts) != set(FACTORS):
        raise ValueError("Expected counters for all three factors (1, 2, 4)")
    return counts


def check_delta(before, after, factor):
    delta = {f: after[f] - before[f] for f in FACTORS}
    if any(v < 0 for v in delta.values()):
        raise ValueError("Profile counter reset during qualification")
    if any(v > int(f == factor) for f, v in delta.items()):
        raise ValueError(f"Unexpected profile counter delta: {delta}")
    return delta[factor] == 1


def make_prompt(tokens, length):
    if not tokens or length <= 0:
        raise ValueError("Nonempty token source and positive length required")
    return (tokens * ((length + len(tokens) - 1) // len(tokens)))[:length]


def check_usage(response, length, warm):
    usage = response["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if usage["prompt_tokens"] != length or usage["completion_tokens"] != 1:
        raise ValueError("Unexpected input/output token count")
    if response["choices"][0]["finish_reason"] != "stop":
        raise ValueError("Forced one-token completion did not stop")
    if type(cached) is not int or not 0 <= cached <= length:
        raise ValueError("Invalid cached-token count")
    if (cached > 0) != warm:
        raise ValueError(f"Cache isolation/reuse failure: warm={warm}, hit={cached}")
    return cached


class Server:
    def __init__(self, base_url, model, timeout):
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.model = model
        self.timeout = timeout

    def call(self, path, payload=None):
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("VLLM_API_KEY"):
            headers["Authorization"] = "Bearer " + key
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(self.base_url + path, data=data, headers=headers)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return response.read().decode()
        except HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} from {path}") from None

    def tokenize(self, text):
        result = json.loads(self.call("/tokenize", {
            "model": self.model, "prompt": text, "add_special_tokens": False,
        }))
        tokens = result["tokens"]
        if (not tokens or result["count"] != len(tokens)
                or any(type(t) is not int or t < 0 for t in tokens)):
            raise ValueError("Invalid tokenizer response")
        return tokens

    def counts(self):
        return factor_counts(self.call("/metrics"))

    def complete(self, prompt, total, stop_id, salt):
        return json.loads(self.call("/v1/completions", {
            "model": self.model, "prompt": prompt, "max_tokens": total-len(prompt),
            "add_special_tokens": False, "n": 1, "stream": False,
            "temperature": 0, "top_p": 1, "top_k": -1, "min_p": 0,
            "repetition_penalty": 1, "seed": 42, "min_tokens": 0,
            "ignore_eos": False, "allowed_token_ids": [stop_id],
            "stop_token_ids": [stop_id], "cache_salt": salt,
        }))


def probe(server, prompt, total, factor, warm, stop_id, salt):
    before = server.counts()
    started = time.monotonic()
    response = server.complete(prompt, total, stop_id, salt)
    elapsed = time.monotonic() - started
    cached = check_usage(response, len(prompt), warm)
    deadline = time.monotonic() + 30
    while not check_delta(before, server.counts(), factor):
        if time.monotonic() >= deadline:
            raise TimeoutError("Expected profile counter did not advance")
        time.sleep(0.2)
    return {"input_tokens": len(prompt), "total_budget": total,
            "factor": factor, "expected_warm": warm, "cached_tokens": cached,
            "request_seconds": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--engine-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-length", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--full-context", action="store_true")
    args = parser.parse_args()
    if not 0 < args.prompt_length < 262144 or args.timeout <= 0:
        parser.error("Invalid prompt length or timeout")
    server = Server(args.base_url, args.model, args.timeout)
    report = {"model": args.model, "model_revision": args.model_revision,
              "engine_revision": args.engine_revision, "passed": False,
              "full_context_requested": args.full_context, "cases": []}
    # Exclusive creation prevents overwriting previous evidence.
    with args.output.open("x", encoding="utf-8") as out:
        try:
            tokens = server.tokenize("An ordinary neutral test paragraph. ")
            stop_id = server.tokenize(" STOP")[0]
            prompt = make_prompt(tokens, args.prompt_length)
            report["prompt_sha256"] = hashlib.sha256(
                json.dumps(prompt, separators=(",", ":")).encode()
            ).hexdigest()
            salt = secrets.token_hex(32)
            for total, factor, warm in CASES:
                result = probe(server, prompt, total, factor, warm, stop_id, salt)
                report["cases"].append(result)
                print(result, flush=True)
            if args.full_context:
                result = probe(server, make_prompt(tokens, 999999), 1000000, 4,
                               False, stop_id, secrets.token_hex(32))
                report["cases"].append(result)
                print(result, flush=True)
            report["passed"] = True
        except Exception as exc:
            report["error"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            json.dump(report, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
