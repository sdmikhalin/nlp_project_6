"""Build the frozen BFCL evaluation split and load the pinned Python AST scorer."""

import ast
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter
from enum import Enum
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

from jsonschema import Draft202012Validator

ROOT = Path(os.environ.get("QWEN_RUN_DIR", "runs"))
CACHE = ROOT / "bfcl_source"
CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple")
SEED = 2026
COMMIT = "f7cf7359b7ac615a0b294831c5ba2bc95ee4a000"
BASE = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{COMMIT}/berkeley-function-call-leaderboard/bfcl_eval/"
HASHES = {
    "data/BFCL_v4_parallel.json": "19f51a82eff42e5d62541aa500115a056eb78f437c2ba1f10415fd7c8e5dda84",
    "data/possible_answer/BFCL_v4_parallel.json": "8a6aa19c1adddc6a5a2f7e40f9dbf30cc7e95815e7b830c90589ab318229e0f0",
    "data/BFCL_v4_parallel_multiple.json": "8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579",
    "data/possible_answer/BFCL_v4_parallel_multiple.json": "5ebf24f458c1f16300c05505d83d6f0a1b68b79be273a033febd0d4f840507e3",
    "data/BFCL_v4_simple_python.json": "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991",
    "data/possible_answer/BFCL_v4_simple_python.json": "90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc",
    "data/BFCL_v4_multiple.json": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    "data/possible_answer/BFCL_v4_multiple.json": "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
    "eval_checker/ast_eval/ast_checker.py": "2aae7a68461a8f76c0be3894c8901b66b56967a1989d3ab066051e3fb97f1538",
}


def source(path):
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / path.replace("/", "_")
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == HASHES[path]:
        return dest.read_text(encoding="utf-8")
    with urlopen(BASE + path, timeout=60) as response:
        data = response.read()
    assert hashlib.sha256(data).hexdigest() == HASHES[path], f"SHA-256 mismatch: {path}"
    dest.write_bytes(data)
    return data.decode("utf-8")


class Language(Enum):
    PYTHON = "python"
    JAVA = "java"
    JAVASCRIPT = "javascript"


@lru_cache(maxsize=1)
def load_checker():
    checker_path = "eval_checker/ast_eval/ast_checker.py"
    tree = ast.parse(source(checker_path))
    tree.body = [
        node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    checker = {
        "re": re,
        "Language": Language,
        "MODEL_CONFIG_MAPPING": {
            "qwen-local": SimpleNamespace(underscore_to_dot=False)
        },
    }
    exec(compile(tree, checker_path, "exec"), checker)
    return checker["ast_checker"]


def read_rows(path):
    return [json.loads(line) for line in source(path).splitlines() if line.strip()]


def make_split():
    tasks = []
    pilot_ids = set()
    for category in CATEGORIES:
        questions = read_rows(f"data/BFCL_v4_{category}.json")
        answers = {
            r["id"]: r["ground_truth"]
            for r in read_rows(f"data/possible_answer/BFCL_v4_{category}.json")
        }
        if category in ("simple_python", "multiple"):
            pilot_ids.update(t["id"] for t in random.Random(42).sample(questions, 10))
        pool = [t for t in questions if t["id"] not in pilot_ids]
        selected = random.Random(f"{SEED}-{category}").sample(pool, 12)
        for i, task in enumerate(selected):
            assert len(task["question"]) == 1 and answers[task["id"]]
            tasks.append(
                dict(
                    task,
                    category=category,
                    stage=1 if i < 6 else 2,
                    gold=answers[task["id"]],
                )
            )
    assert len({t["id"] for t in tasks}) == 48 and len(pilot_ids) == 20
    assert not pilot_ids.intersection(t["id"] for t in tasks)
    return tasks, sorted(pilot_ids)


SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "arguments": {"type": "object", "additionalProperties": True},
        },
        "additionalProperties": False,
        "required": ["name", "arguments"],
    },
}
validator = Draft202012Validator(SCHEMA)


def reject_constant(token):
    raise ValueError(f"Invalid JSON number: {token}")


def parse_calls(raw):
    try:
        calls = json.loads(raw, parse_constant=reject_constant)
        if validator.is_valid(calls):
            return calls
    except ValueError:
        pass
    return None


def check_calls(task, calls):
    converted = [{c["name"]: c["arguments"]} for c in calls]
    return load_checker()(
        task["function"],
        converted,
        task["gold"],
        Language.PYTHON,
        task["category"],
        "qwen-local",
    )


def grade(task, raw, finish):
    calls = parse_calls(raw)
    valid = calls is not None
    strict = False
    fence_only = False
    detail = ""
    if valid:
        verdict = check_calls(task, calls)
        strict = verdict["valid"]
        detail = json.dumps(verdict.get("error", []), ensure_ascii=False)
        if strict:
            label = "correct"
        elif len(calls) != len(task["gold"]):
            label = "call_count"
        elif Counter(c["name"] for c in calls) != Counter(
            next(iter(g)) for g in task["gold"]
        ):
            label = "tool_selection"
        else:
            label = "arguments"
    else:
        match = re.fullmatch(
            r"```(?:json)?\s*\n(.*?)\n\s*```", raw.strip(), flags=re.I | re.S
        )
        fixed = parse_calls(match.group(1)) if match else None
        fence_only = fixed is not None and check_calls(task, fixed)["valid"]
        label = (
            "format_only_fence"
            if fence_only
            else ("truncated" if finish == "limit" else "invalid_format_unresolved")
        )
    return dict(
        schema_valid=valid,
        correct=strict,
        format_only_fence=fence_only,
        label=label,
        detail=detail,
    )


test_task = {
    "category": "simple_python",
    "function": [
        {
            "name": "get_time",
            "parameters": {
                "required": ["city"],
                "properties": {"city": {"type": "string"}},
            },
        }
    ],
    "gold": [{"get_time": {"city": ["Tokyo"]}}],
}
tokyo = '[{"name":"get_time","arguments":{"city":"Tokyo"}}]'


def example_arguments(options):
    result = {}
    for key, candidates in options.items():
        values = [value for value in candidates if value != ""]
        if values:
            value = values[0]
            if isinstance(value, dict):
                value = example_arguments(value)
            elif isinstance(value, list):
                value = [
                    example_arguments(v) if isinstance(v, dict) else v for v in value
                ]
            result[key] = value
    return result


def verify_reference_calls(tasks):
    for t in tasks:
        calls = []
        for expected in t["gold"]:
            name, options = next(iter(expected.items()))
            args = example_arguments(options)
            calls.append({"name": name, "arguments": args})
        assert check_calls(t, calls)["valid"], t["id"]
        if len(calls) > 1:
            assert check_calls(t, calls[::-1])["valid"], t["id"]
            assert grade(t, json.dumps(calls[:-1]), "eos")["label"] == "call_count"


if __name__ == "__main__":
    tasks, pilot = make_split()
    verify_reference_calls(tasks)
    manifest = {
        "pilot_ids": pilot,
        "evaluation": [{k: t[k] for k in ("id", "category", "stage")} for t in tasks],
    }
    reference = Path(__file__).with_name("split_ids.json")
    if manifest != json.loads(reference.read_text()):
        raise ValueError("The regenerated split differs from split_ids.json.")
    print("Verified 48 evaluation IDs, 20 disjoint pilot IDs and reference calls.")
    lookup = {task["id"]: task for task in tasks}
    cases_file = Path(__file__).with_name("results") / "size_cases.csv"
    with cases_file.open(encoding="utf-8", newline="") as stream:
        cases = list(csv.DictReader(stream))
    for case in cases:
        for column, passing in (("small_raw", "lost"), ("large_raw", "gained")):
            result = grade(lookup[case["id"]], case[column], "eos")
            if result["correct"] != (case["change"] == passing):
                raise ValueError(f"Case disagrees with exported direction: {case['id']}")
    print(f"Verified both calls in {len(cases)} adjacent-size comparisons.")
