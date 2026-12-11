"""Run the two-stage Qwen3 experiment on a single NVIDIA GPU."""

import gc
import hashlib
import json
import platform
import time
from importlib.metadata import version

import torch
import xgrammar as xgr
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from xgrammar.contrib.hf import LogitsProcessor

from evaluation import (
    COMMIT,
    ROOT,
    SCHEMA,
    SEED,
    grade,
    make_split,
    parse_calls,
    test_task,
    tokyo,
    verify_reference_calls,
)
from exports import export_results

MODELS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
}
MODES = ("baseline", "constrained")
MAX_TOKENS = 512
PROFILE = "nf4"


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


SYSTEM = (
    "Return only a JSON array of tool calls, with no prose or Markdown. "
    "Each item has name (string) and arguments (object). Preserve the tool names exactly. "
    "Follow this schema: " + json.dumps(SCHEMA) + "\nAvailable tools: "
)


def row_path(rows, model_id, task, mode):
    return rows / f"{model_id.split('/')[-1]}_{task['id']}_{mode}.json"


def prepare_model(model_id, rev):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=rev)
    options = dict(
        torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    if PROFILE == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=rev, **options
    ).eval()
    stop = model.generation_config.eos_token_id
    eos = [stop] if isinstance(stop, int) else list(stop)
    info = xgr.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=model.config.vocab_size, stop_token_ids=eos
    )
    grammar = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(SCHEMA))
    for raw, complete in [(tokyo, True), (tokyo.split('"city"')[0], False)]:
        for end_id in eos:
            matcher = xgr.GrammarMatcher(grammar)
            assert matcher.accept_string(raw), "Grammar rejected the reference prefix."
            assert (
                matcher.accept_token(end_id) == complete
            ), "Unexpected end-token acceptance."
    return tokenizer, model, eos, grammar


def generate(bundle, tools, question_messages, mode):
    tokenizer, model, eos, grammar = bundle
    messages = [
        {"role": "system", "content": SYSTEM + json.dumps(tools, ensure_ascii=False)}
    ] + question_messages
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
        model.device
    )
    options = (
        {"logits_processor": [LogitsProcessor(grammar)]}
        if mode == "constrained"
        else {}
    )
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=MAX_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
            **options,
        )
    ids = output[0, inputs["input_ids"].shape[1] :].tolist()
    ended = bool(ids) and ids[-1] in eos
    raw = tokenizer.decode(
        ids[:-1] if ended else ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return dict(
        raw=raw,
        finish="eos" if ended else "limit",
        output_tokens=len(ids),
        seconds=round(time.monotonic() - start, 2),
    )


def run_model(model_id, rev, stage_tasks, rows, gpu):
    todo = [
        (t, m)
        for t in stage_tasks
        for m in MODES
        if not row_path(model_id, t, m).exists()
    ]
    if not todo:
        print(model_id, "complete")
        return
    bundle = prepare_model(model_id, rev)
    smoke = generate(
        bundle,
        test_task["function"],
        [{"role": "user", "content": "What is the local time in Tokyo?"}],
        "constrained",
    )
    print("Tokyo format check:", smoke, flush=True)
    if parse_calls(smoke["raw"]) is None:
        raise RuntimeError("The format check failed before evaluation.")
    for i, (t, mode) in enumerate(todo, 1):
        output = generate(bundle, t["function"], t["question"][0], mode)
        if (
            mode == "constrained"
            and output["finish"] == "eos"
            and parse_calls(output["raw"]) is None
        ):
            raise RuntimeError(
                f"Decoder terminated with invalid JSON for {t['id']}: {output!r}"
            )
        result = dict(
            id=t["id"],
            category=t["category"],
            stage=t["stage"],
            profile=PROFILE,
            model=model_id,
            mode=mode,
            **output,
            **grade(t, output["raw"], output["finish"]),
            gpu=gpu,
            revision=rev,
        )
        save_json(row_path(rows, model_id, t, mode), result)
        if i == 1 or i % 6 == 0 or i == len(todo):
            print(
                f"{model_id}: {i}/{len(todo)} | {t['id']} | {mode} | {result['seconds']} s",
                flush=True,
            )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Run inference in a CUDA environment.")
    tasks, pilot_ids = make_split()
    verify_reference_calls(tasks)
    env = {
        p: version(p)
        for p in (
            "torch",
            "transformers",
            "xgrammar",
            "jsonschema",
            "pandas",
            "accelerate",
            "bitsandbytes",
        )
    }
    env.update(python=platform.python_version(), gpu=torch.cuda.get_device_name(0))
    config = dict(
        models=MODELS,
        bfcl_commit=COMMIT,
        seed=SEED,
        tasks=[t["id"] for t in tasks],
        schema=SCHEMA,
        system=SYSTEM,
        max_new_tokens=MAX_TOKENS,
        thinking=False,
        do_sample=False,
        profile=PROFILE,
        compute="float16",
        double_quant=(PROFILE == "nf4"),
        pilot_excluded=sorted(pilot_ids),
        packages={
            k: env[k]
            for k in (
                "torch",
                "transformers",
                "xgrammar",
                "jsonschema",
                "accelerate",
                "bitsandbytes",
            )
        },
    )
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[
        :12
    ]
    OUT = ROOT / run_id
    ROWS = OUT / "responses"
    ROWS.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "config.json", config)
    save_json(OUT / "environment.json", env)
    for stage in (1, 2):
        batch = [t for t in tasks if t["stage"] == stage]
        for model_id, revision in MODELS.items():
            run_model(model_id, revision, batch, ROWS, env["gpu"])
            gc.collect()
            torch.cuda.empty_cache()
        export_results(
            [t for t in tasks if t["stage"] <= stage],
            "stage1" if stage == 1 else "full48",
            OUT,
            MODELS,
            MODES,
            lambda mid, t, mode: row_path(ROWS, mid, t, mode),
        )
    return OUT / "full48"


if __name__ == "__main__":
    main()
