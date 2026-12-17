#!/usr/bin/env python3
"""Eval runner — score ONE model endpoint on an eval dataset (absolute).

Reads a config.json (delivered to /amortized/config.json by the control plane):

    {
      "eval_data_path": "/amortized/work/eval_data/generated_data",
      "endpoints": {
        "model": {"base_url": "http://host:8000/v1", "model": "m",
                  "api_key_env": "EVAL_MODEL_API_KEY"},
        "judge": {"base_url": "...", "model": "...", "api_key_env": "EVAL_JUDGE_API_KEY"}
      },
      "rubric": [{"name": "accuracy", "description": "Facts match the reference"}],
      "max_samples": 0,  # 0 = evaluate all records
      "judge_max_samples": 0,  # 0 = judge all samples
      "temperature": 0.0,
      "output_dir": "/amortized/work/results"
    }

One model per eval job. The judge scores the model's response against the
reference on each rubric criterion on an absolute 0-10 scale (reported
normalized to 0-1), averaged over the dataset — NO pairwise win-rate
comparison. Job-health stats (error/empty rate, sample counts) are
computed structurally; the built-in scoring metrics exact_match and
format_validity were removed.

Dataset format: jsonl or parquet with a `messages` column (list of
{role, content} dicts). The trailing assistant message is held out as the
reference answer; the rest is the prompt.

Outputs metrics.json (aggregates) and results.jsonl (per-sample) to output_dir.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

MAX_PARALLEL = 16
REQUEST_TIMEOUT = 300.0
MAX_RETRIES = 3
# Distinct param adaptations allowed per request: a reasoning model can reject BOTH a non-default
# temperature AND max_tokens, in either order, so one adaptation isn't always enough.
MAX_PARAM_ADAPTATIONS = 2
SCORE_SCALE = 10  # judge scores each criterion 0..SCORE_SCALE; reported /SCALE
# A rubric of two or more criteria also reports their plain average, its main metric for Hub
# (and so the RHOAI dashboard's evaluation score). No criterion may take this name.
RUBRIC_AVERAGE = "rubric_average"
# Anthropic Messages API version header (stable); mirrors Data Designer's anthropic adapter.
ANTHROPIC_VERSION = "2023-06-01"


def load_records(eval_data_path: str) -> list[dict[str, Any]]:
    files: list[str] = [eval_data_path] if Path(eval_data_path).is_file() else []
    for pattern in ("**/*.jsonl", "**/*.parquet"):
        files.extend(glob.glob(os.path.join(eval_data_path, pattern), recursive=True))
    files.sort()

    records: list[dict[str, Any]] = []
    for path in files:
        if path.endswith(".jsonl"):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        elif path.endswith(".parquet"):
            import pyarrow.parquet as pq

            table = pq.read_table(path)  # type: ignore[no-untyped-call]
            records.extend(table.to_pylist())

    if not records:
        raise SystemExit(f"No .jsonl or .parquet records found under {eval_data_path}")
    return records


def split_prompt_reference(record: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    messages = record.get("messages") or []
    messages = [m for m in messages if isinstance(m, dict) and m.get("content")]
    if not messages:
        raise ValueError("record has no non-empty messages")

    reference = ""
    prompt = messages
    if messages and messages[-1].get("role") == "assistant":
        reference = str(messages[-1].get("content", ""))
        prompt = messages[:-1]
    if not prompt:
        raise ValueError("record has no prompt messages after removing reference")
    return prompt, reference


def adapt_body_for_param_error(body: dict[str, Any], error_text: str) -> dict[str, Any] | None:
    """Adapt a chat-completions body after a provider 400 about unsupported params, so any
    model works WITHOUT hardcoding model families. Reasoning models require
    ``max_completion_tokens`` and reject a non-default ``temperature``. Returns a NEW body
    if something changed, else None. Error-driven: it reacts to what the provider actually
    rejected, so new/renamed model families need no code change here."""
    text = (error_text or "").lower()
    new = dict(body)
    changed = False
    if "max_completion_tokens" in text:
        # The provider wants max_completion_tokens (a reasoning model) — remap the token
        # param and drop temperature, which the same models reject.
        if "max_tokens" in new:
            new["max_completion_tokens"] = new.pop("max_tokens")
            changed = True
        if new.pop("temperature", None) is not None:
            changed = True
    elif "temperature" in text and "temperature" in new:
        new.pop("temperature")
        changed = True
    return new if changed else None


async def _post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    extract: Callable[[dict[str, Any]], str],
    label: str,
) -> str:
    """POST a chat/messages body with two independent retry budgets: up to MAX_RETRIES for
    transient failures, plus up to MAX_PARAM_ADAPTATIONS body adaptations when the provider 400s
    about an unsupported param (reasoning models want ``max_completion_tokens`` / reject a
    non-default ``temperature``; Anthropic models after Opus 4.6 reject ``temperature`` too). A
    model may reject more than one param in separate 400s, so more than one adaptation is allowed;
    the adaptation retries do NOT consume the transient budget, and ``adapt_body_for_param_error``
    returns None once nothing is left to change, so the loop is bounded."""
    body = dict(body)
    last_error: Exception | None = None
    adaptations = 0
    attempt = 0
    while attempt < MAX_RETRIES:
        try:
            resp = await client.post(url, json=body, headers=headers)
            # A 400 may be an unsupported-param complaint — adapt the body from the error text and
            # retry without hardcoding which models need it. Allow more than one adaptation (a model
            # can reject temperature AND the token param in separate 400s); each retry is free so a
            # transient failure beforehand can't swallow it.
            if resp.status_code == 400 and adaptations < MAX_PARAM_ADAPTATIONS:
                new_body = adapt_body_for_param_error(body, resp.text)
                if new_body is not None:
                    body = new_body
                    adaptations += 1
                    continue
            resp.raise_for_status()
            return extract(resp.json())
        except Exception as exc:
            last_error = exc
            await asyncio.sleep(2.0 * (attempt + 1))
        attempt += 1
    raise RuntimeError(f"endpoint {label}: {last_error}")


async def chat_completion(
    client: httpx.AsyncClient,
    endpoint: dict[str, Any],
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    api_key: str,
) -> str:
    url = endpoint["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    body: dict[str, Any] = {
        "model": endpoint["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    return await _post_with_retries(
        client,
        url,
        headers,
        body,
        extract=lambda data: str(data["choices"][0]["message"]["content"] or ""),
        label=endpoint["model"],
    )


async def anthropic_messages(
    client: httpx.AsyncClient,
    endpoint: dict[str, Any],
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    api_key: str,
) -> str:
    """Call Anthropic's native Messages API — the paradigm Data Designer uses for
    provider_type 'anthropic', so an Anthropic judge/model works identically to the SDG
    teacher. OpenAI-style messages are adapted: `system` turns are hoisted into the
    top-level ``system`` field; the rest stay as user/assistant turns. ``temperature`` is sent
    but adapted away on a 400 — models after Opus 4.6 reject a non-default value."""
    base = endpoint["base_url"].rstrip("/")
    url = base + ("/messages" if base.endswith("/v1") else "/v1/messages")
    headers = {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    system = "\n\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
    turns = [
        {"role": m["role"], "content": str(m.get("content", ""))}
        for m in messages
        if m.get("role") in ("user", "assistant")
    ]
    body: dict[str, Any] = {
        "model": endpoint["model"],
        "max_tokens": max_tokens,
        "messages": turns,
        "temperature": temperature,
    }
    if system:
        body["system"] = system

    def _extract(data: dict[str, Any]) -> str:
        parts = data.get("content") or []
        return "\n".join(
            str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("type") == "text"
        )

    return await _post_with_retries(
        client, url, headers, body, extract=_extract, label=endpoint["model"]
    )


async def call_model(
    client: httpx.AsyncClient,
    endpoint: dict[str, Any],
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    api_key: str,
) -> str:
    """Dispatch to the provider's calling paradigm — Anthropic Messages for
    provider_type 'anthropic', OpenAI chat/completions otherwise (openai + any
    OpenAI-compatible endpoint, e.g. MaaS/vLLM) — so the eval runner supports exactly
    the providers Data Designer (the SDG teacher) does."""
    if endpoint.get("provider_type") == "anthropic":
        return await anthropic_messages(
            client,
            endpoint,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
        )
    return await chat_completion(
        client,
        endpoint,
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )


async def eval_endpoint(
    client: httpx.AsyncClient,
    endpoint: dict[str, Any],
    samples: list[dict[str, Any]],
    api_key: str,
    temperature: float,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(MAX_PARALLEL)

    async def run_one(sample: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            try:
                output = await call_model(
                    client,
                    endpoint,
                    sample["prompt"],
                    temperature=temperature,
                    max_tokens=4096,
                    api_key=api_key,
                )
                return {"output": output, "error": ""}
            except Exception as exc:
                return {"output": "", "error": str(exc)}

    return list(await asyncio.gather(*(run_one(s) for s in samples)))


SCORE_SYSTEM_PROMPT = f"""\
You are an impartial judge scoring a single candidate response against a \
reference (gold) answer.
Given the task prompt, the reference answer, the candidate response, and a \
list of evaluation criteria, score the candidate on EACH criterion from 0 to \
{SCORE_SCALE}, where 0 means the criterion is not met at all (wrong, missing, \
or contradicts the reference) and {SCORE_SCALE} means it is fully met (matches \
the reference in correctness and completeness).
Judge only against the reference; do not reward style beyond what the \
criterion asks. Respond with ONLY a JSON object mapping every criterion name \
to an integer 0-{SCORE_SCALE}, e.g. {{"accuracy": 8, "reasoning_quality": 5}}.
"""


def parse_scores(raw: str, criteria: list[str]) -> dict[str, float | None]:
    """Extract per-criterion 0..SCORE_SCALE scores from a judge response.

    Missing/unparseable criteria default to None so a partial judge response
    never crashes aggregation.
    """
    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0)) if match else {}
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    scores: dict[str, float | None] = {}
    for criterion in criteria:
        value = data.get(criterion)
        try:
            if value is None:
                raise ValueError("Missing judge score")
            num = float(value)
        except (TypeError, ValueError):
            scores[criterion] = None
            continue
        num = max(0.0, min(float(SCORE_SCALE), num))
        scores[criterion] = num
    return scores


async def score_one(
    client: httpx.AsyncClient,
    judge: dict[str, Any],
    api_key: str,
    prompt: list[dict[str, str]],
    reference: str,
    output: str,
    rubric: list[dict[str, str]],
) -> dict[str, float | None]:
    """Score one response against the reference on each rubric criterion."""
    lines = "\n".join(f"- {c['name']}: {c.get('description', '')}" for c in rubric)
    user_content = (
        f"## Task prompt\n{json.dumps(prompt)}\n\n"
        f"## Reference answer\n{reference}\n\n"
        f"## Evaluation criteria\n{lines}\n\n"
        f"## Candidate response\n{output or '(empty)'}\n\n"
        f"Score the candidate on each criterion from 0 to {SCORE_SCALE}."
    )
    names = [c["name"] for c in rubric]
    try:
        raw = await call_model(
            client,
            judge,
            [
                {"role": "system", "content": SCORE_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            max_tokens=1024,
            api_key=api_key,
        )
        return parse_scores(raw, names)
    except Exception:
        return {name: None for name in names}


def structural_metrics(
    outputs: list[str],
    references: list[str],
    errors: list[str],
) -> dict[str, Any]:
    """Job-health stats only — scoring is done by the LLM judge against
    the rubric criteria (exact_match/format_validity were removed)."""
    n = len(outputs)
    succeeded = [i for i in range(n) if not errors[i]]
    empty = sum(1 for i in succeeded if not outputs[i].strip())

    return {
        "num_samples": n,
        "num_succeeded": len(succeeded),
        "error_rate": round(1 - len(succeeded) / n, 4) if n else 1.0,
        "empty_rate": round(empty / len(succeeded), 4) if succeeded else 1.0,
    }


def mostly_failed(stats: dict[str, Any] | None) -> bool:
    """More than half the calls failed. Decided from the counts, since the rounded
    rate reads 0.5 at 5001 failures out of 10001."""
    if not stats:
        return False
    return bool(stats["error_rate"] > 0.5 or 2 * stats["num_succeeded"] < stats["num_samples"])


async def run(config: dict[str, Any]) -> dict[str, Any]:
    endpoints = config["endpoints"]
    # 0 = evaluate every record in the dataset (the default); a positive
    # value bounds generation cost/latency for large datasets.
    max_samples = int(config.get("max_samples", 0))
    # 0 = judge every sample (the default); a positive value caps judge
    # cost/latency for large evals.
    judge_max_samples = int(config.get("judge_max_samples", 0))
    temperature = float(config.get("temperature", 0.0))
    output_dir = Path(config.get("output_dir", "/amortized/work/results"))
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(config["eval_data_path"])
    samples: list[dict[str, Any]] = []
    skipped = 0
    for record in records:
        if max_samples > 0 and len(samples) >= max_samples:
            break
        try:
            definition = config.get("evaluation") or {}
            column = definition.get("input_column", "messages")
            mapped = dict(record)
            if column != "messages":
                value = record.get(column)
                mapped["messages"] = (
                    value
                    if isinstance(value, list)
                    else [{"role": "user", "content": str(value or "")}]
                )
            reference_column = definition.get("reference_column")
            if reference_column:
                if reference_column not in record:
                    raise ValueError("Missing reference column")
                # Still remove a trailing assistant answer before target inference.
                prompt, _ = split_prompt_reference(mapped)
                value = record[reference_column]
                reference = value if isinstance(value, str) else json.dumps(value)
            else:
                prompt, reference = split_prompt_reference(mapped)
        except ValueError:
            skipped += 1
            continue
        samples.append({"prompt": prompt, "reference": reference})
    if not samples:
        raise SystemExit("No usable samples (records missing 'messages' column?)")

    api_keys = {
        name: os.environ.get(ep.get("api_key_env", ""), "") for name, ep in endpoints.items()
    }

    results: dict[str, Any] = {"num_records": len(records), "num_skipped": skipped}

    async with httpx.AsyncClient(timeout=httpx.Timeout(REQUEST_TIMEOUT)) as client:
        raw = await eval_endpoint(
            client, endpoints["model"], samples, api_keys.get("model", ""), temperature
        )
        outputs = [r["output"] for r in raw]
        results["model"] = structural_metrics(
            outputs,
            [s["reference"] for s in samples],
            [r["error"] for r in raw],
        )

        # Absolute per-criterion scoring against the reference (no pairing).
        rubric = [c for c in (config.get("rubric") or []) if isinstance(c, dict) and c.get("name")]
        sample_scores: list[dict[str, float | None]] = [{} for _ in samples]
        if "judge" in endpoints and rubric:
            semaphore = asyncio.Semaphore(MAX_PARALLEL)

            async def score_idx(idx: int) -> tuple[int, dict[str, float | None]]:
                async with semaphore:
                    s = await score_one(
                        client,
                        endpoints["judge"],
                        api_keys.get("judge", ""),
                        samples[idx]["prompt"],
                        samples[idx]["reference"],
                        outputs[idx],
                        rubric,
                    )
                    return idx, s

            limit = len(samples) if judge_max_samples <= 0 else min(judge_max_samples, len(samples))
            scorable = [
                i for i in range(limit) if samples[i]["reference"].strip() and not raw[i]["error"]
            ]
            scored = await asyncio.gather(*(score_idx(i) for i in scorable))
            for idx, s in scored:
                sample_scores[idx] = s

            scores_out: dict[str, float | None] = {}
            scores_n: dict[str, int] = {}
            for c in rubric:
                name = c["name"]
                vals = [v for i in scorable if (v := sample_scores[i].get(name)) is not None]
                scores_n[name] = len(vals)
                scores_out[name] = round(sum(vals) / len(vals) / SCORE_SCALE, 4) if vals else None
            # Only over a complete rubric: an average of the criteria that happened to score
            # would pass for the whole rubric.
            item_scores = [scores_out[c["name"]] for c in rubric]
            if len(rubric) >= 2 and all(s is not None for s in item_scores):
                scores_out[RUBRIC_AVERAGE] = round(
                    sum(s for s in item_scores if s is not None) / len(item_scores), 4
                )
                scores_n[RUBRIC_AVERAGE] = min(scores_n[c["name"]] for c in rubric)
            results["scores"] = scores_out
            results["scores_n"] = scores_n
            results["num_scored"] = len(scorable)
            # A judged sample fails when the judge gave no score at all: the call errored, or
            # its reply had none.
            judged = sum(
                1 for i in scorable if any(v is not None for v in sample_scores[i].values())
            )
            results["judge"] = {
                "num_samples": len(scorable),
                "num_succeeded": judged,
                "error_rate": round(1 - judged / len(scorable), 4) if scorable else 0.0,
            }

    rows = []
    for i, sample in enumerate(samples):
        rows.append(
            {
                "sample_index": i,
                "prompt": sample["prompt"],
                "reference": sample["reference"],
                "output": outputs[i],
                "scores": sample_scores[i],
                "error": raw[i]["error"],
            }
        )
    metadata = results.setdefault("metric_metadata", {})
    for criterion in config.get("rubric") or []:
        name = criterion["name"]
        metadata[name] = {
            "unit": "fraction",
            "direction": "higher",
            "range": [0, 1],
            "num_samples": results.get("scores_n", {}).get(name, 0),
            "num_invalid": results.get("num_scored", 0) - results.get("scores_n", {}).get(name, 0),
            "scorer_id": "rubric_judge",
            "scorer_version": "1",
        }
    if RUBRIC_AVERAGE in (results.get("scores") or {}):
        counted = results["scores_n"][RUBRIC_AVERAGE]
        metadata[RUBRIC_AVERAGE] = {
            "unit": "fraction",
            "direction": "higher",
            "range": [0, 1],
            "num_samples": counted,
            "num_invalid": results.get("num_scored", 0) - counted,
            "scorer_id": "rubric_average",
            "scorer_version": "1",
        }
    with open(output_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    summary = {"results": results}
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to config.json")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)

    summary = asyncio.run(run(config))

    # Hard-fail if the model or the judge mostly errored — metrics would be meaningless
    if mostly_failed(summary["results"]["model"]):
        raise SystemExit(
            f"model errored on {summary['results']['model']['error_rate']:.0%} of samples"
        )
    judge = summary["results"].get("judge")
    if mostly_failed(judge):
        raise SystemExit(f"judge gave no score for {judge['error_rate']:.0%} of judged samples")


if __name__ == "__main__":
    main()
