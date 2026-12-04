"""Run a pinned Eval Hub adapter's main.py with overall_score set to the catalog's metric.

Provider entrypoint: python -c "$AMORTIZED_ADAPTER_LAUNCHER" /path/to/main.py

The TrustyAI lm-eval and LightEval adapters report the first metric they collect as
overall_score, and that value reaches their log, MLflow and the additional_info they send
to Hub. Hub, the Eval Hub SDK and Amortized score a benchmark by the metric named in the
job spec's primary_score, matched by exact name. This loads main.py, makes overall_score
that metric's value (none when the adapter did not report it), then runs main.py's main().

The LightEval adapter runs `python lighteval_logprob_patch.py endpoint litellm ...` as a
child process, and that child is started through LIGHTEVAL_CHILD instead. LightEval 0.13.0
sends max_tokens and max_completion_tokens in every generation request, and OpenAI-style
APIs reject the pair (HTTP 400); the child drops max_tokens when max_completion_tokens is
set, which vLLM already prefers. LightEval scores a request that failed every retry as an
empty answer and exits 0, so when no generation request succeeded the child fails and the
job reports why instead of a score of 0.
"""

import importlib.util
import json
import os
import subprocess
import sys

from evalhub.adapter import FrameworkAdapter

path = os.path.abspath(sys.argv[1])
with open(os.getenv("EVALHUB_JOB_SPEC_PATH", "/meta/job.json")) as spec_file:
    metric = (json.load(spec_file).get("primary_score") or {}).get("metric") or ""
sys.argv = [path]
sys.path[0] = os.path.dirname(path)  # as when Python runs main.py itself
spec = importlib.util.spec_from_file_location("adapter_main", path)
assert spec is not None and spec.loader is not None
adapter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = adapter
spec.loader.exec_module(adapter)


FAILED = "AMORTIZED_LIGHTEVAL_FAILED: "
LIGHTEVAL_CHILD = f"FAILED = {FAILED!r}\n" + r'''
import os
import runpy
import sys
import threading

import litellm

completion = litellm.completion
lock = threading.Lock()
sent, ok, first_error = 0, 0, ""


def fixed_completion(*args, **kwargs):
    global sent, ok, first_error
    if kwargs.get("max_completion_tokens") is not None:
        kwargs.pop("max_tokens", None)
    with lock:
        sent += 1
    try:
        response = completion(*args, **kwargs)
    except Exception as e:
        with lock:
            first_error = first_error or f"{type(e).__name__}: {e}"[:500]
        raise
    with lock:
        ok += 1
    return response


litellm.completion = fixed_completion
script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(script)  # as when Python runs the script itself
code = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as e:
    code = e.code
if code in (0, None) and sent and not ok:
    print(f"{FAILED}all {sent} LightEval generation requests failed, so the benchmark has "
          f"no score. First error: {first_error}", file=sys.stderr)
    code = 3
sys.exit(code)
'''


def lighteval_child(run):
    def run_with_child(cmd, *args, **kwargs):
        if not (
            isinstance(cmd, list)
            and len(cmd) > 3
            and cmd[0] == "python"
            and os.path.basename(cmd[1]) == "lighteval_logprob_patch.py"
            and cmd[2:4] == ["endpoint", "litellm"]
        ):
            return run(cmd, *args, **kwargs)
        done = run([cmd[0], "-c", LIGHTEVAL_CHILD, *cmd[1:]], *args, **kwargs)
        err = done.stderr or ""
        failed = [line[len(FAILED) :] for line in err.splitlines() if line.startswith(FAILED)]
        if done.returncode and failed:
            # The adapter logs the child's output only when the child succeeds.
            for text, stream in ((done.stdout, sys.stdout), (err, sys.stderr)):
                if text:
                    print(text, file=stream, end="" if text.endswith("\n") else "\n", flush=True)
            raise RuntimeError(failed[-1])
        return done

    return run_with_child


class AdapterSubprocess:
    """The adapter's `subprocess` module, with run() starting LightEval through the child."""

    run = staticmethod(lighteval_child(subprocess.run))

    def __getattr__(self, name):
        return getattr(subprocess, name)


def primary(results):
    value = next((r.metric_value for r in results if r.metric_name == metric), None)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def scored(run):
    def run_benchmark_job(self, config, callbacks):
        results = run(self, config, callbacks)
        results.overall_score = primary(results.results)
        # lm-eval keeps its additional_info in _run_info; LightEval puts it on the results.
        for info in (getattr(self, "_run_info", None), results.additional_info):
            if not isinstance(info, dict):
                continue
            if "primary_metric" in info:
                info["primary_metric"] = metric or None
            key = "alt_prompting" if info.get("alt_prompting_description") else "zero_shot"
            if key in info:
                info[key] = results.overall_score
        return results

    return run_benchmark_job


for value in list(vars(adapter).values()):
    if (
        isinstance(value, type)
        and issubclass(value, FrameworkAdapter)
        and value.__module__ == spec.name
    ):
        value.run_benchmark_job = scored(value.run_benchmark_job)
if getattr(adapter, "subprocess", None) is subprocess:
    adapter.subprocess = AdapterSubprocess()
sys.exit(adapter.main())
