"""Eval job builder — evaluate one model on an eval dataset.

Two modes:

- **Embedded serving** (the common path): the eval config names the model
  to evaluate (``training_job_id`` for a tuned model, or
  ``model_name_or_path`` for an HF id). The eval job pod serves the model
  itself — vLLM starts in the background, the script waits for the
  endpoint to become healthy, runs the eval against localhost, and
  exits. The serve lifetime is the eval lifetime: scores done → pod done.
  GPU allocation matches training jobs: the pod requests
  ``nvidia.com/gpu`` (``nproc_per_node``) and is bounded by the user's
  namespace quota — GPUs are assumed free, so no occupancy checking.
- **External endpoint**: ``endpoint`` names a provider (resolved to its URL
  + key env var), or a keyless OpenAI-compatible URL.
  CPU-only, no GPU.

Training Hub exports of VLM text backbones (e.g. Qwen3.5) carry a bare
text config that stock vLLM cannot serve; those are handled through
serve_vllm.py + patch_model_config.py (delivered as config files), same
as the removed standalone serve jobs did. LoRA runs merge their adapter
during training and export model/hf_format/ like full fine-tunes; older
LoRA runs exported only the PEFT adapter, which merge_lora.py merges into
the base model before serving.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
from typing import Any

import amortized.config as config_mod
from amortized.backends import Resources
from amortized.core.model_catalog import inject_enabled_provider_keys, resolve_provider
from amortized.core.model_endpoints import (
    ConfigError,
    ModelEndpoint,
    endpoint_with_credential,
    is_http_url,
    is_valid_http_url,
)
from amortized.jobs.base import JobBuildError, JobBuildResult
from amortized.jobs.common import resolve_training_model, set_mlflow_run_tag
from amortized.models import INLINE_API_KEY_ERROR

logger = logging.getLogger("amortized.jobs.eval")

DEFAULT_SERVE_PORT = 8000

_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")

# Model loading inside the eval pod can take several minutes on a shared
# GPU; the health-wait loop gives up after this many seconds.
SERVE_STARTUP_TIMEOUT = 900


def _endpoint_spec(config: dict[str, Any], key: str) -> dict[str, str]:
    endpoint = config.get(key)
    if not isinstance(endpoint, dict) or not endpoint.get("base_url") or not endpoint.get("model"):
        raise JobBuildError(f"{key}: base_url and model are required")
    if endpoint.get("api_key"):
        raise JobBuildError(f"{key}.api_key: {INLINE_API_KEY_ERROR}")
    base_url = str(endpoint["base_url"])
    # A base_url that names an enabled provider (e.g. "openai") resolves to its real
    # endpoint + its injected key env-var — the same catalog SDG uses — so the job
    # authenticates with the forwarded key (OPENAI_API_KEY, MAAS_API_KEY, ...). The
    # provider_type (openai|anthropic) selects the runner's calling paradigm so the judge
    # supports exactly what the SDG teacher does (incl. native Anthropic). Any other
    # base_url is a keyless URL: a model that needs a key comes from a provider configured
    # in Settings, so a key the server happens to forward is never sent to a URL the config
    # names.
    provider_type = "openai"
    env_name = ""
    provider = resolve_provider(base_url)
    if provider:
        base_url = provider.get("endpoint", base_url)
        provider_type = provider.get("provider_type") or "openai"
        env_name = provider.get("api_key", "")
    return {
        "base_url": base_url.rstrip("/"),
        "model": str(endpoint["model"]),
        "api_key_env": env_name,
        "provider_type": provider_type,
    }


def _external_model_key(config: dict[str, Any]) -> str | None:
    """Config key of the external model-under-test endpoint, or None when the eval serves its
    own model (a training job or HF model, and no explicit ``endpoint``)."""
    has_model_source = bool(
        str(config.get("training_job_id", "")).strip()
        or str(config.get("model_name_or_path", "")).strip()
    )
    if has_model_source and not config.get("endpoint"):
        return None
    if config.get("endpoint"):
        return "endpoint"
    return "endpoint_tuned" if config.get("endpoint_tuned") else "endpoint_base"


def model_checks(
    config: dict[str, Any], env: dict[str, str]
) -> tuple[list[ModelEndpoint], list[ConfigError]]:
    """The LLM endpoints this eval will call (judge, and an external model under test), with
    credentials resolved exactly as the job pod receives them: a provider's key from the
    forwarded server env plus every enabled provider's key; a literal URL gets none."""
    if config.get("eval_mode") == "classification":
        return [], []
    job_env = dict(env)
    inject_enabled_provider_keys(job_env)
    targets: list[tuple[str, str]] = []
    external_key = _external_model_key(config)
    if external_key:
        # build() calls this endpoint whether or not it is set.
        targets.append(("model under test", external_key))
    if config.get("judge") not in (None, {}):
        targets.append(("judge", "judge"))

    endpoints: list[ModelEndpoint] = []
    errors: list[ConfigError] = []
    for label, key in targets:
        endpoint_cfg = config.get(key)
        if not isinstance(endpoint_cfg, dict):
            # Reachable only via retry overrides; build() would reject it at dispatch.
            errors.append(
                ConfigError(label, "invalid_endpoint", f"{key}: base_url and model are required")
            )
            continue
        base_url = str(endpoint_cfg.get("base_url") or "")
        if not base_url or not endpoint_cfg.get("model"):
            # A create request can't get here (request validation needs both), but a retry's
            # overrides skip that validation; build() would reject this endpoint at dispatch,
            # so reject it now instead of queueing a job that can't run.
            errors.append(
                ConfigError(label, "invalid_endpoint", f"{key}: base_url and model are required")
            )
            continue
        if not is_http_url(base_url) and resolve_provider(base_url) is None:
            errors.append(
                ConfigError(
                    label,
                    "invalid_base_url",
                    # The value isn't echoed: a key pasted into the field would otherwise
                    # land in the agent's context and the chat.
                    f"{label}: base_url is neither an http(s) URL nor the name of a provider"
                    " configured on the server",
                )
            )
            continue
        if is_http_url(base_url) and not is_valid_http_url(base_url):
            errors.append(
                ConfigError(
                    label,
                    "invalid_base_url",
                    f"{label}: base_url is not a valid URL (check the host and port)",
                )
            )
            continue
        try:
            spec = _endpoint_spec({key: endpoint_cfg}, key)
        except JobBuildError as exc:  # e.g. an inline api_key — rejected, never probed
            errors.append(ConfigError(label, "invalid_endpoint", str(exc)))
            continue
        endpoints.append(
            endpoint_with_credential(
                label,
                spec["base_url"],
                spec["model"],
                spec["provider_type"],
                spec["api_key_env"],
                job_env,
            )
        )
    return endpoints, errors


def _resolve_named_model(config: dict[str, Any]) -> tuple[str, str, list[str]]:
    """Resolve a model by HF hub id or local path (vLLM downloads if needed)."""
    model_name = str(config.get("model_name_or_path", "")).strip()
    if not model_name:
        raise JobBuildError(
            "eval jobs require one of: training_job_id (tuned model),"
            " model_name_or_path (HF model id), or endpoint (OpenAI-compatible URL)"
        )
    served_name = str(config.get("served_model_name", "")).strip() or model_name
    return served_name, model_name, []


async def _build_embedded_serving(
    config: dict[str, Any],
    env: dict[str, str],
) -> tuple[list[str], str, dict[str, Any]]:
    """Prepare embedded serving for the model named in the config.

    Returns (pre_commands, main_script, resolved_extras) where
    resolved_extras carries config fields to persist (served name, gpu
    count, utilization).
    """
    if config.get("training_job_id"):
        served_name, model_path, pre_commands = await resolve_training_model(config)
    else:
        served_name, model_path, pre_commands = _resolve_named_model(config)

    # Same GPU budget scheme as training jobs: the pod requests
    # nvidia.com/gpu and the namespace ResourceQuota bounds it. GPUs are
    # assumed free, so nothing is pinned or occupancy-checked here.
    gpus = int(config.get("nproc_per_node", 1))

    # $SERVE_MODEL_DIR is our own pre-command variable (find output, no
    # spaces) — shlex-quoting it would suppress expansion, so that exact
    # sentinel goes in raw. Everything else is user-provided and stays
    # quoted: a value starting with '$' (e.g. "$(rm -rf ~)") would
    # otherwise run as command substitution in the pod's shell.
    quoted_path = model_path if model_path == "$SERVE_MODEL_DIR" else shlex.quote(model_path)

    import contextlib as _cl

    explicit_util: float | None = None
    vllm_args = [str(a) for a in (config.get("vllm_args") or [])]
    for idx, extra in enumerate(vllm_args):
        if extra == "--gpu-memory-utilization" and idx + 1 < len(vllm_args):
            # Separate-token form: --gpu-memory-utilization 0.5
            with _cl.suppress(ValueError):
                explicit_util = float(vllm_args[idx + 1])
        elif extra.startswith("--gpu-memory-utilization"):
            # Equals form: --gpu-memory-utilization=0.5
            with _cl.suppress(ValueError):
                explicit_util = float(extra.split("=", 1)[-1].split()[-1])

    gpu_memory_utilization = explicit_util if explicit_util is not None else 0.9
    pre_commands.append(
        f"python3 /amortized/check_gpu_memory.py {quoted_path} {int(gpus)} {gpu_memory_utilization}"
    )

    port = int(config.get("port", DEFAULT_SERVE_PORT))
    serve_cmd = f"python3 /amortized/serve_vllm.py serve {quoted_path}"
    serve_cmd += f" --served-model-name {shlex.quote(served_name)}"
    serve_cmd += f" --port {int(port)}"
    serve_cmd += f" --gpu-memory-utilization {gpu_memory_utilization}"
    # Multi-GPU: shard the model across the pod's GPUs with tensor parallelism. Only
    # auto-set when the caller hasn't already set it in vllm_args — match the real flag
    # (--tensor-parallel-size / -tp), not a loose substring a model name could trip.
    caller_set_tp = any(
        a in ("--tensor-parallel-size", "-tp") or a.startswith(("--tensor-parallel-size=", "-tp="))
        for a in vllm_args
    )
    if gpus > 1 and not caller_set_tp:
        serve_cmd += f" --tensor-parallel-size {int(gpus)}"
    for extra in config.get("vllm_args", []) or []:
        if extra:
            serve_cmd += f" {shlex.quote(str(extra))}"

    # The eval stages are visible in the job logs (and the studio monitor
    # card parses the EVAL-STAGE markers to show where the job is). The
    # script is a sh brace group (see build) so a failed pre-command
    # aborts all of it, and it never ends in a bare `exit` so the
    # worker-appended post-command (results upload) runs on success.
    script = "\n".join(
        [
            'echo "=== EVAL-STAGE: serving ==="',
            f"{serve_cmd} &",
            "SERVE_PID=$!",
            'echo "=== EVAL-STAGE: waiting-for-endpoint ==="',
            # Fails fast when the server process dies (OOM) instead of
            # polling the full timeout.
            f"python3 /amortized/wait_for_endpoint.py {int(port)} $SERVE_PID"
            f" {SERVE_STARTUP_TIMEOUT}",
            "WAIT_RC=$?",
            'if [ "$WAIT_RC" -ne 0 ]; then',
            '  echo "=== EVAL-STAGE: serve-failed ==="',
            "  kill $SERVE_PID 2>/dev/null || true",
            "  wait $SERVE_PID 2>/dev/null || true",
            '  echo "eval aborted: the model server never became healthy"',
            "  exit 1",
            "fi",
            'echo "=== EVAL-STAGE: evaluating ==="',
            "python3 /app/run_eval.py --config /amortized/config.json",
            "EVAL_RC=$?",
            "kill $SERVE_PID 2>/dev/null || true",
            "wait $SERVE_PID 2>/dev/null || true",
            'if [ "$EVAL_RC" -ne 0 ]; then exit 1; fi',
        ]
    )

    extras = {
        "served_model_name": served_name,
        "port": port,
        "gpu_memory_utilization": gpu_memory_utilization,
        "gpus": gpus,
    }
    return pre_commands, script, extras


async def _classification_training_parent(training_job_id: str) -> tuple[str, dict[str, Any]]:
    """Resolve the MLflow run id and stored config of a completed training job."""
    from amortized.db.connection import get_pool
    from amortized.db.repository import Repository
    from amortized.models import JobStatus

    async with get_pool().acquire() as conn:
        parent = await Repository(conn).get_job(training_job_id)
    if not parent:
        raise JobBuildError(f"training_job_id {training_job_id!r} not found")
    if parent.get("type") != "training":
        raise JobBuildError(f"training_job_id {training_job_id!r} is not a training job")
    status = str(parent.get("status", "") or "")
    if status != JobStatus.succeeded.value:
        raise JobBuildError(
            f"training job {training_job_id[:8]} has not succeeded (status: "
            f"{status or 'unknown'}) — cannot evaluate its model"
        )
    run_id = str(parent.get("mlflow_run_id", "") or "")
    if not run_id:
        raise JobBuildError(f"training job {training_job_id[:8]} has no MLflow run")
    parent_config = parent.get("config") or {}
    if isinstance(parent_config, str):
        try:
            parent_config = json.loads(parent_config)
        except ValueError:
            parent_config = {}
    return run_id, parent_config if isinstance(parent_config, dict) else {}


async def _build_classification_eval(
    job: dict[str, Any],
    config: dict[str, Any],
    config_files: dict[str, str],
) -> JobBuildResult:
    """Evaluate an embedding classifier/router — no serving, no judge.

    Loads the tuned sentence-transformers model directly, splits the held-out
    labeled dataset into per-class anchors + query examples, routes each query
    to its nearest class, and reports accuracy / macro-F1 / confusion. Runs in
    the training image (which ships sentence-transformers).
    """
    # Runs in the training image (ships sentence-transformers + datasets + training_hub).
    pre_commands: list[str] = []

    # 1. Model to evaluate: a tuned model (training_job_id) or a base ST model.
    training_job_id = str(config.get("training_job_id", "")).strip()
    model_name_or_path = str(config.get("model_name_or_path", "")).strip()
    parent_config: dict[str, Any] = {}
    if training_job_id:
        run_id, parent_config = await _classification_training_parent(training_job_id)
        task = str(parent_config.get("task") or "sequence_classification")
        if task != "sequence_classification":
            # The API rejects this up front; guard here too (retries, direct worker paths).
            raise JobBuildError(
                f"training job {training_job_id[:8]} trained a {task} head; classification"
                " eval scores sequence-classification heads only"
            )
        local_dir = "/amortized/work/eval_model"
        pre_commands.append(
            f"mlflow artifacts download -r {shlex.quote(run_id)}"
            f" -a model -d {shlex.quote(local_dir)}"
        )
        model_path = f"{local_dir}/model"
    elif model_name_or_path:
        model_path = model_name_or_path  # base model baseline (HF id / local path)
    else:
        raise JobBuildError(
            "classification eval requires training_job_id (tuned model) or"
            " model_name_or_path (base model baseline)"
        )

    # 2. Held-out labeled dataset: eval_data_run_id when set, else the parent sdg/upload
    #    output that resolve_parent_artifacts put in eval_data_path.
    eval_data_path = config.get("eval_data_path", "")
    eval_data_run_id = str(config.get("eval_data_run_id", "") or "")
    if not eval_data_path and eval_data_run_id:
        local_dir = "/amortized/work/eval_data"
        pre_commands.append(
            f"mlflow artifacts download -r {shlex.quote(eval_data_run_id)}"
            f" -a generated_data -d {shlex.quote(local_dir)}"
        )
        eval_data_path = f"{local_dir}/generated_data"
    if not eval_data_path:
        raise JobBuildError(
            "classification eval requires parent_job_id (a completed SDG/upload"
            " job with a labeled dataset) or eval_data_run_id"
        )

    runner_config = {
        "model_path": model_path,
        "eval_data_path": eval_data_path,
        "text_column": config.get("text_column", "text"),
        "label_column": config.get("label_column", "label"),
        "class_labels": config.get("class_labels"),
        "anchors_per_class": int(config.get("anchors_per_class", 16)),
        "top_k": int(config.get("top_k", 3)),
        "tau": float(config.get("tau", 0.0)),
        "seed": int(config.get("seed", 42)),
        # Head path: score at the length the model trained at, and load a custom
        # architecture the way training did (its code ships with the saved model).
        "max_length": config.get("max_length") or parent_config.get("max_length"),
        "trust_remote_code": bool(parent_config.get("trust_remote_code")),
        "output_dir": "/amortized/work/results",
    }
    config_files["config.json"] = json.dumps(runner_config)
    with open(os.path.join(_ASSETS_DIR, "classify_eval.py")) as f:
        config_files["classify_eval.py"] = f.read()

    post_cmd = (
        "mlflow artifacts log-artifacts"
        " -l /amortized/work/results"
        " -r $MLFLOW_RUN_ID"
        " -a eval_results"
    )

    resolved_config = dict(config)
    resolved_config["eval_data_path"] = eval_data_path
    resolved_config["model_path"] = model_path

    return JobBuildResult(
        command=["python3", "/amortized/classify_eval.py", "--config", "/amortized/config.json"],
        config_files=config_files,
        pre_commands=pre_commands,
        post_commands=[post_cmd],
        # Classification eval encodes a small set on CPU by default; a decoder head (the API
        # stamps eval_on_gpu, matching estimate_gpu_demand) is too big for the CPU pod and
        # gets 1 GPU. nproc_per_node is documented as ignored here.
        resources=(
            Resources(gpus=1, cpus=4, memory_gb=32)
            if config.get("eval_on_gpu")
            else Resources(gpus=0, cpus=4, memory_gb=8)
        ),
        # Classification eval runs in the training image (sentence-transformers) — pin it with
        # training_image_tag (upstream lifecycle), not job_image_tag.
        image=config_mod.job_image("training", config_mod.settings.resolved_training_image_tag),
        resolved_config=resolved_config,
    )


async def build(
    job: dict[str, Any],
    config: dict[str, Any],
    config_files: dict[str, str],
) -> JobBuildResult:
    if config.get("eval_mode") == "classification":
        return await _build_classification_eval(job, config, config_files)

    env: dict[str, str] = {}
    # Forward every configured provider key into the job (same as SDG), so the
    # judge (and any external endpoint) can authenticate with OPENAI_API_KEY /
    # ANTHROPIC_API_KEY / ... regardless of which provider it uses.
    inject_enabled_provider_keys(env)

    # Generative eval job image — job_image_tag (default "latest") pins the amortized-CI job images
    # (eval, SDG, document); set it to a commit sha for a reproducible release, or leave "latest".
    image = config_mod.job_image("eval")

    # --- Model under evaluation: embedded serving or external endpoint ---
    external_key = _external_model_key(config)
    embedded = external_key is None

    if embedded:
        pre_commands, main_script, extras = await _build_embedded_serving(config, env)
        model_endpoint = {
            "base_url": f"http://localhost:{extras['port']}/v1",
            "model": extras["served_model_name"],
            "api_key_env": "EVAL_MODEL_API_KEY",
            # Embedded vLLM is OpenAI-compatible.
            "provider_type": "openai",
        }
        # GPU budget like a training job: the pod requests nvidia.com/gpu
        # and the namespace ResourceQuota bounds it.
        resources = Resources(gpus=int(extras.get("gpus", 1)), cpus=4, memory_gb=16)
        # The brace group makes the multi-line script a single compound
        # command — without it the worker's "pre && main" chain would only
        # guard the first line and a failed pre-check would not stop the
        # serve/eval lines below it.
        command: list[str] = ["sh", "-c", "{\n" + main_script + "\n}"]
        # serve_vllm.py / patch_model_config.py / merge_lora.py /
        # check_gpu_memory.py are shipped as config files (mounted at
        # /amortized) — same mechanism the standalone serve jobs used.
        for asset in (
            "serve_vllm.py",
            "patch_model_config.py",
            "merge_lora.py",
            "check_gpu_memory.py",
            "wait_for_endpoint.py",
        ):
            with open(os.path.join(_ASSETS_DIR, asset)) as f:
                config_files[asset] = f.read()
    else:
        model_key = external_key or "endpoint_base"
        model_endpoint = _endpoint_spec(config, model_key)
        pre_commands = []
        extras = {}
        resources = Resources(gpus=0, cpus=2, memory_gb=4)
        command = ["python3", "/app/run_eval.py", "--config", "/amortized/config.json"]

    endpoints = {"model": model_endpoint}

    rubric = [c for c in (config.get("rubric") or []) if isinstance(c, dict) and c.get("name")]
    judge_cfg = config.get("judge")
    if bool(rubric) and not judge_cfg:
        raise JobBuildError(
            "a judge endpoint is required to score a rubric — the eval config"
            " must set `judge` explicitly (there is no default judge)"
        )
    if judge_cfg:
        endpoints["judge"] = _endpoint_spec({"judge": judge_cfg}, "judge")

    eval_data_path = config.get("eval_data_path", "")
    eval_data_run_id = config.get("eval_data_run_id", "")
    if not eval_data_path and eval_data_run_id:
        local_dir = "/amortized/work/eval_data"
        pre_commands.append(
            f"mlflow artifacts download"
            f" -r {shlex.quote(eval_data_run_id)}"
            f" -a generated_data"
            f" -d {shlex.quote(local_dir)}"
        )
        eval_data_path = f"{local_dir}/generated_data"
    if not eval_data_path:
        raise JobBuildError(
            "eval jobs require either parent_job_id (a completed SDG/upload job"
            " with a dataset) or eval_data_run_id (an MLflow run with a"
            " generated_data artifact)"
        )

    runner_config = {
        "eval_data_path": eval_data_path,
        "endpoints": endpoints,
        "rubric": rubric,
        "max_samples": config.get("max_samples", 0),
        "judge_max_samples": config.get("judge_max_samples", 0),
        "temperature": config.get("temperature", 0.0),
        "evaluation": config.get("evaluation") or {},
        "output_dir": "/amortized/work/results",
    }
    config_files["config.json"] = json.dumps(runner_config)

    post_cmd = (
        "mlflow artifacts log-artifacts"
        " -l /amortized/work/results"
        " -r $MLFLOW_RUN_ID"
        " -a eval_results"
    )

    resolved_config = dict(config)
    resolved_config["eval_data_path"] = eval_data_path
    resolved_config.update(extras)

    return JobBuildResult(
        command=command,
        config_files=config_files,
        env=env,
        pre_commands=pre_commands,
        post_commands=[post_cmd],
        resources=resources,
        image=image,
        resolved_config=resolved_config,
    )


async def on_success(job: dict[str, Any], mlflow_run_id: str) -> None:
    job_config = job.get("config", {})
    if isinstance(job_config, str):
        job_config = json.loads(job_config)

    model_name = (
        job_config.get("served_model_name")
        or (job_config.get("endpoint") or {}).get("model", "")
        or (job_config.get("endpoint_tuned") or {}).get("model", "")
        or (job_config.get("endpoint_base") or {}).get("model", "")
    )
    if model_name:
        await set_mlflow_run_tag(mlflow_run_id, "eval_model", model_name)

    topic = job_config.get("topic", "")
    if topic:
        await set_mlflow_run_tag(mlflow_run_id, "eval_topic", topic)

    try:
        import amortized.config as config_mod
        from amortized.core.mlflow_client import MLflowClient

        tracking_uri = config_mod.settings.mlflow_tracking_uri
        if not tracking_uri:
            return
        client = MLflowClient(tracking_uri)
        metrics_text = await client.get_artifact_text(mlflow_run_id, "eval_results/metrics.json")
        if not metrics_text:
            return
        metrics = json.loads(metrics_text).get("results", {})

        model_metrics = metrics.get("model", {})
        for criterion, score in (metrics.get("scores") or {}).items():
            if score is not None:
                await set_mlflow_run_tag(mlflow_run_id, f"eval_score_{criterion}", str(score))
        num_samples = model_metrics.get("num_samples")
        if num_samples is not None:
            await set_mlflow_run_tag(mlflow_run_id, "num_samples", str(num_samples))
        # Classification eval: which path scored the model (head = held-out accuracy,
        # router = separability proxy) — the Evaluation tab groups on it.
        classifier_kind = metrics.get("classifier_kind")
        if classifier_kind in ("head", "router"):
            await set_mlflow_run_tag(mlflow_run_id, "eval_classifier_kind", classifier_kind)
        # Transparency: how many samples the judge actually scored and
        # which model judged — a partial judge run otherwise looks like a
        # full one in the comparison table.
        num_scored = metrics.get("num_scored")
        if num_scored is not None:
            await set_mlflow_run_tag(mlflow_run_id, "num_scored", str(num_scored))
        judge = job_config.get("judge") or {}
        judge_model = str(judge.get("model") or "")
        if judge_model:
            await set_mlflow_run_tag(mlflow_run_id, "judge_model", judge_model)
    except Exception:
        logger.debug("Failed to tag eval metrics on run %s", mlflow_run_id, exc_info=True)
