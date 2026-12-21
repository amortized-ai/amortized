"""Job management endpoints."""

import hashlib
import json
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, datetime
from typing import Any

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, ValidationError

from amortized.api.job_admission import admit_job, check_models_or_raise
from amortized.core import lineage, mirror
from amortized.core.compute import get_backend
from amortized.core.jobs import (
    InvalidJobStateError,
    JobNotFoundError,
    deserialize_handle,
    gpu_budget_error,
    inline_credential_error,
)
from amortized.core.jobs import (
    cancel_job as core_cancel_job,
)
from amortized.core.jobs import (
    delete_job as core_delete_job,
)
from amortized.core.jobs import (
    get_job as core_get_job,
)
from amortized.core.jobs import (
    list_jobs as core_list_jobs,
)
from amortized.core.model_catalog import enabled_provider_defs, resolve_provider
from amortized.core.model_endpoints import CheckResult, is_valid_http_url
from amortized.core.placeholders import (
    PROMPT_ID_PREFIX,
    find_prompt_refs,
    is_placeholder,
    make_prompt_ref,
    prompt_ref_id,
    resolve_prompt_refs,
)
from amortized.db import get_db as _get_db
from amortized.db.connection import get_pool
from amortized.db.repository import Repository
from amortized.jobs.training import ALGO_ALIASES
from amortized.models import (
    BenchmarkView,
    ErrorResponse,
    EvalJobRequest,
    Job,
    JobStatus,
    JobType,
    ModelCheckResult,
    PromptView,
    SDGJobRequest,
    TrainingJobRequest,
    ValidatedJobConfig,
)
from amortized.worker import _resolve_mlflow_artifact_uri

logger = logging.getLogger("amortized.api.jobs")

router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


def _job_response(row: dict[str, Any]) -> Job:
    job = Job(**row).model_copy(deep=True)
    if job.type == JobType.eval:
        _strip_eval_api_keys(job)
    return job


# ---------------------------------------------------------------------------
# SDG error simplification
# ---------------------------------------------------------------------------

_COLUMN_TYPE_TO_CLASS = {
    "sampler": "SamplerColumnConfig",
    "llm-text": "LLMTextColumnConfig",
    "llm-code": "LLMCodeColumnConfig",
    "llm-judge": "LLMJudgeColumnConfig",
    "llm-structured": "LLMStructuredColumnConfig",
    "expression": "ExpressionColumnConfig",
    "validation": "ValidationColumnConfig",
    "seed-dataset": "SeedDatasetColumnConfig",
    "embedding": "EmbeddingColumnConfig",
    "image": "ImageColumnConfig",
    "custom": "CustomColumnConfig",
}


def _simplify_sdg_errors(
    exc: ValidationError | RequestValidationError,
    body: dict[str, Any],
) -> list[dict[str, str]]:
    """Filter Pydantic union errors to only the matching column type."""
    columns = body.get("columns", [])
    valid_types = sorted(_COLUMN_TYPE_TO_CLASS.keys())
    simplified: list[dict[str, str]] = []

    bad_col_types: list[tuple[int, str]] = []
    if isinstance(columns, list):
        for i, col in enumerate(columns):
            if isinstance(col, dict):
                ct = col.get("column_type", "")
                if ct and ct not in _COLUMN_TYPE_TO_CLASS:
                    bad_col_types.append((i, ct))
    if bad_col_types:
        for idx, ct in bad_col_types:
            simplified.append(
                {
                    "field": f"columns[{idx}].column_type",
                    "error": f"'{ct}' is not valid. Valid types: {valid_types}",
                }
            )
        return simplified

    for err in exc.errors():
        loc = tuple(err.get("loc", ()))
        if loc and loc[0] == "body":
            loc = loc[1:]

        if len(loc) >= 2 and loc[0] == "columns" and isinstance(loc[1], int):
            idx = loc[1]
            col = columns[idx] if idx < len(columns) else {}
            col_type = col.get("column_type", "")
            expected_cls = _COLUMN_TYPE_TO_CLASS.get(col_type, "")
            loc_str = str(loc[2]) if len(loc) > 2 else ""
            if expected_cls and expected_cls not in loc_str:
                continue
            field = str(loc[-1]) if len(loc) > 2 else ""
            path = f"columns[{idx}].{field}" if field else f"columns[{idx}]"
            simplified.append({"field": path, "error": err["msg"]})
        else:
            path = ".".join(str(part) for part in loc)
            simplified.append({"field": path, "error": err["msg"]})

    if not simplified:
        for err in exc.errors()[:5]:
            loc = tuple(err.get("loc", ()))
            if loc and loc[0] == "body":
                loc = loc[1:]
            path = ".".join(str(part) for part in loc)
            simplified.append({"field": path, "error": err["msg"]})

    return simplified


# ---------------------------------------------------------------------------
# Training data validation
# ---------------------------------------------------------------------------


async def _require_dependency_succeeded(
    repo: Repository,
    job_id: str,
    label: str,
    *,
    require_mlflow: bool = True,
) -> list[str]:
    """A referenced upstream job must exist, be ``succeeded``, and (optionally)
    have MLflow artifacts. Returns the error(s) for that reference, empty when OK.

    This is the fail-closed half of the dependency invariant: a downstream job
    cannot be created until every upstream job it references is terminal
    ``succeeded``. Shared by training and eval validation so every dependency
    (SDG dataset parent, the model under eval) is gated identically.
    """
    job = await repo.get_job(job_id)
    if job is None:
        return [f"{label}: job '{job_id}' not found"]
    status = job.get("status")
    if status != "succeeded":
        return [
            f"{label}: job '{job_id}' has status '{status}' — it must finish"
            " ('succeeded') before it can be used"
        ]
    if require_mlflow and not job.get("mlflow_run_id"):
        return [
            f"{label}: job '{job_id}' has no MLflow artifacts — it may not"
            " have finished producing its output"
        ]
    # A preview SDG run succeeds with artifacts but holds only ~10 rows — it is a
    # config sanity check, not a dataset. Fail-close any downstream job (training or
    # eval) that references one so a preview can never silently become training data;
    # the driver must run a full 'create' and reference that instead.
    if job.get("type") == "sdg":
        cfg = job.get("config") or {}
        if isinstance(cfg, str):
            try:
                cfg = json.loads(cfg)
            except (ValueError, TypeError):
                cfg = {}
        if isinstance(cfg, dict) and cfg.get("mode") == "preview":
            return [
                f"{label}: job '{job_id}' is a PREVIEW SDG run (~10 rows), not a full"
                " dataset — run a full 'create' SDG job and reference that instead"
            ]
    return []


async def _gate_data_run_producer(repo: Repository, data_run_id: str, label: str) -> list[str]:
    """A `data_run_id` / `eval_data_run_id` names an MLflow *run*, not a job, so the
    field-driven gate (`present_gated_fields`) skips it. Close that route by resolving the
    run to its producing job and applying the SAME job-id guard — so a preview SDG run
    (~10 rows), an in-flight producer, or one with no artifacts is rejected here exactly as
    it would be via parent_job_id. A run with no producing job (e.g. an uploaded dataset) is
    fine — nothing to gate."""
    if not data_run_id:
        return []
    producer = await repo.get_job_by_mlflow_run(data_run_id)
    if producer is None:
        return []
    return await _require_dependency_succeeded(repo, str(producer.get("id") or ""), label)


async def _gate_upstream_refs(repo: Repository, refs: dict[str, Any]) -> list[str]:
    """Field-driven dependency gate: every upstream *job* this config references
    (lineage.GATED_FIELDS) must be ``succeeded``. Keys on the fields present, not on
    the job type, so this is the same rule for any node — including one "beyond the
    graph". This is the single enforcement point (the ``validate_*`` tool boundary);
    the reactive proxy stage-gate is gone — the ``422`` is what steers the driver."""
    errors: list[str] = []
    for field, job_id, _label in lineage.present_gated_fields(refs):
        errors += await _require_dependency_succeeded(repo, job_id, field)
    return errors


def _locked_dependency_check(
    config: dict[str, Any], parent_job_id: str, run_field: str = "", *, training: bool = False
) -> Callable[[Repository], Awaitable[list[str]]]:
    """Lock the upstream job rows this config references (FOR SHARE, until the insert commits)
    and gate them, plus the producer of a referenced data run (``run_field``). For training, a
    ``data_path`` replaces ``parent_job_id`` as the data source, as in _validate_training_data."""

    async def check(repo: Repository) -> list[str]:
        parent = "" if training and config.get("data_path") else parent_job_id
        refs = {**config, "parent_job_id": parent}
        ids = [job_id for _field, job_id, _label in lineage.present_gated_fields(refs)]
        if ids:
            await repo.conn.execute(
                "SELECT 1 FROM jobs WHERE id = ANY($1::text[]) FOR SHARE", ids
            )
        errors = await _gate_upstream_refs(repo, refs)
        if run_field:
            errors += await _gate_data_run_producer(
                repo, str(config.get(run_field) or ""), run_field
            )
        return errors

    return check


# An immutable Hugging Face revision: a full git commit hash.
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def _lora_sft_batch_errors(config: dict[str, Any]) -> list[str]:
    """training-hub's lora_sft (>= 0.12.2) rejects an effective_batch_size that
    gradient_accumulation_steps doesn't divide; catch it here rather than in the pod."""
    effective = config.get("effective_batch_size")
    if effective is None:
        return []
    try:
        effective_int = int(effective)
        grad_accum = int(config.get("gradient_accumulation_steps") or 1)
    except (TypeError, ValueError):
        return [f"effective_batch_size must be an integer, got {effective!r}"]
    if effective_int < 1:
        return [f"effective_batch_size must be at least 1, got {effective_int}"]
    if grad_accum < 1 or effective_int % grad_accum == 0:
        return []
    lower = effective_int // grad_accum * grad_accum
    upper = lower + grad_accum
    suggested = f"{lower} or {upper}" if lower else str(upper)
    return [
        f"lora_sft: effective_batch_size ({effective_int}) must be divisible by"
        f" gradient_accumulation_steps ({grad_accum}). Try effective_batch_size={suggested},"
        " or set per_device_train_batch_size instead."
    ]


async def _validate_training_data(
    config: dict[str, Any],
    parent_job_id: str,
    db: asyncpg.Connection,
) -> list[str]:
    """Validate that training data is available (via parent job, run, or path)."""
    errors: list[str] = []
    # algorithm is schema-optional (so a config_json-only call passes MCP input validation);
    # enforce it semantically here, post-expansion. Catches a missing key, an empty value, and
    # a config_json that omitted it — a clean 422 instead of a cryptic `thub ""` dispatch failure.
    if not str(config.get("algorithm", "")).strip():
        errors.append(
            "algorithm is a required property — provide it (sft, lora_sft, osft, dpo, grpo, "
            "lora_grpo, kto, gkd), or pass the entire config as a single config_json string"
        )
    algorithm = str(config.get("algorithm") or "").strip().replace("-", "_")
    if ALGO_ALIASES.get(algorithm, algorithm) == "lora_sft" and (
        str(config.get("revision") or "").strip() or config.get("trust_remote_code")
    ):
        # training-hub 0.12.1's lora_sft (Unsloth) loads the default branch whatever the
        # revision, so a pinned revision can't be honored in training or matched by the export
        # merge; trust_remote_code needs one (below), so it goes too.
        errors.append(
            "lora_sft doesn't support revision or trust_remote_code: training-hub's lora_sft"
            " loads the model's default branch, so the requested commit wouldn't be used"
        )
    elif config.get("trust_remote_code") and not _COMMIT_SHA.fullmatch(
        str(config.get("revision") or "").strip()
    ):
        # Remote code runs inside the training pod, which holds storage and MLflow
        # credentials — only allow it pinned to a reviewed commit. A branch or tag (even
        # "main") can move between review and execution, so require the full commit hash.
        errors.append(
            "trust_remote_code=true requires revision set to the full 40-character commit"
            " hash whose custom code you reviewed (a branch or tag can change before the"
            " job runs)"
        )
    errors += _thub_key_errors(config)
    if algorithm.lower() in _UNSUPPORTED_ALGORITHMS:
        # `thub gepa` imports several params as dotted module paths (evaluator, adapter, ...);
        # amortized doesn't support gepa, so reject it rather than track its keys.
        errors.append(f"algorithm {algorithm} is not supported")
    if algorithm in _GRPO_ALGORITHMS:
        errors += _grpo_config_errors(config, algorithm)
    if ALGO_ALIASES.get(algorithm, algorithm) == "lora_sft":
        errors += _lora_sft_batch_errors(config)
    data_path = config.get("data_path", "")
    data_run_id = str(config.get("data_run_id", "") or "")

    if parent_job_id and data_run_id:
        errors.append(
            "set only one training data source, not both parent_job_id and data_run_id:"
            f" keep data_run_id ({data_run_id}) — the dataset to train on, e.g. the train"
            " split — and remove parent_job_id. The parent SDG job's full output also"
            " holds any rows a split set aside for evaluation."
        )
        return errors

    if not parent_job_id and not data_path and not data_run_id:
        errors.append(
            "training jobs require parent_job_id (to chain from an SDG"
            " job), data_run_id (an MLflow run with a generated_data"
            " artifact, e.g. an uploaded dataset or split), or data_path"
            " (direct path to training data)"
        )
        return errors

    # parent_job_id is an alternative data source to data_path: only gate the SDG
    # chain edge when it's the source in play (no direct data_path override). Any other
    # upstream-job reference on the config is gated too (field-driven) — except
    # training_job_id, which _validate_model_source (always run alongside this for
    # training jobs) validates more richly; gating it here too would double the 422.
    refs = {
        **config,
        "parent_job_id": parent_job_id if not data_path else "",
        "training_job_id": "",
    }
    repo = Repository(db)
    errors += await _gate_upstream_refs(repo, refs)
    # The run route bypasses the job-id gate (a run isn't a job): gate the run's producer.
    errors += await _gate_data_run_producer(repo, data_run_id, "data_run_id")
    # A data_path is what the worker trains on (it skips data_run_id/parent_job_id then), and
    # it is opaque here, so only an MLflow-backed source is checked.
    # TODO(tool-call-sdg): drop this check once SDG can generate tool-call data.
    tool_call = algorithm in _GRPO_ALGORITHMS and _reward_type(config) == "tool_call"
    if not errors and tool_call and not data_path:
        errors += await _tool_call_sdg_errors(repo, parent_job_id, data_run_id)

    # Only inspect the dataset once availability + lineage are clean: upstream is then
    # succeeded, so the dataset is materialized and a read reflects the real shape.
    if not errors:
        errors += await _training_shape_violations(config, parent_job_id, db)

    return errors


def _reward_type(config: dict[str, Any]) -> str:
    return str(config.get("reward_type") or "math").strip().lower().replace("-", "_")


# TODO(tool-call-sdg): the SDG-source check below (_tool_call_sdg_errors and its split-tracing
# helpers) goes once SDG can generate tool-call data.
# How many split -> source-dataset hops to follow when tracing a dataset back to its producer.
_MAX_SPLIT_HOPS = 5


async def _tool_call_sdg_errors(
    repo: Repository, parent_job_id: str, data_run_id: str
) -> list[str]:
    """No SDG skill generates tool-call data yet. An improvised SDG config yields rows that pass
    the column check but not training-hub's reward (e.g. target_arguments as a Python repr,
    which its json.loads rejects, so the arguments never match), so tool_call data must be
    uploaded."""
    source = await _sdg_data_source(repo, parent_job_id, data_run_id)
    if not source:
        return []
    return [
        f"training data: reward_type tool_call needs an uploaded single-turn tool-call dataset,"
        f" but {source} was generated by an SDG job, and SDG cannot generate tool-call data yet."
        " Upload a dataset with question, tools, target_tool_name and target_arguments (a JSON"
        " object) and set data_run_id to it (or to a split of it)."
    ]


async def _sdg_data_source(repo: Repository, parent_job_id: str, data_run_id: str) -> str:
    """The data source field, if the training data was produced by an SDG job: directly, or
    as a split of an SDG dataset (followed through the split runs' source_run_id tags)."""
    if parent_job_id:
        parent = await repo.get_job(parent_job_id)
        if parent is not None and parent.get("type") == JobType.sdg.value:
            return f"parent_job_id {parent_job_id}"
        return ""
    run_id = data_run_id
    for _ in range(_MAX_SPLIT_HOPS):
        if not run_id:
            return ""
        producer = await repo.get_job_by_mlflow_run(run_id)
        if producer and producer.get("type") == JobType.sdg.value:
            return f"data_run_id {data_run_id}"
        run_id = await _split_source_run(run_id)
    return ""


async def _split_source_run(run_id: str) -> str:
    """The dataset a split output was split from (its source_run_id tag), or ""."""
    from amortized.api.datasets import _mlflow_client

    try:
        run = await _mlflow_client().get_run(run_id)
    except Exception:
        logger.warning("tool_call source check: cannot read run %s", run_id[:8], exc_info=True)
        return ""
    tags = {t.get("key"): t.get("value") for t in run.get("data", {}).get("tags", [])}
    return str(tags.get("source_run_id") or "") if tags.get("source") == "split" else ""


def _thub_key_errors(config: dict[str, Any]) -> list[str]:
    """training-hub finds each key's parameter as "--" + key.replace("_", "-"), so `reward-fn`
    reaches the same parameter as `reward_fn`. Check keys in that normalized form."""
    errors: list[str] = []
    spellings: dict[str, list[str]] = {}
    for key in config:
        spellings.setdefault(str(key).replace("-", "_"), []).append(str(key))
    for normalized, keys in sorted(spellings.items()):
        if len(keys) > 1:
            errors.append(
                f"{' and '.join(sorted(keys))} set the same parameter ({normalized}):"
                " keep only one spelling"
            )
    callables = sorted(
        k for k in config if str(k).replace("-", "_") in _THUB_CALLABLE_KEYS and config[k]
    )
    if callables:
        # Training imports these as dotted module paths (or runs the named file) inside the
        # training pod, which holds storage and MLflow credentials — arbitrary code, so not
        # accepted from a request.
        errors.append(
            f"{', '.join(callables)} cannot be set on a job: training would import or run"
            " arbitrary code. Built-in alternatives: reward_type (math or tool_call) for"
            " lora_grpo/grpo, loss_type for embedding_sft; for a custom classifier_sft"
            " architecture, use trust_remote_code with revision pinned to a commit."
            " Otherwise remove the key."
        )
    return errors


def _grpo_config_errors(config: dict[str, Any], algorithm: str) -> list[str]:
    """Config checks for lora_grpo/grpo that need no dataset read."""
    errors: list[str] = []
    lora_knobs = sorted(k for k in _LORA_TUNABLE_FIELDS if config.get(k) is not None)
    if algorithm == "grpo" and lora_knobs:
        errors.append(
            f"{', '.join(lora_knobs)} cannot be set for grpo: it trains all model weights."
            " Use algorithm lora_grpo to train a LoRA adapter."
        )
    backend = str(config.get("backend") or "").strip().lower()
    if backend and backend != "verl":
        # The adapter/checkpoint export reads verl's checkpoints/global_step_*/actor/lora_adapter
        # layout; any other backend would finish training and then fail to upload an adapter.
        errors.append(
            f"backend {backend!r} is not supported for {algorithm}: only the verl"
            " backend is available (remove `backend` or set it to 'verl')"
        )
    return errors


async def _training_shape_violations(
    config: dict[str, Any],
    parent_job_id: str,
    db: asyncpg.Connection,
) -> list[str]:
    """Fail-closed check that the resolved training dataset has the SHAPE the chosen
    algorithm needs: chat-SFT algorithms consume ``messages``; embedding algorithms consume
    flat text/label columns.

    Complements the SDG-side processor gate (which guarantees a well-formed SFT *config*) by
    catching a dataset that is empty or the wrong shape for THIS run — at the layer where the
    algorithm is actually known. Best-effort on transient MLflow errors (a flaky backend must
    never block an otherwise-valid confirmation card), but a definitively empty dataset or a
    confirmed shape mismatch is a hard error. Only MLflow-backed sources are inspectable; a
    direct ``data_path`` is opaque here and skipped."""
    if config.get("data_path"):
        return []
    data_run_id = str(config.get("data_run_id", "") or "")
    data_run = data_run_id or await _resolve_data_run(Repository(db), parent_job_id, "")
    if not data_run:
        return []

    from amortized.api.datasets import (
        _find_dataset_artifacts,
        _mlflow_client,
        _parse_records,
    )

    try:
        mlflow = _mlflow_client()
        paths = await _find_dataset_artifacts(mlflow, data_run)
        records = _parse_records(paths[0], await mlflow.get_artifact(data_run, paths[0]))
        first = records[0] if records else None
    except HTTPException as exc:
        if exc.status_code == 404:
            return [
                f"training data: dataset run '{data_run[:8]}' has no data artifact — the SDG"
                " job produced an empty dataset. Regenerate the data before training."
            ]
        return []  # transient/other → best-effort, don't block the card
    except Exception:
        logger.warning("shape check: cannot read dataset %s", data_run[:8], exc_info=True)
        return []

    if first is None:
        return [
            f"training data: dataset run '{data_run[:8]}' has no rows. Regenerate the data"
            " before training."
        ]

    algorithm = str(config.get("algorithm", "")).replace("-", "_")
    algorithm = ALGO_ALIASES.get(algorithm, algorithm)
    columns = sorted(first.keys())
    if algorithm in _CLASSIFICATION_ALGORITHMS:
        # Check the columns training will actually read, with training-hub's defaults when
        # unset (label_column is never forwarded if omitted): text+label for sequence
        # classification and the router, +options for multiple choice, tokens+ner_tags
        # for token classification.
        task = str(config.get("task") or "sequence_classification")
        if algorithm == "classifier_sft" and task == "token_classification":
            needed = [
                str(config.get("tokens_column") or "tokens"),
                str(config.get("label_column") or "ner_tags"),
            ]
        else:
            needed = [
                str(config.get("text_column") or "text"),
                str(config.get("label_column") or "label"),
            ]
            if algorithm == "classifier_sft" and task == "multiple_choice":
                needed.append(str(config.get("options_column") or "options"))
        missing = [c for c in needed if c not in first]
        if missing:
            return [
                f"training data: algorithm '{algorithm}' needs columns {missing}, but"
                f" the dataset has {columns}. Set text_column/label_column (and"
                " options_column/tokens_column for those tasks) to the dataset's columns —"
                " a classification SDG dataset uses label_column='category'."
            ]
    elif algorithm in _GRPO_ALGORITHMS:
        column_errors = _grpo_column_errors(config, algorithm, first)
        if column_errors:
            return column_errors
        return await _grpo_row_count_violations(config, algorithm, mlflow, data_run, paths, records)
    elif algorithm in _SFT_MESSAGES_ALGORITHMS and "messages" not in first:
        return [
            f"training data: algorithm '{algorithm}' needs SFT `messages` data, but the"
            f" dataset rows have {columns} and no `messages`. Regenerate the SDG data with"
            " an sft_chat schema_transform processor."
        ]
    return []


def _grpo_column_errors(config: dict[str, Any], algorithm: str, first: dict[str, Any]) -> list[str]:
    """The columns the chosen reward reads, checked on the dataset's first row."""
    columns = sorted(first.keys())
    if config.get("reward_type") == "tool_call":
        if _GRPO_TOOL_CALL_FIELDS.issubset(first):
            return []
        if "messages" in first:  # TODO(multi-turn): reject until multi-turn is supported
            return [
                f"training data: {algorithm} with reward_type='tool_call' supports single-turn"
                f" tool calls only ({sorted(_GRPO_TOOL_CALL_FIELDS)}), but the dataset holds"
                " multi-turn `messages` traces, which aren't supported yet."
            ]
        return [
            f"training data: {algorithm} with reward_type='tool_call' needs single-turn"
            f" tool-call rows with {sorted(_GRPO_TOOL_CALL_FIELDS)}, but the dataset has"
            f" {columns}."
        ]
    q_col = config.get("text_column")
    a_col = config.get("label_column")
    has_q = q_col in first if q_col else any(c in first for c in _GRPO_QUESTION_COLUMNS)
    has_a = a_col in first if a_col else any(c in first for c in _GRPO_ANSWER_COLUMNS)
    if has_q and has_a:
        return []
    q_want = q_col or ", ".join(_GRPO_QUESTION_COLUMNS)
    a_want = a_col or ", ".join(_GRPO_ANSWER_COLUMNS)
    return [
        f"training data: {algorithm} needs a prompt column ({q_want})"
        f" and a reference-answer column ({a_want}),"
        f" but the dataset has {columns}. Set text_column/label_column to the"
        " dataset's prompt and answer columns — GRPO scores rollouts against the"
        " answer, so chat `messages` data alone is not enough."
    ]


# training-hub's defaults when n_train / prompt_batch_size are unset.
_GRPO_DEFAULT_N_TRAIN = 5000


def _grpo_prompt_batch_size(config: dict[str, Any]) -> int:
    return int(config.get("prompt_batch_size") or 100)


async def _grpo_row_count_violations(
    config: dict[str, Any],
    algorithm: str,
    mlflow: Any,
    data_run: str,
    paths: list[str],
    records: list[dict[str, Any]],
) -> list[str]:
    """training-hub trains on the first n_train rows, and verl computes steps per epoch as
    rows // prompt_batch_size, so fewer than one batch of training rows raises
    ZeroDivisionError after the GPUs are allocated and the model is loaded. Reads further
    data files only until one full batch of rows is seen."""
    from amortized.api.datasets import _parse_records

    batch = _grpo_prompt_batch_size(config)
    n_train = int(config.get("n_train") or _GRPO_DEFAULT_N_TRAIN)
    rows = len(records)
    try:
        for path in paths[1:]:
            if rows >= batch:
                break
            rows += len(_parse_records(path, await mlflow.get_artifact(data_run, path)))
    except Exception:
        logger.warning("shape check: cannot count rows of %s", data_run[:8], exc_info=True)
        return []
    usable = min(rows, n_train)
    if usable >= batch:
        return []
    limit = f"n_train is {n_train}" if n_train < rows else f"the dataset has only {rows} rows"
    return [
        f"training data: {algorithm} takes prompt_batch_size ({batch}) prompts per step, but"
        f" {limit}, so there is not one full batch and training would fail. Lower"
        f" prompt_batch_size to at most {usable} (keeping prompt_batch_size x group_size"
        " divisible by 4 x nproc_per_node)."
    ]


def _grpo_n_train_warning(config: dict[str, Any], record_count: int | None) -> list[str]:
    """n_train above the dataset size is not an error (training uses every row), but an
    explicit value that large suggests the user expected more data."""
    algorithm = str(config.get("algorithm") or "").strip().replace("-", "_")
    n_train = config.get("n_train")
    if algorithm not in _GRPO_ALGORITHMS or n_train is None or record_count is None:
        return []
    if n_train <= record_count:
        return []
    return [
        f"n_train ({n_train}) is larger than the dataset ({record_count} rows): training uses"
        f" all {record_count} rows."
    ]


# Skipping less than this share of the training rows each epoch isn't worth a warning.
_GRPO_SKIPPED_ROWS_WARN_SHARE = 0.1


def _grpo_skipped_rows_warning(config: dict[str, Any], record_count: int | None) -> list[str]:
    """verl's train loader drops the last partial batch (steps per epoch = rows //
    prompt_batch_size) and reshuffles every epoch, so the remainder is skipped each epoch.
    training-hub rounds up instead, but only to set save_freq."""
    algorithm = str(config.get("algorithm") or "").strip().replace("-", "_")
    if algorithm not in _GRPO_ALGORITHMS or record_count is None:
        return []
    batch = _grpo_prompt_batch_size(config)
    rows = min(record_count, int(config.get("n_train") or _GRPO_DEFAULT_N_TRAIN))
    steps, skipped = divmod(rows, batch)
    # No full batch is a validation error, raised by _grpo_row_count_violations.
    if steps == 0 or skipped < _GRPO_SKIPPED_ROWS_WARN_SHARE * rows:
        return []
    return [
        f"prompt_batch_size ({batch}) does not divide the {rows} training rows: each epoch"
        f" runs {steps} step{'s' if steps > 1 else ''} and skips {skipped} rows"
        f" ({skipped * 100 // rows}%), a different random set each epoch."
    ]


async def _validate_model_source(
    config: dict[str, Any],
    db: asyncpg.Connection,
) -> tuple[list[str], list[str]]:
    """Validate training_job_id when resuming from a finetuned model.

    Returns (errors, warnings).
    """
    training_job_id = str(config.get("training_job_id", "") or "").strip()
    if not training_job_id:
        return [], []

    errors: list[str] = []
    warnings: list[str] = []

    model_name_or_path = str(config.get("model_name_or_path", "") or "").strip()
    if model_name_or_path:
        warnings.append(
            "both model_name_or_path and training_job_id are set —"
            " training_job_id takes precedence and model_name_or_path"
            f" ('{model_name_or_path}') will be ignored"
        )

    repo = Repository(db)
    parent = await repo.get_job(training_job_id)
    if parent is None:
        errors.append(f"training_job_id: job '{training_job_id}' not found")
    elif parent.get("type") != "training":
        errors.append(
            f"training_job_id: job '{training_job_id}' is type"
            f" '{parent.get('type')}' (must be 'training')"
        )
    elif parent.get("status") != "succeeded":
        errors.append(
            f"training_job_id: job '{training_job_id}' has status"
            f" '{parent.get('status')}' (must be 'succeeded')"
        )
    elif not parent.get("mlflow_run_id"):
        errors.append(
            f"training_job_id: job '{training_job_id}' has no MLflow"
            " artifacts — the model may not have been uploaded"
        )
    else:
        parent_config = parent.get("config") or {}
        if isinstance(parent_config, str):
            try:
                parent_config = json.loads(parent_config)
            except (ValueError, TypeError):
                parent_config = {}
        parent_algo = str(parent_config.get("algorithm", "")).replace("-", "_")
        parent_algo = ALGO_ALIASES.get(parent_algo, parent_algo)
        if parent_algo and parent_algo not in _RESUMABLE_ALGORITHMS:
            errors.append(
                f"training_job_id: job '{training_job_id}' used algorithm"
                f" '{parent_algo}' which does not produce a resumable"
                f" checkpoint — only {sorted(_RESUMABLE_ALGORITHMS)} are"
                " supported"
            )
        elif parent_algo in ("lora_sft",):
            warnings.append(
                "the parent job used LoRA — the adapter will be merged"
                " into the base model and training will continue on full"
                " weights (merge-then-full-train)"
            )
    return errors, warnings


def _strip_eval_api_keys(job: Job) -> None:
    """Remove endpoint API keys from a job response before returning it."""
    if not isinstance(job.config, dict):
        return
    for key in ("endpoint", "endpoint_base", "endpoint_tuned", "judge"):
        endpoint = job.config.get(key)
        if isinstance(endpoint, dict):
            endpoint.pop("api_key", None)


def _validate_eval_rubric_judge(config: dict[str, Any]) -> list[str]:
    """Fail at the boundary when a rubric has no judge.

    A rubric is scored by an LLM judge, which the caller must set
    explicitly — there is no default. Reject a rubric with no ``judge`` as
    a 422 at validate/create time, not a dispatch-time failure.
    """
    rubric = [c for c in (config.get("rubric") or []) if isinstance(c, dict) and c.get("name")]
    if rubric and not config.get("judge"):
        return [
            "a judge endpoint is required to score the rubric — set `judge`"
            " explicitly (there is no default judge)"
        ]
    return []


# Each retryable type's create request model and the dump its create route stores.
_RETRY_REQUEST_MODELS: dict[str, tuple[type[BaseModel], bool]] = {
    JobType.sdg.value: (SDGJobRequest, False),
    JobType.training.value: (TrainingJobRequest, True),
    JobType.eval.value: (EvalJobRequest, True),
}


def _normalize_retry_config(job_type: str, config: dict[str, Any]) -> list[str]:
    """Validate a retry's merged config against its type's create request model and, if valid,
    replace it in place with what that create route stores. Errors carry field locations and
    messages only, never submitted values."""
    model = _RETRY_REQUEST_MODELS.get(job_type)
    if model is None:
        return []
    if job_type == JobType.sdg.value:
        from amortized.jobs.sdg import normalize_legacy_config

        normalize_legacy_config(config)  # the schema rejects fields older SDG configs carry
    request_model, exclude_unset = model
    try:
        request = request_model.model_validate(config)
    except ValidationError as exc:
        return [
            f"{'.'.join(str(part) for part in err['loc']) or 'config'}: {err['msg']}"
            for err in exc.errors()
        ]
    normalized = request.model_dump(exclude_none=True, exclude_unset=exclude_unset)
    config.clear()
    config.update(normalized)
    return []


def _validate_eval_endpoints(config: dict[str, Any]) -> list[str]:
    """Each endpoint's base_url must be an http(s) URL or a configured provider's name.

    Anything else is called as a literal URL at runtime and fails every sample."""
    errors: list[str] = []
    for key in ("endpoint", "endpoint_base", "endpoint_tuned", "judge"):
        endpoint = config.get(key)
        if not isinstance(endpoint, dict):
            continue
        base_url = str(endpoint.get("base_url") or "").strip()
        if not base_url:
            continue
        if base_url.lower().startswith(("http://", "https://")):
            # The value isn't echoed: it may carry credentials (rejected separately).
            if not is_valid_http_url(base_url):
                errors.append(f"{key}.base_url is not a valid URL (check the host and port)")
            continue
        if resolve_provider(base_url) is None:
            names = ", ".join(p["name"] for p in enabled_provider_defs()) or "none configured"
            errors.append(
                # The value isn't echoed: a key pasted into the field would otherwise land
                # in the agent's context and the chat.
                f"{key}.base_url is neither an http(s) URL nor a configured"
                f" provider — set it to one of: {names}, or to the URL of an endpoint that"
                " needs no key (get_eval_endpoint_suggestions lists the URLs of pre-registered"
                " endpoints in known_endpoints). A model that needs an API key must come from"
                " a provider added under Settings."
            )
    return errors


async def _validate_eval_data(
    config: dict[str, Any],
    parent_job_id: str,
    db: asyncpg.Connection,
) -> list[str]:
    """Validate that eval data is available (via parent job or MLflow run)."""
    errors: list[str] = []
    data_run_id = config.get("eval_data_run_id", "")
    training_job_id = str(config.get("training_job_id", "") or "")

    is_benchmark = (config.get("evaluation") or {}).get("kind") == "benchmark"
    if not parent_job_id and not data_run_id and not is_benchmark:
        errors.append(
            "eval jobs require either parent_job_id (a completed SDG or upload"
            " job holding the dataset) or eval_data_run_id (an MLflow run ID,"
            " e.g. from a dataset uploaded via /api/v1/datasets)"
        )
        return errors

    # Field-driven gate: the dataset parent (SDG/upload) and training_job_id (the model
    # under eval — it must have finished training, else there is no adapter to score),
    # plus any other upstream-job reference present on the config.
    refs = {**config, "parent_job_id": parent_job_id, "training_job_id": training_job_id}
    repo = Repository(db)
    errors += await _gate_upstream_refs(repo, refs)
    # The run route bypasses the job-id gate (a run isn't a job): gate the run's producer.
    errors += await _gate_data_run_producer(repo, str(data_run_id or ""), "eval_data_run_id")

    return errors


async def _validate_eval_definition(config: dict[str, Any]) -> list[str]:
    from amortized.integrations.evalhub.client import validate_definition

    errors = await validate_definition(config)
    definition = config.get("evaluation") or {}
    if config.get("eval_mode") == "classification" and definition.get("kind") == "benchmark":
        errors.append(
            "classifier and embedding models need a classification evaluation, not a benchmark"
        )
    if (
        config.get("eval_mode") != "classification"
        and definition.get("kind") != "benchmark"
        and not [c for c in config.get("rubric", []) if isinstance(c, dict) and c.get("name")]
    ):
        errors.append(
            "eval jobs require at least one rubric criterion (custom"
            " judge-scored metrics — the built-in structural metrics"
            " exact_match/format_validity were removed)"
        )
    return errors


async def _pin_benchmark(
    config: dict[str, Any], *, approved: bool
) -> tuple[dict[str, Any] | None, list[str]]:
    """Pin the exact recipe a benchmark job runs (no-op for task evaluations).

    At validation it fills the resolved settings and the recipe fingerprint into the
    card's config. At create (approved=True) it re-resolves the recipe, refuses a card
    whose setup changed since validation, and stores the approved recipe, which the
    worker later builds the Hub job from.
    """
    definition = config.get("evaluation")
    if not isinstance(definition, dict) or definition.get("kind") != "benchmark":
        return None, []
    from amortized.integrations.evalhub.catalog import fingerprint
    from amortized.integrations.evalhub.client import benchmark_recipe

    definition.pop("recipe", None)  # server-owned; never trusted from a client
    submitted = str(definition.pop("recipe_fingerprint", "") or "")
    recipe, errors = await benchmark_recipe(config)
    if errors or recipe is None:
        return None, errors
    current = fingerprint(recipe)
    if approved and submitted != current:
        return None, [
            "The benchmark setup changed since validation (adapter image, datasets, tasks,"
            " scoring or settings). Re-validate with validate_eval_job and confirm"
            " the new card."
        ]
    definition["parameters"] = recipe["parameters"]
    definition["recipe_fingerprint"] = current
    if approved:
        definition["recipe"] = recipe
    return recipe, []


def _benchmark_view(recipe: dict[str, Any] | None, config: dict[str, Any]) -> BenchmarkView | None:
    """The confirmation card's benchmark facts, taken from the server's catalog entry."""
    if recipe is None:
        return None
    from amortized.evaluation.spec import benchmark_limit
    from amortized.integrations.evalhub.catalog import no_score_reason, recipe_score

    entry = recipe.get("catalog_entry") or {}
    parameters = recipe.get("parameters") or {}
    return BenchmarkView(
        id=str(recipe["benchmark_id"]),
        name=str(entry.get("name") or recipe["benchmark_id"]),
        metric=str((recipe_score(recipe) or {}).get("metric") or ""),
        no_score=no_score_reason(recipe.get("compatibility")),
        num_few_shot=parameters.get("num_few_shot"),
        max_samples=benchmark_limit(parameters),
        recipe_fingerprint=str((config.get("evaluation") or {}).get("recipe_fingerprint") or ""),
    )


# Tunable training hyperparameters that fall back to the trainer's own default when unset
# (amortized does not inject a value — training-hub does). validate_training_job reports
# which of these the config left unset so the card can show "trainer default" instead of the
# user being misled by a value the model narrated but never wrote into the config. Generic
# across hyperparameters — not a batch-size-specific patch. Which fields are "tunable" depends
# on the algorithm: the generic optimization knobs always apply; LoRA adapter knobs only when
# PEFT/LoRA is in play; embedding-specific knobs only for embedding runs.
_GENERIC_TUNABLE_FIELDS = (
    "learning_rate",
    "num_train_epochs",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "max_length",
    "warmup_ratio",
    "seed",
)
# LoRA adapter knobs — meaningful only when the run uses PEFT/LoRA; irrelevant (and never
# defaulted) for full fine-tunes or OSFT, so don't surface them there.
_LORA_TUNABLE_FIELDS = ("lora_r", "lora_alpha", "lora_dropout")
# Embedding-router (contrastive embedding_sft) knobs the trainer defaults; meaningless for a
# classifier head, so only surfaced for embedding runs.
_EMBEDDING_TUNABLE_FIELDS = ("loss_type", "batch_sampler")

# Embedding-router algorithms (contrastive embedding_sft) — the alias and the resolved name.
_EMBEDDING_ALGORITHMS = {"embedding_sft", "embedding"}

# Classification-family algorithms: a classifier head (classifier_sft) or an embedding router
# (embedding_sft). Both train on flat text,category data and are scored with
# eval_mode="classification" (head -> argmax accuracy/F1/ECE; router -> nearest-anchor routing).
# Stored configs carry either the alias ("classifier"/"embedding") or the resolved name,
# so list all four.
_CLASSIFICATION_ALGORITHMS = {
    "classifier_sft",
    "classifier",
    "embedding_sft",
    "embedding",
}

# Algorithms that train LoRA adapters (vs. full-parameter or OSFT); gate LoRA knobs on these.
_LORA_ALGORITHMS = {"lora_sft", "lora_grpo"}

_RESUMABLE_ALGORITHMS = {"sft", "lora_sft", "osft"}

# Chat-SFT algorithms that consume the `messages` column. Preference/RL algorithms
# (dpo, grpo, kto, gkd) use different schemas, so they are deliberately NOT shape-checked
# for `messages` — a missing check is safe; a wrong one would false-reject valid data.
_SFT_MESSAGES_ALGORITHMS = {"sft", "lora_sft", "osft"}

_GRPO_ALGORITHMS = {"lora_grpo", "grpo"}

# Columns prepare_grpo_data.py falls back to when text_column/label_column are unset.
_GRPO_QUESTION_COLUMNS = ("question", "problem", "prompt", "input", "text")
_GRPO_ANSWER_COLUMNS = ("ground_truth", "answer", "label", "category", "output")
# training-hub's single-turn tool_call format, the only one supported (multi-turn `messages`
# traces are rejected, matching the field description and the GRPO skill).
# TODO(multi-turn): accept multi-turn `messages` traces once they're supported.
_GRPO_TOOL_CALL_FIELDS = {"question", "tools", "target_tool_name", "target_arguments"}

# training-hub subcommands amortized doesn't support; rejected by _validate_training_data.
_UNSUPPORTED_ALGORITHMS = frozenset({"gepa"})

# training-hub params that make the training pod import or run arbitrary code. Rejected for
# every algorithm, since any key reaches the training-hub YAML. The CLI's `"callable": True`
# params, classifier_sft's model_class/loss_fn (which it imports itself), and sft's
# chat_tmpl_path (instructlab-training runs that file as a module);
# test_thub_callable_keys_cover_training_hub checks this against an installed training-hub.
# gepa is rejected outright (_UNSUPPORTED_ALGORITHMS), so its callable params are not listed.
_THUB_CALLABLE_KEYS = frozenset(
    {
        # lora_grpo / grpo
        "reward_fn",
        "rollout_fn",
        "iteration_callback",
        # embedding_sft, classifier_sft
        "loss_fn",
        # classifier_sft
        "model_class",
        # sft: passed through to instructlab-training's TrainingArgs, which loads the file with
        # spec_from_file_location + exec_module during data processing (utils.py
        # retrieve_chat_template). The drift test can't see it: it isn't in training-hub's CLI.
        "chat_tmpl_path",
    }
)


def _trainer_default_fields(config: dict[str, Any]) -> list[str]:
    """The tunable hyperparameters the config left unset, so the trainer's own default
    applies — surfaced on the confirmation card as 'trainer default'. The candidate set is
    algorithm-aware: generic optimization knobs always, plus LoRA knobs for PEFT/LoRA runs or
    embedding knobs for embedding runs — so we never claim a knob is "defaulted" that the
    algorithm doesn't even use."""
    algorithm = str(config.get("algorithm") or "").replace("-", "_")
    algorithm = ALGO_ALIASES.get(algorithm, algorithm)
    candidates = list(_GENERIC_TUNABLE_FIELDS)
    if algorithm in _EMBEDDING_ALGORITHMS:
        candidates += _EMBEDDING_TUNABLE_FIELDS
    elif algorithm in _LORA_ALGORITHMS or config.get("use_peft"):
        candidates += _LORA_TUNABLE_FIELDS
    return [f for f in candidates if config.get(f) is None]


async def _apply_classification_eval_mode(
    config: dict[str, Any],
    db: asyncpg.Connection,
) -> list[str]:
    """Keep eval_mode consistent with the model being evaluated.

    A classifier head (classifier_sft) or embedding router (embedding_sft) can
    only be scored with eval_mode="classification", and that mode only works on
    one of those models (it has no endpoint to serve or judge). When a tuned
    model is referenced, default/validate eval_mode against the training job's
    algorithm so users don't hit a confusing dispatch-time failure.
    Mutates ``config`` (may set eval_mode) and returns any errors.
    """
    # Server-owned: it also decides where the eval runs (runs_on_hub), so a client value
    # must not move an eval off Hub.
    config.pop("eval_on_gpu", None)
    training_job_id = str(config.get("training_job_id", "") or "").strip()
    if not training_job_id:
        return []
    parent = await Repository(db).get_job(training_job_id)
    if not parent or parent.get("type") != "training":
        return []
    parent_config = parent.get("config") or {}
    if isinstance(parent_config, str):
        try:
            parent_config = json.loads(parent_config)
        except (ValueError, TypeError):
            parent_config = {}
    algorithm = str(parent_config.get("algorithm", "")).strip().replace("-", "_")
    algorithm = ALGO_ALIASES.get(algorithm, algorithm)
    is_classification_model = algorithm in _CLASSIFICATION_ALGORITHMS
    eval_mode = config.get("eval_mode")

    if is_classification_model:
        if not eval_mode:
            config["eval_mode"] = "classification"  # the only mode that fits
        elif eval_mode != "classification":
            return [
                "training_job_id is a classifier/embedding model (classifier_sft or"
                " embedding_sft); its eval_mode must be 'classification' (a"
                " generative/judge eval cannot score it)"
            ]
        task = str(parent_config.get("task") or "sequence_classification")
        if algorithm == "classifier_sft" and task != "sequence_classification":
            return [
                f"training job {training_job_id[:8]} trained a {task} head; classification"
                " eval scores sequence-classification heads only (one text -> one label),"
                " so it cannot evaluate this model yet"
            ]
        # Stamped server-side so the comparison view keeps a head's held-out accuracy
        # apart from a router's separability proxy, and so admission (estimate_gpu_demand)
        # and the builder agree that a decoder head (trained with use_peft) evals on a GPU.
        config["classifier_kind"] = "head" if algorithm == "classifier_sft" else "router"
        if algorithm == "classifier_sft" and parent_config.get("use_peft"):
            config["eval_on_gpu"] = True
    elif eval_mode == "classification":
        return [
            "eval_mode='classification' requires a classifier or embedding model —"
            " train with algorithm='classifier' (head) or 'embedding' (router) first"
        ]
    return []


# ---------------------------------------------------------------------------
# Job creation endpoints (one per job type)
# ---------------------------------------------------------------------------


# These routes' 422s are all main.py's error envelope; declaring it lets clients branch on `code`.
_ADMISSION_422: dict[int | str, dict[str, Any]] = {
    422: {
        "model": ErrorResponse,
        "description": "The job was not created: a request validation error, a rejected"
        " configuration, or model_check_failed (an endpoint the job would call rejected a test"
        " request or is not an allowed destination).",
    }
}


@router.post(
    "/sdg",
    status_code=201,
    response_model=Job,
    operation_id="create_sdg_job",
    responses=_ADMISSION_422,
    summary="Create and submit an SDG job. Called by the frontend on user confirmation.",
)
async def create_sdg_job(
    request: SDGJobRequest,
    http_request: Request,
) -> Job:
    """Create a synthetic data generation job using Data Designer."""
    config = request.model_dump(exclude_none=True)
    parent_job_id = config.pop("parent_job_id", "")
    user_id = http_request.headers.get("X-Forwarded-User", "")

    async def prechecks(repo: Repository) -> list[str]:
        # Fail-closed dependency gate (same invariant as training/eval): any upstream job
        # this SDG chains from (e.g. a dataset-producing parent) must have succeeded before
        # it can be used. Field-driven, so it no-ops for a fresh SDG with no parent.
        return await _gate_upstream_refs(repo, {**config, "parent_job_id": parent_job_id})

    async def before_insert(repo: Repository) -> None:
        # Prompt store: store prompt text once and keep only <prompt:...> refs in
        # the persisted config, so it stays small and clone-safe. The agent path already
        # emits refs (show_prompt returned them) — those pass through unchanged; the recipe
        # form path sends inline text, which is refified here deterministically. Either way
        # this also claims ownership of the referenced rows for the submitting user.
        await _refify_and_own_prompts(repo, config, user_id=user_id)

    row, _ = await admit_job(
        JobType.sdg,
        config,
        parent_job_id=parent_job_id,
        user_id=user_id,
        prechecks=prechecks,
        dependencies=_locked_dependency_check(config, parent_job_id),
        before_insert=before_insert,
    )
    return _job_response(row)


@router.post(
    "/training",
    status_code=201,
    response_model=Job,
    operation_id="create_training_job",
    responses=_ADMISSION_422,
    summary="Create and submit a training job. Called by the frontend on user confirmation.",
)
async def create_training_job(
    request: TrainingJobRequest,
    http_request: Request,
) -> Job:
    """Create a model training job."""
    config = request.model_dump(exclude_none=True, exclude_unset=True)
    parent_job_id = config.pop("parent_job_id", "")
    model_warnings: list[str] = []

    async def prechecks(repo: Repository) -> list[str]:
        errors = await _validate_training_data(config, parent_job_id, repo.conn)
        model_errors, warnings = await _validate_model_source(config, repo.conn)
        model_warnings[:] = warnings
        return [*errors, *model_errors]

    user_id = http_request.headers.get("X-Forwarded-User", "")
    row, _ = await admit_job(
        JobType.training,
        config,
        parent_job_id=parent_job_id,
        user_id=user_id,
        prechecks=prechecks,
        dependencies=_locked_dependency_check(
            config, parent_job_id, "data_run_id", training=True
        ),
    )
    for w in model_warnings:
        logger.warning("training job validation: %s", w)
    return _job_response(row)


async def _persist_metric_set(
    config: dict[str, Any], parent_job_id: str, db: asyncpg.Connection
) -> None:
    """Tag the dataset run with the eval's metric set (idempotent).

    The tag is the source of truth for "which metrics does this dataset
    evaluate on" — the eval agent reads it in later sessions instead of
    re-designing metrics, keeping comparisons across models consistent.
    """
    if (config.get("evaluation") or {}).get("kind") == "benchmark":
        return
    dataset_run_id = str(config.get("eval_data_run_id") or "")
    if not dataset_run_id and parent_job_id:
        repo = Repository(db)
        parent = await repo.get_job(parent_job_id)
        if parent:
            dataset_run_id = parent.get("mlflow_run_id", "")
    if not dataset_run_id:
        return

    metric_set = {
        "metrics": [m for m in (config.get("metrics") or []) if m],
        "rubric": [
            {"name": c.get("name"), "description": c.get("description", "")}
            for c in (config.get("rubric") or [])
            if isinstance(c, dict) and c.get("name")
        ],
    }
    if not metric_set["metrics"] and not metric_set["rubric"]:
        return

    import json as _json

    # A soft-deleted dataset run rejects tag writes, which would silently
    # drop the metric set (and later sessions would re-design metrics).
    # The dataset is clearly still in use — the eval references it — so
    # restore the run and keep it visible in the Datasets tab.
    from amortized.config import settings as _settings
    from amortized.core.mlflow_client import MLflowClient
    from amortized.jobs.common import set_mlflow_run_tag

    if _settings.mlflow_tracking_uri:
        client = MLflowClient(_settings.mlflow_tracking_uri)
        try:
            run = await client.get_run(dataset_run_id)
            if run.get("info", {}).get("lifecycle_stage") == "deleted":
                await client.restore_run(dataset_run_id)
                logger.info(
                    "Restored soft-deleted dataset run %s to persist its eval metric set",
                    dataset_run_id[:8],
                )
        except Exception:
            logger.warning(
                "Could not check/restore dataset run %s before tagging",
                dataset_run_id[:8],
                exc_info=True,
            )

    await set_mlflow_run_tag(dataset_run_id, "eval_metric_set", _json.dumps(metric_set))


@router.post(
    "/eval",
    status_code=201,
    response_model=Job,
    operation_id="create_eval_job",
    responses=_ADMISSION_422,
    summary=(
        "Create and submit an eval job. Compares a base model endpoint against"
        " a tuned model endpoint on an eval dataset."
    ),
)
async def create_eval_job(
    request: EvalJobRequest,
    http_request: Request,
) -> Job:
    """Create a model evaluation job."""
    config = request.model_dump(exclude_none=True, exclude_unset=True)
    parent_job_id = config.pop("parent_job_id", "")

    async def prechecks(repo: Repository) -> list[str]:
        return await _eval_admission_errors(config, parent_job_id, repo.conn)

    async def before_insert(repo: Repository) -> None:
        # Persist the metric set on the dataset's MLflow run so every later
        # eval on the same dataset (any session) reuses the same metrics.
        await _persist_metric_set(config, parent_job_id, repo.conn)

    user_id = http_request.headers.get("X-Forwarded-User", "")
    row, _ = await admit_job(
        JobType.eval,
        config,
        parent_job_id=parent_job_id,
        user_id=user_id,
        prechecks=prechecks,
        dependencies=_locked_dependency_check(config, parent_job_id, "eval_data_run_id"),
        before_insert=before_insert,
    )
    response = _job_response(row)
    _strip_eval_api_keys(response)
    return response


async def _eval_static_errors(
    config: dict[str, Any], parent_job_id: str, db: asyncpg.Connection
) -> list[str]:
    """Config/data errors shared by validate_eval_job and create_eval_job. Mutates ``config``
    (may set eval_mode); safe to run more than once."""
    errors = await _validate_eval_data(config, parent_job_id, db)
    errors.extend(await _apply_classification_eval_mode(config, db))
    errors.extend(_validate_eval_rubric_judge(config))
    errors.extend(_validate_eval_endpoints(config))
    errors.extend(await _validate_eval_definition(config))
    return errors


async def _eval_admission_errors(
    config: dict[str, Any], parent_job_id: str, db: asyncpg.Connection
) -> list[str]:
    """create/retry prechecks: the shared checks, then the approved benchmark recipe is pinned
    into ``config``. Safe to run twice, as job admission does after probing the models."""
    errors = await _eval_static_errors(config, parent_job_id, db)
    if not errors:
        errors = (await _pin_benchmark(config, approved=True))[1]
    return errors


@dataclass
class _RetryPlan:
    """A failed or cancelled job's config, cloned into the job its retry creates."""

    job_type: JobType
    config: dict[str, Any]
    parent_job_id: str
    recipe: str
    user_id: str
    # Non-fatal findings from prechecks (training's model-source check); the card shows them.
    warnings: list[str] = dataclass_field(default_factory=list)

    async def prechecks(self, repo: Repository) -> list[str]:
        """Per-type validation, mirroring each create endpoint (SDG has none at this layer)."""
        if self.job_type == JobType.training:
            errors = await _validate_training_data(self.config, self.parent_job_id, repo.conn)
            model_errors, self.warnings = await _validate_model_source(self.config, repo.conn)
            return [*errors, *model_errors]
        if self.job_type == JobType.eval:
            # As create: a benchmark retry is refused if its setup changed since the user
            # approved the original run, and runs the recipe the server pins, never one sent in
            # overrides.
            return await _eval_admission_errors(self.config, self.parent_job_id, repo.conn)
        return []


async def _plan_retry(job_id: str, overrides: dict[str, Any] | None) -> _RetryPlan:
    """Clone a failed/cancelled job's original config for a retry. validate_retry_job and
    retry_job both run this on the same stored job and overrides, so the confirmation card
    shows the config the confirmed retry is created with."""
    async with get_pool().acquire() as conn:
        job = await Repository(conn).get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    job_type = str(job.get("type") or "")
    spec = mirror.MIRROR_SPECS.get(job_type)
    if spec is None:
        raise HTTPException(status_code=422, detail=f"job type '{job_type}' cannot be retried")
    if job.get("status") not in (JobStatus.failed.value, JobStatus.cancelled.value):
        raise HTTPException(
            status_code=422,
            detail=(
                f"job status is '{job.get('status')}' — only failed or"
                " cancelled jobs can be retried"
            ),
        )

    # The pre-dispatch snapshot is authoritative; legacy rows (created before the
    # snapshot existed, or snapshotted from a worker-resolved config by the
    # migration) carry runtime-injected keys. mirror.clone strips each type's
    # runtime + lineage fields from whichever source we have — the builder
    # recomputes all of them — and applies the caller's overrides on top.
    snapshot = job.get("request_config")
    if isinstance(snapshot, str):
        try:
            snapshot = json.loads(snapshot)
        except ValueError:
            snapshot = None
    source = snapshot if isinstance(snapshot, dict) and snapshot else job.get("config")
    config = mirror.clone(source, spec, overrides=overrides)

    # SDG strips num_records and mode as non-recipe fields (so the preview->full gate and
    # clone-for-eval treat sample size as free). A retry reproduces the original run,
    # though — restore both unless the caller overrode them, else the builder's defaults
    # (100 records, mode create) silently resize an unchanged rerun: a preview retry would
    # run in full.
    if job_type == JobType.sdg.value:
        src = mirror.coerce_config(source)
        for key in ("num_records", "mode"):
            if key not in config and src.get(key) is not None:
                config[key] = src[key]

    # Overrides skip request validation: normalize the merged config as its create request would
    # be (expanding config_json too) before anything below reads it.
    schema_errors = _normalize_retry_config(job_type, config)
    if schema_errors:
        raise HTTPException(status_code=422, detail=schema_errors)

    # Resolve the parent the new job will actually store before validating it:
    # core_create_job falls back to config's parent_job_id when the arg is empty, so
    # a parent_job_id override would otherwise be stored unvalidated (linking the
    # retry to a missing or unfinished parent).
    parent_job_id = job.get("parent_job_id", "") or config.get("parent_job_id", "")
    # Training jobs created before both data sources were rejected can carry a parent and a
    # data_run_id; keep the data_run_id (what the job trains on, and what the 422 asks for)
    # so the retry isn't blocked by a stored parent the caller cannot override.
    if job_type == JobType.training.value and parent_job_id and config.get("data_run_id"):
        parent_job_id = ""
        config.pop("parent_job_id", None)
    return _RetryPlan(
        job_type=JobType(job_type),
        config=config,
        parent_job_id=parent_job_id,
        recipe=str(job.get("recipe") or ""),
        user_id=str(job.get("user_id") or ""),
    )


@router.post(
    "/{job_id}/retry",
    status_code=201,
    response_model=Job,
    operation_id="retry_job",
    responses=_ADMISSION_422,
    summary=(
        "Retry/rerun a FAILED or cancelled job (SDG, training, or eval) by cloning its original"
        " request config, with `overrides` applied. Called by the frontend when the user"
        " confirms the card validate_retry_job rendered."
    ),
)
async def retry_job(
    job_id: str,
    http_request: Request,
    overrides: dict[str, Any] | None = None,
) -> Job:
    """Clone a failed/cancelled job's original config into a new job of the same type.

    Generalized from the former eval-only path: the shared mirror.clone drops each
    type's runtime/lineage fields from the pre-dispatch snapshot and applies any
    caller `overrides` (the rerun-with-a-tweak case). Morty can't call this: it calls
    validate_retry_job, and the user's Confirm on that card calls this. Goes through job
    admission, so the retried job's LLM endpoints are checked exactly like a fresh create."""
    plan = await _plan_retry(job_id, overrides)
    config, parent_job_id = plan.config, plan.parent_job_id

    async def before_insert(repo: Repository) -> None:
        if plan.job_type == JobType.eval:
            await _persist_metric_set(config, parent_job_id, repo.conn)

    user_id = http_request.headers.get("X-Forwarded-User", "") or plan.user_id
    row, _ = await admit_job(
        plan.job_type,
        config,
        recipe=plan.recipe,
        parent_job_id=parent_job_id,
        user_id=user_id,
        retry_of=job_id,
        prechecks=plan.prechecks,
        dependencies=_locked_dependency_check(
            config,
            parent_job_id,
            {"training": "data_run_id", "eval": "eval_data_run_id"}.get(plan.job_type.value, ""),
            training=plan.job_type == JobType.training,
        ),
        before_insert=before_insert,
    )

    for w in plan.warnings:
        logger.warning("%s job retry validation: %s", plan.job_type.value, w)
    logger.info("Retrying %s job %s as %s", plan.job_type.value, job_id[:8], row["id"][:8])
    response = _job_response(row)
    _strip_eval_api_keys(response)
    return response


@router.post(
    "/{job_id}/retry/validate",
    response_model=ValidatedJobConfig,
    operation_id="validate_retry_job",
    responses=_ADMISSION_422,
    summary=(
        "Retry/rerun a FAILED or cancelled job (SDG, training, or eval) UNCHANGED: clones its"
        " original request config and presents it for user confirmation (for eval the new"
        " scores land in the same Evaluation tab comparison group). The UI renders a"
        " confirmation card; the user clicks confirm to submit the retry. To change settings,"
        " validate a new config with the job type's validate tool instead. Do NOT call"
        " signal_subagent_completion in this turn — wait for the user."
    ),
)
async def validate_retry_job(
    job_id: str,
    overrides: dict[str, Any] | None = None,
) -> ValidatedJobConfig:
    """Validate a retry without creating it: the checks retry_job runs before its insert, and
    the facts the confirmation card shows."""
    plan = await _plan_retry(job_id, overrides)
    config, parent_job_id = plan.config, plan.parent_job_id
    # The overrides too: the card returns them (retry_overrides), and config_json drops flat
    # args beside it, so a key sent there never reaches the normalized config.
    credential_error = inline_credential_error(config) or inline_credential_error(overrides or {})
    if credential_error:
        raise HTTPException(status_code=422, detail=[credential_error])
    async with get_pool().acquire() as conn:
        errors = await plan.prechecks(Repository(conn))
    # After the prechecks, as in admission: they can stamp fields the GPU estimate reads.
    budget_error = gpu_budget_error(plan.job_type, config)
    if budget_error:
        errors.append(budget_error)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    model_checks = await check_models_or_raise(plan.job_type.value, config)

    # The parent is shown on its own, and create_job takes it out of the stored config.
    config.pop("parent_job_id", None)
    # The prechecks pinned the approved benchmark recipe into the config. The card shows its
    # facts but not the recipe itself: Confirm pins it again from the stored job.
    definition = config.get("evaluation")
    recipe = definition.pop("recipe", None) if isinstance(definition, dict) else None
    card = ValidatedJobConfig(
        job_type=plan.job_type,
        config=config,
        parent_job_id=parent_job_id,
        warnings=plan.warnings,
        retry_of=job_id,
        retry_overrides=overrides or {},
        benchmark=_benchmark_view(recipe, config),
        model_checks=_model_check_views(model_checks),
    )
    if plan.job_type == JobType.sdg:
        card.prompts = _recipe_prompts(await _sdg_display_config(config))
        card.output_prompt = next((p.text for p in card.prompts if p.role == "output"), None)
        return card
    data_key = "data_run_id" if plan.job_type == JobType.training else "eval_data_run_id"
    async with get_pool().acquire() as conn:
        data_run = str(config.get(data_key) or "") or await _resolve_data_run(
            Repository(conn), parent_job_id, ""
        )
    card.data_record_count = await _dataset_record_count(data_run)
    if plan.job_type == JobType.training:
        card.trainer_default_fields = _trainer_default_fields(config)
        # As validate_training_job: GRPO's dataset warnings, skipped with a data_path (the
        # count describes data_run_id, not the file the worker trains on).
        if not config.get("data_path"):
            count = card.data_record_count
            card.warnings = [
                *card.warnings,
                *_grpo_n_train_warning(config, count),
                *_grpo_skipped_rows_warning(config, count),
            ]
    return card


# ---------------------------------------------------------------------------
# Job validation endpoints (MCP-facing, no DB insert)
# ---------------------------------------------------------------------------


@router.post(
    "/sdg/validate",
    response_model=ValidatedJobConfig,
    operation_id="validate_sdg_job",
    responses=_ADMISSION_422,
    summary=(
        "Validate an SDG job config and present it for user confirmation. "
        "The UI renders a confirmation card — the user clicks confirm to submit. "
        "Do NOT call signal_subagent_completion in this turn — wait for the user. "
        "Use mode 'preview' for a ~10 sample test run first, then 'create' for the full run."
    ),
)
async def validate_sdg_job(
    request: SDGJobRequest,
) -> ValidatedJobConfig:
    config = request.model_dump(exclude_none=True)
    parent_job_id = config.pop("parent_job_id", "")
    credential_error = inline_credential_error(config)
    if credential_error:
        raise HTTPException(status_code=422, detail=credential_error)
    display_config = await _sdg_display_config(config)
    model_checks = await check_models_or_raise(JobType.sdg.value, config)
    prompts = _recipe_prompts(display_config)
    output = next((p.text for p in prompts if p.role == "output"), None)
    return ValidatedJobConfig(
        job_type=JobType.sdg,
        config=config,
        parent_job_id=parent_job_id,
        output_prompt=output,
        prompts=prompts,
        model_checks=_model_check_views(model_checks),
    )


def _model_check_views(results: list[CheckResult]) -> list[ModelCheckResult]:
    return [ModelCheckResult(**r.to_dict()) for r in results]


async def _sdg_display_config(config: dict[str, Any]) -> dict[str, Any]:
    """The config stores `<prompt:...>` refs (small at emission); resolve them to full text for
    the review card only, keeping `config` ref-form for create to store. Fails closed (422) if a
    ref has no stored prompt — the card must show real text."""
    refs = find_prompt_refs(config)
    if not refs:
        return config
    async with get_pool().acquire() as conn:
        repo = Repository(conn)
        contents = {rid: await repo.get_prompt_content(rid) for rid in refs}
    missing = sorted(rid for rid, text in contents.items() if text is None)
    if missing:
        raise HTTPException(
            status_code=422,
            detail=(
                "SDG config references prompt(s) with no stored text: "
                + ", ".join(missing)
                + " — call show_prompt with the full text first, then use the"
                " returned <prompt:...> reference in the config."
            ),
        )
    resolved: dict[str, Any] = resolve_prompt_refs(config, contents.get)
    return resolved


def _output_column_name(config: dict[str, Any]) -> str | None:
    """Name of the column whose `system_prompt` is the output prompt — the column
    whose output becomes the assistant turn in an SFT processor template (referenced
    via `{{column}}`). Returns None when it can't be identified confidently (no blind
    "last column with a system_prompt" fallback — that risked treating a sampler's
    prompt as the output prompt)."""
    columns = config.get("columns")
    if not isinstance(columns, list):
        return None
    by_name = {c.get("name"): c for c in columns if isinstance(c, dict)}
    for proc in config.get("processors") or []:
        if not isinstance(proc, dict):
            continue
        template = proc.get("template")
        messages = template.get("messages") if isinstance(template, dict) else None
        if not isinstance(messages, list):
            continue
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            raw_content = msg.get("content")
            content = raw_content if isinstance(raw_content, str) else ""
            ref = re.search(r"\{\{\s*(\w+)\s*\}\}", content)
            if not ref:
                continue
            col = by_name.get(ref.group(1))
            prompt = col.get("system_prompt") if isinstance(col, dict) else None
            if isinstance(prompt, str) and prompt.strip():
                return ref.group(1)
    return None


def _output_prompt(config: dict[str, Any]) -> str | None:
    """The output/system prompt the teacher follows, resolved authoritatively from
    the config. Thin wrapper over `_recipe_prompts` kept for existing callers."""
    return next((p.text for p in _recipe_prompts(config) if p.role == "output"), None)


def _prompt_label(column: str) -> str:
    """Human card heading for an input-generator column (e.g. 'support_ticket' ->
    'Support ticket prompt')."""
    words = column.replace("_", " ").strip()
    return f"{words[:1].upper()}{words[1:]} prompt" if words else "Input prompt"


def _recipe_prompts(config: dict[str, Any]) -> list[PromptView]:
    """Every reviewable system prompt in an SDG recipe, in generation order (input
    generators first, output last), each tagged with its column and role. This is
    what the confirmation card renders, so the user reviews ALL prompts the recipe
    carries — a ticket-generation prompt and an output prompt, not just one."""
    columns = config.get("columns")
    if not isinstance(columns, list):
        return []
    output_col = _output_column_name(config)
    inputs: list[PromptView] = []
    output_view: PromptView | None = None
    for col in columns:
        if not isinstance(col, dict):
            continue
        name = col.get("name")
        prompt = col.get("system_prompt")
        if not isinstance(name, str) or not isinstance(prompt, str) or not prompt.strip():
            continue
        text = prompt.strip()
        if name == output_col:
            output_view = PromptView(
                role="output", label=_prompt_label(name), column=name, text=text
            )
        else:
            inputs.append(
                PromptView(role="input", label=_prompt_label(name), column=name, text=text)
            )
    return inputs + ([output_view] if output_view else [])


def _sdg_prompt_slots(config: dict[str, Any]) -> list[tuple[dict[str, Any], str, str, str]]:
    """Every (container, key, role, label) slot in an SDG config that holds a reviewable
    prompt: each column's `system_prompt` and each processor template's system message.
    These are the large, duplicated fields (the output system prompt / rubric / output-format
    appears in both a column system_prompt and the SFT processor's system turn) that bloat a
    config."""
    slots: list[tuple[dict[str, Any], str, str, str]] = []
    for col in config.get("columns") or []:
        if isinstance(col, dict) and "system_prompt" in col:
            slots.append((col, "system_prompt", "system_prompt", str(col.get("name", ""))))
    for proc in config.get("processors") or []:
        if not isinstance(proc, dict):
            continue
        template = proc.get("template")
        messages = template.get("messages") if isinstance(template, dict) else None
        if not isinstance(messages, list):
            continue
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "system" and "content" in msg:
                slots.append((msg, "content", "processor_system", str(proc.get("name", ""))))
    return slots


async def _refify_and_own_prompts(
    repo: Repository,
    config: dict[str, Any],
    *,
    user_id: str,
    conversation_id: str = "",
) -> dict[str, Any]:
    """Replace inline prompt text in `config` with `<prompt:...>` refs and claim
    ownership of every referenced row for `user_id`. Mutates `config` in place.

    Idempotent: a field that is already a ref (agent path) is left as-is and its row
    is just owned; inline text (recipe form path) is stored (content_sha256 dedups to
    one row) and swapped for its ref. Placeholder tokens and empty strings are skipped.
    """
    for container, key, role, label in _sdg_prompt_slots(config):
        value = container.get(key)
        if prompt_ref_id(value) is not None:
            continue  # already a ref — ownership is claimed below
        if not isinstance(value, str) or not value.strip() or is_placeholder(value):
            continue
        content_sha256 = hashlib.sha256(value.encode("utf-8")).hexdigest()
        row = await repo.create_prompt(
            prompt_id=f"{PROMPT_ID_PREFIX}{uuid.uuid4().hex}",
            content=value,
            content_sha256=content_sha256,
            created_at=datetime.now(UTC),
            user_id=user_id,
            conversation_id=conversation_id,
            role=role,
            label=label,
        )
        container[key] = make_prompt_ref(str(row["id"]))
    # Claim ownership of all referenced rows — including rows show_prompt created
    # ownerless on the agent path (MCP has no auth header), now that the real user is
    # known at the frontend-called confirm.
    await repo.stamp_prompts_user(find_prompt_refs(config), user_id)
    return config


class CloneSdgForEvalRequest(BaseModel):
    training_job_id: str = Field(
        ...,
        description=(
            "The completed training job the eval set is for. Its parent SDG"
            " recipe (teacher model, prompts, SFT format) is mirrored exactly."
        ),
    )
    num_records: int = Field(
        ...,
        gt=0,
        description="Number of held-out eval records the user asked for.",
    )


class ClonedSdgConfig(BaseModel):
    config: dict[str, Any] = Field(
        description="A ready-to-validate SDG config mirroring the training SDG recipe."
    )
    train_sdg_job_id: str = Field(
        description="The SDG job this config was cloned from (the model's training SDG)."
    )
    note: str


def _coerce_config(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    return raw if isinstance(raw, dict) else {}


@router.post(
    "/sdg/clone-for-eval",
    response_model=ClonedSdgConfig,
    operation_id="clone_sdg_config_for_eval",
    summary=(
        "Build the eval-set SDG config for a trained model by mirroring its"
        " training SDG recipe verbatim (teacher model, prompts, SFT format);"
        " only num_records changes. For a purely synthetic task, re-running"
        " generates fresh held-out inputs. For a document-grounded task it"
        " re-seeds from the SAME source documents, so the eval is freshly"
        " regenerated but NOT a disjoint held-out split — the platform's"
        " input-overlap check runs at validate time either way. Pass the"
        " returned `config` straight to validate_sdg_job. Use this instead"
        " of hand-assembling an eval SDG."
    ),
)
async def clone_sdg_config_for_eval(
    request: CloneSdgForEvalRequest,
    db: asyncpg.Connection = Depends(_get_db),
) -> ClonedSdgConfig:
    """Deterministically mirror a model's training SDG recipe for its eval set.

    Replaces the error-prone manual clone: resolving the training job's parent
    SDG and copying its teacher/prompts/format by hand is exactly where a weak
    driver drifts (wrong teacher, reworded prompt) or loops (polling get_job to
    'verify' overlap). This returns the mirrored config in one call."""
    repo = Repository(db)
    training = await repo.get_job(request.training_job_id)
    if not training:
        raise HTTPException(
            status_code=404,
            detail=f"training job {request.training_job_id[:8]} not found",
        )
    train_sdg_id = str(training.get("parent_job_id") or "")
    if not train_sdg_id:
        raise HTTPException(
            status_code=422,
            detail=(
                "training job has no parent SDG job, so its teacher/prompt/format"
                " cannot be cloned automatically — build the eval SDG from the"
                " training config manually"
            ),
        )
    sdg = await repo.get_job(train_sdg_id)
    if not sdg:
        raise HTTPException(
            status_code=404,
            detail=f"parent SDG job {train_sdg_id[:8]} not found",
        )
    # Mirror the WHOLE generation recipe; only the sample count changes. The shared
    # mirror.clone carries every field except SDG's non-recipe ones (sample count +
    # lineage + mode) so recipe-defining fields carry over automatically — an
    # allowlist silently dropped constraints/tool_configs, giving the eval different
    # generation behavior despite the "only num_records changes" promise.
    cloned = mirror.clone(
        sdg.get("config"),
        mirror.SDG_MIRROR,
        overrides={"num_records": request.num_records},
    )
    if not cloned.get("columns"):
        raise HTTPException(
            status_code=422,
            detail=(
                f"parent SDG job {train_sdg_id[:8]} has no columns to mirror —"
                " its config is empty or in an unexpected shape"
            ),
        )
    # Document-grounded recipes re-seed from the SAME source chunks as training
    # (document_ids is mirrored), so re-running regenerates fresh text but is NOT a
    # disjoint held-out split. Purely synthetic recipes do get fresh held-out draws.
    # Either way the input-overlap check still runs at validate time.
    held_out_note = (
        " It re-seeds from the SAME source documents as training, so the eval is"
        " freshly regenerated but NOT a disjoint held-out split; the platform"
        " flags input overlap when you validate the eval job."
        if cloned.get("document_ids")
        else " Fresh generation yields fresh held-out inputs; the platform still"
        " flags any input overlap when you validate the eval job."
    )
    return ClonedSdgConfig(
        config=cloned,
        train_sdg_job_id=train_sdg_id,
        note=(
            "Mirrors the training SDG recipe (teacher, prompts, SFT format)"
            " verbatim; only num_records changed. Pass `config` to"
            " validate_sdg_job." + held_out_note
        ),
    )


@router.post(
    "/training/validate",
    response_model=ValidatedJobConfig,
    operation_id="validate_training_job",
    responses=_ADMISSION_422,
    summary=(
        "Validate a training job config and present it for user confirmation. "
        "The UI renders a confirmation card with ALL parameters — do NOT output "
        "a markdown table, parameter list, or config summary before or after this "
        "tool call. Write ONE short sentence, then call this tool. "
        "Do NOT call signal_subagent_completion in this turn — wait for the user. "
        "Any hyperparameter you mention to the user must be an explicit field in "
        "this config; fields you leave unset use the trainer default and the card "
        "shows them as such — do not state a value you did not set. "
        "Set parent_job_id to chain from a completed SDG job, or data_run_id to train"
        " on a dataset run (upload or split) — never both."
    ),
)
async def validate_training_job(
    request: TrainingJobRequest,
) -> ValidatedJobConfig:
    """Validate a training job config without creating it."""
    config = request.model_dump(exclude_none=True, exclude_unset=True)
    parent_job_id = config.pop("parent_job_id", "")

    async with get_pool().acquire() as conn:
        errors = await _validate_training_data(config, parent_job_id, conn)
        model_errors, model_warnings = await _validate_model_source(config, conn)
        errors.extend(model_errors)
        credential_error = inline_credential_error(config)
        if credential_error:
            errors.append(credential_error)
        budget_error = gpu_budget_error(JobType.training, config)
        if budget_error:
            errors.append(budget_error)
        if errors:
            raise HTTPException(status_code=422, detail=errors)
        # Resolve the run the job will ACTUALLY train on: an explicit data_run_id
        # (e.g. a split complement) takes precedence over the parent SDG's full
        # output, matching _resolve_training_data_run and the overlap check. Resolving
        # parent-first here showed a split-trained job the full SDG size on the card.
        data_run_id = str(config.get("data_run_id") or "")
        data_run = data_run_id or await _resolve_data_run(Repository(conn), parent_job_id, "")

    model_checks = await check_models_or_raise(JobType.training.value, config)
    record_count = await _dataset_record_count(data_run)
    # With a data_path the worker trains on that file, not data_run_id, so the count would
    # describe the wrong data (the row-count check skips data_path for the same reason).
    if not config.get("data_path"):
        model_warnings += _grpo_n_train_warning(config, record_count)
        model_warnings += _grpo_skipped_rows_warning(config, record_count)

    return ValidatedJobConfig(
        job_type=JobType.training,
        config=config,
        parent_job_id=parent_job_id,
        data_record_count=record_count,
        trainer_default_fields=_trainer_default_fields(config),
        warnings=model_warnings,
        model_checks=_model_check_views(model_checks),
    )


# ---------------------------------------------------------------------------
# Duration stats
# ---------------------------------------------------------------------------


@router.get(
    "/stats/duration",
    operation_id="get_job_duration_stats",
    summary="Average duration in seconds for completed jobs, grouped by type.",
)
async def get_job_duration_stats(
    db: asyncpg.Connection = Depends(_get_db),
) -> dict[str, float]:
    rows = await db.fetch(
        """
        SELECT type,
               EXTRACT(EPOCH FROM AVG(completed_at - started_at)) AS avg_seconds
          FROM jobs
         WHERE status = 'succeeded'
           AND started_at IS NOT NULL
           AND completed_at IS NOT NULL
         GROUP BY type
        """
    )
    return {row["type"]: round(row["avg_seconds"], 1) for row in rows}


# ---------------------------------------------------------------------------
# Job CRUD
# ---------------------------------------------------------------------------


def _warnings_ack_token(warnings: list[str]) -> str:
    """Short digest of a validation warning set, returned on a warning 422 and echoed
    back as acknowledge_warnings to proceed. Binding the acknowledgment to the exact
    warnings means a changed config (different warnings -> different token) forces a
    fresh decision, so an unseen warning can never be suppressed by a stale one."""
    return hashlib.sha256("\n".join(sorted(warnings)).encode()).hexdigest()[:12]


@router.post(
    "/eval/validate",
    response_model=ValidatedJobConfig,
    operation_id="validate_eval_job",
    responses=_ADMISSION_422,
    summary=(
        "Validate an eval job config and present it for user confirmation."
        " Do NOT call signal_subagent_completion in this turn — wait for the user."
        " Set parent_job_id to chain from a completed SDG job, or"
        " eval_data_run_id to use an uploaded dataset."
    ),
)
async def validate_eval_job(
    request: EvalJobRequest,
) -> ValidatedJobConfig:
    """Validate an eval job config without creating it."""
    config = request.model_dump(exclude_none=True, exclude_unset=True)
    parent_job_id = config.pop("parent_job_id", "")
    acknowledge_warnings = str(config.pop("acknowledge_warnings", "") or "")

    async with get_pool().acquire() as conn:
        errors = await _eval_static_errors(config, parent_job_id, conn)
    credential_error = inline_credential_error(config)
    if credential_error:
        errors.append(credential_error)
    budget_error = gpu_budget_error(JobType.eval, config)
    if budget_error:
        errors.append(budget_error)
    recipe = None
    if not errors:
        recipe, pin_errors = await _pin_benchmark(config, approved=False)
        errors.extend(pin_errors)
    if errors:
        raise HTTPException(status_code=422, detail=errors)

    # Before the decision warnings: an eval whose judge fails can't score, so there's nothing to
    # decide. No DB connection is held while it runs.
    model_checks = await check_models_or_raise(JobType.eval.value, config)

    # Read after the check: another eval on the dataset may have been created while it ran.
    async with get_pool().acquire() as conn:
        # Paraphrase guardrail: comparison groups key on the exact rubric
        # text, so a re-typed (even slightly reworded) criterion set would
        # fork the dataset's row in the Evaluation tab. Warn — do not
        # block — when the submitted criterion names match an earlier eval
        # on this dataset but the descriptions differ.
        warnings = await _rubric_drift_warning(config, parent_job_id, conn)
        warnings.extend(await _training_sdg_mirror_warning(config, parent_job_id, conn))
        warnings.extend(await _eval_overlap_warning(config, parent_job_id, conn))
        # Count the run the eval job actually scores: an explicit eval_data_run_id (e.g. a
        # held-out split) wins over the parent's output, as in resolve_parent_artifacts.
        eval_data_run_id = str(config.get("eval_data_run_id") or "")
        data_run = eval_data_run_id or await _resolve_data_run(Repository(conn), parent_job_id, "")

    # A decision-requiring warning blocks the confirm card until the user weighs in:
    # surface it as a TOOL ERROR (not a 200 + card) so the model relays it and gets a
    # decision FIRST, instead of stacking a present_options on an already-rendered card.
    # The acknowledgment is bound to THIS warning set via a token: the model re-validates
    # with acknowledge_warnings=<token> once the user accepts. A changed config yields a
    # different warning set (and token), so a stale/blanket acknowledgment can never
    # suppress a warning the user has not seen.
    token = _warnings_ack_token(warnings) if warnings else ""
    if warnings and acknowledge_warnings != token:
        raise HTTPException(
            status_code=422,
            detail=[
                "WARNING (needs a user decision - NOT a config error to silently fix):",
                *warnings,
                "Relay the warning(s) to the user and ask whether to proceed or use a"
                " different eval set. If they accept, re-call validate_eval_job with"
                f' acknowledge_warnings="{token}" (copy this token verbatim) to get the'
                " confirmation card. Do NOT present a confirmation card or stack options"
                " until they decide.",
            ],
        )

    record_count = await _dataset_record_count(data_run)

    return ValidatedJobConfig(
        job_type=JobType.eval,
        config=config,
        parent_job_id=parent_job_id,
        data_record_count=record_count,
        warnings=warnings,
        benchmark=_benchmark_view(recipe, config),
        model_checks=_model_check_views(model_checks),
    )


async def _rubric_drift_warning(
    config: dict[str, Any], parent_job_id: str, db: asyncpg.Connection
) -> list[str]:
    """Warn when submitted criteria shadow an earlier eval's rubric.

    Looks at existing eval jobs on the same dataset (same parent job
    or eval_data_run_id) and compares criterion sets: same names with
    different descriptions means the judge will score something
    slightly different, and the new eval will NOT share a comparison
    group with the old ones.
    """
    inline = [c for c in (config.get("rubric") or []) if isinstance(c, dict) and c.get("name")]
    if not inline:
        return []

    data_run_id = str(config.get("eval_data_run_id") or "")
    repo = Repository(db)
    candidates = await repo.list_jobs(job_type=JobType.eval)
    submitted = {str(c["name"]): str(c.get("description", "")) for c in inline}
    for job in candidates:
        cfg = _coerce_config(job.get("config"))
        same_dataset = (data_run_id and str(cfg.get("eval_data_run_id") or "") == data_run_id) or (
            parent_job_id and job.get("parent_job_id") == parent_job_id
        )
        if not same_dataset:
            continue
        existing = {
            str(c["name"]): str(c.get("description", ""))
            for c in (cfg.get("rubric") or [])
            if isinstance(c, dict) and c.get("name")
        }
        if not existing or set(existing) != set(submitted):
            continue
        if existing == submitted:
            return []  # exact reuse — nothing to warn about
        changed = sorted(n for n in existing if existing[n] != submitted.get(n, existing[n]))
        return [
            "this dataset already has evals with these rubric criteria"
            f" but different descriptions (changed: {', '.join(changed)})."
            " Scores will NOT be comparable across the two, and the new"
            " eval gets its own row in the Evaluation tab. Reuse the"
            " earlier criteria verbatim (copy them from the previous"
            " eval's config) unless the user explicitly wants different"
            " criteria."
        ]
    return []


_SdgSignature = tuple[tuple[str, ...], tuple[str, ...], str, tuple[str, ...], tuple[str, ...]]


def _sdg_signature(cfg: Any) -> _SdgSignature | None:
    """What defines an SDG pipeline's task AND its input distribution.

    Teacher models + system prompts alone are not enough: `clone_sdg_config_for_eval`
    treats `topic`, `document_ids`, and the sampler columns as recipe-defining too,
    so two configs with the same teacher+output prompt but a different document set
    or topic generate a DIFFERENT task. Folding those in stops a different-input eval
    set from being flagged `recipe_match` / passing the mirror check. Returns sorted
    tuples so ordering doesn't matter; `None` when unparseable or carrying no signal."""
    cfg = _coerce_config(cfg)
    models = tuple(
        sorted(
            str(m["model"])
            for m in (cfg.get("model_configs") or [])
            if isinstance(m, dict) and m.get("model")
        )
    )
    prompts = tuple(
        sorted(
            str(c["system_prompt"])
            for c in (cfg.get("columns") or [])
            if isinstance(c, dict) and c.get("system_prompt")
        )
    )
    topic = str(cfg.get("topic") or "")
    document_ids = tuple(sorted(str(d) for d in (cfg.get("document_ids") or []) if d))
    # Column identity (name/type), so a different sampler set is a different task
    # even when the output system prompt is unchanged.
    columns = tuple(
        sorted(
            str(c.get("name") or c.get("column_type") or "")
            for c in (cfg.get("columns") or [])
            if isinstance(c, dict) and (c.get("name") or c.get("column_type"))
        )
    )
    if not models and not prompts and not topic and not document_ids and not columns:
        return None
    return models, prompts, topic, document_ids, columns


async def _training_sdg_mirror_warning(
    config: dict[str, Any], parent_job_id: str, db: asyncpg.Connection
) -> list[str]:
    """Warn when an eval set for a trained model was NOT generated by the same
    SDG pipeline that produced the model's training data.

    A tuned model can only be scored fairly on the task it was trained for, so
    the eval-data SDG must reuse the training-data SDG's teacher model and
    output system prompt (regenerating only fresh inputs for held-out
    isolation). We compare the two SDG configs' (teacher models, system prompts)
    signatures and warn — do not block — on divergence.

    Best-effort: silent when the lineage can't be resolved from job rows — the
    eval data is an uploaded dataset / split rather than a chained SDG job
    (no `parent_job_id`), or the training data did not chain from an SDG job
    (trained from a split/upload, or the SDG ran in an earlier, absent job).
    Those gaps are why this warns rather than blocks."""
    training_job_id = str(config.get("training_job_id") or "")
    if not training_job_id or not parent_job_id:
        return []  # not an eval-for-trained-model chained from an SDG job

    repo = Repository(db)
    training = await repo.get_job(training_job_id)
    if not training:
        return []
    # The SDG that produced the model's training data — the nearest SDG ancestor,
    # following the lineage chain rather than only the direct parent.
    train_sdg = await lineage.nearest_ancestor(training, "sdg", repo.get_job)
    if not train_sdg:
        return []  # training data not chained from an SDG job -> nothing to mirror
    train_sdg_id = str(train_sdg.get("id") or "")

    eval_sdg = await repo.get_job(str(parent_job_id))
    if not eval_sdg:
        return []

    train_sig = _sdg_signature(train_sdg.get("config"))
    eval_sig = _sdg_signature(eval_sdg.get("config"))
    if not train_sig or not eval_sig or train_sig == eval_sig:
        return []

    # Explain every signature component that diverged — the signature folds in
    # topic/document_ids/columns too, so building diffs for only teacher+prompt
    # left a topic/doc/column-only change showing an empty "differs in: )".
    diffs: list[str] = []
    if train_sig[0] != eval_sig[0]:
        diffs.append(
            f"teacher model (training SDG: {', '.join(train_sig[0]) or 'none'};"
            f" eval SDG: {', '.join(eval_sig[0]) or 'none'})"
        )
    if train_sig[1] != eval_sig[1]:
        diffs.append("output/system prompt")
    if train_sig[2] != eval_sig[2]:
        diffs.append(
            f"topic (training SDG: {train_sig[2] or 'none'}; eval SDG: {eval_sig[2] or 'none'})"
        )
    if train_sig[3] != eval_sig[3]:
        diffs.append("source documents")
    if train_sig[4] != eval_sig[4]:
        diffs.append("columns / sampler set")
    return [
        "this eval set for a trained model was NOT generated by the same SDG"
        f" pipeline as the model's training data (differs in: {'; '.join(diffs)})."
        " A tuned model should be scored on the task it was trained for — reuse"
        f" the training SDG config (job {train_sdg_id}) verbatim: same teacher"
        " model and output system prompt, regenerating only fresh inputs."
    ]


def _record_input_signature(rec: dict[str, Any]) -> str:
    """A stable hash of a record's INPUT content, for overlap detection.

    SDG datasets are the SFT `messages` shape, so the input the model saw is the
    user turn(s); two records with the same user content are the same example
    regardless of the generated answer. Falls back to the whole record when there
    is no `messages` column, so it still works on other dataset shapes."""
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        user = "\n".join(
            str(m.get("content", ""))
            for m in msgs
            if isinstance(m, dict) and m.get("role") == "user"
        ).strip()
        if user:
            return hashlib.sha256(user.encode("utf-8")).hexdigest()
    blob = json.dumps(rec, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


async def _input_signatures(run_id: str) -> set[str]:
    """Input signatures of every record in an MLflow dataset run."""
    from amortized.api.datasets import (
        _find_dataset_artifacts,
        _mlflow_client,
        _parse_records,
    )

    mlflow = _mlflow_client()
    paths = await _find_dataset_artifacts(mlflow, run_id)
    sigs: set[str] = set()
    for path in paths:
        for rec in _parse_records(path, await mlflow.get_artifact(run_id, path)):
            sigs.add(_record_input_signature(rec))
    return sigs


async def _dataset_record_count(run_id: str) -> int | None:
    """Number of records in an MLflow dataset run, or None if it can't be loaded.

    Best-effort: a transient MLflow error must never block an otherwise-valid
    confirmation card, so the count is simply omitted on failure."""
    if not run_id:
        return None
    from amortized.api.datasets import (
        _find_dataset_artifacts,
        _mlflow_client,
        _parse_records,
    )

    try:
        mlflow = _mlflow_client()
        paths = await _find_dataset_artifacts(mlflow, run_id)
        total = 0
        for path in paths:
            total += sum(1 for _ in _parse_records(path, await mlflow.get_artifact(run_id, path)))
        return total if paths else None
    except Exception:
        logger.warning("record count: failed to load dataset %s", run_id[:8], exc_info=True)
        return None


async def _resolve_data_run(repo: Repository, parent_job_id: str, data_run_id: str) -> str:
    """MLflow run holding a dataset, from either a parent job or a direct run id."""
    if parent_job_id:
        job = await repo.get_job(parent_job_id)
        if job:
            run = str(job.get("mlflow_run_id") or "")
            if run:
                return run
            # Parent row exists but its run id isn't populated — fall through to the
            # explicit data_run_id rather than returning "" (which silently disabled
            # the downstream leakage/overlap check).
    return data_run_id


async def _resolve_training_data_run(repo: Repository, training_job_id: str) -> str:
    """MLflow run holding the data a training job actually trained on.

    Prefer the exact `data_run_id` the job used (e.g. a split complement), else the
    nearest dataset-producing ancestor's MLflow run — walking the lineage chain, so
    this resolves even when the dataset producer is more than one hop upstream."""
    training = await repo.get_job(training_job_id)
    if not training:
        return ""
    data_run_id = str(lineage.job_ref(training, "data_run_id") or "")
    if data_run_id:
        return data_run_id
    producer = await lineage.nearest_ancestor(
        training, lineage.DATASET_PRODUCER_TYPES, repo.get_job
    )
    return str(producer.get("mlflow_run_id") or "") if producer else ""


async def _eval_overlap_warning(
    config: dict[str, Any], parent_job_id: str, db: asyncpg.Connection
) -> list[str]:
    """Warn when an eval set for a trained model reuses the model's training inputs.

    Resolves the eval dataset and the model's training dataset to their MLflow
    runs, loads both, and intersects per-record input signatures. Any overlap
    means the model would be scored on inputs it already trained on (leakage).
    Warn — do not block.

    Best-effort: silent when either dataset can't be resolved or loaded (the same
    lineage gaps as the mirror check), so a transient MLflow error never blocks
    an otherwise-valid eval."""
    training_job_id = str(config.get("training_job_id") or "")
    if not training_job_id:
        return []  # not an eval for a trained model

    repo = Repository(db)
    # Resolve the run the eval ACTUALLY scores on: an explicit eval_data_run_id
    # (e.g. a split complement) takes precedence over the parent SDG's full output,
    # matching how the job itself and _persist_metric_set resolve it (eval_data_run_id
    # first, parent only as fallback). Resolving parent-first here compared the whole
    # SDG set — which includes the model's training split — producing a false leakage
    # warning (or masking a real one) for a split-complement eval.
    eval_data_run_id = str(config.get("eval_data_run_id") or "")
    eval_run = eval_data_run_id or await _resolve_data_run(repo, parent_job_id, "")
    train_run = await _resolve_training_data_run(repo, training_job_id)
    if not eval_run or not train_run:
        return []

    if eval_run == train_run:
        return [
            "the eval dataset is the model's training dataset — the model would be"
            " scored entirely on data it trained on. Use a held-out eval set."
        ]

    try:
        eval_sigs = await _input_signatures(eval_run)
        train_sigs = await _input_signatures(train_run)
    except Exception:
        logger.warning("eval overlap check: failed to load datasets", exc_info=True)
        return []
    if not eval_sigs or not train_sigs:
        return []

    overlap = eval_sigs & train_sigs
    if not overlap:
        return []
    return [
        f"{len(overlap)} of {len(eval_sigs)} eval records reuse inputs the model"
        " already saw in training — the eval would be scored partly on its own"
        " training data (leakage). Regenerate the held-out set with fresh inputs"
        " before evaluating."
    ]


@router.get(
    "",
    response_model=list[Job],
    operation_id="list_jobs",
    summary="List all jobs, optionally filtered by status or type (sdg, training).",
)
async def get_jobs(
    status: JobStatus | None = None,
    type: JobType | None = None,
    db: asyncpg.Connection = Depends(_get_db),
) -> list[Job]:
    from amortized.config import settings as _settings

    repo = Repository(db)
    rows = await core_list_jobs(
        repo,
        status=status,
        job_type=type,
        k8s_namespace=_settings.compute_namespace,
    )
    return [_job_response(row) for row in rows]


@router.get(
    "/{job_id}",
    response_model=Job,
    operation_id="get_job",
    summary=(
        "Get full job details including status, config, timestamps, and MLflow "
        "run ID. Use to check job status or inspect configuration."
    ),
)
async def get_job_detail(
    job_id: str,
    db: asyncpg.Connection = Depends(_get_db),
) -> Job:
    repo = Repository(db)
    row = await core_get_job(repo, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return _job_response(row)


@router.delete(
    "/{job_id}",
    response_model=Job,
    operation_id="cancel_job",
    summary="Cancel a running job. Only works on jobs with status 'pending' or 'running'.",
)
async def cancel_job(
    job_id: str,
    db: asyncpg.Connection = Depends(_get_db),
) -> Job:
    repo = Repository(db)
    try:
        row = await core_cancel_job(repo, job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found") from exc
    except InvalidJobStateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _job_response(row)


# Upper bound on how many log lines a single request may ask for, so a caller
# cannot force an unbounded tail slice / response.
_MAX_LOG_TAIL = 5000


async def _mlflow_log_fallback(mlflow_run_id: str | None, tail: int) -> list[str] | None:
    """Return the tail of the console log persisted to a job's MLflow run
    (``logs/amortized-job.log``, uploaded by worker._wrap_job_logging), or None if
    unavailable. Used when the live pod is gone (K8s TTL cleanup)."""
    if not mlflow_run_id:
        return None
    from amortized.config import settings as _settings
    from amortized.core.mlflow_client import MLflowClient

    if not _settings.mlflow_tracking_uri:
        return None
    try:
        client = MLflowClient(_settings.mlflow_tracking_uri)
        return await client.read_artifact_tail(mlflow_run_id, "logs/amortized-job.log", tail)
    except Exception as exc:
        logger.warning("MLflow log fallback failed for run %s: %s", mlflow_run_id, exc)
        return None


@router.get(
    "/{job_id}/logs",
    operation_id="get_job_logs",
    summary=(
        "Get container logs for a job. Use to diagnose failed jobs. "
        "Returns the last N lines (default 100)."
    ),
)
async def get_job_logs(
    job_id: str,
    tail: int = 100,
    db: asyncpg.Connection = Depends(_get_db),
) -> dict[str, Any]:
    tail = max(1, min(tail, _MAX_LOG_TAIL))
    repo = Repository(db)
    row = await core_get_job(repo, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    lines: list[str] = []
    live_msg: str | None = None
    if row.get("execution_owner") == "evalhub":
        from amortized.db.evalhub import EvalHubRepository
        from amortized.integrations.evalhub.client import logs

        execution = await EvalHubRepository(repo).get(job_id)
        if execution and execution.get("remote_id"):
            try:
                lines = await logs(execution, tail)
            except Exception:
                live_msg = "Engine logs temporarily unavailable"
        elif execution and execution.get("serving_handle"):
            row["backend_handle"] = execution["serving_handle"]
        else:
            return {"job_id": job_id, "logs": [], "message": "Preparing evaluation dependencies"}
        if execution and execution.get("remote_id"):
            return {"job_id": job_id, "logs": lines, "message": live_msg or "", "source": "evalhub"}
    handle = deserialize_handle(row.get("backend_handle"))
    if handle is None:
        live_msg = "No backend handle — job may not have started"
    else:
        try:
            backend = get_backend(handle.backend_name)
        except KeyError:
            live_msg = f"Backend {handle.backend_name!r} not available"
        else:
            try:
                async for line in backend.logs(handle):
                    lines.append(line)
                    if len(lines) > tail:
                        lines = lines[-tail:]
            except Exception as exc:
                logger.warning("Failed to fetch live logs for job %s: %s", job_id, exc)
                live_msg = str(exc)

    if lines:
        return {"job_id": job_id, "logs": lines}

    # No live logs (the pod was cleaned up after the job finished) — fall back to the
    # console log persisted to the job's MLflow run (worker._wrap_job_logging).
    persisted = await _mlflow_log_fallback(row.get("mlflow_run_id"), tail)
    if persisted is not None:
        return {"job_id": job_id, "logs": persisted, "source": "mlflow"}

    return {"job_id": job_id, "logs": [], "message": live_msg or "No logs available"}


@router.get(
    "/{job_id}/artifacts",
    operation_id="get_job_artifacts",
    summary=(
        "Get the MLflow artifact URI for a completed job. Use to locate "
        "training outputs or SDG datasets in the artifact store."
    ),
)
async def get_job_artifacts(
    job_id: str,
    db: asyncpg.Connection = Depends(_get_db),
) -> dict[str, Any]:
    """Return MLflow artifact URI for a completed job."""
    repo = Repository(db)
    row = await core_get_job(repo, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    mlflow_run_id = row.get("mlflow_run_id", "")
    if not mlflow_run_id:
        return {
            "job_id": job_id,
            "artifact_uri": "",
            "message": "No MLflow run ID — job may not have completed",
        }

    artifact_uri = await _resolve_mlflow_artifact_uri(mlflow_run_id)
    return {
        "job_id": job_id,
        "mlflow_run_id": mlflow_run_id,
        "artifact_uri": artifact_uri,
    }


@router.get(
    "/{job_id}/eval-results",
    operation_id="get_eval_results",
    summary=(
        "Get aggregate eval metrics for a completed eval job: per-model"
        " rubric criterion scores and job-health diagnostics (error and"
        " empty rates)."
    ),
)
async def get_eval_results(
    job_id: str,
    db: asyncpg.Connection = Depends(_get_db),
) -> dict[str, Any]:
    """Return the parsed eval_results/metrics.json for an eval job."""
    repo = Repository(db)
    row = await core_get_job(repo, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if row.get("type") != "eval":
        raise HTTPException(status_code=400, detail=f"Job {job_id} is not an eval job")

    if row.get("execution_owner") == "evalhub":
        from amortized.db.evalhub import EvalHubRepository
        from amortized.integrations.evalhub.results import hub_link, present

        execution = await EvalHubRepository(repo).get(job_id)
        return {
            "job_id": job_id,
            "mlflow_run_id": row.get("mlflow_run_id", ""),
            "results": present(execution, row) if execution else None,
            "evalhub": hub_link(execution) if execution else None,
        }

    mlflow_run_id = row.get("mlflow_run_id", "")
    if row.get("status") != "succeeded" or not mlflow_run_id:
        return {
            "job_id": job_id,
            "results": None,
            "message": f"Eval results not available yet (status: {row.get('status')})",
        }

    from amortized.config import settings as _settings

    if not _settings.mlflow_tracking_uri:
        raise HTTPException(status_code=503, detail="MLflow tracking URI not configured")

    import json as _json

    from amortized.core.mlflow_client import MLflowClient

    client = MLflowClient(_settings.mlflow_tracking_uri)
    metrics_text = await client.get_artifact_text(mlflow_run_id, "eval_results/metrics.json")
    if not metrics_text:
        return {
            "job_id": job_id,
            "results": None,
            "message": "No eval_results/metrics.json artifact on the MLflow run",
        }
    try:
        results = _json.loads(metrics_text).get("results", {})
    except ValueError:
        raise HTTPException(
            status_code=502, detail="Corrupt metrics.json artifact on the MLflow run"
        ) from None

    return {"job_id": job_id, "mlflow_run_id": mlflow_run_id, "results": results}


@router.post(
    "/{job_id}/delete",
    status_code=204,
    operation_id="delete_job",
    summary="Permanently delete a job record. Only works on cancelled or failed jobs.",
)
async def delete_job(
    job_id: str,
    db: asyncpg.Connection = Depends(_get_db),
) -> None:
    repo = Repository(db)
    try:
        await core_delete_job(repo, job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found") from exc
    except InvalidJobStateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
