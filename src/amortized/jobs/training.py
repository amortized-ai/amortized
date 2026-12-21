"""Training job builder — LoRA SFT, OSFT, (LoRA) GRPO, DPO, GKD via Training Hub."""

from __future__ import annotations

import logging
import os
import shlex
from typing import Any

import amortized.config as config_mod
from amortized.backends import Resources
from amortized.core.mlflow_client import MLflowClient
from amortized.jobs.base import JobBuildResult
from amortized.jobs.common import (
    merge_lora_load_args,
    resolve_training_model,
    set_mlflow_run_tag,
    training_display_name,
    validate_training_parent,
)

logger = logging.getLogger("amortized.jobs.training")

_TRAINING_HUB_FIELD_MAP: dict[str, str] = {
    "model_name_or_path": "model_path",
    "num_train_epochs": "num_epochs",
    "per_device_train_batch_size": "micro_batch_size",
    "max_length": "max_seq_len",
    "output_dir": "ckpt_output_dir",
}

ALGO_ALIASES: dict[str, str] = {
    "lora": "lora_sft",
    "qlora": "lora_sft",
    "qlora_sft": "lora_sft",
    # "classifier" now means the dedicated classification-head path (best accuracy + calibration
    # for fixed-label classification). "embedding" stays the contrastive embedding/router path.
    "classifier": "classifier_sft",
    "embedding": "embedding_sft",
}

_TRAINING_HUB_SKIP_KEYS = {
    "algorithm",
    "engine",
    "use_peft",
    "qlora",
    "bnb_4bit_quant_type",
    "bnb_4bit_compute_dtype",
    "lora_target_modules",
    "model_id",
    "model",
    "num_samples",
    "compute",
    "task_description",
    "method",
    "dataset_job_id",
    "topic",
    "model_job_id",
    "training_job_id",
    "data_run_id",
    "resume_model_name",
    # amortized-side scheduling knob (CPU vs 1 GPU for embedding_sft); consumed by the
    # builder's Resources(), not a thub parameter — keep it out of the generated config.yaml.
    "train_on_gpu",
}

_GRPO_ALGORITHMS = ("lora_grpo", "grpo")
_LORA_ALGORITHMS = ("lora_sft", "lora_grpo")

# Rewrites an adapter's base_model_name_or_path, the model merge_lora.py loads the adapter onto.
_SET_ADAPTER_BASE = (
    "import json, sys; p = sys.argv[1] + '/adapter_config.json'; c = json.load(open(p));"
    " c['base_model_name_or_path'] = sys.argv[2]; json.dump(c, open(p, 'w'), indent=2)"
)
_MERGED_EXPORT_DIR = "/amortized/work/merged_export"

# Args `thub grpo` (full fine-tuning, verl only) raises on; the LoRA ones are rejected by the
# API, the rest are lora_grpo/ART-only settings that would otherwise abort the run at startup.
_FULL_GRPO_UNSUPPORTED = (
    "backend",
    "concurrency",
    "rollout_fn",
    "tasks",
    "lora_r",
    "lora_alpha",
    "target_modules",
    "max_lora_rank",
    "max_grad_norm",
)


def _training_hub_config_yaml(algorithm: str, config: dict[str, Any]) -> str:
    import yaml

    thub_config: dict[str, Any] = {}
    for key, value in config.items():
        if key in _TRAINING_HUB_SKIP_KEYS or value is None:
            continue
        if key == "output_dir" and algorithm == "gepa":
            thub_config["output_dir"] = value
            continue
        th_key = _TRAINING_HUB_FIELD_MAP.get(key, key)
        thub_config[th_key] = value

    output_dir = config.get("output_dir", "/amortized/work/output")
    if algorithm == "gepa":
        thub_config.setdefault("output_dir", output_dir)
    else:
        thub_config.setdefault("ckpt_output_dir", output_dir)
        thub_config.setdefault("data_output_dir", output_dir + "/processed_data")

    if algorithm in ("sft", "osft"):
        # sft and osft share the instructlab-training path, so `thub sft`/`thub osft` take the
        # same knobs: effective_batch_size, max_seq_len, max_tokens_per_gpu, and a *required*
        # learning_rate. (`thub sft` rejects max_batch_len — "not a recognized sft parameter" —
        # and errors on a missing learning_rate.) A caller-provided learning_rate is preserved;
        # osft's unfreeze_rank_ratio flows through the generic field map from the job config.
        batch = thub_config.pop("micro_batch_size", 2)
        thub_config.setdefault("effective_batch_size", batch * 4)
        thub_config.setdefault("max_seq_len", 2048)
        thub_config.setdefault("max_tokens_per_gpu", 4096)
        thub_config.setdefault("learning_rate", 2e-5)
    elif algorithm == "lora_sft":
        # `thub lora-sft` is one process even on several GPUs (model splitting, not data
        # parallel), so it runs micro = effective_batch_size // gradient_accumulation_steps.
        # Derive effective from per-device x grad-accum so the caller's per-device batch is
        # what actually runs; without one, keep the established default of 8, rounded down to
        # a multiple of grad-accum (at least one sample per step). training-hub >= 0.12.2
        # rejects an effective batch that grad-accum doesn't divide; 0.12.1 floor-divided it,
        # so this is the batch those runs actually trained with.
        micro = thub_config.pop("micro_batch_size", None)
        grad_accum = int(thub_config.get("gradient_accumulation_steps") or 1)
        if micro is not None:
            thub_config.setdefault("effective_batch_size", int(micro) * grad_accum)
        else:
            thub_config.setdefault("effective_batch_size", max(1, 8 // grad_accum) * grad_accum)
        thub_config.setdefault("max_seq_len", 2048)
        # `thub lora-sft` runs as a single process (no torchrun), so with nproc_per_node > 1 the
        # extra GPUs would sit idle. enable_model_splitting shards the model across all visible
        # GPUs (device_map="balanced"). An explicit enable_model_splitting in the config wins.
        if int(thub_config.get("nproc_per_node") or 1) > 1:
            thub_config.setdefault("enable_model_splitting", True)
    elif algorithm == "embedding_sft":
        # Contrastive embedding fine-tuning (classifiers/routers). It uses
        # ``batch_size`` (not micro_batch_size) and has none of the SFT/OSFT
        # sequence-packing knobs, so drop the fields the generic map produced
        # that embedding_sft would only warn-and-ignore.
        batch = thub_config.pop("micro_batch_size", None)
        if batch is not None:
            thub_config.setdefault("batch_size", batch)
        for irrelevant in ("max_seq_len", "data_output_dir"):
            thub_config.pop(irrelevant, None)
    elif algorithm in _GRPO_ALGORITHMS:
        # `thub lora-grpo` / `thub grpo` (verl backend) have their own knob set: no sequence
        # packing, epochs are num_iterations, and the GPU count is n_gpus (one Ray/verl
        # launcher process).
        epochs = thub_config.pop("num_epochs", None)
        if epochs is not None:
            thub_config.setdefault("num_iterations", epochs)
        thub_config["n_gpus"] = int(thub_config.pop("nproc_per_node", None) or 1)
        for irrelevant in (
            "micro_batch_size",
            "max_seq_len",
            "data_output_dir",
            "gradient_accumulation_steps",
            "text_column",
            "label_column",
        ):
            thub_config.pop(irrelevant, None)
        thub_config["reward_type"] = config.get("reward_type") or "math"
        if algorithm == "lora_grpo":
            thub_config.setdefault("backend", "verl")
        else:
            for unsupported in _FULL_GRPO_UNSUPPORTED:
                thub_config.pop(unsupported, None)
        thub_config.setdefault("max_prompt_length", 2048)
        # training-hub's math prep takes validation rows from rows[n_train:n_train + n_val], so a
        # dataset with <= n_train rows yields an empty val.parquet, which verl always loads and
        # cannot read ("BatchSize must be greater than 0"). n_val=0 makes it reuse up to 50
        # training rows instead; validation never runs (test_freq=-1), so training keeps all rows.
        thub_config.setdefault("n_val", 0)
    elif algorithm == "classifier_sft":
        # Classification-head fine-tuning (`thub classifier-sft`): uses ``batch_size`` (not
        # micro_batch_size) and has no sequence-packing knobs. ``use_peft`` is globally skipped
        # (it means LoRA-marker for the generative path), but classifier_sft consumes it, so
        # re-add it here. max_seq_len (from max_length) and task/trust_remote_code/revision/
        # options_column/tokens_column flow through the generic map.
        batch = thub_config.pop("micro_batch_size", None)
        if batch is not None:
            thub_config.setdefault("batch_size", batch)
        thub_config.pop("data_output_dir", None)
        if config.get("use_peft") is not None:
            thub_config["use_peft"] = config["use_peft"]
        if config.get("use_peft") and config.get("learning_rate") is None:
            # A decoder head trained with LoRA collapses to one class at the 2e-5 encoder
            # default (training-hub classifier_sft docs: use ~1e-4..1e-3). Caller value wins.
            thub_config["learning_rate"] = 1e-4
        # lora_target_modules is globally skipped too (the generative LoRA path doesn't take
        # it), but classifier_sft does; unset -> training-hub uses PEFT's per-architecture
        # targets, falling back to all-linear (e.g. ModernBERT, Qwen3.5).
        if config.get("lora_target_modules"):
            thub_config["lora_target_modules"] = list(config["lora_target_modules"])

    result: str = yaml.dump(thub_config, default_flow_style=False, sort_keys=False)
    return result


async def _resolve_parent_base_model(training_job_id: str) -> str:
    """Get the original base model name from the parent training job."""
    from amortized.db.connection import get_pool
    from amortized.db.repository import Repository

    async with get_pool().acquire() as conn:
        parent = await Repository(conn).get_job(training_job_id)
    if not parent:
        return "unknown"
    parent_config = parent.get("config") or {}
    return str(
        parent_config.get("model_name_or_path", "")
        or parent_config.get("model_id", "unknown")
    )


async def build(
    job: dict[str, Any],
    config: dict[str, Any],
    config_files: dict[str, str],
) -> JobBuildResult:
    # Strip before alias resolution so a whitespace-padded value (e.g. " embedding_sft ")
    # resolves the same way the admission estimator does (estimate_gpu_demand strips too) —
    # otherwise the builder could request a GPU for a job the estimator admitted as CPU-only.
    algorithm = config.get("algorithm", "sft").strip().replace("-", "_")
    algorithm = ALGO_ALIASES.get(algorithm, algorithm)

    model_pre_commands: list[str] = []
    resume_parent: dict[str, Any] | None = None
    # The parent model as resolved inside the pod (downloaded, merged if LoRA): the base a LoRA
    # child's adapter is merged into after training. config["model_name_or_path"] is reset to
    # the parent's original HF base below, for lineage.
    parent_model_path = ""
    resume_run_id = ""
    if config.get("training_job_id"):
        resume_parent, resume_run_id = await validate_training_parent(config)
        _, model_path, model_pre_commands = await resolve_training_model(
            config, skip_display_name=True
        )
        config = dict(config)
        if any("merge_lora.py" in cmd for cmd in model_pre_commands):
            logger.warning(
                "Resuming from a LoRA parent exported as a bare adapter: it will be merged"
                " into its base model before training, which continues on the merged weights."
            )
        if model_path.startswith("$"):
            resolved_path = "/amortized/work/served_model/checkpoint"
            model_pre_commands.append(
                f'ln -sfn "{model_path}" {resolved_path}'
            )
            model_path = resolved_path
        config["model_name_or_path"] = model_path
        parent_model_path = model_path
    if config.get("training_job_id") or algorithm in _LORA_ALGORITHMS:
        assets_dir = os.path.join(os.path.dirname(__file__), "assets")
        for asset in ("merge_lora.py", "patch_model_config.py"):
            with open(os.path.join(assets_dir, asset)) as f:
                config_files[asset] = f.read()

    thub_input = config
    grpo_source = str(config.get("data_path") or "")
    reward_type = str(config.get("reward_type") or "math")
    # Local datasets always need flattening into one JSONL. A HuggingFace dataset ID does too
    # for math (training-hub's math prep only opens local files); tool_call keeps training-hub's
    # own HF tool-call loader.
    is_hf_id = bool(grpo_source) and "://" not in grpo_source and not grpo_source.startswith("/")
    if algorithm in _GRPO_ALGORITHMS and (
        grpo_source.startswith("/") or (is_hf_id and reward_type == "math")
    ):
        assets_dir = os.path.join(os.path.dirname(__file__), "assets")
        with open(os.path.join(assets_dir, "prepare_grpo_data.py")) as f:
            config_files["prepare_grpo_data.py"] = f.read()
        grpo_jsonl = "/amortized/work/grpo_data.jsonl"
        model_pre_commands.append(
            shlex.join([
                "python3",
                "/amortized/prepare_grpo_data.py",
                reward_type,
                grpo_source,
                grpo_jsonl,
                str(config.get("text_column") or ""),
                str(config.get("label_column") or ""),
            ])
        )
        thub_input = {**config, "data_path": grpo_jsonl}

    config_files["config.yaml"] = _training_hub_config_yaml(algorithm, thub_input)

    # Raw SDG parquet uses large_string columns, which leave embedding_sft's encoded
    # labels as strings (training crashes with "too many dimensions 'str'"). Only the
    # job's own downloaded copy is rewritten, never a caller-supplied data_path.
    data_path = str(config.get("data_path") or "")
    if algorithm == "embedding_sft" and data_path.startswith("/amortized/work/"):
        assets_dir = os.path.join(os.path.dirname(__file__), "assets")
        with open(os.path.join(assets_dir, "normalize_parquet_strings.py")) as f:
            config_files["normalize_parquet_strings.py"] = f.read()
        model_pre_commands.append(
            f"python3 /amortized/normalize_parquet_strings.py {shlex.quote(data_path)}"
        )

    if resume_parent is not None:
        parent_config = resume_parent.get("config") or {}
        config["model_name_or_path"] = str(
            parent_config.get("model_name_or_path", "")
            or parent_config.get("model_id", "unknown")
        )
        config["resume_model_name"] = await training_display_name(
            resume_parent, resume_run_id
        )
    thub_subcommand = algorithm.replace("_", "-")
    thub_config_path = "/amortized/config.yaml"
    if algorithm in _GRPO_ALGORITHMS:
        # Multimodal checkpoints (e.g. Qwen3.5) need language_model_only for the vLLM rollouts;
        # detect it in the pod from the model's HF config, as OSFT's mini_trainer does. The
        # mounted config is read-only, so thub reads the patched copy.
        assets_dir = os.path.join(os.path.dirname(__file__), "assets")
        with open(os.path.join(assets_dir, "grpo_language_model_only.py")) as f:
            config_files["grpo_language_model_only.py"] = f.read()
        thub_config_path = "/amortized/work/config.yaml"
        model_pre_commands.append(
            "python3 /amortized/grpo_language_model_only.py"
            f" /amortized/config.yaml {thub_config_path}"
        )
    cmd = ["thub", thub_subcommand, "--config", thub_config_path]

    output_dir = config.get("output_dir", "/amortized/work/output")
    post_cmd = (
        f"mlflow artifacts log-artifacts -l {shlex.quote(output_dir)} -r $MLFLOW_RUN_ID -a model"
    )
    if algorithm in _LORA_ALGORITHMS:
        # Every LoRA run exports full weights, merged here into the model it trained on, as
        # model/hf_format/final/ (the layout full fine-tunes export), so eval and resume load
        # it directly. That model may exist only in this pod (a parent job resolved by the
        # pre-commands, #600). The bare adapter is kept under adapter/.
        base_model = parent_model_path or str(config.get("model_name_or_path") or "")
        if algorithm == "lora_grpo":
            # verl keeps a PEFT adapter per save; the last one is the trained adapter. Its
            # checkpoints/ also hold FSDP model/optimizer shards, which must not be uploaded.
            adapters = shlex.quote(output_dir) + "/checkpoints/global_step_*/actor/lora_adapter"
            adapter = '"$ADAPTER"'
            export_steps = [
                f'ADAPTER=$(ls -d {adapters} | sort -V | tail -1) && test -n "$ADAPTER"'
            ]
        else:
            adapter = shlex.quote(output_dir)
            export_steps = []
        # merge_lora.py (and strip_vision_lora.py) load the base named in adapter_config.json.
        # verl writes it as null, and lora_sft writes the path it loaded, so set it explicitly.
        export_steps.append(
            f"python3 -c {shlex.quote(_SET_ADAPTER_BASE)} {adapter} {shlex.quote(base_model)}"
        )
        if algorithm == "lora_grpo":
            # verl puts LoRA on every linear layer, including a multimodal checkpoint's vision
            # tower (e.g. Qwen3.5), which text-only GRPO never trains and text-only merges reject.
            assets_dir = os.path.join(os.path.dirname(__file__), "assets")
            with open(os.path.join(assets_dir, "strip_vision_lora.py")) as f:
                config_files["strip_vision_lora.py"] = f.read()
            export_steps.append(
                f"python3 /amortized/strip_vision_lora.py {adapter}" + merge_lora_load_args(config)
            )
        # The adapter is uploaded before the merge, so a failed merge (an architecture
        # merge_lora.py can't load, OOM, an adapter that learned nothing) still keeps it.
        export_steps += [
            f"mlflow artifacts log-artifacts -l {adapter} -r $MLFLOW_RUN_ID -a adapter",
            f"python3 /amortized/merge_lora.py {adapter} {_MERGED_EXPORT_DIR}/hf_format/final"
            + merge_lora_load_args(config),
            f"mlflow artifacts log-artifacts -l {_MERGED_EXPORT_DIR} -r $MLFLOW_RUN_ID -a model",
        ]
        post_cmd = " && ".join(export_steps)
    elif algorithm == "grpo":
        # Full GRPO checkpoints are FSDP shards only (training-hub doesn't save HF weights), so
        # merge the last one into model/hf_format/<step>/ — the sft/osft layout that eval,
        # serving and resume read.
        steps = shlex.quote(output_dir) + "/checkpoints/global_step_*"
        export = "/amortized/work/grpo_export"
        post_cmd = (
            f'CKPT=$(ls -d {steps} | sort -V | tail -1) && test -n "$CKPT"'
            " && python3 -m verl.model_merger merge --backend fsdp"
            f' --local_dir "$CKPT/actor" --target_dir "{export}/hf_format/$(basename "$CKPT")"'
            f" && mlflow artifacts log-artifacts -l {export} -r $MLFLOW_RUN_ID -a model"
        )

    # embedding_sft trains in-process via SentenceTransformerTrainer (single device, no torchrun;
    # CUDA only if available), so it's CPU by DEFAULT (0 GPUs → no nvidia nodeSelector/runtimeclass,
    # schedules anywhere, frees the quota) with an explicit 1-GPU opt-in via train_on_gpu (a GPU is
    # ~100x faster — matters for many epochs / large datasets; see issue #486). nproc_per_node is
    # ignored here (single-device). classifier_sft is likewise single-device: CPU by default with
    # a train_on_gpu opt-in, except a decoder backbone fine-tuned via use_peft (LoRA) needs 1 GPU.
    # All other algorithms scale with nproc_per_node. Keep in sync with estimate_gpu_demand().
    if algorithm == "embedding_sft":
        gpus = 1 if config.get("train_on_gpu") else 0
    elif algorithm == "classifier_sft":
        gpus = 1 if (config.get("train_on_gpu") or config.get("use_peft")) else 0
    else:
        gpus = config.get("nproc_per_node", 1)
    return JobBuildResult(
        command=cmd,
        config_files=config_files,
        pre_commands=model_pre_commands,
        post_commands=[post_cmd],
        resources=Resources(gpus=gpus),
        image=config_mod.job_image("training", config_mod.settings.resolved_training_image_tag),
        resolved_config=dict(config),
        # training-hub's sft/osft memory estimates assume expandable segments; without them
        # the allocator fragments and reserves well beyond what it allocates.
        env=(
            {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            if algorithm in ("sft", "osft")
            else {}
        ),
    )


async def on_success(job: dict[str, Any], mlflow_run_id: str) -> None:
    tracking_uri = config_mod.settings.mlflow_tracking_uri
    if not tracking_uri or not mlflow_run_id:
        return

    config = job.get("config", {})
    algorithm = config.get("algorithm", "sft")
    job_id = job["id"]

    training_job_id = str(config.get("training_job_id", "") or "").strip()
    resume_model_name: str | None = None
    if training_job_id:
        from amortized.db.connection import get_pool
        from amortized.db.repository import Repository
        from amortized.jobs.common import training_display_name

        async with get_pool().acquire() as conn:
            parent = await Repository(conn).get_job(training_job_id)
        if parent:
            parent_config = parent.get("config") or {}
            base_model = str(
                parent_config.get("model_name_or_path", "")
                or parent_config.get("model_id", "unknown")
            )
            parent_run_id = parent.get("mlflow_run_id", "")
            if parent_run_id:
                resume_model_name = await training_display_name(parent, parent_run_id)
        else:
            base_model = "unknown"
    else:
        base_model = config.get("model_name_or_path", config.get("model_id", "unknown"))
    short_name = base_model.split("/")[-1]
    model_name = f"{short_name}-{algorithm}-{job_id[:8]}"

    try:
        client = MLflowClient(tracking_uri)
        if resume_model_name:
            description = (
                f"Fine-tuned {base_model} via {algorithm} (job {job_id[:8]},"
                f" resumed from {resume_model_name})"
            )
        else:
            description = f"Fine-tuned {base_model} via {algorithm} (job {job_id[:8]})"
        registered = await client.register_model(model_name, mlflow_run_id, description)
        if not registered:
            logger.warning("Job %s succeeded but model registration failed", job_id)
            return

        run = await client.get_run(mlflow_run_id)
        run_name = run["info"].get("run_name", job_id[:8])
        display_name = f"mdl-{run_name}"
        await set_mlflow_run_tag(mlflow_run_id, "model_display_name", display_name)
        await client.set_registered_model_tag(model_name, "model_display_name", display_name)

        # Tag the model kind so eval routes correctly: embedding -> centroid eval,
        # classifier -> head-classifier eval, generative -> judge/serving eval. Resolve the
        # alias first (classifier -> classifier_sft, embedding -> embedding_sft).
        resolved_algo = ALGO_ALIASES.get(algorithm, algorithm)
        if resolved_algo == "embedding_sft":
            model_type = "embedding"
        elif resolved_algo == "classifier_sft":
            model_type = "classifier"
        else:
            model_type = "generative"
        await set_mlflow_run_tag(mlflow_run_id, "model_type", model_type)
        await client.set_registered_model_tag(model_name, "model_type", model_type)

        topic = config.get("topic", "")
        if not topic:
            parent_id = job.get("parent_job_id", "")
            if parent_id:
                from amortized.db.connection import get_pool
                async with get_pool().acquire() as conn:
                    parent = await conn.fetchrow(
                        "SELECT mlflow_run_id FROM jobs WHERE id = $1", parent_id,
                    )
                if parent and parent["mlflow_run_id"]:
                    try:
                        parent_run = await client.get_run(parent["mlflow_run_id"])
                        parent_tags = {
                            t["key"]: t["value"]
                            for t in parent_run["data"].get("tags", [])
                        }
                        topic = parent_tags.get("dataset_topic", "")
                    except Exception:
                        logger.debug(
                            "Could not resolve topic from parent job %s",
                            parent_id, exc_info=True,
                        )
        if topic:
            await set_mlflow_run_tag(mlflow_run_id, "model_topic", topic)
            await client.set_registered_model_tag(model_name, "model_topic", topic)
    except Exception:
        logger.warning("Failed to register model %s", model_name, exc_info=True)
