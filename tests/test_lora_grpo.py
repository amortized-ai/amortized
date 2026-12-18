"""lora_grpo / grpo (training-hub verl backend): validation, thub config, data prep, API checks."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from pydantic import ValidationError

import amortized.jobs
from amortized.jobs import training as training_builder
from amortized.jobs.training import _training_hub_config_yaml
from amortized.models import TrainingJobRequest

ASSETS = Path(amortized.jobs.__file__).parent / "assets"
ASSET = ASSETS / "prepare_grpo_data.py"
_LMO_CMD = (
    "python3 /amortized/grpo_language_model_only.py"
    " /amortized/config.yaml /amortized/work/config.yaml"
)


def _asset(path: Path = ASSET) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _grpo(**kw: Any) -> TrainingJobRequest:
    return TrainingJobRequest(algorithm="lora_grpo", model_name_or_path="m", **kw)


class TestGRPOValidation:
    def test_defaults_accepted(self) -> None:
        assert _grpo().reward_type is None

    @pytest.mark.parametrize("reward", ["math", "tool_call"])
    def test_training_hub_reward_types_accepted(self, reward: str) -> None:
        assert _grpo(reward_type=reward).reward_type == reward

    @pytest.mark.parametrize("reward", ["verl", "custom", "python"])
    def test_other_reward_types_rejected(self, reward: str) -> None:
        with pytest.raises(ValidationError):
            _grpo(reward_type=reward)

    def test_rollouts_must_split_across_workers(self) -> None:
        with pytest.raises(ValidationError, match="divisible"):
            _grpo(prompt_batch_size=3, group_size=3)
        with pytest.raises(ValidationError, match="divisible"):
            _grpo(prompt_batch_size=10, group_size=4, nproc_per_node=8)
        assert _grpo(prompt_batch_size=16, group_size=4, nproc_per_node=2).group_size == 4

    def test_other_algorithms_ignore_grpo_checks(self) -> None:
        req = TrainingJobRequest(
            algorithm="lora_sft", model_name_or_path="m", group_size=3, prompt_batch_size=3
        )
        assert req.algorithm == "lora_sft"


_GRPO_BASE: dict[str, Any] = {
    "algorithm": "lora_grpo",
    "model_name_or_path": "Qwen/Qwen3-0.6B",
    "data_path": "/amortized/work/grpo_data.jsonl",
}


class TestGRPOThubConfig:
    def _parsed(self, **kw: Any) -> dict[str, Any]:
        return dict(yaml.safe_load(_training_hub_config_yaml("lora_grpo", {**_GRPO_BASE, **kw})))

    def test_defaults(self) -> None:
        parsed = self._parsed()
        assert parsed["model_path"] == "Qwen/Qwen3-0.6B"
        assert parsed["ckpt_output_dir"] == "/amortized/work/output"
        assert parsed["reward_type"] == "math"
        assert parsed["backend"] == "verl"
        assert parsed["n_gpus"] == 1
        assert parsed["max_prompt_length"] == 2048
        assert parsed["n_val"] == 0
        for key in ("data_output_dir", "max_seq_len", "micro_batch_size", "nproc_per_node"):
            assert key not in parsed

    def test_maps_amortized_fields(self) -> None:
        parsed = self._parsed(
            num_train_epochs=3,
            nproc_per_node=4,
            per_device_train_batch_size=2,
            max_length=4096,
            gradient_accumulation_steps=2,
            text_column="text",
            label_column="category",
            lora_r=32,
            group_size=4,
        )
        assert parsed["num_iterations"] == 3
        assert parsed["n_gpus"] == 4
        assert parsed["lora_r"] == 32
        assert parsed["group_size"] == 4
        for key in (
            "num_epochs",
            "micro_batch_size",
            "max_seq_len",
            "gradient_accumulation_steps",
            "text_column",
            "label_column",
        ):
            assert key not in parsed

    def test_explicit_values_win(self) -> None:
        parsed = self._parsed(reward_type="tool_call", max_prompt_length=4096, n_val=32)
        assert parsed["reward_type"] == "tool_call"
        assert parsed["max_prompt_length"] == 4096
        assert parsed["n_val"] == 32


class TestGRPOBuild:
    @pytest.mark.asyncio
    async def test_converts_downloaded_dataset(self) -> None:
        config = {
            "algorithm": "lora_grpo",
            "model_name_or_path": "m",
            "data_path": "/amortized/work/data/generated_data",
            "label_column": "category",
            "nproc_per_node": 2,
        }
        files: dict[str, str] = {}
        result = await training_builder.build({"id": "g1", "type": "training"}, config, files)
        assert result.command == ["thub", "lora-grpo", "--config", "/amortized/work/config.yaml"]
        assert result.resources.gpus == 2
        assert "prepare_grpo_data.py" in files
        assert result.pre_commands[-1] == _LMO_CMD
        assert result.pre_commands[-2] == (
            "python3 /amortized/prepare_grpo_data.py math /amortized/work/data/generated_data"
            " /amortized/work/grpo_data.jsonl '' category"
        )
        parsed = yaml.safe_load(files["config.yaml"])
        assert parsed["data_path"] == "/amortized/work/grpo_data.jsonl"
        assert parsed["n_gpus"] == 2
        # The persisted config keeps the real source so clones re-download the dataset.
        assert result.resolved_config["data_path"] == "/amortized/work/data/generated_data"
        # The last verl adapter is given its base model, merged into it, and the merged
        # weights become model/hf_format/final/; the adapter itself goes to adapter/.
        [post] = result.post_commands
        assert post.startswith(
            "ADAPTER=$(ls -d /amortized/work/output/checkpoints/global_step_*/actor/lora_adapter"
            ' | sort -V | tail -1) && test -n "$ADAPTER" && python3 -c '
        )
        assert post.endswith(
            ' "$ADAPTER" m && python3 /amortized/strip_vision_lora.py "$ADAPTER"'
            ' && mlflow artifacts log-artifacts -l "$ADAPTER" -r $MLFLOW_RUN_ID -a adapter'
            ' && python3 /amortized/merge_lora.py "$ADAPTER"'
            " /amortized/work/merged_export/hf_format/final"
            " && mlflow artifacts log-artifacts -l /amortized/work/merged_export"
            " -r $MLFLOW_RUN_ID -a model"
        )
        assert "merge_lora.py" in files
        assert files["strip_vision_lora.py"] == (ASSETS / "strip_vision_lora.py").read_text()

    @pytest.mark.asyncio
    async def test_last_adapter_selected_in_shell(self, tmp_path: Path) -> None:
        import subprocess

        for step in (2, 10, 9):
            adapter = tmp_path / "checkpoints" / f"global_step_{step}" / "actor" / "lora_adapter"
            adapter.mkdir(parents=True)
        config = {
            "algorithm": "lora_grpo",
            "model_name_or_path": "m",
            "data_path": "org/ds",
            "output_dir": str(tmp_path),
        }
        result = await training_builder.build({"id": "g3", "type": "training"}, config, {})
        script = result.post_commands[0].split(" && python3")[0] + ' && echo "$ADAPTER"'
        out = subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=True)
        assert out.stdout.strip().endswith("global_step_10/actor/lora_adapter")

    @pytest.mark.asyncio
    async def test_export_records_base_model(self, tmp_path: Path) -> None:
        import subprocess

        adapter = tmp_path / "checkpoints" / "global_step_4" / "actor" / "lora_adapter"
        adapter.mkdir(parents=True)
        # verl's export: peft.LoraConfig(...).to_dict() never sets the base model.
        (adapter / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": None, "r": 32, "peft_type": "LORA"})
        )
        config = {
            "algorithm": "lora_grpo",
            "model_name_or_path": "Qwen/Qwen3.5-2B",
            "data_path": "org/ds",
            "output_dir": str(tmp_path),
        }
        result = await training_builder.build({"id": "g5", "type": "training"}, config, {})
        script = result.post_commands[0].split(" && python3 /amortized/strip_vision_lora.py")[0]
        subprocess.run(["sh", "-c", script], check=True)

        saved = json.loads((adapter / "adapter_config.json").read_text())
        assert saved == {"base_model_name_or_path": "Qwen/Qwen3.5-2B", "r": 32, "peft_type": "LORA"}
        assert _asset(ASSETS / "merge_lora.py")._base_model_id(str(adapter)) == "Qwen/Qwen3.5-2B"

    def test_merge_lora_rejects_null_base(self, tmp_path: Path) -> None:
        (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": None}))
        with pytest.raises(SystemExit, match="no base_model_name_or_path"):
            _asset(ASSETS / "merge_lora.py")._base_model_id(str(tmp_path))

    @pytest.mark.parametrize(
        ("config", "tried"),
        [
            # Gemma 3 keeps its vision config: vLLM needs the processor to serve it.
            ({"vision_config": {}}, ["AutoProcessor"]),
            # Qwen3.5 saves text-only; a processor would send verl down the vision rope path.
            ({"architectures": ["Qwen3_5ForCausalLM"]}, ["AutoTokenizer"]),
        ],
    )
    def test_merge_lora_saves_processor_only_for_multimodal_checkpoints(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        config: dict[str, Any],
        tried: list[str],
    ) -> None:
        import sys
        from types import SimpleNamespace

        (tmp_path / "config.json").write_text(json.dumps(config))
        loaded: list[str] = []

        def loader(name: str) -> SimpleNamespace:
            def from_pretrained(source: str, **_: Any) -> SimpleNamespace:
                loaded.append(name)
                return SimpleNamespace(save_pretrained=lambda out: None)

            return SimpleNamespace(from_pretrained=from_pretrained)

        transformers = SimpleNamespace(
            AutoProcessor=loader("AutoProcessor"), AutoTokenizer=loader("AutoTokenizer")
        )
        monkeypatch.setitem(sys.modules, "transformers", transformers)

        _asset(ASSETS / "merge_lora.py")._save_processing_class(
            "/adapter", "org/base", str(tmp_path), None, {}
        )
        assert loaded == tried

    @pytest.mark.asyncio
    async def test_math_hf_dataset_id_is_converted(self) -> None:
        # training-hub's math prep only opens local files, so an HF ID goes through the asset.
        config = {"algorithm": "lora_grpo", "model_name_or_path": "m", "data_path": "org/ds"}
        files: dict[str, str] = {}
        result = await training_builder.build({"id": "g2", "type": "training"}, config, files)
        assert "prepare_grpo_data.py" in files
        assert result.pre_commands[-2].startswith(
            "python3 /amortized/prepare_grpo_data.py math org/ds "
        )
        parsed = yaml.safe_load(files["config.yaml"])
        assert parsed["data_path"] == "/amortized/work/grpo_data.jsonl"

    @pytest.mark.asyncio
    async def test_tool_call_hf_dataset_id_passes_through(self) -> None:
        # training-hub loads HF tool-call datasets itself.
        config = {
            "algorithm": "lora_grpo",
            "model_name_or_path": "m",
            "data_path": "org/ds",
            "reward_type": "tool_call",
        }
        files: dict[str, str] = {}
        result = await training_builder.build({"id": "g4", "type": "training"}, config, files)
        assert "prepare_grpo_data.py" not in files
        assert yaml.safe_load(files["config.yaml"])["data_path"] == "org/ds"
        assert result.pre_commands == [_LMO_CMD]


class TestPrepareGRPOData:
    def _read(self, path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_math_parquet_dir_auto_columns(self, tmp_path: Path) -> None:
        data = tmp_path / "generated_data"
        data.mkdir()
        table = pa.table(
            {
                "text": pa.array(["refund please", "great app"], pa.large_string()),
                "category": pa.array(["billing", "praise"], pa.large_string()),
            }
        )
        pq.write_table(table, data / "batch_00000.parquet")
        out = tmp_path / "out.jsonl"
        assert _asset().convert("math", str(data), str(out)) == 2
        assert self._read(out)[0] == {"problem": "refund please", "answer": "billing"}

    def test_math_explicit_columns_and_non_string_answer(self, tmp_path: Path) -> None:
        src = tmp_path / "d.jsonl"
        src.write_text(json.dumps({"q": "1+1?", "a": 2, "question": "ignored"}) + "\n")
        out = tmp_path / "out.jsonl"
        _asset().convert("math", str(src), str(out), "q", "a")
        assert self._read(out)[0] == {"problem": "1+1?", "answer": "2"}

    def test_math_missing_answer_column_fails(self, tmp_path: Path) -> None:
        src = tmp_path / "d.jsonl"
        src.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n")
        with pytest.raises(SystemExit, match="reference-answer column"):
            _asset().convert("math", str(src), str(tmp_path / "out.jsonl"))

    def test_tool_call_rows_pass_through(self, tmp_path: Path) -> None:
        data = tmp_path / "generated_data"
        data.mkdir()
        row = {
            "question": "weather in Paris?",
            "tools": [{"name": "get_weather", "parameters": {"city": "string"}}],
            "target_tool_name": "get_weather",
            "target_arguments": {"city": "Paris"},
        }
        pq.write_table(pa.Table.from_pylist([row]), data / "batch_00000.parquet")
        out = tmp_path / "out.jsonl"
        _asset().convert("tool_call", str(data), str(out))
        assert self._read(out) == [row]

    def test_math_hf_dataset_uses_train_else_first_split(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import datasets

        def fake_load(dataset_id: str) -> dict[str, list[dict[str, str]]]:
            assert dataset_id == "HuggingFaceH4/MATH-500"
            return {"test": [{"problem": "1+1?", "answer": "2", "solution": "..."}]}

        monkeypatch.setattr(datasets, "load_dataset", fake_load)
        out = tmp_path / "out.jsonl"
        _asset().convert("math", "HuggingFaceH4/MATH-500", str(out))
        assert self._read(out) == [{"problem": "1+1?", "answer": "2"}]

    def test_empty_dir_fails(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit, match="no parquet"):
            _asset().convert("math", str(tmp_path), str(tmp_path / "out.jsonl"))


class TestGRPOApiChecks:
    @staticmethod
    async def _violations(
        monkeypatch: pytest.MonkeyPatch,
        row: dict[str, Any],
        config: dict[str, Any],
        file_rows: tuple[int, ...] = (100,),
        read: list[str] | None = None,
    ) -> list[str]:
        """The dataset is ``len(file_rows)`` data files holding copies of ``row``; the
        default is one file with a full batch at the default prompt_batch_size."""
        from amortized.api import datasets as datasets_api
        from amortized.api import jobs as jobs_api

        files = {f"batch_{i:05d}.jsonl": n for i, n in enumerate(file_rows)}

        async def _find(_client: object, _run: object) -> list[str]:
            return list(files)

        class _Client:
            async def get_artifact(self, _run: object, path: str) -> bytes:
                if read is not None:
                    read.append(path)
                return path.encode()

        monkeypatch.setattr(datasets_api, "_mlflow_client", lambda: _Client())
        monkeypatch.setattr(datasets_api, "_find_dataset_artifacts", _find)
        monkeypatch.setattr(datasets_api, "_parse_records", lambda p, _b: [row] * files[p])
        return await jobs_api._training_shape_violations(
            {"data_run_id": "r" * 32, "algorithm": "lora_grpo", **config}, "", None
        )

    @pytest.mark.asyncio
    async def test_shape_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert not await self._violations(monkeypatch, {"question": "q", "answer": "a"}, {})
        assert not await self._violations(monkeypatch, {"text": "t", "category": "c"}, {})
        errors = await self._violations(monkeypatch, {"messages": []}, {})
        assert errors and "reference-answer" in errors[0]
        errors = await self._violations(
            monkeypatch, {"text": "t", "category": "c"}, {"label_column": "gold"}
        )
        assert errors and "gold" in errors[0]

    @pytest.mark.asyncio
    async def test_tool_call_shape_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = {"reward_type": "tool_call"}
        single = {"question": "q", "tools": [], "target_tool_name": "f", "target_arguments": {}}
        assert not await self._violations(monkeypatch, single, cfg)
        # Multi-turn traces are documented as unsupported, so validation rejects them.
        # TODO(multi-turn): flip this once multi-turn tool calling is supported.
        errors = await self._violations(monkeypatch, {"messages": []}, cfg)
        assert errors and "multi-turn `messages`" in errors[0] and "single-turn" in errors[0]
        # A row that has the single-turn fields is accepted even alongside `messages`.
        assert not await self._violations(monkeypatch, {**single, "messages": []}, cfg)
        errors = await self._violations(monkeypatch, {"question": "q", "answer": "a"}, cfg)
        assert errors and "single-turn tool-call rows" in errors[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reward_type", ["math", "tool_call"])
    async def test_dataset_smaller_than_one_batch_rejected(
        self, monkeypatch: pytest.MonkeyPatch, reward_type: str
    ) -> None:
        row = (
            {"question": "q", "tools": [], "target_tool_name": "f", "target_arguments": {}}
            if reward_type == "tool_call"
            else {"question": "q", "answer": "a"}
        )
        cfg = {"reward_type": reward_type, "prompt_batch_size": 64}
        errors = await self._violations(monkeypatch, row, cfg, file_rows=(63,))
        assert errors and "prompt_batch_size (64)" in errors[0] and "only 63 rows" in errors[0]
        assert not await self._violations(monkeypatch, row, cfg, file_rows=(64,))
        # Unset prompt_batch_size means training-hub's default of 100.
        errors = await self._violations(monkeypatch, row, {"reward_type": reward_type}, (99,))
        assert errors and "prompt_batch_size (100)" in errors[0]

    @pytest.mark.asyncio
    async def test_row_count_reads_files_until_one_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        row = {"question": "q", "answer": "a"}
        cfg = {"prompt_batch_size": 64}
        read: list[str] = []
        # SDG datasets are several batch files: 40 + 30 rows already make a full batch.
        assert not await self._violations(monkeypatch, row, cfg, (40, 30, 10), read)
        assert read == ["batch_00000.jsonl", "batch_00001.jsonl"]
        errors = await self._violations(monkeypatch, row, cfg, (20, 20, 20))
        assert errors and "only 60 rows" in errors[0]

    @pytest.mark.asyncio
    async def test_n_train_smaller_than_one_batch_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # training-hub trains on min(rows, n_train), so a small n_train fails like a small dataset.
        row = {"question": "q", "answer": "a"}
        cfg = {"prompt_batch_size": 64, "n_train": 50}
        errors = await self._violations(monkeypatch, row, cfg, file_rows=(300,))
        assert errors and "n_train is 50" in errors[0] and "at most 50" in errors[0]
        cfg["n_train"] = 64
        assert not await self._violations(monkeypatch, row, cfg, file_rows=(300,))

    def test_n_train_must_be_positive_integer(self) -> None:
        assert _grpo(n_train=300).n_train == 300
        for bad in (0, "many"):
            with pytest.raises(ValidationError):
                _grpo(n_train=bad)

    @pytest.mark.parametrize(
        ("config", "record_count", "warned"),
        [
            ({"algorithm": "lora_grpo", "n_train": 500}, 300, True),
            ({"algorithm": "lora_grpo", "n_train": 300}, 300, False),
            # Unset n_train (training-hub's 5000 default) never warns.
            ({"algorithm": "lora_grpo"}, 300, False),
            ({"algorithm": "lora_grpo", "n_train": 500}, None, False),
            ({"algorithm": "lora_sft", "n_train": 500}, 300, False),
        ],
    )
    def test_n_train_above_dataset_size_warns(
        self, config: dict[str, Any], record_count: int | None, warned: bool
    ) -> None:
        from amortized.api import jobs as jobs_api

        warnings = jobs_api._grpo_n_train_warning(config, record_count)
        assert bool(warnings) is warned
        if warned:
            assert warnings == [
                "n_train (500) is larger than the dataset (300 rows): training uses all 300 rows."
            ]

    @pytest.mark.parametrize(
        ("config", "record_count", "expected"),
        [
            # verl runs 103 // 64 = 1 step per epoch and drops the other 39 rows.
            (
                {"algorithm": "lora_grpo", "prompt_batch_size": 64},
                103,
                "prompt_batch_size (64) does not divide the 103 training rows: each epoch runs"
                " 1 step and skips 39 rows (37%), a different random set each epoch.",
            ),
            # n_train caps the rows training sees.
            (
                {"algorithm": "grpo", "prompt_batch_size": 64, "n_train": 103},
                1000,
                "each epoch runs 1 step and skips 39 rows",
            ),
            ({"algorithm": "lora_grpo", "prompt_batch_size": 64}, 128, None),
            # 10 of 330 rows (3%) is below the warning share.
            ({"algorithm": "lora_grpo", "prompt_batch_size": 64}, 330, None),
            # Unset: training-hub's defaults (100 prompts, first 5000 rows).
            ({"algorithm": "lora_grpo"}, 10_000, None),
            # No full batch is a validation error, not this warning.
            ({"algorithm": "lora_grpo", "prompt_batch_size": 64}, 20, None),
            ({"algorithm": "lora_grpo", "prompt_batch_size": 64}, None, None),
            ({"algorithm": "lora_sft", "prompt_batch_size": 64}, 103, None),
        ],
    )
    def test_skipped_rows_per_epoch_warns(
        self, config: dict[str, Any], record_count: int | None, expected: str | None
    ) -> None:
        from amortized.api import jobs as jobs_api

        warnings = jobs_api._grpo_skipped_rows_warning(config, record_count)
        if expected is None:
            assert warnings == []
        else:
            assert len(warnings) == 1 and expected in warnings[0]

    @pytest.mark.asyncio
    async def test_callable_params_rejected(self) -> None:
        from amortized.api import jobs as jobs_api

        config = {
            "algorithm": "lora_grpo",
            "model_name_or_path": "m",
            "reward_fn": "evil.module.fn",
        }
        errors = await jobs_api._validate_training_data(config, "", None)  # type: ignore[arg-type]
        assert any("reward_fn" in e and "arbitrary code" in e for e in errors)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["reward-fn", "rollout-fn", "iteration-callback"])
    async def test_hyphenated_callable_params_rejected(self, key: str) -> None:
        from amortized.api import jobs as jobs_api

        # training-hub maps `reward-fn` to --reward-fn, so it must not bypass the check.
        payload = {"algorithm": "lora_grpo", "model_name_or_path": "m", key: "os.system"}
        config = TrainingJobRequest(config_json=json.dumps(payload)).model_dump()
        normalized = key.replace("-", "_")
        assert key not in config and config[normalized] == "os.system"
        errors = await jobs_api._validate_training_data(config, "", None)  # type: ignore[arg-type]
        assert any(normalized in e and "arbitrary code" in e for e in errors)
        # A config that skips the request model (e.g. a stored one) is still caught.
        errors = await jobs_api._validate_training_data(payload, "", None)  # type: ignore[arg-type]
        assert any(key in e and "arbitrary code" in e for e in errors)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("via_config_json", [False, True])
    @pytest.mark.parametrize(
        ("hyphenated", "rows", "expected"),
        [
            ({"n-train": 50, "prompt_batch_size": 64}, 300, "n_train is 50"),
            ({"prompt-batch-size": 128}, 100, "prompt_batch_size (128)"),
        ],
    )
    async def test_hyphenated_keys_reach_row_count_check(
        self,
        monkeypatch: pytest.MonkeyPatch,
        hyphenated: dict[str, int],
        rows: int,
        expected: str,
        via_config_json: bool,
    ) -> None:
        # training-hub reads `n-train` as n_train; the check must see the same value.
        payload = {"algorithm": "lora_grpo", "model_name_or_path": "m", **hyphenated}
        request = (
            TrainingJobRequest(config_json=json.dumps(payload))
            if via_config_json
            else TrainingJobRequest.model_validate(payload)
        )
        config = request.model_dump(exclude_none=True, exclude_unset=True)
        assert not any("-" in k for k in config)
        errors = await self._violations(
            monkeypatch, {"question": "q", "answer": "a"}, config, (rows,)
        )
        assert errors and expected in errors[0]

    @pytest.mark.parametrize("via_config_json", [False, True])
    def test_hyphenated_group_size_reaches_rollout_split_check(self, via_config_json: bool) -> None:
        payload = {"algorithm": "lora_grpo", "model_name_or_path": "m"}
        payload |= {"group-size": 3, "prompt-batch-size": 5}
        with pytest.raises(ValidationError, match=r"prompt_batch_size \(5\) x group_size \(3\)"):
            if via_config_json:
                TrainingJobRequest(config_json=json.dumps(payload))
            else:
                TrainingJobRequest.model_validate(payload)

    def test_nested_hyphenated_config_json_is_dropped(self) -> None:
        # Normalizing `config-json` to config_json must not leave a nested config behind: a
        # resubmitted validate result would expand it and drop the values the card showed.
        inner = {"algorithm": "lora_grpo", "model_name_or_path": "m", "prompt_batch_size": 100}
        outer = {**inner, "prompt_batch_size": 64, "config-json": json.dumps(inner)}
        card = TrainingJobRequest(config_json=json.dumps(outer)).model_dump(
            exclude_none=True, exclude_unset=True
        )
        assert "config_json" not in card and card["prompt_batch_size"] == 64
        resubmitted = TrainingJobRequest.model_validate(card).model_dump(exclude_none=True)
        assert resubmitted["prompt_batch_size"] == 64

    @pytest.mark.parametrize("via_config_json", [False, True])
    def test_request_rejects_key_spelled_both_ways(self, via_config_json: bool) -> None:
        payload = {"algorithm": "lora_grpo", "model_name_or_path": "m", "n-train": 50}
        payload["n_train"] = 60
        with pytest.raises(ValidationError, match="n-train and n_train set the same parameter"):
            if via_config_json:
                TrainingJobRequest(config_json=json.dumps(payload))
            else:
                TrainingJobRequest.model_validate(payload)

    @pytest.mark.asyncio
    async def test_same_key_spelled_twice_rejected(self) -> None:
        from amortized.api import jobs as jobs_api

        config = {"algorithm": "lora_grpo", "group_size": 8, "group-size": 4}
        errors = await jobs_api._validate_training_data(config, "", None)  # type: ignore[arg-type]
        assert any("group-size and group_size set the same parameter" in e for e in errors)

    @pytest.mark.asyncio
    async def test_non_verl_backend_rejected(self) -> None:
        from amortized.api import jobs as jobs_api

        config = {"algorithm": "lora_grpo", "model_name_or_path": "m", "backend": "art"}
        errors = await jobs_api._validate_training_data(config, "", None)  # type: ignore[arg-type]
        assert any("backend" in e and "verl" in e for e in errors)

        config["backend"] = "verl"
        errors = await jobs_api._validate_training_data(config, "", None)  # type: ignore[arg-type]
        assert not any("backend" in e for e in errors)

    @pytest.mark.asyncio
    async def test_lora_grpo_from_training_parent_accepted(self) -> None:
        # #600: a LoRA child of a parent job exports merged full weights, so eval can load it.
        from amortized.api import jobs as jobs_api

        for algorithm in ("lora_grpo", "grpo"):
            config = {"algorithm": algorithm, "training_job_id": "parent-job"}
            errors = await jobs_api._validate_training_data(config, "", None)  # type: ignore[arg-type]
            assert not any("training_job_id" in e for e in errors)


# The math demo config (Qwen3.5-2B on MATH-500): no SDG job or upload needed.
_DEMO_CONFIG: dict[str, Any] = {
    "algorithm": "lora_grpo",
    "model_name_or_path": "Qwen/Qwen3.5-2B",
    "data_path": "HuggingFaceH4/MATH-500",
    "reward_type": "math",
    "n_train": 512,
    "num_train_epochs": 1,
    "prompt_batch_size": 64,
    "group_size": 8,
    "max_prompt_length": 512,
    "max_tokens": 1024,
    "temperature": 1.0,
    "learning_rate": 0.0001,
    "lora_r": 32,
    "lora_alpha": 64,
    "gpu_memory_utilization": 0.4,
    "language_model_only": True,
    "nproc_per_node": 1,
    "topic": "math reasoning grpo demo",
}


class TestDemoPayload:
    def _config(self) -> dict[str, Any]:
        return dict(_DEMO_CONFIG)

    def test_payload_validates(self) -> None:
        req = TrainingJobRequest(**self._config())
        assert req.algorithm == "lora_grpo"
        assert req.reward_type == "math"

    @pytest.mark.asyncio
    async def test_payload_builds(self) -> None:
        files: dict[str, str] = {}
        result = await training_builder.build(
            {"id": "demo", "type": "training"}, self._config(), files
        )
        parsed = yaml.safe_load(files["config.yaml"])
        assert parsed["model_path"] == "Qwen/Qwen3.5-2B"
        assert parsed["data_path"] == "/amortized/work/grpo_data.jsonl"
        assert parsed["num_iterations"] == 1
        assert parsed["n_train"] == 512
        assert parsed["language_model_only"] is True
        assert "HuggingFaceH4/MATH-500" in result.pre_commands[-2]
        assert result.resources.gpus == 1


class TestFullGRPO:
    """algorithm="grpo": full-parameter GRPO (`thub grpo`), same data and rewards as lora_grpo."""

    def test_rollout_split_check_applies(self) -> None:
        with pytest.raises(ValidationError, match="divisible"):
            TrainingJobRequest(
                algorithm="grpo", model_name_or_path="m", prompt_batch_size=3, group_size=3
            )

    def test_thub_config_drops_lora_and_backend(self) -> None:
        parsed = yaml.safe_load(
            _training_hub_config_yaml(
                "grpo",
                {
                    **_GRPO_BASE,
                    "algorithm": "grpo",
                    "num_train_epochs": 2,
                    "nproc_per_node": 4,
                    "lora_r": 16,
                    "max_grad_norm": 1.0,
                    "backend": "art",
                    "concurrency": 8,
                },
            )
        )
        assert parsed["num_iterations"] == 2
        assert parsed["n_gpus"] == 4
        assert parsed["reward_type"] == "math"
        assert parsed["max_prompt_length"] == 2048
        assert parsed["n_val"] == 0
        for key in ("backend", "lora_r", "max_grad_norm", "concurrency", "num_epochs"):
            assert key not in parsed

    @pytest.mark.asyncio
    async def test_build_converts_data_and_exports_hf_format(self) -> None:
        config = {
            "algorithm": "grpo",
            "model_name_or_path": "m",
            "data_path": "/amortized/work/data/generated_data",
            "nproc_per_node": 2,
        }
        files: dict[str, str] = {}
        result = await training_builder.build({"id": "f1", "type": "training"}, config, files)
        assert result.command == ["thub", "grpo", "--config", "/amortized/work/config.yaml"]
        assert result.resources.gpus == 2
        assert "prepare_grpo_data.py" in files
        assert yaml.safe_load(files["config.yaml"])["data_path"] == (
            "/amortized/work/grpo_data.jsonl"
        )
        post = result.post_commands[0]
        assert "python3 -m verl.model_merger merge --backend fsdp" in post
        assert "lora_adapter" not in post
        assert post.endswith(
            "mlflow artifacts log-artifacts -l /amortized/work/grpo_export"
            " -r $MLFLOW_RUN_ID -a model"
        )

    @pytest.mark.asyncio
    async def test_merges_last_checkpoint_into_hf_format(self, tmp_path: Path) -> None:
        import subprocess

        for step in (2, 10, 9):
            (tmp_path / "checkpoints" / f"global_step_{step}" / "actor").mkdir(parents=True)
        config = {
            "algorithm": "grpo",
            "model_name_or_path": "m",
            "data_path": "org/ds",
            "reward_type": "tool_call",
            "output_dir": str(tmp_path),
        }
        result = await training_builder.build({"id": "f2", "type": "training"}, config, {})
        merge = result.post_commands[0].split(" && mlflow")[0]
        # Swap the merger for echo to see which checkpoint and target the shell resolves.
        script = merge.replace("python3 -m verl.model_merger", "echo")
        out = subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=True)
        assert f"--local_dir {tmp_path}/checkpoints/global_step_10/actor" in out.stdout
        assert "--target_dir /amortized/work/grpo_export/hf_format/global_step_10" in out.stdout

    @pytest.mark.asyncio
    async def test_lora_knobs_rejected(self) -> None:
        from amortized.api import jobs as jobs_api

        config = {"algorithm": "grpo", "model_name_or_path": "m", "lora_r": 16}
        errors = await jobs_api._validate_training_data(config, "", None)  # type: ignore[arg-type]
        assert any("lora_r" in e and "lora_grpo" in e for e in errors)
        config = {"algorithm": "lora_grpo", "model_name_or_path": "m", "lora_r": 16}
        errors = await jobs_api._validate_training_data(config, "", None)  # type: ignore[arg-type]
        assert not any("lora_r" in e for e in errors)

    @pytest.mark.asyncio
    async def test_shape_check_applies(self, monkeypatch: pytest.MonkeyPatch) -> None:
        errors = await TestGRPOApiChecks._violations(
            monkeypatch, {"messages": []}, {"algorithm": "grpo"}
        )
        assert errors and errors[0].startswith("training data: grpo needs")


class TestGRPOLanguageModelOnly:
    """Multimodal checkpoints (e.g. Qwen3.5) get language_model_only, detected in the pod."""

    @staticmethod
    def _fake_transformers(monkeypatch: pytest.MonkeyPatch, model_config: object) -> None:
        import sys
        from types import SimpleNamespace

        class LlamaConfig:
            pass

        class Qwen35TextConfig:
            pass

        class Qwen35Config:
            text_config = Qwen35TextConfig()

        class Qwen35MoeTextConfig:
            pass

        class Qwen35MoeConfig:
            text_config = Qwen35MoeTextConfig()

        class Gemma3Config:
            text_config = Qwen35TextConfig()

        class Qwen3VLConfig:
            pass

        def causal(name: str) -> type:
            return type(name, (), {})

        # Mirrors transformers 5.x (the training image's 5.18.0): the top-level Qwen3.5 configs
        # are in BOTH mappings, the causal-LM one resolving to the text-only ForCausalLM.
        # Gemma3 stays causal-only here to exercise the dual-registration branch.
        mapping = {
            LlamaConfig: causal("LlamaForCausalLM"),
            Qwen35TextConfig: causal("Qwen3_5ForCausalLM"),
            Qwen35Config: causal("Qwen3_5ForCausalLM"),
            Qwen35MoeTextConfig: causal("Qwen3_5MoeForCausalLM"),
            Qwen35MoeConfig: causal("Qwen3_5MoeForCausalLM"),
            Gemma3Config: causal("Gemma3ForConditionalGeneration"),
        }
        image_text = {
            Qwen3VLConfig: causal("Qwen3VLForConditionalGeneration"),
            Qwen35Config: causal("Qwen3_5ForConditionalGeneration"),
            Qwen35MoeConfig: causal("Qwen3_5MoeForConditionalGeneration"),
        }
        configs = {
            "llama": LlamaConfig(),
            "qwen3.5": Qwen35Config(),
            "qwen3.5-moe": Qwen35MoeConfig(),
            "qwen3.5-text": Qwen35TextConfig(),
            "gemma3": Gemma3Config(),
            "qwen3-vl": Qwen3VLConfig(),
        }
        auto = SimpleNamespace(
            MODEL_FOR_CAUSAL_LM_MAPPING=mapping,
            MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING=image_text,
        )
        fake = SimpleNamespace(
            AutoConfig=SimpleNamespace(
                from_pretrained=lambda path, **_kw: configs[str(model_config or path)]
            ),
            models=SimpleNamespace(auto=auto),
        )
        monkeypatch.setitem(sys.modules, "transformers", fake)
        monkeypatch.setitem(sys.modules, "transformers.models", fake.models)
        monkeypatch.setitem(sys.modules, "transformers.models.auto", auto)

    def _patched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, **extra: Any
    ) -> dict[str, Any]:
        self._fake_transformers(monkeypatch, None)
        src, dst = tmp_path / "in.yaml", tmp_path / "out.yaml"
        src.write_text(yaml.safe_dump({"model_path": model, "reward_type": "math", **extra}))
        _asset(ASSETS / "grpo_language_model_only.py").patch(str(src), str(dst))
        return dict(yaml.safe_load(dst.read_text()))

    @pytest.mark.parametrize("model", ["qwen3.5", "qwen3.5-moe", "gemma3", "qwen3-vl"])
    def test_multimodal_gets_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
    ) -> None:
        patched = self._patched(tmp_path, monkeypatch, model)
        assert patched["language_model_only"] is True
        assert patched["reward_type"] == "math"

    @pytest.mark.parametrize("model", ["llama", "qwen3.5-text"])
    def test_text_model_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
    ) -> None:
        assert "language_model_only" not in self._patched(tmp_path, monkeypatch, model)

    def test_explicit_value_kept(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        patched = self._patched(tmp_path, monkeypatch, "qwen3.5", language_model_only=False)
        assert patched["language_model_only"] is False

    @pytest.mark.asyncio
    async def test_build_ships_asset_for_both_algorithms(self) -> None:
        for algorithm in ("lora_grpo", "grpo"):
            config = {"algorithm": algorithm, "model_name_or_path": "Qwen/Qwen3.5-2B"}
            files: dict[str, str] = {}
            result = await training_builder.build({"id": "l1", "type": "training"}, config, files)
            assert "grpo_language_model_only.py" in files
            assert result.pre_commands[-1] == _LMO_CMD
            assert result.command[-1] == "/amortized/work/config.yaml"

    @pytest.mark.asyncio
    async def test_other_algorithms_untouched(self) -> None:
        config = {"algorithm": "lora_sft", "model_name_or_path": "Qwen/Qwen3.5-2B"}
        files: dict[str, str] = {}
        result = await training_builder.build({"id": "l2", "type": "training"}, config, files)
        assert "grpo_language_model_only.py" not in files
        assert result.command[-1] == "/amortized/config.yaml"


def _write_adapter(path: Path, tensors: dict[str, bytes], target_modules: list[str]) -> None:
    """Write a minimal PEFT adapter dir: BF16 tensors of shape [len/2] plus adapter_config."""
    import struct

    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for key, raw in tensors.items():
        header[key] = {
            "dtype": "BF16",
            "shape": [len(raw) // 2],
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    encoded = json.dumps(header).encode()
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + b"".join(tensors.values())
    )
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-2B", "target_modules": target_modules})
    )


def _read_adapter(path: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    import struct

    raw = (path / "adapter_model.safetensors").read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + header_len])
    data = raw[8 + header_len :]
    tensors = {
        k: data[v["data_offsets"][0] : v["data_offsets"][1]]
        for k, v in header.items()
        if k != "__metadata__"
    }
    return header, tensors


_P = "base_model.model.model."
# Module names of Qwen3.5 loaded as AutoModelForCausalLM (flat text model, no model.visual).
_TEXT_MODULES = {
    "",
    "model",
    "model.layers.0.linear_attn.in_proj_qkv",
    "model.layers.3.self_attn.q_proj",
    "lm_head",
}
# A verl export of Qwen3.5: trained text adapters (composite language_model naming) plus
# untrained adapters on the vision tower.
_TEXT = {
    f"{_P}language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": b"\x01\x02" * 4,
    f"{_P}language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": b"\x03\x04" * 2,
    f"{_P}language_model.layers.3.self_attn.q_proj.lora_A.weight": b"\x05\x06" * 3,
    f"{_P}language_model.layers.3.self_attn.q_proj.lora_B.weight": b"\x07\x08" * 5,
}
_VISION = {
    f"{_P}visual.blocks.0.attn.proj.lora_A.weight": b"\x09\x0a" * 4,
    f"{_P}visual.blocks.0.attn.proj.lora_B.weight": b"\x00\x00" * 4,
    f"{_P}visual.blocks.0.attn.qkv.lora_A.weight": b"\x0b\x0c" * 2,
    f"{_P}visual.blocks.0.attn.qkv.lora_B.weight": b"\x00\x00" * 6,
    f"{_P}visual.merger.linear_fc1.lora_A.weight": b"\x0d\x0e" * 2,
    f"{_P}visual.merger.linear_fc1.lora_B.weight": b"\x00\x00" * 2,
}
_ALL_TARGETS = ["in_proj_qkv", "linear_fc1", "proj", "q_proj", "qkv"]


class TestStripVisionLora:
    def _module(self) -> ModuleType:
        return _asset(ASSETS / "strip_vision_lora.py")

    def _strip(self, adapter: Path, modules: set[str] = _TEXT_MODULES) -> int:
        result: int = self._module().strip(str(adapter), modules)
        return result

    def test_drops_untrained_modules_the_text_model_lacks(self, tmp_path: Path) -> None:
        # Vision tensors first, so every kept tensor's data must move to a new offset.
        _write_adapter(tmp_path, {**_VISION, **_TEXT}, _ALL_TARGETS)

        assert self._strip(tmp_path) == len(_VISION)

        header, tensors = _read_adapter(tmp_path)
        assert tensors == _TEXT
        assert header["__metadata__"] == {"format": "pt"}
        config = json.loads((tmp_path / "adapter_config.json").read_text())
        assert config["target_modules"] == ["in_proj_qkv", "q_proj"]
        assert config["base_model_name_or_path"] == "Qwen/Qwen3.5-2B"

    def test_rewritten_file_keeps_tensor_data_aligned(self, tmp_path: Path) -> None:
        import struct

        _write_adapter(tmp_path, {**_TEXT, **_VISION}, _ALL_TARGETS)
        self._strip(tmp_path)

        raw = (tmp_path / "adapter_model.safetensors").read_bytes()
        (header_len,) = struct.unpack("<Q", raw[:8])
        assert header_len % 8 == 0

    @pytest.mark.parametrize(
        "text",
        [
            _TEXT,
            # A plain text model's export names modules exactly as the loaded model does.
            {k.replace("model.language_model.", "model."): v for k, v in _TEXT.items()},
        ],
    )
    def test_adapter_matching_the_text_model_untouched(
        self, tmp_path: Path, text: dict[str, bytes]
    ) -> None:
        _write_adapter(tmp_path, text, ["in_proj_qkv", "q_proj"])
        before = (tmp_path / "adapter_model.safetensors").read_bytes()
        config_before = (tmp_path / "adapter_config.json").read_text()

        assert self._strip(tmp_path) == 0

        assert (tmp_path / "adapter_model.safetensors").read_bytes() == before
        assert (tmp_path / "adapter_config.json").read_text() == config_before

    def test_trained_unknown_module_fails_export(self, tmp_path: Path) -> None:
        trained = {**_VISION, f"{_P}visual.blocks.0.attn.qkv.lora_B.weight": b"\x00\x3f" * 6}
        _write_adapter(tmp_path, {**_TEXT, **trained}, _ALL_TARGETS)
        before = (tmp_path / "adapter_model.safetensors").read_bytes()

        with pytest.raises(SystemExit, match="refusing to drop them"):
            self._strip(tmp_path)
        assert (tmp_path / "adapter_model.safetensors").read_bytes() == before

    def test_decision_follows_the_model_not_module_names(self, tmp_path: Path) -> None:
        # No vision-sounding name involved: whatever the text model lacks is dropped, and
        # a module the text model does have is kept even if it were called "visual".
        audio = {f"{_P}audio_tower.layers.0.fc1.lora_B.weight": b"\x00\x00" * 2}
        kept = {f"{_P}visual.lora_B.weight": b"\x01\x01"}
        _write_adapter(tmp_path, {**_TEXT, **audio, **kept}, ["fc1", "in_proj_qkv", "visual"])

        assert self._strip(tmp_path, _TEXT_MODULES | {"model.visual"}) == 1
        assert _read_adapter(tmp_path)[1] == {**_TEXT, **kept}

    def test_non_lora_tensor_rejected(self, tmp_path: Path) -> None:
        _write_adapter(tmp_path, {**_TEXT, f"{_P}embed_tokens.weight": b"\x01\x01"}, [])

        with pytest.raises(SystemExit, match="not lora_A/lora_B"):
            self._strip(tmp_path)

    def test_main_uses_base_model_from_adapter_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        module = self._module()
        loaded: list[str] = []

        def fake_names(base_id: str, **_: object) -> set[str]:
            loaded.append(base_id)
            return _TEXT_MODULES

        monkeypatch.setattr(module, "text_model_module_names", fake_names)
        _write_adapter(tmp_path, {**_TEXT, **_VISION}, _ALL_TARGETS)

        assert module.main(str(tmp_path)) == len(_VISION)
        assert loaded == ["Qwen/Qwen3.5-2B"]

    def test_main_passes_loading_options(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        module = self._module()
        seen: list[dict] = []

        def fake_names(base_id: str, **kwargs: object) -> set[str]:
            seen.append(kwargs)
            return _TEXT_MODULES

        monkeypatch.setattr(module, "text_model_module_names", fake_names)
        _write_adapter(tmp_path, _TEXT, [])

        module.main(str(tmp_path))
        module.main(str(tmp_path), trust_remote_code=True, revision="abc")
        assert seen == [
            {"trust_remote_code": False, "revision": None},
            {"trust_remote_code": True, "revision": "abc"},
        ]

    @pytest.mark.parametrize(
        ("trust", "revision", "auto_map", "pin"),
        [
            (True, "abc", {"AutoModelForCausalLM": "m.C"}, {"code_revision": "abc"}),
            (False, "abc", {"AutoModelForCausalLM": "m.C"}, {}),
            (True, None, {"AutoModelForCausalLM": "m.C"}, {}),
            # A built-in model's constructor rejects code_revision.
            (True, "abc", None, {}),
            (True, "abc", {"AutoTokenizer": "t.T"}, {}),
        ],
    )
    def test_remote_model_code_is_pinned_to_the_revision(
        self,
        monkeypatch: pytest.MonkeyPatch,
        trust: bool,
        revision: str | None,
        auto_map: dict[str, str] | None,
        pin: dict[str, str],
    ) -> None:
        import contextlib
        import sys
        from types import SimpleNamespace

        calls: dict[str, dict[str, Any]] = {}

        def from_pretrained(base_id: str, **kwargs: Any) -> Any:
            calls["config"] = kwargs
            return SimpleNamespace(auto_map=auto_map)

        def from_config(config: Any, **kwargs: Any) -> Any:
            calls["model"] = kwargs
            return SimpleNamespace(named_modules=lambda: iter([("lm_head", None)]))

        transformers = SimpleNamespace(
            AutoConfig=SimpleNamespace(from_pretrained=from_pretrained),
            AutoModelForCausalLM=SimpleNamespace(from_config=from_config),
        )
        torch = SimpleNamespace(device=lambda _: contextlib.nullcontext())
        monkeypatch.setitem(sys.modules, "transformers", transformers)
        monkeypatch.setitem(sys.modules, "torch", torch)

        names = self._module().text_model_module_names(
            "org/m", trust_remote_code=trust, revision=revision
        )
        assert names == {"lm_head"}
        assert calls["config"] == {"trust_remote_code": trust, "revision": revision}
        assert calls["model"] == {"trust_remote_code": trust, **pin}

    def test_main_requires_base_model(self, tmp_path: Path) -> None:
        _write_adapter(tmp_path, _TEXT, [])
        (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": None}))

        with pytest.raises(SystemExit, match="no base_model_name_or_path"):
            self._module().main(str(tmp_path))
