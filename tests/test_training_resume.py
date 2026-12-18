"""Tests for training resume (training_job_id) and check_model_source."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from amortized.jobs import training as training_builder
from amortized.models import TrainingJobConfig


class TestCheckModelSource:
    def test_requires_at_least_one_model_source(self) -> None:
        with pytest.raises(ValidationError, match="model_name_or_path"):
            TrainingJobConfig(algorithm="sft")

    def test_model_name_or_path_alone_accepted(self) -> None:
        config = TrainingJobConfig(
            algorithm="sft",
            model_name_or_path="meta-llama/Llama-3.1-8B",
        )
        assert config.model_name_or_path == "meta-llama/Llama-3.1-8B"
        assert config.training_job_id == ""

    def test_training_job_id_alone_accepted(self) -> None:
        config = TrainingJobConfig(
            algorithm="sft",
            training_job_id="abc-123",
        )
        assert config.training_job_id == "abc-123"
        assert config.model_name_or_path == ""


class TestBuildResumeFromFinetuned:
    @pytest.fixture
    def _mock_parent(self, monkeypatch):
        """Shared mocks for validate_training_parent and training_display_name."""
        parent = {
            "id": "parent-1",
            "type": "training",
            "status": "succeeded",
            "config": {
                "algorithm": "lora_sft",
                "model_name_or_path": "meta-llama/Llama-3.1-8B",
            },
            "mlflow_run_id": "run-lora-1",
        }

        async def fake_validate(config):
            return parent, "run-lora-1"

        async def fake_display_name(p, run_id):
            return "mdl-parent-run"

        monkeypatch.setattr(
            training_builder, "validate_training_parent", fake_validate
        )
        monkeypatch.setattr(
            training_builder, "training_display_name", fake_display_name
        )
        return parent

    @pytest.mark.asyncio
    async def test_lora_parent_merges_and_trains(
        self, monkeypatch, _mock_parent
    ) -> None:
        """LoRA parent: adapter merged into base, resolved config shows base model."""

        async def fake_resolve(config, *, skip_display_name=False):
            return (
                "",
                "/amortized/work/served_model/merged",
                [
                    "mlflow artifacts download -r run-lora-1 -a model"
                    " -d /amortized/work/served_model",
                    "python3 /amortized/merge_lora.py"
                    " /amortized/work/served_model/model"
                    " /amortized/work/served_model/merged",
                    "python3 /amortized/patch_model_config.py"
                    " /amortized/work/served_model/merged",
                ],
            )

        monkeypatch.setattr(
            training_builder, "resolve_training_model", fake_resolve
        )

        config = {
            "algorithm": "lora_sft",
            "training_job_id": "parent-1",
            "data_path": "/data/train.jsonl",
        }
        result = await training_builder.build(
            {"id": "j1", "type": "training"}, config, {}
        )

        assert result.resolved_config["model_name_or_path"] == (
            "meta-llama/Llama-3.1-8B"
        )
        assert result.resolved_config["resume_model_name"] == "mdl-parent-run"
        pre = "\n".join(result.pre_commands)
        assert "merge_lora.py" in pre
        assert "merge_lora.py" in result.config_files

    @pytest.mark.asyncio
    async def test_full_finetune_parent_uses_last_step(
        self, monkeypatch, _mock_parent
    ) -> None:
        """Non-LoRA parent: last step used, resolved config shows base model."""

        async def fake_resolve(config, *, skip_display_name=False):
            return (
                "",
                "$SERVE_MODEL_DIR",
                [
                    "mlflow artifacts download -r run-sft-1 -a model"
                    " -d /amortized/work/served_model",
                    "SERVE_MODEL_DIR=$(find"
                    " /amortized/work/served_model/model/hf_format"
                    " -mindepth 1 -maxdepth 1 -type d | sort -V | tail -1)",
                    "python3 /amortized/patch_model_config.py"
                    " $SERVE_MODEL_DIR",
                ],
            )

        monkeypatch.setattr(
            training_builder, "resolve_training_model", fake_resolve
        )

        config = {
            "algorithm": "sft",
            "training_job_id": "parent-2",
            "data_path": "/data/train.jsonl",
        }
        result = await training_builder.build(
            {"id": "j2", "type": "training"}, config, {}
        )

        assert result.resolved_config["model_name_or_path"] == (
            "meta-llama/Llama-3.1-8B"
        )
        assert result.resolved_config["resume_model_name"] == "mdl-parent-run"
        assert "ln -sfn" in result.pre_commands[-1]
        assert "merge_lora.py" in result.config_files

    @staticmethod
    def _lora_parent_resolve(monkeypatch) -> None:
        async def fake_resolve(config, *, skip_display_name=False):
            return (
                "",
                "/amortized/work/served_model/merged",
                [
                    "python3 /amortized/merge_lora.py /amortized/work/served_model/model"
                    " /amortized/work/served_model/merged"
                ],
            )

        monkeypatch.setattr(training_builder, "resolve_training_model", fake_resolve)

    _UPLOAD_MERGED = (
        "mlflow artifacts log-artifacts -l /amortized/work/merged_export -r $MLFLOW_RUN_ID -a model"
    )

    @pytest.mark.asyncio
    async def test_lora_sft_from_parent_merges_into_parent_model(
        self, monkeypatch, _mock_parent, tmp_path
    ) -> None:
        """#600: the parent model exists only in the training pod, so the adapter is merged
        into it there; eval then loads model/hf_format/ with no merge."""
        import json
        import subprocess

        self._lora_parent_resolve(monkeypatch)
        config = {
            "algorithm": "lora_sft",
            "training_job_id": "parent-1",
            "data_path": "/data/train.jsonl",
            "output_dir": str(tmp_path),
        }
        result = await training_builder.build({"id": "j4", "type": "training"}, config, {})

        [post] = result.post_commands
        set_base, upload_adapter, merge, upload_merged = post.split(" && ")
        assert merge == (
            f"python3 /amortized/merge_lora.py {tmp_path}"
            " /amortized/work/merged_export/hf_format/final"
        )
        assert upload_merged == self._UPLOAD_MERGED
        assert upload_adapter == (
            f"mlflow artifacts log-artifacts -l {tmp_path} -r $MLFLOW_RUN_ID -a adapter"
        )
        # The child's lineage still names the original HF base.
        assert result.resolved_config["model_name_or_path"] == "meta-llama/Llama-3.1-8B"

        # The adapter is merged into the in-pod parent model, not the original HF base.
        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "meta-llama/Llama-3.1-8B"})
        )
        subprocess.run(["sh", "-c", set_base], check=True)
        saved = json.loads((tmp_path / "adapter_config.json").read_text())
        assert saved["base_model_name_or_path"] == "/amortized/work/served_model/merged"

    @pytest.mark.asyncio
    async def test_lora_grpo_from_parent_merges_into_parent_model(
        self, monkeypatch, _mock_parent
    ) -> None:
        self._lora_parent_resolve(monkeypatch)
        config = {
            "algorithm": "lora_grpo",
            "training_job_id": "parent-1",
            "data_path": "org/ds",
        }
        result = await training_builder.build({"id": "j5", "type": "training"}, config, {})

        [post] = result.post_commands
        assert ' "$ADAPTER" /amortized/work/served_model/merged' in post
        assert "meta-llama/Llama-3.1-8B" not in post
        assert post.endswith(
            'python3 /amortized/strip_vision_lora.py "$ADAPTER"'
            ' && mlflow artifacts log-artifacts -l "$ADAPTER" -r $MLFLOW_RUN_ID -a adapter'
            ' && python3 /amortized/merge_lora.py "$ADAPTER"'
            " /amortized/work/merged_export/hf_format/final"
            f" && {self._UPLOAD_MERGED}"
        )

    @pytest.mark.asyncio
    async def test_lora_sft_from_hf_model_also_exports_merged_weights(self) -> None:
        files: dict[str, str] = {}
        config = {
            "algorithm": "lora_sft",
            "model_name_or_path": "meta-llama/Llama-3.1-8B",
            "data_path": "/data/train.jsonl",
        }
        result = await training_builder.build({"id": "j6", "type": "training"}, config, files)

        [post] = result.post_commands
        assert post.startswith("python3 -c ")
        assert " /amortized/work/output meta-llama/Llama-3.1-8B && " in post
        assert post.endswith(
            " && mlflow artifacts log-artifacts -l /amortized/work/output"
            " -r $MLFLOW_RUN_ID -a adapter"
            " && python3 /amortized/merge_lora.py /amortized/work/output"
            " /amortized/work/merged_export/hf_format/final"
            f" && {self._UPLOAD_MERGED}"
        )
        assert "merge_lora.py" in files

    @pytest.mark.asyncio
    async def test_failed_merge_still_uploads_adapter(self, tmp_path) -> None:
        """The adapter is uploaded before the merge, so a merge that fails (unsupported
        architecture, OOM, an all-zero adapter) fails the job without losing the adapter."""
        import json
        import subprocess
        import sys

        output = tmp_path / "output"
        output.mkdir()
        (output / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "x"}))
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        calls = tmp_path / "calls.log"
        (bin_dir / "python3").write_text(
            "#!/bin/sh\n"
            f'case "$1" in *merge_lora.py) echo "merge $*" >> {calls}; exit 1;; esac\n'
            f'exec {sys.executable} "$@"\n'
        )
        (bin_dir / "mlflow").write_text(f'#!/bin/sh\necho "mlflow $*" >> {calls}\n')
        for stub in bin_dir.iterdir():
            stub.chmod(0o755)

        config = {
            "algorithm": "lora_sft",
            "model_name_or_path": "org/base",
            "data_path": "/data/train.jsonl",
            "output_dir": str(output),
        }
        result = await training_builder.build({"id": "j7", "type": "training"}, config, {})
        [post] = result.post_commands
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "MLFLOW_RUN_ID": "run-1"}
        proc = subprocess.run(["sh", "-c", post], env=env)

        assert proc.returncode != 0
        log = calls.read_text().splitlines()
        assert log[0] == f"mlflow artifacts log-artifacts -l {output} -r run-1 -a adapter"
        assert log[1].startswith("merge /amortized/merge_lora.py")
        assert len(log) == 2  # the merged model is never uploaded

    @pytest.mark.asyncio
    async def test_build_without_training_job_id_uses_model_name(self) -> None:
        config = {
            "algorithm": "sft",
            "model_name_or_path": "meta-llama/Llama-3.1-8B",
            "data_path": "/data/train.jsonl",
        }
        result = await training_builder.build(
            {"id": "j3", "type": "training"}, config, {}
        )

        assert not result.pre_commands
        assert "merge_lora.py" not in result.config_files


class TestBuildGpuResources:
    """embedding_sft trains in-process on a single device: CPU by default (0 GPUs), 1-GPU opt-in
    via train_on_gpu, nproc_per_node ignored. Other algorithms scale with nproc_per_node.
    See issue #486."""

    @pytest.mark.asyncio
    async def test_embedding_sft_defaults_to_cpu(self) -> None:
        config = {
            "algorithm": "embedding_sft",
            "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
            "data_path": "/data/train.jsonl",
        }
        result = await training_builder.build({"id": "emb1", "type": "training"}, config, {})
        assert result.resources.gpus == 0

    @pytest.mark.asyncio
    async def test_embedding_sft_opts_into_one_gpu(self) -> None:
        # train_on_gpu=True reserves exactly one GPU (single-device, not a count).
        config = {
            "algorithm": "embedding_sft",
            "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
            "data_path": "/data/train.jsonl",
            "train_on_gpu": True,
        }
        result = await training_builder.build({"id": "emb_gpu", "type": "training"}, config, {})
        assert result.resources.gpus == 1

    @pytest.mark.asyncio
    async def test_embedding_sft_ignores_nproc_per_node(self) -> None:
        # nproc_per_node (torchrun semantics) is ignored by embedding_sft: even a large value
        # with train_on_gpu stays at one GPU, and without the opt-in it stays on CPU.
        config = {
            "algorithm": "embedding_sft",
            "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
            "data_path": "/data/train.jsonl",
            "nproc_per_node": 4,
        }
        result = await training_builder.build({"id": "emb2", "type": "training"}, config, {})
        assert result.resources.gpus == 0

        config["train_on_gpu"] = True
        result = await training_builder.build({"id": "emb2g", "type": "training"}, config, {})
        assert result.resources.gpus == 1

    @pytest.mark.asyncio
    async def test_classifier_alias_defaults_to_cpu(self) -> None:
        config = {
            "algorithm": "classifier",  # alias -> embedding_sft
            "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
            "data_path": "/data/train.jsonl",
        }
        result = await training_builder.build({"id": "emb3", "type": "training"}, config, {})
        assert result.resources.gpus == 0

    @pytest.mark.asyncio
    async def test_whitespace_padded_algorithm_resolves_to_cpu(self) -> None:
        # A padded value (" embedding_sft ") must resolve like the admission estimator, which
        # strips before matching — otherwise the builder would request a GPU for a job the
        # estimator admitted as CPU-only.
        for algo in (" embedding_sft ", " classifier "):
            config = {
                "algorithm": algo,
                "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
                "data_path": "/data/train.jsonl",
            }
            result = await training_builder.build({"id": "embp", "type": "training"}, config, {})
            assert result.resources.gpus == 0, f"{algo!r} should resolve to CPU"

    @pytest.mark.asyncio
    async def test_sft_still_requests_gpu(self) -> None:
        config = {
            "algorithm": "sft",
            "model_name_or_path": "meta-llama/Llama-3.1-8B",
            "data_path": "/data/train.jsonl",
        }
        result = await training_builder.build({"id": "sft1", "type": "training"}, config, {})
        assert result.resources.gpus == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("algorithm", "expandable"), [("osft", True), ("lora", False)])
    async def test_sft_osft_use_expandable_segments(self, algorithm: str, expandable: bool) -> None:
        config = {"algorithm": algorithm, "model_name_or_path": "m", "data_path": "/d.jsonl"}
        result = await training_builder.build({"id": "a1", "type": "training"}, config, {})
        expected = "expandable_segments:True" if expandable else None
        assert result.env.get("PYTORCH_CUDA_ALLOC_CONF") == expected

    @pytest.mark.asyncio
    async def test_classifier_sft_defaults_to_cpu(self) -> None:
        # classifier_sft (and the "classifier" alias) is single-device: CPU by default.
        for algo in ("classifier_sft", "classifier"):
            config = {
                "algorithm": algo,
                "model_name_or_path": "answerdotai/ModernBERT-base",
                "data_path": "/data/train.parquet",
            }
            result = await training_builder.build({"id": "clf", "type": "training"}, config, {})
            assert result.resources.gpus == 0, f"{algo} should default to CPU"

    @pytest.mark.asyncio
    async def test_hyphenated_classifier_sft_builds_like_underscore(self) -> None:
        config = {
            "algorithm": "classifier-sft", "model_name_or_path": "m", "data_path": "/d.parquet"
        }
        result = await training_builder.build({"id": "h1", "type": "training"}, config, {})
        assert result.resources.gpus == 0
        assert result.command[:2] == ["thub", "classifier-sft"]

    @pytest.mark.asyncio
    async def test_classifier_sft_gpu_via_train_on_gpu_or_peft(self) -> None:
        base = {"algorithm": "classifier_sft", "model_name_or_path": "answerdotai/ModernBERT-base",
                "data_path": "/d.parquet"}
        job1 = {"id": "c1", "type": "training"}
        r1 = await training_builder.build(job1, {**base, "train_on_gpu": True}, {})
        assert r1.resources.gpus == 1  # encoder GPU opt-in
        job2 = {"id": "c2", "type": "training"}
        r2 = await training_builder.build(job2, {**base, "use_peft": True}, {})
        assert r2.resources.gpus == 1  # decoder LoRA -> 1 GPU


class TestDataRunIdSkipped:
    def test_data_run_id_not_in_training_hub_config(self) -> None:
        config = {
            "algorithm": "sft",
            "model_name_or_path": "test/model",
            "data_path": "/data/train.jsonl",
            "data_run_id": "run-xyz",
        }
        yaml_str = training_builder._training_hub_config_yaml("sft", config)
        assert "data_run_id" not in yaml_str
        assert "run-xyz" not in yaml_str

    def test_training_job_id_not_in_training_hub_config(self) -> None:
        config = {
            "algorithm": "sft",
            "model_name_or_path": "test/model",
            "data_path": "/data/train.jsonl",
            "training_job_id": "tj-abc",
        }
        yaml_str = training_builder._training_hub_config_yaml("sft", config)
        assert "training_job_id" not in yaml_str
        assert "tj-abc" not in yaml_str


class TestOnSuccessResumeName:
    @pytest.mark.asyncio
    async def test_on_success_uses_parent_base_model(self) -> None:
        parent_job = {
            "id": "parent-job-id-1234",
            "config": {
                "algorithm": "sft",
                "model_name_or_path": "meta-llama/Llama-3.1-8B",
            },
            "mlflow_run_id": "parent-run-1",
        }

        mock_repo = AsyncMock()
        mock_repo.get_job = AsyncMock(return_value=parent_job)

        mock_pool = MagicMock()
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(
            return_value=MagicMock()
        )
        mock_pool.acquire.return_value.__aexit__ = AsyncMock()

        registered = False

        class FakeMLflow:
            def __init__(self, uri):
                pass

            async def register_model(self, name, run_id, description):
                nonlocal registered
                registered = True
                assert "Llama-3.1-8B" in name
                assert "meta-llama/Llama-3.1-8B" in description
                assert "resumed from" in description
                return True

            async def get_run(self, run_id):
                return {
                    "info": {"run_name": "run-name"},
                    "data": {"tags": []},
                }

            async def set_registered_model_tag(self, name, key, value):
                pass

        job = {
            "id": "child-job-id-5678",
            "config": {
                "algorithm": "sft",
                "model_name_or_path": "/amortized/work/served_model/merged",
                "training_job_id": "parent-job-id-1234",
            },
        }

        async def fake_display_name(parent, run_id):
            return "mdl-parent-run"

        with (
            patch(
                "amortized.jobs.training.MLflowClient", FakeMLflow
            ),
            patch(
                "amortized.jobs.training.config_mod"
            ) as mock_config,
            patch(
                "amortized.db.connection.get_pool",
                return_value=mock_pool,
            ),
            patch(
                "amortized.db.repository.Repository",
                return_value=mock_repo,
            ),
            patch(
                "amortized.jobs.common.training_display_name",
                side_effect=fake_display_name,
            ),
            patch(
                "amortized.jobs.training.set_mlflow_run_tag",
                new_callable=AsyncMock,
            ),
        ):
            mock_config.settings.mlflow_tracking_uri = "http://mlflow:5000"
            await training_builder.on_success(job, "child-run-1")

        assert registered


SHA = "0123456789abcdef0123456789abcdef01234567"


class TestMergeLoadArgs:
    """merge_lora.py and strip_vision_lora.py load the base model the way training did:
    remote code only on opt-in, and only the options training-hub's trainer used."""

    def test_no_flags_by_default(self) -> None:
        from amortized.jobs.common import merge_lora_load_args

        assert merge_lora_load_args({}) == ""
        assert merge_lora_load_args({"trust_remote_code": False, "revision": " "}) == ""

    def test_flags_from_config(self) -> None:
        from amortized.jobs.common import merge_lora_load_args

        args = merge_lora_load_args({"trust_remote_code": True, "revision": SHA})
        assert args == f" --trust-remote-code --revision {SHA}"
        assert merge_lora_load_args({"revision": "v1; rm -rf /"}) == " --revision 'v1; rm -rf /'"

    @pytest.mark.parametrize("algorithm", ["lora_grpo", "lora-grpo"])
    def test_lora_grpo_loads_like_verl(self, algorithm: str) -> None:
        from amortized.jobs.common import merge_lora_load_args

        config = {"algorithm": algorithm, "trust_remote_code": True, "revision": SHA}
        assert merge_lora_load_args(config) == ""

    @pytest.mark.parametrize("algorithm", ["lora_sft", "qlora"])
    def test_lora_sft_never_pins_a_revision(self, algorithm: str) -> None:
        from amortized.jobs.common import merge_lora_load_args

        # Unsloth loads the default branch whatever the revision.
        assert merge_lora_load_args({"algorithm": algorithm, "revision": SHA}) == ""

    @pytest.mark.parametrize("algorithm", ["lora_sft", "qlora"])
    def test_lora_sft_with_remote_code_is_refused(self, algorithm: str) -> None:
        from amortized.jobs.base import JobBuildError
        from amortized.jobs.common import merge_lora_load_args

        # Older runs (the API rejects new ones): the default branch would run unreviewed code,
        # and the pinned revision isn't the weights training loaded.
        config = {"algorithm": algorithm, "trust_remote_code": True, "revision": SHA}
        with pytest.raises(JobBuildError, match="trust_remote_code"):
            merge_lora_load_args(config)

    @pytest.mark.asyncio
    async def test_lora_sft_export_with_remote_code_is_refused(self) -> None:
        from amortized.jobs.base import JobBuildError

        config = {
            "algorithm": "lora_sft",
            "model_name_or_path": "org/custom-model",
            "data_path": "/data/train.jsonl",
            "trust_remote_code": True,
            "revision": SHA,
        }
        with pytest.raises(JobBuildError, match="trust_remote_code"):
            await training_builder.build({"id": "j7", "type": "training"}, config, {})

    @pytest.mark.asyncio
    async def test_lora_grpo_export_loads_the_base_like_verl(self) -> None:
        config = {
            "algorithm": "lora_grpo",
            "model_name_or_path": "org/model",
            "data_path": "org/ds",
            "trust_remote_code": True,
            "revision": SHA,
        }
        result = await training_builder.build({"id": "j8", "type": "training"}, config, {})

        [post] = result.post_commands
        assert 'python3 /amortized/strip_vision_lora.py "$ADAPTER" && ' in post
        assert "/amortized/work/merged_export/hf_format/final && " in post
        assert "--trust-remote-code" not in post
        assert "--revision" not in post

    @pytest.mark.asyncio
    async def test_adapter_only_parent_is_checked_with_parents_loading_options(
        self, monkeypatch
    ) -> None:
        from amortized.jobs import common

        parent = {
            "id": "p",
            "config": json.dumps(
                {"algorithm": "lora_sft", "trust_remote_code": True, "revision": SHA}
            ),
        }
        validate = AsyncMock(return_value=(parent, "r"))
        monkeypatch.setattr(common, "validate_training_parent", validate)
        monkeypatch.setattr(common, "is_lora_export", AsyncMock(return_value=True))

        from amortized.jobs.base import JobBuildError

        with pytest.raises(JobBuildError, match="trust_remote_code"):
            await common.resolve_training_model({"training_job_id": "p"}, skip_display_name=True)
