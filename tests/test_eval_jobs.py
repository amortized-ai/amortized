"""Tests for eval job API endpoints and builder."""

import json
import os
from typing import Any

import httpx
import pytest
from conftest import TEST_DATABASE_URL

from amortized.jobs import eval as eval_builder
from amortized.main import app


@pytest.fixture(autouse=True)
def _use_temp_db(tmp_path: object) -> None:
    import amortized.config as config_mod
    import amortized.db.connection as db_conn_mod

    os.environ["AMORTIZED_DATABASE_URL"] = TEST_DATABASE_URL
    os.environ["AMORTIZED_DATA_DIR"] = str(tmp_path)
    new_settings = config_mod.Settings()
    config_mod.settings = new_settings
    db_conn_mod.settings = new_settings


@pytest.fixture
async def client() -> httpx.AsyncClient:  # type: ignore[misc]
    import subprocess

    import asyncpg

    conn = await asyncpg.connect(TEST_DATABASE_URL)
    await conn.execute("DROP TABLE IF EXISTS alembic_version")
    await conn.execute("DROP TABLE IF EXISTS jobs")
    await conn.close()
    env = {**os.environ, "AMORTIZED_DATABASE_URL": TEST_DATABASE_URL}
    subprocess.run(["alembic", "upgrade", "head"], capture_output=True, env=env, check=True)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        from amortized.db import init_db

        await init_db()
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute("TRUNCATE jobs")
        yield c  # type: ignore[misc]


# One model per eval job — a single endpoint to evaluate.
EVAL_BODY = {
    "endpoint": {
        "base_url": "http://tuned:8000/v1",
        "model": "qwen-tuned",
    },
    "eval_data_run_id": "a" * 32,
    "rubric": [{"name": "score_accuracy", "description": "Facts match the reference"}],
    # A rubric requires an explicit judge — no default; it fails at the
    # validate/create boundary (and at build) when none is set.
    "judge": {"base_url": "http://judge:8000/v1", "model": "gpt-judge"},
}

# Every eval carries a rubric now (built-ins removed) — builder tests
# that aren't about judge resolution pass an explicit judge.
JUDGE = {"base_url": "http://judge:8000/v1", "model": "gpt-judge"}


async def _create_eval(client: httpx.AsyncClient, **overrides: object) -> httpx.Response:
    body = {**EVAL_BODY, **overrides}
    return await client.post("/api/v1/jobs/eval", json=body)


class TestCreateEvalJob:
    @pytest.mark.asyncio
    async def test_create_eval_job_with_run_id(self, client: httpx.AsyncClient) -> None:
        response = await _create_eval(client)
        assert response.status_code == 201
        data = response.json()
        assert data["type"] == "eval"
        assert data["status"] == "queued"
        assert data["config"]["endpoint"]["model"] == "qwen-tuned"
        assert data["id"]

    @pytest.mark.asyncio
    async def test_create_eval_job_requires_data_ref(self, client: httpx.AsyncClient) -> None:
        response = await _create_eval(client, eval_data_run_id="")
        assert response.status_code == 422
        assert "parent_job_id" in response.json()["message"]

    @pytest.mark.asyncio
    async def test_create_eval_job_requires_rubric(self, client: httpx.AsyncClient) -> None:
        # The built-in structural metrics were removed — every eval
        # needs at least one rubric criterion.
        response = await _create_eval(client, rubric=[])
        assert response.status_code == 422
        assert "rubric criterion" in response.json()["message"]

    @pytest.mark.asyncio
    async def test_create_eval_job_requires_model_source(self, client: httpx.AsyncClient) -> None:
        # A config with no model to evaluate fails at the boundary
        # (Pydantic model_validator), not at dispatch.
        response = await _create_eval(client, endpoint=None)
        assert response.status_code == 422
        assert "model source" in str(response.json())

    @pytest.mark.asyncio
    async def test_create_eval_job_requires_judge_for_rubric(
        self, client: httpx.AsyncClient
    ) -> None:
        # A rubric requires an explicit judge — with none set it fails at the
        # boundary (422), not at dispatch.
        response = await _create_eval(client, judge=None)
        assert response.status_code == 422
        assert "judge endpoint is required" in str(response.json())

    @pytest.mark.asyncio
    async def test_create_eval_job_with_model_name(self, client: httpx.AsyncClient) -> None:
        response = await _create_eval(client, endpoint=None, model_name_or_path="Qwen/Qwen3.5-4B")
        assert response.status_code == 201
        data = response.json()
        assert data["config"]["model_name_or_path"] == "Qwen/Qwen3.5-4B"
        assert "endpoint" not in data["config"] or data["config"]["endpoint"] is None

    @pytest.mark.asyncio
    async def test_create_eval_job_validates_parent_status(self, client: httpx.AsyncClient) -> None:
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs (id, type, status, config, created_at)
                   VALUES ('parent-1', 'sdg', 'failed', '{}', now())"""
            )

        response = await _create_eval(client, eval_data_run_id="", parent_job_id="parent-1")
        assert response.status_code == 422
        assert "succeeded" in response.json()["message"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["/api/v1/jobs/eval", "/api/v1/jobs/eval/validate"])
    async def test_inline_api_key_rejected_and_not_stored(
        self, client: httpx.AsyncClient, path: str
    ) -> None:
        response = await client.post(
            path,
            json={
                **EVAL_BODY,
                "judge": {**JUDGE, "api_key": "sk-judge-secret"},
            },
        )
        assert response.status_code == 422
        body = response.text
        assert "provider under Settings" in body
        assert "sk-judge-secret" not in body

        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            leaked = await conn.fetchval(
                "SELECT count(*) FROM jobs"
                " WHERE config::text LIKE '%sk-judge%' OR request_config::text LIKE '%sk-judge%'"
            )
        assert leaked == 0

    @pytest.mark.asyncio
    async def test_literal_url_needs_a_host(self, client: httpx.AsyncClient) -> None:
        response = await client.post(
            "/api/v1/jobs/eval/validate",
            json={**EVAL_BODY, "judge": {"base_url": "https://", "model": "gpt-judge"}},
        )
        assert response.status_code == 422
        assert "judge.base_url is not a valid URL" in response.json()["message"]

    @pytest.mark.asyncio
    async def test_api_key_in_untyped_endpoint_rejected(self, client: httpx.AsyncClient) -> None:
        # Legacy endpoint_* fields are untyped extras, so the schema cannot catch the key;
        # the config-wide check does.
        response = await client.post(
            "/api/v1/jobs/eval/validate",
            json={
                **EVAL_BODY,
                "endpoint_tuned": {"base_url": "http://t:8000/v1", "model": "m", "api_key": "k"},
            },
        )
        assert response.status_code == 422
        assert "endpoint_tuned.api_key" in response.json()["message"]


class TestClassificationEvalBuilder:
    @pytest.mark.asyncio
    async def test_eval_scores_eval_data_run_even_with_parent(self) -> None:
        from amortized.worker import _resolve_parent_artifacts

        # The worker's sequence: with a parent SDG job AND eval_data_run_id, the eval
        # downloads eval_data_run_id (e.g. a held-out split), not the parent's output.
        job = {"id": "e2", "type": "eval", "parent_job_id": "sdg-1"}
        config = {
            "eval_mode": "classification",
            "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
            "eval_data_run_id": "split-run",
            "class_labels": ["A", "B"],
        }
        config, parent_pre = await _resolve_parent_artifacts(job, config)
        result = await eval_builder.build(job, config, {})
        downloads = [c for c in parent_pre + result.pre_commands if "artifacts download" in c]
        assert downloads == [
            "mlflow artifacts download -r split-run -a generated_data -d /amortized/work/eval_data"
        ]

    @pytest.mark.asyncio
    async def test_build_classification_eval_base_model(self) -> None:
        import json

        config = {
            "eval_mode": "classification",
            "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
            "eval_data_run_id": "run123",
            "class_labels": ["A", "B", "C"],
            "anchors_per_class": 8,
            "top_k": 3,
            "tau": 0.0,
        }
        result = await eval_builder.build({"id": "e1", "type": "eval"}, dict(config), {})

        # Runs the self-contained classifier eval in the training image (has
        # sentence-transformers), not the vLLM serve/judge path.
        assert result.command == [
            "python3",
            "/amortized/classify_eval.py",
            "--config",
            "/amortized/config.json",
        ]
        assert result.image == "ghcr.io/amortized-ai/training:latest"
        assert result.resources.gpus == 0
        assert "classify_eval.py" in result.config_files

        runner = json.loads(result.config_files["config.json"])
        assert runner["model_path"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert runner["eval_data_path"] == "/amortized/work/eval_data/generated_data"
        assert runner["class_labels"] == ["A", "B", "C"]
        assert runner["anchors_per_class"] == 8
        assert any("generated_data" in c for c in result.pre_commands)
        assert any("eval_results" in c and "log-artifacts" in c for c in result.post_commands)

    @pytest.mark.asyncio
    async def test_build_classification_eval_requires_model_and_data(self) -> None:
        from amortized.jobs.base import JobBuildError

        # No model source
        with pytest.raises(JobBuildError):
            await eval_builder.build(
                {"id": "e1", "type": "eval"},
                {"eval_mode": "classification", "eval_data_run_id": "r1"},
                {},
            )
        # No eval data
        with pytest.raises(JobBuildError):
            await eval_builder.build(
                {"id": "e1", "type": "eval"},
                {"eval_mode": "classification", "model_name_or_path": "m"},
                {},
            )


class TestClassificationEvalFromTrainingJob:
    @staticmethod
    def _patch_parent(monkeypatch, parent_config: dict) -> None:
        async def _fake(_jid):
            return "run-1", parent_config

        monkeypatch.setattr(eval_builder, "_classification_training_parent", _fake)

    @pytest.mark.asyncio
    async def test_forwards_training_settings_and_gpu(self, monkeypatch) -> None:
        import json

        self._patch_parent(
            monkeypatch,
            {
                "algorithm": "classifier_sft",
                "max_length": 128,
                "trust_remote_code": True,
                "revision": "abc",
                "use_peft": True,
            },
        )
        config = {
            "eval_mode": "classification",
            "training_job_id": "t1",
            "eval_data_run_id": "r1",
            "eval_on_gpu": True,
        }
        result = await eval_builder.build({"id": "e1", "type": "eval"}, config, {})
        runner = json.loads(result.config_files["config.json"])
        assert runner["max_length"] == 128
        assert runner["trust_remote_code"] is True
        assert result.resources.gpus == 1

    @pytest.mark.asyncio
    async def test_cpu_by_default_and_rejects_non_sequence_task(self, monkeypatch) -> None:
        from amortized.jobs.base import JobBuildError

        self._patch_parent(monkeypatch, {"algorithm": "classifier_sft"})
        config = {"eval_mode": "classification", "training_job_id": "t1", "eval_data_run_id": "r1"}
        result = await eval_builder.build({"id": "e1", "type": "eval"}, dict(config), {})
        assert result.resources.gpus == 0

        self._patch_parent(monkeypatch, {"algorithm": "classifier_sft", "task": "multiple_choice"})
        with pytest.raises(JobBuildError, match="multiple_choice"):
            await eval_builder.build({"id": "e1", "type": "eval"}, dict(config), {})


class TestClassificationEvalModeGuardrail:
    @staticmethod
    def _patch_training_job(monkeypatch, algorithm: str) -> None:
        from amortized.api import jobs as jobs_api

        class _FakeRepo:
            def __init__(self, _db):
                pass

            async def get_job(self, _jid):
                return {"type": "training", "config": {"algorithm": algorithm}}

        monkeypatch.setattr(jobs_api, "Repository", _FakeRepo)

    @pytest.mark.asyncio
    async def test_auto_sets_classification_for_embedding_model(self, monkeypatch) -> None:
        from amortized.api import jobs as jobs_api

        self._patch_training_job(monkeypatch, "embedding_sft")
        config = {"training_job_id": "t1"}
        errors = await jobs_api._apply_classification_eval_mode(config, db=None)
        assert errors == []
        assert config["eval_mode"] == "classification"

    @pytest.mark.asyncio
    async def test_auto_sets_classification_for_head_classifier(self, monkeypatch) -> None:
        from amortized.api import jobs as jobs_api

        # Head classifier may be stored under the alias ("classifier") or the
        # resolved name ("classifier_sft"); both must route to classification eval.
        for algo in ("classifier", "classifier_sft"):
            self._patch_training_job(monkeypatch, algo)
            config = {"training_job_id": "t1"}
            errors = await jobs_api._apply_classification_eval_mode(config, db=None)
            assert errors == [], algo
            assert config["eval_mode"] == "classification", algo

    @pytest.mark.asyncio
    async def test_rejects_generative_eval_on_head_classifier(self, monkeypatch) -> None:
        from amortized.api import jobs as jobs_api

        self._patch_training_job(monkeypatch, "classifier_sft")
        config = {"training_job_id": "t1", "eval_mode": "generative"}
        errors = await jobs_api._apply_classification_eval_mode(config, db=None)
        assert errors and "classification" in errors[0]

    @pytest.mark.asyncio
    async def test_rejects_generative_eval_on_embedding_model(self, monkeypatch) -> None:
        from amortized.api import jobs as jobs_api

        self._patch_training_job(monkeypatch, "embedding_sft")
        config = {"training_job_id": "t1", "eval_mode": "generative"}
        errors = await jobs_api._apply_classification_eval_mode(config, db=None)
        assert errors and "classification" in errors[0]

    @pytest.mark.asyncio
    async def test_rejects_classification_eval_on_llm(self, monkeypatch) -> None:
        from amortized.api import jobs as jobs_api

        self._patch_training_job(monkeypatch, "osft")
        config = {"training_job_id": "t1", "eval_mode": "classification"}
        errors = await jobs_api._apply_classification_eval_mode(config, db=None)
        assert errors and "embedding model" in errors[0]

    @staticmethod
    def _patch_parent_config(monkeypatch, parent_config: dict) -> None:
        from amortized.api import jobs as jobs_api

        class _FakeRepo:
            def __init__(self, _db):
                pass

            async def get_job(self, _jid):
                return {"type": "training", "config": parent_config}

        monkeypatch.setattr(jobs_api, "Repository", _FakeRepo)

    @pytest.mark.asyncio
    async def test_stamps_classifier_kind_and_decoder_gpu(self, monkeypatch) -> None:
        from amortized.api import jobs as jobs_api

        cases = [
            ({"algorithm": "classifier_sft"}, "head", False),
            ({"algorithm": " classifier_sft ", "use_peft": True}, "head", True),  # padded value
            ({"algorithm": "embedding_sft", "use_peft": True}, "router", False),
        ]
        for parent, kind, gpu in cases:
            self._patch_parent_config(monkeypatch, parent)
            config = {"training_job_id": "t1"}
            assert await jobs_api._apply_classification_eval_mode(config, db=None) == []
            assert config["eval_mode"] == "classification", parent
            assert config["classifier_kind"] == kind, parent
            assert bool(config.get("eval_on_gpu")) is gpu, parent

    @pytest.mark.asyncio
    async def test_rejects_non_sequence_classifier_tasks(self, monkeypatch) -> None:
        from amortized.api import jobs as jobs_api

        for task in ("multiple_choice", "token_classification"):
            self._patch_parent_config(monkeypatch, {"algorithm": "classifier_sft", "task": task})
            config = {"training_job_id": "t1"}
            errors = await jobs_api._apply_classification_eval_mode(config, db=None)
            assert errors and task in errors[0] and "sequence-classification" in errors[0]

    @pytest.mark.asyncio
    async def test_noop_without_training_job(self, monkeypatch) -> None:
        from amortized.api import jobs as jobs_api

        config = {"model_name_or_path": "some/model"}
        errors = await jobs_api._apply_classification_eval_mode(config, db=None)
        assert errors == [] and "eval_mode" not in config


class TestEvalBuilder:
    @pytest.mark.asyncio
    async def test_build_generates_runner_config(self) -> None:
        config = {
            **EVAL_BODY,
            "judge": JUDGE,
            "max_samples": 50,
            "temperature": 0.0,
        }
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

        assert result.image == "ghcr.io/amortized-ai/eval:latest"
        assert result.command[:2] == ["python3", "/app/run_eval.py"]
        assert result.resources.gpus == 0

        import json

        runner = json.loads(result.config_files["config.json"])
        assert runner["eval_data_path"] == "/amortized/work/eval_data/generated_data"
        # single model under the "model" key
        assert runner["endpoints"]["model"]["model"] == "qwen-tuned"
        assert "base" not in runner["endpoints"]
        assert "tuned" not in runner["endpoints"]
        assert "api_key" not in runner["endpoints"]["model"]
        assert runner["max_samples"] == 50
        assert any("mlflow artifacts download" in c for c in result.pre_commands)
        assert any("eval_results" in c and "log-artifacts" in c for c in result.post_commands)

    @pytest.mark.asyncio
    async def test_build_embedded_multi_gpu_sets_tensor_parallel(self) -> None:
        config = {
            **EVAL_BODY,
            "model_name_or_path": "Qwen/Qwen3.5-4B",
            "judge": JUDGE,
            "nproc_per_node": 2,
        }
        del config["endpoint"]
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})
        assert result.resources.gpus == 2
        assert "--tensor-parallel-size 2" in result.command[2]

    @pytest.mark.asyncio
    async def test_build_embedded_single_gpu_no_tensor_parallel(self) -> None:
        config = {**EVAL_BODY, "model_name_or_path": "Qwen/Qwen3.5-4B", "judge": JUDGE}
        del config["endpoint"]
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})
        assert result.resources.gpus == 1
        assert "--tensor-parallel-size" not in result.command[2]

    @pytest.mark.asyncio
    async def test_build_multi_gpu_sets_tp_despite_substring_in_other_arg(self) -> None:
        # A vllm_arg that merely contains the substring (not the flag) must NOT suppress
        # the auto --tensor-parallel-size, or the second GPU would sit unused.
        config = {
            **EVAL_BODY,
            "model_name_or_path": "Qwen/Qwen3.5-4B",
            "judge": JUDGE,
            "nproc_per_node": 2,
            "vllm_args": ["--served-model-name=tensor-parallel-size-x"],
        }
        del config["endpoint"]
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})
        assert "--tensor-parallel-size 2" in result.command[2]

    @pytest.mark.asyncio
    async def test_build_multi_gpu_honors_caller_tensor_parallel_override(self) -> None:
        # An explicit caller TP flag (incl. the -tp short form) is a deliberate override:
        # don't also auto-add --tensor-parallel-size, which would double-specify it.
        config = {
            **EVAL_BODY,
            "model_name_or_path": "Qwen/Qwen3.5-4B",
            "judge": JUDGE,
            "nproc_per_node": 2,
            "vllm_args": ["-tp", "2"],
        }
        del config["endpoint"]
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})
        cmd = result.command[2]
        assert "--tensor-parallel-size 2" not in cmd  # auto-add suppressed by the override
        assert "-tp 2" in cmd  # caller's flag is passed through

    @pytest.mark.asyncio
    async def test_build_embeds_serving_for_model_name(self) -> None:
        config = {**EVAL_BODY, "model_name_or_path": "Qwen/Qwen3.5-4B", "judge": JUDGE}
        del config["endpoint"]
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

        import json

        # command is a sh -c script that runs serve, waits for health, evals
        assert result.command[:2] == ["sh", "-c"]
        script = result.command[2]
        assert "=== EVAL-STAGE: serving ===" in script
        assert "=== EVAL-STAGE: waiting-for-endpoint ===" in script
        assert "=== EVAL-STAGE: evaluating ===" in script
        assert "serve_vllm.py serve" in script
        assert "run_eval.py" in script
        # fail fast when the server dies; never eval without an endpoint
        assert "wait_for_endpoint.py" in script
        assert "EVAL-STAGE: serve-failed ===" in script
        assert "EVAL_RC" in script
        # brace group: a failed pre-command aborts the whole script
        assert script.startswith("{")
        assert script.rstrip().endswith("}")
        # GPU budget like a training job: nvidia.com/gpu device request
        assert result.resources.gpus == 1
        assert result.resources.cpus == 4
        assert "NVIDIA_VISIBLE_DEVICES" not in result.env
        # serve assets ship alongside config.json
        assert "serve_vllm.py" in result.config_files
        assert "patch_model_config.py" in result.config_files
        assert "wait_for_endpoint.py" in result.config_files
        # model endpoint points at the in-pod server
        runner = json.loads(result.config_files["config.json"])
        assert runner["endpoints"]["model"]["base_url"] == "http://localhost:8000/v1"
        assert runner["endpoints"]["model"]["model"] == "Qwen/Qwen3.5-4B"
        # resolved config records the embedded serve parameters
        assert result.resolved_config["gpus"] == 1
        assert result.resolved_config["gpu_memory_utilization"] == 0.9
        assert result.resolved_config["served_model_name"] == "Qwen/Qwen3.5-4B"

    @pytest.mark.asyncio
    async def test_build_embeds_serving_respects_explicit_utilization(self) -> None:
        config = {
            **EVAL_BODY,
            "model_name_or_path": "Qwen/Qwen3.5-4B",
            "vllm_args": ["--gpu-memory-utilization=0.5"],
            "judge": JUDGE,
        }
        del config["endpoint"]
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

        assert result.resolved_config["gpu_memory_utilization"] == 0.5
        assert "--gpu-memory-utilization 0.5" in result.command[2]

    @pytest.mark.asyncio
    async def test_build_endpoint_wins_over_model_source(self) -> None:
        # An explicit endpoint bypasses embedded serving entirely.
        config = {
            **EVAL_BODY,
            "model_name_or_path": "Qwen/Qwen3.5-4B",
            "judge": JUDGE,
        }
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

        assert result.command[:2] == ["python3", "/app/run_eval.py"]
        assert "EVAL-STAGE" not in result.command[2]
        assert "NVIDIA_VISIBLE_DEVICES" not in result.env

    @pytest.mark.asyncio
    async def test_build_accepts_legacy_endpoint_tuned(self) -> None:
        # Backward compatibility: old configs used endpoint_tuned/endpoint_base.
        config = {
            "endpoint_tuned": {"base_url": "http://tuned:8000/v1", "model": "legacy-tuned"},
            "endpoint_base": {"base_url": "http://base:8000/v1", "model": "legacy-base"},
            "eval_data_run_id": "a" * 32,
            "judge": JUDGE,
        }
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

        import json

        runner = json.loads(result.config_files["config.json"])
        # endpoint_tuned wins over endpoint_base as the model to evaluate
        assert runner["endpoints"]["model"]["model"] == "legacy-tuned"

    @pytest.mark.asyncio
    async def test_build_rejects_inline_api_key(self) -> None:
        from amortized.jobs.base import JobBuildError

        config = {
            **EVAL_BODY,
            "judge": JUDGE,
            "endpoint": {
                "base_url": "http://tuned:8000/v1",
                "model": "qwen-tuned",
                "api_key": "sk-secret",
            },
        }
        with pytest.raises(JobBuildError, match="provider under Settings"):
            await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

    @pytest.mark.asyncio
    async def test_build_no_judge_without_rubric(self) -> None:
        # No rubric => no judge required, none configured. (Rubrics are
        # mandatory at the API layer now, but the builder still accepts
        # rubric-free configs — e.g. retries of legacy jobs.)
        config = {**EVAL_BODY, "rubric": [], "judge": None}
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

        import json

        runner = json.loads(result.config_files["config.json"])
        assert "judge" not in runner["endpoints"]

    @pytest.mark.asyncio
    async def test_build_embeds_serving_for_lora_training_job(self, monkeypatch) -> None:
        # lora_sft: the resolved model path is a merged dir produced by
        # merge_lora.py in a pre-command — not the $SERVE_MODEL_DIR var.
        async def fake_resolve(config):
            return (
                "mdl-lora",
                "/amortized/work/served_model/merged",
                [
                    "mlflow artifacts download -r run -a model -d /amortized/work/served_model",
                    "python3 /amortized/merge_lora.py"
                    " /amortized/work/served_model/model"
                    " /amortized/work/served_model/merged",
                ],
            )

        monkeypatch.setattr(eval_builder, "resolve_training_model", fake_resolve)

        config = {**EVAL_BODY, "training_job_id": "tj-1", "judge": JUDGE}
        del config["endpoint"]
        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

        script = result.command[2]
        # the merged (plain) path is quoted, not the $VAR passthrough
        assert "serve_vllm.py serve /amortized/work/served_model/merged" in script
        assert "merge_lora.py" in "\n".join(result.pre_commands)
        # the merge asset ships alongside the other serve assets
        assert "merge_lora.py" in result.config_files

    @pytest.mark.asyncio
    async def test_is_lora_export_detects_adapter(self, monkeypatch) -> None:
        class FakeClient:
            def __init__(self, files):
                self._files = files

            async def list_artifacts(self, run_id, path):
                return self._files

        import amortized.jobs.common as common

        monkeypatch.setattr(common.config_mod.settings, "mlflow_tracking_uri", "http://ml")
        monkeypatch.setattr(
            "amortized.core.mlflow_client.MLflowClient",
            lambda uri: FakeClient(
                [{"path": "model/adapter_config.json"}, {"path": "model/tokenizer.json"}]
            ),
        )
        assert await common.is_lora_export("run-1") is True

        monkeypatch.setattr(
            "amortized.core.mlflow_client.MLflowClient",
            lambda uri: FakeClient([{"path": "model/hf_format"}]),
        )
        assert await common.is_lora_export("run-1") is False

    @pytest.mark.asyncio
    async def test_build_rubric_requires_explicit_judge(self) -> None:
        config = {**EVAL_BODY, "rubric": [{"name": "x", "description": "y"}], "judge": None}
        with pytest.raises(eval_builder.JobBuildError, match="rubric"):
            await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

    @pytest.mark.asyncio
    async def test_build_uses_explicit_judge(self) -> None:
        config = {
            **EVAL_BODY,
            "rubric": [{"name": "accuracy", "description": "matches reference"}],
            "judge": {"base_url": "http://judge:8000/v1", "model": "gpt-judge"},
        }

        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

        import json

        runner = json.loads(result.config_files["config.json"])
        assert runner["endpoints"]["judge"]["model"] == "gpt-judge"

    @pytest.mark.asyncio
    async def test_build_requires_data_source(self) -> None:
        config = {k: v for k, v in EVAL_BODY.items() if k != "eval_data_run_id"}
        config["judge"] = JUDGE
        with pytest.raises(eval_builder.JobBuildError, match="parent_job_id"):
            await eval_builder.build({"id": "j1", "type": "eval"}, config, {})


class TestEvalResultsEndpoint:
    @pytest.mark.asyncio
    async def test_eval_results_not_found(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/api/v1/jobs/no-such-job/eval-results")
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_eval_results_rejects_non_eval_job(self, client: httpx.AsyncClient) -> None:
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs (id, type, status, config, created_at)
                   VALUES ('tj-1', 'training', 'succeeded', '{}', now())"""
            )

        response = await client.get("/api/v1/jobs/tj-1/eval-results")
        assert response.status_code == 400
        assert "not an eval job" in response.json()["message"]

    @pytest.mark.asyncio
    async def test_eval_results_link_the_hub_job(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import AsyncMock

        import amortized.db.connection as _db_conn
        from amortized.db.evalhub import EvalHubRepository

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs (id, type, status, config, created_at, execution_owner)
                   VALUES ('ej-hub', 'eval', 'running', '{}', now(), 'evalhub')"""
            )
        execution = {"remote_id": "hub-123", "tenant": "amz-alice", "snapshot": {}, "request": {}}
        monkeypatch.setattr(EvalHubRepository, "get", AsyncMock(return_value=execution))

        response = await client.get("/api/v1/jobs/ej-hub/eval-results")
        assert response.status_code == 200
        assert response.json()["evalhub"] == {"job_id": "hub-123", "tenant": "amz-alice"}

    @pytest.mark.asyncio
    async def test_eval_results_incomplete_job(self, client: httpx.AsyncClient) -> None:
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs (id, type, status, config, created_at)
                   VALUES ('ej-1', 'eval', 'running', '{}', now())"""
            )

        response = await client.get("/api/v1/jobs/ej-1/eval-results")
        assert response.status_code == 200
        assert response.json()["results"] is None
        assert "not available" in response.json()["message"]

    @pytest.mark.asyncio
    async def test_eval_results_returns_metrics(self, client: httpx.AsyncClient) -> None:
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs (id, type, status, config, created_at, mlflow_run_id)
                   VALUES ('ej-2', 'eval', 'succeeded', '{}', now(), 'run123')"""
            )

        metrics = {
            "results": {
                "num_records": 6,
                "model": {"exact_match": 0.8, "error_rate": 0.0, "num_samples": 6},
                "scores": {"score_accuracy": 0.72, "reasoning_quality": 0.65},
                "scores_n": {"score_accuracy": 5, "reasoning_quality": 5},
                "num_scored": 5,
            }
        }

        class FakeClient:
            def __init__(self, tracking_uri: str, timeout: float = 30.0) -> None:
                pass

            async def get_artifact_text(self, run_id: str, path: str) -> str:
                import json

                return json.dumps(metrics)

        from unittest.mock import patch

        import amortized.config as config_mod

        with (
            patch("amortized.core.mlflow_client.MLflowClient", FakeClient),
            patch.object(config_mod.settings, "mlflow_tracking_uri", "http://mlflow:5000"),
        ):
            response = await client.get("/api/v1/jobs/ej-2/eval-results")

        assert response.status_code == 200
        results = response.json()["results"]
        assert results["model"]["exact_match"] == 0.8
        assert results["scores"]["score_accuracy"] == 0.72


class TestScoreParsing:
    """Unit tests for the runner's absolute-score parsing (no network)."""

    def _load_runner_module(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "containers" / "eval" / "run_eval.py"
        spec = importlib.util.spec_from_file_location("run_eval", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_parse_valid_scores(self) -> None:
        m = self._load_runner_module()
        raw = 'Scores: {"score_accuracy": 8, "reasoning_quality": 3}'
        scores = m.parse_scores(raw, ["score_accuracy", "reasoning_quality"])
        assert scores == {"score_accuracy": 8.0, "reasoning_quality": 3.0}

    def test_parse_missing_criteria_default_none(self) -> None:
        m = self._load_runner_module()
        raw = '{"score_accuracy": 8}'
        scores = m.parse_scores(raw, ["score_accuracy", "reasoning_quality"])
        assert scores == {"score_accuracy": 8.0, "reasoning_quality": None}

    def test_parse_garbage_defaults_all_none(self) -> None:
        m = self._load_runner_module()
        scores = m.parse_scores("not json at all", ["a", "b"])
        assert scores == {"a": None, "b": None}

    def test_parse_clamps_out_of_range(self) -> None:
        m = self._load_runner_module()
        raw = '{"a": 15, "b": -3}'
        scores = m.parse_scores(raw, ["a", "b"])
        assert scores == {"a": 10.0, "b": 0.0}


class TestRubricDriftWarning:
    @pytest.mark.asyncio
    async def test_validate_warns_on_paraphrased_rubric(self, client: httpx.AsyncClient) -> None:
        # An earlier eval on this dataset used these criteria.
        earlier = await _create_eval(
            client,
            rubric=[{"name": "verdict_accuracy", "description": "original text"}],
        )
        assert earlier.status_code == 201, earlier.text
        job_id = earlier.json()["id"]
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute("UPDATE jobs SET status = 'succeeded' WHERE id = $1", job_id)

        # Unacknowledged: a decision-warning now surfaces as a 422 tool error, so the
        # agent relays it and gets the user's decision before any confirmation card.
        drift_body = {
            **EVAL_BODY,
            "rubric": [{"name": "verdict_accuracy", "description": "paraphrased text"}],
        }
        response = await client.post("/api/v1/jobs/eval/validate", json=drift_body)
        assert response.status_code == 422, response.text
        body_str = str(response.json()).lower()
        assert "comparable" in body_str
        assert "verdict_accuracy" in body_str

        # A stale/incorrect token does NOT suppress the warning (binding is enforced).
        bad = await client.post(
            "/api/v1/jobs/eval/validate",
            json={**drift_body, "acknowledge_warnings": "deadbeefdead"},
        )
        assert bad.status_code == 422, bad.text

        # Acknowledged with the token from the 422: validate succeeds and carries the
        # warning on the card.
        import re as _re

        m = _re.search(r'acknowledge_warnings="?([0-9a-f]{12})', str(response.json()))
        assert m, response.text
        response = await client.post(
            "/api/v1/jobs/eval/validate",
            json={**drift_body, "acknowledge_warnings": m.group(1)},
        )
        assert response.status_code == 200, response.text
        warnings = response.json()["warnings"]
        assert warnings and "NOT be comparable" in warnings[0]
        assert "verdict_accuracy" in warnings[0]

    @pytest.mark.asyncio
    async def test_validate_silent_on_exact_reuse(self, client: httpx.AsyncClient) -> None:
        criteria = [{"name": "verdict_accuracy", "description": "original text"}]
        earlier = await _create_eval(client, rubric=criteria)
        job_id = earlier.json()["id"]
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute("UPDATE jobs SET status = 'succeeded' WHERE id = $1", job_id)

        response = await client.post(
            "/api/v1/jobs/eval/validate",
            json={**EVAL_BODY, "rubric": criteria},
        )
        assert response.status_code == 200
        assert response.json()["warnings"] == []

    @pytest.mark.asyncio
    async def test_validate_silent_on_other_dataset(self, client: httpx.AsyncClient) -> None:
        await _create_eval(
            client,
            rubric=[{"name": "verdict_accuracy", "description": "original text"}],
        )
        response = await client.post(
            "/api/v1/jobs/eval/validate",
            json={
                **EVAL_BODY,
                "eval_data_run_id": "b" * 32,  # different dataset
                "rubric": [{"name": "verdict_accuracy", "description": "paraphrased text"}],
            },
        )
        assert response.status_code == 200
        assert response.json()["warnings"] == []


class TestRetryEvalJob:
    @pytest.mark.asyncio
    async def _seed_failed_eval(self, client: httpx.AsyncClient) -> str:
        """A failed eval job whose stored config carries runtime keys."""
        job_id = (await _create_eval(client, topic="rfe")).json()["id"]
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """UPDATE jobs
                      SET status = 'failed',
                          config = config
                              || '{"eval_data_path": "/stale", "port": 8000,
                                   "served_model_name": "stale-name"}'::jsonb
                    WHERE id = $1""",
                job_id,
            )
        return job_id

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            # An endpoint replaced with a string.
            ({"endpoint": "http://tuned:8000/v1"}, "endpoint"),
            # A judge with no model.
            ({"judge": {"base_url": "http://judge:8000/v1"}}, "judge.model"),
            # The judge removed while the rubric still needs one (None drops the key).
            ({"judge": None}, "a judge endpoint is required"),
            # A malformed rubric is a schema error, reported without reaching later checks.
            ({"rubric": [1, 2]}, "rubric.0"),
            # An empty rubric, rejected for a generative eval exactly as on create.
            ({"rubric": []}, "at least one rubric criterion"),
        ],
    )
    @pytest.mark.parametrize("suffix", ["retry", "retry/validate"])
    async def test_retry_validates_the_merged_config_structure(
        self, client: httpx.AsyncClient, overrides: dict[str, Any], expected: str, suffix: str
    ) -> None:
        # Overrides skip request validation; a broken merge must be a 422, not a queued job
        # that fails in the builder (nor a card for one).
        job_id = await self._seed_failed_eval(client)
        response = await client.post(f"/api/v1/jobs/{job_id}/{suffix}", json=overrides)
        assert response.status_code == 422, response.text
        assert expected in response.text

    @pytest.mark.asyncio
    async def test_retry_expands_config_json_before_checking_credentials(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A config_json override is normalized first, so credentials inside it are refused
        # before anything is probed (not only at insert).
        from amortized.api import job_admission

        job_id = await self._seed_failed_eval(client)
        probed: list[str] = []

        async def record(job_type: str, config: dict[str, Any]) -> Any:
            probed.append(job_type)
            from amortized.core.model_check_client import CheckReport

            return CheckReport()

        monkeypatch.setattr(job_admission, "check_job_models", record)
        # config_json replaces the whole config: a complete eval whose judge URL carries
        # credentials.
        credentialed = {"base_url": "http://user:secret@judge:8000/v1", "model": "j"}
        override = {"config_json": json.dumps({**EVAL_BODY, "judge": credentialed})}
        response = await client.post(f"/api/v1/jobs/{job_id}/retry", json=override)
        assert response.status_code == 422, response.text
        assert "judge.base_url" in response.text and "secret" not in response.text
        assert probed == []

    @pytest.mark.asyncio
    async def test_retry_card_refuses_a_key_config_json_would_drop(
        self, client: httpx.AsyncClient
    ) -> None:
        # config_json replaces the flat args, so a judge.api_key sent beside a credential-free
        # config_json never reaches the checked config. The card returns the overrides
        # (retry_overrides) for Confirm, so the key must be refused, not echoed back.
        job_id = await self._seed_failed_eval(client)
        judge = {"base_url": "http://judge:8000/v1", "model": "j"}
        keyed = {"config_json": json.dumps(EVAL_BODY), "judge": {**judge, "api_key": "sk-x1"}}
        response = await client.post(f"/api/v1/jobs/{job_id}/retry/validate", json=keyed)
        assert response.status_code == 422, response.text
        assert "judge.api_key" in response.text and "sk-x1" not in response.text
        # The same overrides without the key are still returned for Confirm.
        keyless = {"config_json": json.dumps(EVAL_BODY), "judge": judge}
        response = await client.post(f"/api/v1/jobs/{job_id}/retry/validate", json=keyless)
        assert response.status_code == 200, response.text
        assert response.json()["retry_overrides"] == keyless

    @pytest.mark.asyncio
    async def test_retry_validates_a_parent_given_through_config_json(
        self, client: httpx.AsyncClient
    ) -> None:
        job_id = await self._seed_failed_eval(client)
        override = {"config_json": json.dumps({"parent_job_id": "ghost-parent"})}
        response = await client.post(f"/api/v1/jobs/{job_id}/retry", json=override)
        assert response.status_code == 422, response.text

    @pytest.mark.asyncio
    async def test_retry_clones_request_config_verbatim(self, client: httpx.AsyncClient) -> None:
        job_id = await self._seed_failed_eval(client)
        response = await client.post(f"/api/v1/jobs/{job_id}/retry")
        assert response.status_code == 201, response.text
        new_job = response.json()
        assert new_job["id"] != job_id
        assert new_job["status"] == "queued"
        assert new_job["retry_of"] == job_id
        # request_config snapshot wins over the injected runtime keys
        config = new_job["config"]
        assert "eval_data_path" not in config
        assert "port" not in config
        assert config["topic"] == "rfe"

    @pytest.mark.asyncio
    async def test_retry_rejects_unresolvable_endpoint_base_url(
        self, client: httpx.AsyncClient
    ) -> None:
        # A job stored before endpoint validation existed can carry base_url "gateway";
        # retrying it hits the same 422 as create instead of failing every sample.
        job_id = await self._seed_failed_eval(client)
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """UPDATE jobs
                      SET request_config = jsonb_set(
                          request_config, '{judge}',
                          '{"base_url": "gateway", "model": "judge-model"}'::jsonb)
                    WHERE id = $1""",
                job_id,
            )
        response = await client.post(f"/api/v1/jobs/{job_id}/retry")
        assert response.status_code == 422
        assert "judge.base_url is neither" in response.text

    @pytest.mark.asyncio
    async def test_validate_retry_shows_the_config_the_retry_creates(
        self, client: httpx.AsyncClient
    ) -> None:
        # Morty can't create a retry: it validates one, and the user's Confirm sends the card's
        # retry_overrides to the retry endpoint. Both clone the same stored config, so the job
        # gets exactly the config the card showed.
        job_id = await self._seed_failed_eval(client)
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            jobs_before = await conn.fetchval("SELECT count(*) FROM jobs")
        response = await client.post(f"/api/v1/jobs/{job_id}/retry/validate")
        assert response.status_code == 200, response.text
        card = response.json()
        assert card["valid"] is True
        assert card["job_type"] == "eval"
        assert card["retry_of"] == job_id
        assert card["retry_overrides"] == {}
        assert "eval_data_path" not in card["config"]
        assert card["config"]["topic"] == "rfe"
        async with _db_conn._pool.acquire() as conn:
            assert await conn.fetchval("SELECT count(*) FROM jobs") == jobs_before

        created = await client.post(f"/api/v1/jobs/{job_id}/retry", json=card["retry_overrides"])
        assert created.status_code == 201, created.text
        assert created.json()["retry_of"] == job_id
        assert created.json()["config"] == card["config"]

    @pytest.mark.asyncio
    async def test_validate_retry_card_carries_its_overrides(
        self, client: httpx.AsyncClient
    ) -> None:
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs
                       (id, type, status, config, request_config, created_at)
                   VALUES ('sdg-retry-3', 'sdg', 'cancelled',
                           '{"topic": "rfe", "num_records": 100}'::jsonb,
                           '{"topic": "rfe", "num_records": 100}'::jsonb, now())"""
            )
        response = await client.post(
            "/api/v1/jobs/sdg-retry-3/retry/validate", json={"num_records": 2000}
        )
        assert response.status_code == 200, response.text
        card = response.json()
        assert card["job_type"] == "sdg"
        assert card["retry_overrides"] == {"num_records": 2000}
        assert card["config"]["num_records"] == 2000

        created = await client.post(
            "/api/v1/jobs/sdg-retry-3/retry", json=card["retry_overrides"]
        )
        assert created.status_code == 201, created.text
        assert created.json()["config"] == card["config"]

    @pytest.mark.asyncio
    async def test_retry_legacy_row_strips_runtime_keys(self, client: httpx.AsyncClient) -> None:
        """Rows whose snapshot was taken from a resolved config (the
        migration's best-effort backfill) still lose the runtime keys —
        the builder recomputes them."""
        job_id = await self._seed_failed_eval(client)
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            # Simulate the migration backfill: snapshot = resolved config
            # (rubric present, runtime keys present).
            await conn.execute("UPDATE jobs SET request_config = config WHERE id = $1", job_id)
        response = await client.post(f"/api/v1/jobs/{job_id}/retry")
        assert response.status_code == 201, response.text
        config = response.json()["config"]
        assert "eval_data_path" not in config
        assert "port" not in config
        assert "served_model_name" not in config
        assert config["topic"] == "rfe"  # preserved from the stored config

    @pytest.mark.asyncio
    async def test_retry_clones_rubric_verbatim(self, client: httpx.AsyncClient) -> None:
        criteria = [{"name": "verdict_accuracy", "description": "original text"}]
        job_id = (await _create_eval(client, rubric=criteria, topic="rfe")).json()["id"]
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute("UPDATE jobs SET status = 'failed' WHERE id = $1", job_id)
        retried = (await client.post(f"/api/v1/jobs/{job_id}/retry")).json()
        assert retried["config"]["rubric"] == criteria

    @pytest.mark.asyncio
    @pytest.mark.parametrize("suffix", ["retry", "retry/validate"])
    async def test_retry_requires_failed_status(
        self, client: httpx.AsyncClient, suffix: str
    ) -> None:
        job_id = (await _create_eval(client)).json()["id"]  # queued
        response = await client.post(f"/api/v1/jobs/{job_id}/{suffix}")
        assert response.status_code == 422
        assert "only failed or cancelled" in response.json()["message"]

    @pytest.mark.asyncio
    async def test_retry_generalizes_to_sdg(self, client: httpx.AsyncClient) -> None:
        # Retry is no longer eval-only — an SDG (or training) job clones its config
        # forward too, via the shared mirror.clone path.
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs
                       (id, type, status, config, request_config, created_at)
                   VALUES ('sdg-retry-1', 'sdg', 'failed',
                           '{"topic": "rfe", "num_records": 100}'::jsonb,
                           '{"topic": "rfe", "num_records": 100}'::jsonb, now())"""
            )
        response = await client.post("/api/v1/jobs/sdg-retry-1/retry")
        assert response.status_code == 201, response.text
        new_job = response.json()
        assert new_job["type"] == "sdg"
        assert new_job["retry_of"] == "sdg-retry-1"
        assert new_job["config"]["topic"] == "rfe"  # recipe carried forward
        # An unchanged rerun reproduces the original volume — num_records is a
        # non-recipe field the clone strips, so the retry path restores it from source.
        assert new_job["config"]["num_records"] == 100

    @pytest.mark.asyncio
    async def test_retry_keeps_sdg_preview_mode(self, client: httpx.AsyncClient) -> None:
        # The clone strips mode along with num_records. An unchanged retry of a preview must
        # stay a ~10-row preview, not run the full count; an override still wins.
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs
                       (id, type, status, config, request_config, created_at)
                   VALUES ('sdg-preview', 'sdg', 'cancelled',
                           '{"topic": "rfe", "num_records": 100, "mode": "preview"}'::jsonb,
                           '{"topic": "rfe", "num_records": 100, "mode": "preview"}'::jsonb,
                           now())"""
            )
        card = (await client.post("/api/v1/jobs/sdg-preview/retry/validate")).json()
        assert card["config"]["mode"] == "preview"
        assert card["config"]["num_records"] == 100
        created = await client.post(
            "/api/v1/jobs/sdg-preview/retry", json=card["retry_overrides"]
        )
        assert created.status_code == 201, created.text
        assert created.json()["config"] == card["config"]

        overridden = await client.post(
            "/api/v1/jobs/sdg-preview/retry/validate", json={"mode": "create"}
        )
        assert overridden.json()["config"]["mode"] == "create"

    @pytest.mark.asyncio
    async def test_retry_keeps_supported_legacy_sdg_configs(
        self, client: httpx.AsyncClient
    ) -> None:
        # Older SDG snapshots name a column's model by model_config_alias and can carry stale
        # top-level keys; the schema rejects both, so retry translates them first, as build() does.
        import amortized.db.connection as _db_conn

        legacy = {
            "topic": "rfe",
            "num_records": 10,
            "temperature": 0.7,
            "model_configs": [{"alias": "t", "model": "gpt-4o-mini", "provider": "openai"}],
            "columns": [
                {
                    "name": "q",
                    "column_type": "llm-text",
                    "model_config_alias": "t",
                    "prompt": "Write a question",
                }
            ],
        }
        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs (id, type, status, config, request_config, created_at)
                   VALUES ('sdg-legacy', 'sdg', 'failed', $1::jsonb, $1::jsonb, now())""",
                json.dumps(legacy),
            )
        response = await client.post("/api/v1/jobs/sdg-legacy/retry")
        assert response.status_code == 201, response.text
        config = response.json()["config"]
        assert config["columns"][0]["model_alias"] == "t"
        assert "model_config_alias" not in config["columns"][0]
        assert "temperature" not in config

    @pytest.mark.asyncio
    async def test_retry_with_malformed_sdg_columns_is_a_field_error(
        self, client: httpx.AsyncClient
    ) -> None:
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs (id, type, status, config, request_config, created_at)
                   VALUES ('sdg-bad-cols', 'sdg', 'failed', '{"topic": "rfe"}'::jsonb,
                           '{"topic": "rfe"}'::jsonb, now())"""
            )
        response = await client.post("/api/v1/jobs/sdg-bad-cols/retry", json={"columns": 1})
        assert response.status_code == 422, response.text
        assert "columns" in response.text

    @pytest.mark.asyncio
    async def test_retry_rerun_with_overrides(self, client: httpx.AsyncClient) -> None:
        # "regenerate, 2000 records" — overrides land on the cloned config.
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs
                       (id, type, status, config, request_config, created_at)
                   VALUES ('sdg-retry-2', 'sdg', 'failed',
                           '{"topic": "rfe"}'::jsonb,
                           '{"topic": "rfe"}'::jsonb, now())"""
            )
        response = await client.post("/api/v1/jobs/sdg-retry-2/retry", json={"num_records": 2000})
        assert response.status_code == 201, response.text
        assert response.json()["config"]["num_records"] == 2000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("suffix", ["retry", "retry/validate"])
    async def test_retry_validates_overridden_parent(
        self, client: httpx.AsyncClient, suffix: str
    ) -> None:
        # A parent_job_id override must be validated: core_create_job pulls the parent
        # from config when the arg is empty, so an unvalidated override would link the
        # retry to a missing parent. The original job has no parent and a standalone
        # data source (eval_data_run_id), so only the override introduces the parent.
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs
                       (id, type, status, config, request_config, created_at)
                   VALUES ('eval-retry-parent', 'eval', 'failed', $1::jsonb, $1::jsonb, now())""",
                json.dumps(
                    {  # a complete eval (retry validates the merged config like a create)
                        "eval_data_run_id": "run-x",
                        "endpoint": {"base_url": "http://e:8000/v1", "model": "m"},
                        "judge": {"base_url": "http://j:8000/v1", "model": "j"},
                        "rubric": [{"name": "relevance", "description": "on topic"}],
                    }
                ),
            )
        response = await client.post(
            f"/api/v1/jobs/eval-retry-parent/{suffix}",
            json={"parent_job_id": "ghost-parent"},
        )
        assert response.status_code == 422, response.text
        assert "ghost-parent" in response.json()["message"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("suffix", ["retry", "retry/validate"])
    async def test_retry_rejects_unsupported_type(
        self, client: httpx.AsyncClient, suffix: str
    ) -> None:
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs (id, type, status, config, created_at)
                   VALUES ('serve-1', 'serve', 'failed', '{}', now())"""
            )
        response = await client.post(f"/api/v1/jobs/serve-1/{suffix}")
        assert response.status_code == 422
        assert "cannot be retried" in response.json()["message"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("suffix", ["retry", "retry/validate"])
    async def test_retry_unknown_job_404(self, client: httpx.AsyncClient, suffix: str) -> None:
        response = await client.post(f"/api/v1/jobs/missing/{suffix}")
        assert response.status_code == 404


class TestEvalEndpointSuggestions:
    @pytest.mark.asyncio
    async def test_suggestions_without_training_job(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/api/v1/eval/endpoint-suggestions")
        assert response.status_code == 200
        data = response.json()
        assert data["training_job_id"] == ""
        assert data["model"] == ""
        assert isinstance(data["known_endpoints"], list)

    @pytest.mark.asyncio
    async def test_suggestions_for_training_job(self, client: httpx.AsyncClient) -> None:
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO jobs (id, type, status, config, created_at, mlflow_run_id)
                   VALUES ('tj-9', 'training', 'succeeded',
                           '{"model_name_or_path": "Qwen/Qwen3.5-2B", "algorithm": "lora_sft"}',
                           now(), 'run9')"""
            )

        class FakeClient:
            def __init__(self, tracking_uri: str, timeout: float = 30.0) -> None:
                pass

            async def list_gateway_models(self) -> list[dict]:
                return [
                    {"name": "gpt-oss", "provider": "openai", "model_name": "openai/gpt-oss-120b"}
                ]

            async def get_run(self, run_id: str) -> dict:
                return {
                    "data": {"tags": [{"key": "model_display_name", "value": "mdl-rfe-scorer"}]}
                }

        from unittest.mock import patch

        import amortized.config as config_mod

        with (
            patch("amortized.api.eval.MLflowClient", FakeClient),
            patch(
                "amortized.api.eval.gateway_mlflow_client",
                lambda: FakeClient("http://mlflow:5000"),
            ),
            patch.object(config_mod.settings, "mlflow_tracking_uri", "http://mlflow:5000"),
            patch.object(config_mod.settings, "gateway_url", "http://gw:5000/v1"),
        ):
            response = await client.get(
                "/api/v1/eval/endpoint-suggestions", params={"training_job_id": "tj-9"}
            )

        assert response.status_code == 200
        data = response.json()
        assert data["model"] == "mdl-rfe-scorer"
        assert data["known_endpoints"][0]["name"] == "gpt-oss"
        assert data["known_endpoints"][0]["model_name"] == "gpt-oss"
        assert data["known_endpoints"][0]["provider_model_name"] == "openai/gpt-oss-120b"
        assert data["known_endpoints"][0]["base_url"] == "http://gw:5000/v1"
        # The gateway routes by endpoint name; model_name would 404 there.
        assert data["known_endpoints"][0]["model"] == "gpt-oss"

    @pytest.mark.asyncio
    async def test_suggestions_unknown_training_job(self, client: httpx.AsyncClient) -> None:
        response = await client.get(
            "/api/v1/eval/endpoint-suggestions", params={"training_job_id": "nope"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["model"] == ""
        assert "not found" in data.get("message", "")


class TestJudgeProviderResolution:
    """The judge/endpoint api-key wiring: a base_url naming an enabled provider
    resolves to its real endpoint + its injected key env-var, so the job authenticates
    with the forwarded key (the same keys SDG forwards). Any other base_url is a
    keyless URL."""

    def test_provider_name_resolves_to_endpoint_and_injected_key(self, monkeypatch) -> None:
        monkeypatch.setattr(
            eval_builder,
            "resolve_provider",
            lambda name: (
                {
                    "name": "openai",
                    "endpoint": "https://api.openai.com/v1",
                    "provider_type": "openai",
                    "api_key": "OPENAI_API_KEY",
                }
                if name == "openai"
                else None
            ),
        )
        spec = eval_builder._endpoint_spec(
            {"judge": {"base_url": "openai", "model": "gpt-5"}},
            "judge",
        )
        assert spec["base_url"] == "https://api.openai.com/v1"
        # points at the injected provider key var, not the bespoke (unset) one
        assert spec["api_key_env"] == "OPENAI_API_KEY"

    def test_literal_url_is_keyless(self, monkeypatch) -> None:
        monkeypatch.setattr(eval_builder, "resolve_provider", lambda name: None)
        spec = eval_builder._endpoint_spec(
            {"judge": {"base_url": "http://judge:8000/v1", "model": "m"}},
            "judge",
        )
        assert spec["base_url"] == "http://judge:8000/v1"
        # No key env at all: a key the server forwards to jobs never goes to a URL the config
        # names (keyed models come from providers configured in Settings).
        assert spec["api_key_env"] == ""

    @pytest.mark.asyncio
    async def test_provider_name_delivers_its_key_only_through_env(self, monkeypatch) -> None:
        monkeypatch.setenv("MAAS_BASE_URL", "https://maas.example.com/v1/")
        monkeypatch.setenv("MAAS_API_KEY", "sk-maas-secret")
        config = {**EVAL_BODY, "endpoint": {"base_url": "maas", "model": "qwen"}}

        result = await eval_builder.build({"id": "j1", "type": "eval"}, config, {})

        import json

        runner = json.loads(result.config_files["config.json"])
        assert runner["endpoints"]["model"]["base_url"] == "https://maas.example.com/v1"
        assert runner["endpoints"]["model"]["api_key_env"] == "MAAS_API_KEY"
        # the key travels only in the job's env (a per-job Secret), never in its config
        assert result.env["MAAS_API_KEY"] == "sk-maas-secret"
        assert "sk-maas-secret" not in result.config_files["config.json"]
        assert "sk-maas-secret" not in json.dumps(result.resolved_config)


class TestAdaptBodyForParamError:
    """The runner adapts a chat body from a provider's 400 (no model-family hardcoding)."""

    def _load_runner_module(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "containers" / "eval" / "run_eval.py"
        spec = importlib.util.spec_from_file_location("run_eval", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_reasoning_error_remaps_tokens_and_drops_temperature(self) -> None:
        m = self._load_runner_module()
        body = {"model": "gpt-5.6-sol", "messages": [], "temperature": 0.0, "max_tokens": 1024}
        out = m.adapt_body_for_param_error(
            body, "use 'max_completion_tokens' instead of 'max_tokens'"
        )
        assert out is not None
        assert out["max_completion_tokens"] == 1024
        assert "max_tokens" not in out
        assert "temperature" not in out
        assert body["max_tokens"] == 1024  # original body not mutated

    def test_temperature_only_error_drops_temperature(self) -> None:
        m = self._load_runner_module()
        body = {"model": "x", "messages": [], "temperature": 0.0, "max_tokens": 1024}
        out = m.adapt_body_for_param_error(
            body, "Unsupported value: 'temperature' does not support 0.0 with this model."
        )
        assert out is not None
        assert "temperature" not in out
        assert out["max_tokens"] == 1024

    def test_unrelated_error_returns_none(self) -> None:
        m = self._load_runner_module()
        body = {"model": "x", "messages": [], "temperature": 0.0, "max_tokens": 1024}
        assert m.adapt_body_for_param_error(body, "rate limit exceeded") is None


class TestEndpointRetries:
    """The runner's retry loop (over a real httpx client + MockTransport): an Anthropic 400
    about temperature is adapted away (models after Opus 4.6 reject a non-default value), and an
    adapted retry still fires even after transient failures consumed part of the retry budget."""

    def _load_runner_module(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "containers" / "eval" / "run_eval.py"
        spec = importlib.util.spec_from_file_location("run_eval", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @pytest.mark.asyncio
    async def test_anthropic_messages_adapts_temperature_400(self) -> None:
        import json as _json

        m = self._load_runner_module()
        seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = _json.loads(request.content)
            seen.append(body)
            if "temperature" in body:
                return httpx.Response(
                    400,
                    json={
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "`temperature` is deprecated for this model.",
                        },
                    },
                )
            return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            out = await m.anthropic_messages(
                http,
                {"base_url": "https://api.anthropic.com/v1", "model": "claude-opus-4-8"},
                [{"role": "user", "content": "hi"}],
                temperature=0.0,
                max_tokens=64,
                api_key="sk-ant",
            )

        assert out == "ok"
        assert "temperature" in seen[0]  # first body 400'd on temperature
        assert "temperature" not in seen[1]  # adapted retry dropped it

    @pytest.mark.asyncio
    async def test_adapt_retry_survives_prior_transient_failures(self, monkeypatch) -> None:
        import json as _json

        m = self._load_runner_module()

        async def _no_sleep(*_a: object, **_k: object) -> None:
            return None

        monkeypatch.setattr(m.asyncio, "sleep", _no_sleep)

        calls = {"n": 0}
        seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            body = _json.loads(request.content)
            seen.append(body)
            if calls["n"] <= 2:  # two transient failures first
                return httpx.Response(503, json={"error": "upstream unavailable"})
            if "temperature" in body:  # then a recoverable param error
                return httpx.Response(
                    400, json={"error": {"message": "temperature is not supported"}}
                )
            return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            out = await m.chat_completion(
                http,
                {"base_url": "http://judge:8000/v1", "model": "reasoner"},
                [{"role": "user", "content": "q"}],
                temperature=0.0,
                max_tokens=64,
                api_key="k",
            )

        # Two 503s used attempts, the 400 was adapted, and the free retry succeeded — the old
        # loop would have exhausted MAX_RETRIES on the `continue` and never sent the adapted body.
        assert out == "done"
        assert calls["n"] == 4
        assert "temperature" not in seen[-1]

    @pytest.mark.asyncio
    async def test_adapts_two_distinct_param_errors_in_sequence(self, monkeypatch) -> None:
        # A reasoning model can reject temperature AND the token param in separate 400s. The old
        # one-shot guard stopped after the first adaptation and the second 400 then failed the call.
        import json as _json

        m = self._load_runner_module()

        async def _no_sleep(*_a: object, **_k: object) -> None:
            return None

        monkeypatch.setattr(m.asyncio, "sleep", _no_sleep)

        seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = _json.loads(request.content)
            seen.append(body)
            if "temperature" in body:  # first complaint
                return httpx.Response(
                    400, json={"error": {"message": "temperature is not supported"}}
                )
            if "max_tokens" in body:  # second, distinct complaint
                return httpx.Response(
                    400, json={"error": {"message": "max_completion_tokens is required"}}
                )
            return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            out = await m.chat_completion(
                http,
                {"base_url": "http://judge:8000/v1", "model": "reasoner"},
                [{"role": "user", "content": "q"}],
                temperature=0.0,
                max_tokens=64,
                api_key="k",
            )

        assert out == "done"
        # both params were adapted across the two 400s
        assert "temperature" not in seen[-1]
        assert "max_tokens" not in seen[-1]
        assert seen[-1].get("max_completion_tokens") == 64


class TestJobImageTag:
    """job_image_tag pins the amortized-CI job images (eval, SDG, document); the upstream training
    image is pinned separately by training_image_tag."""

    @pytest.mark.asyncio
    async def test_job_image_tag_pins_ci_job_images(self, monkeypatch) -> None:
        import amortized.config as config_mod

        reg = "ghcr.io/amortized-ai"
        monkeypatch.setattr(config_mod.settings, "job_image_tag", "sha-abc123")
        # the shared helper composes any CI job image at the pinned tag
        assert config_mod.job_image("data-designer") == f"{reg}/data-designer:sha-abc123"
        assert config_mod.job_image("document") == f"{reg}/document:sha-abc123"
        # and the eval builder picks it up end-to-end
        result = await eval_builder.build(
            {"id": "j1", "type": "eval"}, {**EVAL_BODY, "judge": JUDGE}, {}
        )
        assert result.image == f"{reg}/eval:sha-abc123"

    @pytest.mark.asyncio
    async def test_training_image_tag_independent_of_job_image_tag(self, monkeypatch) -> None:
        import amortized.config as config_mod
        from amortized.jobs import training as training_builder

        reg = "ghcr.io/amortized-ai"
        # Different tags on purpose: the training image is built upstream (training-hub), not per
        # amortized commit, so a job_image_tag sha must never leak onto it.
        monkeypatch.setattr(config_mod.settings, "job_image_tag", "sha-abc123")
        monkeypatch.setattr(config_mod.settings, "training_image_tag", "0.1.0")

        # the training builder uses training_image_tag, not job_image_tag
        train = await training_builder.build(
            {"id": "t1", "type": "training"}, {"algorithm": "osft"}, {}
        )
        assert train.image == f"{reg}/training:0.1.0"

        # classification eval runs in the training image → training_image_tag, not job_image_tag
        clf = await eval_builder.build(
            {"id": "e1", "type": "eval"},
            {
                "eval_mode": "classification",
                "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
                "eval_data_run_id": "run123",
                "class_labels": ["A", "B"],
            },
            {},
        )
        assert clf.image == f"{reg}/training:0.1.0"

    @pytest.mark.asyncio
    async def test_empty_training_tag_does_not_fall_back_to_job_tag(self, monkeypatch) -> None:
        import amortized.config as config_mod
        from amortized.jobs import training as training_builder

        reg = "ghcr.io/amortized-ai"
        # An empty training override must resolve to "latest", not leak the pinned CI sha onto the
        # training image (which has no matching tag).
        monkeypatch.setattr(config_mod.settings, "job_image_tag", "sha-abc123")
        monkeypatch.setattr(config_mod.settings, "training_image_tag", "")

        train = await training_builder.build(
            {"id": "t1", "type": "training"}, {"algorithm": "osft"}, {}
        )
        assert train.image == f"{reg}/training:latest"


class TestClassificationEvalOnSuccess:
    @pytest.mark.asyncio
    async def test_tags_runner_detected_classifier_kind(self, monkeypatch) -> None:
        import json

        import amortized.config as config_mod
        from amortized.core import mlflow_client

        tags: dict[str, str] = {}

        async def _tag(_run, key, value):
            tags[key] = value

        class _Client:
            def __init__(self, _uri):
                pass

            async def get_artifact_text(self, _run, _path):
                return json.dumps(
                    {
                        "results": {
                            "classifier_kind": "head",
                            "scores": {"accuracy": 0.9, "macro_f1": 0.9},
                            "model": {"num_samples": 10},
                        }
                    }
                )

        monkeypatch.setattr(eval_builder, "set_mlflow_run_tag", _tag)
        monkeypatch.setattr(mlflow_client, "MLflowClient", _Client)
        monkeypatch.setattr(config_mod.settings, "mlflow_tracking_uri", "http://mlflow")
        job = {"id": "e1", "config": {"eval_mode": "classification", "model_name_or_path": "m"}}
        await eval_builder.on_success(job, "run-1")
        assert tags["eval_classifier_kind"] == "head"
        assert tags["eval_score_accuracy"] == "0.9"
