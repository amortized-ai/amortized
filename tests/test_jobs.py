"""Tests for job CRUD API endpoints."""

import json
import os
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from conftest import TEST_DATABASE_URL

from amortized import main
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
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        from amortized.db import init_db

        await init_db()
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute("TRUNCATE jobs")
        yield c  # type: ignore[misc]


TRAINING_BODY = {
    "algorithm": "sft",
    "model_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct",
    "data_path": "./data.jsonl",
}

SDG_BODY = {
    "num_records": 10,
    "columns": [
        {
            "column_type": "sampler",
            "name": "q",
            "sampler_type": "category",
            "params": {"values": ["A", "B"]},
        }
    ],
}


async def _create_training(client: httpx.AsyncClient, **overrides: object) -> httpx.Response:
    body = {**TRAINING_BODY, **overrides}
    return await client.post("/api/v1/jobs/training", json=body)


async def _create_sdg(client: httpx.AsyncClient) -> httpx.Response:
    return await client.post("/api/v1/jobs/sdg", json=SDG_BODY)


class TestCreateJob:
    @pytest.mark.asyncio
    async def test_create_training_job(self, client: httpx.AsyncClient) -> None:
        response = await _create_training(client)
        assert response.status_code == 201
        data = response.json()
        assert data["type"] == "training"
        assert data["status"] == "queued"
        assert data["config"]["model_name_or_path"] == "Qwen/Qwen2.5-1.5B-Instruct"
        assert data["id"]

    @pytest.mark.asyncio
    async def test_create_sdg_job(self, client: httpx.AsyncClient) -> None:
        response = await client.post(
            "/api/v1/jobs/sdg",
            json={
                "num_records": 10,
                "columns": [
                    {
                        "column_type": "llm-text",
                        "name": "question",
                        "model_alias": "text",
                        "system_prompt": "Generate a question.",
                        "prompt": "Context: {{ content }}",
                    }
                ],
                "model_configs": [{"alias": "text", "model": "gpt-4o", "provider": "gateway"}],
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["type"] == "sdg"
        assert data["status"] == "queued"
        assert data["config"]["num_records"] == 10

    @pytest.mark.asyncio
    async def test_create_training_with_parent_job_id(
        self,
        client: httpx.AsyncClient,
    ) -> None:
        response = await _create_training(client, parent_job_id="abc-123")
        assert response.status_code == 201
        assert response.json()["parent_job_id"] == "abc-123"

    @pytest.mark.asyncio
    async def test_create_training_with_data_run_id(self, client: httpx.AsyncClient) -> None:
        # Direct dataset run reference (uploaded dataset or materialized
        # split) instead of parent_job_id / data_path.
        response = await _create_training(client, data_run_id="d" * 32, data_path="")
        assert response.status_code == 201
        data = response.json()
        assert data["type"] == "training"
        assert data["config"]["data_run_id"] == "d" * 32

    @pytest.mark.asyncio
    async def test_training_requires_some_data_reference(self, client: httpx.AsyncClient) -> None:
        response = await _create_training(client, data_path="")
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_training_missing_algorithm(self, client: httpx.AsyncClient) -> None:
        # The algorithm key-guard moved off the request model into _validate_training_data
        # (semantic check), so a missing algorithm is still a 422 — now naming algorithm.
        response = await client.post(
            "/api/v1/jobs/training",
            json={"model_name_or_path": "test"},
        )
        assert response.status_code == 422
        assert "algorithm" in str(response.json())

    @pytest.mark.asyncio
    async def test_training_missing_model(self, client: httpx.AsyncClient) -> None:
        response = await client.post(
            "/api/v1/jobs/training",
            json={"algorithm": "sft"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_sdg_missing_columns_accepted_as_empty(self, client: httpx.AsyncClient) -> None:
        # The columns key-guard is gone: a wholly missing columns key defaults to the empty
        # list, which DD permits (see test_sdg_empty_columns_accepted), so it is accepted
        # identically rather than rejected at the request layer.
        response = await client.post("/api/v1/jobs/sdg", json={})
        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_sdg_empty_columns_accepted(self, client: httpx.AsyncClient) -> None:
        response = await client.post("/api/v1/jobs/sdg", json={"columns": []})
        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_sdg_unknown_column_type(self, client: httpx.AsyncClient) -> None:
        response = await client.post(
            "/api/v1/jobs/sdg",
            json={"columns": [{"column_type": "llm_text", "name": "q"}]},
        )
        assert response.status_code == 422
        assert "llm_text" in str(response.json())

    @pytest.mark.asyncio
    async def test_sdg_valid_config(self, client: httpx.AsyncClient) -> None:
        response = await client.post(
            "/api/v1/jobs/sdg",
            json={
                "columns": [
                    {
                        "column_type": "sampler",
                        "name": "difficulty",
                        "sampler_type": "category",
                        "params": {"values": ["Easy", "Hard"]},
                    },
                    {
                        "column_type": "llm-text",
                        "name": "question",
                        "model_alias": "text",
                        "system_prompt": "Generate a question.",
                        "prompt": "Difficulty: {{ difficulty }}",
                    },
                ],
                "model_configs": [{"alias": "text", "model": "gpt-4o", "provider": "gateway"}],
            },
        )
        assert response.status_code == 201


class TestUpstreamDependencyPrecondition:
    """The 'don't advance past a non-succeeded upstream' invariant is enforced at the TOOL
    boundary: validate_*/create_* call _require_dependency_succeeded and return HTTP 422, which
    fastapi-mcp surfaces to the agent as a readable tool error it self-corrects from. This is
    the structural home of the invariant (it replaces the former agent.py prose stage-gate —
    see docs/agent-gates-proposal.md), so it is enforced for every driver tier."""

    @pytest.mark.asyncio
    async def test_training_rejects_nonexistent_parent(self, client: httpx.AsyncClient) -> None:
        # parent_job_id as the data source (no data_path) referencing a job that doesn't exist.
        resp = await _create_training(client, parent_job_id="no-such-job", data_path="")
        assert resp.status_code == 422
        assert "parent_job_id" in str(resp.json()).lower()

    @pytest.mark.asyncio
    async def test_training_rejects_unsucceeded_parent(self, client: httpx.AsyncClient) -> None:
        # A freshly-created SDG job is 'queued', not 'succeeded' — training on it must be rejected.
        sdg = await _create_sdg(client)
        assert sdg.status_code == 201
        parent_id = sdg.json()["id"]
        resp = await _create_training(client, parent_job_id=parent_id, data_path="")
        assert resp.status_code == 422
        assert "succeeded" in str(resp.json()).lower()

    @pytest.mark.asyncio
    async def test_validate_training_also_rejects_unsucceeded_parent(
        self, client: httpx.AsyncClient
    ) -> None:
        # The same invariant fires on the AGENT-facing validate_* tool (the model sees this 422
        # as a tool error), not only on the frontend create_* path.
        sdg = await _create_sdg(client)
        parent_id = sdg.json()["id"]
        body = {**TRAINING_BODY, "data_path": "", "parent_job_id": parent_id}
        resp = await client.post("/api/v1/jobs/training/validate", json=body)
        assert resp.status_code == 422
        assert "succeeded" in str(resp.json()).lower()

    @pytest.mark.asyncio
    async def test_validate_training_rejects_gpu_over_budget(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The budget check used to run only at create (the user's Confirm click), so the
        # agent never saw it; the validate tool now 422s and names the knob to change.
        from amortized.core import jobs as jobs_mod

        monkeypatch.setattr(jobs_mod._settings, "gpu_budget", 0)
        body = {
            "algorithm": "embedding_sft",
            "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
            "data_path": "./data.parquet",
            "train_on_gpu": True,
        }
        resp = await client.post("/api/v1/jobs/training/validate", json=body)
        assert resp.status_code == 422
        assert "set train_on_gpu=false" in str(resp.json())

        resp = await client.post(
            "/api/v1/jobs/training/validate", json={**body, "train_on_gpu": False}
        )
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_validate_classifier_peft_over_budget_names_use_peft(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # classifier_sft with use_peft needs a GPU even with train_on_gpu unset, so the
        # error must point at use_peft — "set train_on_gpu=false" would change nothing.
        from amortized.core import jobs as jobs_mod

        monkeypatch.setattr(jobs_mod._settings, "gpu_budget", 0)
        body = {
            "algorithm": "classifier_sft",
            "model_name_or_path": "Qwen/Qwen3-0.6B",
            "data_path": "./data.parquet",
            "use_peft": True,
        }
        resp = await client.post("/api/v1/jobs/training/validate", json=body)
        assert resp.status_code == 422
        detail = str(resp.json())
        assert "set use_peft=false" in detail
        assert "train_on_gpu=false" not in detail

        resp = await client.post("/api/v1/jobs/training/validate", json={**body, "use_peft": False})
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_validate_eval_rejects_gpu_over_budget(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # An eval that serves its model in-pod needs a GPU; with none in the budget the
        # validate tool must say so instead of the create call failing at Confirm.
        from amortized.core import jobs as jobs_mod

        monkeypatch.setattr(jobs_mod._settings, "gpu_budget", 0)
        body = {"model_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct", "eval_data_path": "./e.jsonl"}
        resp = await client.post("/api/v1/jobs/eval/validate", json=body)
        assert resp.status_code == 422
        detail = str(resp.json())
        assert "per-user GPU budget is 0" in detail
        # nproc_per_node can't go below 1, so a zero budget points at an endpoint instead.
        assert "evaluate through an endpoint" in detail
        assert "reduce nproc_per_node" not in detail

    @pytest.mark.asyncio
    async def test_trust_remote_code_requires_revision(self, client: httpx.AsyncClient) -> None:
        # Remote code runs in a pod holding storage/MLflow credentials: require a pinned commit.
        body = {
            "algorithm": "classifier_sft",
            "model_name_or_path": "org/custom-arch",
            "data_path": "./d.parquet",
            "trust_remote_code": True,
        }
        resp = await client.post("/api/v1/jobs/training/validate", json=body)
        assert resp.status_code == 422
        assert "requires revision" in str(resp.json())
        # A branch/tag (or a short hash) can move between review and execution.
        for mutable in ("main", "v1.0", "0123abc"):
            resp = await client.post(
                "/api/v1/jobs/training/validate", json={**body, "revision": mutable}
            )
            assert resp.status_code == 422, mutable
        resp = await client.post(
            "/api/v1/jobs/training/validate", json={**body, "revision": "a" * 40}
        )
        assert resp.status_code == 200

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "options",
        [
            {"revision": "a" * 40},
            {"trust_remote_code": True, "revision": "a" * 40},
            {"trust_remote_code": True},
        ],
    )
    @pytest.mark.parametrize("algorithm", ["lora_sft", "lora-sft", "qlora"])
    async def test_lora_sft_rejects_revision_and_remote_code(
        self, client: httpx.AsyncClient, algorithm: str, options: dict[str, Any]
    ) -> None:
        # training-hub's lora_sft loads the default branch whatever the revision, so the
        # export merge couldn't load the weights the adapter was trained on.
        body = {**TRAINING_BODY, "algorithm": algorithm, **options}
        resp = await client.post("/api/v1/jobs/training/validate", json=body)
        assert resp.status_code == 422
        detail = str(resp.json())
        assert "lora_sft doesn't support revision or trust_remote_code" in detail
        assert "requires revision" not in detail

    @pytest.mark.asyncio
    async def test_lora_sft_rejects_effective_batch_not_divisible_by_grad_accum(
        self, client: httpx.AsyncClient
    ) -> None:
        # training-hub >= 0.12.2's lora_sft raises on it in the pod; reject it at validation.
        body = {**TRAINING_BODY, "algorithm": "lora_sft", "effective_batch_size": 10,
                "gradient_accumulation_steps": 4}
        resp = await client.post("/api/v1/jobs/training/validate", json=body)
        assert resp.status_code == 422
        detail = str(resp.json())
        assert "must be divisible by gradient_accumulation_steps (4)" in detail
        assert "Try effective_batch_size=8 or 12" in detail

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "options",
        [
            {"effective_batch_size": 12, "gradient_accumulation_steps": 4},
            {"effective_batch_size": 7},
            {"gradient_accumulation_steps": 3},
        ],
    )
    async def test_lora_sft_accepts_divisible_or_default_batch(
        self, client: httpx.AsyncClient, options: dict[str, Any]
    ) -> None:
        body = {**TRAINING_BODY, "algorithm": "lora_sft", **options}
        resp = await client.post("/api/v1/jobs/training/validate", json=body)
        assert "must be divisible by gradient_accumulation_steps" not in str(resp.json())

    @pytest.mark.asyncio
    async def test_training_rejects_parent_and_data_run_together(
        self, client: httpx.AsyncClient
    ) -> None:
        # Both set once trained on the parent's full SDG output, held-out rows included.
        # The agent-facing validate tool and create both 422 and name the one to keep.
        body = {
            **TRAINING_BODY,
            "data_path": "",
            "parent_job_id": "abc-123",
            "data_run_id": "d" * 32,
        }
        for path in ("/api/v1/jobs/training/validate", "/api/v1/jobs/training"):
            resp = await client.post(path, json=body)
            assert resp.status_code == 422
            detail = str(resp.json())
            assert "keep data_run_id" in detail
            assert "remove parent_job_id" in detail

    @pytest.mark.asyncio
    async def test_retry_legacy_training_with_both_sources_keeps_data_run(
        self, client: httpx.AsyncClient
    ) -> None:
        # A training job stored before both data sources were rejected carries a parent
        # and a data_run_id. Retrying it must not hit a 422 the caller can't act on (the
        # stored parent wins over overrides): the retry keeps data_run_id, drops the parent.
        created = await _create_training(client, data_run_id="d" * 32, data_path="")
        job_id = created.json()["id"]
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                "UPDATE jobs SET status = 'failed', parent_job_id = 'legacy-sdg' WHERE id = $1",
                job_id,
            )
        card = await client.post(f"/api/v1/jobs/{job_id}/retry/validate")
        assert card.status_code == 200, card.text
        assert card.json()["job_type"] == "training"
        assert card.json()["parent_job_id"] == ""
        resp = await client.post(f"/api/v1/jobs/{job_id}/retry")
        assert resp.status_code == 201, resp.text
        new_job = resp.json()
        assert new_job["config"]["data_run_id"] == "d" * 32
        assert not new_job.get("parent_job_id")
        assert new_job["config"] == card.json()["config"]

    async def _seed_failed_training_resuming_from(
        self, client: httpx.AsyncClient, training_job_id: str
    ) -> str:
        job_id = (await _create_training(client)).json()["id"]
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                "UPDATE jobs SET status = 'failed', request_config = request_config || $2::jsonb"
                " WHERE id = $1",
                job_id,
                json.dumps({"training_job_id": training_job_id}),
            )
        return job_id

    @pytest.mark.asyncio
    @pytest.mark.parametrize("suffix", ["retry", "retry/validate"])
    async def test_retry_training_checks_model_source(
        self, client: httpx.AsyncClient, suffix: str
    ) -> None:
        # A retry runs the model-source check create_training_job runs: training_job_id must
        # name a succeeded training job (the dependency gate alone doesn't check the type).
        sdg_id = (await _create_sdg(client)).json()["id"]
        job_id = await self._seed_failed_training_resuming_from(client, sdg_id)
        resp = await client.post(f"/api/v1/jobs/{job_id}/{suffix}")
        assert resp.status_code == 422, resp.text
        assert "must be 'training'" in resp.text

    @pytest.mark.asyncio
    async def test_retry_training_card_shows_model_source_warnings(
        self, client: httpx.AsyncClient
    ) -> None:
        source_id = (await _create_training(client)).json()["id"]
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute(
                "UPDATE jobs SET status = 'succeeded', mlflow_run_id = 'run-1',"
                " config = config || '{\"algorithm\": \"lora_sft\"}'::jsonb WHERE id = $1",
                source_id,
            )
        job_id = await self._seed_failed_training_resuming_from(client, source_id)
        card = await client.post(f"/api/v1/jobs/{job_id}/retry/validate")
        assert card.status_code == 200, card.text
        warnings = " ".join(card.json()["warnings"])
        assert "LoRA" in warnings
        assert "training_job_id takes precedence" in warnings

    @pytest.mark.asyncio
    async def test_validate_eval_rejects_unsucceeded_dataset_parent(
        self, client: httpx.AsyncClient
    ) -> None:
        # Eval has TWO upstream deps; the dataset parent (parent_job_id) must be 'succeeded'.
        sdg = await _create_sdg(client)
        parent_id = sdg.json()["id"]
        body = {
            "model_name_or_path": "Qwen/Qwen3.5-0.8B",
            "judge": {"base_url": "http://x/v1", "model": "gpt-oss"},
            "rubric": [{"name": "acc", "description": "Is the answer correct?"}],
            "parent_job_id": parent_id,
        }
        resp = await client.post("/api/v1/jobs/eval/validate", json=body)
        assert resp.status_code == 422
        assert "succeeded" in str(resp.json()).lower()

    @pytest.mark.asyncio
    async def test_validate_eval_rejects_unsucceeded_training_model(
        self, client: httpx.AsyncClient
    ) -> None:
        # Eval's other upstream dep: the model under eval (training_job_id) must be 'succeeded'.
        # A fresh training job is 'queued', so evaluating it must be rejected at validate time.
        tr = await _create_training(client)
        tr_id = tr.json()["id"]
        body = {
            "training_job_id": tr_id,
            "judge": {"base_url": "http://x/v1", "model": "gpt-oss"},
            "rubric": [{"name": "acc", "description": "Is the answer correct?"}],
            "eval_data_run_id": "d" * 32,
        }
        resp = await client.post("/api/v1/jobs/eval/validate", json=body)
        assert resp.status_code == 422
        assert "succeeded" in str(resp.json()).lower()


class TestEvalConfirmCardFacts:
    @pytest.mark.asyncio
    async def test_validate_eval_returns_record_count(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Like training, the eval card shows the dataset's record count, resolved by the
        # backend from the run the job will score.
        import amortized.api.jobs as jobs_mod

        seen: list[str] = []

        async def _count(run_id: str) -> int:
            seen.append(run_id)
            return 150

        monkeypatch.setattr(jobs_mod, "_dataset_record_count", _count)
        run_id = "d" * 32
        body = {
            "model_name_or_path": "Qwen/Qwen3.5-0.8B",
            "judge": {"base_url": "http://x/v1", "model": "gpt-oss"},
            "rubric": [{"name": "acc", "description": "Is the answer correct?"}],
            "eval_data_run_id": run_id,
        }
        resp = await client.post("/api/v1/jobs/eval/validate", json=body)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["data_record_count"] == 150
        assert seen == [run_id]
        assert "data_record_count" not in data["config"]

    @pytest.mark.asyncio
    async def test_validate_eval_record_count_prefers_eval_data_run_over_parent(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # With BOTH a parent and eval_data_run_id set, the eval job scores eval_data_run_id
        # (e.g. a held-out split; the parent stays lineage only), so the card counts it.
        import amortized.api.jobs as jobs_mod
        import amortized.db.connection as _db_conn
        from amortized.db.repository import Repository

        sdg = await _create_sdg(client)
        parent_id = sdg.json()["id"]
        async with _db_conn._pool.acquire() as conn:
            await Repository(conn).update_job(
                parent_id, status="succeeded", mlflow_run_id="parent-run-xyz"
            )

        seen: list[str] = []

        async def _count(run_id: str) -> int:
            seen.append(run_id)
            return 150

        monkeypatch.setattr(jobs_mod, "_dataset_record_count", _count)
        eval_run = "e" * 32
        body = {
            "model_name_or_path": "Qwen/Qwen3.5-0.8B",
            "judge": {"base_url": "http://x/v1", "model": "gpt-oss"},
            "rubric": [{"name": "acc", "description": "Is the answer correct?"}],
            "parent_job_id": parent_id,
            "eval_data_run_id": eval_run,
        }
        resp = await client.post("/api/v1/jobs/eval/validate", json=body)
        assert resp.status_code == 200, resp.text
        assert resp.json()["data_record_count"] == 150
        # eval_data_run_id wins over the parent's run (matches resolve_parent_artifacts).
        assert seen == [eval_run]


class TestListJobs:
    @pytest.mark.asyncio
    async def test_list_empty(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/api/v1/jobs")
        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_list_after_create(self, client: httpx.AsyncClient) -> None:
        await _create_training(client)
        await _create_sdg(client)
        response = await client.get("/api/v1/jobs")
        assert response.status_code == 200
        jobs = response.json()
        assert len(jobs) == 2

    @pytest.mark.asyncio
    async def test_filter_by_type(self, client: httpx.AsyncClient) -> None:
        await _create_training(client)
        await _create_sdg(client)
        response = await client.get("/api/v1/jobs?type=training")
        assert response.status_code == 200
        jobs = response.json()
        assert len(jobs) == 1
        assert jobs[0]["type"] == "training"


class TestGetJob:
    @pytest.mark.asyncio
    async def test_get_existing_job(self, client: httpx.AsyncClient) -> None:
        create_resp = await _create_training(client)
        job_id = create_resp.json()["id"]
        response = await client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200
        assert response.json()["id"] == job_id

    @pytest.mark.asyncio
    async def test_get_nonexistent_job(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/api/v1/jobs/nonexistent-id")
        assert response.status_code == 404


class TestCancelJob:
    @pytest.mark.asyncio
    async def test_cancel_pending_job(self, client: httpx.AsyncClient) -> None:
        create_resp = await _create_training(client)
        job_id = create_resp.json()["id"]
        response = await client.delete(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200
        assert response.json()["status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_cancel_nonexistent_job(self, client: httpx.AsyncClient) -> None:
        response = await client.delete("/api/v1/jobs/nonexistent-id")
        assert response.status_code == 404


class TestErrorFieldSerialization:
    @pytest.mark.asyncio
    async def test_error_is_null_not_string_none(self, client: httpx.AsyncClient) -> None:
        create_resp = await _create_training(client)
        job_id = create_resp.json()["id"]
        response = await client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["error"] is None


class TestHealth:
    @pytest.mark.asyncio
    async def test_health_has_gpu_info(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "gpu" in data
        assert "timestamp" in data


class TestConfig:
    @pytest.mark.asyncio
    async def test_config_endpoint(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/api/v1/config")
        assert response.status_code == 200
        data = response.json()
        assert "default_compute_backend" in data
        assert "compute_namespace" in data
        assert "mlflow_tracking_uri" in data
        assert "mlflow_gateway_uri" in data
        assert "available_backends" in data
        assert "version" in data
        assert data["gpu_budget"] == main._settings.gpu_budget


class TestJobLogs:
    @pytest.mark.asyncio
    async def test_logs_no_handle(self, client: httpx.AsyncClient) -> None:
        create_resp = await _create_training(client)
        job_id = create_resp.json()["id"]
        response = await client.get(f"/api/v1/jobs/{job_id}/logs")
        assert response.status_code == 200
        data = response.json()
        assert data["logs"] == []

    @pytest.mark.asyncio
    async def test_logs_nonexistent_job(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/api/v1/jobs/nonexistent/logs")
        assert response.status_code == 404


class TestEvalEndpointBaseUrl:
    @pytest.mark.asyncio
    async def test_validate_eval_rejects_unknown_base_url(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # "gateway" is neither a URL nor a configured provider: the eval pod called it as
        # a URL and every sample errored. The validate tool now 422s with usable names.
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        body = {
            "eval_data_path": "./e.jsonl",
            "endpoint": {"base_url": "gateway", "model": "gpt-4o-mini"},
            "judge": {"base_url": "gateway", "model": "gpt-4o-mini"},
            "rubric": [{"name": "relevance", "description": "stays on topic"}],
        }
        resp = await client.post("/api/v1/jobs/eval/validate", json=body)
        assert resp.status_code == 422
        detail = str(resp.json())
        assert "endpoint.base_url is neither" in detail
        assert "judge.base_url is neither" in detail
        assert "openai" in detail

    @pytest.mark.asyncio
    async def test_validate_eval_does_not_echo_a_pasted_key(
        self, client: httpx.AsyncClient
    ) -> None:
        # A key pasted into base_url must not come back in the error: it would land in the
        # agent's context and the chat.
        body = {
            "eval_data_path": "./e.jsonl",
            "endpoint": {"base_url": "http://tuned:8000/v1", "model": "m"},
            "judge": {"base_url": "sk-pasted-secret-123", "model": "j"},
            "rubric": [{"name": "relevance", "description": "stays on topic"}],
        }
        resp = await client.post("/api/v1/jobs/eval/validate", json=body)
        assert resp.status_code == 422
        assert "judge.base_url is neither" in resp.text
        assert "sk-pasted-secret-123" not in resp.text

    @pytest.mark.asyncio
    async def test_validate_eval_accepts_provider_name_and_url(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        body = {
            "eval_data_run_id": "e" * 32,
            "endpoint": {"base_url": "openai", "model": "gpt-4o-mini"},
            "judge": {"base_url": "https://llm.example.com/v1", "model": "judge-model"},
            "rubric": [{"name": "relevance", "description": "stays on topic"}],
        }
        resp = await client.post("/api/v1/jobs/eval/validate", json=body)
        assert resp.status_code == 200, resp.json()


class TestClassifierTrainingDataColumns:
    """The flat-column check reads the columns training will use, per task, with
    training-hub's defaults when unset (label_column is not forwarded if omitted)."""

    @staticmethod
    async def _violations(monkeypatch: pytest.MonkeyPatch, row: dict, config: dict) -> list[str]:
        from amortized.api import datasets as datasets_api
        from amortized.api import jobs as jobs_api

        async def _find(_client, _run):
            return ["data.jsonl"]

        class _Client:
            async def get_artifact(self, _run, _path):
                return b""

        monkeypatch.setattr(datasets_api, "_mlflow_client", lambda: _Client())
        monkeypatch.setattr(datasets_api, "_find_dataset_artifacts", _find)
        monkeypatch.setattr(datasets_api, "_parse_records", lambda _p, _b: [row])
        return await jobs_api._training_shape_violations(
            {"data_run_id": "r" * 32, **config}, "", None
        )

    @pytest.mark.asyncio
    async def test_label_column_defaults_to_label(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sdg_row = {"text": "t", "category": "a"}
        errors = await self._violations(monkeypatch, sdg_row, {"algorithm": "classifier"})
        assert errors and "label" in errors[0] and "category" in errors[0]
        assert not await self._violations(
            monkeypatch, sdg_row, {"algorithm": "classifier", "label_column": "category"}
        )

    @pytest.mark.asyncio
    async def test_token_classification_reads_tokens(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = {"algorithm": "classifier_sft", "task": "token_classification"}
        assert not await self._violations(monkeypatch, {"tokens": ["a"], "ner_tags": [0]}, cfg)
        errors = await self._violations(monkeypatch, {"text": "a", "ner_tags": [0]}, cfg)
        assert errors and "tokens" in errors[0]

    @pytest.mark.asyncio
    async def test_multiple_choice_needs_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = {"algorithm": "classifier_sft", "task": "multiple_choice"}
        errors = await self._violations(monkeypatch, {"text": "q", "label": 0}, cfg)
        assert errors and "options" in errors[0]
        assert not await self._violations(
            monkeypatch, {"text": "q", "label": 0, "options": ["a", "b"]}, cfg
        )


class TestGRPOConfirmCardWarnings:
    @pytest.mark.asyncio
    async def test_validate_warns_when_n_train_exceeds_dataset(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import amortized.api.jobs as jobs_mod

        async def _count(_run_id: str) -> int:
            return 300

        monkeypatch.setattr(jobs_mod, "_dataset_record_count", _count)
        body = {
            "algorithm": "lora_grpo",
            "model_name_or_path": "Qwen/Qwen3.5-0.8B",
            "data_run_id": "d" * 32,
            "prompt_batch_size": 60,
        }
        resp = await client.post("/api/v1/jobs/training/validate", json=body)
        assert resp.status_code == 200, resp.text
        assert resp.json()["warnings"] == []

        resp = await client.post("/api/v1/jobs/training/validate", json={**body, "n_train": 500})
        assert resp.status_code == 200, resp.text
        assert resp.json()["warnings"] == [
            "n_train (500) is larger than the dataset (300 rows): training uses all 300 rows."
        ]


VALIDATE_TRAINING = "/api/v1/jobs/training/validate"
CREATE_TRAINING = "/api/v1/jobs/training"
GRPO_BODY = {
    "algorithm": "lora_grpo",
    "model_name_or_path": "Qwen/Qwen3-0.6B",
    "data_run_id": "d" * 32,
}


@pytest.fixture
def serve_rows(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    """Make GRPO_BODY's data run one JSONL file of ``rows`` question/answer rows; the row
    check and the record count then parse it as they would a real MLflow artifact."""
    from amortized.api import datasets as datasets_api

    def serve(rows: int) -> None:
        jsonl = "\n".join(json.dumps({"question": f"q{i}", "answer": "1"}) for i in range(rows))

        class _Client:
            async def get_artifact(self, _run: object, _path: str) -> bytes:
                return jsonl.encode()

        async def _find(_client: object, _run: object) -> list[str]:
            return ["data.jsonl"]

        monkeypatch.setattr(datasets_api, "_mlflow_client", lambda: _Client())
        monkeypatch.setattr(datasets_api, "_find_dataset_artifacts", _find)

    return serve


class TestGRPORowCount:
    """verl runs rows // prompt_batch_size steps per epoch: no full batch fails with
    ZeroDivisionError after GPU allocation, and a remainder is skipped every epoch."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", [VALIDATE_TRAINING, CREATE_TRAINING])
    @pytest.mark.parametrize(
        ("rows", "overrides", "expected"),
        [
            (20, {"prompt_batch_size": 64}, "prompt_batch_size (64)"),
            (20, {}, "prompt_batch_size (100)"),
            (99, {}, "prompt_batch_size (100)"),
            (300, {"prompt_batch_size": 64, "n_train": 50}, "n_train is 50"),
            (20, {"prompt-batch-size": 64}, "prompt_batch_size (64)"),
        ],
    )
    async def test_rejects_less_than_one_batch(
        self,
        client: httpx.AsyncClient,
        serve_rows: Callable[[int], None],
        path: str,
        rows: int,
        overrides: dict[str, object],
        expected: str,
    ) -> None:
        serve_rows(rows)
        resp = await client.post(path, json={**GRPO_BODY, **overrides})
        assert resp.status_code == 422, resp.text
        assert expected in resp.json()["message"]
        assert (await client.get("/api/v1/jobs")).json() == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("rows", "overrides", "warnings"),
        [
            (20, {"prompt_batch_size": 20}, []),
            (100, {}, []),
            # 103 = 2 x 51 + 1: one row left over is below the warning share.
            (103, {"prompt_batch_size": 51}, []),
            (
                103,
                {"prompt_batch_size": 64},
                [
                    "prompt_batch_size (64) does not divide the 103 training rows: each epoch"
                    " runs 1 step and skips 39 rows (37%), a different random set each epoch."
                ],
            ),
        ],
    )
    async def test_validate_accepts_full_batches(
        self,
        client: httpx.AsyncClient,
        serve_rows: Callable[[int], None],
        rows: int,
        overrides: dict[str, object],
        warnings: list[str],
    ) -> None:
        serve_rows(rows)
        resp = await client.post(VALIDATE_TRAINING, json={**GRPO_BODY, **overrides})
        assert resp.status_code == 200, resp.text
        assert resp.json()["warnings"] == warnings

    @pytest.mark.asyncio
    async def test_validate_skips_dataset_warnings_with_data_path(
        self, client: httpx.AsyncClient, serve_rows: Callable[[int], None]
    ) -> None:
        # The worker trains on data_path, not data_run_id, so data_run_id's 103 rows (39
        # skipped at 64) say nothing about the training data.
        serve_rows(103)
        body = {**GRPO_BODY, "prompt_batch_size": 64, "n_train": 500, "data_path": "/d.jsonl"}
        resp = await client.post(VALIDATE_TRAINING, json=body)
        assert resp.status_code == 200, resp.text
        assert resp.json()["warnings"] == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("data_path", ["", "/d.jsonl"])
    async def test_retry_card_shows_the_dataset_warnings_a_new_card_shows(
        self, client: httpx.AsyncClient, serve_rows: Callable[[int], None], data_path: str
    ) -> None:
        # n_train 500 > 103 rows, and 39 of them skipped each epoch at 64: an unchanged retry
        # warns as the original job's card did, and likewise not with a data_path.
        serve_rows(103)
        body: dict[str, object] = {**GRPO_BODY, "prompt_batch_size": 64, "n_train": 500}
        if data_path:
            body["data_path"] = data_path
        fresh = await client.post(VALIDATE_TRAINING, json=body)
        assert fresh.status_code == 200, fresh.text
        created = await client.post(CREATE_TRAINING, json=body)
        assert created.status_code == 201, created.text
        job_id = created.json()["id"]
        import amortized.db.connection as _db_conn

        async with _db_conn._pool.acquire() as conn:
            await conn.execute("UPDATE jobs SET status = 'failed' WHERE id = $1", job_id)
        card = await client.post(f"/api/v1/jobs/{job_id}/retry/validate")
        assert card.status_code == 200, card.text
        assert card.json()["warnings"] == fresh.json()["warnings"]
        assert len(card.json()["warnings"]) == (0 if data_path else 2)


TOOL_CALL_ROW = {
    "question": "Book a table for two",
    "tools": [{"type": "function", "function": {"name": "book_table", "parameters": {}}}],
    "target_tool_name": "book_table",
    "target_arguments": {"party_size": 2},
}
TOOL_CALL_BODY = {
    "algorithm": "lora_grpo",
    "model_name_or_path": "Qwen/Qwen3-0.6B",
    "reward_type": "tool_call",
}
SDG_RUN = "s" * 32
UPLOAD_RUN = "u" * 32
SPLIT_RUN = "p" * 32


@pytest.fixture
def mlflow_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """MLflow runs for the tool_call source check: an SDG output, an upload, and a split of the
    SDG output. Every run holds 100 single-turn tool-call rows."""
    from amortized.api import datasets as datasets_api

    tags = {
        SDG_RUN: {"job_type": "sdg"},
        UPLOAD_RUN: {"job_type": "upload", "source": "upload"},
        SPLIT_RUN: {"job_type": "upload", "source": "split", "source_run_id": SDG_RUN},
    }
    jsonl = "\n".join(json.dumps(TOOL_CALL_ROW) for _ in range(100))

    class _Client:
        async def get_run(self, run_id: str) -> dict[str, object]:
            run_tags = [{"key": k, "value": v} for k, v in tags.get(run_id, {}).items()]
            return {"info": {"run_id": run_id}, "data": {"tags": run_tags}}

        async def get_artifact(self, _run: object, _path: str) -> bytes:
            return jsonl.encode()

    async def _find(_client: object, _run: object) -> list[str]:
        return ["data.jsonl"]

    monkeypatch.setattr(datasets_api, "_mlflow_client", lambda: _Client())
    monkeypatch.setattr(datasets_api, "_find_dataset_artifacts", _find)


async def _succeeded_sdg(client: httpx.AsyncClient, mlflow_run_id: str) -> str:
    import amortized.db.connection as _db_conn
    from amortized.db.repository import Repository

    sdg_id = str((await _create_sdg(client)).json()["id"])
    async with _db_conn._pool.acquire() as conn:
        await Repository(conn).update_job(sdg_id, status="succeeded", mlflow_run_id=mlflow_run_id)
    return sdg_id


# TODO(tool-call-sdg): remove with the SDG-source check once SDG can generate tool-call data.
@pytest.mark.usefixtures("mlflow_runs")
class TestGRPOToolCallSource:
    """No SDG skill generates tool-call data yet, so tool_call training data must be uploaded."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", [VALIDATE_TRAINING, CREATE_TRAINING])
    @pytest.mark.parametrize("source", ["parent_job_id", "data_run_id", "split"])
    async def test_rejects_sdg_generated_data(
        self, client: httpx.AsyncClient, path: str, source: str
    ) -> None:
        sdg_id = await _succeeded_sdg(client, SDG_RUN)
        data = {
            "parent_job_id": {"parent_job_id": sdg_id},
            "data_run_id": {"data_run_id": SDG_RUN},
            "split": {"data_run_id": SPLIT_RUN},
        }[source]
        resp = await client.post(path, json={**TOOL_CALL_BODY, **data})
        assert resp.status_code == 422, resp.text
        assert "SDG cannot generate tool-call data yet" in resp.json()["message"]
        jobs = (await client.get("/api/v1/jobs")).json()
        assert [j["type"] for j in jobs] == ["sdg"]

    @pytest.mark.asyncio
    async def test_data_path_is_not_checked(self, client: httpx.AsyncClient) -> None:
        # The worker trains on data_path and ignores data_run_id, so an SDG data_run_id
        # alongside it is not what the job trains on.
        body = {**TOOL_CALL_BODY, "data_run_id": SDG_RUN, "data_path": "/tool_calls.jsonl"}
        await _succeeded_sdg(client, SDG_RUN)
        resp = await client.post(VALIDATE_TRAINING, json=body)
        assert "SDG cannot generate tool-call data yet" not in resp.text

    @pytest.mark.asyncio
    async def test_accepts_uploaded_data(self, client: httpx.AsyncClient) -> None:
        resp = await client.post(
            VALIDATE_TRAINING, json={**TOOL_CALL_BODY, "data_run_id": UPLOAD_RUN}
        )
        assert resp.status_code == 200, resp.text

    @pytest.mark.asyncio
    async def test_math_reward_may_use_sdg_data(self, client: httpx.AsyncClient) -> None:
        sdg_id = await _succeeded_sdg(client, SDG_RUN)
        body = {**TOOL_CALL_BODY, "reward_type": "math", "parent_job_id": sdg_id}
        resp = await client.post(VALIDATE_TRAINING, json=body)
        assert "SDG cannot generate tool-call data yet" not in resp.text
