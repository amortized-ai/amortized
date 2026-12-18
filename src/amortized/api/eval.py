"""Eval endpoint suggestions — gateway models and model-name defaults."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Query

import amortized.config as config_mod
from amortized.core.mlflow_client import MLflowClient, gateway_mlflow_client

logger = logging.getLogger("amortized.api.eval")

router = APIRouter(prefix="/api/v1/eval", tags=["eval"])


@router.get(
    "/endpoint-suggestions",
    operation_id="get_eval_endpoint_suggestions",
    summary=(
        "Suggest eval endpoints: model-name defaults for a training job"
        " (base from its config, tuned from its registered model) and any"
        " pre-registered serving endpoints (known_endpoints; empty when none"
        " are configured; use an entry's base_url and model as-is). A model from"
        " list_models is evaluated with"
        " endpoint.base_url set to its provider name. Eval jobs with a"
        " training_job_id or model_name_or_path serve the model themselves."
    ),
)
async def get_eval_endpoint_suggestions(
    training_job_id: str = Query(
        "", description="Training job ID to derive base/tuned model names from (optional)"
    ),
) -> dict[str, Any]:

    suggestions: dict[str, Any] = {
        "training_job_id": training_job_id,
        "model": "",
        "known_endpoints": [],
    }

    # --- Known serving endpoints: models behind the MLflow AI Gateway ---
    tracking_uri = config_mod.settings.mlflow_tracking_uri
    gateway_url = config_mod.settings.gateway_url
    gateway_client = gateway_mlflow_client() if gateway_url else None
    if gateway_client is not None:
        try:
            gateway_models = await gateway_client.list_gateway_models()
            suggestions["known_endpoints"] = [
                {
                    "name": m.get("name", ""),
                    # The value an eval endpoint's `model` must be: the gateway routes by
                    # endpoint name, so the underlying model_name 404s there.
                    "model": m.get("name", ""),
                    "provider": m.get("provider", ""),
                    # Gateway requests use the endpoint name; retain the
                    # underlying provider model as display metadata.
                    "model_name": m.get("name", ""),
                    "provider_model_name": m.get("model_name", ""),
                    "base_url": gateway_url,
                    "note": "MLflow AI Gateway",
                }
                for m in gateway_models
            ]
        except Exception:
            logger.warning("Failed to list gateway models for eval suggestions", exc_info=True)

    # --- Model-name defaults from the training job ---
    if not training_job_id:
        return suggestions

    from amortized.db.connection import get_pool
    from amortized.db.repository import Repository

    async with get_pool().acquire() as conn:
        repo = Repository(conn)
        training = await repo.get_job(training_job_id)

    if training is None:
        suggestions["message"] = f"Training job {training_job_id} not found"
        return suggestions

    config = training.get("config", {})
    if isinstance(config, str):
        import json

        try:
            config = json.loads(config)
        except ValueError:
            config = {}

    base_model = str(config.get("model_name_or_path") or config.get("model_id") or "")

    tuned_model = ""
    mlflow_run_id = training.get("mlflow_run_id", "")
    if tracking_uri and mlflow_run_id:
        try:
            client = MLflowClient(tracking_uri)
            run = await client.get_run(mlflow_run_id)
            tags = {t["key"]: t["value"] for t in run["data"].get("tags", [])}
            tuned_model = tags.get("model_display_name", "")
        except Exception:
            logger.warning(
                "Failed to read model_display_name tag for job %s", training_job_id, exc_info=True
            )
    if not tuned_model:
        # Fallback: the registration name pattern from jobs/training.py on_success
        algorithm = str(config.get("algorithm", "sft"))
        short = base_model.split("/")[-1] if base_model else "model"
        tuned_model = f"{short}-{algorithm}-{training_job_id[:8]}"
    suggestions["model"] = tuned_model

    return suggestions
