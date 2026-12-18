"""Async MLflow REST API client — shared primitives for experiment/run/artifact lifecycle."""

from __future__ import annotations

import logging
from collections import deque
from datetime import UTC, datetime
from typing import Any

import httpx

from amortized import config as config_mod

logger = logging.getLogger("amortized.core.mlflow_client")

# RHOAI enterprise MLflow (kubernetes-auth) authorizes via SelfSubjectAccessReview
# on a bearer token and scopes requests to a workspace via this header.
_WORKSPACE_HEADER = "X-MLFLOW-WORKSPACE"
_K8S_NAMESPACE_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"


def _read_file(path: str) -> str | None:
    try:
        with open(path) as fh:
            return fh.read().strip() or None
    except OSError:
        return None


class _MLflowAuth:
    """Per-request auth headers + TLS verification resolved from settings.

    Mirrors the RHOAI MLflow ``kubernetes-namespaced`` client: a K8s bearer
    token plus an ``X-MLFLOW-WORKSPACE`` header. The token is re-read on every
    request so rotation of a projected service-account token is picked up.
    Empty ``mlflow_tracking_token_file`` disables auth (self-hosted MLflow).
    """

    def __init__(self, token_file: str, workspace: str, verify: bool | str) -> None:
        self._token_file = token_file
        self._workspace = workspace
        self.verify = verify

    @classmethod
    def from_settings(cls) -> _MLflowAuth:
        settings = config_mod.settings
        if settings.mlflow_tracking_insecure_tls:
            verify: bool | str = False
        elif settings.mlflow_ca_bundle:
            verify = settings.mlflow_ca_bundle
        else:
            verify = True
        workspace = settings.mlflow_workspace
        if settings.mlflow_tracking_token_file and not workspace:
            workspace = _read_file(_K8S_NAMESPACE_PATH) or ""
        return cls(settings.mlflow_tracking_token_file, workspace, verify)

    def headers(self) -> dict[str, str]:
        if not self._token_file:
            return {}
        token = _read_file(self._token_file)
        if not token:
            raise RuntimeError(
                f"MLflow bearer auth is configured but token file {self._token_file!r} "
                "is empty or unreadable"
            )
        headers = {"Authorization": f"Bearer {token}"}
        if self._workspace:
            headers[_WORKSPACE_HEADER] = self._workspace
        return headers


def gateway_mlflow_client() -> MLflowClient | None:
    """Client for the MLflow that hosts the AI gateway in ``gateway_url``.

    Jobs reach gateway models through ``gateway_url``, so list them from that same
    MLflow; a list read anywhere else can name endpoints the jobs' gateway lacks.
    It can differ from the tracking MLflow (e.g. a shared gateway next to a
    private, workspaced tracking server); then it gets no token or workspace.
    Without a recognizable ``gateway_url``, this is the tracking MLflow, as before.
    """
    settings = config_mod.settings
    tracking = settings.mlflow_tracking_uri.rstrip("/")
    gateway_url = settings.gateway_url
    if "/gateway/" in gateway_url:
        base = gateway_url.split("/gateway/", 1)[0].rstrip("/")
        if base and base != tracking:
            return MLflowClient(base, auth=False)
    return MLflowClient(tracking) if tracking else None


class MLflowClient:
    """Thin async wrapper around the MLflow REST API."""

    def __init__(self, tracking_uri: str, timeout: float = 30.0, *, auth: bool = True) -> None:
        self._base = tracking_uri.rstrip("/")
        self._timeout = timeout
        self._artifact_prefix_cache: dict[str, str] = {}
        # auth=False is for an MLflow other than the tracking one: the token and
        # workspace in settings belong to the tracking MLflow only.
        self._auth = _MLflowAuth.from_settings() if auth else _MLflowAuth("", "", True)

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=self._timeout, verify=self._auth.verify, headers=self._auth.headers()
        )

    def _url(self, path: str) -> str:
        return f"{self._base}{path}"

    async def list_experiment_ids(self, page_size: int = 1000) -> list[str]:
        """Return all experiment IDs, paginating through the full list."""
        ids: list[str] = []
        page_token: str | None = None
        async with self._client() as client:
            while True:
                body: dict[str, Any] = {"max_results": page_size}
                if page_token:
                    body["page_token"] = page_token
                resp = await client.post(
                    self._url("/api/2.0/mlflow/experiments/search"),
                    json=body,
                )
                resp.raise_for_status()
                data = resp.json()
                ids.extend(e["experiment_id"] for e in data.get("experiments", []))
                page_token = data.get("next_page_token")
                if not page_token:
                    break
        return ids

    async def get_experiment(self, name: str) -> str | None:
        """Get an experiment ID by name. Returns None if it doesn't exist."""
        async with self._client() as client:
            resp = await client.get(
                self._url("/api/2.0/mlflow/experiments/get-by-name"),
                params={"experiment_name": name},
            )
            if resp.status_code == 404 or "RESOURCE_DOES_NOT_EXIST" in resp.text:
                return None
            resp.raise_for_status()
            exp = resp.json()["experiment"]
            if exp.get("lifecycle_stage") == "deleted":
                return None
            experiment_id: str = exp["experiment_id"]
            return experiment_id

    async def ensure_experiment(self, name: str) -> str:
        """Get or create an experiment by name. Returns the experiment ID."""
        async with self._client() as client:
            resp = await client.get(
                self._url("/api/2.0/mlflow/experiments/get-by-name"),
                params={"experiment_name": name},
            )
            if resp.status_code == 404 or "RESOURCE_DOES_NOT_EXIST" in resp.text:
                create_resp = await client.post(
                    self._url("/api/2.0/mlflow/experiments/create"),
                    json={"name": name},
                )
                if create_resp.status_code == 409:
                    refetch = await client.get(
                        self._url("/api/2.0/mlflow/experiments/get-by-name"),
                        params={"experiment_name": name},
                    )
                    refetch.raise_for_status()
                    experiment_id: str = refetch.json()["experiment"]["experiment_id"]
                    return experiment_id
                create_resp.raise_for_status()
                experiment_id = str(create_resp.json()["experiment_id"])
                return experiment_id

            resp.raise_for_status()
            exp = resp.json()["experiment"]
            experiment_id = str(exp["experiment_id"])
            if exp.get("lifecycle_stage") == "deleted":
                restore_resp = await client.post(
                    self._url("/api/2.0/mlflow/experiments/restore"),
                    json={"experiment_id": experiment_id},
                )
                restore_resp.raise_for_status()
                logger.info("Restored deleted experiment %s", name)
            return experiment_id

    async def _resolve_artifact_prefix(self, run_id: str) -> str:
        """Resolve the artifact path prefix for the mlflow-artifacts proxy.

        The proxy serves from the artifact root (--default-artifact-root).
        Each run's artifact_uri includes experiment_id/run_id/artifacts under
        that root.  We strip the root to get the relative prefix the proxy needs.
        """
        if run_id in self._artifact_prefix_cache:
            return self._artifact_prefix_cache[run_id]
        try:
            run = await self.get_run(run_id)
        except httpx.HTTPStatusError:
            logger.error("Failed to resolve artifact prefix for run %s", run_id)
            raise
        artifact_uri = run["info"]["artifact_uri"]
        prefix = self._extract_artifact_prefix(run_id, artifact_uri)
        self._artifact_prefix_cache[run_id] = prefix
        return prefix

    @staticmethod
    def _extract_artifact_prefix(run_id: str, artifact_uri: str) -> str:
        suffix = f"/{run_id}/artifacts"
        if not artifact_uri.endswith(suffix):
            raise ValueError(
                f"Cannot extract artifact prefix: artifact_uri '{artifact_uri}' "
                f"does not end with expected suffix '{suffix}'"
            )
        experiment_location = artifact_uri[: -len(suffix)]
        artifact_root = experiment_location.rsplit("/", 1)[0] + "/"
        return artifact_uri[len(artifact_root) :]

    async def create_run(
        self,
        experiment_id: str,
        tags: dict[str, str] | None = None,
        name: str = "",
    ) -> str:
        """Create a run in an experiment. Returns the run ID."""
        now_ms = int(datetime.now(UTC).timestamp() * 1000)
        tag_list = [{"key": k, "value": v} for k, v in (tags or {}).items()]
        body: dict[str, Any] = {
            "experiment_id": experiment_id,
            "start_time": now_ms,
            "tags": tag_list,
        }
        if name:
            body["run_name"] = name
        async with self._client() as client:
            resp = await client.post(
                self._url("/api/2.0/mlflow/runs/create"),
                json=body,
            )
            resp.raise_for_status()
            run_info = resp.json()["run"]["info"]
            run_id: str = run_info["run_id"]
            artifact_uri = run_info.get("artifact_uri", "")
            if artifact_uri:
                self._artifact_prefix_cache[run_id] = self._extract_artifact_prefix(
                    run_id, artifact_uri
                )
            return run_id

    async def upload_artifact(
        self,
        run_id: str,
        path: str,
        content: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        """Upload an artifact to a run."""
        prefix = await self._resolve_artifact_prefix(run_id)
        full_path = f"{prefix}/{path}"
        async with self._client() as client:
            resp = await client.put(
                self._url(f"/api/2.0/mlflow-artifacts/artifacts/{full_path}"),
                content=content,
                headers={"Content-Type": content_type},
            )
            resp.raise_for_status()

    async def read_artifact_tail(
        self, run_id: str, path: str, max_lines: int
    ) -> list[str] | None:
        """Return the last ``max_lines`` lines of a text artifact via the
        mlflow-artifacts proxy. Streams the response through a bounded deque so a
        large artifact never fully buffers in the API worker (peak memory is
        O(max_lines), independent of artifact size). Returns None if absent (404)."""
        prefix = await self._resolve_artifact_prefix(run_id)
        full_path = f"{prefix}/{path}"
        tail: deque[str] = deque(maxlen=max(1, max_lines))
        async with self._client() as client, client.stream(
            "GET", self._url(f"/api/2.0/mlflow-artifacts/artifacts/{full_path}")
        ) as resp:
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                tail.append(line)
        return list(tail)

    async def finish_run(self, run_id: str, status: str = "FINISHED") -> None:
        """Mark a run as finished or failed."""
        now_ms = int(datetime.now(UTC).timestamp() * 1000)
        payload: dict[str, Any] = {"run_id": run_id, "status": status}
        if status == "FINISHED":
            payload["end_time"] = now_ms
        async with self._client() as client:
            resp = await client.post(
                self._url("/api/2.0/mlflow/runs/update"),
                json=payload,
            )
            resp.raise_for_status()

    async def fail_run_quiet(self, run_id: str) -> None:
        """Best-effort mark a run as FAILED. Swallows all errors."""
        try:
            await self.finish_run(run_id, status="FAILED")
        except Exception:
            logger.warning("Could not mark MLflow run %s as FAILED", run_id)

    async def get_run(self, run_id: str) -> dict[str, Any]:
        """Fetch a run by ID. Returns the full run dict."""
        async with self._client() as client:
            resp = await client.get(
                self._url("/api/2.0/mlflow/runs/get"),
                params={"run_id": run_id},
            )
            resp.raise_for_status()
            run: dict[str, Any] = resp.json()["run"]
            return run

    async def search_runs(
        self,
        experiment_ids: list[str],
        filter_string: str = "",
        order_by: list[str] | None = None,
        max_results: int = 100,
    ) -> list[dict[str, Any]]:
        """Search runs across experiments."""
        async with self._client() as client:
            payload: dict[str, Any] = {
                "experiment_ids": experiment_ids,
                "max_results": max_results,
            }
            if filter_string:
                payload["filter"] = filter_string
            if order_by:
                payload["order_by"] = order_by
            resp = await client.post(
                self._url("/api/2.0/mlflow/runs/search"),
                json=payload,
            )
            resp.raise_for_status()
            runs: list[dict[str, Any]] = resp.json().get("runs", [])
            return runs

    async def delete_run(self, run_id: str) -> None:
        """Delete a run. Silently ignores 404."""
        async with self._client() as client:
            resp = await client.post(
                self._url("/api/2.0/mlflow/runs/delete"),
                json={"run_id": run_id},
            )
            if resp.status_code != 404:
                resp.raise_for_status()

    async def restore_run(self, run_id: str) -> None:
        """Restore a soft-deleted run. Silently ignores 404 (permanently
        deleted or already active)."""
        async with self._client() as client:
            resp = await client.post(
                self._url("/api/2.0/mlflow/runs/restore"),
                json={"run_id": run_id},
            )
            if resp.status_code != 404:
                resp.raise_for_status()

    async def set_tag(self, run_id: str, key: str, value: str) -> None:
        """Set a tag on a run."""
        async with self._client() as client:
            resp = await client.post(
                self._url("/api/2.0/mlflow/runs/set-tag"),
                json={"run_id": run_id, "key": key, "value": value},
            )
            resp.raise_for_status()

    async def list_artifacts(self, run_id: str, path: str = "") -> list[dict[str, Any]]:
        """List artifacts under *path* for a run. Returns empty list on 404."""
        async with self._client() as client:
            params: dict[str, str] = {"run_id": run_id}
            if path:
                params["path"] = path
            resp = await client.get(
                self._url("/api/2.0/mlflow/artifacts/list"),
                params=params,
            )
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            return resp.json().get("files", [])  # type: ignore[no-any-return]

    async def artifact_exists(self, run_id: str, path: str) -> bool:
        """Check if an artifact exists without downloading it."""
        try:
            prefix = await self._resolve_artifact_prefix(run_id)
            full_path = f"{prefix}/{path}"
            async with self._client() as client:
                resp = await client.head(
                    self._url(f"/api/2.0/mlflow-artifacts/artifacts/{full_path}"),
                )
                return resp.status_code == 200
        except Exception:
            return False

    async def get_artifact(self, run_id: str, path: str) -> bytes:
        """Download an artifact's raw bytes."""
        prefix = await self._resolve_artifact_prefix(run_id)
        full_path = f"{prefix}/{path}"
        async with self._client() as client:
            resp = await client.get(
                self._url(f"/api/2.0/mlflow-artifacts/artifacts/{full_path}"),
            )
            resp.raise_for_status()
            return resp.content

    async def get_artifact_text(self, run_id: str, path: str) -> str | None:
        """Download an artifact as text. Returns None if artifact doesn't exist."""
        try:
            data = await self.get_artifact(run_id, path)
            return data.decode("utf-8")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            logger.warning(
                "MLflow artifact fetch failed for run %s path %s: %d",
                run_id,
                path,
                exc.response.status_code,
            )
            raise
        except Exception:
            logger.warning("Failed to fetch artifact %s from run %s", path, run_id, exc_info=True)
            raise

    async def register_model(
        self,
        name: str,
        run_id: str,
        description: str = "",
    ) -> bool:
        """Register a model version from a run. Returns True on success."""
        async with self._client() as client:
            resp = await client.post(
                self._url("/api/2.0/mlflow/registered-models/create"),
                json={"name": name},
            )
            if resp.status_code == 409:
                logger.info("Model %s already registered", name)
            elif resp.is_error:
                logger.warning("Failed to create registered model: %s", resp.text)
                return False

            source = f"runs:/{run_id}/model"
            version_resp = await client.post(
                self._url("/api/2.0/mlflow/model-versions/create"),
                json={
                    "name": name,
                    "source": source,
                    "run_id": run_id,
                    "description": description,
                },
            )
            version_resp.raise_for_status()
            logger.info("Registered model version %s from run %s", name, run_id)
        return True

    async def set_registered_model_tag(self, name: str, key: str, value: str) -> None:
        async with self._client() as client:
            resp = await client.post(
                self._url("/api/2.0/mlflow/registered-models/set-tag"),
                json={"name": name, "key": key, "value": value},
            )
            resp.raise_for_status()

    async def list_gateway_endpoints(self) -> list[dict[str, Any]]:
        """Fetch raw MLflow AI Gateway endpoint dicts."""
        async with self._client() as client:
            resp = await client.get(
                self._url("/api/3.0/mlflow/gateway/endpoints/list"),
            )
            resp.raise_for_status()
            endpoints: list[dict[str, Any]] = resp.json().get("endpoints", [])
            return endpoints

    async def list_gateway_models(self) -> list[dict[str, str]]:
        """Parse gateway endpoints into model records.

        Returns a list of dicts with keys: name, provider, model_name.
        """
        endpoints = await self.list_gateway_endpoints()
        models: list[dict[str, str]] = []
        for ep in endpoints:
            model_name = ""
            for mapping in ep.get("model_mappings", []):
                model_def = mapping.get("model_definition", {})
                if model_def:
                    model_name = model_def.get("model_name", "")
                    break
            models.append(
                {
                    "name": ep.get("name", ""),
                    # A model discovered via the gateway is served THROUGH the
                    # gateway, so the provider a job uses to reach it is the
                    # data-designer's builtin "gateway" provider — not the
                    # endpoint's underlying type (e.g. "openai"). The underlying
                    # provider/model stays in model_name ("openai/gpt-oss-120b").
                    # This keeps the SDG skill's <from-list_models> resolvable on
                    # gateway-only clusters; direct-key environments have no
                    # gateway endpoints and fall back to enabled_models() with
                    # the real provider.
                    "provider": "gateway",
                    "model_name": model_name,
                }
            )
        return models
