"""training-hub params that import a dotted module path must not be accepted from a job (#601)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from amortized.api import jobs as jobs_api
from amortized.models import TrainingJobRequest

# gepa is rejected at the API (_UNSUPPORTED_ALGORITHMS), so its callable params are not checked.
_EXCLUDED_ALGORITHMS = jobs_api._UNSUPPORTED_ALGORITHMS
# Keys the CLI passes through as plain strings, so they are not marked "callable" in its param
# defs: classifier_sft imports these itself (algorithms/classifier_sft.py `_resolve_dotted`), and
# instructlab-training runs sft's chat_tmpl_path as a module (utils.py retrieve_chat_template).
_NON_CLI_CODE_KEYS = {"model_class", "loss_fn", "chat_tmpl_path"}


async def _errors(config: dict[str, Any]) -> list[str]:
    return await jobs_api._validate_training_data(config, "", None)  # type: ignore[arg-type]


def _rejected(errors: list[str], key: str) -> bool:
    return any(key in e and "arbitrary code" in e for e in errors)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("algorithm", "key"),
    [
        ("embedding_sft", "loss_fn"),
        ("classifier_sft", "model_class"),
        ("classifier_sft", "loss_fn"),
        ("lora_grpo", "reward_fn"),
        ("sft", "chat_tmpl_path"),
        # Rejected regardless of algorithm: every extra key reaches the training-hub YAML.
        ("lora_sft", "model_class"),
        ("sft", "loss_fn"),
    ],
)
async def test_callable_key_rejected(algorithm: str, key: str) -> None:
    config = {"algorithm": algorithm, "model_name_or_path": "m", key: "os.system"}
    assert _rejected(await _errors(config), key)


@pytest.mark.asyncio
@pytest.mark.parametrize("algorithm", ["gepa", "GEPA", " gepa "])
async def test_gepa_rejected(algorithm: str) -> None:
    # `thub gepa` imports evaluator, adapter and more as dotted paths; amortized doesn't support it.
    config = {"algorithm": algorithm, "model_name_or_path": "m", "evaluator": "os.system"}
    errors = await _errors(config)
    assert any("is not supported" in e for e in errors)


@pytest.mark.asyncio
async def test_supported_algorithm_not_rejected_as_unsupported() -> None:
    errors = await _errors({"algorithm": "sft", "model_name_or_path": "m"})
    assert not any("is not supported" in e for e in errors)


@pytest.mark.asyncio
async def test_hyphenated_spelling_rejected() -> None:
    payload = {"algorithm": "classifier_sft", "model_name_or_path": "m", "model-class": "os.system"}
    config = TrainingJobRequest(config_json=json.dumps(payload)).model_dump()
    assert config["model_class"] == "os.system"
    assert _rejected(await _errors(config), "model_class")
    assert _rejected(await _errors(payload), "model-class")


def _load_training_hub_cli() -> ModuleType:
    """training_hub/cli.py imports only the stdlib, but the package __init__ pulls in the
    training stack, so load the file on its own: works wherever training-hub is installed."""
    spec = importlib.util.find_spec("training_hub")
    if spec is None or not spec.submodule_search_locations:
        if os.environ.get("CI"):
            pytest.fail("training-hub is not installed; CI installs it for this test (ci.yml)")
        pytest.skip("training-hub is not installed")
    cli_path = Path(next(iter(spec.submodule_search_locations))) / "cli.py"
    cli_spec = importlib.util.spec_from_file_location("_training_hub_cli", cli_path)
    assert cli_spec is not None and cli_spec.loader is not None
    cli = importlib.util.module_from_spec(cli_spec)
    cli_spec.loader.exec_module(cli)
    return cli


def test_thub_callable_keys_cover_training_hub() -> None:
    """A training-hub upgrade that adds a dotted-path param must fail here, not open a hole."""
    cli = _load_training_hub_cli()
    if not cli._ALGO_PARAM_DEFS:
        cli._define_params()
    callable_keys = {
        flag.removeprefix("--").replace("-", "_")
        for algo, params in cli._ALGO_PARAM_DEFS.items()
        if algo not in _EXCLUDED_ALGORITHMS
        for flag, spec in params.items()
        if spec.get("callable")
    }
    assert callable_keys, "training-hub CLI param defs changed shape; update this test"
    missing = (callable_keys | _NON_CLI_CODE_KEYS) - jobs_api._THUB_CALLABLE_KEYS
    assert not missing, f"add to _THUB_CALLABLE_KEYS: {sorted(missing)}"
