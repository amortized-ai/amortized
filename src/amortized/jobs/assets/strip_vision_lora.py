"""Drop LoRA tensors a text-only load of the base model can't apply, before export.

verl applies LoRA to every linear layer (``all-linear``) of the model as it loads it, and
training-hub gives no way to exclude modules. A multimodal checkpoint used as a text model
(e.g. Qwen3.5, which verl loads as ``Qwen3_5ForConditionalGeneration``) therefore also gets
adapters on its vision tower (``model.visual.blocks.*``). Text-only GRPO never trains them
(their lora_B stays at its zero init), yet they end up in the exported adapter, and
merge_lora.py, which loads the base with AutoModelForCausalLM (no ``model.visual``), rejects
the whole adapter.

Rather than guessing vision modules by name, the base model is built the way merge_lora.py
loads it (AutoModelForCausalLM, on the meta device, so no weights are read) and every adapter
tensor is matched against its module names, with the same composite ``language_model``
fallback merge_lora.py uses. Tensors whose module doesn't exist there are dropped and
``target_modules`` is narrowed to the module names still in use. If a dropped module's lora_B
is non-zero it was really trained, so the export fails instead of silently changing the model.
An adapter whose tensors all match (any plain text model) is left untouched.

The adapter file is rewritten at the byte level (safetensors is an 8-byte little-endian header
length, a JSON header and the raw tensor bytes), so the kept tensors stay bit-identical and the
rewrite itself needs no tensor library.

Usage: python3 strip_vision_lora.py <adapter_dir> [--trust-remote-code] [--revision REV]

--trust-remote-code and --revision are passed to the base model's config load, as in
merge_lora.py; set them only when the training job explicitly allowed them.
"""

from __future__ import annotations

import argparse
import json
import os
import struct

_LORA_SUFFIXES = (".lora_A.weight", ".lora_B.weight")


def text_model_module_names(
    base_id: str, trust_remote_code: bool = False, revision: str | None = None
) -> set[str]:
    """Module names of ``base_id`` as merge_lora.py loads it (AutoModelForCausalLM)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(
        base_id, trust_remote_code=trust_remote_code, revision=revision
    )
    # from_config doesn't carry the config's revision to the auto_map model-code download, and a
    # built-in model's constructor rejects code_revision, so pin it only for remote model code.
    remote = "AutoModelForCausalLM" in (getattr(config, "auto_map", None) or {})
    code_pin = {"code_revision": revision} if trust_remote_code and revision and remote else {}
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=trust_remote_code, **code_pin
        )
    return {name for name, _ in model.named_modules()}


def _module_path(key: str) -> tuple[str, str]:
    for suffix in _LORA_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)].removeprefix("base_model.model."), suffix
    raise SystemExit(f"strip_vision_lora: unexpected adapter tensor (not lora_A/lora_B): {key}")


def _applies(target: str, module_names: set[str]) -> bool:
    # Same matching as merge_lora._patched_adapter: as-is, else without the composite
    # language_model segment that Qwen3.5-style checkpoints carry.
    return target in module_names or target.replace("model.language_model.", "model.") in (
        module_names
    )


def _read_safetensors(path: str) -> tuple[dict, bytes]:
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
        data = f.read()
    return header, data


def _write_safetensors(path: str, header: dict, data: bytes) -> None:
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)  # keep tensor data 8-byte aligned, as safetensors does
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.write(data)
    os.replace(tmp, path)


def strip(adapter_dir: str, module_names: set[str]) -> int:
    """Remove tensors whose module isn't in ``module_names``; return how many were removed."""
    weights = os.path.join(adapter_dir, "adapter_model.safetensors")
    header, data = _read_safetensors(weights)
    metadata = header.pop("__metadata__", None)

    unknown = {k for k in header if not _applies(_module_path(k)[0], module_names)}
    if not unknown:
        print(f"strip_vision_lora: every LoRA tensor applies to the text model ({adapter_dir})")
        return 0

    def tensor_bytes(key: str) -> bytes:
        start, end = header[key]["data_offsets"]
        return data[start:end]

    trained = sorted(k for k in unknown if k.endswith(".lora_B.weight") and any(tensor_bytes(k)))
    if trained:
        raise SystemExit(
            f"strip_vision_lora: {len(trained)} trained lora_B tensors target modules the text"
            f" model doesn't have (e.g. {trained[0]}); refusing to drop them"
        )

    kept: dict = {}
    chunks: list[bytes] = []
    offset = 0
    for key, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        if key in unknown:
            continue
        chunk = tensor_bytes(key)
        kept[key] = {**info, "data_offsets": [offset, offset + len(chunk)]}
        chunks.append(chunk)
        offset += len(chunk)
    n_kept = len(kept)
    if metadata is not None:
        kept["__metadata__"] = metadata
    _write_safetensors(weights, kept, b"".join(chunks))

    # PEFT matches a target_modules list by module-name suffix; keep only the names the
    # remaining tensors use so the config doesn't advertise dropped modules (proj, qkv).
    config_path = os.path.join(adapter_dir, "adapter_config.json")
    with open(config_path) as f:
        config = json.load(f)
    if isinstance(config.get("target_modules"), list):
        leaves = {_module_path(k)[0].rsplit(".", 1)[-1] for k in kept if k != "__metadata__"}
        config["target_modules"] = sorted(leaves)
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

    examples = ", ".join(sorted({".".join(_module_path(k)[0].split(".")[:2]) for k in unknown}))
    print(
        f"strip_vision_lora: removed {len(unknown)} untrained LoRA tensors on modules the text"
        f" model doesn't have (under: {examples}), kept {n_kept} in {adapter_dir}"
    )
    return len(unknown)


def main(adapter_dir: str, trust_remote_code: bool = False, revision: str | None = None) -> int:
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        base_id = str(json.load(f).get("base_model_name_or_path") or "").strip()
    if not base_id:
        raise SystemExit(f"strip_vision_lora: no base_model_name_or_path in {adapter_dir}")
    names = text_model_module_names(base_id, trust_remote_code=trust_remote_code, revision=revision)
    return strip(adapter_dir, names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drop LoRA tensors the text model can't apply.")
    parser.add_argument("adapter_dir")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()
    main(args.adapter_dir, args.trust_remote_code, args.revision)
