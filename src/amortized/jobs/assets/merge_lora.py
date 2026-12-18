"""Merge a PEFT LoRA adapter into its base model.

LoRA training runs (lora_sft, lora_grpo) merge their adapter at the end of
training and export the result as model/hf_format/final/, like sft/osft,
because vLLM cannot serve a bare adapter and the model the adapter was
trained on may exist only in the training pod (a parent job's model).
Older runs exported only the adapter at the top of model/; eval and
training resume still merge those before use. Either way: load the base
model named by adapter_config.json's base_model_name_or_path, apply the
adapter, merge_and_unload(), and save a standard checkpoint.

The merge is architecture-agnostic: target modules are derived from the
checkpoint keys themselves and validated against the loaded base, so
any adapter whose modules exist in the base model merges cleanly. Two
naming quirks are auto-detected rather than assumed:

1. Composite-trained checkpoints (the Qwen3.5 text tower is the known
   case) carry an extra ``language_model`` segment in their module
   paths (``model.language_model.layers.*``) that the flat-loaded base
   doesn't have. Module paths are matched as-is first; only when that
   fails is the segment stripped. The adapter's auto-generated
   target_modules regex has the same blind spot (it covers
   linear-attention modules only under the composite branch), so it is
   replaced by the exact module list from the checkpoint.

2. save_pretrained may write weights in the hub's original checkpoint
   naming instead of the model's own parameter names (transformers
   reverses its load-time key conversion on save). For the Qwen3.5 text
   tower (``model.language_model.*`` saved for a flat model) the shards
   are re-keyed to the flat names vLLM expects. Any other naming
   (e.g. Gemma 3's ``language_model.model.*`` / ``vision_tower.*``) is
   kept as written once a reload through from_pretrained shows no
   missing, unexpected or mismatched keys; otherwise the merge fails
   loudly instead of producing a corrupt checkpoint.

DoRA adapters (use_dora) carry a per-module lora_magnitude_vector next
to lora_A/lora_B; it is remapped the same way, and use_dora stays in the
adapter config so peft applies it in the merge.

Usage: python3 merge_lora.py <adapter_dir> <out_dir> [--trust-remote-code] [--revision REV]

--trust-remote-code and --revision are passed to every load of the base
model; set them only when the training job explicitly allowed them.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

# Per-module tensor names a (DoRA) LoRA adapter saves.
_ADAPTER_SUFFIXES = (".lora_A.weight", ".lora_B.weight", ".lora_magnitude_vector")


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge a PEFT LoRA adapter into its base model.")
    parser.add_argument("adapter_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()
    adapter_dir, out_dir = args.adapter_dir, args.out_dir
    load_kwargs = {"trust_remote_code": args.trust_remote_code}

    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    # The base model id lives in the adapter config — the model the
    # training job actually fine-tuned on top of.
    base_id = _base_model_id(adapter_dir)

    dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        base_id, dtype=dtype, revision=args.revision, **load_kwargs
    )

    patched = _patched_adapter(adapter_dir, model, dtype)
    try:
        pm = PeftModel.from_pretrained(model, patched, autocast_adapter_dtype=False)
        merged = pm.merge_and_unload()
        param_names = {n for n, _ in merged.named_parameters(remove_duplicate=False)}
        merged.save_pretrained(out_dir)
    finally:
        shutil.rmtree(patched, ignore_errors=True)
    # _rekey_checkpoint may reload the checkpoint; don't hold two copies.
    del model, pm, merged
    gc.collect()
    _rekey_checkpoint(out_dir, param_names, dtype, load_kwargs)
    _save_processing_class(adapter_dir, base_id, out_dir, args.revision, load_kwargs)

    print(f"merged adapter {adapter_dir} into {base_id} -> {out_dir}")
    return 0


def _patched_adapter(adapter_dir: str, model, dtype) -> str:
    """Rewrite the adapter so peft's standard loader applies it fully.

    Tensor keys are matched against the loaded base's module names
    (as-is first, then with a composite ``language_model`` segment
    stripped), and target_modules is replaced by the exact module list
    the checkpoint was trained on — peft then injects (and loads)
    every one of them.
    """
    from safetensors.torch import load_file, save_file

    path = f"{adapter_dir}/adapter_model.safetensors"
    if not glob.glob(path):
        raise SystemExit(f"no adapter_model.safetensors in {adapter_dir}")
    tensors = load_file(path)

    module_names = {n for n, _ in model.named_modules()}
    remapped: dict = {}
    targets: set[str] = set()
    flattened = 0
    for key, tensor in tensors.items():
        for suffix in _ADAPTER_SUFFIXES:
            if not key.endswith(suffix):
                continue
            target = key[: -len(suffix)].removeprefix("base_model.model.")
            if target not in module_names:
                # Composite-trained checkpoints carry an extra
                # language_model segment; standard checkpoints match
                # the loaded model as-is.
                stripped = target.replace("model.language_model.", "model.")
                if stripped in module_names:
                    target = stripped
                    flattened += 1
            if target not in module_names:
                raise SystemExit(f"adapter targets unknown module: {target}")
            targets.add(target)
            remapped[f"base_model.model.{target}{suffix}"] = tensor.to(dtype)
            break
        else:
            raise SystemExit(
                f"unexpected adapter tensor (not lora_A/lora_B/lora_magnitude_vector): {key}"
            )

    # LoRA initializes B at zero; if every B is still zero the merge is
    # a no-op and something went wrong upstream (e.g. an untrained export).
    b_keys = [k for k in remapped if k.endswith(".lora_B.weight")]
    if b_keys and all(remapped[k].abs().sum().item() == 0 for k in b_keys):
        raise SystemExit(
            "all adapter lora_B tensors are zero: the LoRA adapter learned nothing, so the"
            " merged model would equal its base. For GRPO, check the run's critic/score (reward)"
            " and response_length/clip_ratio metrics: a reward that stays at 0, often from"
            " responses truncated at max_tokens, gives no gradient."
        )

    with open(f"{adapter_dir}/adapter_config.json") as f:
        config = json.load(f)
    config["target_modules"] = sorted(targets)

    patched = tempfile.mkdtemp(
        prefix="patched-adapter-", dir=os.path.dirname(os.path.abspath(adapter_dir))
    )
    save_file(remapped, f"{patched}/adapter_model.safetensors")
    with open(f"{patched}/adapter_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(
        f"patched adapter: {len(targets)} target modules, {len(remapped)} tensors"
        f" ({flattened} keys flattened from composite naming)"
    )
    return patched


def _rekey_checkpoint(out_dir: str, param_names: set[str], dtype, load_kwargs: dict) -> None:
    """Make sure the saved weights load back as the merged model.

    Some families (the Qwen3.5 text tower is the known case) are saved
    in the hub's composite checkpoint naming (model.language_model.*)
    while vLLM expects the flat parameter names; those shards are
    re-keyed. Other families are saved in their hub naming, which
    from_pretrained and vLLM load as-is (Gemma 3: language_model.model.*,
    vision_tower.*); that is checked by reloading the checkpoint, and a
    checkpoint that doesn't load cleanly fails loudly.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    def flatten(key: str) -> str:
        return key.replace("model.language_model.", "model.")

    shards = []
    all_keys: set[str] = set()
    for shard in sorted(glob.glob(f"{out_dir}/*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            keys = list(f.keys())
            shards.append((shard, {k: f.get_tensor(k) for k in keys}))
        all_keys |= set(keys)

    if all_keys <= param_names:
        # save_pretrained already wrote the model's own parameter names
        # (the normal case for most architectures) — nothing to do.
        print(f"checkpoint keys already match parameter names ({len(all_keys)} tensors)")
        return
    if not {flatten(k) for k in all_keys} <= param_names:
        del shards
        _check_reload(out_dir, dtype, load_kwargs)
        return
    for shard, tensors in shards:
        save_file({flatten(k): v for k, v in tensors.items()}, shard)
    index_path = f"{out_dir}/model.safetensors.index.json"
    if glob.glob(index_path):
        with open(index_path) as f:
            index = json.load(f)
        index["weight_map"] = {flatten(k): v for k, v in index["weight_map"].items()}
        with open(index_path, "w") as f:
            json.dump(index, f, indent=2)
    print(f"rekeyed checkpoint shards in {out_dir} to flat parameter names")


def _check_reload(out_dir: str, dtype, load_kwargs: dict) -> None:
    """Fail unless from_pretrained loads every saved tensor into a model parameter."""
    from transformers import AutoModelForCausalLM

    _, info = AutoModelForCausalLM.from_pretrained(
        out_dir, dtype=dtype, output_loading_info=True, **load_kwargs
    )
    problems = {k: v for k, v in info.items() if k != "error_msgs" and v}
    if problems or info.get("error_msgs"):
        raise SystemExit(
            f"saved checkpoint in {out_dir} does not load back cleanly"
            f" (in the hub naming transformers wrote): {problems or info['error_msgs']}"
        )
    print(f"checkpoint saved in the hub naming; reload is clean ({out_dir})")


def _save_processing_class(
    adapter_dir: str, base_id: str, out_dir: str, revision: str | None, load_kwargs: dict
) -> None:
    """Save the processor (multimodal models such as Gemma 3) or the tokenizer.

    The adapter dir carries the training-time files (chat template
    included); the base model's are the fallback. vLLM needs the
    processor config to serve a multimodal architecture, even for text.
    A checkpoint saved text-only (Qwen3.5 loads as Qwen3_5ForCausalLM)
    gets just the tokenizer: with a processor next to a text config,
    verl takes the vision rope path and fails on the missing vision_config.
    """
    from transformers import AutoProcessor, AutoTokenizer

    with open(f"{out_dir}/config.json") as f:
        multimodal = "vision_config" in json.load(f)
    loaders = (AutoProcessor, AutoTokenizer) if multimodal else (AutoTokenizer,)
    for loader in loaders:
        for source, rev in ((adapter_dir, None), (base_id, revision)):
            try:
                loader.from_pretrained(source, revision=rev, **load_kwargs).save_pretrained(out_dir)
                return
            except Exception as e:
                print(f"could not load {loader.__name__} from {source}: {e}")
    raise SystemExit(f"no tokenizer found in {adapter_dir} or {base_id}")


def _base_model_id(adapter_dir: str) -> str:
    with open(f"{adapter_dir}/adapter_config.json") as f:
        config = json.load(f)
    # A null base (verl's lora_adapter export) must not become the string "None".
    base = str(config.get("base_model_name_or_path") or "").strip()
    if not base:
        raise SystemExit(f"adapter_config.json in {adapter_dir} has no base_model_name_or_path")
    return base


if __name__ == "__main__":
    sys.exit(main())
