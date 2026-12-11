# Training container — universal (all algorithms, CUDA-enabled)
# Supports: lora_sft, lora_grpo (verl), sft, osft, dpo, kto, gkd, gepa, embedding_sft, classifier_sft
#
# Built from the official training-hub v0.12.1 release (PyPI) — ships the CLI (#103),
# parquet/CSV support (#151), the embedding-sft subcommand (#152), the embedding_sft
# parquet int-label fix (#154), sft parquet/CSV support via the shared
# ensure_messages_jsonl conversion (#155), the classifier_sft decision/classification-head
# algorithm + `thub classifier-sft` subcommand (#160), usable verl-backend LoRA adapters. Pinned (not @main) for reproducible builds.
# The [embedding] extra pulls sentence-transformers, which both `thub embedding-sft`
# training and the classification eval (classify_eval.py) import at runtime.
#
# The torch/CUDA stack is verl 0.10.0's own [vllm] stack: torch 2.14.0+cu130, vLLM 0.34.0,
# transformers 5.18.0. vLLM 0.34 is the floor: verl's rollout weight sync calls vLLM's
# start_reload / finish_reload, which vLLM 0.32 / 0.33 don't export (lora_grpo and grpo both
# crash at the first sync). It is pinned via a pip constraints file + the cu130 extra index applied
# to EVERY pip call below (see PIP_CONSTRAINT / PIP_EXTRA_INDEX_URL), so nothing drifts torch.
#
# Eval serving uses the separate eval image, not this vLLM.
FROM docker.io/nvidia/cuda:13.0.1-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common gnupg2 curl \
        python3-dev python3-venv python3-pip \
        build-essential git ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Pin the torch/CUDA stack for every pip call in this stage: the constraints file forces the
# exact CUDA-13-aligned wheels (so nothing — not even --ignore-installed / --force-reinstall —
# drifts torch off 2.14.0), and the extra index makes the +cu130 local builds resolvable.
# cutlass-dsl / quack-kernels are pinned to vLLM 0.34.0's own pins from the start, so an earlier
# install can't pull a newer one that vLLM's --ignore-installed then mixes with its pinned
# cutlass-dsl (quack fails on that mix: cutlass.cute.core has no ThrMma).
RUN printf 'torch==2.14.0+cu130\ntorchvision==0.29.0+cu130\ntorchaudio==2.11.0+cu130\nnvidia-cutlass-dsl==4.8.0\nquack-kernels==0.6.5\n' \
    > /build/constraints.txt
ENV PIP_CONSTRAINT=/build/constraints.txt
ENV PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu130

# Install training-hub base + grpo + gepa + embedding (pulls the pinned torch, transformers,
# sentence-transformers, etc.)
# Skip lora extra — it pulls unsloth which caps transformers<5
# --ignore-installed needed to bypass distutils system packages
RUN pip install --no-cache-dir --ignore-installed --break-system-packages \
    "training-hub[grpo,gepa,embedding]==0.12.1"

# CUDA kernels from training-hub's [cuda] extra. flash-attn is prebuilt for torch 2.14 in the verl
# wheelhouse (PyPI has only the sdist); mamba-ssm / causal-conv1d are built at the end.
# The wheel is pinned by URL + sha256: for cp312 / x86_64 the wheelhouse index lists two files with
# the same name (one built against torch 2.14.0, one against 2.14.1) and "flash-attn==2.8.3"
# matches both, so this pins the torch 2.14.0 build. echo, not printf: the URL contains "%2B".
RUN echo 'flash-attn @ https://github.com/verl-project/verl-wheelhouse/releases/download/flash-attention-v2.8.3-py3.12-torch2.14.0-cu130/flash_attn-2.8.3%2Bcute.split.d51a4a1-cp312-cp312-linux_x86_64.whl --hash=sha256:66fce8b6eb907766b2d0ebebd9f425ac37993ba88e3f33360fa7dfee2eb5b020' \
        > /build/flash-attn-requirements.txt \
    && pip install --no-cache-dir --no-deps --require-hashes --break-system-packages \
        -r /build/flash-attn-requirements.txt \
    && printf 'flash-attn==2.8.3\n' >> /build/constraints.txt \
    && pip install --no-cache-dir --break-system-packages einops kernels bitsandbytes liger-kernel

# Reinstall training-hub cleanly (first install with --ignore-installed may be partial)
RUN pip install --no-cache-dir --force-reinstall --no-deps --break-system-packages \
    "training-hub[grpo,gepa,embedding]==0.12.1"

# Extend the constraints file for the HF/NLP stack. vLLM below installs with --ignore-installed,
# which re-resolves transformers against vLLM's own (looser) range (<5.23); this holds it at
# verl 0.10.0's pin, 5.18.0 (verl supports <5.19). huggingface-hub is left to resolve: vLLM 0.34 needs
# >=2.0, and transformers 5.18 / datasets / sentence-transformers >=6.2 all allow <3.0.
# peft is pinned to 0.20.0: with 0.21.x, get_peft_model_state_dict() on an FSDP-wrapped PeftModel
# (inside summon_full_params) returns no tensors, so verl syncs an empty LoRA adapter to vLLM and
# rollouts crash in add_lora (StopIteration). 0.20.0 returns them (and satisfies unsloth >=0.18).
RUN printf 'transformers==5.18.0\npeft==0.20.0\n' >> /build/constraints.txt

# Install lora deps manually — xformers (unsloth's caps don't apply at --no-deps below).
# trl is pinned to 1.12.0 (main uses 1.15.0): the last release with trl.experimental.ppo's
# value-head models, which verl 0.10.0 (lora_grpo/grpo) still imports whenever trl is installed
# (verl/models/transformers/monkey_patch.py) — trl>=1.13 removed them and verl crashes at model
# init.
RUN pip install --no-cache-dir --break-system-packages "trl==1.12.0" "xformers==0.0.35"

# Install unsloth with --no-deps so its pyproject caps can't move the stack. unsloth_zoo and
# unsloth's GitHub main allow transformers <=5.18.0 (unsloth 2026.12.4's PyPI base deps still
# say <=5.17.0 mid-bump); its code has no runtime transformers ceiling.
RUN pip install --no-cache-dir --no-deps --break-system-packages "unsloth==2026.12.4" "unsloth_zoo==2026.12.3"

# Qwen3.5 attention kernels: flash-linear-attention (pure triton, no CUDA ext)
RUN pip install --no-cache-dir --break-system-packages "flash-linear-attention[cuda]"

# Pin transformers to 5.18.0 (verl 0.10.0's pin): it satisfies verl (>=5.5.3,!=5.6.0,<5.19),
# vLLM 0.34.0 (>=5.16.1,<5.23.0), unsloth_zoo (<=5.18.0), flash-linear-attention (>=5.6.2) and
# sentence-transformers (>=5.0.0). Covers Qwen3.5. Not 5.17.0 (main's pin): it requires
# huggingface-hub<2.0, and vLLM 0.34 requires huggingface-hub>=2.0.
RUN pip install --no-cache-dir --upgrade --break-system-packages \
    "transformers==5.18.0" "peft==0.20.0"

# vLLM (for GRPO online RL) — 0.34.0 hard-pins torch==2.14.0, matched by our constraints file
RUN pip install --no-cache-dir --break-system-packages --ignore-installed "vllm==0.34.0"

# verl + ray for `thub lora-grpo` (training-hub's default GRPO backend; the [grpo-verl] extra).
# verl 0.10.0 is the latest release (PyPI / GitHub tag v0.10.0), not main.
# verl (pure Python) is installed --no-deps, so its own pins can't move the stack above,
# and its runtime deps are added explicitly under the constraints: its base deps plus
# its [verl-core] runtime extras (minus pytest plugins) — the v1 PPO trainer imports
# transfer_queue (TransferQueue) unconditionally.
# Pin those runtime deps to the versions the validated end-to-end image resolved, so a
# rebuild cannot drift to a newer ray/TransferQueue (the import gate below only proves the
# modules import, not that verl's rollout API is stable). TransferQueue 0.1.12 is verl 0.10.0's
# own pin; fastapi 0.136.3 sits inside vLLM 0.34.0's <0.137.0 and nvtx 0.2.15 is its exact pin.
# torchcodec comes with vLLM 0.34.
RUN printf 'ray==2.60.1\nTransferQueue==0.1.12\ntorchdata==0.11.0\nwandb==0.31.2\ntensorboard==2.21.0\nfastapi==0.136.3\nuvicorn==0.54.0\npyzmq==27.3.0\nmsgspec==0.22.0\ncodetiming==1.4.0\ndill==0.4.1\nhydra-core==1.3.8\npybind11==3.1.0\npylatexenc==2.11\ntensordict==0.10.0\nmathruler==0.1.0\nqwen_vl_utils==0.0.14\ncachetools==7.3.3\nnvtx==0.2.15\n' >> /build/constraints.txt
RUN printf 'vllm==0.34.0\nnumpy>=2\n' >> /build/constraints.txt \
    && pip install --no-cache-dir --break-system-packages --no-deps "verl==0.10.0" \
    && pip install --no-cache-dir --break-system-packages \
       codetiming dill hydra-core pybind11 pylatexenc "ray[default]>=2.41.0" torchdata \
       "tensordict>=0.8.0,<=0.10.0,!=0.9.0" tensorboard wandb \
       "TransferQueue>=0.1.12" pyzmq msgspec fastapi uvicorn mathruler qwen_vl_utils \
       cachetools nvtx einops torchcodec

# S3/MinIO support for reading datasets and writing artifacts
RUN pip install --no-cache-dir --break-system-packages s3fs fsspec mlflow boto3

# Build the CUDA extensions (mamba-ssm, causal-conv1d) from source against the final torch+CUDA ABI
# (no torch 2.14 wheels). torch 2.14 requires C++20, but mamba-ssm's setup.py hard-codes c++17.
# --no-deps keeps vLLM's tilelang / apache-tvm-ffi pins.
RUN pip download --no-deps --no-binary :all: --no-build-isolation -d /tmp/mamba "mamba-ssm==2.3.2.post1" \
    && tar -xzf /tmp/mamba/mamba_ssm-2.3.2.post1.tar.gz -C /tmp/mamba \
    && sed -i 's/-std=c++17/-std=c++20/g' /tmp/mamba/mamba_ssm-2.3.2.post1/setup.py \
    && MAMBA_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_BUILD=TRUE \
       pip install --no-cache-dir --no-build-isolation --no-deps --no-binary causal-conv1d \
       --break-system-packages "causal-conv1d==1.7.0" /tmp/mamba/mamba_ssm-2.3.2.post1 \
    && rm -rf /tmp/mamba

# Verify key versions — hard gate (build fails if any of these are missing,
# incl. sentence-transformers from the [embedding] extra)
RUN python3 -c "\
import transformers, trl, torch, sentence_transformers, training_hub, huggingface_hub, verl, ray, pyarrow, datasets, transfer_queue; \
import verl.trainer.main_ppo, verl.trainer.ppo.v1, verl.workers.engine_workers, verl.workers.rollout.vllm_rollout; \
from trl.experimental.ppo import AutoModelForCausalLMWithValueHead; \
import transformers.modeling_layers; \
import fla, mamba_ssm, causal_conv1d_cuda; \
from transformers import Qwen3_5ForCausalLM; \
from vllm.model_executor.model_loader.reload import start_reload, finish_reload; \
import flash_attn_2_cuda; \
from importlib.metadata import version; \
thv = version('training-hub'); \
print(f'training-hub {thv}'); \
print(f'transformers {transformers.__version__}'); \
print(f'trl {trl.__version__}'); \
print(f'torch {torch.__version__}'); \
print(f'vllm {version('vllm')}'); \
print(f'verl {verl.__version__}'); \
print(f'sentence-transformers {sentence_transformers.__version__}'); \
print(f'huggingface-hub {huggingface_hub.__version__}'); \
assert thv == '0.12.1', f'expected training-hub 0.12.1, got {thv}'; \
assert torch.__version__.startswith('2.14.0'), f'expected torch 2.14.0, got {torch.__version__}'; \
assert version('vllm') == '0.34.0', f'expected vllm 0.34.0, got {version('vllm')}'; \
assert transformers.__version__ == '5.18.0', f'expected transformers 5.18.0, got {transformers.__version__}'; \
assert verl.__version__ == '0.10.0', f'expected verl 0.10.0, got {verl.__version__}'; \
assert version('trl') == '1.12.0', f'expected trl 1.12.0 (verl imports its value-head models), got {version('trl')}'; \
assert version('peft') == '0.20.0', f'expected peft 0.20.0 (0.21 breaks verl LoRA sync under FSDP), got {version('peft')}'; \
assert version('flash-attn') == '2.8.3+cute.split.d51a4a1', f'expected the pinned verl-wheelhouse flash-attn 2.8.3+cute.split.d51a4a1, got {version('flash-attn')}'; \
assert '+cu13' in torch.__version__, f'expected a cu13 torch build, got {torch.__version__}'; \
assert version('litellm') != '1.107.0', 'litellm 1.107.0 is compromised (credential stealer + backdoor)'; \
"

# Verify the embedding-sft (#152) and classifier-sft (#160) CLI subcommands are present — hard gates
RUN thub embedding-sft --help > /dev/null && echo "thub embedding-sft OK"
RUN thub classifier-sft --help > /dev/null && echo "thub classifier-sft OK"

# Soft check — unsloth may only import on a GPU runtime
RUN python3 -c "import unsloth; print(f'unsloth {unsloth.__version__}')" || echo "unsloth import check deferred to GPU runtime"

FROM docker.io/nvidia/cuda:13.0.1-devel-ubuntu24.04
LABEL org.opencontainers.image.source=https://github.com/amortized-ai/amortized

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/lib/python3/dist-packages /usr/lib/python3/dist-packages
COPY --from=builder /usr/local/lib/python3.12/dist-packages /usr/local/lib/python3.12/dist-packages
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app
CMD ["python3"]
