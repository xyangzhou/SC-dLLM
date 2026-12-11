<div align="center">

# 🚀 Into the Continuum: Efficient Semi-Continuous Diffusion LLMs

<p>
  <a href="LICENSE">
    <img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache-4E94CE.svg">
  </a>
  <a href="https://arxiv.org/abs/2612.16310">
    <img alt="Paper" src="https://img.shields.io/badge/Paper-arXiv-darkred.svg">
  </a>
  <a href="https://huggingface.co/xyangzhou/SC-dLLM">
    <img alt="Models" src="https://img.shields.io/badge/HuggingFace-Models-FFB000.svg">
  </a>
  <a href="https://huggingface.co/datasets/xyangzhou/SC-dLLM-Train">
    <img alt="Dataset" src="https://img.shields.io/badge/HuggingFace-Dataset-FFB000.svg">
  </a>
</p>

<p><strong>SC-dLLM adapts pretrained autoregressive LLMs to semi-continuous blockwise generation with a small additional training budget.</strong></p>

</div>

https://github.com/user-attachments/assets/7cc03bf6-ef8e-4663-89ab-ac226244164a

<a id="paper"></a>

> **Into the Continuum: Efficient Semi-Continuous Diffusion LLMs**<br>
> Xinyang Zhou, Zigeng Chen, Qi Li, Xinchao Wang<br>
> xML Lab, National University of Singapore, Singapore<br>

---

<a id="updates"></a>

## ⭐ Updates

- [Dec 11, 2026]: Our [Paper](https://arxiv.org/abs/2612.16310) is available on arXiv.

- [Dec 10, 2026]: Our [Model](https://huggingface.co/xyangzhou/SC-dLLM) and [Training Set](https://huggingface.co/datasets/xyangzhou/SC-dLLM-Train) is available on Hugging Face.

---

<a id="highliths"></a>

## 💪 Highlights

- **Low-data conversion.** SC-dLLM-7B adapts Qwen2.5-7B-Instruct with about 1.1B additional non-padding training tokens.
- **Quality across seven benchmarks.** The paper reports overall gains of 1.8 points at 1.5B and 3.6 points at 7B over Fast-dLLM v2.
- **Faster, higher-scoring code generation.** On one H200 at τ = 0.9, SC-dLLM-7B improves HumanEval Plus by 1.83 points at 1.27× throughput and MBPP Plus by 8.47 points at 1.14× throughput relative to official Fast-dLLM v2.

<div align="center">
  <img src="assets/sc-dllm-quality-throughput.png" width="93%" alt="Score versus throughput for HumanEval Plus, MBPP Plus, and GSM8K on one H200">
  <br>
  <em>Quality and throughput at 7B on one H200 using BF16. The highlighted point on each SC-dLLM curve uses τ = 0.9.</em>
</div>

---

## 📚 Table of Contents

- [💡 Introduction](#introduction)
- [🧩 Method](#method)
- [💻 Model and Datasets](#model-and-datasets)
- [🚀 Quick Start](#quick-start)
- [🔧 Installation](#installation)
- [🔥 Training](#training)
- [🔍 Decoding Process Visualization](#decoding-process-visualization)
- [☀️ Acknowledgement](#acknowledgement)
- [📖 Citation](#citations)

---

<a id="introduction"></a>

## 💡 Introduction

Semi-Continuous Diffusion Language Model (SC-dLLM) starts each active block from discrete MASK inputs. Unresolved positions carry stochastic continuous states across denoising steps. A confidence threshold lets settled positions commit to discrete tokens while the remaining positions keep refining. Completed blocks provide context for subsequent blocks.

---

<a id="method"></a>

## 🧩 Method

Training starts with same-position prediction from MASK inputs. Joint endpoint reconstruction and interior denoising then adapt the same predictor to MASK inputs, noisy continuous states, and clean-token context.

<div align="center">
  <img src="assets/sc-dllm-method.png" width="90%" alt="SC-dLLM training with blockwise causal attention and inference with continuous sampling inside each block">
  <br>
  <em>Blockwise causal training (top) and continuous sampling with cached discrete context (bottom).</em>
</div>

---

<a id="model-and-datasets"></a>

## 💻 Model and Datasets

| Model | Description | Source Model | Link |
| --- | --- | --- | --- |
| 🤖 SC-dLLM-1.5B | Inference weights at step 6,000 | Qwen2.5-1.5B-Instruct | [Hugging Face](https://huggingface.co/xyangzhou/SC-dLLM/tree/main/1.5B/step-06000) |
| 🤖 SC-dLLM-7B | Inference weights at step 3,000 | Qwen2.5-7B-Instruct | [Hugging Face](https://huggingface.co/xyangzhou/SC-dLLM/tree/main/7B/step-03000) |

| Dataset | Description | Link |
| --- | --- | --- |
| 📊 SC-dLLM-Train | 6,893,505 rows (3.57B tokens). | [Hugging Face](https://huggingface.co/datasets/xyangzhou/SC-dLLM-Train) |

---

<a id="quick-start"></a>

## 🚀 Quick Start

Install SC-dLLM and sign in to Hugging Face before running this example. [Installation](#installation)

```python
from pathlib import Path

from huggingface_hub import snapshot_download

from sc_dllm.checkpoint import load_sc_dllm_for_inference
from sc_dllm.generate import generate_sc_dllm
from sc_dllm.model import load_sc_dllm_tokenizer

checkpoint = "1.5B/step-06000"
snapshot = snapshot_download(
    repo_id="xyangzhou/SC-dLLM",
    allow_patterns=f"{checkpoint}/*",
)
model = load_sc_dllm_for_inference(Path(snapshot) / checkpoint)
tokenizer = load_sc_dllm_tokenizer("Efficient-Large-Model/Fast_dLLM_v2_7B")

prompt_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Why does the Moon have phases?"}],
    add_generation_prompt=True,
    tokenize=True,
    return_tensors="pt",
)
result = generate_sc_dllm(
    model,
    prompt_ids,
    mode="tau",
    threshold=0.9,
    max_new_tokens=128,
)

print(tokenizer.decode(result["generated_ids"], skip_special_tokens=True))
print("NFE =", result["counts"]["total"])
print("Generated tokens =", len(result["generated_ids"]))
```

---

<a id="installation"></a>

## 🔧 Installation

1. Clone the SC-dLLM repository and enter the directory.

   ```Bash
   git clone https://github.com/xyangzhou/SC-dLLM
   cd SC-dLLM
   ```

2. Install the package in a Python 3.10+ environment with CUDA and PyTorch FlexAttention.

   ```bash
   python -m pip install -e '.'
   ```

---

<a id="training"></a>

## 🔥 Training

The following steps initialize SC-dLLM-1.5B from Qwen2.5-1.5B-Instruct and run one update on one GPU.

### 1. Download Model Weights

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct \
  --local-dir ./checkpoints/qwen2.5-1.5b-instruct
```

### 2. Prepare Training Data

`sc-dllm-pack` streams the `train` split and writes rows of 2,048 tokens aligned to 32-token blocks. It produces `input_ids.npy`, `labels.npy`, `segment_ids.npy`, and `nonpad.npy`.

```bash
sc-dllm-pack --dataset xyangzhou/SC-dLLM-Train --rows 256 --output ./data/packed-demo
```

### 3. Modify Training Configs

The 1.5B recipe uses a global batch of 256 packed rows and a microbatch of 32. For longer runs, pack one global batch per update and set `--stop-step` within the recipe's limit. The 7B recipe uses Qwen2.5-7B-Instruct and four GPU ranks. [1.5B recipe](configs/sc-dllm-1.5b-base.json) · [7B recipe](configs/sc-dllm-7b.json)

### 4. Run Training

```bash
torchrun --standalone --nproc-per-node=1 -m sc_dllm.train \
  --recipe configs/sc-dllm-1.5b-base.json \
  --qwen ./checkpoints/qwen2.5-1.5b-instruct \
  --data ./data/packed-demo --output ./runs/sc-dllm-1.5b-demo \
  --stop-step 1
```

### 5. Interact with the Trained Model

#### Step 1. Select the checkpoint

The training command saves `./runs/sc-dllm-1.5b-demo/step-00001.pt`.

#### Step 2. Generate a response

```bash
sc-dllm-generate \
  --checkpoint ./runs/sc-dllm-1.5b-demo/step-00001.pt \
  --tokenizer Efficient-Large-Model/Fast_dLLM_v2_7B \
  --mode tau --threshold 0.9 --max-new-tokens 128 \
  --prompt 'Why does the Moon have phases?'
```

---

<a id="decoding-process-visualization"></a>

## 🔍 Decoding Process Visualization

From the repository root, export a Tau generation from a local SC-dLLM checkpoint and open the resulting HTML file in a browser.

```bash
python -m demo \
  --checkpoint /path/to/1.5B/step-06000 \
  --prompt 'Solve 37 * 48 and explain the intermediate reasoning briefly.' \
  --output outputs/sc-dllm-demo.html
```

Play or scrub through every Tau sampling step across all generated blocks. Each frame decodes the current top-1 candidates together with the committed prefix. Hover over a candidate to see its token ID, bridge time and confidence. The final frame shows the completed response.

The exported file runs offline. Pass `--tokenizer` to use a local tokenizer directory, `--device` to select the inference device, or `--gen-length` to set the generation budget.

---

<a id="acknowledgement"></a>

## ☀️ Acknowledgement

SC-dLLM builds on the Fast-dLLM v2 Qwen backbone. [Fast-dLLM v2](https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_7B)

---

<a id="citations"></a>

## 📚 Citation

```bibtex
@unpublished{zhou-scdllm,
  title  = {Into the Continuum: Efficient Semi-Continuous Diffusion {LLMs}},
  author = {Zhou, Xinyang and Chen, Zigeng and Li, Qi and Wang, Xinchao},
  year          = {2026},
  eprint        = {2612.16310},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.16310}
}
```
