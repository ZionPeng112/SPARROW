# SPARROW

[![中文](https://img.shields.io/badge/Language-中文-red)](./README.md) [![English](https://img.shields.io/badge/Language-English-blue)](./README_EN.md)

**SPARROW**: **SP**arse **A**ction space **R**einforcement learning for **R**obust **O**ptimal **W**atermarking.

SPARROW is a reinforcement-learning-based text watermarking method with a **sparse action space**. At each generation step, it constructs the green list only on the sparse candidate set under the current token distribution, improving robustness and detectability while better preserving text quality. This repository includes RLAWM-style generation/detection agents, DPO training, and configurable sparse-action watermark logic.

## Sparse Action Space

- **Definition**: At each step, watermark decisions are made only on a high-probability subset \(V_t^{\text{sparse}}\), where the green list satisfies \(G_t \subset V_t^{\text{sparse}}\), instead of the full vocabulary.
- **Implementation**: In `Main.py`, `RLAWMLogitsProcessor._get_sparse_indices()` builds \(V_t^{\text{sparse}}\) from softmax scores by sorting probabilities, applying cumulative `sparse_top_p` filtering, and thresholding with `tau_prob`. Then green tokens are generated with `get_greenlist_ids(..., candidate_ids=sparse_indices)` and only those tokens receive `delta`.
- **Key Params**: `sparse_top_p` (default `0.9`) controls cumulative probability mass; `tau_prob` controls the minimum per-token probability.

## Project Structure

```text
.
├── Main.py              # Core: SPARROW/RLAWM config, sparse action space, gen/det agents, DPO training
├── quick_test.py        # Fast training/evaluation pipeline (small samples, few epochs)
├── test.py              # Full training/evaluation (PPL, word-substitution attack, etc.)
├── requirements.txt     # Python dependencies
├── Dataset/             # Data directory (JSONL: each line has "prompt" and optional "natural_text"/"text")
│   └── processed_c4.json
├── visualization/       # Plot scripts
│   ├── fig_ab.py
│   ├── fig_task.py
│   ├── fig_length.py
│   └── fig_ratio.py
├── README.md            # Chinese README
└── README_EN.md         # English README
```

## Requirements

- Python 3.8+
- CUDA (recommended for training/inference acceleration)

## Installation

```bash
pip install -r requirements.txt
```

If you use MMD-based quality evaluation, install `sentence-transformers`.  
Before running attack/perplexity evaluation in `test.py`, download NLTK WordNet:

```bash
python -c "import nltk; nltk.download('wordnet')"
```

## Path Configuration

Use environment variables to configure model/data paths:

| Variable | Description | Default |
|---|---|---|
| `RLAWM_MODEL_PATH` | Causal LM path (local dir or HuggingFace model id) | `meta-llama/Llama-2-7b-chat-hf` |
| `RLAWM_DATASET` | Dataset path (JSONL) | `Dataset/processed_c4.json` |

Example (Linux/macOS):

```bash
export RLAWM_MODEL_PATH="/path/to/Llama-2-7b-chat-hf"
export RLAWM_DATASET="/path/to/processed_c4.json"
```

## Data Format

Dataset is JSONL. Each line should contain `prompt`, with optional `text` or `natural_text`.

```json
{"prompt": "The benefits of renewable energy include", "natural_text": "..."}
```

## Original Dataset Sources

- **WikiText-103**  
  - Hugging Face: [https://huggingface.co/datasets/Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)  
  - Original page: [https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset/](https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset/)
- **GSM8K**  
  - Hugging Face: [https://huggingface.co/datasets/openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)  
  - GitHub: [https://github.com/openai/grade-school-math](https://github.com/openai/grade-school-math)
- **C4**  
  - Hugging Face: [https://huggingface.co/datasets/allenai/c4](https://huggingface.co/datasets/allenai/c4)

## Usage

### 1) Main flow (generation + detection demo)

```bash
python Main.py
```

Loads default (or env-configured) model/data, skips training, and runs a basic generation/detection demo.

### 2) Quick train & evaluate

```bash
python quick_test.py
```

Runs two-stage quick training (generation-focused -> collaborative) and quick metrics.

### 3) Full train & evaluate (with PPL and robustness attacks)

```bash
python test.py --mode train
python test.py --mode test
```

### 4) Programmatic API

```python
from Main import RLAWM, RLAWMConfig
import torch

config = RLAWMConfig(
    device="cuda" if torch.cuda.is_available() else "cpu",
    gamma=0.5,
    hash_key=42,
    z_threshold=2.0,
    prefix_length=5,
    delta_min=0.5,
    delta_max=3.0,
    alpha=0.5,
    beta=0.5,
)

rlawm = RLAWM("path/to/your/model", config)
watermarked = rlawm.generate_watermarked_text("Your prompt here", max_new_tokens=100)
result = rlawm.detect_watermark(watermarked, return_dict=True)
```

## Main Config Parameters (`RLAWMConfig`)

| Parameter | Meaning | Typical |
|---|---|---|
| `gamma` | Green-list ratio | 0.5 |
| `hash_key` | Hash seed for watermarking | 42 |
| `z_threshold` | Detection z-score threshold | 2.0 |
| `prefix_length` | Context prefix length for green-list construction | 5 |
| `delta_min` / `delta_max` | Watermark strength range | 0.5 / 3.0 |
| `alpha` | Detection reward weight | 0.5 |
| `beta` | Quality reward weight | 0.5 |
| `sparse_top_p` | Cumulative top-p bound for \(V_t^{\text{sparse}}\) | 0.9 |
| `tau_prob` | Minimum token probability for entering \(V_t^{\text{sparse}}\) | 0.0 |

## Visualization

Run scripts under `visualization/`:

```bash
cd visualization
python fig_ab.py
python fig_task.py
python fig_length.py
python fig_ratio.py
```

## License & Citation

Please follow licenses of the base models (e.g., LLaMA) and datasets you use.  
If this implementation is used in your work, citation or acknowledgment is appreciated.

## FAQ

- **Out of memory**: reduce `max_new_tokens`, batch size, or use a smaller model.
- **Weak detection**: tune `delta_min`/`delta_max`, train longer, and keep `hash_key`, `gamma`, and `prefix_length` consistent between training and detection.
- **Dataset path**: if `RLAWM_DATASET` is not set, default is `Dataset/processed_c4.json`; if missing, `Main.py` falls back to built-in dummy data.
