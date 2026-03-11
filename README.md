# SPARROW

[![中文](https://img.shields.io/badge/Language-中文-red)](./README.md) [![English](https://img.shields.io/badge/Language-English-blue)](./README_EN.md)

**SPARROW**: **SP**arse **A**ction space **R**einforcement learning for **R**obust **O**ptimal **W**atermarking.

基于**稀疏动作空间**的强化学习文本水印方法：在每一步生成时，仅在当前概率分布下的稀疏动作空间上构造 green list 并施加水印，在保证可检测性的同时更好地保持文本质量与鲁棒性。本仓库实现包含 RLAWM 风格的生成/检测 Agent、DPO 训练及可配置的稀疏动作空间逻辑。

## 稀疏动作空间（Sparse Action Space）


- **定义**：每一步仅在高概率 token 构成的子集 \(V_t^{\text{sparse}}\) 上做水印决策（green list 满足 \(G_t \subset V_t^{\text{sparse}}\)），而非在完整词表上，从而减少对低概率 token 的扰动，兼顾可检测性与文本质量。
- **实现**：在 `Main.py` 中由 `RLAWMLogitsProcessor._get_sparse_indices()` 根据当前 softmax 分布构造 \(V_t^{\text{sparse}}\)：先按概率排序，再按 `sparse_top_p` 做累计概率截断、按 `tau_prob` 过滤低概率 token；green list 仅在该稀疏集合上通过 `get_greenlist_ids(..., candidate_ids=sparse_indices)` 生成，并只对这些 token 加 delta。
- **参数**：`sparse_top_p`（默认 0.9）控制稀疏集合的累计概率上界，`tau_prob` 为单 token 概率下界；详见下方参数表。

## 项目结构

```
.
├── Main.py              # 核心实现：SPARROW/RLAWM 配置、稀疏动作空间、生成/检测 Agent、水印嵌入与检测、DPO 训练
├── quick_test.py        # 快速训练与评估（小样本、少轮数）
├── test.py              # 完整训练与评估流程（含 PPL、词替换攻击等）
├── requirements.txt     # Python 依赖
├── Dataset/             # 数据目录（JSONL：每行 {"prompt": "...", "natural_text": "..."} 或 "text"）
│   └── processed_c4.json
├── visualization/       # 论文图表脚本
│   ├── fig_ab.py        # α/β 与 TPR、PPL 关系
│   ├── fig_task.py      # 不同任务 BERTScore 小提琴图
│   ├── fig_length.py    # 文本长度与 TPR@1%
│   └── fig_ratio.py     # γ 与 TPR@1%
└── README.md
```

## 环境要求

- Python 3.8+
- CUDA（推荐，用于加速训练与推理）

## 安装

```bash
pip install -r requirements.txt
```

若使用 MMD 质量评估，会用到 `sentence-transformers`；若仅做生成与检测可不必安装。  
运行 `test.py` 中的困惑度或词替换攻击评估前，请先下载 NLTK 数据（如 WordNet）：

```bash
python -c "import nltk; nltk.download('wordnet')"
```

## 配置路径

通过环境变量指定模型与数据集路径（不设置则使用默认值）：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `RLAWM_MODEL_PATH` | 预训练因果语言模型路径（本地目录或 HuggingFace 模型 ID） | `meta-llama/Llama-2-7b-chat-hf` |
| `RLAWM_DATASET`   | 训练/测试数据路径（JSONL，每行一个 JSON） | `Dataset/processed_c4.json` |

示例（Linux/macOS）：

```bash
export RLAWM_MODEL_PATH="/path/to/Llama-2-7b-chat-hf"
export RLAWM_DATASET="/path/to/processed_c4.json"
```

## 数据格式

数据集为 JSONL：每行一个 JSON 对象，需包含 `prompt`，以及可选 `text` 或 `natural_text`。代码中通过 `data.get('prompt', data.get('text', ''))` 取 prompt。

示例一行：

```json
{"prompt": "The benefits of renewable energy include", "natural_text": "..."}
```

## 原始数据集来源

- **WikiText-103**  
  - Hugging Face: [https://huggingface.co/datasets/Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)  
  - 原始页面: [https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset/](https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset/)
- **GSM8K**  
  - Hugging Face: [https://huggingface.co/datasets/openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)  
  - GitHub: [https://github.com/openai/grade-school-math](https://github.com/openai/grade-school-math)
- **C4**  
  - Hugging Face: [https://huggingface.co/datasets/allenai/c4](https://huggingface.co/datasets/allenai/c4)

## 使用说明

### 1. 仅运行主流程（生成 + 检测示例）

```bash
python Main.py
```

会加载默认（或环境变量）模型与数据，跳过训练，只做一次水印生成与检测演示。

### 2. 快速训练与评估

```bash
python quick_test.py
```

使用较少样本与轮数进行两阶段训练（生成侧重 → 协作），并做快速评估。

### 3. 完整训练与评估（含 PPL、攻击鲁棒性）

```bash
python test.py --mode train   # 完整训练 + 多阶段评估
python test.py --mode test    # 仅快速功能测试
```

训练会进行两阶段（Generation Agent → Collaborative），评估指标包括 TPR@1%、F1、检测准确率、困惑度、Word-S/30% 攻击下的 TPR 等。

### 4. 在代码中调用

```python
from Main import RLAWM, RLAWMConfig

config = RLAWMConfig(
    device='cuda' if torch.cuda.is_available() else 'cpu',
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

# 生成带水印文本
watermarked = rlawm.generate_watermarked_text("Your prompt here", max_new_tokens=100)

# 检测
result = rlawm.detect_watermark(watermarked, return_dict=True)
# result['is_watermarked'], result['z_score'], result['statistical_detection'], ...
```

## 主要参数说明（RLAWMConfig）

| 参数 | 含义 | 典型取值 |
|------|------|----------|
| `gamma` | 绿名单比例 | 0.5 |
| `hash_key` | 水印哈希种子 | 42 |
| `z_threshold` | 检测 z 分数阈值 | 2.0 |
| `prefix_length` | 上下文前缀长度（用于 green list） | 5 |
| `delta_min` / `delta_max` | 水印强度范围 | 0.5, 3.0 |
| `alpha` | 检测项在奖励中的权重 | 0.5 |
| `beta` | 质量项在奖励中的权重 | 0.5 |
| **稀疏动作空间** | | |
| `sparse_top_p` | 稀疏动作空间 \(V_t^{\text{sparse}}\) 的累计概率上界（top-p） | 0.9 |
| `tau_prob` | 进入稀疏动作空间的单 token 概率下界 | 0.0 |

## 可视化

`visualization/` 下脚本用于复现论文中的曲线与对比图，需先有相应实验结果数据（或使用脚本内示例数据）：

```bash
cd visualization
python fig_ab.py
python fig_task.py
python fig_length.py
python fig_ratio.py
```

## 许可证与引用

使用本项目时请遵守所使用基座模型（如 LLaMA）及数据集的许可协议。若论文或产品中使用本实现，欢迎注明本仓库。

## 常见问题

- **显存不足**：可减小 `max_new_tokens`、batch 或使用更小模型。
- **检测效果差**：适当增大 `delta_min`/`delta_max` 或训练更多轮；确保 `hash_key`、`gamma`、`prefix_length` 在训练与检测时一致。
- **数据路径**：未设置 `RLAWM_DATASET` 时，会使用项目根目录下的 `Dataset/processed_c4.json`；若文件不存在，`Main.py` 会退化为内置 dummy 数据。
