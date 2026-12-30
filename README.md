# TSWA · Tri-Stage Weighted Alignment

**[Diagnosing Order Dependence in Vision-Language Task-Progress Judgment with Equal-State Supervision](https://aclanthology.org/2026.findings-emnlp.792/)**

Can Wang, Xiaoda Yang, Xueyi Zhang, et al. · **Findings of EMNLP 2026**

[Paper (PDF)](https://aclanthology.org/2026.findings-emnlp.792.pdf) · [Download ECTR.zip (Google Drive)](https://drive.google.com/file/d/1G7xU4EUxpunrPvWCnfYnuBkJBbCqvl0a/view?usp=sharing) · [Training and evaluation](#training-and-evaluation) · [BibTeX](https://aclanthology.org/2026.findings-emnlp.792.bib)

**Can a vision-language model tell which image shows more progress toward a goal when the images change places?** For example, imagine a robot opening a refrigerator. One image shows the door closed and the other shows it open. The model should select the open door in either order. If both images show the same frame, it should answer `equal`.

The **Embodied Causal-Temporal Reasoning (ECTR)** dataset tests all three cases. **TSWA** trains a model to describe each state, compare the states under the task instruction, and decide which is closer to completion. This repository provides the Qwen2.5-VL implementation and scoring tools.

## Experiments

We compare zero-shot predictions with successive stages of LoRA fine-tuning on Qwen2.5-VL-7B-Instruct. The paper also examines what changes when we remove equal-state examples or give every response token the same weight during the final stage.

| Training stage | Backward ↑ | Forward ↑ | Equal ↑ | Overall ↑ | GAP ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 · Describe both states | 59.25 | 87.23 | 71.43 | 72.84 | 27.98 |
| 1 + 2 · Compare progress under the task goal | 72.41 | 79.44 | 87.68 | 78.77 | 7.03 |
| 1 + 2 + 3 · Full TSWA | **74.92** | 80.06 | **88.67** | **80.19** | **5.14** |

*Results from [Table 1 of the paper](https://aclanthology.org/2026.findings-emnlp.792.pdf#page=6). Accuracies are percentages. GAP is measured in percentage points. The downloadable split may differ from the original split, and these scores have not been verified with the current release.*

The largest change came during the comparison stage. Backward accuracy rose by 13.16 percentage points while forward accuracy fell by 7.79 points. The final stage improved both directions. Reporting accuracy alongside GAP matters because a model can perform equally poorly in both orders.

## ECTR dataset

[**Download ECTR.zip**](https://drive.google.com/file/d/1G7xU4EUxpunrPvWCnfYnuBkJBbCqvl0a/view?usp=sharing) · 8,995 examples · 3,848 JPEG images · 35 episode IDs

Each example contains two images, a task instruction, spatial descriptions, a comparison, and a final label. Forward examples put the later state in `img2`. Backward examples put it in `img1`. Equal examples show the same frame twice. Each episode ID belongs to a single split.

| Split | Episodes | Backward | Forward | Equal | Examples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 25 | 2,350 | 2,350 | 2,608 | 7,308 |
| Validation | 5 | 300 | 300 | 244 | 844 |
| Test | 5 | 319 | 321 | 203 | 843 |

The archive includes `train.json`, `val.json`, `test.json`, the images under `testset/`, and CSV files documenting the splits, pairs, and annotation sources. Some training pairs and explanations were generated programmatically and remain pending human review. See the archive README for details. Source imagery comes from [AgiBot World](https://github.com/OpenDriveLab/AgiBot-World). Please follow the source dataset’s license and attribution requirements.

### Scoring

- **Overall accuracy** counts correct answers across all 843 test queries. Unparseable answers count as errors.
- **Forward–backward gap (GAP)** is the absolute difference between forward and backward accuracies, computed before rounding.
- **Pairwise consistency (PC)** counts a pair only when both orders are correct. The denominator is 319 matched pairs. The two additional forward-only queries count toward forward and overall accuracy and are excluded from PC.
- **Equal prediction rate** measures how often the model answers `equal` on dynamic queries. The scorer reports separate counts for backward, forward, all dynamic, and paired queries.

## Training and evaluation

Use Python 3.11 or 3.12 and a BF16-capable GPU. Install a CUDA-compatible build of [PyTorch](https://pytorch.org/get-started/locally/) and matching torchvision first. Run the commands below from the repository root.

```bash
python -m pip install transformers==4.57.6 peft==0.17.1 "huggingface-hub>=0.34,<1" accelerate pillow numpy
python -m zipfile -e ECTR.zip data/ECTR
python data/ECTR/verify.py
```

The commands use the [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) model ID. You can also pass a local model directory. Keep the same base model and test split for both runs.

### 1. Evaluate the zero-shot baseline

```bash
python evaluate_pretrained_fixed.py --base_dir data/ECTR --base_model_path Qwen/Qwen2.5-VL-7B-Instruct --zero_shot --pairs_csv data/ECTR/pairs.csv --output_path results/zero_shot.json
```

### 2. Train the three stages

```bash
python train_mixed_3class_lora.py --base_dir data/ECTR --model_path Qwen/Qwen2.5-VL-7B-Instruct --output_dir runs/tswa
```

The default schedule runs for 3, 6, and 6 epochs at peak learning rates of `5e-5`, `3e-5`, and `1.5e-5`. The effective batch size is 128 on one GPU. Stage 1 supervises descriptions alone. Stage 2 supervises the full response. Stage 3 weights description, comparison, and answer content by **1, 3, and 10**, respectively.

### 3. Evaluate the trained adapter

```bash
python evaluate_pretrained_fixed.py --base_dir data/ECTR --base_model_path Qwen/Qwen2.5-VL-7B-Instruct --lora_path runs/tswa/weighted-cot --pairs_csv data/ECTR/pairs.csv --output_path results/tswa.json
```

Use `runs/tswa/spatial-details` or `runs/tswa/full-cot` to evaluate earlier stages. Choose a fresh output filename for each run. Each evaluation saves the raw responses, parsed labels, per-class counts, and aggregate metrics.

For the uniform-weight control, start from the same Stage 2 adapter and keep the Stage 3 training budget fixed.

```bash
python train_mixed_3class_lora.py --base_dir data/ECTR --model_path Qwen/Qwen2.5-VL-7B-Instruct --training_stage uniform --init_lora_path runs/tswa/full-cot --output_dir runs/control
```

To study equal-state supervision, add `--without_equal` to the three-stage training command and use a separate output directory.

## Citation

If you use ECTR or TSWA, please cite [Wang et al. (2026)](https://doi.org/10.18653/2026.findings-emnlp.792).

```bibtex
@inproceedings{wang-etal-2026-diagnosing-order,
  title = {Diagnosing Order Dependence in Vision-Language Task-Progress Judgment with Equal-State Supervision},
  author = {Wang, Can and Yang, Xiaoda and Zhang, Xueyi and Tang, Menglan and
            Xue, Jingyang and Gao, Shenzhou and Zhang, Jiahe and Geng, Xiaoran and
            Zhang, Jiangning and Yuan, Hongyu and Zhang, Peijian and Hu, Xiaobin and Lou, Jianwen},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year = {2026},
  pages = {16749--16773},
  publisher = {Association for Computational Linguistics},
  doi = {10.18653/2026.findings-emnlp.792},
  url = {https://aclanthology.org/2026.findings-emnlp.792/}
}
```
