<div align="center">

<h1>Benchmarking Multi-modal Semantic Segmentation under Sensor Failures:<br>Missing and Noisy Modality Robustness</h1>

<p>
  <strong>Chenfei Liao</strong><sup>1,*</sup>,
  <strong>Kaiyu Lei</strong><sup>2,*</sup>,
  <strong>Xu Zheng</strong><sup>1,3,&dagger;</sup>,
  <strong>Junha Moon</strong><sup>1</sup>,
  <strong>Zhixiong Wang</strong><sup>1</sup>,<br>
  <strong>Yixuan Wang</strong><sup>1</sup>,
  <strong>Danda Pani Paudel</strong><sup>3</sup>,
  <strong>Luc Van Gool</strong><sup>3</sup>,
  <strong>Xuming Hu</strong><sup>1,4,&ddagger;</sup>
</p>

<p>
  <sup>1</sup>HKUST(GZ) &nbsp;&middot;&nbsp;
  <sup>2</sup>XJTU &nbsp;&middot;&nbsp;
  <sup>3</sup>INSAIT, Sofia University &ldquo;St. Kliment Ohridski&rdquo; &nbsp;&middot;&nbsp;
  <sup>4</sup>CSE, HKUST<br>
  <sub><sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Project lead &nbsp;&middot;&nbsp; <sup>&ddagger;</sup>Corresponding author</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2503.18445"><img src="https://img.shields.io/badge/arXiv-2503.18445-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://openaccess.thecvf.com/content/CVPR2025W/TMM-OpenWorld/html/Liao_Benchmarking_Multi-modal_Semantic_Segmentation_under_Sensor_Failures_Missing_and_Noisy_CVPRW_2025_paper.html"><img src="https://img.shields.io/badge/CVPRW%202025-Best%20Paper%20Award-D4AF37?style=for-the-badge" alt="CVPRW 2025 Best Paper Award"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2F6DB5?style=for-the-badge" alt="License"></a>
</p>

<p>
  <a href="#-news">News</a> &nbsp;|&nbsp;
  <a href="#-overview">Overview</a> &nbsp;|&nbsp;
  <a href="#-quick-start">Quick Start</a> &nbsp;|&nbsp;
  <a href="#leaderboard">Leaderboard</a> &nbsp;|&nbsp;
  <a href="#-benchmark-results">Benchmark Results</a> &nbsp;|&nbsp;
  <a href="#-citation">Citation</a>
</p>

</div>

<p align="center">
  <img src="Framework.png" alt="MMSS-Bench Framework" width="92%">
</p>

> [!TIP]
> **Standalone & Out-of-the-Box**: This repository embeds the full `semseg/` framework from [DELIVER](https://github.com/jamycheung/DELIVER) (with hard dependencies on `mmcv-full`, `timm`, and `fvcore` removed), paired with a unified evaluation CLI (`tools/evaluate.py`), deterministic seeding, multi-GPU DDP support, and automatic Markdown/CSV/JSON report exports.

## 🔥 News

- **[2026/12/27]** 💡 Pick a model and go! v1.1 adds GeminiFusion and StitchFusion, verified checkpoint downloads, and optional multi-seed NM reports. See [what changed in NM](#nm-reproducibility) before comparing scores.

- **[2026/12/25]** Long time no see! We updated this repository into an **out-of-the-box standalone benchmark** by fully integrating the [DELIVER](https://github.com/jamycheung/DELIVER) framework (`semseg/`) — no external repo cloning or manual file replacement required! Added a unified CLI (`tools/evaluate.py`), modular robustness engine (`mmss_bench/`), deterministic seeding, multi-GPU DDP evaluation, and automatic Markdown/CSV/JSON report exports. Thanks to Gemini Neon!
- **[2025/06/16]** 🏆 Our paper won the **Best Paper Award** (Top 1) at CVPR 2025 Workshop: TMM-OpenWorld!
- **[2025/04/09]** 🎉 Selected as an **Oral** presentation (Top 6 papers)!
- **[2025/04/03]** Paper accepted to **CVPR 2025 Workshop: TMM-OpenWorld**.
- **[2025/03/25]** Paper released on [arXiv](https://arxiv.org/abs/2503.18445) alongside the initial codebase.

## 📖 Overview

<table>
<tr>
<td width="63%" valign="top">

Multi-modal semantic segmentation (MMSS) overcomes the limitations of single-modality perception by fusing complementary sensor signals. However, real-world deployment faces severe sensor degradation, missing modalities, and noise.

**MMSS-Bench** provides a standardized benchmark to evaluate MMSS robustness across three sensor-failure scenarios:

- **Entire-Missing Modality (`EMM`)**: Complete dropout of one or more sensor modalities across all 2<sup>N</sup> &minus; 1 non-empty combinations, measured by **mIoU<sup>Avg</sup><sub>EMM</sub>** and **mIoU<sup>E</sup><sub>EMM</sub>**.
- **Random-Missing Modality (`RMM`)**: Random pixel-level dropout at ratios *r* &isin; {0.75, 0.50, 0.25} across missing combinations, measured by **mIoU<sup>Avg</sup><sub>RMM</sub>** and **mIoU<sup>E</sup><sub>RMM</sub>**.
- **Noisy Modality (`NM`)**: Salt-and-pepper noise on all modalities plus Gaussian noise on non-event modalities at `low` / `mid` / `high` levels, measured by **mIoU<sub>NM</sub>**.

Modality failure is modeled probabilistically under two conditions:
1. **Uniform probability** across all damaged combinations (**mIoU<sup>Avg</sup>**).
2. **Independent Bernoulli failure** per modality with failure probability *p* (**mIoU<sup>E</sup>**).

</td>
<td width="37%" align="center" valign="middle">
  <img src="Works.png" alt="History of MMSS Methods" width="100%">
  <br>
  <sub><i>Evolution of MMSS methods.</i></sub>
</td>
</tr>
</table>

## Model availability

**MAGIC and MAGIC++** were not open source at the time of our study. We contacted the authors directly, and they ran the evaluations for us. We report their results for comparison only; we cannot distribute their implementations or checkpoints here.

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/Chenfei-Liao/Multi-Modal-Semantic-Segmentation-Robustness-Benchmark.git
cd Multi-Modal-Semantic-Segmentation-Robustness-Benchmark

# Option A: Conda (recommended)
conda env create -f environment.yaml
conda activate mmss-bench

# Option B: pip (install PyTorch matching your CUDA version first if needed)
pip install -r requirements.txt

# Optional: install as an editable package to enable the `mmss-bench` command
pip install -e . --no-deps
```

### 2. Data & Checkpoint Preparation

Prepare the [DELIVER](https://github.com/jamycheung/DELIVER) dataset (or KITTI-360 / NYU / MFNet / UrbanLF / MCubeS) and model weights, then either update `configs/deliver_rgbdel.yaml` or pass `--data-root` and `--model-path` directly via CLI:

```text
data/DELIVER/
├── img/
├── hha/        # HHA-encoded depth maps
├── event/
├── lidar/
└── semantic/
```

### 3. Run Evaluation

For **DELIVER RGB + Depth + Event + LiDAR** evaluation, select `CMNeXt`, `GeminiFusion` or `StitchFusion` with `--model-name`. No external source checkout or encoder initialization is required. With an explicit model selection and no `--model-path`, we download the official B2 checkpoint on first use, verify SHA-256 and cache it in `output/DELIVER/`. Pass `--model-path` for offline or custom weights. The new adapters are for evaluation, not training.

```bash
python tools/evaluate.py --model-name GeminiFusion --mode clean nm
python tools/evaluate.py --model-name StitchFusion --mode clean nm

# Repeat only NM. Reports include means, sample SD, and individual scores (JSON/CSV).
python tools/evaluate.py --model-name CMNeXt --mode nm \
  --nm-seeds 3407 42 123 2024 2025 2026 1234 5678 8888 9999
```

> 💡 **Why ten seeds?** This optional run lets you report the mean and sample standard deviation for a more rigorous comparison. In our ten-seed DELIVER experiments with batch-level noise (batch size 4), seed choice had little effect: the sample standard deviation was below 0.06 mIoU percentage points for all three models and all three noise levels.

#### NM reproducibility

> 💡 **One seed is enough to get started.** The default is `--seed 3407`. For our DELIVER checks we used 1024×1024, batch size 4, one GPU and the full validation split. A multi-seed mean is a separate estimate, not a replacement for the published score.

**Per-image noise, batched inference.** By default (`--noise-scope sample`), v1.1 applies noise independently to each image. Salt and pepper use the minimum and maximum of that image within each modality, so other images in the batch cannot change those values. Gaussian noise skips the event modality. The model still processes images in batches for efficiency.

Each noise level and rank uses a separate CPU random stream. With sample order, resolution and world size fixed, changing the batch size preserves the noise draws. Reports record the noise scope. The [Leaderboard](#leaderboard) retains the published scores; reruns may differ slightly.

<details>
<summary>Reproduce the v1.0 standalone NM evaluation</summary>

Use `--noise-scope batch` for the previous standalone implementation, including the ten-seed experiment above. It draws noise on the input device and uses extrema across the batch. Keep the batch size, world size and noise-level order fixed.

```bash
# Replay the previous standalone NM protocol
python tools/evaluate.py --model-name CMNeXt --mode nm --noise-scope batch
```

</details>

Sources and licenses:

- [CMNeXt weights](https://huggingface.co/InSAI-Lab/CMNeXt/tree/main/DELIVER).
- [GeminiFusion DeLiVER](https://github.com/JiaDingCN/GeminiFusion/tree/5a3a7237d1b3698cdd80b142e3d0b92395c71346) ([weights](https://github.com/JiaDingCN/GeminiFusion/releases/tag/DeLiVER_V2)): adapted the B2 ensemble for inference without timm or fvcore. The DeLiVER branch includes Apache-2.0; the [SegFormer-derived backbone](semseg/models/backbones/geminifusion_backbone.py) is subject to the [NVIDIA Source Code License](semseg/models/backbones/LICENSE-SegFormer.txt), **non-commercial research/evaluation only**.
- [StitchFusion](https://github.com/LiBingyu01/StitchFusion/tree/f04ecb75bd7391a047de47f5d3566bf249e2fdd7) ([weights](https://drive.google.com/drive/folders/1jfEMb7ZNaJyTGwbzE3EUpY9cdrae1EMs)): Apache-2.0. Adapted the RGBDEL variant from `stitchfusion_with_tips_you_can_copy.py` with shared MiT layers, pairwise adapters in stages 3–4 and sum fusion.

Evaluate **EMM**, **RMM**, and **NM** in a single command with automatic **Markdown / CSV / JSON** report generation:

```bash
python tools/evaluate.py \
  --cfg configs/deliver_rgbdel.yaml \
  --model-name CMNeXt \
  --data-root data/DELIVER \
  --mode all \
  --seed 3407 \
  --output-dir results/cmnext_b2
```

<details>
<summary><b>⚙️ Advanced Usage: Single Scenarios, Custom Subsets, Multi-GPU DDP & Legacy Scripts</b></summary>

#### Individual Scenarios & Custom Parameters

```bash
# Clean baseline only
python tools/evaluate.py --cfg configs/deliver_rgbdel.yaml --mode clean

# EMM only (with custom Bernoulli failure probabilities p)
python tools/evaluate.py --cfg configs/deliver_rgbdel.yaml --mode emm --failure-probs 0.2 0.1 0.05

# RMM only (evaluate r = 0.75, 0.5, 0.25 in one run)
python tools/evaluate.py --cfg configs/deliver_rgbdel.yaml --mode rmm --rmm-ratios 0.75 0.5 0.25 --seed 3407

# NM only (low / mid / high noise levels)
python tools/evaluate.py --cfg configs/deliver_rgbdel.yaml --mode nm --nm-levels low mid high

# Specific DELIVER weather / corner cases
python tools/evaluate.py --cfg configs/deliver_rgbdel.yaml --mode emm --cases cloud fog night rain sun

# Custom modality subset
python tools/evaluate.py --cfg configs/deliver_rgbdel.yaml --mode all --modals img depth event --model-path output/DELIVER/cmnext_b2_deliver_rgbde.pth
```

#### Multi-GPU DDP Acceleration

```bash
torchrun --nproc_per_node=4 tools/evaluate.py \
  --cfg configs/deliver_rgbdel.yaml \
  --model-name CMNeXt \
  --mode all \
  --seed 3407
```

DDP is auto-detected under `torchrun` / SLURM, uses `DistributedSampler`, uses rank-specific random streams, and synchronizes confusion matrices via `all_reduce`.

#### Backward-Compatible Entrypoints

The original validation scripts remain fully supported and accept all unified CLI flags:

```bash
python val_mm_EMM.py --cfg configs/deliver_rgbdel.yaml
python val_mm_RMM.py --cfg configs/deliver_rgbdel.yaml --rmm-ratios 0.25
python val_mm_NM.py  --cfg configs/deliver_rgbdel.yaml --nm-levels low
```

</details>

<details>
<summary><b>📁 Repository Structure</b></summary>

```text
.
├── configs/                # DELIVER / KITTI-360 / NYU / MFNet / MCubeS / UrbanLF configs
├── mmss_bench/             # Modular robustness benchmark engine
│   ├── perturbations.py    # EMM, RMM, and NM (S&P + Gaussian) perturbations
│   ├── metrics_summary.py  # Uniform average & Bernoulli expectation calculators
│   ├── evaluator.py        # Unified RobustnessEvaluator with DDP & seeding
│   ├── reporting.py        # Markdown, CSV, and JSON report exporters
│   └── cli.py              # Unified CLI parser and runner
├── semseg/                 # Embedded DELIVER datasets, models (CMX/CMNeXt/GeminiFusion/StitchFusion), and metrics
├── tools/
│   ├── evaluate.py         # Recommended unified evaluation CLI
│   ├── train_mm.py         # Multi-modal training script (from DELIVER)
│   ├── val_mm.py           # Standard clean validation script (from DELIVER)
│   └── infer_mm.py         # Inference script (from DELIVER)
├── val_mm_EMM.py           # Backward-compatible EMM entrypoint
├── val_mm_RMM.py           # Backward-compatible RMM entrypoint
├── val_mm_NM.py            # Backward-compatible NM entrypoint
├── requirements.txt        # Clean pip dependencies
├── environment.yaml        # Conda environment specification
└── pyproject.toml          # Editable package & `mmss-bench` console script config
```

</details>

## Leaderboard

**DELIVER validation set** &middot; **MiT-B2** &middot; mIoU (%) &uarr;

Medals show the top three methods in each column. EMM and RMM scores are averages across modality combinations. Rows are sorted by EMM average.

<table>
  <thead>
    <tr>
      <th rowspan="2">Method</th>
      <th rowspan="2">Eval. version</th>
      <th>EMM</th>
      <th colspan="3">RMM &middot; Missing ratio</th>
      <th colspan="3">NM &middot; Noise level</th>
    </tr>
    <tr>
      <th>Avg</th>
      <th>25%</th><th>50%</th><th>75%</th>
      <th>Low</th><th>Mid</th><th>High</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>MAGIC†</th>
      <td align="center">Paper (2025)</td>
      <td align="center"><strong>🥇 44.97</strong></td>
      <td align="center">51.61</td>
      <td align="center">🥉 48.19</td>
      <td align="center">🥈 45.30</td>
      <td align="center">24.03</td>
      <td align="center">13.31</td>
      <td align="center">🥉 3.98</td>
    </tr>
    <tr>
      <th>MAGIC++†</th>
      <td align="center">Paper (2025)</td>
      <td align="center">🥈 44.85</td>
      <td align="center"><strong>🥇 53.92</strong></td>
      <td align="center"><strong>🥇 49.31</strong></td>
      <td align="center"><strong>🥇 47.06</strong></td>
      <td align="center">🥈 33.12</td>
      <td align="center"><strong>🥇 18.31</strong></td>
      <td align="center">🥈 8.70</td>
    </tr>
    <tr>
      <th>StitchFusion</th>
      <td align="center">Paper (2025)</td>
      <td align="center">🥉 41.98</td>
      <td align="center">🥉 53.10</td>
      <td align="center">🥈 48.33</td>
      <td align="center">🥉 45.16</td>
      <td align="center">🥉 24.91</td>
      <td align="center">🥈 17.11</td>
      <td align="center"><strong>🥇 9.25</strong></td>
    </tr>
    <tr>
      <th>CMNeXt</th>
      <td align="center">Paper (2025)</td>
      <td align="center">37.90</td>
      <td align="center">🥈 53.61</td>
      <td align="center">47.49</td>
      <td align="center">42.17</td>
      <td align="center"><strong>🥇 35.23</strong></td>
      <td align="center">🥉 16.37</td>
      <td align="center">2.31</td>
    </tr>
    <tr>
      <th>GeminiFusion</th>
      <td align="center">Paper (2025)</td>
      <td align="center">37.07</td>
      <td align="center">49.74</td>
      <td align="center">42.41</td>
      <td align="center">39.78</td>
      <td align="center">5.52</td>
      <td align="center">4.14</td>
      <td align="center">3.30</td>
    </tr>
  </tbody>
</table>

> 💡 **Eval. version** identifies the source of the scores. **Paper (2025)** denotes the original published results, not a run of the standalone benchmark. For new evaluations, record the release used (e.g., `v1.1.0`) and note any non-default [NM settings](#nm-reproducibility).
>
> † **MAGIC and MAGIC++** were evaluated by their authors at our request. Their code and checkpoints are not publicly available, so we could not rerun them with v1.1.0. We retain their published scores for reference.

## 📈 Benchmark Results

Expand a scenario to see all settings from the original paper. **Bold** marks the best score for each setting.

<details>
<summary><b>Entire-Missing Modality (EMM)</b></summary>

| Model | mIoU<sup>Avg</sup><sub>EMM</sub> | mIoU<sup>E</sup><sub>EMM</sub> (*p* = 0.2) | mIoU<sup>E</sup><sub>EMM</sub> (*p* = 0.1) | mIoU<sup>E</sup><sub>EMM</sub> (*p* = 0.05) |
| :--- | :---: | :---: | :---: | :---: |
| CMNeXt | 37.90 | 54.46 | 60.41 | 63.38 |
| GeminiFusion | 37.07 | 54.33 | 60.62 | 63.77 |
| MAGIC | **44.97** | 58.66 | 62.68 | 64.47 |
| MAGIC++ | 44.85 | **59.18** | **63.52** | 65.50 |
| StitchFusion | 41.98 | 58.02 | 63.29 | **65.80** |

</details>

<details>
<summary><b>Random-Missing Modality (RMM)</b></summary>

| Ratio *r* | Model | mIoU<sup>Avg</sup><sub>RMM</sub> | mIoU<sup>E</sup><sub>RMM</sub> (*p* = 0.2) | mIoU<sup>E</sup><sub>RMM</sub> (*p* = 0.1) | mIoU<sup>E</sup><sub>RMM</sub> (*p* = 0.05) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0.75** | CMNeXt | 42.17 | 56.66 | 61.60 | 63.99 |
| **0.75** | GeminiFusion | 39.78 | 55.88 | 61.47 | 64.22 |
| **0.75** | MAGIC | 45.30 | 58.77 | 62.72 | 64.49 |
| **0.75** | MAGIC++ | **47.06** | **59.81** | 63.78 | 65.62 |
| **0.75** | StitchFusion | 45.16 | 59.44 | **64.02** | **66.17** |
| **0.50** | CMNeXt | 47.49 | 58.85 | 62.68 | 64.53 |
| **0.50** | GeminiFusion | 42.41 | 57.30 | 62.25 | 64.62 |
| **0.50** | MAGIC | 48.19 | 59.53 | 63.01 | 64.61 |
| **0.50** | MAGIC++ | **49.31** | 60.50 | 64.07 | 65.75 |
| **0.50** | StitchFusion | 48.33 | **60.58** | **64.53** | **66.41** |
| **0.25** | CMNeXt | 53.61 | 61.28 | 63.86 | 65.11 |
| **0.25** | GeminiFusion | 49.74 | 60.55 | 63.91 | 65.46 |
| **0.25** | MAGIC | 51.61 | 60.46 | 60.37 | 64.76 |
| **0.25** | MAGIC++ | **53.92** | 62.07 | 64.78 | 66.08 |
| **0.25** | StitchFusion | 53.10 | **62.34** | **65.39** | **66.85** |

</details>

<details>
<summary><b>Noisy Modality (NM)</b></summary>

| Model | Low (`d=0.05, σ=0.1`) | Mid (`d=0.10, σ=0.2`) | High (`d=0.20, σ=0.5`) |
| :--- | :---: | :---: | :---: |
| CMNeXt | **35.23** | 16.37 | 2.31 |
| GeminiFusion | 5.52 | 4.14 | 3.30 |
| MAGIC | 24.03 | 13.31 | 3.98 |
| MAGIC++ | 33.12 | **18.31** | 8.70 |
| StitchFusion | 24.91 | 17.11 | **9.25** |

<details>
<summary><b>📋 Per-Class NM Breakdown (25 DELIVER Classes)</b></summary>

| Class | CMNeXt Low | CMNeXt Mid | CMNeXt High | GeminiFusion Low | GeminiFusion Mid | GeminiFusion High | MAGIC Low | MAGIC Mid | MAGIC High | MAGIC++ Low | MAGIC++ Mid | MAGIC++ High | StitchFusion Low | StitchFusion Mid | StitchFusion High |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Building | 54.46 | 6.39 | 0 | 0 | 0 | 0 | 45.88 | 28.22 | 9.58 | 59.04 | 41.54 | 16.42 | 51.72 | 26.35 | 3.84 |
| Fence | 12.11 | 4.88 | 1.27 | 0.21 | 0 | 0 | 13.60 | 4.55 | 0.03 | 5.85 | 1.53 | 0.75 | 12.48 | 7.90 | 1.91 |
| Other | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Pedestrian | 32.85 | 14.10 | 0.07 | 0.14 | 0 | 0 | 16.38 | 6.99 | 0.12 | 24.32 | 16.54 | 6.15 | 17.38 | 9.43 | 2.17 |
| Pole | 45.34 | 24.70 | 4.29 | 6.74 | 0.21 | 0 | 12.60 | 2.70 | 0.02 | 26.05 | 13.46 | 5.06 | 14.84 | 6.17 | 1.32 |
| RoadLine | 43.74 | 18.88 | 1.25 | 0.01 | 0 | 0 | 54.38 | 37.39 | 15.12 | 62.53 | 48.58 | 30.57 | 48.90 | 35.49 | 22.21 |
| Road | 87.94 | 56.83 | 3.00 | 2.54 | 0 | 0 | 75.74 | 61.59 | 49.11 | 91.85 | 78.38 | 68.66 | 79.10 | 68.19 | 51.83 |
| SideWalk | 52.54 | 27.61 | 5.11 | 0.23 | 0 | 0 | 39.26 | 14.25 | 0.11 | 47.56 | 32.43 | 8.09 | 35.57 | 24.91 | 10.31 |
| Vegetation | 34.46 | 10.34 | 5.60 | 8.96 | 8.27 | 7.48 | 16.91 | 12.77 | 1.21 | 31.23 | 9.89 | 10.73 | 43.20 | 32.35 | 16.84 |
| Cars | 51.99 | 26.13 | 0.14 | 0.04 | 0 | 0 | 48.73 | 31.42 | 1.00 | 53.99 | 26.65 | 14.37 | 41.69 | 31.69 | 21.36 |
| Wall | 4.72 | 0.15 | 0.01 | 0 | 0 | 0 | 21.49 | 8.69 | 0.25 | 21.52 | 7.54 | 1.00 | 10.83 | 4.80 | 2.42 |
| TrafficSign | 27.39 | 6.22 | 0.04 | 0.01 | 0 | 0 | 9.94 | 5.90 | 2.31 | 15.88 | 6.84 | 0.60 | 10.31 | 4.33 | 0.70 |
| Sky | 95.43 | 47.66 | 7.81 | 97.65 | 94.17 | 74.96 | 41.01 | 17.97 | 10.22 | 75.31 | 9.84 | 1.18 | 89.21 | 76.61 | 40.11 |
| Ground | 2.17 | 0.39 | 0 | 0 | 0 | 0 | 1.75 | 0.80 | 0.00 | 0.64 | 1.21 | 0.69 | 0.74 | 0.76 | 0.21 |
| Bridge | 4.03 | 0.23 | 0 | 0 | 0 | 0 | 10.24 | 2.37 | 0.01 | 36.19 | 24.40 | 1.70 | 11.07 | 2.50 | 2.15 |
| RailTrack | 20.78 | 0.39 | 0 | 0 | 0 | 0 | 0.78 | 0.41 | 0.21 | 24.51 | 6.80 | 0.40 | 10.81 | 3.36 | 1.47 |
| GroundRail | 9.39 | 2.08 | 0.13 | 0.04 | 0 | 0 | 8.52 | 2.67 | 0.07 | 13.28 | 7.88 | 4.26 | 9.26 | 4.01 | 0.88 |
| TrafficLight | 48.61 | 25.85 | 2.93 | 3.42 | 0.01 | 0 | 25.87 | 8.20 | 0.90 | 46.87 | 24.93 | 3.52 | 27.99 | 9.90 | 1.60 |
| Static | 14.51 | 1.94 | 0.01 | 0 | 0 | 0 | 8.58 | 2.58 | 0.05 | 12.3 | 5.47 | 2.02 | 8.35 | 3.72 | 1.16 |
| Dynamic | 5.71 | 0.64 | 0 | 0 | 0 | 0 | 2.96 | 0.94 | 0 | 5.55 | 2.30 | 0.15 | 3.87 | 0.94 | 0 |
| Water | 33.43 | 19.92 | 2.13 | 6.35 | 0 | 0 | 5.14 | 2.97 | 0.34 | 3.90 | 1.79 | 0.49 | 0.05 | 0.01 | 0 |
| Terrain | 48.80 | 26.52 | 13.12 | 10.06 | 0.88 | 0 | 29.26 | 17.43 | 2.64 | 42.75 | 22.17 | 6.88 | 33.76 | 20.54 | 5.45 |
| TwoWheeler | 17.54 | 5.40 | 0 | 0 | 0 | 0 | 17.22 | 5.93 | 0 | 14.00 | 6.86 | 2.16 | 16.78 | 10.82 | 1.49 |
| Bus | 60.42 | 32.25 | 0.39 | 0.18 | 0 | 0 | 37.79 | 28.11 | 5.93 | 53.28 | 31.44 | 20.52 | 36.69 | 38.30 | 38.37 |
| Truck | 72.42 | 49.64 | 10.45 | 1.49 | 0 | 0 | 56.60 | 27.94 | 0.30 | 59.52 | 29.19 | 11.01 | 8.20 | 4.76 | 3.40 |
| **mIoU** | **35.23** | **16.37** | **2.31** | **5.52** | **4.14** | **3.30** | **24.03** | **13.31** | **3.98** | **33.12** | **18.31** | **8.70** | **24.91** | **17.11** | **9.25** |

</details>

</details>

## Works Using MMSS-Bench

The following papers report results under all three MMSS-Bench scenarios (EMM, RMM, and NM):

- **RobustSeg** (Tan et al., CVPR 2026): [Towards Robust Multi-Modal Semantic Segmentation with Teacher-Student Framework and Hybrid Prototype Distillation](https://openaccess.thecvf.com/content/CVPR2026/html/Tan_Towards_Robust_Multi-Modal_Semantic_Segmentation_with_Teacher-Student_Framework_and_Hybrid_CVPR_2026_paper.html). Table 1 covers DeLiVER, MUSES, and MCubeS. See also the [RMMSS preprint](https://arxiv.org/abs/2505.12861v2).
- **EQUISeg** (Tan et al., arXiv 2025): [Robust Multimodal Semantic Segmentation with Balanced Modality Contributions](https://arxiv.org/html/2509.24505). Table 1 reports average and expected mIoU for EMM and RMM, plus results at two noise levels, on DeLiVER and MUSES.

## 📚 Citation

If you find this benchmark or paper helpful, please consider citing our work:

```bibtex
@inproceedings{liao2025benchmarking,
  title={Benchmarking multi-modal semantic segmentation under sensor failures: Missing and noisy modality robustness},
  author={Liao, Chenfei and Lei, Kaiyu and Zheng, Xu and Moon, Junha and Wang, Zhixiong and Wang, Yixuan and Paudel, Danda Pani and Van Gool, Luc and Hu, Xuming},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  pages={1576--1586},
  year={2025}
}
```

## 🙏 Contact & Acknowledgements

- **Contact**: `lcfgreat624@gmail.com` / `cliao127@connect.hkust-gz.edu.cn`
- **Acknowledgements**: Built upon [DELIVER](https://github.com/jamycheung/DELIVER) (Apache-2.0 License).

## ⭐ Star History

<a href="https://www.star-history.com/#Chenfei-Liao/Multi-Modal-Semantic-Segmentation-Robustness-Benchmark&type=date&logscale&legend=top-left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Chenfei-Liao/Multi-Modal-Semantic-Segmentation-Robustness-Benchmark&type=date&theme=dark&logscale&legend=top-left" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Chenfei-Liao/Multi-Modal-Semantic-Segmentation-Robustness-Benchmark&type=date&theme=light&logscale&legend=top-left" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=Chenfei-Liao/Multi-Modal-Semantic-Segmentation-Robustness-Benchmark&type=date&logscale&legend=top-left" />
  </picture>
</a>
