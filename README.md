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
  <a href="#-leaderboard">Leaderboard</a> &nbsp;|&nbsp;
  <a href="#-benchmark-results">Benchmark Results</a> &nbsp;|&nbsp;
  <a href="docs/paper-2025/README.md">Paper Results</a> &nbsp;|&nbsp;
  <a href="#-citation">Citation</a>
</p>

</div>

<p align="center">
  <img src="Framework.png" alt="MMSS-Bench Framework" width="92%">
</p>

> [!TIP]
> **Standalone & Out-of-the-Box**: This repository embeds the full `semseg/` framework from [DELIVER](https://github.com/jamycheung/DELIVER) (with hard dependencies on `mmcv-full`, `timm`, and `fvcore` removed), paired with a unified evaluation CLI (`tools/evaluate.py`), deterministic seeding, multi-GPU DDP support, and automatic Markdown/CSV/JSON report exports.

## 🔥 News

- **[2026/12/27]** 🚀 MMSS-Bench v1.1.0 adds GeminiFusion and StitchFusion, automatic checkpoint verification, per-image noise and optional multi-seed evaluation. See the [latest results](#-leaderboard) and [reproduction settings](#nm-reproducibility).
- **[2026/12/25]** MMSS-Bench now includes the [DELIVER](https://github.com/jamycheung/DELIVER) framework, a unified evaluation CLI, distributed evaluation and Markdown, CSV and JSON reports.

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

- **Entire-Missing Modality (EMM)**: Zero out entire modalities and evaluate all 2<sup>N</sup> &minus; 1 non-empty subsets of available modalities. For four modalities, this includes the full-input baseline and 14 cases with one to three missing modalities.
- **Random-Missing Modality (RMM)**: Use the same 15 combinations on DELIVER. In each affected modality, independently zero each tensor element, including individual channel values, with probability *r* &isin; {0.75, 0.50, 0.25}.
- **Noisy Modality (NM)**: Apply salt-and-pepper noise to all modalities and Gaussian noise to non-event modalities. Report mIoU at low, medium and high noise levels.

For EMM and each RMM ratio, **mIoU<sup>Avg</sup>** gives every evaluated combination equal weight. **mIoU<sup>E</sup>** weights combinations by independent modality failure probability *p*, then normalizes the weights over the evaluated combinations. The all-modalities-failed case is excluded from both metrics.

</td>
<td width="37%" align="center" valign="middle">
  <img src="Works.png" alt="History of MMSS Methods" width="100%">
  <br>
  <sub><i>Evolution of MMSS methods.</i></sub>
</td>
</tr>
</table>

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

### 2. Prepare the dataset

Download the [DELIVER dataset](https://github.com/jamycheung/DELIVER) and preserve its directory structure. The default configuration expects the following folders:

```text
data/DELIVER/
├── img/
├── hha/        # HHA-encoded depth maps
├── event/
├── lidar/
└── semantic/
```

If the dataset is elsewhere, pass `--data-root /path/to/DELIVER` or edit `DATASET.ROOT` in [the DELIVER configuration](configs/deliver_rgbdel.yaml). Validation images should match `img/*/val/*/*.png` under the dataset root.

### 3. Run evaluation

Choose one command to evaluate **EMM, RMM and NM** on DELIVER with RGB, depth, event and LiDAR. For these B2 models, specifying `--model-name` without `--model-path` automatically downloads the official checkpoint, verifies its SHA-256 checksum and caches it in `output/DELIVER/`.

```bash
python tools/evaluate.py --model-name CMNeXt --mode all
python tools/evaluate.py --model-name GeminiFusion --mode all
python tools/evaluate.py --model-name StitchFusion --mode all
```

Reports are saved as Markdown, CSV and JSON in `output/DELIVER/mmss_bench_results/` by default. Use `--output-dir` to change the destination.

> 💡 **Offline or custom weights:** Add `--model-path /path/to/checkpoint.pth` to skip the download. Without `--model-name`, the CLI uses the model and checkpoint path from the configuration unless overridden.

#### NM reproducibility

We evaluated the three open models on all 2,005 DELIVER validation images at 1024 × 1024 with one GPU, batch size 4 and seed 3407. The [leaderboard](#-leaderboard) reports single-seed scores.

Noise is applied independently to each image before batched inference. Within each modality, salt uses the image maximum and pepper uses the minimum. Gaussian noise skips the event modality. Each noise level and rank has a separate CPU random stream. With sample order, resolution and world size fixed, changing the batch size preserves the noise draws.

```bash
python tools/evaluate.py --model-name CMNeXt --mode nm \
  --nm-seeds 3407 42 123 2024 2025 2026 1234 5678 8888 9999
```

> 💡 **Why ten seeds?** This optional run measures how sensitive the scores are to random noise. The JSON and CSV reports include each seed’s scores, the mean and the sample standard deviation for each noise level.

<details>
<summary><b>⚙️ Advanced Usage: Single Scenarios, Custom Subsets, Multi-GPU DDP & Legacy Scripts</b></summary>

#### Individual Scenarios & Custom Parameters

```bash
# Clean baseline only
python tools/evaluate.py --model-name CMNeXt --mode clean

# EMM only (with custom Bernoulli failure probabilities p)
python tools/evaluate.py --model-name CMNeXt --mode emm --failure-probs 0.2 0.1 0.05

# RMM only (evaluate r = 0.75, 0.5, 0.25 in one run)
python tools/evaluate.py --model-name CMNeXt --mode rmm --rmm-ratios 0.75 0.5 0.25 --seed 3407

# NM only (low / mid / high noise levels)
python tools/evaluate.py --model-name CMNeXt --mode nm --nm-levels low mid high

# Specific DELIVER weather / corner cases
python tools/evaluate.py --model-name CMNeXt --mode emm --cases cloud fog night rain sun

# Custom modality subset (requires a matching three-modality checkpoint)
python tools/evaluate.py --model-name CMNeXt --mode all --modals img depth event --model-path output/DELIVER/cmnext_b2_deliver_rgbde.pth
```

#### Multi-GPU DDP Acceleration

```bash
torchrun --nproc_per_node=4 tools/evaluate.py \
  --model-name CMNeXt \
  --mode all \
  --seed 3407
```

Under `torchrun`, each rank processes a shard with `DistributedSampler` and uses its own random stream. Confusion matrices are combined with `all_reduce`. For direct comparison with the leaderboard, use one GPU: distributed sampling can pad uneven shards with repeated images, and changing the world size changes the noise draws.

#### Backward-Compatible Entrypoints

The original validation scripts remain fully supported and accept all unified CLI flags:

```bash
python val_mm_EMM.py --model-name CMNeXt
python val_mm_RMM.py --model-name CMNeXt --rmm-ratios 0.25
python val_mm_NM.py --model-name CMNeXt --nm-levels low
```

</details>

<details>
<summary><b>📁 Repository Structure</b></summary>

```text
.
├── configs/                # DELIVER / KITTI-360 / NYU / MFNet / MCubeS / UrbanLF configs
├── mmss_bench/             # Modular robustness benchmark engine
│   ├── checkpoints.py      # Official model presets and checkpoint verification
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

<a name="leaderboard"></a>

## 🏆 Leaderboard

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
      <td align="center">v1.1.0</td>
      <td align="center">🥉 42.00</td>
      <td align="center">🥉 53.09</td>
      <td align="center">🥈 48.39</td>
      <td align="center">🥉 45.17</td>
      <td align="center">🥉 24.86</td>
      <td align="center">🥈 17.17</td>
      <td align="center"><strong>🥇 9.18</strong></td>
    </tr>
    <tr>
      <th>CMNeXt</th>
      <td align="center">v1.1.0</td>
      <td align="center">37.90</td>
      <td align="center">🥈 53.63</td>
      <td align="center">47.48</td>
      <td align="center">42.17</td>
      <td align="center"><strong>🥇 35.17</strong></td>
      <td align="center">🥉 16.45</td>
      <td align="center">2.32</td>
    </tr>
    <tr>
      <th>GeminiFusion</th>
      <td align="center">v1.1.0</td>
      <td align="center">37.07</td>
      <td align="center">49.74</td>
      <td align="center">42.43</td>
      <td align="center">39.80</td>
      <td align="center">5.53</td>
      <td align="center">4.14</td>
      <td align="center">3.30</td>
    </tr>
  </tbody>
</table>

> 💡 **v1.1.0** scores come from our [full validation runs](#nm-reproducibility). **Paper (2025)** scores come from the [original CVPRW 2025 results](docs/paper-2025/README.md).
>
> † **MAGIC and MAGIC++** were evaluated by their authors at our request. Their code and checkpoints are not publicly available, so we could not rerun them with v1.1.0. We retain their published scores for reference.

## 📈 Benchmark Results

These tables use the same scores as the [Leaderboard](#-leaderboard): v1.1.0 for CMNeXt, GeminiFusion and StitchFusion, and published scores for MAGIC and MAGIC++. [View the original paper tables](docs/paper-2025/README.md). **Bold** marks the best score for each setting.

<details>
<summary><b>Entire-Missing Modality (EMM)</b></summary>

| Model | mIoU<sup>Avg</sup><sub>EMM</sub> | mIoU<sup>E</sup><sub>EMM</sub> (*p* = 0.2) | mIoU<sup>E</sup><sub>EMM</sub> (*p* = 0.1) | mIoU<sup>E</sup><sub>EMM</sub> (*p* = 0.05) |
| :--- | :---: | :---: | :---: | :---: |
| CMNeXt | 37.90 | 54.45 | 60.40 | 63.37 |
| GeminiFusion | 37.07 | 54.33 | 60.62 | 63.77 |
| MAGIC | **44.97** | 58.66 | 62.68 | 64.47 |
| MAGIC++ | 44.85 | **59.18** | **63.52** | 65.50 |
| StitchFusion | 42.00 | 58.04 | 63.30 | **65.81** |

</details>

<details>
<summary><b>Random-Missing Modality (RMM)</b></summary>

| Ratio *r* | Model | mIoU<sup>Avg</sup><sub>RMM</sub> | mIoU<sup>E</sup><sub>RMM</sub> (*p* = 0.2) | mIoU<sup>E</sup><sub>RMM</sub> (*p* = 0.1) | mIoU<sup>E</sup><sub>RMM</sub> (*p* = 0.05) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0.75** | CMNeXt | 42.17 | 56.66 | 61.59 | 63.99 |
| **0.75** | GeminiFusion | 39.80 | 55.89 | 61.48 | 64.23 |
| **0.75** | MAGIC | 45.30 | 58.77 | 62.72 | 64.49 |
| **0.75** | MAGIC++ | **47.06** | **59.81** | 63.78 | 65.62 |
| **0.75** | StitchFusion | 45.17 | 59.45 | **64.02** | **66.18** |
| **0.50** | CMNeXt | 47.48 | 58.86 | 62.68 | 64.53 |
| **0.50** | GeminiFusion | 42.43 | 57.32 | 62.26 | 64.63 |
| **0.50** | MAGIC | 48.19 | 59.53 | 63.01 | 64.61 |
| **0.50** | MAGIC++ | **49.31** | 60.50 | 64.07 | 65.75 |
| **0.50** | StitchFusion | 48.39 | **60.62** | **64.57** | **66.44** |
| **0.25** | CMNeXt | 53.63 | 61.29 | 63.87 | 65.11 |
| **0.25** | GeminiFusion | 49.74 | 60.56 | 63.91 | 65.47 |
| **0.25** | MAGIC | 51.61 | 60.46 | 60.37 | 64.76 |
| **0.25** | MAGIC++ | **53.92** | 62.07 | 64.78 | 66.08 |
| **0.25** | StitchFusion | 53.09 | **62.32** | **65.36** | **66.82** |

</details>

<details>
<summary><b>Noisy Modality (NM)</b></summary>

| Model | Low (`d=0.05, σ=0.1`) | Mid (`d=0.10, σ=0.2`) | High (`d=0.20, σ=0.5`) |
| :--- | :---: | :---: | :---: |
| CMNeXt | **35.17** | 16.45 | 2.32 |
| GeminiFusion | 5.53 | 4.14 | 3.30 |
| MAGIC | 24.03 | 13.31 | 3.98 |
| MAGIC++ | 33.12 | **18.31** | 8.70 |
| StitchFusion | 24.86 | 17.17 | **9.18** |

<details>
<summary><b>📋 Per-Class NM Breakdown (25 DELIVER Classes)</b></summary>

| Class | CMNeXt Low | CMNeXt Mid | CMNeXt High | GeminiFusion Low | GeminiFusion Mid | GeminiFusion High | MAGIC Low | MAGIC Mid | MAGIC High | MAGIC++ Low | MAGIC++ Mid | MAGIC++ High | StitchFusion Low | StitchFusion Mid | StitchFusion High |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Building | 54.52 | 6.68 | 0.00 | 0.00 | 0.00 | 0.00 | 45.88 | 28.22 | 9.58 | 59.04 | 41.54 | 16.42 | 51.75 | 26.27 | 3.72 |
| Fence | 12.08 | 4.94 | 1.28 | 0.21 | 0.00 | 0.00 | 13.60 | 4.55 | 0.03 | 5.85 | 1.53 | 0.75 | 12.46 | 7.80 | 1.87 |
| Other | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 |
| Pedestrian | 32.49 | 15.11 | 0.14 | 0.16 | 0.00 | 0.00 | 16.38 | 6.99 | 0.12 | 24.32 | 16.54 | 6.15 | 17.37 | 9.73 | 2.08 |
| Pole | 45.41 | 25.07 | 4.22 | 6.74 | 0.21 | 0.00 | 12.60 | 2.70 | 0.02 | 26.05 | 13.46 | 5.06 | 14.81 | 6.15 | 1.34 |
| RoadLine | 43.97 | 18.98 | 1.21 | 0.01 | 0.00 | 0.00 | 54.38 | 37.39 | 15.12 | 62.53 | 48.58 | 30.57 | 49.04 | 35.52 | 21.93 |
| Road | 87.97 | 57.06 | 2.91 | 2.55 | 0.00 | 0.00 | 75.74 | 61.59 | 49.11 | 91.85 | 78.38 | 68.66 | 78.96 | 68.22 | 51.88 |
| SideWalk | 52.53 | 27.36 | 4.99 | 0.22 | 0.00 | 0.00 | 39.26 | 14.25 | 0.11 | 47.56 | 32.43 | 8.09 | 35.58 | 24.69 | 10.12 |
| Vegetation | 34.53 | 10.37 | 5.59 | 8.97 | 8.27 | 7.48 | 16.91 | 12.77 | 1.21 | 31.23 | 9.89 | 10.73 | 43.20 | 32.24 | 16.46 |
| Cars | 51.63 | 25.94 | 0.13 | 0.04 | 0.00 | 0.00 | 48.73 | 31.42 | 1.00 | 53.99 | 26.65 | 14.37 | 41.82 | 31.88 | 21.71 |
| Wall | 4.41 | 0.18 | 0.00 | 0.00 | 0.00 | 0.00 | 21.49 | 8.69 | 0.25 | 21.52 | 7.54 | 1.00 | 10.82 | 5.41 | 2.54 |
| TrafficSign | 25.20 | 5.46 | 0.03 | 0.13 | 0.00 | 0.00 | 9.94 | 5.90 | 2.31 | 15.88 | 6.84 | 0.60 | 10.42 | 4.24 | 0.92 |
| Sky | 95.42 | 47.71 | 7.81 | 97.63 | 94.19 | 74.91 | 41.01 | 17.97 | 10.22 | 75.31 | 9.84 | 1.18 | 89.08 | 76.64 | 40.68 |
| Ground | 2.49 | 0.41 | 0.00 | 0.00 | 0.00 | 0.00 | 1.75 | 0.80 | 0.00 | 0.64 | 1.21 | 0.69 | 0.60 | 0.58 | 0.15 |
| Bridge | 4.25 | 0.21 | 0.00 | 0.00 | 0.00 | 0.00 | 10.24 | 2.37 | 0.01 | 36.19 | 24.40 | 1.70 | 9.99 | 2.84 | 1.86 |
| RailTrack | 20.54 | 0.57 | 0.00 | 0.00 | 0.00 | 0.00 | 0.78 | 0.41 | 0.21 | 24.51 | 6.80 | 0.40 | 9.78 | 3.40 | 0.99 |
| GroundRail | 9.37 | 2.13 | 0.14 | 0.04 | 0.00 | 0.00 | 8.52 | 2.67 | 0.07 | 13.28 | 7.88 | 4.26 | 9.42 | 4.02 | 0.80 |
| TrafficLight | 47.97 | 26.32 | 3.05 | 3.34 | 0.01 | 0.00 | 25.87 | 8.20 | 0.90 | 46.87 | 24.93 | 3.52 | 27.99 | 10.14 | 1.54 |
| Static | 14.48 | 1.97 | 0.03 | 0.00 | 0.00 | 0.00 | 8.58 | 2.58 | 0.05 | 12.3 | 5.47 | 2.02 | 8.07 | 3.51 | 1.14 |
| Dynamic | 7.56 | 0.50 | 0.00 | 0.00 | 0.00 | 0.00 | 2.96 | 0.94 | 0 | 5.55 | 2.30 | 0.15 | 3.92 | 1.31 | 0.00 |
| Water | 33.09 | 19.61 | 2.22 | 6.55 | 0.00 | 0.00 | 5.14 | 2.97 | 0.34 | 3.90 | 1.79 | 0.49 | 0.06 | 0.04 | 0.00 |
| Terrain | 48.75 | 26.78 | 13.01 | 10.12 | 0.90 | 0.00 | 29.26 | 17.43 | 2.64 | 42.75 | 22.17 | 6.88 | 33.76 | 20.62 | 5.46 |
| TwoWheeler | 17.39 | 5.15 | 0.00 | 0.01 | 0.00 | 0.00 | 17.22 | 5.93 | 0 | 14.00 | 6.86 | 2.16 | 16.93 | 11.06 | 1.78 |
| Bus | 60.44 | 32.80 | 0.40 | 0.09 | 0.00 | 0.00 | 37.79 | 28.11 | 5.93 | 53.28 | 31.44 | 20.52 | 37.17 | 38.32 | 37.23 |
| Truck | 72.69 | 49.82 | 10.82 | 1.42 | 0.00 | 0.00 | 56.60 | 27.94 | 0.30 | 59.52 | 29.19 | 11.01 | 8.46 | 4.65 | 3.36 |
| **mIoU** | **35.17** | **16.45** | **2.32** | **5.53** | **4.14** | **3.30** | **24.03** | **13.31** | **3.98** | **33.12** | **18.31** | **8.70** | **24.86** | **17.17** | **9.18** |

</details>

</details>

## 📦 Model Availability & Checkpoints

The following B2 checkpoints support four-modality DELIVER evaluation. The GeminiFusion and StitchFusion adapters are for inference only.

- [CMNeXt weights](https://huggingface.co/InSAI-Lab/CMNeXt/tree/main/DELIVER).
- [GeminiFusion DeLiVER](https://github.com/JiaDingCN/GeminiFusion/tree/5a3a7237d1b3698cdd80b142e3d0b92395c71346) ([weights](https://github.com/JiaDingCN/GeminiFusion/releases/tag/DeLiVER_V2)): adapted the B2 ensemble for inference without timm or fvcore. The DeLiVER branch includes Apache-2.0; the [SegFormer-derived backbone](semseg/models/backbones/geminifusion_backbone.py) is subject to the [NVIDIA Source Code License](semseg/models/backbones/LICENSE-SegFormer.txt), **non-commercial research/evaluation only**.
- [StitchFusion](https://github.com/LiBingyu01/StitchFusion/tree/f04ecb75bd7391a047de47f5d3566bf249e2fdd7) ([weights](https://drive.google.com/drive/folders/1jfEMb7ZNaJyTGwbzE3EUpY9cdrae1EMs)): Apache-2.0. Adapted the RGBDEL variant from `stitchfusion_with_tips_you_can_copy.py` with shared MiT layers, pairwise adapters in stages 3–4 and sum fusion.

**MAGIC and MAGIC++** were not open source at the time of our study. We contacted the authors directly, and they ran the evaluations for us. We report their results for comparison only; we cannot distribute their implementations or checkpoints here.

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

## 📄 License

MMSS-Bench is released under the [Apache License 2.0](LICENSE). Third-party components retain their own terms. In particular, the [SegFormer-derived GeminiFusion backbone](semseg/models/backbones/geminifusion_backbone.py) is subject to the [NVIDIA Source Code License](semseg/models/backbones/LICENSE-SegFormer.txt) and is restricted to non-commercial research and evaluation. Consult the original providers for dataset and checkpoint terms.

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
