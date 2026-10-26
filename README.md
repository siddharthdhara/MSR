# Marking the Referent Backfires

### Visual Markers Disrupt Small-Referent Answers in Vision–Language Models

Research code and manuscript artifacts for studying when boxes, arrows, and other visual markers make vision–language models (VLMs) answer incorrectly about the objects they point to.

[Paper](paper/main.pdf) · [Supplement](paper/supplement.pdf) · [Checkpoint setup](CHECKPOINTS.md) · [Hugging Face weights](https://huggingface.co/siddharthdhara17/msr)

## Overview

Visual markers are often used to direct a VLM's attention to a target. This project tests whether that intervention helps when the target is small. The experiments compare unmarked images with non-occluding boxes, arrows, text coordinates, and paired clean/marked views, while keeping the underlying question and target fixed.

The manuscript reports:

- **Marker interference:** even a box that does not cover the target can disrupt answers about a small referent.
- **Size dependence:** target size relative to vision-token cells predicts vulnerability across the studied models.
- **Localized sensitivity:** activation patching identifies sensitivity around the target's visual tokens. Decodable colour features remain, so this does not establish literal feature loss.
- **Model-specific remedies:** coordinates, larger marker gaps, arrows, and dual views have different effects across model families. The repository includes calibrated routing policies evaluated on held-out scenes.
- **Real-image evaluation:** marker-transfer studies use V*Bench, TreeBench, and COCO-SmallColor, alongside a separate audit of published visual-search methods.

See the paper for effect sizes, statistical tests, and qualifications. The internal package name, `ads`, comes from the project's original **Adversarial Decision Sufficiency (ADS-VLM)** framing.

## What is included

| Path | Contents |
| --- | --- |
| [`ads/scene_graph/`](ads/scene_graph/) | Synthetic scene generation, predicates, and rendering |
| [`ads/models/`](ads/models/) | VLM wrappers, baseline runners, and licensed vendored implementations |
| [`ads/calibrated_policy.py`](ads/calibrated_policy.py) | Model-specific intervention routing |
| [`ads/risk_constrained_policy.py`](ads/risk_constrained_policy.py) | Paired-uplift intervention selection |
| [`scripts/`](scripts/) | Experiment runners, statistical analysis, and artifact generation |
| [`results/aggregated/`](results/aggregated/) | Recorded analysis summaries in JSON |
| [`results/tables/`](results/tables/) | Generated LaTeX tables |
| [`results/raw/`](results/raw/) | Selected tracked outputs from earlier experiments |
| [`experiments/`](experiments/) | Experiment matrix and manifests |
| [`paper/`](paper/) | LaTeX source, figures, and compiled paper/supplement |
| [`overleaf_upload/`](overleaf_upload/) | Prepared manuscript upload artifacts |
| [`tests/unit/`](tests/unit/) | Tests for scene semantics, geometry, and routing policies |
| [`reports/`](reports/) | Historical experiment reports, environment notes, and handoff records |

**Data availability:** the GitHub repository is not a complete raw-result archive. The primary `results/raw/marker_study/`, `adsscale/`, `adsscale_large/`, and `realworld/` directories are excluded by the current ignore rules. Their analysis summaries and manuscript artifacts are included. To recompute those analyses, first regenerate the raw outputs or obtain the original run files. The Hugging Face repository currently contains the two checkpoints described below, not the missing raw results.

## Installation

Use **Python 3.11 or newer** in a virtual environment:

```bash
git clone https://github.com/siddharthdhara/MSR.git
cd MSR
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

For VLM inference, install a PyTorch build compatible with your CUDA environment. The shared VLM loader uses `cuda:0` and bfloat16; it does not provide CPU inference. Scene generation and policy tests can run without a GPU. Memory needs vary by model, image resolution, and experiment.

Additional packages used by analysis and model-loading scripts:

```bash
python -m pip install accelerate huggingface_hub matplotlib statsmodels scikit-learn pyarrow
```

[`requirements.lock.txt`](requirements.lock.txt) records the original environment's package versions. It includes system and baseline-specific packages and should be treated as an environment inventory rather than a portable minimal installation recipe. See [`reports/environment_inventory.md`](reports/environment_inventory.md) for the recorded hardware/software environment. Individual published baselines may require their own dependencies and environments.

## Quick start: render a synthetic example

This example requires no model downloads or GPU. Run it from the repository root:

```bash
python - <<'PY'
from pathlib import Path
from ads.scene_graph.generator import COLOR_RGB
from ads.scene_graph.random_scenes import make
from ads.scene_graph.render_variants import render_v
from scripts.marker_study import box

case = make(seed=0)
scene = case['scene']
image = render_v(
    scene,
    COLOR_RGB['yellow'],
    texture_seed=case['seed'] if case['textured'] else None,
)
output = Path('results/raw/readme_demo')
output.mkdir(parents=True, exist_ok=True)
image.save(output / 'clean.png')
box(image, scene.objects[-1].bbox(), pad=6).save(output / 'marked.png')
print(case['question'])
print(f"Saved clean and marked images to {output}")
PY
```

The inserted yellow object is verified by the generator to be the unique answer-bearing referent. The marker is drawn with a six-pixel gap from its bounding box.

## Checkpoints

Two auxiliary checkpoints are hosted in the **private** Hugging Face model repository [`siddharthdhara17/msr`](https://huggingface.co/siddharthdhara17/msr):

| Local path | Checkpoint | Size |
| --- | --- | ---: |
| `checkpoints/sam_hq_vit_h.pth` | SAM-HQ ViT-H | 2.57 GB |
| `yolov8x.pt` | YOLOv8x | 137 MB |

Authenticate using an account with repository access, then download:

```bash
hf auth login
python scripts/download_checkpoints.py
```

The helper pins a verified Hugging Face revision and checks file sizes and SHA-256 hashes against [`checkpoints/manifest.json`](checkpoints/manifest.json). See [CHECKPOINTS.md](CHECKPOINTS.md) for details. These weights are needed by particular baseline pipelines; the shared VLM experiments download their backbone weights separately from the upstream model repositories.

## Run experiments

Run commands from the repository root with the virtual environment active. Start with one model and a small scene count before launching a full study. The following commands perform inference and download the selected VLM if it is not cached.

### ADS-Scale

```bash
# Small run: 10 scenes, using Qwen2.5-VL-3B.
python scripts/adsscale_study.py --model qwen25vl_3b --n 10

# Standard 600-scene study for the same model.
python scripts/adsscale_study.py --model qwen25vl_3b --n 600

# Separate larger-target study.
python scripts/adsscale_study.py --model qwen25vl_3b --n 600 --large-targets
```

Outputs are appended to `results/raw/adsscale/<model>.jsonl` or `results/raw/adsscale_large/<model>.jsonl`. Existing row IDs are skipped on reruns, so the ten-scene example can be extended to 600 scenes. Use a fresh output directory when changing model revisions or experimental code; existing rows do not validate those changes automatically.

Available keys in [`ads/models/vlm_zoo.py`](ads/models/vlm_zoo.py):

| Family | Model keys |
| --- | --- |
| Qwen2.5-VL | `qwen25vl_3b`, `qwen25vl_7b` |
| Qwen3-VL | `qwen3vl_4b`, `qwen3vl_8b` |
| InternVL3 | `internvl3_2b`, `internvl3_8b` |
| LLaVA-OneVision | `llavaov_0.5b`, `llavaov_7b` |
| SmolVLM2 | `smolvlm2_2b` |

Other entry points include [`scripts/marker_study.py`](scripts/marker_study.py) for the controlled marker study and [`scripts/realworld_fixedpx_study.py`](scripts/realworld_fixedpx_study.py) for the fixed-pixel marker experiment.

### Real-image transfer

The loaders expect V*Bench and TreeBench in the standard Hugging Face cache. Download them before running their evaluations:

```bash
hf download craigwu/vstar_bench --repo-type dataset
hf download HaochenWang/TreeBench --repo-type dataset

# Limited V*Bench run.
python scripts/realworld_marker_transfer.py \
  --model qwen25vl_3b --datasets vstarbench --limit 10
```

The full real-image runner also supports `treebench` and `coco_smallcolor`. COCO-SmallColor requires generating its metadata from COCO val2017 instance annotations; its images are fetched from the upstream dataset rather than committed here:

```bash
python scripts/realworld_datasets.py --build-coco /path/to/instances_val2017.json
```

See [`scripts/realworld_datasets.py`](scripts/realworld_datasets.py) for selection rules and cache assumptions. The loaders currently use `~/.cache/huggingface/hub` directly; a custom cache location requires adjusting that path. Dataset access and upstream terms apply separately from checkpoint access.

## Analysis and manuscript

After generating or restoring the required complete raw study outputs:

```bash
python scripts/analyze_marker_study.py
python scripts/analyze_adsscale.py
python scripts/evaluate_calibrated_policy.py
python scripts/evaluate_tiny_router.py
```

These scripts cover different studies and have separate input requirements. Some expect a full multi-model result set; a ten-scene quick start is not sufficient to reproduce the paper. Other analyses live in `scripts/analyze_*.py` and `scripts/evaluate_*.py`.

The checked-in paper already includes figures, tables, and numerical macros. To compile it with a LaTeX installation providing the required packages:

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode supplement.tex
bibtex supplement
pdflatex -interaction=nonstopmode supplement.tex
pdflatex -interaction=nonstopmode supplement.tex
```

[`scripts/make_macros.py`](scripts/make_macros.py) regenerates `paper/numbers.tex` from the analysis artifacts, and [`scripts/make_figures.py`](scripts/make_figures.py) generates figures from aggregated results. Some macros also depend on raw files; restore those inputs before regeneration. Compilation alone does not rerun experiments or verify their results.

## Tests

```bash
python -m pytest tests/unit -q
```

The tests check implementation behaviour; they do not reproduce the paper's empirical claims. [`scripts/validate_research_integrity.py`](scripts/validate_research_integrity.py) provides additional structural checks for complete larger-target raw runs and should be used only after those files are present.

## Scope and limitations

The synthetic tasks use simple shapes and colour questions. Many markers use ground-truth boxes, representing ideal localization. COCO-SmallColor uses rule-based labels with documented annotation noise. Mechanistic analysis covers selected architectures, and the interventions are not universal robustness guarantees. Several published-method reproductions use adapted inference paths or separate environments. See the paper's limitations section and supplement for the experimental qualifications.

## Licenses and attribution

This repository currently has no project-wide license file. Vendored implementations retain their individual license files and local patch notes; their terms are not replaced by this repository. Model weights and datasets retain their upstream licenses and access conditions. The two externally hosted checkpoints are third-party pretrained models, not models trained by this project.

The manuscript is provided in review format. Refer to [`paper/main.tex`](paper/main.tex) for its current title and authorship metadata; no publication or acceptance status is implied.
