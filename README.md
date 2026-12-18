# AdvLineage: auditing adversarial inheritance across open-weight vision-language model lineages

Code for AdvLineage, a paired-file audit that tells a maintainer which relatives of an open-weight vision-language
model inherit its adversarial failure files.

Open-weight vision-language models are released as lineages: a base checkpoint is quantized, fine-tuned and
re-released by other teams. AdvLineage crafts each perturbation once on a reference release, saves it as an 8-bit PNG
together with a uniform-noise control file, has every candidate relative read the same bytes through its own
processor, and estimates the share of the reference's failures that recur in the candidate, counting only items
both models answer correctly on the unmodified image. A retest decision follows from that rate. An attack-free
variant removes item difficulty from the agreement of clean-image errors.

![Aggregate test versus AdvLineage](assets/teaser.png)

On three reference lineages from two families (Qwen2.5-VL, Qwen3-VL and Llama-3.2-Vision), 96 target pairs over 52
checkpoints and seven datasets, AdvLineage separates all 49 documented relatives from all 42 pairs outside the
lineage, whereas error agreement on unmodified images reaches an AUROC of 0.73 to 0.88 and a family-name rule flags 27
outside pairs that inherit at most 22% of the failures.

![Separating documented relatives from models outside the lineage](assets/signals.png)

## Method

![Overview](assets/overview.png)

<img src="assets/wiring.png" width="520" alt="How AdvLineage is wired">

## Repository layout

| Path | Content |
|---|---|
| `code/advlineage/data/` | Item index, prompts, clean canvases (`index.py`, `prompts.py`, `images.py`) |
| `code/advlineage/models/` | Model zoo and kinship rungs R0–R6 (`zoo.py`), model wrappers with each model's own processor and chat template (`vlm.py`), differentiable preprocessing (`preprocess.py`), functional weight deltas (`adapters.py`) |
| `code/advlineage/attacks/` | Attack loop with signed-gradient steps and 8-bit saving (`core.py`), objectives O1–O3 (`objectives.py`), transfer conditions (`contexts.py`), drift-prior attacks (`dpa.py`) |
| `code/advlineage/drift/` | Weight-drift profiles, controlled fine-tunes and simulated drifts, first-order sensitivity |
| `code/advlineage/eval/` | Answer parser and per-item records |
| `code/advlineage/run/` | Item selection, file generation, evaluation of saved files, cell summaries |
| `code/advlineage/stats/` | Bootstrap intervals, release freezing, acceptance of the prespecified criteria |
| `code/advlineage/probes/` | Ancestor attribution from probe responses |
| `code/configs/` | Model zoo with lineage fields (`models.yaml`), frozen hyperparameters (`exp/hparams.yaml`), attack cells (`cells/`), path template (`paths.yaml`), pinned requirements |
| `code/data_index/selected/` | Frozen item ids per reference and split |
| `code/experiments/defence_decoding/` | FARE defence (B4), white-box PGD and APGD on the defended checkpoints, decoding control of reasoning models |
| `code/experiments/gradient_masking/` | Gradient-masking check of the adversarial fine-tunes |
| `code/analysis/` | Scripts that produce every table and data figure of the paper from the per-item records |
| `code/tests/` | CPU unit tests (no GPU, no model weights) |

## Setup

```bash
cd code
python3 -m venv venv && . venv/bin/activate
pip install torch            # the wheel that matches your CUDA version
pip install -r requirements.txt
bash scripts/run_tests.sh    # CPU tests
```

Edit `code/configs/paths.yaml` so that every model and dataset entry points to a local copy (models are the public
Hugging Face checkpoints listed in `configs/hf_repos.yaml`; datasets are the public benchmarks). The original images
are not redistributed here.

## Running an audit

```bash
cd code
# item index and clean canvases
bash scripts/py.sh -m advlineage.data.index build
bash scripts/py.sh -m advlineage.data.index images
# clean answers of the reference, then the frozen items
bash scripts/py.sh -m advlineage.run.evaluate --target qwen3vl_4b_instruct --clean --split test
bash scripts/py.sh -m advlineage.run.select --source qwen3vl_4b_instruct --split test
# craft once on the reference and save the files (and the uniform-noise control)
bash scripts/py.sh -m advlineage.run.attack --exp E1 --source qwen3vl_4b_instruct --method pgd --objective O1 --eps 4 --split test
bash scripts/py.sh -m advlineage.run.attack --exp E1 --source qwen3vl_4b_instruct --method noise --objective O1 --eps 4 --split test
# every candidate reads the same files
bash scripts/py.sh -m advlineage.run.evaluate_many --target <candidate> --source qwen3vl_4b_instruct --split test --cells configs/cells/e1.txt
# inheritance rate, ASR, net ASR, counts and intervals per cell
bash scripts/py.sh -m advlineage.run.summarize --all --split test
```

The retest threshold is applied to the reported inheritance rate: a candidate is retested when its rate is at least
0.5 and the reference produced at least 50 source events on the eligible items.

## Data

The per-item response records, the training configurations of the controlled descendants and the cell summaries
that the analysis scripts read are available from the corresponding author upon reasonable request and will be made
public upon publication. Perturbed images are not released.

## License

The code is released under the MIT License (see `LICENSE`). Models and datasets keep their own licences.
