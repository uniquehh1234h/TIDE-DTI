# TIDE-DTI

TIDE-DTI is a drug–target interaction (DTI) prediction framework designed for compound-cold and semi-inductive evaluation. This repository provides the model and training code, curated dataset splits, split provenance manifests, and fold-specific pretrained checkpoints for **BindingDB_AIBind**, **BioSNAP**, and **DrugBank**.

**To reproduce the main TIDE-DTI results**, download the [precomputed features](features/) and the 20 fold checkpoints with Git LFS, then run [evaluate.py](evaluate.py). These files cover the three benchmarks below. You can also [train the model](#4-train-the-full-model) on the frozen splits using the same features. Neither workflow requires Mol2Vec or ProtBert-BFD downloads. See [setup](#1-set-up-the-repository) and [evaluation](#3-evaluate-saved-checkpoints).

## Framework overview

![TIDE-DTI framework](assets/overframework.png)

The complete TIDE-DTI framework contains:

- multi-view drug features: global and local Mol2Vec representations, 2,048-bit ECFP, nine physicochemical descriptors, and functional-group tokens;
- global and grouped residue-level protein representations based on ProtBert-BFD features;
- learnable feature adapters and modality/type embeddings;
- a joint Transformer that conditions drug and protein tokens on one another;
- `DeepGatedInteraction` for explicit drug–protein interaction modeling;
- a scalar interaction logit together with evidential `alpha` outputs;
- weighted BCE and evidential confidence regularization;
- dynamic mixed hard-negative training;
- drug-cold early stopping, validation-based threshold selection, and evaluation under multiple positive-to-negative ratios.

## Experiment files

| Dataset | Input preparation | Training and evaluation | Folds | Reported mean AUPR at 1:100 |
|---|---|---|---|---:|
| DrugBank | [feature.py](train/DrugBank/scripts/feature.py) | [train.py](train/DrugBank/scripts/train.py) | 1–10 | 0.3746 |
| BioSNAP | [prepare_biosnap_features.py](train/BioSNAP/scripts/prepare_biosnap_features.py) | [train_ours_biosnap.py](train/BioSNAP/scripts/train_ours_biosnap.py) | 0–4 | 0.3529 |
| BindingDB_AIBind | [protein.py](train/BindingDB_AIBind/scripts/protein.py) then [feature.py](train/BindingDB_AIBind/scripts/feature.py) | [train.py](train/BindingDB_AIBind/scripts/train.py) | 0–4 | 0.2914 |

DrugBank uses strict compound-cold splits with training-observed targets. BioSNAP uses a deterministic compound-cold assignment from the full pair table (4,505 listed compounds, 4,501 represented in pairs). BindingDB_AIBind uses the S2 compound-cold partitions and rebuilds validation from the training drugs. The five-fold datasets allow held-out targets.

### Evaluation protocol

Training uses seed 42 and cold-validation AUPR for early stopping. Each fold uses the same held-out positive pairs at all seven test ratios. Negative pools consist of candidate negatives, which can include unlabeled interactions. Each ratio takes an ordered prefix of the validation and test negative pools. This keeps the smaller pools nested within the larger ones. The classification threshold is chosen on the validation set at each ratio. AUPR, AUROC, BEDROC and enrichment factors use the scalar score. Precision, recall, F1, accuracy and MCC use the selected threshold.

The study reference AUPRs above are rounded to four decimal places. For instance, the DrugBank mean before rounding is 0.3746478. A CPU re-evaluation of the ten checkpoints yielded 0.3746536. Compare the full-precision values in [the reference table](reference/metrics.csv) before interpreting a change in the last displayed digit.

## 1. Set up the repository

Install Git LFS, then clone the repository. Choose a new folder if you already have a working copy.

```bash
git lfs install
git clone -c core.autocrlf=false https://github.com/uniquehh1234h/TIDE-DTI.git
cd TIDE-DTI
git lfs pull
```

Run all commands from the **repository root**, the directory containing both `train/` and `Datasets and Splits/`. Use the frozen splits from the [TIDE-DTI repository](https://github.com/uniquehh1234h/TIDE-DTI). Keep every fold in place even when selecting one fold. The trainers use the complete split set for validation.

Use Python 3.12. The example below uses the CPU build of PyTorch. For GPU runs, install a CUDA build of PyTorch 2.7.1 compatible with your system and change `--device cpu` to `--device cuda`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On Windows PowerShell, replace the `source` command with `.\.venv\Scripts\Activate.ps1`.

## 2. Check the downloaded inputs

The four feature tensors and 20 checkpoints use Git LFS (about 1.53 GB in total). Use the Git clone above to obtain the actual tensors. Run the following commands inside the clone if a download was interrupted.

```bash
git lfs pull
git lfs fsck
```

The remaining files include the frozen splits, manifests and source tables. Keep them in their original folders. Load only trusted serialized data.

- DrugBank uses `features/DrugBank/v1_finegrained_features.pt`, `v1_hierarchical_drug_features.pt` and the adjacent manifest.
- BioSNAP uses `features/BioSNAP/v1_features.pt` and its manifest. The trainer also checks `Datasets and Splits/BioSNAP/full_pair.csv`.
- BindingDB_AIBind uses `features/BindingDB_AIBind/v1_features.pt`, its manifest and the 15 source CSVs under `features/BindingDB_AIBind/compound_cold_start/`.

For raw-input extraction, see [Feature preparation](FEATURES.md). The split checks for BioSNAP and BindingDB_AIBind require the exact published tensor hashes. Keep the files in `features/` unchanged.

## 3. Evaluate saved checkpoints

The standalone [evaluation script](evaluate.py) loads the study weights with the fold-specific descriptor normalization and uses the scoring and threshold functions from the original trainers. It checks file hashes before evaluating. Keep `reference/folds.csv` in place for the file checks. `--resume` in the training scripts only resumes a training run or skips completed outputs. Use the commands below to evaluate the published weights.

```bash
python evaluate.py DrugBank --folds 1 --ratios 100
python evaluate.py BioSNAP --folds 0 --ratios 1
python evaluate.py BindingDB_AIBind --folds 0 --ratios 1
```

For a quick check, append `--check-only` to score eight pairs per fold without computing metrics. The three examples above are single-fold tests. The two 1:1 examples are short functional checks. DrugBank fold 1 has a reference AUPR of 0.215479 at 1:100. The paper reports the mean of ten folds for that dataset. To reproduce all 1:100 fold means, run the following commands separately.

```bash
python evaluate.py DrugBank --ratios 100
python evaluate.py BioSNAP --ratios 100
python evaluate.py BindingDB_AIBind --ratios 100
```

For all seven ratios, use `--ratios 1 2 5 10 20 50 100`. Add `--device cuda` for GPU inference. CSV files are written to `outputs/<dataset>/`. Compare by dataset, fold and ratio with [the study reference table](reference/metrics.csv). Each ratio uses its own validation-selected threshold. Fold means are unweighted. Small floating-point differences across devices can affect nearly tied ranks. The reference CSV supplies comparison values only. The evaluator computes predictions and metrics from the model and splits.

## 4. Train the full model

Each example selects one fold with the study settings. Remove `--folds 1` or `--folds 0` to process all folds of the dataset. Keep `--ablation full`. Use a fresh output directory for a new experiment. `--resume` continues a compatible run or skips completed folds in the chosen directory.

### DrugBank

```bash
python train/DrugBank/scripts/train.py --ablation full --feature-path features/DrugBank/v1_finegrained_features.pt --hierarchical-feature-path features/DrugBank/v1_hierarchical_drug_features.pt --split-cache-dir "Datasets and Splits/DrugBank" --save-dir outputs/DrugBank --device cpu --folds 1 --resume
```

### BioSNAP

```bash
python train/BioSNAP/scripts/train_ours_biosnap.py --ablation full --feature-path features/BioSNAP/v1_features.pt --hierarchical-feature-path features/BioSNAP/v1_features.pt --dataset-dir "Datasets and Splits/BioSNAP" --split-cache-dir "Datasets and Splits/BioSNAP" --save-dir outputs/BioSNAP --device cpu --folds 0 --resume
```

### BindingDB_AIBind

```bash
python train/BindingDB_AIBind/scripts/train.py --ablation full --feature-path features/BindingDB_AIBind/v1_features.pt --hierarchical-feature-path features/BindingDB_AIBind/v1_features.pt --dataset-dir features/BindingDB_AIBind --split-cache-dir "Datasets and Splits/BindingDB_AIBind" --save-dir outputs/BindingDB_AIBind --device cpu --folds 0 --resume
```

BioSNAP and BindingDB_AIBind each store both feature groups in one file. Both path options intentionally reference it. For a data audit on these two datasets, remove `--folds 0 --resume` and append `--audit-only`.

### Quick CPU check

To test the training loop before a full run, start with a one-fold command above, change the save directory to a separate empty location, and append `--num-epochs 1 --validation-frequency 1 --eval-ratios 1`. On BioSNAP and BindingDB_AIBind also append `--allow-nonformal-settings`. The resulting metrics are for testing only.

DrugBank also accepts `--ablation no_kl`, `--ablation no_dynamic` and `--ablation no_hard_negative`. Use a separate save directory for each setting. The `no_kl` switch removes both confidence terms. The `no_dynamic` setting performs the initial mixed refresh and then fixes the negative set. The `no_hard_negative` setting keeps the refresh schedule and draws the replacement negatives uniformly.

## 5. Locate the model and results

- Each dataset trainer defines `FeatureAdapter`, `InducedFitEvidentialModel`, the Joint Transformer, the training loop and model selection. The loaded `semi_inductive_common_v8.txt` is Python source. It defines `DeepGatedInteraction`, `evidential_loss` and `build_dynamic_train_edges`. Keep this filename beside each trainer.
- The full model uses a 1:2 training ratio and updates the negative subset every 10 epochs with a 2:1 hard-to-random mix. Ranking uses the scalar sigmoid score. The candidate pool sizes are 10,000 for DrugBank and 60,000 for the other two datasets.
- In `outputs/<dataset>/`, inspect `best_model_foldN.pt`, `foldN_record.json`, `foldN_ratios.csv` and `run_manifest.json`. The seven formal ratios are 1:1, 1:2, 1:5, 1:10, 1:20, 1:50 and 1:100. The summary files aggregate the folds present in that output directory.
- [folds.csv](reference/folds.csv) lists the original 1:100 results and artifact hashes. These reference values come from the completed study runs. Hardware, libraries and nondeterministic kernels can affect a new fit.

To compare a backbone with its framework-enhanced counterpart, keep the input features and outer splits fixed.

If a file hash fails, verify the Git checkout and Git LFS download first. On Windows, make sure the original training scripts retain LF line endings. BioSNAP requires LF line endings for `full_pair.csv`. The SHA-256 for that file is `60f42afedc02b2fd283c0fd70833935e790f7e4976ec541e3d1e7568a19b599f`.
