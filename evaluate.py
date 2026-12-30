"""Re-evaluate native TIDE-DTI checkpoints on the archived compound-cold splits."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
PROGRAM = {"DrugBank": "train.py", "BioSNAP": "train_ours_biosnap.py", "BindingDB_AIBind": "train.py"}
RATIOS = [1, 2, 5, 10, 20, 50, 100]
EF = [0.005, 0.01, 0.02, 0.05]


def verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See README.md for Git LFS setup.")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Wrong SHA-256 for {path}. Check the checkout, line endings and Git LFS download.")


def load_program(dataset):
    path = ROOT / "train" / dataset / "scripts" / PROGRAM[dataset]
    spec = importlib.util.spec_from_file_location("tide_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(t, dataset, store, model, split, args):
    device = torch.device(args.device)
    vp, vn, tp, tn = (split[k].cpu() for k in ("pos_val", "val_neg_pool", "test_pos", "test_neg_pool"))
    largest = max(args.ratios)
    if vn.shape[1] < vp.shape[1]*largest or tn.shape[1] < tp.shape[1]*largest:
        raise ValueError("Negative pool too small for the requested ratios.")

    def score(edges):
        return t.score_edges_batched(model, store, edges, device, args.batch_size).cpu()

    if dataset == "DrugBank":
        table = t.C.evaluate_ratios_with_score_fn(score, vp, vn, tp, tn, args.ratios, torch.device("cpu"))
        return t.append_early_enrichment_metrics(table, score, tp, tn, args.ratios, 80.5, EF)

    scores = {
        "val_positive": score(vp).numpy(),
        "val_negative": score(vn[:, :vp.shape[1]*largest]).numpy(),
        "test_positive": score(tp).numpy(),
        "test_negative": score(tn[:, :tp.shape[1]*largest]).numpy(),
    }
    return t.evaluate_ratios_from_cached_scores(scores, args.ratios, 80.5, EF)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=list(PROGRAM))
    p.add_argument("--folds", type=int, nargs="+", help="Default: all folds of the dataset.")
    p.add_argument("--ratios", type=int, nargs="+", choices=RATIOS, default=[100])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path)
    p.add_argument("--check-only", action="store_true", help="Verify files and score eight test pairs per fold.")
    args = p.parse_args()
    ds = args.dataset
    with (ROOT / "reference/folds.csv").open(encoding="utf-8") as f:
        index = {int(r["Fold"]):r for r in csv.DictReader(f) if r["Dataset"] == ds}
    folds = args.folds or sorted(index)
    if len(set(folds)) != len(folds) or not set(folds).issubset(index):
        p.error(f"Choose distinct folds from {sorted(index)}")
    if args.batch_size <= 0 or len(set(args.ratios)) != len(args.ratios):
        p.error("Specify a positive batch size and distinct ratios.")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use --device cpu or install a matching CUDA build.")
    folder = ROOT / "features" / ds
    db = ds == "DrugBank"
    fine = folder / ("v1_finegrained_features.pt" if db else "v1_features.pt")
    hier = folder / "v1_hierarchical_drug_features.pt" if db else fine
    manifest = folder / ("v1_aligned_feature_manifest.json" if db else "v1_feature_manifest.json")
    run = ROOT / "train" / ds
    files = {"FeatureSHA256":fine, "HierarchicalFeatureSHA256":hier, "FeatureManifestSHA256":manifest,
             "TrainingCodeSHA256":run / "scripts" / PROGRAM[ds]}
    first = index[folds[0]]
    for name, path in files.items():
        if any(index[f][name] != first[name] for f in folds):
            raise ValueError(f"Inconsistent reference values for {name}")
        verify(path, first[name])
    verify(run / "scripts" / "semi_inductive_common_v8.txt",
           "fe86fefc52da14d537a608e0693d3341d0aed3599b0cddb85d28903a85335d3b")
    t = load_program(ds)
    x = t.torch_load(fine)
    y = t.torch_load(hier) if db else x
    t.validate_inputs(x,y)
    store = t.FeatureStore(x,y)
    results = []
    for fold in folds:
        row = index[fold]
        ck = run / f"best_model_fold{fold}.pt"
        sp = ROOT / "Datasets and Splits" / ds / f"split_fold{fold}.pt"
        verify(ck, row["CheckpointSHA256"])
        verify(sp, row["SplitSHA256"])
        w = torch.load(ck, map_location="cpu", weights_only=True)
        if w["ablation"] != "full" or w["fold"] != fold or w["best_epoch"] != int(row["BestEpoch"]):
            raise ValueError(f"Unexpected training metadata in {ck}")
        for k, name in (("feature","FeatureSHA256"), ("hierarchical_feature","HierarchicalFeatureSHA256"),
                        ("feature_manifest","FeatureManifestSHA256"), ("training_code","TrainingCodeSHA256")):
            if w["artifact_sha256"][k] != row[name]:
                raise ValueError(f"Checkpoint provenance mismatch for {k}")
        split = t.torch_load(sp)
        t.validate_split_feature_indices(split,len(x["drug_ids"]),len(x["protein_ids"]),fold)
        store.descriptor_mean, store.descriptor_std = w["descriptor_mean"], w["descriptor_std"]
        model = t.InducedFitEvidentialModel(**w["model_config"])
        model.load_state_dict(w["model_state"], strict=True)
        model.to(args.device).eval()
        print(f"{ds} fold {fold}, epoch {w['best_epoch']}", flush=True)
        if args.check_only:
            pairs = torch.cat([split["test_pos"][:, :4],split["test_neg_pool"][:, :4]],dim=1)
            pred = t.score_edges_batched(model,store,pairs,torch.device(args.device),args.batch_size)
            if pred.numel()!=8 or not torch.isfinite(pred).all():
                raise ValueError("Invalid predictions")
            print("Checks passed for this fold. No metrics computed.",flush=True)
            continue
        df = evaluate(t, ds, store, model, split, args)
        df.insert(0,"Fold",fold)
        df.insert(0,"Dataset",ds)
        results.append(df)
        print(df[["Ratio", "AUPR", "AUC", "BEDROC_alpha_80.5", "EF_0.5pct"]].to_string(index=False), flush=True)
    if results:
        table = pd.concat(results,ignore_index=True)
        suffix = "_".join(map(str,folds)) + "_r" + "_".join(map(str,args.ratios))
        out = args.output or ROOT / "outputs" / ds / f"evaluation_f{suffix}.csv"
        out.parent.mkdir(exist_ok=True,parents=True)
        table.to_csv(out,index=False)
        cols = ["AUPR", "AUC", "BEDROC_alpha_80.5", "EF_0.5pct"]
        grouped = table.groupby("Ratio", sort=False)[cols]
        print(grouped.agg(["mean", "std"]) if len(folds) > 1 else grouped.mean())
        print("Saved",out)


if __name__ == "__main__":
    main()

