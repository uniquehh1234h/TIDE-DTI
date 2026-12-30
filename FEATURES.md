# Feature preparation

[Training from archived inputs](README.md) is the route for the frozen study splits. This optional workflow shows how the inputs were computed. Run the commands from the repository root. It writes to `rebuilt/` so the original `features/` files remain intact.

## Environment and inputs

Use a separate Python 3.12 environment for feature computation. Descriptor values depend on the RDKit version. The reference feature manifests record RDKit 2026.03.3.

```bash
python -m venv .venv-features
source .venv-features/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r tide/requirements-feature.txt
```

1. Place the [300-dimensional Mol2Vec model](https://github.com/zhaoqichang/ColdstartCPI/blob/4c931c74be37e8662d626e7c26f09dd21f6db6f4/Feature_generation/Mol2Vec/model_300dim.pkl) at `model_300dim.pkl` in the root. The expected SHA-256 is `62934b4ec245716c1e97ca95483434e0b66bfe2efc499f5123e17e6eb0c2331f`.
2. [ProtBert-BFD](https://huggingface.co/Rostlab/prot_bert_bfd) loads through Transformers. For a complete local cache, add `--local-files-only` to the encoding commands. Use FP32 inference. Substitute `--device cuda` for GPU execution.
3. The extra `TIDE_feature_inputs.zip` archive is needed for DrugBank and BindingDB_AIBind. Obtain it with the study archives, check [its digest](ARCHIVES.sha256) and extract once in a clean workspace.

```bash
python -m zipfile -e TIDE_feature_inputs.zip .
```

## DrugBank

The input order is fixed by `entity_order.json`. Of the 1,489 protein sequences, 1,266 come from the primary CSV. The extractor fills 221 invalid entries and two empty entries from the archived fallback dictionary. It checks these counts before encoding. The two V1 dependencies inside the DrugBank directory are loaded by their original filenames.

```bash
python tide/DrugBank/feature.py --v1-dir tide/DrugBank --entity-order feature_inputs/DrugBank/entity_order.json --protein-fallback-pkl feature_inputs/DrugBank/proteins_protvec.pkl --smiles-json "Datasets and Splits/DrugBank/drugs_smiles.json" --protein-csv "Datasets and Splits/DrugBank/protein_sequences.csv" --output-dir rebuilt/DrugBank --mol2vec-model model_300dim.pkl --device cpu
```

## BioSNAP

The ordered drug and protein lists come from `Datasets and Splits/BioSNAP/`. This entry point performs both molecular and protein encoding.

```bash
python tide/BioSNAP/feature.py --root . --dataset BioSNAP --dataset-dir "Datasets and Splits/BioSNAP" --protein-source transformers --output-dir rebuilt/BioSNAP --mol2vec-model model_300dim.pkl --device cpu
```

## BindingDB_AIBind

The original residue generator resolves `Datasets/` from its own location. Keep `tide/BindingDB_AIBind/protein.py` two directories below the repository root. Copy the two input lists to the expected path. For a fresh checkout the following command creates a new directory and stops if it already exists.

```bash
python -c "from shutil import copytree; copytree('feature_inputs/Datasets/BindingDB_AIBind/feature', 'Datasets/BindingDB_AIBind/feature')"
python tide/BindingDB_AIBind/protein.py --dataset BindingDB_AIBind --batch-size 1 --device cpu
python tide/BindingDB_AIBind/feature.py --root . --dataset BindingDB_AIBind --protein-source author_pickle --output-dir rebuilt/BindingDB_AIBind --mol2vec-model model_300dim.pkl --device cpu
```

The first program stores the residue matrix for each protein and then assembles `aas_ProtTransBertBFD1024.pkl`. The study pickle occupied 9.49 GB, with a similar amount for the per-protein cache. Allow extra RAM for loading the full pickle. The second program reads this file, pools the residues into 32 regions and combines the protein and drug features.

## Matching a study run

The extraction programs record metadata such as source paths and timestamps. Even a numerically equivalent rebuild may produce a different file checksum. Use the original feature ZIPs for the formal training commands on the frozen splits. Preserve all validation checks and keep separately rebuilt bundles in their own directory.
