"""Extract ProtBert-BFD features without the bio-embeddings package.

The output is compatible with ColdstartCPI's dataset.py:
    protein_id -> [global_embedding, residue_embeddings]

Run this file on the GPU server from any working directory. Paths are resolved
from this script's location, so the original ColdstartCPI repository layout is
preserved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import BertModel, BertTokenizer


DATASET_CHOICES = ("BindingDB_AIBind", "BioSNAP", "BindingDB")
DEFAULT_MODEL = "Rostlab/prot_bert_bfd"
OUTPUT_FILENAME = "aas_ProtTransBertBFD1024.pkl"
RARE_AA_PATTERN = re.compile(r"[UZOB]")

ProteinRecord = Tuple[int, str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate ColdstartCPI-compatible ProtBert-BFD features."
    )
    parser.add_argument(
        "--dataset",
        default="BindingDB_AIBind",
        choices=DATASET_CHOICES,
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, cuda, cuda:0, and so on",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Start with 1 for reproducibility; use 2-4 only when VRAM allows.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use half precision on CUDA. Faster, but differs slightly from author FP32 features.",
    )
    parser.add_argument(
        "--fallback-chunk-length",
        type=int,
        default=1000,
        help="Chunk length used only when a full long sequence causes CUDA OOM.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not download the Hugging Face model; require it in the local cache.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute all per-protein cache entries and overwrite the final output.",
    )
    parser.add_argument(
        "--rebuild-final",
        action="store_true",
        help="Rebuild the final pickle from valid cache entries without recomputing them.",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return device


def clean_sequence(sequence: str) -> str:
    sequence = "".join(sequence.split()).upper()
    sequence = RARE_AA_PATTERN.sub("X", sequence)
    if not sequence:
        raise ValueError("Encountered an empty protein sequence.")
    if not sequence.isalpha():
        raise ValueError(f"Protein sequence contains non-letter characters: {sequence[:80]!r}")
    return sequence


def load_proteins(path: Path) -> List[ProteinRecord]:
    records: List[ProteinRecord] = []
    seen = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Invalid protein_list.txt line {line_number}: {line!r}")
            protein_id, sequence = parts
            if protein_id in seen:
                raise ValueError(f"Duplicate protein ID: {protein_id}")
            seen.add(protein_id)
            records.append((len(records), protein_id, clean_sequence(sequence)))
    if not records:
        raise ValueError(f"No protein sequences were read from {path}")
    return records


def sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def cache_path(cache_dir: Path, index: int) -> Path:
    return cache_dir / f"protein_{index:06d}.pkl"


def atomic_pickle_dump(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(str(temp_path), str(path))


def valid_cache_payload(
    payload: object,
    protein_id: str,
    sequence: str,
    model_name: str,
) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("protein_id") != protein_id:
        return False
    if payload.get("sequence_sha256") != sequence_sha256(sequence):
        return False
    if payload.get("model_name") != model_name:
        return False
    vector = payload.get("vector")
    matrix = payload.get("matrix")
    if not isinstance(vector, np.ndarray) or not isinstance(matrix, np.ndarray):
        return False
    return vector.shape == (1024,) and matrix.shape == (len(sequence), 1024)


def load_valid_cache(
    path: Path,
    protein_id: str,
    sequence: str,
    model_name: str,
) -> Optional[Dict[str, object]]:
    if not path.exists():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except Exception:
        return None
    if not valid_cache_payload(payload, protein_id, sequence, model_name):
        return None
    return payload


def forward_sequences(
    model: BertModel,
    tokenizer: BertTokenizer,
    sequences: Sequence[str],
    device: torch.device,
    fp16: bool,
) -> List[np.ndarray]:
    spaced_sequences = [" ".join(sequence) for sequence in sequences]
    encoded = tokenizer(
        spaced_sequences,
        add_special_tokens=True,
        padding=True,
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    for row, sequence in enumerate(sequences):
        token_count = int(attention_mask[row].sum().item())
        expected = len(sequence) + 2
        if token_count != expected:
            raise ValueError(
                f"Tokenizer length mismatch: residues={len(sequence)}, "
                f"tokens={token_count}, expected={expected}"
            )

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=fp16 and device.type == "cuda"):
            output = model(input_ids=input_ids, attention_mask=attention_mask)

    hidden = output.last_hidden_state.detach().float().cpu().numpy()
    matrices: List[np.ndarray] = []
    for row, sequence in enumerate(sequences):
        matrix = hidden[row, 1 : len(sequence) + 1]
        if matrix.shape != (len(sequence), 1024):
            raise ValueError(
                f"Unexpected embedding shape {matrix.shape} for length {len(sequence)}"
            )
        matrices.append(np.ascontiguousarray(matrix, dtype=np.float32))
    return matrices


def is_cuda_oom(error: RuntimeError) -> bool:
    message = str(error).lower()
    return "out of memory" in message and "cuda" in message


def encode_chunked_sequence(
    model: BertModel,
    tokenizer: BertTokenizer,
    sequence: str,
    device: torch.device,
    fp16: bool,
    chunk_length: int,
) -> np.ndarray:
    if chunk_length < 32:
        raise RuntimeError("CUDA OOM persisted with a chunk length below 32 residues.")
    chunks = [sequence[start : start + chunk_length] for start in range(0, len(sequence), chunk_length)]
    matrices: List[np.ndarray] = []
    for chunk in chunks:
        try:
            matrices.extend(forward_sequences(model, tokenizer, [chunk], device, fp16))
        except RuntimeError as error:
            if not is_cuda_oom(error):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return encode_chunked_sequence(
                model,
                tokenizer,
                sequence,
                device,
                fp16,
                chunk_length // 2,
            )
    return np.ascontiguousarray(np.concatenate(matrices, axis=0), dtype=np.float32)


def encode_records(
    model: BertModel,
    tokenizer: BertTokenizer,
    records: Sequence[ProteinRecord],
    device: torch.device,
    fp16: bool,
    fallback_chunk_length: int,
) -> List[Tuple[ProteinRecord, np.ndarray, bool]]:
    sequences = [record[2] for record in records]
    max_positions = int(getattr(model.config, "max_position_embeddings", 0) or 0)
    over_limit = max_positions > 0 and any(len(sequence) + 2 > max_positions for sequence in sequences)

    if not over_limit:
        try:
            matrices = forward_sequences(model, tokenizer, sequences, device, fp16)
            return [(record, matrix, False) for record, matrix in zip(records, matrices)]
        except RuntimeError as error:
            if not is_cuda_oom(error):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if len(records) > 1:
        middle = len(records) // 2
        return encode_records(
            model,
            tokenizer,
            records[:middle],
            device,
            fp16,
            fallback_chunk_length,
        ) + encode_records(
            model,
            tokenizer,
            records[middle:],
            device,
            fp16,
            fallback_chunk_length,
        )

    record = records[0]
    sequence = record[2]
    matrix = encode_chunked_sequence(
        model,
        tokenizer,
        sequence,
        device,
        fp16,
        min(fallback_chunk_length, max_positions - 2) if max_positions > 2 else fallback_chunk_length,
    )
    return [(record, matrix, True)]


def build_final_output(
    records: Sequence[ProteinRecord],
    cache_dir: Path,
    output_path: Path,
    model_name: str,
) -> Tuple[int, List[str]]:
    protein_embeddings: Dict[str, List[np.ndarray]] = {}
    chunked_ids: List[str] = []
    for index, protein_id, sequence in tqdm(records, desc="Assembling final pickle"):
        payload = load_valid_cache(cache_path(cache_dir, index), protein_id, sequence, model_name)
        if payload is None:
            raise RuntimeError(f"Missing or invalid cache entry for {protein_id}")
        vector = np.asarray(payload["vector"], dtype=np.float32)
        matrix = np.asarray(payload["matrix"], dtype=np.float32)
        protein_embeddings[protein_id] = [vector, matrix]
        if bool(payload.get("chunked", False)):
            chunked_ids.append(protein_id)

    atomic_pickle_dump(protein_embeddings, output_path)
    return len(protein_embeddings), chunked_ids


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.fallback_chunk_length < 32:
        raise ValueError("--fallback-chunk-length must be at least 32")

    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parents[1]
    feature_dir = repo_root / "Datasets" / args.dataset / "feature"
    protein_list_path = feature_dir / "protein_list.txt"
    output_path = feature_dir / OUTPUT_FILENAME
    metadata_path = feature_dir / (OUTPUT_FILENAME + ".metadata.json")
    cache_dir = feature_dir / "protbert_bfd_per_protein_cache"

    if not protein_list_path.exists():
        raise FileNotFoundError(f"Cannot find protein list: {protein_list_path}")
    if output_path.exists() and not args.force and not args.rebuild_final:
        print(f"Output already exists: {output_path}")
        print("Use --rebuild-final to rebuild from cache or --force to recompute features.")
        return

    records = load_proteins(protein_list_path)
    device = resolve_device(args.device)
    if args.fp16 and device.type != "cuda":
        raise ValueError("--fp16 requires a CUDA device")

    print(f"Repository root: {repo_root}")
    print(f"Dataset: {args.dataset}")
    print(f"Proteins: {len(records)}")
    print(f"Sequence length: min={min(len(r[2]) for r in records)}, "
          f"mean={np.mean([len(r[2]) for r in records]):.1f}, "
          f"max={max(len(r[2]) for r in records)}")
    print(f"Device: {device}")
    print(f"Model: {args.model_name}")
    print(f"Output: {output_path}")
    print(f"Resume cache: {cache_dir}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    pending: List[ProteinRecord] = []
    if args.force:
        pending = list(records)
    else:
        for record in records:
            index, protein_id, sequence = record
            payload = load_valid_cache(
                cache_path(cache_dir, index), protein_id, sequence, args.model_name
            )
            if payload is None:
                pending.append(record)

    print(f"Cached: {len(records) - len(pending)} | Pending: {len(pending)}")

    start_time = time.time()
    if pending:
        print("Loading tokenizer and model...")
        tokenizer = BertTokenizer.from_pretrained(
            args.model_name,
            do_lower_case=False,
            local_files_only=args.local_files_only,
        )
        model = BertModel.from_pretrained(
            args.model_name,
            local_files_only=args.local_files_only,
        )
        if args.fp16:
            model = model.half()
        model = model.eval().to(device)

        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(f"Model max positions: {model.config.max_position_embeddings}")

        # Sorting by length reduces padding while cache indices preserve source order.
        pending.sort(key=lambda record: len(record[2]))
        progress = tqdm(total=len(pending), desc="Encoding proteins")
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            encoded_records = encode_records(
                model,
                tokenizer,
                batch,
                device,
                args.fp16,
                args.fallback_chunk_length,
            )
            for record, matrix, chunked in encoded_records:
                index, protein_id, sequence = record
                if matrix.shape != (len(sequence), 1024):
                    raise ValueError(
                        f"Final shape mismatch for {protein_id}: {matrix.shape}"
                    )
                vector = np.ascontiguousarray(matrix.mean(axis=0), dtype=np.float32)
                payload = {
                    "protein_id": protein_id,
                    "sequence_sha256": sequence_sha256(sequence),
                    "model_name": args.model_name,
                    "vector": vector,
                    "matrix": matrix,
                    "chunked": chunked,
                }
                atomic_pickle_dump(payload, cache_path(cache_dir, index))
                if chunked:
                    progress.write(
                        f"Warning: {protein_id} (length={len(sequence)}) used chunk fallback."
                    )
            progress.update(len(encoded_records))
        progress.close()

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("Building ColdstartCPI-compatible pickle. This can require more than 10 GB RAM...")
    count, chunked_ids = build_final_output(
        records, cache_dir, output_path, args.model_name
    )

    metadata = {
        "dataset": args.dataset,
        "model_name": args.model_name,
        "output": str(output_path),
        "protein_count": count,
        "embedding_dimension": 1024,
        "format": "protein_id -> [mean_pooled_vector, per_residue_matrix]",
        "dtype": "float32",
        "fp16_model": bool(args.fp16),
        "batch_size": args.batch_size,
        "fallback_chunk_length": args.fallback_chunk_length,
        "chunked_protein_count": len(chunked_ids),
        "chunked_protein_ids": chunked_ids,
        "torch_version": torch.__version__,
        "python_version": sys.version,
        "elapsed_seconds": time.time() - start_time,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    print(f"Saved: {output_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Proteins: {count} | Chunk fallback: {len(chunked_ids)}")


if __name__ == "__main__":
    main()
