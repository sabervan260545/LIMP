"""Sweep DI-preserving multi-property objectives with matched workloads."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import keras_nlp
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from generate_liup_di_cpp_constrained_pilot import AMINO_ACIDS, load_di_model, tensor_digest
from generate_liup_di_cpp_constrained_pilot import digest_file as file_digest

MIN_CALIBRATION_ROWS = 2000


def read_reused_head_manifest(directory: Path, calibration_csv: Path, di_weights: Path) -> dict:
    previous = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        previous.get("status") != "completed"
        or previous.get("formal_qc_calibration_csv_sha256") != file_digest(calibration_csv)
        or previous.get("di_weights_sha256") != file_digest(di_weights)
    ):
        raise ValueError("Reused heads must have a completed manifest with the same calibration data and DI weights")
    return previous


def encode(sequences: list[str]) -> np.ndarray:
    alphabet = {residue: index for index, residue in enumerate(AMINO_ACIDS)}
    values = np.zeros((len(sequences), 50, len(AMINO_ACIDS)), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        for position, residue in enumerate(sequence[:50]):
            if residue in alphabet:
                values[row, position, alphabet[residue]] = 1.0
    return values


def read_calibration(paths: list[Path]) -> list[dict]:
    rows = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                sequence = str(row.get("sequence") or "").strip().upper()
                if not sequence or len(sequence) > 50:
                    continue
                if row.get("eval_status") and row["eval_status"].strip().lower() != "success":
                    continue
                try:
                    cpp = float(row["cpp_score"])
                    mic_value = str(row.get("worst_case_MIC_uM_mean") or "").strip()
                    if not mic_value or mic_value.lower() == "nan":
                        mic = 10 ** float(row["worst_case_log10_MIC_mean"])
                    else:
                        mic = float(mic_value)
                    hemo = float(row["hemolysis_score"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not all(np.isfinite(value) for value in (cpp, mic, hemo)):
                    continue
                rows[sequence] = {
                    "sequence": sequence,
                    "cpp_good": float(cpp < 0.5),
                    "mic_good": float(mic <= 32.0),
                    "hemo_good": float(hemo < 0.46),
                }
    if len(rows) < MIN_CALIBRATION_ROWS:
        raise RuntimeError(f"Too few calibration sequences: {len(rows)} < {MIN_CALIBRATION_ROWS}")
    return list(rows.values())


def read_formal_qc_calibration(path: Path, *, components: bool = False) -> list[dict]:
    """Read sequence-level labels from the frozen paired formal-QC AR cohort."""
    targets = {"formal_qc_good": "pre_pareto_qc_pass_v2_4"}
    if components:
        targets.update({"formal_mic_good": "qc_mic_v2_4", "formal_geometry_good": "qc_geometry_v2_4"})
    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = str(row.get("sequence") or "").strip().upper()
            labels = {target: str(row.get(column) or "").strip().lower() for target, column in targets.items()}
            if (
                not sequence or len(sequence) > 50
                or not set(sequence).issubset(AMINO_ACIDS)
                or any(label not in {"true", "false", "1", "0", "yes", "no"} for label in labels.values())
            ):
                continue
            rows[sequence] = {"sequence": sequence} | {
                target: float(label in {"true", "1", "yes"}) for target, label in labels.items()
            }
    if len(rows) < MIN_CALIBRATION_ROWS:
        raise RuntimeError(f"Too few formal-QC calibration sequences: {len(rows)} < {MIN_CALIBRATION_ROWS}")
    return list(rows.values())


def read_length_reference(path: Path, min_length: int, max_length: int) -> np.ndarray:
    lengths = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_length = row.get("length")
            try:
                length = int(raw_length) if raw_length else len(str(row.get("sequence") or ""))
            except (TypeError, ValueError):
                continue
            if min_length <= length <= max_length:
                lengths.append(length)
    if not lengths:
        raise RuntimeError(f"No reference lengths in [{min_length}, {max_length}] from {path}")
    return np.asarray(lengths, dtype=np.int32)


def select_seed_balanced(records_by_seed: dict[int, list[dict]], seeds: list[int], target: int) -> list[dict]:
    base, remainder = divmod(target, len(seeds))
    selected = []
    for index, seed in enumerate(seeds):
        quota = base + int(index < remainder)
        available = records_by_seed[seed]
        if len(available) < quota:
            raise RuntimeError(
                f"Seed {seed} produced {len(available)} unique DI-passing sequences; need {quota}"
            )
        selected.extend(available[:quota])
    return selected


def build_head() -> keras.Model:
    inputs = layers.Input(shape=(50, len(AMINO_ACIDS)))
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(inputs)
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="binary_crossentropy")
    return model


def train_head(rows: list[dict], target: str, seed: int, output: Path) -> tuple[keras.Model, dict]:
    print(json.dumps({"stage": "training_head", "target": target, "training_seed": seed}), flush=True)
    labels = np.asarray([row[target] for row in rows], dtype=np.float32)
    x = encode([row["sequence"] for row in rows])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    split = int(0.8 * len(rows))
    train, valid = order[:split], order[split:]
    positive = max(float(labels[train].sum()), 1.0)
    negative = max(float(len(train) - labels[train].sum()), 1.0)
    tf.keras.utils.set_random_seed(seed)
    model = build_head()
    history = model.fit(
        x[train], labels[train], validation_data=(x[valid], labels[valid]),
        epochs=80, batch_size=256, verbose=0,
        class_weight={0: len(train) / (2 * negative), 1: len(train) / (2 * positive)},
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
    )
    prediction_probability = model(x[valid], training=False).numpy().reshape(-1)
    prediction = prediction_probability >= 0.5
    truth = labels[valid] >= 0.5
    tp = int(np.sum(prediction & truth))
    tn = int(np.sum(~prediction & ~truth))
    fp = int(np.sum(prediction & ~truth))
    fn = int(np.sum(~prediction & truth))
    path = output / f"{target}.weights.h5"
    model.save_weights(path)
    metrics = {
        "target": target,
        "training_seed": seed,
        "training_n": len(train),
        "validation_n": len(valid),
        "n": len(rows),
        "positive_prevalence": float(labels.mean()),
        "validation_balanced_accuracy": float(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))),
        "validation_confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "epochs": len(history.history["loss"]),
        "weights_sha256": file_digest(path),
    }
    if target == "formal_qc_good":
        sorted_indices = np.argsort(prediction_probability)[::-1]
        top_n = max(1, int(np.ceil(0.1 * len(valid))))
        metrics["validation_top_decile_precision"] = float(truth[sorted_indices[:top_n]].mean())
    (output / f"{target}.training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"stage": "trained_head", **metrics}), flush=True)
    return model, metrics


def score_sequences(di_model, heads, sequences: list[str]):
    lengths = np.asarray([len(sequence) for sequence in sequences], dtype=np.int32)
    encoded = encode(sequences)
    valid = np.arange(50)[None, :] < lengths[:, None]
    hard = tf.constant(encoded)
    attention_mask = tf.constant(valid[:, None, None, :])
    multiplicative_mask = tf.constant(valid[..., None])
    di = tf.reshape(di_model([hard, attention_mask, multiplicative_mask], training=False), [-1]).numpy()
    scores = {
        name: tf.reshape(model(hard, training=False), [-1]).numpy()
        for name, model in heads.items()
    }
    return di, scores


def refine_sequence(di_model, heads, sequence, threshold, weights):
    baseline_di, baseline_scores = score_sequences(di_model, heads, [sequence])
    baseline_objective = -np.log(max(float(baseline_di[0]), 1e-8))
    for name, weight in weights.items():
        baseline_objective -= weight * np.log(max(float(baseline_scores[name][0]), 1e-8))

    neighbors = []
    for position, residue in enumerate(sequence):
        for replacement in AMINO_ACIDS:
            if replacement != residue:
                neighbors.append(sequence[:position] + replacement + sequence[position + 1:])
    di, scores = score_sequences(di_model, heads, neighbors)
    objectives = -np.log(np.clip(di, 1e-8, 1.0))
    for name, weight in weights.items():
        objectives -= weight * np.log(np.clip(scores[name], 1e-8, 1.0))
    valid = np.flatnonzero(di > threshold)
    if not len(valid):
        return sequence, 0, float(baseline_objective)
    best = valid[np.argmin(objectives[valid])]
    if objectives[best] >= baseline_objective:
        return sequence, 0, float(baseline_objective)
    return neighbors[best], 1, float(objectives[best])


def optimize(di_model, heads, initial_logits, lengths, iterations, temperature, learning_rate, weights):
    valid = np.arange(50)[None, :] < np.asarray(lengths, dtype=np.int32)[:, None]
    valid_tensor = tf.constant(valid)
    attention_mask = tf.constant(valid[:, None, None, :])
    multiplicative_mask = tf.constant(valid[..., None])
    logits = tf.Variable(initial_logits)
    for _ in range(iterations):
        with tf.GradientTape() as tape:
            soft = tf.nn.softmax(logits / temperature, axis=-1)
            hard = tf.one_hot(tf.argmax(soft, axis=-1), depth=len(AMINO_ACIDS), dtype=tf.float32)
            straight_through = tf.stop_gradient(hard - soft) + soft
            # Match the zero-padded encoding used to train and score the auxiliary heads.
            # Without this mask, random logits beyond each sequence length leak into
            # the auxiliary predictions even though those positions are not part of
            # the final peptide.
            masked_input = straight_through * tf.cast(valid_tensor[..., None], tf.float32)
            di = tf.reshape(di_model([masked_input, attention_mask, multiplicative_mask], training=False), [-1])
            objective = -tf.math.log(tf.clip_by_value(di, 1e-6, 1.0))
            for name, model in heads.items():
                probability = tf.reshape(model(masked_input, training=False), [-1])
                objective = objective - weights.get(name, 0.0) * tf.math.log(tf.clip_by_value(probability, 1e-6, 1.0))
            objective = tf.reduce_sum(objective)
        gradient = tape.gradient(objective, logits) * tf.cast(valid_tensor[..., None], tf.float32)
        tf.debugging.assert_all_finite(gradient, "Non-finite multi-property generation gradient")
        logits.assign_sub(learning_rate * gradient)
    indices = tf.argmax(logits, axis=-1, output_type=tf.int32)
    hard = tf.one_hot(indices, depth=len(AMINO_ACIDS), dtype=tf.float32)
    masked_hard = hard * tf.cast(valid_tensor[..., None], tf.float32)
    di = tf.reshape(di_model([masked_hard, attention_mask, multiplicative_mask], training=False), [-1]).numpy()
    scores = {name: tf.reshape(model(masked_hard, training=False), [-1]).numpy() for name, model in heads.items()}
    index_array = indices.numpy()
    sequences = ["".join(AMINO_ACIDS[index] for index in index_array[row, :length]) for row, length in enumerate(lengths)]
    return sequences, di, scores


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--calibration-csv", type=Path, nargs="*")
    parser.add_argument("--formal-qc-calibration-csv", type=Path)
    parser.add_argument("--formal-component-heads", action="store_true")
    parser.add_argument("--reuse-head-dir", type=Path)
    parser.add_argument("--length-reference-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target", type=int, default=300)
    parser.add_argument("--proposal-margin-per-seed", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261201, 20261202, 20261203])
    parser.add_argument(
        "--head-training-seed", type=int,
        help="Independent random seed for newly trained auxiliary heads; defaults to the first generation seed.",
    )
    parser.add_argument("--configs", nargs="+")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=0.015)
    parser.add_argument("--min-length", type=int, default=12)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--di-threshold", type=float, default=0.9)
    args = parser.parse_args()
    if args.formal_component_heads and not args.formal_qc_calibration_csv:
        raise ValueError("--formal-component-heads requires --formal-qc-calibration-csv")
    if args.reuse_head_dir and not args.formal_qc_calibration_csv:
        raise ValueError("--reuse-head-dir requires --formal-qc-calibration-csv")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("GPU is required")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)

    di_model = load_di_model(args.notebook, args.weights)
    heads = {}
    metrics = []
    rows = []
    formal_qc_rows = None
    head_seed_base = args.head_training_seed if args.head_training_seed is not None else args.seeds[0]
    if args.formal_qc_calibration_csv:
        formal_qc_rows = read_formal_qc_calibration(
            args.formal_qc_calibration_csv, components=args.formal_component_heads
        )
        targets = ["formal_qc_good"]
        if args.formal_component_heads:
            targets.extend(["formal_mic_good", "formal_geometry_good"])
        previous = None
        if args.reuse_head_dir:
            previous = read_reused_head_manifest(args.reuse_head_dir, args.formal_qc_calibration_csv, args.weights)
        for index, target in enumerate(targets):
            if previous is None:
                model, result = train_head(formal_qc_rows, target, head_seed_base + 31 + 17 * index, args.output_dir)
            else:
                result = next(item for item in previous["head_metrics"] if item["target"] == target)
                path = args.reuse_head_dir / f"{target}.weights.h5"
                if file_digest(path) != result["weights_sha256"]:
                    raise RuntimeError(f"Reused weights do not match their manifest: {path}")
                model = build_head()
                model.load_weights(path)
                shutil.copy2(path, args.output_dir / path.name)
            heads[target] = model
            metrics.append(result)
    elif args.calibration_csv:
        rows = read_calibration(args.calibration_csv)
        for target in ("cpp_good", "mic_good", "hemo_good"):
            model, result = train_head(rows, target, args.seeds[0], args.output_dir)
            heads[target] = model
            metrics.append(result)
    else:
        raise ValueError("Provide --calibration-csv for service heads or --formal-qc-calibration-csv for formal-QC guidance")

    configs = {
        "pure_di": {},
        "di_cpp_log": {"cpp_good": 0.75},
        "di_cpp_mic_log": {"cpp_good": 0.75, "mic_good": 0.75},
        "di_cpp_mic_hemo": {"cpp_good": 0.75, "mic_good": 0.75, "hemo_good": 0.5},
        "di_cpp_mic_hemo_strong": {"cpp_good": 1.5, "mic_good": 2.0, "hemo_good": 1.0},
        "di_cpp_mic_hemo_refine": {"cpp_good": 0.75, "mic_good": 0.75, "hemo_good": 0.5},
    }
    if formal_qc_rows is not None:
        configs = {"di_formal_qc": {"formal_qc_good": 2.0}}
        if args.formal_component_heads:
            configs.update({
                "di_formal_components": {"formal_qc_good": 2.0, "formal_mic_good": 1.0, "formal_geometry_good": 1.0},
                "di_formal_components_strong": {"formal_qc_good": 2.0, "formal_mic_good": 2.0, "formal_geometry_good": 2.0},
                "di_formal_mic": {"formal_qc_good": 2.0, "formal_mic_good": 1.0},
                "di_formal_mic_strong": {"formal_qc_good": 2.0, "formal_mic_good": 2.0},
            })
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be a non-empty list of unique integers")
    if args.configs:
        unknown = set(args.configs) - set(configs)
        if unknown:
            raise ValueError(f"Unknown configs: {sorted(unknown)}")
        configs = {name: configs[name] for name in args.configs}
    refine_configs = {"di_cpp_mic_hemo_refine"}
    per_seed = args.target // len(args.seeds) + 1 + args.proposal_margin_per_seed
    length_reference = (
        read_length_reference(args.length_reference_csv, args.min_length, args.max_length)
        if args.length_reference_csv else None
    )
    workloads = []
    workload_digest = hashlib.sha256()
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        batches = []
        for start in range(0, per_seed, args.batch_size):
            count = min(args.batch_size, per_seed - start)
            if length_reference is None:
                lengths = rng.integers(args.min_length, args.max_length + 1, size=count, dtype=np.int32)
            else:
                lengths = rng.choice(length_reference, size=count, replace=True)
            lengths = lengths.tolist()
            initial = rng.normal(size=(count, 50, len(AMINO_ACIDS))).astype(np.float32)
            workload_digest.update(np.asarray([seed, start] + lengths, dtype=np.int64).tobytes())
            workload_digest.update(initial.tobytes())
            batches.append((start, lengths, initial))
        workloads.append((seed, batches))

    started = time.monotonic()
    result_rows = {}
    for config_name, objective_weights in configs.items():
        print(json.dumps({"stage": "generation", "config": config_name}), flush=True)
        arm_started = time.monotonic()
        proposal_records = []
        batch_timings = []
        records_by_seed = {seed: [] for seed in args.seeds}
        seed_raw_n = {seed: 0 for seed in args.seeds}
        seed_di_pass_n = {seed: 0 for seed in args.seeds}
        seen = set()
        raw_n = 0
        di_pass_n = 0
        for seed, batches in workloads:
            for start, lengths, initial in batches:
                batch_started = time.monotonic()
                sequences, di, scores = optimize(
                    di_model, heads, initial.copy(), lengths, args.iterations,
                    args.temperature, args.learning_rate, objective_weights,
                )
                print(json.dumps({"stage": "generated_batch", "config": config_name,
                                  "seed": seed, "start": start, "n": len(sequences),
                                  "elapsed_seconds": time.monotonic() - batch_started}), flush=True)
                mutation_counts = [0] * len(sequences)
                if config_name in refine_configs:
                    refined = []
                    for sequence_index, sequence in enumerate(sequences):
                        sequence, mutation_count, _ = refine_sequence(
                            di_model, heads, sequence, args.di_threshold, objective_weights
                        )
                        refined.append(sequence)
                        mutation_counts[sequence_index] = mutation_count
                    sequences = refined
                    di, scores = score_sequences(di_model, heads, sequences)
                for offset, sequence in enumerate(sequences):
                    raw_n += 1
                    seed_raw_n[seed] += 1
                    di_pass_n += int(di[offset] > args.di_threshold)
                    seed_di_pass_n[seed] += int(di[offset] > args.di_threshold)
                    exclusion_reason = (
                        "di_gate" if di[offset] <= args.di_threshold
                        else "duplicate" if sequence in seen else ""
                    )
                    record = {
                        "config": config_name,
                        "seed": seed,
                        "batch_index": start + offset,
                        "sequence": sequence,
                        "length": len(sequence),
                        "di_probability": float(di[offset]),
                    "cpp_good_probability": (
                        float(scores["cpp_good"][offset]) if "cpp_good" in scores else None
                    ),
                    "mic_good_probability": (
                        float(scores["mic_good"][offset]) if "mic_good" in scores else None
                    ),
                    "hemo_good_probability": (
                        float(scores["hemo_good"][offset]) if "hemo_good" in scores else None
                    ),
                        "formal_qc_good_probability": (
                            float(scores["formal_qc_good"][offset]) if "formal_qc_good" in scores else None
                        ),
                        "formal_mic_good_probability": (
                            float(scores["formal_mic_good"][offset]) if "formal_mic_good" in scores else None
                        ),
                        "formal_geometry_good_probability": (
                            float(scores["formal_geometry_good"][offset]) if "formal_geometry_good" in scores else None
                        ),
                        "discrete_mutations": mutation_counts[offset],
                    }
                    proposal_records.append(record | {"exclusion_reason": exclusion_reason})
                    if not exclusion_reason:
                        seen.add(sequence)
                        records_by_seed[seed].append(record)
                batch_timing = {
                    "config": config_name, "seed": seed, "batch_start": start,
                    "proposals": len(sequences), "elapsed_seconds": time.monotonic() - batch_started,
                }
                batch_timings.append(batch_timing)
                print(json.dumps({"batch_completed": batch_timing}), flush=True)
        records = select_seed_balanced(records_by_seed, args.seeds, args.target)
        selected_keys = {(row["seed"], row["batch_index"]) for row in records}
        for row in proposal_records:
            row["selected_for_qc"] = (row["seed"], row["batch_index"]) in selected_keys
            if not row["selected_for_qc"] and not row["exclusion_reason"]:
                row["exclusion_reason"] = "seed_quota_surplus"
        proposals_path = args.output_dir / f"{config_name}_all_proposals.csv"
        with proposals_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(proposal_records[0]))
            writer.writeheader()
            writer.writerows(proposal_records)
        path = args.output_dir / f"{config_name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        result = {
            "config": config_name,
            "objective_weights": {"di": 1.0} | objective_weights,
            "generation_elapsed_seconds": time.monotonic() - arm_started,
            "batch_timings": batch_timings,
            "all_proposals_csv": str(proposals_path),
            "all_proposals_csv_sha256": file_digest(proposals_path),
            "proposal_exclusion_counts": dict(Counter(row["exclusion_reason"] or "selected" for row in proposal_records)),
            "initial_workload_sha256": workload_digest.hexdigest(),
            "n": len(records),
            "raw_proposals": raw_n,
            "di_gate_rate_raw": float(di_pass_n / max(raw_n, 1)),
            "di_pass_rate": float(np.mean([row["di_probability"] > args.di_threshold for row in records])),
            "cpp_surrogate_pass_rate": (
                float(np.mean([row["cpp_good_probability"] > 0.5 for row in records]))
                if records[0]["cpp_good_probability"] is not None else None
            ),
            "mic_surrogate_pass_rate": (
                float(np.mean([row["mic_good_probability"] > 0.5 for row in records]))
                if records[0]["mic_good_probability"] is not None else None
            ),
            "hemo_surrogate_pass_rate": (
                float(np.mean([row["hemo_good_probability"] > 0.5 for row in records]))
                if records[0]["hemo_good_probability"] is not None else None
            ),
            "formal_qc_surrogate_pass_rate": (
                float(np.mean([row["formal_qc_good_probability"] > 0.5 for row in records]))
                if records[0]["formal_qc_good_probability"] is not None else None
            ),
            "formal_component_surrogate_pass_rates": {
                name: float(np.mean([row[f"{name}_probability"] > 0.5 for row in records]))
                for name in ("formal_mic_good", "formal_geometry_good")
                if records[0][f"{name}_probability"] is not None
            },
            "joint_surrogate_rate": (
                float(np.mean([(row["cpp_good_probability"] > 0.5 and row["mic_good_probability"] > 0.5) for row in records]))
                if records[0]["cpp_good_probability"] is not None and records[0]["mic_good_probability"] is not None else None
            ),
            "joint_all_surrogate_rate": (
                float(np.mean([
                    row["cpp_good_probability"] > 0.5
                    and row["mic_good_probability"] > 0.5
                    and row["hemo_good_probability"] > 0.5
                    for row in records
                ]))
                if all(records[0][name] is not None for name in ("cpp_good_probability", "mic_good_probability", "hemo_good_probability")) else None
            ),
            "unique_rate": len({row["sequence"] for row in records}) / len(records),
            "mean_discrete_mutations": float(np.mean([row["discrete_mutations"] for row in records])),
            "length_mean": float(np.mean([row["length"] for row in records])),
            "length_counts": {
                str(length): int(count)
                for length, count in sorted(Counter(row["length"] for row in records).items())
            },
            "seed_candidate_counts": {
                str(seed): len(records_by_seed[seed]) for seed in args.seeds
            },
            "seed_selected_counts": {
                str(seed): sum(row["seed"] == seed for row in records) for seed in args.seeds
            },
            "seed_raw_proposals": {str(seed): seed_raw_n[seed] for seed in args.seeds},
            "seed_di_gate_rate_raw": {
                str(seed): float(seed_di_pass_n[seed] / max(seed_raw_n[seed], 1))
                for seed in args.seeds
            },
            "output": str(path),
        }
        result_rows[config_name] = result
        print(json.dumps(result, ensure_ascii=False), flush=True)

    manifest = {
        "status": "completed",
        "method": "liup_di_preserving_multi_property_sweep",
        "runtime_script_sha256": file_digest(Path(__file__).resolve()),
        "model_tensor_sha256": tensor_digest(di_model),
        "di_weights_sha256": file_digest(args.weights),
        "calibration_csv_sha256": {str(path): file_digest(path) for path in (args.calibration_csv or [])},
        "length_reference_csv_sha256": (
            file_digest(args.length_reference_csv) if args.length_reference_csv else None
        ),
        "length_reference_policy": (
            "empirical bootstrap from reference rows; common paired lengths across configs"
            if args.length_reference_csv else "uniform integer sampling over configured bounds"
        ),
        "parameters": vars(args) | {"notebook": str(args.notebook), "weights": str(args.weights), "output_dir": str(args.output_dir)},
        "calibration_n": len(rows) if rows else None,
        "calibration_source_policy": (
            "successful finite rows only; unique by exact sequence; labels are frozen service outputs, not experimental measurements"
            if rows else None
        ),
        "formal_qc_calibration_csv_sha256": (
            file_digest(args.formal_qc_calibration_csv) if args.formal_qc_calibration_csv else None
        ),
        "formal_qc_calibration_n": len(formal_qc_rows) if formal_qc_rows is not None else None,
        "formal_qc_calibration_source_policy": (
            "unique sequences with frozen v2.4 paired formal QC pass labels; non-experimental in-silico reference"
            if formal_qc_rows is not None else None
        ),
        "head_metrics": metrics,
        "head_training_seed_base": (
            previous.get("head_training_seed_base", previous["parameters"]["seeds"][0])
            if args.reuse_head_dir else head_seed_base
        ),
        "reused_head_manifest_sha256": (
            file_digest(args.reuse_head_dir / "manifest.json") if args.reuse_head_dir else None
        ),
        "results": list(result_rows.values()),
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
