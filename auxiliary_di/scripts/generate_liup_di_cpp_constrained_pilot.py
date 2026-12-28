"""Generate a DI-led LIUP pilot with a frozen-CPP surrogate as a soft constraint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import keras_nlp
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
EXPECTED_MODEL_TENSOR_SHA256 = "280ffc2b591df6f37f64476488f0db299c013bc06ccf0df14e0f999c7ea9e15d"
POSITIVE = set("KR")
NEGATIVE = set("DE")
HYDROPHOBIC = set("AVILMFWY")
AROMATIC = set("FWY")
POLAR = set("STNQ")


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_digest(model) -> str:
    digest = hashlib.sha256()
    for weights in model.get_weights():
        digest.update(str(weights.shape).encode())
        digest.update(str(weights.dtype).encode())
        digest.update(weights.tobytes())
    return digest.hexdigest()


def load_di_model(notebook_path: Path, weights_path: Path):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    architecture = source[
        source.index("class SelfAttention_averaged"):
        source.index("from sklearn.model_selection import StratifiedShuffleSplit")
    ]
    scope = {
        "tf": tf,
        "keras": keras,
        "layers": layers,
        "keras_nlp": keras_nlp,
        "max_length": 50,
    }
    exec(compile(architecture, str(notebook_path), "exec"), scope)
    model = scope["model"]
    model.load_weights(weights_path)
    observed = tensor_digest(model)
    if observed != EXPECTED_MODEL_TENSOR_SHA256:
        raise RuntimeError(f"Unexpected DI model tensor hash: {observed}")
    return model


def sequence_features(sequences: list[str]) -> np.ndarray:
    rows = []
    for sequence in sequences:
        length = max(len(sequence), 1)
        counts = np.asarray([sequence.count(residue) for residue in AMINO_ACIDS], dtype=np.float32)
        frequency = counts / length
        rows.append(np.concatenate([
            frequency,
            np.asarray([
                length / 50.0,
                sum(sequence.count(residue) for residue in POSITIVE) / length,
                sum(sequence.count(residue) for residue in NEGATIVE) / length,
                sum(sequence.count(residue) for residue in POSITIVE | set("H")) / length,
                sum(sequence.count(residue) for residue in HYDROPHOBIC) / length,
                sum(sequence.count(residue) for residue in AROMATIC) / length,
                sum(sequence.count(residue) for residue in POLAR) / length,
                sequence.count("G") / length,
                sequence.count("P") / length,
                float(-(frequency * np.log(np.clip(frequency, 1e-8, 1.0))).sum()),
            ], dtype=np.float32),
        ]))
    return np.asarray(rows, dtype=np.float32)


def soft_sequence_features(soft: tf.Tensor, valid: tf.Tensor) -> tf.Tensor:
    masked = soft * tf.cast(valid[..., None], soft.dtype)
    counts = tf.reduce_sum(masked, axis=1)
    length = tf.reduce_sum(tf.cast(valid, soft.dtype), axis=1)
    frequency = counts / tf.maximum(length[:, None], 1.0)
    index = {residue: position for position, residue in enumerate(AMINO_ACIDS)}

    def fraction(residues):
        return tf.reduce_sum(tf.gather(frequency, [index[item] for item in residues], axis=1), axis=1)

    entropy = -tf.reduce_sum(frequency * tf.math.log(tf.clip_by_value(frequency, 1e-8, 1.0)), axis=1)
    extra = tf.stack([
        length / 50.0,
        fraction(POSITIVE),
        fraction(NEGATIVE),
        fraction(POSITIVE | set("H")),
        fraction(HYDROPHOBIC),
        fraction(AROMATIC),
        fraction(POLAR),
        fraction(set("G")),
        fraction(set("P")),
        entropy,
    ], axis=1)
    return tf.concat([frequency, extra], axis=1)


def train_cpp_surrogate(calibration_csv: Path, output_dir: Path, seed: int):
    rows = []
    with calibration_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                score = float(row["cpp_score"])
            except (KeyError, TypeError, ValueError):
                continue
            if row.get("sequence") and 0.0 <= score <= 1.0:
                rows.append((row["sequence"], score))
    if len(rows) < 1000:
        raise ValueError("At least 1000 CPP-labeled calibration sequences are required")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    split = int(len(rows) * 0.8)
    train_rows = [rows[index] for index in order[:split]]
    valid_rows = [rows[index] for index in order[split:]]
    amino_index = {residue: index for index, residue in enumerate(AMINO_ACIDS)}

    def encode(sequences):
        encoded = np.zeros((len(sequences), 50, len(AMINO_ACIDS)), dtype=np.float32)
        for row_index, sequence in enumerate(sequences):
            for position, residue in enumerate(sequence[:50]):
                encoded[row_index, position, amino_index[residue]] = 1.0
        return encoded

    train_x = encode([row[0] for row in train_rows])
    valid_x = encode([row[0] for row in valid_rows])
    train_y = np.asarray([row[1] < 0.5 for row in train_rows], dtype=np.float32)
    valid_y = np.asarray([row[1] < 0.5 for row in valid_rows], dtype=np.float32)

    tf.random.set_seed(seed)
    surrogate = keras.Sequential([
        layers.Input(shape=(50, len(AMINO_ACIDS))),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.GlobalMaxPooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    positive_n = max(int(train_y.sum()), 1)
    negative_n = len(train_y) - positive_n
    class_weight = {
        0: len(train_y) / max(2 * negative_n, 1),
        1: len(train_y) / max(2 * positive_n, 1),
    }
    surrogate.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="binary_crossentropy")
    history = surrogate.fit(
        train_x, train_y, validation_data=(valid_x, valid_y), epochs=150,
        batch_size=128, class_weight=class_weight,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)],
        verbose=0,
    )
    valid_pred = surrogate(valid_x, training=False).numpy().reshape(-1)
    valid_label = valid_y >= 0.5
    valid_pred_label = valid_pred >= 0.5
    tp = int(np.sum(valid_label & valid_pred_label))
    tn = int(np.sum(~valid_label & ~valid_pred_label))
    fp = int(np.sum(~valid_label & valid_pred_label))
    fn = int(np.sum(valid_label & ~valid_pred_label))
    surrogate_path = output_dir / "cpp_surrogate.weights.h5"
    surrogate.save_weights(surrogate_path)
    metrics = {
        "calibration_csv_sha256": digest_file(calibration_csv),
        "n_total": len(rows),
        "n_train": len(train_rows),
        "n_validation": len(valid_rows),
        "validation_positive_prevalence": float(np.mean(valid_label)),
        "validation_balanced_accuracy": float(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))),
        "validation_positive_precision": float(tp / max(tp + fp, 1)),
        "validation_positive_recall": float(tp / max(tp + fn, 1)),
        "validation_threshold_accuracy": float(np.mean(valid_pred_label == valid_label)),
        "validation_confusion_at_0.50": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "epochs_completed": len(history.history["loss"]),
        "feature_definition": "one-hot residue sequence with two 1D convolution layers; positive class is frozen CPP score < 0.50",
        "weights_sha256": digest_file(surrogate_path),
    }
    (output_dir / "cpp_surrogate_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return surrogate


def optimize_batch(di_model, cpp_surrogate, rng, count, min_length, max_length, iterations, temperature, learning_rate, cpp_weight, cpp_target):
    lengths = rng.integers(min_length, max_length + 1, size=count, dtype=np.int32)
    initial_logits = rng.normal(size=(count, 50, len(AMINO_ACIDS))).astype(np.float32)
    valid = np.arange(50)[None, :] < lengths[:, None]
    valid_tensor = tf.constant(valid)
    attention_mask = tf.constant(valid[:, None, None, :])
    multiplicative_mask = tf.constant(valid[..., None])
    logits = tf.Variable(initial_logits)

    for _ in range(iterations):
        with tf.GradientTape() as tape:
            soft = tf.nn.softmax(logits / temperature, axis=-1)
            hard = tf.one_hot(tf.argmax(soft, axis=-1), depth=len(AMINO_ACIDS), dtype=tf.float32)
            straight_through = tf.stop_gradient(hard - soft) + soft
            di_probability = tf.reshape(di_model([straight_through, attention_mask, multiplicative_mask], training=False), [-1])
            cpp_prediction = tf.reshape(cpp_surrogate(straight_through, training=False), [-1])
            di_loss = -tf.math.log(tf.clip_by_value(di_probability, 1e-8, 1.0))
            cpp_excess = tf.square(tf.nn.relu(cpp_target - cpp_prediction))
            objective = tf.reduce_sum(di_loss + cpp_weight * cpp_excess)
        gradient = tape.gradient(objective, logits)
        gradient = gradient * tf.cast(valid_tensor[..., None], gradient.dtype)
        tf.debugging.assert_all_finite(gradient, "Non-finite DI-CPP generation gradient")
        logits.assign_sub(learning_rate * gradient)

    hard_indices = tf.argmax(logits, axis=-1, output_type=tf.int32)
    hard = tf.one_hot(hard_indices, depth=len(AMINO_ACIDS), dtype=tf.float32)
    di_probability = tf.reshape(di_model([hard, attention_mask, multiplicative_mask], training=False), [-1]).numpy()
    cpp_prediction = tf.reshape(cpp_surrogate(hard, training=False), [-1]).numpy()
    indices = hard_indices.numpy()
    sequences = ["".join(AMINO_ACIDS[index] for index in indices[row, :length]) for row, length in enumerate(lengths)]
    return sequences, lengths.tolist(), di_probability.tolist(), cpp_prediction.tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--calibration-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-unique", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261030, 20261031, 20261032])
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=0.015)
    parser.add_argument("--cpp-weight", type=float, default=0.75)
    parser.add_argument("--cpp-target", type=float, default=0.50)
    parser.add_argument("--cpp-surrogate-threshold", type=float, default=0.50)
    parser.add_argument("--min-length", type=int, default=12)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--di-threshold", type=float, default=0.9)
    parser.add_argument("--max-proposals", type=int, default=3000)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output_dir}")
    if not 1 <= args.min_length <= args.max_length <= 49:
        raise ValueError("Length bounds must satisfy 1 <= min <= max <= 49")
    args.output_dir.mkdir(parents=True)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("GPU is required for this pilot")

    di_model = load_di_model(args.notebook, args.weights)
    cpp_surrogate = train_cpp_surrogate(args.calibration_csv, args.output_dir, args.seeds[0])
    seen = set()
    selected = []
    raw = []
    proposal_index = 0
    started = time.monotonic()
    raw_path = args.output_dir / "all_raw.csv"
    selected_path = args.output_dir / "selected_di_cpp_surrogate_unique.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as raw_handle, selected_path.open("w", newline="", encoding="utf-8") as selected_handle:
        raw_writer = csv.DictWriter(raw_handle, fieldnames=["proposal_index", "seed", "sequence", "length", "di_probability", "cpp_surrogate", "di_pass", "cpp_surrogate_pass", "unique", "selected_unique"])
        selected_writer = csv.DictWriter(selected_handle, fieldnames=["proposal_index", "seed", "sequence", "length", "di_probability", "cpp_surrogate"])
        raw_writer.writeheader()
        selected_writer.writeheader()
        seed_targets = [args.target_unique // len(args.seeds) + int(i < args.target_unique % len(args.seeds)) for i in range(len(args.seeds))]
        for seed, seed_target in zip(args.seeds, seed_targets):
            rng = np.random.default_rng(seed)
            seed_selected_total = 0
            while seed_selected_total < seed_target and len(raw) < args.max_proposals:
                batch_count = min(args.batch_size, args.max_proposals - len(raw))
                sequences, lengths, di_probabilities, cpp_predictions = optimize_batch(
                    di_model, cpp_surrogate, rng, batch_count, args.min_length, args.max_length,
                    args.iterations, args.temperature, args.learning_rate, args.cpp_weight, args.cpp_target,
                )
                for sequence, length, di_probability, cpp_prediction in zip(sequences, lengths, di_probabilities, cpp_predictions):
                    di_pass = di_probability > args.di_threshold
                    cpp_pass = cpp_prediction > args.cpp_surrogate_threshold
                    is_unique = sequence not in seen
                    selected_unique = di_pass and cpp_pass and is_unique and seed_selected_total < seed_target and len(selected) < args.target_unique
                    if selected_unique:
                        seen.add(sequence)
                        record = {"proposal_index": proposal_index, "seed": seed, "sequence": sequence, "length": length, "di_probability": di_probability, "cpp_surrogate": cpp_prediction}
                        selected.append(record)
                        selected_writer.writerow(record)
                        seed_selected_total += 1
                    raw_record = {"proposal_index": proposal_index, "seed": seed, "sequence": sequence, "length": length, "di_probability": di_probability, "cpp_surrogate": cpp_prediction, "di_pass": di_pass, "cpp_surrogate_pass": cpp_pass, "unique": is_unique, "selected_unique": selected_unique}
                    raw.append(raw_record)
                    raw_writer.writerow(raw_record)
                    proposal_index += 1
                raw_handle.flush()
                selected_handle.flush()
                if len(raw) % 500 == 0 or len(selected) >= args.target_unique:
                    print(json.dumps({"raw_n": len(raw), "selected_unique_n": len(selected), "target_unique_n": args.target_unique, "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)

    status = "completed" if len(selected) >= args.target_unique else "proposal_budget_exhausted"
    manifest = {
        "status": status,
        "method": "recorded_weight_DI_led_soft_CPP_surrogate_constraint",
        "model_tensor_sha256": tensor_digest(di_model),
        "notebook_sha256": digest_file(args.notebook),
        "weights_file_sha256": digest_file(args.weights),
        "target_unique": args.target_unique,
        "raw_proposals": len(raw),
        "selected_di_cpp_surrogate_unique": len(selected),
        "di_gate_rate_raw": float(np.mean([row["di_pass"] for row in raw])) if raw else 0.0,
        "cpp_surrogate_gate_rate_raw": float(np.mean([row["cpp_surrogate_pass"] for row in raw])) if raw else 0.0,
        "parameters": {"batch_size": args.batch_size, "seeds": args.seeds, "iterations": args.iterations, "temperature": args.temperature, "learning_rate": args.learning_rate, "cpp_weight": args.cpp_weight, "cpp_target": args.cpp_target, "cpp_surrogate_threshold": args.cpp_surrogate_threshold, "min_length": args.min_length, "max_length": args.max_length, "di_threshold_strictly_greater_than": args.di_threshold, "max_proposals": args.max_proposals},
        "objective": "sum(-log(DI_probability) + cpp_weight * relu(cpp_target-CPP_good_probability)^2); DI remains the primary term",
        "outputs": {"all_raw_csv_sha256": digest_file(raw_path), "selected_csv_sha256": digest_file(selected_path)},
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("status", "raw_proposals", "selected_di_cpp_surrogate_unique", "di_gate_rate_raw", "cpp_surrogate_gate_rate_raw", "elapsed_seconds")}, ensure_ascii=False), flush=True)
    return 0 if status == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
