"""Retrain the original notebook architecture without changing its source."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_sequences(path):
    lines = Path(path).read_text().splitlines()
    sequences = [line.strip() for line in lines if not line.startswith(">")]
    if not sequences or any(not sequence or set(sequence) - set("ARNDCQEGHILKMFPSTWYV") for sequence in sequences):
        raise ValueError(f"Invalid original notebook input: {path}")
    if sum(line.startswith(">") for line in lines) != len(sequences):
        raise ValueError("Expected the notebook's single-line FASTA record format")
    return sequences


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--positive", type=Path, required=True)
    parser.add_argument("--negative", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.learning_rate <= 0 or args.batch_size <= 0 or args.patience <= 0 or args.epochs <= 0:
        raise ValueError("learning rate, batch size, patience, and epochs must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir
    (output / "manifest.json").write_text(json.dumps({"status": "initializing", "pid": os.getpid()}))
    import numpy as np
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    import keras_nlp
    from sklearn.model_selection import StratifiedShuffleSplit

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("No GPU visible; refusing unintentional CPU training")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    inputs_dir = output / "inputs"
    inputs_dir.mkdir()
    for path in (args.notebook, args.positive, args.negative):
        shutil.copy2(path, inputs_dir / path.name)
    positives = read_sequences(inputs_dir / args.positive.name)
    negatives = read_sequences(inputs_dir / args.negative.name)
    sequences = positives + negatives
    max_length = max(map(len, sequences))
    alphabet = np.array(list("ARNDCQEGHILKMFPSTWYV"))
    encoded = np.zeros((len(sequences), max_length, 20), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        for column, residue in enumerate(sequence):
            encoded[row, column] = residue == alphabet
    labels = np.array([1] * len(positives) + [0] * len(negatives))
    valid = np.any(encoded != 0, axis=-1)
    attention_mask = valid[:, None, None, :]
    multiplicative_mask = valid[..., None]
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
    train_indices, validation_indices = next(split.split(encoded, labels))
    np.savez(output / "split_indices.npz", train=train_indices, validation=validation_indices)
    notebook = json.loads((inputs_dir / args.notebook.name).read_text())
    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    architecture = source[source.index("class SelfAttention_averaged"):source.index("from sklearn.model_selection import StratifiedShuffleSplit")]
    (output / "original_architecture.py").write_text(architecture)
    scope = dict(tf=tf, keras=keras, layers=layers, keras_nlp=keras_nlp, max_length=max_length)
    exec(compile(architecture, str(output / "original_architecture.py"), "exec"), scope)
    model = scope["model"]
    model.compile(loss=keras.losses.BinaryCrossentropy(), optimizer=keras.optimizers.Adam(args.learning_rate), metrics=["acc"])
    (output / "model_summary.txt").write_text("")
    with (output / "model_summary.txt").open("w") as handle:
        model.summary(print_fn=lambda line: handle.write(line + "\n"))
    train_set = set(sequences[index] for index in train_indices)
    validation_set = set(sequences[index] for index in validation_indices)
    manifest = {
        "status": "training", "pid": os.getpid(), "version": "original_keras_retrained_not_historical_weights",
        "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "inputs": {path.name: digest(inputs_dir / path.name) for path in (args.notebook, args.positive, args.negative)},
        "positive_count": len(positives), "negative_count": len(negatives), "max_length": max_length,
        "alphabet": "".join(alphabet), "parameter_count": model.count_params(),
        "train_count": len(train_indices), "validation_count": len(validation_indices),
        "cross_label_overlap": len(set(positives) & set(negatives)),
        "train_validation_exact_overlap": len(train_set & validation_set),
        "tensorflow": tf.__version__, "keras_nlp": keras_nlp.__version__, "python": sys.version,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "compatibility_changes": [
            "Original data filenames resolved explicitly; source files copied and hashed.",
            "One-hot arrays stored as float32 instead of float64; values unchanged.",
            "Multiplicative masks explicitly have shape (batch, length, 1).",
            "Seed 0 and deterministic operations added; original initialization seed was unspecified.",
            "Weights-only HDF5 checkpoints avoid custom-layer full-model serialization ambiguity.",
            "Dedicated TF 2.15.1 container; actual Python version recorded above; original notebook recorded Python 3.8.18.",
            "Original pooling and attention architecture retained without corrections.",
        ],
        "evaluation_limit": "Validation is used for model selection, not an independent test set; no homology-separated split.",
        "data_provenance_limit": "Recovered original-named FASTAs; no historical hash proves identity with the files used in the original training.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "requirements.lock.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    shutil.copy2(__file__, output / Path(__file__).name)
    training_inputs = [encoded[train_indices], attention_mask[train_indices], multiplicative_mask[train_indices]]
    validation_inputs = [encoded[validation_indices], attention_mask[validation_indices], multiplicative_mask[validation_indices]]
    best = output / "best_classifier.weights.h5"

    class Progress(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            (output / "progress.json").write_text(json.dumps({"epoch": epoch + 1, "elapsed_seconds": time.monotonic() - started, **{key: float(value) for key, value in (logs or {}).items()}}))

    callbacks = [
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.ModelCheckpoint(str(best), monitor="val_acc", mode="max", save_best_only=True, save_weights_only=True),
        keras.callbacks.EarlyStopping(monitor="val_acc", mode="max", patience=args.patience),
        keras.callbacks.CSVLogger(str(output / "history.csv")), Progress(),
    ]
    print(json.dumps(manifest, indent=2), flush=True)
    started = time.monotonic()
    history = model.fit(training_inputs, labels[train_indices], validation_data=(validation_inputs, labels[validation_indices]), shuffle=True, batch_size=args.batch_size, epochs=args.epochs, verbose=2, callbacks=callbacks)
    if not all(np.isfinite(values).all() for values in history.history.values()):
        raise RuntimeError("Non-finite training metrics; refusing to mark complete")
    model.save_weights(str(output / "last_classifier.weights.h5"))
    model.load_weights(str(best))
    metrics = model.evaluate(validation_inputs, labels[validation_indices], batch_size=args.batch_size, verbose=0, return_dict=True)
    probabilities = model.predict(validation_inputs, batch_size=args.batch_size, verbose=0).reshape(-1)
    np.savez(output / "validation_predictions.npz", indices=validation_indices, labels=labels[validation_indices], probabilities=probabilities)
    reloaded_scope = dict(tf=tf, keras=keras, layers=layers, keras_nlp=keras_nlp, max_length=max_length)
    exec(compile(architecture, "original_architecture.py", "exec"), reloaded_scope)
    reloaded = reloaded_scope["model"]
    reloaded.load_weights(str(best))
    sample = [values[:8] for values in validation_inputs]
    difference = float(np.max(np.abs(model(sample, training=False).numpy() - reloaded(sample, training=False).numpy())))
    np.testing.assert_allclose(model(sample, training=False).numpy(), reloaded(sample, training=False).numpy(), atol=1e-6)
    logits = tf.Variable(tf.random.normal((8, max_length, 20)))
    with tf.GradientTape() as tape:
        relaxed = tf.nn.softmax(logits / 0.3, axis=-1)
        probability = reloaded([relaxed, sample[1], sample[2]], training=False)
        objective = -tf.math.log(probability) + 0.1 * tf.reduce_sum(tf.abs(relaxed), axis=-1)
        loss = tf.reduce_sum(objective)
    gradient = tape.gradient(loss, logits)
    tf.debugging.assert_all_finite(gradient, "Invalid classifier input gradient")
    if not bool(tf.reduce_any(gradient != 0)):
        raise RuntimeError("Zero input gradient")
    manifest.update(status="completed", epochs_completed=len(history.epoch), elapsed_seconds=time.monotonic() - started,
                    best_epoch=int(np.argmax(history.history["val_acc"])) + 1, best_validation_metrics=metrics,
                    best_weights_sha256=digest(best), reload_max_absolute_error=difference, input_gradient_check="passed")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if "--output-dir" in sys.argv:
            directory = Path(sys.argv[sys.argv.index("--output-dir") + 1])
            manifest_path = directory / "manifest.json"
            if manifest_path.exists():
                record = json.loads(manifest_path.read_text())
                if record.get("status") in {"initializing", "training"} and record.get("pid") == os.getpid():
                    record.update(status="failed", error=traceback.format_exc())
                    manifest_path.write_text(json.dumps(record, indent=2))
        raise
