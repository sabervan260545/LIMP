"""Online service for the frozen LIMP-DI + formal-QC/MIC generator."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import threading
from pathlib import Path
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import keras_nlp
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
EXPECTED_DI_TENSOR_SHA256 = "280ffc2b591df6f37f64476488f0db299c013bc06ccf0df14e0f999c7ea9e15d"

NOTEBOOK_PATH = Path(os.environ.get("LIMP_DI_NOTEBOOK", "/app/models/gen_20250108.ipynb"))
DI_WEIGHTS_PATH = Path(os.environ.get("LIMP_DI_WEIGHTS", "/app/models/best_classifier.weights.h5"))
HEAD_DIR = Path(os.environ.get("LIMP_DI_HEAD_DIR", "/app/models/frozen_heads"))
LENGTH_REFERENCE_PATH = Path(
    os.environ.get(
        "LIMP_DI_LENGTH_REFERENCE",
        "/app/models/liup_qc_ranked.csv",
    )
)
DEVICE_NAME = os.environ.get("LIMP_DI_DEVICE", "/GPU:0")
MAX_REQUEST_N = int(os.environ.get("LIMP_DI_MAX_REQUEST_N", "256"))

di_model: keras.Model | None = None
heads: dict[str, keras.Model] = {}
length_reference: np.ndarray | None = None
artifact_metadata: dict[str, object] = {}
generation_lock = threading.Lock()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact(path: Path) -> dict[str, object]:
    return {
        "path": str(path),
        "exists": path.is_file(),
        "size_bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path),
    }


def tensor_digest(model: keras.Model) -> str:
    digest = hashlib.sha256()
    for weights in model.get_weights():
        digest.update(str(weights.shape).encode())
        digest.update(str(weights.dtype).encode())
        digest.update(weights.tobytes())
    return digest.hexdigest()


def load_di_model() -> keras.Model:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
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
    exec(compile(architecture, str(NOTEBOOK_PATH), "exec"), scope)
    model = scope["model"]
    model.load_weights(DI_WEIGHTS_PATH)
    observed = tensor_digest(model)
    if observed != EXPECTED_DI_TENSOR_SHA256:
        raise RuntimeError(f"Unexpected DI model tensor hash: {observed}")
    return model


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


def encode(sequences: list[str]) -> np.ndarray:
    alphabet = {residue: index for index, residue in enumerate(AMINO_ACIDS)}
    values = np.zeros((len(sequences), 50, len(AMINO_ACIDS)), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        for position, residue in enumerate(sequence[:50]):
            values[row, position, alphabet[residue]] = 1.0
    return values


def read_length_reference() -> np.ndarray:
    lengths: list[int] = []
    with LENGTH_REFERENCE_PATH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                length = int(row.get("length") or len(str(row.get("sequence") or "")))
            except (TypeError, ValueError):
                continue
            if 12 <= length <= 28:
                lengths.append(length)
    if not lengths:
        raise RuntimeError("No valid length reference rows found")
    return np.asarray(lengths, dtype=np.int32)


def score_sequences(sequences: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    assert di_model is not None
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


def optimize(
    initial_logits: np.ndarray,
    lengths: np.ndarray,
    iterations: int,
    temperature: float,
    learning_rate: float,
    objective_weights: dict[str, float],
) -> tuple[list[str], np.ndarray, dict[str, np.ndarray]]:
    assert di_model is not None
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
            masked_input = straight_through * tf.cast(valid_tensor[..., None], tf.float32)
            di = tf.reshape(di_model([masked_input, attention_mask, multiplicative_mask], training=False), [-1])
            objective = -tf.math.log(tf.clip_by_value(di, 1e-6, 1.0))
            for name, weight in objective_weights.items():
                probability = tf.reshape(heads[name](masked_input, training=False), [-1])
                objective -= weight * tf.math.log(tf.clip_by_value(probability, 1e-6, 1.0))
            objective = tf.reduce_sum(objective)
        gradient = tape.gradient(objective, logits)
        tf.debugging.assert_all_finite(gradient, "Non-finite LIMP-DI generation gradient")
        logits.assign_sub(learning_rate * gradient)
    indices = tf.argmax(logits, axis=-1, output_type=tf.int32)
    hard = tf.one_hot(indices, depth=len(AMINO_ACIDS), dtype=tf.float32)
    masked_hard = hard * tf.cast(valid_tensor[..., None], tf.float32)
    di = tf.reshape(di_model([masked_hard, attention_mask, multiplicative_mask], training=False), [-1]).numpy()
    scores = {name: tf.reshape(model(masked_hard, training=False), [-1]).numpy() for name, model in heads.items()}
    index_array = indices.numpy()
    sequences = [
        "".join(AMINO_ACIDS[index] for index in index_array[row, :length])
        for row, length in enumerate(lengths)
    ]
    return sequences, di, scores


def load_models() -> None:
    global di_model, heads, length_reference, artifact_metadata
    if di_model is not None:
        return
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    with tf.device(DEVICE_NAME):
        di_model = load_di_model()
        for name in ("formal_qc_good", "formal_mic_good"):
            model = build_head()
            path = HEAD_DIR / f"{name}.weights.h5"
            model.load_weights(path)
            heads[name] = model
    length_reference = read_length_reference()
    artifact_metadata = {
        "device": DEVICE_NAME,
        "di_model": artifact(DI_WEIGHTS_PATH),
        "notebook": artifact(NOTEBOOK_PATH),
        "formal_qc_head": artifact(HEAD_DIR / "formal_qc_good.weights.h5"),
        "formal_mic_head": artifact(HEAD_DIR / "formal_mic_good.weights.h5"),
        "length_reference": artifact(LENGTH_REFERENCE_PATH),
        "di_tensor_sha256": tensor_digest(di_model),
        "objective": {"di": 1.0, "formal_qc_good": 2.0, "formal_mic_good": 1.0},
        "di_gate": "> 0.9",
        "length_policy": "empirical reference lengths restricted to 12-28",
    }


def health() -> dict[str, object]:
    ready = di_model is not None and len(heads) == 2 and length_reference is not None
    return {
        "status": "ready" if ready else "not_ready",
        "service": "limp-di-auxhead-mic-generator",
        "version": "1.0.0",
        "model_type": "keras_di_plus_frozen_formal_qc_mic_heads",
        "generation_modes": ["di_formal_mic"],
        "metadata": artifact_metadata,
        "max_request_n": MAX_REQUEST_N,
    }


def _number(payload: dict[str, Any], key: str, default: Any, cast: type, minimum: float, maximum: float) -> Any:
    value = payload.get(key, default)
    try:
        value = cast(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be numeric") from error
    if value < minimum or value > maximum:
        raise ValueError(f"{key} must be in [{minimum}, {maximum}]")
    return value


def parse_request(payload: dict[str, Any]) -> dict[str, Any]:
    n = payload.get("n")
    num_samples = payload.get("num_samples")
    if n is not None and num_samples is not None and int(n) != int(num_samples):
        raise ValueError("n and num_samples must agree")
    count = int(n if n is not None else num_samples if num_samples is not None else 5)
    if not 1 <= count <= MAX_REQUEST_N:
        raise ValueError(f"n must be in [1, {MAX_REQUEST_N}]")
    result = {
        "count": count,
        "min_length": int(_number(payload, "min_length", 12, int, 12, 28)),
        "max_length": int(_number(payload, "max_length", 28, int, 12, 28)),
        "iterations": int(_number(payload, "iterations", 500, int, 1, 1000)),
        "temperature": float(_number(payload, "temperature", 0.3, float, 1e-6, 2.0)),
        "learning_rate": float(_number(payload, "learning_rate", 0.015, float, 1e-6, 0.1)),
        "di_threshold": float(_number(payload, "di_threshold", 0.9, float, 0.0, 1.0)),
        "seed": payload.get("seed"),
    }
    if result["min_length"] > result["max_length"]:
        raise ValueError("min_length cannot exceed max_length")
    if result["seed"] is not None:
        result["seed"] = int(result["seed"])
    return result


def generate(request: dict[str, Any]) -> dict[str, object]:
    if di_model is None or len(heads) != 2 or length_reference is None:
        raise RuntimeError(artifact_metadata.get("load_error", "models not ready"))
    if request["min_length"] > request["max_length"]:
        raise ValueError("min_length cannot exceed max_length")
    count = int(request["count"])
    seed = int(request["seed"] if request["seed"] is not None else np.random.SeedSequence().entropy)
    accepted: list[dict[str, object]] = []
    seen: set[str] = set()
    objective_weights = {"formal_qc_good": 2.0, "formal_mic_good": 1.0}
    with generation_lock:
        for attempt in range(4):
            needed = count - len(accepted)
            if needed <= 0:
                break
            rng = np.random.default_rng(seed + attempt)
            lengths = rng.choice(length_reference, size=max(needed * 2, needed), replace=True)
            lengths = np.clip(lengths, request["min_length"], request["max_length"]).astype(np.int32)
            initial = rng.normal(size=(len(lengths), 50, len(AMINO_ACIDS))).astype(np.float32)
            sequences, di, scores = optimize(
                initial,
                lengths,
                request["iterations"],
                request["temperature"],
                request["learning_rate"],
                objective_weights,
            )
            for index, sequence in enumerate(sequences):
                if float(di[index]) <= request["di_threshold"] or sequence in seen:
                    continue
                seen.add(sequence)
                accepted.append({
                    "sequence": sequence,
                    "length": len(sequence),
                    "di_probability": float(di[index]),
                    "formal_qc_good_probability": float(scores["formal_qc_good"][index]),
                    "formal_mic_good_probability": float(scores["formal_mic_good"][index]),
                })
                if len(accepted) == count:
                    break
    if len(accepted) != count:
        raise RuntimeError(f"DI gate yielded {len(accepted)}/{count} unique candidates")
    return {
        "generator": "LIMP-DI auxiliary-head MIC",
        "version": "1.0.0",
        "seed": seed,
        "generated_count": len(accepted),
        "objective": {"di": 1.0, "formal_qc_good": 2.0, "formal_mic_good": 1.0},
        "di_gate": f"> {request['di_threshold']}",
        "sequences": [row["sequence"] for row in accepted],
        "metadata": accepted,
    }


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "LIMP-DI/1.0"

    def _send(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") == "/health":
            self._send(HTTPStatus.OK, health())
        else:
            self._send(HTTPStatus.NOT_FOUND, {"detail": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/generate":
            self._send(HTTPStatus.NOT_FOUND, {"detail": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 2_000_000:
                raise ValueError("request body is too large")
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            result = generate(parse_request(payload))
            self._send(HTTPStatus.OK, result)
        except ValueError as error:
            self._send(HTTPStatus.UNPROCESSABLE_ENTITY, {"detail": str(error)})
        except RuntimeError as error:
            self._send(HTTPStatus.SERVICE_UNAVAILABLE, {"detail": str(error)})
        except Exception as error:  # fail closed without exposing a traceback
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"detail": f"{type(error).__name__}: {error}"})

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}", flush=True)


def main() -> None:
    try:
        load_models()
    except Exception as error:
        artifact_metadata["load_error"] = f"{type(error).__name__}: {error}"
        print(json.dumps({"status": "not_ready", "error": artifact_metadata["load_error"]}), flush=True)
    host = os.environ.get("LIMP_DI_HOST", "0.0.0.0")
    port = int(os.environ.get("LIMP_DI_PORT", "8000"))
    server = ThreadingHTTPServer((host, port), RequestHandler)
    print(json.dumps(health(), ensure_ascii=False), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
