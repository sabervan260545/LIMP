import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_liup_original_keras.py"
SPEC = importlib.util.spec_from_file_location("liup_original_keras_training", SCRIPT)
TRAINER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAINER)


def test_original_fasta_preserves_order_and_duplicates(tmp_path):
    source = tmp_path / "sequences.fasta"
    source.write_text(">first\nARND\n>second\nACDE\n>third\nARND\n")
    assert TRAINER.read_sequences(source) == ["ARND", "ACDE", "ARND"]


@pytest.mark.parametrize("content", ["", ">first\nAX\n", ">first\n\n", ">first\nARN\nDCQ\n"])
def test_invalid_or_multiline_fasta_is_not_silently_changed(tmp_path, content):
    source = tmp_path / "sequences.fasta"
    source.write_text(content)
    with pytest.raises(ValueError):
        TRAINER.read_sequences(source)


def test_input_digest(tmp_path):
    source = tmp_path / "input.txt"
    source.write_bytes(b"abc")
    assert TRAINER.digest(source) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_parse_args_supports_recorded_hyperparameters():
    args = TRAINER.parse_args([
        "--notebook", "notebook.ipynb", "--positive", "positive.fasta",
        "--negative", "negative.fasta", "--output-dir", "output",
        "--learning-rate", "1e-5", "--batch-size", "256", "--patience", "50",
    ])
    assert args.learning_rate == 1e-5
    assert args.batch_size == 256
    assert args.patience == 50
    assert args.epochs == 3000


def test_parse_args_preserves_previous_training_defaults():
    args = TRAINER.parse_args([
        "--notebook", "notebook.ipynb", "--positive", "positive.fasta",
        "--negative", "negative.fasta", "--output-dir", "output",
    ])
    assert args.learning_rate == 3e-4
    assert args.batch_size == 512
    assert args.patience == 300
    assert args.epochs == 3000
    assert args.seed == 0
