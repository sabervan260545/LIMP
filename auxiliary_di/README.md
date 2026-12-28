# LIMP-DI + frozen formal-QC/MIC heads

This additive module preserves the deployed generator source and historical offline runner. It requires its own TensorFlow environment, independent of the repository's PyTorch AR installation.

## Install and run

Use Linux/WSL2 and Python 3.10. Download the paired model/evidence ZIP separately, verify its SHA-256, and extract it to a temporary directory outside the source repository. The model files are under `auxiliary_di/artifacts/` inside that ZIP. For local execution, copy only that `artifacts/` directory into this source tree at `auxiliary_di/artifacts/`. Do not copy the ZIP's root metadata over the source repository files.

```bash
python3.10 -m venv .venv-di
source .venv-di/bin/activate
python -m pip install -r auxiliary_di/requirements.txt
python auxiliary_di/verify_publication.py --artifacts auxiliary_di/artifacts

export LIMP_DI_NOTEBOOK="$PWD/auxiliary_di/artifacts/gen_20250108.ipynb"
export LIMP_DI_WEIGHTS="$PWD/auxiliary_di/artifacts/best_classifier.weights.h5"
export LIMP_DI_HEAD_DIR="$PWD/auxiliary_di/artifacts/frozen_heads"
export LIMP_DI_LENGTH_REFERENCE="$PWD/auxiliary_di/artifacts/liup_qc_ranked.csv"
export LIMP_DI_HOST=127.0.0.1
export LIMP_DI_PORT=8011
export LIMP_DI_DEVICE=/CPU:0
export CUDA_VISIBLE_DEVICES=-1
python auxiliary_di/service/app.py
```

For GPU use, configure the appropriate driver/runtime, then set `CUDA_VISIBLE_DEVICES=0` and `LIMP_DI_DEVICE=/GPU:0`. The captured Linux environment is recorded in `requirements.linux.freeze.txt`; it is not a cross-platform lockfile.

```bash
curl http://127.0.0.1:8011/health
curl http://127.0.0.1:8011/generate \
  -H 'Content-Type: application/json' \
  --data '{"n":5,"seed":20261208,"iterations":500,"temperature":0.3,"learning_rate":0.015}'
```

The service accepts at most 256 sequences per request, samples lengths from the supplied empirical reference, defaults to 12–28 residues and DI>0.9, and uses loss `-log(p_DI)-2log(p_QC)-log(p_MIC)`. Generation optimizes input logits, not network parameters. Online and offline batch scheduling differ: equal seeds do not establish identical outputs across entry points.

The model asset contains an architecture-only notebook derived from the original notebook and an ordered length-only table. The exact architecture source fragment and length array were preserved; their file hashes differ from the historical full inputs. See `MODEL_PROVENANCE.json` and `docs/REPRODUCIBILITY.md` before using the offline training/generation scripts.
