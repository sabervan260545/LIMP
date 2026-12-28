# Draft: frozen QC/MIC auxiliary-head DI addition

- Add an independently runnable TensorFlow auxiliary-head DI module, preserving historical DI/AR code.
- Preserve deployed loss 1:2:1, DI tensor identity, and exact saved weights; no L1 or geometry objective is added.
- Pair source with the separate model/evidence asset containing the existing 100k selected pool and all 102010 proposals.
- Publish architecture-only and length-only runtime inputs with explicit transformation hashes; preserve the original offline reuse guards.
- Record ablation time ordering, evaluator-label dependence and incomplete training provenance.

This is a new software/data release around existing scientific runs. The release authors are listed in `CITATION.cff` in the supplied order. Code is MIT-licensed. CC BY 4.0 is proposed for the separate data package, pending final rights and attribution confirmation. Release tag, publication date and DOI are unassigned.
