# Reproducibility and transformed inputs

The added service and offline generator files are byte-identical to the supplied recorded source. Model weight bytes are unchanged. Public packaging produces derived inputs, not a replacement historical run:

1. The architecture-only notebook preserves the source between `class SelfAttention_averaged` and the original split-import marker verbatim. Execution outputs, training cells and original paths are removed. The loader extracts the same architecture and checks the recorded DI tensor digest after loading weights.
2. The length-only CSV preserves all 100,000 original rows and their order. Filtering lengths to 12–28 yields the exact ordered empirical array used by the online service. Its full-file SHA differs from the calibration table.
3. The calibration projection preserves sequence, length and the three formal-QC/MIC/geometry labels in source order. It contains generated calibration sequences, not the original classifier FASTAs. Its SHA differs from the full 164 MB historical table.

The unmodified offline runner intentionally checks the original full calibration SHA when reusing frozen heads. Passing the projected table into the historical reuse mode will fail this guard. The publication bundle does not weaken that check or pretend to replay the original run. Use the private full-input handoff to execute a strict historical replay, or separately register a new generation/training run using the projected inputs. Never overwrite the old manifest or present that new run as the historical 100k result.

Runtime service loading and ordered-input equivalence are checked for this public candidate. No new sequence generation, training, downstream service prediction or ranking is required for packaging. The final external technical report states the actual checks performed and does not claim cross-platform numerical identity.

Evidence files retain negative and limiting findings. Bootstrap intervals in saved evidence retain their original sampling units; the 100k pool is one complete generated pool, not 100k independent experimental replications.
