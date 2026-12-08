# MCR-Bench paper runs

The default runner uses the fixed 4,500-question answer comparison and a separate
100-question MSE panel. It calls the shared final-hidden and flip-rate runners;
model/tokenizer revisions come from `tests/model_identity.py`.

On H100, reconstruct the FP32 generation-hidden reference:

```bash
python3 tests/mcr-bench/protocol.py rebuild-hidden \
  --output-dir output/mcr-paper-reference-hidden
```

This uses the saved prompt IDs and original batch order, captures generation-time
`forward.norm.hidden`, and checks that the generated continuation tokens match
the originals. Copy this reference directory to each GPU machine, then run:

```bash
python3 tests/mcr-bench/run.py --run-id paper_a100 --all-models \
  --generation-dir output/mcr-paper-reference-hidden
```

Use `paper_h100` and `paper_mi300x` on the other machines. The wrapper prepares
fixed answer anchors, replays the original 100 questions, then generates all
4,500 candidate answers. `--dry-run` prints commands.

The compact `data/` inputs contain the original prompts, question IDs, final
answers, candidate evidence and 100-question FP32 token trajectories.
Qwen3-8B/14B and Llama reference answers combine the H100 FP32 candidate run with
the unanimous answer elsewhere; Qwen3-32B and DeepSeek use full H100 FP32.
The 100-question MSE panel has its own question IDs and token trajectories.
`protocol.py prepare-prompts --output-dir PATH` can materialize the answer anchor
separately; `score.py` rescores saved generations against it. Registered terminal
EOS is stripped before parsing; F/F agrees.

FP32 candidate comparisons execute all 4,500 questions. Hidden reconstruction
uses the fixed generation settings and token trajectories.

Per-model MSE and flip metrics are written under
`tests/final-hidden-mse/results/` and `tests/flip-rate-analysis/results/`.
