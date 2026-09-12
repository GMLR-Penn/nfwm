# Boxing Training and Evaluation

The current **stochastic Boxing** workflow is documented in
[stochastic/README.md](stochastic/README.md), with executable settings in
[stochastic/protocol.json](stochastic/protocol.json):

1. Train the old-architecture NFWM, LEWM and SMWM for 50 epochs; use final WM checkpoints.
2. Freeze the world models; jointly train **predictor reward and termination** for 50 epochs.
3. Exclude termination-ineligible checkpoints, then choose minimum validation reward loss;
   fit and independently audit termination calibration.
4. Train scratch BC policies; select positive DEV starts near return 12 for all three models.
5. Initialize imagination RL from BC, with frozen-reference KL=0.1 and no ongoing BC loss;
   do 1K critic warmup + 20K actor updates.
6. Evaluate the final 20K policies and separately the DEV-selected policies on held-out
   environment seeds. Export portable predictor-only checkpoint bundles.

**Encoder reward is not part of this stochastic workflow.** The old model
architecture/checkpoint tensors are kept compatible; the experimental query-reader
architecture is not used. There is no PPO training or data-collection pipeline here.

All prepared datasets remain available on
[Hugging Face: PeterLiZijia/nfwm](https://huggingface.co/datasets/PeterLiZijia/nfwm).
The supplied stochastic train/test files, release revision and SHA-256 hashes
are unchanged; see [stochastic_boxing_dataset.json](stochastic_boxing_dataset.json).

Install from the repository root using Python 3.10:

```bash
python -m pip install -r requirements-boxing.txt
```

Run from scratch, or supply a JSON mapping to existing frozen WM checkpoints:

```bash
python boxing/stochastic/run_pipeline.py \
  --train-dataset /path/to/boxing_rom_cpu_noise025_rgb96_seed1_train.h5 \
  --validation-dataset /path/to/boxing_rom_cpu_noise025_rgb96_seed1_test.h5 \
  --output-dir /path/to/new_run
```

Add `--dry-run` to inspect the protocol without starting training. For downloaded
bundles, inference needs no dataset:

```bash
python boxing/stochastic/evaluate_policy.py \
  --bundle /path/to/downloaded_bundle --output-dir /path/to/new_eval
```

The complete stage contracts, BC gate, calibration rules, seed roles, individual
stage commands, checkpoint paths and export instructions are in the
[stochastic workflow guide](stochastic/README.md).

Ordinary Boxing and older dual-head checkpoint APIs remain documented under
[LEGACY_WORKFLOWS.md](LEGACY_WORKFLOWS.md). They are retained for compatibility,
not as alternative defaults for the current stochastic experiment. Other
environments and their training/evaluation code are unchanged.
