# Stochastic Boxing

This release uses **50% per-emulator-frame Player-2 action replacement**, not
5%. NFWM adds Gaussian image noise with standard deviation **0.05** in RGB
[0,1] units; LEWM and SMWM use clean images. Noisy-input baseline variants,
legacy register-state NFWM, and encoder-reward ablations are not released.
The register-free inverse-query-reader architecture is simply **NFWM**, using
the same `world_models/nfwm.py` as the other tasks.

## Install and evaluate

From the checkout root, after installing `requirements.txt`:

```bash
python -m pip install -r requirements-boxing.txt
python -m world_models download --task boxing --model nfwm --data-root ./artifacts
python -m world_models evaluate --task boxing --model nfwm \
  --data-root ./artifacts --output ./outputs/boxing_nfwm_eval
```

Replace `nfwm` with `lewm` or `smwm`. Downloads include the WM, selected predictor
reward/termination head, calibration, and **final 20K imagination-RL policy**.
BC initialization weights are not published. All released policies are
final-budget checkpoints, not intermediate DEV-best checkpoints; WMs are epoch
50. These tensor-only inference bundles omit optimizer/RNG states and cannot
resume the original training run. Source hashes accompany the conversions.
Unused encoder-probe weights are omitted without changing active model outputs.

Evaluation uses 50 real-environment episodes, sampled actions, and a fresh real
observation every decision (five ALE frames). It is **closed loop**, without
CEM or imagined observations for real action selection. Reward heads are needed
for policy training, not for scoring real episodes. ROMs are not shipped: ALE
must provide a legally usable Boxing ROM. A custom ROM path can be passed to
`python -m boxing.stochastic.evaluate_policy`.

For a locally trained policy:

```bash
python -m world_models evaluate --task boxing --model nfwm \
  --data-root ./artifacts \
  --checkpoint ./outputs/boxing_nfwm/world_models/nfwm/epoch_050.pt \
  --actor-checkpoint ./outputs/boxing_nfwm/policies/nfwm/training/checkpoints/actor_critic_update_021000.pt \
  --output ./outputs/boxing_nfwm_final_eval
```

`021000` includes 1K critic-only warmup: it means **20K actor updates**.

## Train the full pipeline

```bash
python -m world_models download --task boxing --model nfwm \
  --data-root ./artifacts --training
python -m world_models train --task boxing --model nfwm \
  --data-root ./artifacts --output ./outputs/boxing_nfwm --stage all
```

Run the same commands for each baseline. Independent model runs can execute on
GPUs selected with `CUDA_VISIBLE_DEVICES`; batch sizes are never auto-adjusted.
Use tmux or a scheduler for persistence. Without `--stage all`, `train` trains
only the WM, consistent with other tasks. Other stages: `heads`, `bc`, `rl`,
`eval`; they continue an existing pipeline output containing `world_models.json`
and the required preceding stages. Re-running the same pipeline preserves completed receipts and resumes
unfinished head/policy updates. Use a new output directory when changing settings
or data. Standalone WM training supports `--resume` with its full checkpoint.
To reuse independently trained WMs, the lower-level
`python -m boxing.stochastic.run_pipeline --help` accepts a
`--world-model-checkpoints` JSON mapping from each requested model name to its
portable WM checkpoint path, plus explicit train/validation paths.

`configs/boxing/<model>.yaml` configures each WM; `configs/boxing/pipeline.yaml`
configures the actor-critic backbone and downstream stages. Override with
`--config` and `--pipeline-config`. The policy is a separate two-layer,
eight-head, width-256 cross-attention network with learned actor/value queries,
not an extra trainable layer attached to the frozen WM Transformer.
`configs/boxing/dataset.json` records immutable supplied-data hashes. PPO training
and data collection are outside this repository's reproduction scope.

## Fixed protocol

1. **WM:** 50 epochs, batch 128, context 3, seed 3072, AdamW lr 5e-5,
   weight decay 1e-3, BF16, warmup/cosine schedule. No reward losses. NFWM uses
   learned Gaussian sigma and inverse-action CE weight .1; LEWM uses SIGReg
   weight .09; SMWM uses inverse-action CE weight 1. Use final epoch 50.
2. **Frozen predictor reward + termination:** jointly train 50 epochs,
   batch 128, lr 5e-5 with cosine decay to 5e-7. The head is LayerNorm ->
   Linear(256) -> GELU -> Linear(2), reading detached final Transformer hidden
   features. NFWM applies it per patch then averages the scalar outputs;
   baselines use vector features. Loss is reward SmoothL1 plus termination BCE
   with positive weight 1000. Targets `reward[t]`, `terminated[t]` describe
   `(observation[t], action[t], observation[t+1])`. Truncation is not termination.
3. **Head selection:** minimize natural validation reward loss among checkpoints
   passing the cross-fit termination gate. Calibrated NLL/Brier must each be
   <=1.25 times the constant-prevalence baseline, with mean probability/prevalence
   in [.25,4]. Fit monotone affine calibration on selection episodes (initialized
   with analytical `-log(1000)` correction), then audit on disjoint episodes.
   Failed gates stop the pipeline. Policy returns never select reward heads.
4. **BC:** scratch training, fixed 30K updates, sampled DEV every 1K on 30
   episodes. Independently select each model's highest DEV return, earliest tie.
   No return-matching gate and no heldout-based selection.
5. **Imagination RL:** initialize from BC and freeze it as a conditional KL
   reference. 1K critic-only warmup then 20K actor updates; horizon 20, batch 32,
   context 3, gamma .985, lambda .95, lr 1e-4, z-score advantages. Loss is
   REINFORCE + .5 value loss - .001 entropy + .1 KL(current || frozen BC).
   No ongoing BC loss or global action prior. **NFWM actor/critic/reference read
   conditional means, but dynamics and predictor rewards keep sampled states.**
   Initial real states and evaluation observations use NFWM's noisy encoder.
   Baseline latent predictions remain deterministic.
6. **Evaluation:** sampled DEV every 1K actor updates. Primary heldout is final
   20K; secondary is DEV-selected (possibly BC), explicitly labelled. DEV seeds
   32010001–32010030; heldout 32020001–32020050; policy seed 32030001. Episode
   confidence intervals do not include training-seed uncertainty.

## Data and validation

The unchanged dataset is on [Hugging Face](https://huggingface.co/datasets/PeterLiZijia/nfwm/tree/main/datasets/boxing/stochastic_rom_cpu_noise050_tempered_multickpt30).
It mixes ten checkpoints from one PPO run, with stronger checkpoints temperature
adjusted. The collection target was approximately 30 return; the actual combined
mean is **25.30**, not exactly 30.

| Split | Episodes | Transitions |
|---|---:|---:|
| Train | 660 | 930,868 |
| Test / offline validation | 70 | 98,760 |

Materialized 96x96 RGB uint8 clips never cross episode boundaries. Frame skip
is already applied in stored transitions, not repeated by the reader. P2 audit
actions are not model inputs. Sticky actions are disabled. With probability .5
per microframe, the ROM teacher's action is replaced by a uniformly chosen
**different** ALE-18 action, not once per five-frame decision.

`test.h5` is offline validation, not untouched final policy evaluation. Its 70
episodes split into 35 head-selection/calibration-fit and 35 audit episodes
(seed 20260908). Policy heldout testing uses fresh environment seeds. No dataset
files are regenerated, resplit, or rewritten by training.

Active model, head and policy computations match the research implementation.
Scratch retraining is not promised to recreate identical weights bit-for-bit:
removing unused modules changes initialization RNG consumption, and library,
hardware and execution-order differences can change trajectories. See
[release validation](validation.md) for the checks actually performed.
