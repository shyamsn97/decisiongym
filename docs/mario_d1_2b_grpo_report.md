# Pure RL (GRPO) on `LiquidAI/d1-2B` for Super Mario Bros (World 1-1)

**Date:** December 1, 2026  
**Codebase:** `decisiongym` + `envs/mario.py` + `examples/modal_mario_rl.py`  
**Hardware:** Modal NVIDIA L40S (1 GPU per run)

---

## 1. Executive Summary

We trained **`LiquidAI/d1-2B`** (a 1.93B-parameter System-1 VLM decision model) on **Super Mario Bros World 1-1** using **pure online RL (GRPO)** with **zero expert demonstrations and zero SFT**.

- **Zero-shot `LiquidAI/d1-2B`** achieved a greedy return of **`8.70`** (34 steps, falling into the first pit).
- **GRPO v1** (`lr=2e-5, kl_coef=0.05, entropy_coef=0.02`, 50 iters) improved greedy eval to **`34.48`** (57 steps), but stochastic group mean barely moved (`14.29` → `15.46`) because KL + entropy regularization pinned the policy near uniform (`~1.50 / 1.79` nats).
- **GRPO v2** (`lr=1e-4, kl_coef=0.005, entropy_coef=0.0`, 50 iters) achieved a **~8× jump in greedy return (`69.19`, surviving the full 15s timer / 63 steps)** and raised the **stochastic 8-episode training mean from `18.89` (first 10 iters) → `58.59` (last 10 iters)** (peaking at `67.05` group mean / `69.19` single episode).

---

## 2. Experimental Setup

### Environment
- **Game:** Super Mario Bros World 1-1 (`envs/mario.py`, backed by `PlayAstar.jar` + `LiveFrameMarioBatch.java` via JPype)
- **Wrappers:** `ActionHistory(size=4)` → `DecisionWrapper(image_size=(256, 240))`
- **Action Space (`Discrete(6)`):** `noop`, `left`, `right`, `jump`, `left_jump`, `right_jump`
- **Timing:** `timer=15` in-game seconds, `action_repeat=8` simulator frames per decision step

### Model & Differentiable Forward Pass
- **Base model:** `LiquidAI/d1-2B` (`LFM3-VL-2B`, loaded via `TransformersDecisionPolicy`)
- **Differentiable System-1 forward pass (`decisiongym/policy.py`):**
  - Renders prompts with `d1`'s native `prompt.Choice`, `prompt.render`, `prompt.aliases`, and `media.template_markup(processor, "image")`.
  - Runs the forward pass inside `d1`'s `state_attention(model, prompt_lens)` context manager (bidirectional attention over state/image/question, causal on readout token) **without** calling `model.system_one()` (which fuses projections and breaks LoRA).
  - Extracts exact differentiable logits over the 6 action alias tokens in a single forward pass.
  - Computes frozen reference logits for KL via `model.disable_adapter()`.
- **LoRA config (`peft`):**
  - `r=16`, `lora_alpha=32`, `lora_dropout=0.05`
  - `target_modules`: `["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "gate_proj", "w1", "w2", "w3"]`
  - `exclude_modules`: `r".*vision_tower.*"` (vision encoder frozen)
  - Trainable parameters: **`16,468,736 / 1,934,650,624` (`0.8513%`)**

### RL Algorithm
- **Trainer:** `decisiongym.train.GRPOTrainer`
- **Rollouts:** `group_size=8` parallel Mario environments per iteration, `update_epochs=2`, `micro_batch_size=2`
- **Checkpoint export:** Merges LoRA adapter (`merge_and_unload()`) and copies `d1`'s `*.py`, `LICENSE*`, `calibration.json`, and `auto_map` into `config.json` so the merged checkpoint remains loadable via `AutoModel.from_pretrained(..., trust_remote_code=True)`.

---

## 3. Results Comparison

| Metric | Zero-Shot (`d1-2B`) | GRPO v1 (50 iters) | GRPO v2 (50 iters) |
|---|---:|---:|---:|
| **Hyperparameters** | — | `lr=2e-5, kl=0.05, ent=0.02` | `lr=1e-4, kl=0.005, ent=0.0` |
| **Greedy Eval Return** | `8.70` | `34.48` | **`69.19`** |
| **Greedy Eval Steps** | `34` (died in pit 1) | `57` | **`63`** (full timer survived) |
| **Train Mean (iters 0–9)** | — | `14.29` | `18.89` |
| **Train Mean (iters 40–49)** | — | `15.46` | **`58.59`** |
| **Peak Group Mean Return** | — | `24.15` (iter 30) | **`67.05`** (iter 43) |
| **Peak Episode Return** | — | `45.97` (iter 36) | **`69.19`** (iter 47) |
| **Final Policy Entropy (nats)** | `~1.45` | `1.51` | **`0.19`** |
| **Final Mean KL vs Base** | `0.00` | `0.028` | `2.05` |
| **Greedy Action Counts** | `right: 3, right_jump: 31` | `right: 1, right_jump: 56` | `right: 13, right_jump: 49, left_jump: 1` |

---

## 4. Key Findings

1. **Over-regularization stalled v1:** Maximum entropy over 6 actions is \(\ln(6) \approx 1.79\) nats. In v1, `kl_coef=0.05` + `entropy_coef=0.02` + `lr=2e-5` kept entropy pinned at `1.45–1.55` nats and `mean_kl < 0.047`, preventing the policy from moving away from near-uniform sampling during training rollouts.
2. **Unshackling KL/entropy unlocked real RL learning in v2:** Setting `entropy_coef=0.0`, `kl_coef=0.005`, `kl_target=None`, `entropy_target=None`, and `lr=1e-4` let entropy drop cleanly from `1.51` → `0.19` nats without collapsing (`unique_trajectories` remained diverse), driving stochastic group mean from `18.89` → `58.59` (+3.1×) and greedy return from `8.70` → `69.19` (+8.0×).
3. **Qualitative behavior learned:** Instead of spamming `right_jump` (v1: `56/57` steps), v2 learned a mixed running/jumping cadence (`right: 13, right_jump: 49, left_jump: 1`) — clearing every pipe, stomping Goombas, clearing both pits, hitting coin blocks, avoiding the Koopa Troopa and Goomba trio, and jumping cleanly over the staircase gap as the 15s timer expires.

---

## 5. Visuals & Artifacts

### Learning Curve (v1 vs v2)
![v1 vs v2 Mario GRPO training curve](../runs/mario-grpo-v2/v1_vs_v2_final.png)

### Zero-Shot Rollout (`return = 8.70`, 34 steps)
![Zero-shot filmstrip](../runs/mario-d1-2b/filmstrip.png)

### Final GRPO v2 Rollout (`return = 69.19`, 63 steps)
![GRPO v2 filmstrip](../runs/mario-grpo-v2/final_filmstrip.png)

### Saved Artifacts
- **Zero-shot rollout:** `runs/mario-d1-2b/gameplay.mp4`, `runs/mario-d1-2b/gameplay.gif`, `runs/mario-d1-2b/summary.json`
- **GRPO v1:** `runs/mario-grpo/gameplay.mp4`, `runs/mario-grpo/final_gameplay.gif`, `runs/mario-grpo/summary.json`
  - Modal run: `ap-cr6m8iTCJ7G5eZtcxw4914`
  - Modal merged checkpoint: `/checkpoints/mario-grpo-d1-2b-20261201T020156Z/merged`
- **GRPO v2:** `runs/mario-grpo-v2/gameplay.mp4`, `runs/mario-grpo-v2/final_gameplay.gif`, `runs/mario-grpo-v2/summary.json`
  - Modal run: `ap-iyQVOyD5BKmcgrCoR0RGaM`
  - Modal merged checkpoint: `/checkpoints/mario-grpo-d1-2b-20261201T082405Z/merged`

---

## 6. Reproducibility Commands

```bash
# 1. Zero-shot LiquidAI/d1-2B rollout on Modal L40S
modal run examples/modal_mario_rl.py --mode rollout --timer 15 --action-repeat 8

# 2. Pure RL (GRPO v2) training on Modal L40S
modal run --detach examples/modal_mario_rl.py \
  --mode rl --algo grpo --iterations 50 --group-size 8 \
  --timer 15 --action-repeat 8 \
  --lr 1e-4 --kl-coef 0.005 --entropy-coef 0.0 --lora-rank 16 \
  --output-dir runs/mario-grpo-v2
```

---

## 7. Suggested Next Steps

1. **Multi-level / longer-horizon generalization:** Train across procedurally generated levels (`mario-gpt` or multiple level files) and longer timers (`timer=40`+) so the policy generalizes beyond World 1-1's opening 15 seconds.
2. **Multi-seed evaluation:** Report mean ± std across 8–16 stochastic/multi-level eval episodes instead of a single greedy episode.
3. **Serve the merged RL checkpoint:** Deploy `/checkpoints/mario-grpo-d1-2b-20261201T082405Z/merged` behind SGLang / vLLM / `llama-server` (`POST /v1/systemone`) and drive it via `RemoteDecisionPolicy`.
