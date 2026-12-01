# Research Doc: Serving, Fine-Tuning, and Pure RL for System-1 Decision Models

*Compiled from primary repos, docs, and papers (Nov 2026): `LiquidAI/d1-2B`, `Liquid4All/cookbook`, `DrChrisLevy/finetune-liquid-image-decisions`, NVIDIA NeMo AutoModel (`nemo_automodel.components.loss.decision`), SGLang v0.5.21 (PR #41208 & #46858), vLLM (PR #62181), `llama.cpp` (b11960), `mistral.rs`, `perplexity-ai/pplx-decider-v1.2`, Cloudflare Clef, TypeSafe/Jev, arXiv:2610.17205 ("Releasing the Inner Jev"), HuggingFace Blog `HachiML/decision-models-grpo`, arXiv:2611.02455 (RLiD), and arXiv:2611.27068 (DM-PRM).*

---

## 1. Serving: The Universal `POST /v1/systemone` Standard

Every major hosted provider and open-source inference engine has converged on TypeSafe's **`POST /v1/systemone`** wire protocol (SGLang and vLLM also expose `/v1/decisions` as an alias):

| Engine / Provider | Endpoint | Supported Checkpoints | Image Wire Format |
|---|---|---|---|
| **TypeSafe / Jev** (& OpenRouter) | `POST /v1/systemone` | `jev-1.14.0` (`jev-latest`), `jev-1.13.0` | Top-level `assets` map (`{id: {type: "image", format: "png", data_base64}}`) referenced in `state` + header `TypeSafe-Danger-Zone-Images: true` |
| **Liquid AI Hosted API** | `POST /decisions/v1/systemone` | `d1`, `d1.1`, `d1-ultra`, `d1.2-ultra` | Top-level `images: ["data:image/png;base64,..."]` |
| **SGLang** (`>= v0.5.21`, PR #41208) | `POST /v1/systemone` & `/v1/decisions` | Any Jinja VLM/LLM (`Qwen3.5`, `Qwen3.8`, `LiquidAI/LFM3-VL-2B` via PR #46858), `PPLX-Decider`, `Clef`, `Kev` | Top-level `images: [{"url": "data:image/png;base64,..."}]` (or raw data URL strings) |
| **vLLM** (`>= v0.34`, PR #62181) | `POST /v1/systemone` | `LiquidAI/d1-3B` (`LiquidStrategy`), `Qwen3.5/3.8` (`NextTokenStrategy`), `PPLX-Decider` | Top-level `images: ["data:image/png;base64,..."]` |
| **llama.cpp** (`>= b11960 / v0.8.0`) | `POST /v1/systemone` | **`LiquidAI/d1-2B-GGUF`**, `LiquidAI/d1-3B-GGUF`, `Winnow` | Native `images` / media (`-b 8192 -ub 8192`) |
| **mistral.rs** | `POST /v1/systemone` | **`LiquidAI/d1-2B`**, `LiquidAI/d1-Omni-2B` | Native `/v1/systemone` |
| **Transformers** (`>= 5.19`) | Python `model.system_one(state, questions, media=[PIL])` | **`LiquidAI/d1-2B`**, `d1-Omni-2B`, `d1-3B` | `media=[PIL.Image]` |

### Runtime Reality Check for `LiquidAI/d1-2B`
- `LiquidAI/d1-2B`'s `config.json` declares:
  - `"architectures": ["D1Model"]`, `"model_type": "lfm3_vl"`
  - `"d1_attention": "set"`, `"d1_codes": 2`, `"d1_set_size": 16`
  - `"auto_map": {"AutoModel": "modeling_d1_lfm3_vl.D1Model", "AutoConfig": "native_lfm3_vl.Lfm3VlConfig"}`
- **SGLang**: PR #46858 (merged Nov 16, 2026) added native `LFM3` / `LFM3-VL-2B` / `LFM3-Omni-2B` (generative chat/VLM models), **not** `D1Model` (`d1-2B`).
- **vLLM**: v0.34.0 added `Lfm3VlForConditionalGeneration`, **not** `D1Model` (`READ_STRATEGIES` still only maps `Lfm2VlForConditionalGeneration -> LiquidStrategy` for `d1-3B`).
- **What serves `LiquidAI/d1-2B` natively today**:
  1. **`llama-server`** (`llama.cpp >= b11960`): `llama-server -hf LiquidAI/d1-2B-GGUF:Q8_0 -b 8192 -ub 8192` → `POST /v1/systemone` (Noul, Choice, Score over text/images/video).
  2. **`mistral.rs`**: serves `LiquidAI/d1-2B` and `d1-Omni-2B` directly on `POST /v1/systemone`.
  3. **`transformers >= 5.19`** (`trust_remote_code=True`): full BF16 weights + `model.compile()` (~12.3 ms per 384px image on H100, 1,132 req/s at batch 64).

---

## 2. How People Fine-Tune Decision Models (SFT & Calibration)

### A. Fine-Tuning `LiquidAI/d1-2B` on Images + Text (LoRA + SFT)
Verified from `Liquid4All/cookbook` (`sft_for_decision_models_with_trl.ipynb`) and `DrChrisLevy/finetune-liquid-image-decisions` (`liquid_d1_2b_image_finetune.py`, which improved `d1-2B` on Multimodal-Mind2Web from **51.12% → 95.93%** in **~20 min** on 1 GPU vs `d1-3B`'s 44.21% → 91.34% in ~44 min):

1. **Preserve `d1`'s trained readout** — do *not* attach a fresh classification head (which destroys `d1`'s System One API and zero-shot calibration).
2. **Use `d1-2B`'s own prompt, media, and attention helpers**:
   ```python
   package = type(model).__module__.rsplit(".", 1)[0]
   prompt = importlib.import_module(f"{package}.prompt")
   media = importlib.import_module(f"{package}.media")
   state_attention = importlib.import_module(f"{package}.attention").state_attention
   ```
   - `prompt.aliases(tokenizer, names)` maps option names to `d1`'s trained option-code tokens (`d1_codes=2`).
   - `prompt.render(...)` renders the exact prompt template `d1-2B` was pre-trained with.
3. **Shuffle option order on every training example** (and optionally sample random negative subsets):
   - Option codes are positional. Fixed option order causes the model to memorize code slots instead of grounding decisions in option descriptions.
4. **Wrap training forward passes in `state_attention(model, prompt_lengths)`**:
   - `d1-2B` uses `"d1_attention": "set"`: bidirectional attention over the entire prompt/state, causal on the answer token to prevent label leakage.
5. **LoRA setup for LFM3 (`d1-2B`)**:
   - Freeze vision encoder: `exclude_modules=r".*vision_tower.*"`.
   - Target all attention, LFM3 short-conv, and MLP projections:
     ```python
     target_modules = [
         "q_proj", "k_proj", "v_proj", "o_proj",  # attention
         "in_proj", "out_proj",                   # LFM3 gated short convolutions
         "gate_proj", "w1", "w2", "w3",           # MLP
     ]
     ```
   - Typical recipe: `r=16, lora_alpha=32, lora_dropout=0.05`, `lr=2e-4`, cosine schedule, `bf16=True`, `completion_only_loss=True`.
6. **Two critical `d1-2B` gotchas**:
   - **Never call `model.system_one(...)` on the training model instance** before attaching LoRA: creating `model.engine` fuses projections that LoRA needs separate.
   - **Exporting a merged checkpoint**: after `model.merge_and_unload()`, copy all `.py` files from the base HF checkpoint and restore `auto_map` in `config.json` so `AutoModel.from_pretrained(merged_dir, trust_remote_code=True)` still exposes `.system_one()`.

### B. Objectives & Calibration Across Other Open Decision Models

| Model / Paper | Architecture | SFT / Calibration Recipe |
|---|---|---|
| **Liquid `d1-2B` / `d1-3B`** | LFM3-VL-2B / LFM2.5-VL-3B, bidirectional set attention, option-code readout | Completion-only CE over shuffled option codes + `calibration.json` scalar temperature |
| **Perplexity `pplx-decider-v1.2`** | Qwen3.8-27B, bidirectional full-attention, linear head at marker token | Supervised CE + multi-seed model souping + held-out temperature (`T=1.382`, drops ECE `0.033 → 0.014`) |
| **Cloudflare `Clef`** | Frozen Qwen3.8-27B + LoRA + joint schema routing head | Label-smoothed CE + **Brier loss** (`Σ (p_k - y_k)²`) + secondary RL (RLCD) with reference KL |
| **"Releasing the Inner Jev"** (arXiv:2610.17205) | Gemma / Qwen + LoRA `r=32, α=64`, bidirectional attention | Pure CE with shuffled options, 3-seed model soup, per-question-type temperature (`T >= 1.0`) |

---

## 3. Pure RL on Decision Models (No Expert / No SFT)

**Yes — pure RL on decision models works remarkably well, and multiple 2026 papers/experiments show it beating SFT.**

### 1. Pure Multi-Step GRPO on a Decision Model (`HachiML/decision-models-grpo`, HuggingFace Blog)
- **Setup**: NanoJev (Qwen3-0.6B with decision heads) playing a 20–30 step game (4 discrete options per step, single sparse outcome reward `r ∈ {0, 1}` at episode end).
- **Algorithm**: Standard episode-level GRPO directly over the decision model's discrete action probabilities `π_θ(a_{i,t} | s_{i,t})`:
  - Group of 16 rollouts per seed (`16 seeds × 16 plays = 256 episodes/update`), group-normalized advantage `A_i = (r_i - mean(r)) / std(r)`, PPO ratio clipping `ε = 0.2`, **no KL term**, **no expert**.
  - Prefix-sharing optimization: compute `state + question` once and share across options (cut tokens from ~1,950 → ~530 per decision).
- **Results (640 test episodes, greedy eval)**:
  - Base model: **19.4%**
  - SFT on expert (512 episodes, 6,788 decisions): **68.6%** (plateaus after 400 updates)
  - **Pure GRPO (zero expert, same 512 seeds)**: **79.1%** (**+10.5 pts over SFT**, `p < 0.00001`)
  - SFT → GRPO: **81.4%**

### 2. RLiD — "Reinforcement Learning in the Decision Plane" (arXiv:2611.02455, Nov 2026)
- Standard LLM RL assigns trajectory advantages across all generated tokens (CoT, formatting, syntax), creating high gradient variance and invalid-action failures.
- **RLiD** moves RL entirely into the **decision plane** (discrete action logits in one forward pass): zero autoregressive generation, zero action parsing, zero invalid actions, lower variance policy gradients.

### 3. NVIDIA NeMo AutoModel Decision RL (`nemo_automodel.components.loss.decision`)
Supports two RL modes for decision models (with `kl_coef=0.05` to reference policy and optional `anchor_weight=0.1`):
- **`expected_reward`**: For single-step contextual bandit decisions where per-option rewards `r(a)` are known, maximizes `E_{a~π}[r(a)] = Σ_a π(a) r(a)` **exactly** (zero option-sampling variance).
- **`grpo`**: Samples `num_samples` options per question with group-mean / std-normalized advantages.

### 4. DM-PRM — Decision Models as Zero-Shot Process Reward Models (arXiv:2611.27068, Nov 2026)
- Uses a fixed System-1 decision model (Jev 1.13) zero-shot to score each step of a rollout with a `noul` (yes/no) question ("did this step make progress?").
- Standardizes step probabilities `c_{i,k} = (p_{i,k} - μ_x) / max(σ_x, 0.1)` across the group and adds them to GRPO advantages: `A_{i,k} = A^RL_{i,k} + w * c_{i,k}`.
- Gives dense step-level credit even when **all rollouts in a group fail**, lifting GRPO by +20 pts on ALFWorld and +10 pts on WebShop without training a critic.

---

## 4. Implications for `decisiongym`

1. **Pure RL (`RLOOTrainer` / `GRPOTrainer`) on `decisiongym` already matches the `HachiML` / `RLiD` paradigm**:
   - Single forward pass per step → exact categorical `log π(a_t | s_t)` over discrete options → group-normalized advantages (RLOO/GRPO) + PPO clipping + adaptive KL/entropy.
2. **To train `LiquidAI/d1-2B` with pure RL or SFT in `TransformersDecisionPolicy`**:
   - Never call `model.system_one()` on a training instance (it fuses projections).
   - Attach LoRA (`q_proj, k_proj, v_proj, o_proj, in_proj, out_proj, gate_proj, w1, w2, w3`, excluding `vision_tower`).
   - Compute differentiable option logits using `d1`'s own `prompt.render`, `prompt.aliases`, and `with state_attention(model, prompt_lengths):` — then `RLOOTrainer`, `GRPOTrainer`, and `SFTTrainer` work out of the box on `d1-2B`!
   - On `save()`, copy `d1`'s `.py` files and `auto_map` into the merged directory so the RL-trained `d1-2B` checkpoint remains natively loadable via `AutoModel.from_pretrained(..., trust_remote_code=True)` or convertible to GGUF for `llama-server /v1/systemone`.
3. **Serving**:
   - `RemoteDecisionPolicy` already speaks the universal `POST /v1/systemone` wire format (`images` for SGLang/vLLM/llama.cpp/mistral.rs/Liquid; `assets` + header for Jev/OpenRouter).
   - Deployment stays outside `decisiongym/` (user brings their own SGLang / vLLM / `llama-server` / Modal / Jev endpoint).
