# How Open Decision Models Are Actually Trained

**Status:** research note

**Date:** 2026-10-05

**Scope:** Jev-like one-pass decision models, RLCD, and practical training for
Mario, ViZDoom, Maze, Snake, and level generation.

## Executive summary

There is no single open-source “Jev training recipe.” The projects using that
label implement several materially different systems:

1. **Answer-boundary or answer-code readout:** render a state and typed
   question, then score fixed answer codes. Simple-Jev, Decider, and
   DecisionWorld's native SGLang path use language-model token rows; AutoJev
   and Jeff use separately trainable linear readouts initialized from those
   rows. Kev uses a pointer-style variant.
2. **Learned candidate head:** encode each candidate or option marker and score
   it with a scalar, pointer, or set-aware head. NanoJev, Laya, any2jev, and
   several smaller replicas use this design.
3. **Dual encoder:** encode states and actions separately and train their
   similarity with InfoNCE. CLM is the clearest example.
4. **Reason-then-decide:** sample a rationale, then read a distribution over
   answers after the rationale. OpenJev-RLCD and Jeeves use this general shape.
5. **Calibration-aware reinforcement learning:** optimize a strictly proper
   score of the reported distribution, sometimes alongside an ordinary control
   objective. Open implementations include Eve-RLCD, NanoJev's experimental
   paired-Brier objective, Laya's noisy-logit policy gradient, and
   OpenJev-RLCD. Decider v10 publishes the strongest game-oriented hybrid
   recipe, although its complete RL trainer is not public.

The practical conclusion for DecisionWorld is:

- **Yes, use PPO or GRPO for game return.**
- **Do not call PPO/GRPO probabilities calibrated merely because the model
  returns a softmax.**
- Train a second, proper-scoring objective on explicitly defined outcomes:
  death, survival, progress, level completion, landing location, or another
  event whose empirical frequency can be measured.
- The closest precedent is **Decider v10**: an actor loss for task success plus
  a proper log-score loss for the model's belief about what its action will do,
  with replay KL and rendering-consistency constraints.
- The closest fully inspectable direct-head RLCD implementation is
  **Eve-RLCD**: supervised format warmup followed by REINFORCE with
  `reward = correctness - probability_of_sampled_action`.
- The closest inspectable game decision architecture is **NanoJev**, but its
  released unified game model is trained with supervised complete-question
  cross-entropy, not RLCD.

The central design issue is semantics. A control policy
`π(action | state)` is a distribution used to explore and act. A calibrated
forecast `P(outcome | state, action)` is a claim about frequencies in the
world. They can share a backbone, but they should not be casually treated as
the same probability.

## Evidence levels

This document uses three evidence levels:

- **Implemented and inspectable:** public training code contains the objective.
- **Recipe published, trainer unavailable:** authors publish enough detail to
  describe the run, but the exact trainer is not in the public repository.
- **Claim or roadmap:** a model card or README says RLCD/calibration, but the
  released checkpoint or available code does something else.

This distinction matters because many repositories use “RLCD” to describe
ordinary proper-loss supervision or post-hoc temperature scaling. Those can be
good methods, but they are not reinforcement learning.

## Comparison

| Project | Readout architecture | Training data | Main objective | Calibration treatment | Actual RL? | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| [NanoJev](https://github.com/TianyuCodings/NanoJev) | Qwen3-0.6B candidate-path encoder, scalar head, optional set attention | Typed tasks plus Maze, Snake, ViZDoom; current release includes expert game decisions | Complete-question hard/soft cross-entropy | Explicit soft targets and held-out metrics; experimental Brier objectives | Experimental paired-Brier code exists; released unified game checkpoint is CE | Inspectable |
| [Decider](https://github.com/Mapika/decider) | Qwen answer-slot token logits | Roughly 95 public task families, trajectories, games, browser actions, synthetic data | CE/Brier SFT; v10 adds actor PPO, belief log score, consistency, and replay KL | Temperature scaling; v10 belief loss is proper | Yes for v10, but full v10 RL trainer is private; public Mario trainer is ordinary PPO | Recipe published |
| [Eve-RLCD](https://github.com/anthony-maio/eve-rlcd) | Allowed letter logits from Qwen3-0.6B or Eve MoE | Classification and typed-decision datasets with hidden correct labels | SFT warmup, then REINFORCE with `r = c - p(a)` | Brier-gradient estimator; reports ECE/Brier/AURC | Yes | Inspectable |
| [OpenJev-RLCD](https://github.com/ZimmyGao/openjev-rlcd) | Rationale generation followed by answer-token distribution | GSM8K verification, MMLU-Pro, ChaosNLI | Stage 1 proper-score readout; stage 2 proper-score policy gradient with KL anchor | Brier or log score plus final temperature scaling | Yes | Paper and code released |
| [Laya](https://github.com/NandhaKishorM/laya) | ModernBERT option-marker head | Typed workflow decisions with hard/soft teacher targets | Noisy-logit GRPO-style proper reward plus soft CE | Per-type or per-option-count temperatures | Yes, over artificial Gaussian logit exploration | Inspectable notebook |
| [Simple-Jev](https://github.com/featherless-ai/simple-jev) | Allowed next-token logits; no new classifier head | User JSONL, optional teacher-generated targets | Selected-label soft cross-entropy through RFDT | Probabilities explicitly documented as not calibrated by default | No | Inspectable |
| [CLM](https://github.com/Contrastive-LM/CLM) | Frozen Qwen3-8B state/action encoders plus projection heads | Author-reported ~60M Q&A, ~30M hard negatives, ~1M agent trajectories | Bidirectional InfoNCE | Softmax similarities; no intrinsic calibration guarantee | No | Inference/downstream fine-tuning inspectable; large pretraining run not reproducible from the release |
| [AutoJev](https://github.com/denis-pplx/autojev) | Qwen3.8-27B plus trainable fixed answer-code linear readout | ~73K curated synthetic examples | Full-weight SFT with cross-entropy | Separate scalar temperature | No published RL stage | Partially reproducible; corpus not bundled |
| [Kev](https://github.com/jaredpalmer/kev) | Qwen3.5/3.8 pointer-style decision readout | Public datasets and generated policy/rule examples | LoRA with hard/soft cross-entropy | Held-out fitted temperature per checkpoint | No | Inspectable |
| [Jeff](https://github.com/firelex/jeff) | Qwen/Gemma plus trainable fixed answer-code linear readout | Public and synthetic classification data | CE fine-tuning with LoRA/full-weight variants | Fitted temperature | No | Inspectable |
| [Jeeves](https://github.com/PostHog/jeeves) | Qwen3.5-9B LoRA, pointer head, reasoning/diffusion drafter | Public decisions, synthetic policies, reasoning chains | SFT then CISPO correctness optimization | Post-hoc fitted temperature; checkpoint stopped before over-sharpening | Yes, but not a proper-score RLCD reward | Inspectable |
| [Jevify](https://github.com/uspraveen/Jevify) | Encoder plus typed decision heads | Domain-labelled decisions | Hard/soft CE for Choice, BCE for Noul, RPS for Score | Proper loss; Brier is an evaluation metric | No rollouts required for differentiable heads | Inspectable |
| [any2jev](https://pypi.org/project/any2jev/) | LoRA plus pointer head and delimiter embeddings | User labels and public decision sets | CE with optional Brier/ordinal terms | Held-out temperature scaling | No | Inspectable |
| [Zefan Cai Open-Jev](https://github.com/Zefan-Cai/Open-Jev) | Qwen LoRA plus shared scalar candidate head | 80K initial rows; larger v1.1 mixture documented | NLL plus Brier | Held-out temperature scaling | No | Inspectable |
| [Von](https://github.com/wfzyx/von) | ModernBERT option-marker head | ~290K classification, NLI, multi-hop, and numeric cases | Listwise CE plus Brier | Input-conditioned temperature map | No | Inspectable; public-benchmark calibration leakage caveat |
| [GLiNER2.5-Decide](https://github.com/fastino-ai/GLiNER2) | 340M schema-conditioned encoder heads | ~2.04M generated classification examples | Supervised classification | Confidence reported; no strong calibration study | No | Trainer public; test set private |
| [CUA-S1-FORMS](https://github.com/trycua/cua/tree/main/libs/cua-s1) | 706K-parameter specialist option scorer | 10K synthetic form-filling episodes | CE over live actions | None published | No | Inspectable but extremely narrow |
| [Verdict](https://github.com/Heman10x-NGU/Verdict-open-jev) | 151M ModernBERT/GLiClass candidate scorer | Routing and typed-decision datasets | CE plus Brier | L-BFGS temperature scaling | No | Inspectable; “RLCD” name does not imply RL |
| [Tev1](https://github.com/togethercomputer/tev1) | Generative Qwen LoRA that emits an option letter | ~37.8K public and generated examples | SFT | No calibrated distribution | No | Training recipe public; not a one-pass probability model |
| [open-alternative-jev](https://github.com/ikermoel/open-alternative-jev) | Prompted open LLM label logits | No model training | Zero-shot constrained scoring | Fit scalar temperature on labels | No | Inference-only |
| [Liquid AI d1](https://www.liquid.ai/blog/d1-decision-model) | Proprietary text/vision decision model | Undisclosed | Undisclosed | Advertised calibrated probabilities | Undisclosed | Hosted product, not a training reference |
| TypeSafe Jev | Proprietary System One architecture | Undisclosed | Publicly called RLCD | Advertised calibrated probabilities | Claimed | No official algorithm, code, or data |

The benchmark numbers reported by these projects are not directly comparable:
they use different tasks, splits, teachers, calibration sets, and serving
formats. Architecture and training evidence are more useful here than ranking
models by a single README number.

## 1. NanoJev

NanoJev is the most directly relevant open project for DecisionWorld because it
includes Maze, Snake, and ViZDoom data, a small trainable backbone, direct
probability heads, and complete training scripts.

### Architecture

The reference `DecisionModel`:

1. Builds one token path for each candidate.
2. Runs all candidate paths in one flattened backbone batch.
3. Reads the final hidden state from each path.
4. Applies layer normalization and a learned scalar head.
5. Optionally applies set attention across Choice candidates.
6. Masks padded candidates and softmaxes only over the complete question.

Boolean questions use one semantic candidate path and represent the result as
logits `[0, z]`. Choice and Score questions receive one score per candidate or
level. This is a real learned decision head rather than a language-model answer
token readout.

The implementation deliberately refuses to split one question's candidates
across losses. All candidates for one question share one normalization
denominator. That is essential: training separate candidate fragments would
change the probability distribution being optimized.

### Released game training

The current `unified-games-v1` release uses:

- Qwen3-0.6B;
- a unified dataset for Maze, Snake, ViZDoom Basic, and ViZDoom Predict Position;
- 18,760 decision questions per target variant;
- 16,333 ViZDoom questions;
- 896 Predict Position expert episodes containing 17,498 recorded decisions;
- complete-question cross-entropy;
- a task mixture weighted `1/3, 1/3, 1/6, 1/6`;
- the step-400 checkpoint selected from a 600-update hard-target run;
- backbone learning rate `1e-5`;
- decision-head learning rate `1e-4`.

This is primarily imitation/supervised action learning. The action labels come
from expert or constructed gameplay records. The released model is not the
result of online RLCD.

Its gameplay numbers are also model-plus-controller results. The held-out game
tests use a seeded epsilon-greedy controller, while the large Maze and Snake
showcases add shared code planning around local model judgments. They do not
isolate autonomous model-only control.

### NanoJev's calibration experiments

NanoJev's pipeline supports three relevant losses:

- `ce`: soft or hard complete-question cross-entropy;
- `brier`: differentiable multiclass Brier loss;
- `paired_brier_pg`: a sampled score-function surrogate.

The paired objective samples `M` actions independently with replacement and
uses:

```text
R = (2/M) Σ_i 1[A_i = Y]
    - 1/(M(M-1)) Σ_{i≠j} 1[A_i = A_j]
```

Its expectation is:

```text
E[R] = 2 pᵀq - ||p||²
```

which is the shifted negative Brier score. The implementation uses
action-conditional local rewards and a detached conditional baseline. It does
not use clipping, entropy bonuses, or group standard-deviation normalization.

This code is a legitimate sampled proper-score experiment. NanoJev labels it
an “explicit RLCD research candidate,” not a reproduction of TypeSafe's
undisclosed algorithm.

NanoJev also contains completed experiments beyond this static objective:

- long-horizon cohorts that execute an action, observe terminal success, train
  Boolean `Qπ(history, action)` predictors, then collect another cohort under a
  Q-greedy exploratory controller;
- matched controls using observed-outcome CE and direct Brier;
- multi-step TD with `γ=1`, frozen behavior probabilities, hard target-network
  copies every 25 updates, policy-retention CE, Monte Carlo Brier, and detached
  TD Brier.

These experiments are RLCD-inspired outcome learning and policy iteration.
They are separate from `unified-games-v1`; the README's roadmap item refers to
broader RLCD post-training, not an absence of experimental RL/TD code.

The released checkpoint also has no fitted calibrator: its metadata records
`temperature=1.0` and `temperature_fitted=false`. Its action-label ECE measures
agreement with the expert action, not calibrated probability of game success.

### What to take from NanoJev

Use its:

- candidate-path head;
- complete-question batching;
- strict target provenance (`observed_outcome`, `deterministic_truth`,
  `optimal_action_policy`, teacher proxy, and so on);
- group-safe splits;
- separate backbone/head learning rates;
- head-only warmup;
- explicit distinction between observed outcomes and policy/teacher targets.

Do not cite its released game result as evidence that RLCD trains game agents.
It is evidence that a small, supervised decision head can imitate useful game
actions.

## 2. Mapika Decider

Decider is the strongest public example of combining task reward and calibrated
belief training.

### Supervised stages

Decider reads letter logits at an answer slot. Its supervised stages train on
roughly 95 public and synthetic decision families:

- classification, moderation, NLI, reading comprehension, and QA;
- ordinal ratings and pairwise preferences;
- tool selection and agent trajectories;
- Mind2Web element selection;
- Pong, Breakout, CliffWalking, MiniGrid, and Mario states;
- long inputs, JSON states, many options, and abstention augmentation.

The public `decider/train.py` uses hard-label cross-entropy and optionally adds
multiclass Brier:

```text
L = CE(z, y) + λ_Brier Σ_k (softmax(z)_k - onehot(y)_k)²
```

The repository also contains public, ordinary PPO trainers for text games and
Mario. In `decider/games/mario_rl.py`, the answer softmax is the policy,
rollouts receive progress/death/completion rewards, and PPO-clip optimizes
discounted return with entropy regularization. That file does **not** add a
calibration-aware proper score.

### The v10 calibration-aware RL recipe

The published v8-to-v10 experiment trained the served answer distribution
itself on a 576-step schedule. Four arms ran in parallel; checkpoints were
saved at steps 192, 384, and 576, and the released v10 is the selected
step-384 checkpoint from one arm. Each iteration sampled:

- four MiniWoB++ tasks with four repeats;
- four exact Minesweeper boards with four repeats;
- slippery-grid boards;
- known-composition bag-draw games.

It combined four losses:

1. **Actor, coefficient 0.1:** PPO clipped surrogate with clip `0.2`, terminal
   return, and a leave-one-replicate-out baseline.
2. **Belief, coefficient 0.2:** proper log score for a separate question about
   the immediate outcome of the selected action. Exact transition/posterior
   laws supervise games; realized outcomes supervise browser actions.
3. **Rendering consistency, coefficient 1.0:** KL between the served answer and
   alternate prompt layouts and option orders.
4. **Retention, coefficient 0.7:** `KL(v8 || student)` on replayed supervised
   rows.

The retention term was also a hard guard. If mean replay KL exceeded `0.01`
nats or any row exceeded `0.05`, the optimizer dropped actor and belief reward
terms and applied only retention. The published arm had 94 such steps over its
full 576-step schedule; that count includes steps after the released step-384
checkpoint.

The run used AdamW, BF16 weights with FP32 master weights, peak learning rate
`1e-6`, 16 warmup steps, cosine decay, and gradient clipping at `1.0`.

This is the clearest answer to “how do we include actual reward too?”:

```text
total objective
  = actor objective from environment return
  + proper belief objective from action outcomes
  + representation/rendering consistency
  + replay retention
```

The actor probability is optimized to act. The belief probability is optimized
to mean something about the world.

### Evidence limitation

The public `docs/RL.md` explicitly says the v10 training code lives in a
separate research repository because it requires live Chrome, exact game
environments, and four GPUs. The recipe and measurements are public; the full
trainer is not. The public Mario PPO file should not be confused with the v10
hybrid.

## 3. Eve-RLCD

Eve-RLCD is the smallest clean example of bandit RLCD over a direct answer
distribution.

### Training stages

The released Qwen3-0.6B experiment uses:

1. A supervised warmup that teaches the answer-letter format.
2. A disjoint RL slice where the model samples answer letters.
3. An environment that returns only whether each sampled letter was correct.
4. Four sampled actions per prompt and a leave-one-out group baseline.

The RLCD reward is:

```text
r_RLCD = c - p_a
```

where:

- `c ∈ {0,1}` is whether sampled action `a` is the hidden correct answer;
- `p_a` is the model's reported probability for that sampled answer.

REINFORCE with this reward is an unbiased estimator of half the gradient of the
multiclass Brier objective. The comparison arm uses ordinary RLVR:

```text
r_RLVR = c
```

and becomes sharply overconfident. The repository includes tests for the reward
identity, training code, calibration metrics, and an oracle full-label
cross-entropy arm.

### Reported setup

The model card reports:

- 6,400 rows and 100 optimizer steps for format warmup;
- a disjoint 32,000-row RL slice;
- 500 RL optimizer steps;
- four samples per question;
- no KL term and no entropy bonus in the main run;
- AdamW, peak learning rate `2e-5`;
- ECE `0.021`, test accuracy `0.807`;
- materially worse calibration from correctness-only RLVR.

That comparison is narrower than the headline may suggest. The three-seed
RLVR comparison used learning rate `4e-6`, while RLCD used `2e-5`; RLVR at
`2e-5` was a single run stopped early. The released study did not establish
that all correctness-RL recipes remain worse after independent KL, entropy,
temperature, and learning-rate tuning, and its reported evaluation is
in-distribution.

### Applicability limit for games

This derivation assumes a hidden correct label exists independently of the
sampled action. In Mario, taking `jump` versus `right` changes the resulting
world. A binary “did this sampled action eventually score well?” outcome is not
the same random variable as “which fixed label is correct?”

Eve-RLCD therefore transfers directly to:

- action verification with a known oracle;
- predicting an environment event after a fixed action;
- finite games where the transition law or counterfactual winner is known.

It does not by itself solve delayed causal control.

## 4. OpenJev-RLCD

[OpenJev-RLCD](https://arxiv.org/html/2609.38850) addresses calibrated
reasoning rather than a direct game-control head.

### Readout

For question `x`, the model samples rationale `r` until an `Answer:` marker and
then reads the next-token distribution over allowed options:

```text
uθ(x, r) = softmax(answer-token logits)
```

Each rationale's own distribution is scored. The paper warns against scoring
only the mixture over rationales because:

```text
J(E_r[u], q) = E_r[J(u, q)] + Var_r(u)
```

for the Brier score. The mixture objective therefore rewards rationales merely
for disagreeing. Scoring each rationale separately removes that diversity
bonus.

### Two-stage training

**Stage 1 — calibrate the decision**

```text
L₁ = -(1/M) Σ_i J(u_i, Y)
```

Rationales are sampled on-policy but treated as latent inputs. Gradients flow
through the answer distribution, not into the rationale sampling policy.

**Stage 2 — reinforce reasoning**

Starting from stage-1 weights `θ₁`, the model uses a leave-one-out advantage
from the same proper score, a KL anchor to `θ₁`, and a downweighted
score-function term:

```text
A_i = (J(u_i, Y) - β log(πθ(r_i|x) / πθ₁(r_i|x))) / M
      - leave_one_out_mean

L₂ = -(1/M) Σ_i J(u_i, Y)
     - c Σ_i stopgrad(A_i) log πθ(r_i | x)

c = 0.3
β_KL = 0.04
```

The separation matters because the rationale policy-gradient norm was measured
at 7–12 times the readout gradient. Joint training from the beginning drowned
the useful calibration update. Without KL, the model also learned to emit
empty rationales because hedging after no reasoning was easier.

The paper uses Qwen3-1.7B, four rationales per question, eight questions per
step, 400 stage-1 steps, and 400 stage-2 steps.

### Relevance

If DecisionWorld trains a reasoning policy that emits internal trajectories
before choosing an action, this recipe is directly relevant. If it serves a
single direct decision head with no rationale, stage 1 reduces to ordinary
differentiable proper-loss training; stage 2 has no rationale policy to
reinforce.

## 5. Laya

Laya is a non-autoregressive encoder system. Each offered option is represented
at an option marker, and a decision head produces one logit per marker.

Its public fine-tuning notebook performs a GRPO-style update:

1. Compute base logits for a labelled typed question.
2. Sample a group of four zero-mean Gaussian perturbations in logit space.
3. Convert each perturbed logit vector to a distribution.
4. Score each distribution with a strictly proper reward.
5. Subtract the group mean and divide by group standard deviation.
6. Apply a Gaussian score-function policy-gradient loss.
7. Add full-strength soft-target cross-entropy.

The reward combines:

- log score;
- spherical score;
- ranked probability score for ordered Score questions.

The notebook uses:

- group size `4`;
- Gaussian noise annealed from `0.4` to `0.1`;
- encoder learning rate `2.5e-5`;
- head learning rate `1e-4`;
- AdamW and cosine scheduling;
- a calibration subset withheld before training;
- per-question-type temperatures fitted afterward with L-BFGS.

This is real policy-gradient code, but it does not obtain reward from a live
environment. It already possesses hard or soft target distributions and adds
ordinary soft cross-entropy with coefficient `1.0`. The RL term explores
nearby reported distributions; it is not game reinforcement learning.

The published typed-decisions model reaches strong task accuracy but its model
card also reports substantial ECE and warns users to refit temperatures. This
is useful evidence that using a proper reward does not eliminate the need for
held-out calibration evaluation. Laya's own training module also reports that
the noisy-logit RL term did not improve over soft cross-entropy on the
typed-decisions split. It demonstrates an implementation pattern, not evidence
that the added policy-gradient term is generally beneficial.

## 6. Simple-Jev and the SFT majority

Most open Jev replicas are supervised classifiers, not RL systems.

### Simple-Jev RFDT

Simple-Jev's RFDT:

- renders the same answer boundary used by inference;
- gathers only the logits for permitted labels;
- supports hard or soft target distributions;
- applies selected-label cross-entropy;
- updates full weights or LoRA;
- can use an external teacher to fill missing targets;
- splits related contexts together to reduce leakage.

It does not add a classifier head. Its documentation correctly says the
resulting probabilities are relative preferences among offered labels, not
automatically calibrated probabilities of real-world correctness.

DecisionWorld's `SGLangTrainingCompiler` follows the important part of this
design: SGLang itself returns the exact prompt token IDs, answer position, and
label token IDs used at inference. That prevents train/serve prompt drift.

### AutoJev

AutoJev uses Qwen3.8-27B and a separately trainable fixed answer-code linear
readout initialized from LM-head rows. Its published run uses full-weight SFT
on roughly 73,000 curated synthetic examples, cross-entropy, and separately
fitted temperature scaling. The training corpus is not bundled, so the run is
not fully reproducible. The public repository and model card do not document
an RL stage.

### Kev and Jeff

Kev uses Qwen3.5/3.8 backbones, LoRA, cross-entropy, some soft targets, and
held-out fitted temperatures. Jeff uses Qwen/Gemma backbones, a separately
trainable answer-code linear readout, LoRA/full-weight variants,
cross-entropy, and temperature scaling. Both are evidence that careful data,
readout design, and calibration often matter more than adding RL prematurely.

### Jeeves

Jeeves adds reasoning:

- Qwen3.5-9B;
- LoRA rank 16 and a pointer head;
- supervised training on roughly 19K questions;
- CISPO on roughly 10K RL questions with eight rollouts each;
- post-hoc temperature fitting.

Its reported training was stopped before the RL phase over-sharpened the head.
That is another concrete example of correctness-oriented RL damaging
calibration unless calibration is part of the reward or checkpoint gate.

## 7. CLM

CLM is architecturally different. It uses a frozen Qwen3-8B encoder with small
state and action projection heads.

Given matched state-action pairs in a batch, it computes a similarity matrix
and applies bidirectional InfoNCE:

```text
L = CE(sim(state_i, action_j), j=i)
  + CE(sim(action_i, state_j), j=i)
```

Its author-reported pretraining stages are:

1. roughly 60M Nemotron question-answer pairs;
2. roughly 30M synthetic hard negatives;
3. roughly 1M agent trajectory state-action pairs.

The public repository makes inference and downstream projection-head
fine-tuning inspectable, but does not provide the complete pipeline and
artifacts needed to reproduce those three large-scale stages. Treat their
sizes and results as author-reported.

CLM is attractive when:

- candidate actions can be embedded and cached;
- there are many candidates;
- demonstrations or successful trajectories are abundant;
- very low-latency retrieval is more important than nested structured output.

It is not intrinsically calibrated. The candidate softmax is a relative
retrieval distribution. It also learns what action appeared in the data, not
necessarily the action that maximizes environment return. For Mario without
demonstrations, CLM needs an RL or search system to produce useful positive
state-action pairs first.

### Additional supervised and specialist implementations

The broader survey found several useful projects that reinforce the same
pattern: most practical decision models are trained with supervised proper
losses and calibrated afterward.

- **[Zefan Cai Open-Jev](https://github.com/Zefan-Cai/Open-Jev):** Qwen3.5
  2B/9B and Qwen3.8-27B variants using LoRA and a shared scalar candidate head.
  Training uses NLL plus Brier and a held-out temperature. Its initial
  calibration fit used only 512 rows, so its low internal ECE should not be
  generalized without domain-specific evaluation.
- **[Von](https://github.com/wfzyx/von):** ModernBERT-large option-marker
  model trained with listwise CE plus Brier. Its input-conditioned temperature
  map was fit on all 231 public JevBench items, making those public calibration
  results in-sample.
- **[Verdict](https://github.com/Heman10x-NGU/Verdict-open-jev):** a small
  ModernBERT/GLiClass model trained with CE plus Brier and L-BFGS temperature
  scaling. Names such as `rlcd-modernbert` are misleading if read literally:
  the published procedure contains no reinforcement learning.
- **[GLiNER2.5-Decide](https://github.com/fastino-ai/GLiNER2):** a
  schema-conditioned encoder trained on roughly 2.04M generated classification
  examples. The trainer is public, but the headline held-out suite is private
  and no persuasive calibration analysis is published.
- **[CUA-S1-FORMS](https://github.com/trycua/cua/tree/main/libs/cua-s1):** a
  706K-parameter form-filling specialist trained with CE. It is compelling
  evidence for tiny domain specialists, not for broad zero-shot decision
  models.
- **[Tev1](https://github.com/togethercomputer/tev1):** ordinary Qwen LoRA
  SFT that generates one option letter. It does not expose a calibrated
  distribution and is not non-autoregressive; only the task shape is
  Jev-like.

### Generated-confidence RL is a different branch

Several open RL projects calibrate a generated confidence statement rather
than a direct categorical decision head:

- **[Rewarding Doubt](https://github.com/pasta99/RewardingDoubt)** rewards a
  generated confidence `q` with binary log score:
  `c log q + (1-c) log(1-q)`.
- **[RLCR](https://github.com/damanimehul/RLCR)** uses GRPO with a reward of
  the form `c - (q-c)²`, combining correctness and Brier calibration.
- **[DCPO](https://github.com/icip-cas/DCPO)** applies correctness advantages
  to reasoning/answer tokens and proper-score advantages to confidence tokens,
  masking gradients to reduce interference.

These methods are relevant if the model emits reasoning and confidence tokens.
They are not necessary for DecisionWorld's differentiable one-pass
probability head, where log/Brier/RPS can be backpropagated directly with much
lower variance.

## 8. What “proper scoring” means

Let the model report distribution `p` over `K` mutually exclusive outcomes and
let the observed outcome be one-hot vector `y`.

### Log loss

```text
L_log = -Σ_k y_k log p_k
```

With soft targets `q`:

```text
L_soft_CE = -Σ_k q_k log p_k
```

Cross-entropy is already a strictly proper scoring rule. Calling supervised
soft cross-entropy “RLCD” does not make it reinforcement learning, but it does
optimize a calibration-compatible population objective.

### Brier loss

```text
L_Brier = Σ_k (p_k - y_k)²
```

The shifted Brier reward is:

```text
J_Brier(p, y) = 2 p_y - ||p||²
```

Its expectation is uniquely maximized at the true outcome distribution.

### Ranked probability score

For ordered levels:

```text
L_RPS = (1/(K-1)) Σ_j (CDF_p(j) - CDF_y(j))²
```

This respects ordinal distance: predicting level 3 when level 4 occurs is less
wrong than predicting level 0.

### Temperature scaling

After training, fit scalar `T > 0` on a held-out calibration split:

```text
p_T = softmax(logits / T)
```

This can fix global sharpness but cannot repair poor ranking, wrong features,
or subgroup-dependent errors. Temperature must be fit on data disjoint from
training and final testing.

## 9. Why action probabilities and calibrated beliefs differ

Suppose the model reports:

```text
π(jump | state) = 0.7
```

For a control policy, this may mean only “sample jump 70% of the time under the
current exploration policy.” There is no requirement that jumping succeeds
70% of the time.

By contrast:

```text
P(survive next 32 frames | state, jump) = 0.7
```

is a forecast. Across comparable states where the model reports 0.7, survival
should occur about 70% of the time.

Ordinary PPO/GRPO optimizes expected return:

```text
max E_{a~π}[G]
```

The optimum is often a sharp policy concentrated on the best-known action.
That objective does not ask the probabilities to equal empirical outcome
frequencies.

This is why simply adding episode reward to Brier reward can be conceptually
wrong. If the same logits are simultaneously asked to represent:

- how often to sample an action; and
- the probability that an event occurs;

the two objectives generally have different optima.

## 10. Recommended training formulation for DecisionWorld

The best-supported design is a shared backbone with two logical outputs.

### Actor output

```text
πθ(a | observation, history, goal)
```

Train it with PPO or GRPO using actual environment return:

- Mario progress, completion, survival, coins, and time;
- ViZDoom kills, health, ammo efficiency, survival, and scenario completion;
- Maze completion and path length;
- Snake food, survival, and board control;
- level-generation playability, novelty, style adherence, and player outcome.

This is where actual reward belongs.

### Belief output

```text
bθ(y | observation, candidate_action, horizon,
       continuation_policy, environment_rng)
```

Ask explicit questions whose outcomes can be checked:

- “Will Mario die within 32 frames if this action is selected?”
- “Will horizontal progress exceed two tiles within 64 frames?”
- “Will this action clear the current obstacle?”
- “Which progress bucket will result?”
- “Where will a slippery move land?”
- “Will the generated chunk be completed by the reference player?”
- “Does the generated chunk contain a reachable route?”

Train these distributions with log loss, Brier, or RPS. This is the
calibration objective. The continuation policy and environment randomness are
part of the estimand: after the first candidate action, a different controller
can produce a different delayed outcome. Collection and evaluation must fix or
record that policy rather than silently changing the meaning of the target as
the actor evolves.

### Shared objective

A practical hybrid loss is:

```text
L_total =
    λ_actor L_PPO_or_GRPO
  + λ_belief L_proper
  + λ_replay KL(p_reference || p_current)
  + λ_consistency L_rendering
```

This is patterned after Decider v10, not invented from scratch. It is still a
research extrapolation: no cited project publicly demonstrates this complete
hybrid on Mario or level generation. NanoJev's game release is supervised,
Eve-RLCD assumes a fixed hidden label, OpenJev-RLCD studies fixed-answer
reasoning, and Decider's complete hybrid trainer is unavailable.

The actor and belief can share all backbone weights while using separate answer
questions or heads. If one native decision endpoint must serve both, identify
the question type in the prompt and retain separate calibration temperatures
by output type and, if justified by held-out data, option count.

## 11. Can GRPO be used?

Yes. GRPO is an optimizer/advantage-estimation pattern, not the definition of
the reward. The evidence must be separated into three levels:

- **Direct GRPO evidence:** [DeepSeekMath](https://arxiv.org/abs/2402.03300)
  introduced GRPO for multiple language-model completions of the same prompt.
  It replaces PPO's learned critic with a baseline estimated from the group.
- **Sequential VLM-agent analogues:**
  [GROW](https://arxiv.org/abs/2605.20246) decomposes VLM trajectories into
  state-action samples and reports results on more than 800 Minecraft tasks;
  [TGRPO](https://arxiv.org/abs/2506.08440) combines trajectory- and step-level
  relative advantages for VLA policies on LIBERO.
- **Our extrapolation:** treating multiple Mario rollouts from the same
  emulator snapshot as the GRPO group. No cited paper evaluates this exact
  Qwen decision-slot policy, Mario action space, and reward together.

### For the actor

Sample multiple trajectories from the same level/seed family, compute
environment returns, normalize or baseline within the group, and optimize the
selected action log-probabilities. This adapts same-prompt grouping to
same-snapshot grouping. GROW and TGRPO make that adaptation more credible, but
they also show that long-horizon credit assignment is not solved merely by
calling the optimizer GRPO.

### For calibrated beliefs

Sample multiple reported distributions or rationales, score each with a
strictly proper rule, and use a group baseline. Examples:

- Laya: Gaussian perturbations of logits and a group-mean baseline;
- Eve-RLCD: sampled categorical actions and a leave-one-out baseline;
- OpenJev-RLCD: sampled rationales and a leave-one-out baseline;
- NanoJev: paired samples estimating the Brier gradient.

There is paper support for proper-score RL:

- [Outcome-based Reinforcement Learning to Predict the
  Future](https://arxiv.org/abs/2505.17989) evaluates Brier-reward GRPO,
  modified GRPO, and ReMax for probabilistic forecasting. It reports that
  ordinary per-question GRPO normalization can remove important reward-scale
  information.
- [RLCR](https://arxiv.org/abs/2507.16806) augments correctness reward with a
  Brier confidence reward and reports improved calibration.
- [OpenJev-RLCD](https://arxiv.org/abs/2609.38850) applies proper-score policy
  optimization to rationale-conditioned decision distributions.

These papers support proper-scored confidence training, but none establishes
that GRPO is better than direct differentiable Brier or soft cross-entropy when
the decision logits themselves are available. For DecisionWorld's one-pass
belief rows, direct proper loss is the simpler baseline.

### What not to do

Do not:

- use only binary success as GRPO reward and interpret the resulting action
  softmax as calibrated confidence;
- z-normalize a group with identical rewards and silently erase the update;
- calibrate on the training set;
- evaluate ECE on individual frames randomly split from the same episodes;
- call candidate-relative softmax probabilities real-world success
  probabilities without defining an event.

## 12. Training without demonstrations

Demonstrations are convenient but not required.

### Route A: online actor plus outcome labels

1. Start from the pretrained decision model.
2. Collect stochastic trajectories.
3. Update the actor from environment return with PPO/GRPO.
4. Convert the same transitions into belief questions with later observed
   outcomes.
5. Train the belief questions with a proper loss.
6. Replay general decision data to avoid catastrophic forgetting.

This is the most scalable route.

### Route B: environment branching

For emulators that can save and restore state:

1. Capture one environment snapshot.
2. Fork it once per candidate action.
3. Continue each branch for horizon `H` under one declared continuation
   policy, optionally with several matched environment/continuation seeds.
4. Record outcome events and returns.
5. Train forecasts for each candidate action.

Branching produces counterfactual data for actions the online policy did not
take. It is expensive, but Mario's small controller action set makes it
practical for a pilot.

If a direct calibrated distribution over actions is required, define a
categorical random variable explicitly. For example, under matched rollout seed
`k`:

```text
Y_k = argmax_a return(state, first_action=a,
                      continuation_policy=μ, matched_seed=k)
q(a | state) = count(Y_k = a) / K
```

Then train `p(a | state)` toward `q` with Brier or soft cross-entropy.
The resulting probability means “chance this action is best under the declared
rollout procedure and continuation policy `μ`,” not “chance the action
succeeds.” If `μ` changes, the target distribution changes too.

### Route C: planning distillation

Use search, a scripted controller, or an RL teacher to produce:

- state-action pairs;
- Q-value or return distributions;
- top-action frequencies under search.

Then distill into a fast NanoJev/Decider-style one-pass model. This is how a
decision model can become fast at inference without requiring the online
search process at deployment.

## 13. Exact worked example: one Mario training step

This section makes the proposed design concrete. It is a design for the missing
trainer, not a claim that the current repository already executes this loop.

### The two predictions are separate questions

At gameplay step `t`, suppose the model sees a frame, telemetry, and recent
actions. The **actor question** is:

```json
{
  "model": "Qwen/Qwen3.5-0.8B",
  "input": {
    "image": "<frame_t>",
    "x": 418,
    "y": 176,
    "velocity_x": 1.4,
    "velocity_y": 0.0,
    "recent_actions": ["right", "right", "right+jump"]
  },
  "questions": [
    {
      "id": "action",
      "type": "choice",
      "question": "Choose the controller action for the next 4 emulator frames.",
      "options": [
        {"name": "noop", "description": "Press nothing"},
        {"name": "left", "description": "Hold left"},
        {"name": "right", "description": "Hold right"},
        {"name": "jump", "description": "Hold jump"},
        {"name": "left+jump", "description": "Hold left and jump"},
        {"name": "right+jump", "description": "Hold right and jump"}
      ]
    }
  ]
}
```

Assume SGLang returns:

```json
{
  "action": {
    "noop": 0.03,
    "left": 0.02,
    "right": 0.31,
    "jump": 0.09,
    "left+jump": 0.03,
    "right+jump": 0.52
  }
}
```

A categorical sampling wrapper selects `right+jump`. These probabilities mean
only “how the actor currently randomizes its controller action.” They are not
claimed to be probabilities of survival or success.

The emulator applies `right+jump` for exactly four frames. A concrete pilot
reward could be:

```text
r_t =
    0.01 * horizontal_pixel_progress
  + 1.00 * newly_reached_tile
  + 10.0 * level_completed
  - 10.0 * died
  - 0.01
```

The coefficients are experiment configuration, not part of RLCD. The recorder
stores the observation, selected action, old action log-probability, reward,
termination flag, and model/version identifiers. PPO later computes discounted
returns and GAE advantages from a rollout; it does not update from this single
immediate reward in isolation.

The **belief question** is a different prediction:

```json
{
  "model": "Qwen/Qwen3.5-0.8B",
  "input": {
    "image": "<same frame_t>",
    "x": 418,
    "y": 176,
    "velocity_x": 1.4,
    "velocity_y": 0.0,
    "candidate_first_action": "right+jump",
    "action_repeat": 4,
    "horizon_frames": 32,
    "continuation_policy": "checkpoint_000120_greedy"
  },
  "questions": [
    {
      "id": "death_32",
      "type": "yes_no",
      "question": "Will Mario die within 32 emulator frames?",
      "yes": "Mario dies before or at frame 32",
      "no": "Mario remains alive through frame 32"
    }
  ]
}
```

Suppose its prediction is:

```json
{"death_32": {"yes": 0.40, "no": 0.60}}
```

This distribution is a forecast and receives a proper scoring loss. It does not
choose the controller action.

### Where the belief label comes from

Save the emulator state immediately before the action. Restore that same state
four times. In every branch:

1. apply `right+jump` for four frames;
2. use the frozen continuation policy named in the question for 28 more frames;
3. vary only a recorded continuation seed if the emulator or policy is
   stochastic;
4. record whether Mario died by frame 32.

If the outcomes are:

```text
seed 11: alive
seed 12: dead
seed 13: alive
seed 14: alive
```

then the empirical soft target is:

```json
{"yes": 0.25, "no": 0.75}
```

With predicted death probability `0.40`, the two-class Brier loss is:

```text
(0.40 - 0.25)^2 + (0.60 - 0.75)^2 = 0.045
```

The soft log loss alternative is:

```text
-0.25 log(0.40) - 0.75 log(0.60) = 0.612
```

If branching is too expensive, use the factual outcome from the one real
trajectory as a hard `0/1` label. That is unbiased for the event under the
recorded behavior, but gives labels only for selected actions and has much
higher variance.

### The actor update, numerically

Assume the selected action had old probability `0.52`, the updated model gives
it probability `0.58`, and GAE gives this transition advantage `A_t = 0.8`.
The PPO ratio is:

```text
ratio_t = 0.58 / 0.52 = 1.115
```

With clip range `0.2`, the actor contribution is:

```text
L_actor,t = -min(1.115 * 0.8, clip(1.115, 0.8, 1.2) * 0.8)
          = -0.892
```

The policy therefore increases `right+jump` because its realized long-term
return was better than the value baseline predicted. The belief loss separately
pushes `P(death within 32 frames | right+jump)` from `0.40` toward `0.25`.
There is no requirement that the actor probability `0.58` move toward either
belief probability.

### One complete collection and update loop

```python
for rollout in range(num_rollouts):
    observation, info = env.reset()

    while not done:
        snapshot = env.save_state()

        actor = model.actor_distribution(observation, info)
        action = categorical_sample(actor.probabilities)
        next_observation, reward, terminated, truncated, next_info = env.step(action)

        actor_buffer.add(
            observation=observation,
            action=action,
            old_log_probability=actor.log_probability(action),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
        )

        for candidate_action in belief_candidates(action):
            outcomes = branch_rollouts(
                snapshot,
                first_action=candidate_action,
                horizon_frames=32,
                continuation_policy=frozen_policy,
                seeds=(11, 12, 13, 14),
            )
            belief_buffer.add(
                observation=observation,
                candidate_action=candidate_action,
                target={"yes": mean(outcomes.died), "no": 1 - mean(outcomes.died)},
            )

        observation, info = next_observation, next_info
        done = terminated or truncated

    advantages, returns = generalized_advantage_estimation(actor_buffer)

    for minibatch in actor_buffer.minibatches():
        optimize(ppo_loss(model, minibatch, advantages, returns))

    for minibatch in belief_buffer.minibatches():
        optimize(proper_loss(model, minibatch))

    for minibatch in replay_buffer.minibatches():
        optimize(replay_kl(model, reference_model, minibatch))
```

`belief_candidates(action)` can initially return only the selected action.
Later it can return all six actions for counterfactual coverage. Branching all
six actions with four seeds and a 32-frame horizon costs `6 × 4 × 32 = 768`
emulator frames per decision, so it should be used on a sampled subset of
states rather than every frame.

### Data flow and train/serve parity

```text
                         ┌─ selected action ─> Mario ─> rewards ─> PPO/GAE ─┐
frame + telemetry ─> Qwen shared backbone                                  ├─> LoRA update
                         └─ event forecast ─> branch outcomes ─> proper loss┘
                                      │
                                      └─ general decision replay ─> KL retention

training:
DecisionRecord ─> SGLangTrainingCompiler ─> exact prompt IDs + label IDs
                                              │
                                              └─ Qwen forward at answer slot

serving:
same state + same question ─> SGLang /v1/decisions ─> same label logits
```

For the native SGLang formulation, both outputs use the language model's logits
for the rendered answer labels at the answer slot. A separate neural head is
optional, not required. “Two logical outputs” means two question semantics and
two losses; it does not necessarily mean two added linear layers.

`SGLangTrainingCompiler` already obtains the exact rendered prompt token IDs,
answer position, and label token IDs from `/v1/decisions`. The missing trainer
must run Qwen on those IDs, gather the hidden state at the answer position,
project it through the tied LM-head rows for the returned label IDs, and apply:

```text
actor rows:   PPO loss on the selected label log-probability
belief rows:  soft CE, Brier, or RPS against observed outcome frequencies
replay rows:  KL against frozen reference distributions
```

For VLM training, the compiler must additionally preserve the exact image
preprocessing output used by serving. The current repository does not yet
provide that VLM training parity, the PPO/value trainer, emulator snapshot
branching, or belief-record generation.

## 14. Domain-specific notes

### Mario

Use a compact joint controller action set such as:

- noop;
- left;
- right;
- jump;
- left+jump;
- right+jump.

Make one categorical actor decision every fixed action-repeat interval. Keep
the action repeat and jump-hold policy fixed during training and inference.

Belief targets should include multiple horizons:

- death in 16/32/64 frames;
- positive progress in 16/32/64 frames;
- obstacle cleared;
- level completed;
- discretized return bucket.

Do not split adjacent frames randomly across train and test. Hold out complete
levels, seeds, obstacle configurations, and generated-level families.

### ViZDoom

ViZDoom can generate many trajectories quickly and exposes both pixels and
structured game variables. Use both for controlled ablations:

- structured-state policy;
- vision policy;
- vision plus structured state.

Start with Basic and Predict Position, mirroring NanoJev, then add navigation
and survival. Calibrated questions can predict hit, kill, damage, ammo use,
survival, and target visibility after each candidate action.

### Maze

Maze is useful for exact labels:

- shortest-path action can be computed;
- transition outcomes are deterministic;
- path length and completion are exact;
- generated mazes provide effectively unlimited held-out structures.

It is the best first environment for verifying that the training pipeline,
proper losses, and calibration metrics are implemented correctly.

### Snake

Useful events include:

- collision on the next step;
- survival for `H` steps;
- food reached within `H`;
- reachable free-space bucket after the move.

Exact flood-fill features can provide programmatic belief labels while the
actor still learns from game return.

### Level generation

The level generator is also an actor:

```text
π_generator(edit_action | level_window, history, style_goal)
```

Its environment reward arrives through a player or validator:

- playable/not playable;
- completion rate;
- progress;
- novelty;
- style adherence;
- structural validity.

Train generation reward with PPO/GRPO. Separately train calibrated beliefs such
as:

```text
P(reference player completes chunk | chunk, incoming state)
P(chunk contains unreachable geometry | chunk)
P(style classifier selects "pipe mountain" | chunk)
```

For live co-generation, log generator decisions and player outcomes with a
shared episode/chunk identifier so delayed credit can be attributed. Do not
put trajectory bookkeeping inside the policy; wrappers/recorders should attach
the outcome metadata.

## 15. What DecisionWorld already has

The repository already contains several pieces needed for this plan:

- `DecisionRecord` stores state, questions, soft target distributions, role,
  group IDs, and outcome metadata.
- `split_by_group` prevents related examples from crossing data splits.
- `SGLangTrainingCompiler` asks SGLang for the exact inference prompt and label
  token IDs.
- `DecisionProjection` supports tied token logits or a learned classification
  head.
- `decision_loss` supports hard or soft cross-entropy targets.
- the metrics module computes accuracy, NLL, multiclass Brier, ECE, and fitted
  temperature.
- policies expose action proposal distributions separately from sampling
  wrappers.
- environments and trajectory records are Gym-shaped rather than embedding
  policy bookkeeping.

## 16. What DecisionWorld is missing

The current training package is infrastructure, not yet an end-to-end trainer.
It still needs:

1. **A real model training loop** over SGLang-compiled rows.
2. **Proper losses** exposed explicitly: soft CE/log score, Brier, RPS.
3. **An actor trainer** using PPO or GRPO over `PolicyDecision` trajectories.
4. **Belief-question generation** from transitions and delayed outcomes.
5. **Snapshot branching** for counterfactual action evaluation.
6. **Replay retention** against the base decision distribution.
7. **Rendering/order consistency** tests and optional KL losses.
8. **Calibration splits** held out before all optimization.
9. **Risk-coverage metrics:** AURC and coverage at a fixed error budget.
10. **Model export and parity tests** proving local training logits match
    SGLang `/v1/decisions`.
11. **VLM train/serve parity** for image preprocessing, chat templates, frame
    stacking, and label-token ordering.

## 17. Recommended experiment sequence

### Experiment 0: validate the estimator on Maze

- Compute exact shortest-path labels.
- Train with hard CE, Brier, and Eve-style sampled Brier.
- Confirm the sampled gradient matches the differentiable Brier gradient.
- Verify temperature fitting and risk-coverage metrics.

This should be cheap and deterministic.

### Experiment 1: supervised decision head baseline

- Reproduce a NanoJev-like Qwen3-0.6B or small Qwen decision head.
- Mix Maze, Snake, and ViZDoom records.
- Compare hard targets and empirical soft targets.
- Establish throughput and serving parity.

### Experiment 2: Mario actor

- Use six joint controller actions.
- Train PPO/GRPO on actual game return.
- Hold out complete Mario levels.
- Record stochastic and greedy performance.

### Experiment 3: calibrated Mario beliefs

- Add action-conditioned event questions.
- Train with Brier/log score from online outcomes.
- Add snapshot branches for counterfactual coverage.
- Measure Brier, NLL, classwise ECE, reliability plots, AURC, and coverage at
  fixed error rates.

### Experiment 4: hybrid

Use a Decider-v10-style objective:

```text
0.1 actor PPO
+ 0.2 belief proper score
+ 1.0 rendering/order consistency
+ 0.7 replay KL
```

Treat those published coefficients only as initial values, not universal
constants. Run actor-only, belief-only, and hybrid ablations.

### Experiment 5: level generation

- Train the generator actor from player/validator reward.
- Train separate calibrated playability and style beliefs.
- Compare pre-generated and live-generated curricula.
- Attribute outcomes at the chunk level, not only the episode level.

## 18. Required ablations

At minimum compare:

1. pretrained model, zero-shot;
2. hard CE/SFT;
3. soft CE;
4. Brier;
5. PPO/GRPO actor only;
6. Eve-style sampled Brier where its assumptions hold;
7. PPO/GRPO plus proper belief loss;
8. hybrid plus replay KL;
9. temperature-scaled and unscaled versions of every checkpoint.

Track:

- environment return;
- completion/success rate;
- accuracy where a gold action exists;
- NLL;
- Brier;
- classwise and top-label ECE;
- AURC;
- coverage at fixed error budgets;
- option-order stability;
- prompt-rendering stability;
- held-out level/seed performance;
- latency and throughput.

## 19. Recommendation

For this repository, do **not** begin by cloning OpenJev-RLCD's
reasoning-specific two-stage trainer. DecisionWorld currently uses direct,
one-pass action distributions, so the rationale stage solves a problem we do
not yet have.

Instead:

1. Borrow **NanoJev's direct candidate-head and complete-question discipline**.
2. Preserve **DecisionWorld/SGLang exact train-serve prompt parity**.
3. Use **PPO or GRPO for the actor's real game reward**.
4. Add **Decider-v10-style belief questions scored by proper rules**.
5. Use **Eve-RLCD and NanoJev's sampled-Brier tests** to validate any bandit
   estimator.
6. Add **replay KL and option/rendering consistency** before scaling to a large
   Qwen VLM.

The first serious model should therefore be described as:

> A one-pass decision policy trained with return-based actor RL and
> proper-scored action-outcome beliefs, with replay retention and held-out
> calibration.

That is more precise than calling the entire run “GRPO” or “RLCD,” and it
matches the strongest open evidence currently available.

## Primary sources

- [DeepSeekMath paper introducing GRPO](https://arxiv.org/abs/2402.03300)
- [GROW: GRPO for open-world VLM agents](https://arxiv.org/abs/2605.20246)
- [TGRPO for vision-language-action models](https://arxiv.org/abs/2506.08440)
- [Outcome-based RL to Predict the Future](https://arxiv.org/abs/2505.17989)
- [RLCR: Beyond Binary Rewards](https://arxiv.org/abs/2507.16806)
- [NanoJev repository](https://github.com/TianyuCodings/NanoJev)
- [NanoJev pipeline trainer](https://github.com/TianyuCodings/NanoJev/blob/main/scripts/train_pipeline_decisions.py)
- [NanoJev decision-head reference](https://github.com/TianyuCodings/NanoJev/blob/main/scripts/train_toy_decisions.py)
- [NanoJev proper-score objectives](https://github.com/TianyuCodings/NanoJev/blob/main/scripts/calibrated_objectives.py)
- [NanoJev RLCD experiment](https://github.com/TianyuCodings/NanoJev/blob/main/docs/RLCD_EXPERIMENT.md)
- [NanoJev unified TD experiment](https://github.com/TianyuCodings/NanoJev/blob/main/docs/UNIFIED_TD.md)
- [NanoJev model](https://huggingface.co/C-Tianyu/NanoJev)
- [Decider repository](https://github.com/Mapika/decider)
- [Decider supervised trainer](https://github.com/Mapika/decider/blob/main/decider/train.py)
- [Decider public Mario PPO trainer](https://github.com/Mapika/decider/blob/main/decider/games/mario_rl.py)
- [Decider-2B model card](https://huggingface.co/Mapika/decider-2b)
- [Decider calibration-aware RL recipe](https://github.com/Mapika/decider/blob/main/docs/RL.md)
- [Eve-RLCD repository](https://github.com/anthony-maio/eve-rlcd)
- [Eve-RLCD reward implementation](https://github.com/anthony-maio/eve-rlcd/blob/main/rlcd/rewards.py)
- [Eve-RLCD trainer](https://github.com/anthony-maio/eve-rlcd/blob/main/rlcd/train_rl.py)
- [Eve-RLCD model card](https://huggingface.co/anthonym21/qwen3-0.6b-rlcd-decision)
- [OpenJev-RLCD paper](https://arxiv.org/html/2609.38850)
- [OpenJev-RLCD repository](https://github.com/ZimmyGao/openjev-rlcd)
- [Laya repository](https://github.com/NandhaKishorM/laya)
- [Laya two-GPU fine-tuning notebook](https://github.com/NandhaKishorM/laya/blob/master/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb)
- [Laya model](https://huggingface.co/convaiinnovations/laya)
- [Simple-Jev repository](https://github.com/featherless-ai/simple-jev)
- [Simple-Jev training overview](https://deepwiki.com/featherless-ai/simple-jev/4-rfdt-really-fancy-decision-training)
- [CLM repository](https://github.com/Contrastive-LM/CLM)
- [Zefan Cai Open-Jev repository](https://github.com/Zefan-Cai/Open-Jev)
- [Von repository](https://github.com/wfzyx/von)
- [Verdict repository](https://github.com/Heman10x-NGU/Verdict-open-jev)
- [GLiNER2 repository](https://github.com/fastino-ai/GLiNER2)
- [CUA-S1-FORMS](https://github.com/trycua/cua/tree/main/libs/cua-s1)
- [Tev1 repository](https://github.com/togethercomputer/tev1)
- [Rewarding Doubt repository](https://github.com/pasta99/RewardingDoubt)
- [RLCR repository](https://github.com/damanimehul/RLCR)
- [DCPO repository](https://github.com/icip-cas/DCPO)
- [AutoJev repository](https://github.com/denis-pplx/autojev)
- [Kev repository](https://github.com/jaredpalmer/kev)
- [Jeff repository](https://github.com/firelex/jeff)
- [Jeeves repository](https://github.com/PostHog/jeeves)
- [Jevify repository](https://github.com/uspraveen/Jevify)
- [any2jev package](https://pypi.org/project/any2jev/)
- [open-alternative-jev repository](https://github.com/ikermoel/open-alternative-jev)
- [Liquid AI d1 announcement](https://www.liquid.ai/blog/d1-decision-model)
- [Liquid LEAP training documentation](https://docs.liquid.ai/lfm/fine-tuning/leap-finetune)
- [TypeSafe's public RLCD description](https://www.jevtypesafeai.com/jev/rlcd)
