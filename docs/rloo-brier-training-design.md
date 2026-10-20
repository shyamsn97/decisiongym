# Simple RLOO and Brier Training Design

**Status:** implementation design

**Date:** 2026-10-07

## Design

The training path should be:

```text
Gym environment
  -> ordinary environment wrappers
  -> policy decisions + environment transitions
  -> recorded episodes
  -> pure dataset conversion
  -> DataLoader
  -> pure loss functions
  -> optimizer
```

There is no `SnapshotBrancher`, `BeliefCollector`, `RLOOObjective`,
`BrierObjective`, or `DecisionTrainer` class.

The policy already knows how to encode an observation, render the SGLang
decision prompt, map answer labels to actions, and score those labels.
Training reuses that exact policy representation.

Environment wrappers expose useful state and modify environment behavior.
They do not know about Qwen, RLOO, Brier loss, or optimizers.

## Responsibilities

### Environment and wrappers

The environment owns:

- observations;
- actions;
- transition dynamics;
- termination and truncation;
- raw reward;
- optional snapshot behavior when the environment already supports it.

Normal Gymnasium wrappers add:

- frame stacking;
- action history;
- reward shaping;
- action repeat;
- time limits;
- normalized observations;
- episode statistics.

For Mario:

```python
env = MarioEnv(...)
env = FrameStackObservation(env, stack_size=4)
env = ActionHistory(env, size=8)
env = MarioReward(env, progress=1.0, death=-10.0, completion=10.0)
env = gym.wrappers.TimeLimit(env, max_episode_steps=2_000)
```

There is no training-specific Mario environment.

### Policy

The policy owns:

- converting an observation and `info` into model state;
- constructing the decision question and options;
- rendering the exact model input;
- scoring answer labels;
- decoding a selected label into a Gym action.

The rendered model input and selected-action trace are plain data:

```python
@dataclass(frozen=True)
class PolicyInput:
    input_ids: tuple[int, ...]
    answer_token_index: int
    label_token_ids: tuple[int, ...]
    option_ids: tuple[str, ...]
    multimodal_inputs: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class PolicyTrace:
    policy_input: PolicyInput
    selected_option: int
    log_probability: float
    probabilities: tuple[float, ...]
    model_version: str
```

These are data records, not service abstractions. `PolicyTrace` is placed in
`PolicyDecision.info["training"]`.

The trainable local policy exposes the same rendering operation for questions
created after collection:

```python
class TrainablePolicy(ActionProposalPolicy):
    def encode_state(
        self,
        observation: Any,
        info: Mapping[str, Any],
    ) -> Any:
        ...

    def render(
        self,
        observation: Any,
        info: Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
    ) -> tuple[PolicyInput, ...]:
        ...

    def forward(self, batch: PolicyBatch) -> Tensor:
        """Return answer-label logits."""
        ...
```

`render()` belongs here because the policy already owns its state encoder,
question format, tokenizer, answer labels, and VLM preprocessing. It must not
be duplicated in a standalone renderer.

At inference, SGLang performs the same rendering behind `/v1/decisions`.
Parity tests compare the local policy output with SGLang. The training loop
does not call the server on every action.

### Episode recording wrapper

Environment transitions and statistics belong in a Gym wrapper:

```python
@dataclass(frozen=True)
class RecordedTransition:
    observation: Any
    info: Mapping[str, Any]
    action: Any
    reward: float
    next_observation: Any
    next_info: Mapping[str, Any]
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class RecordedEpisode:
    episode_id: str
    transitions: tuple[RecordedTransition, ...]
    total_return: float
    length: int
    metrics: Mapping[str, Any]


class EpisodeRecorder(gym.Wrapper):
    """Record transitions and episode statistics from any Gym environment."""

    def __init__(
        self,
        env: gym.Env,
        *,
        metrics: Callable[
            [Sequence[RecordedTransition]],
            Mapping[str, Any],
        ] = lambda _: {},
    ):
        super().__init__(env)
        self.metrics = metrics
        self._observation = None
        self._info = {}
        self._transitions = []
        self._completed = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._observation = observation
        self._info = info
        self._transitions = []
        self._completed = None
        return observation, info

    def step(self, action):
        next_observation, reward, terminated, truncated, next_info = (
            self.env.step(action)
        )
        self._transitions.append(
            RecordedTransition(
                observation=self._observation,
                info=self._info,
                action=action,
                reward=float(reward),
                next_observation=next_observation,
                next_info=next_info,
                terminated=bool(terminated),
                truncated=bool(truncated),
            )
        )
        self._observation = next_observation
        self._info = next_info

        if terminated or truncated:
            total_return = sum(item.reward for item in self._transitions)
            self._completed = RecordedEpisode(
                episode_id=uuid4().hex,
                transitions=tuple(self._transitions),
                total_return=total_return,
                length=len(self._transitions),
                metrics=self.metrics(self._transitions),
            )
            next_info = {
                **next_info,
                "episode": {
                    "return": total_return,
                    "length": len(self._transitions),
                    **self._completed.metrics,
                },
            }

        return next_observation, reward, terminated, truncated, next_info

    def pop_episode(self) -> RecordedEpisode:
        if self._completed is None:
            raise RuntimeError("the episode has not finished")
        episode = self._completed
        self._completed = None
        return episode
```

This is the reusable place to record:

- states and actions;
- raw and wrapped rewards;
- episode return and length;
- termination reason;
- Mario progress, deaths, completion, coins, or other values exposed in
  `info`;
- timing and environment-specific statistics.

The wrapper is independent of Qwen and can also record random, scripted, or
human policies.

### Pairing policy traces with a recorded episode

The wrapper cannot see model logits because Gym's `step()` receives only the
decoded action. The rollout loop therefore keeps only the corresponding policy
traces:

```python
@dataclass(frozen=True)
class TrainingEpisode:
    group_id: str
    episode: RecordedEpisode
    policy_traces: tuple[PolicyTrace, ...]

    def __post_init__(self):
        if len(self.episode.transitions) != len(self.policy_traces):
            raise ValueError("every transition requires one policy trace")

    @property
    def total_return(self) -> float:
        return self.episode.total_return
```

```python
async def record_episode(
    env: EpisodeRecorder,
    policy: AsyncPolicy,
    *,
    group_id: str,
    env_seed: int,
    policy_seed: int,
) -> TrainingEpisode:
    policy.reset(seed=policy_seed)
    observation, info = env.reset(seed=env_seed)
    traces = []

    while True:
        decision = await policy.act(observation, info=info)
        traces.append(decision.info["training"])
        observation, _, terminated, truncated, info = env.step(decision.action)
        if terminated or truncated:
            break

    return TrainingEpisode(
        group_id=group_id,
        episode=env.pop_episode(),
        policy_traces=tuple(traces),
    )
```

The loop no longer constructs transitions or calculates statistics. It only
pairs policy traces with the episode produced by `EpisodeRecorder`.

## Recording an RLOO group

RLOO needs multiple episodes from the same task instance. Initially, create
fresh environments with the same reset seed and reset options:

```python
async def record_group(
    env_factory: Callable[[], EpisodeRecorder],
    policy_factory: Callable[[], AsyncPolicy],
    *,
    seed: int,
    group_size: int,
) -> tuple[TrainingEpisode, ...]:
    group_id = uuid4().hex
    return tuple(
        await asyncio.gather(
            *(
                record_episode(
                    env_factory(),
                    policy_factory(),
                    group_id=group_id,
                    env_seed=seed,
                    policy_seed=seed + index + 1,
                )
                for index in range(group_size)
            )
        )
    )
```

Each lightweight policy wrapper can share the same read-only model while using
its own sampling RNG. The environment seed is identical and the policy seed is
different for every episode. Model weights remain frozen until the whole group
has finished.

That is enough for the first implementation. Mid-episode emulator branching
can be added later as a Mario-specific collection optimization; it is not a
core training abstraction.

## Datasets

Dataset conversion is pure. It consumes recorded episodes and produces
tensors. It never steps an environment or calls an optimizer.

### Actor dataset

```python
@dataclass(frozen=True)
class ActorExample:
    policy_input: PolicyInput
    selected_option: int
    advantage: float
```

For a group of `G` episode returns:

```text
R_i = total return of episode i

b_i = mean of all R_j where j != i

A_i = R_i - b_i
```

Every selected action in episode `i` receives `A_i`. Normalize each episode's
loss by its number of actions so long episodes do not automatically contribute
more gradient:

```python
def episodes_to_rloo_dataset(
    groups: Sequence[Sequence[TrainingEpisode]],
) -> list[ActorExample]:
    examples = []

    for group in groups:
        returns = np.asarray(
            [episode.total_return for episode in group],
            dtype=np.float64,
        )
        for index, episode in enumerate(group):
            baseline = np.delete(returns, index).mean()
            advantage = float(returns[index] - baseline)
            per_step_advantage = advantage / max(len(episode.policy_traces), 1)

            examples.extend(
                ActorExample(
                    policy_input=trace.policy_input,
                    selected_option=trace.selected_option,
                    advantage=per_step_advantage,
                )
                for trace in episode.policy_traces
            )

    return examples
```

This is trajectory-level RLOO. It is intentionally the simplest critic-free
baseline. Reward-to-go or step-level credit assignment can be added later as a
different conversion function, without changing the policy, records, model, or
loss.

### Belief dataset

Belief examples are derived from future transitions in recorded episodes:

```python
@dataclass(frozen=True)
class BeliefExample:
    policy_input: PolicyInput
    target: tuple[float, ...]
```

A domain function defines one outcome:

```python
@dataclass(frozen=True)
class BeliefQuestion:
    horizon: int
    question: Mapping[str, Any]
    target: Callable[
        [RecordedTransition, Sequence[RecordedTransition]],
        Mapping[str, float],
    ]
```

Mario example:

```python
death_within_32 = BeliefQuestion(
    horizon=32,
    question={
        "death": {
            "type": "noul",
            "instructions": "Will Mario die within 32 emulator frames?",
            "criteria": {
                "true": "Mario dies",
                "false": "Mario remains alive",
            },
        }
    },
    target=death_target,
)
```

The conversion function looks ahead in the same episode, creates the target,
and asks the policy to render the belief question:

```python
def episodes_to_belief_dataset(
    episodes: Sequence[TrainingEpisode],
    policy: TrainablePolicy,
    questions: Sequence[BeliefQuestion],
) -> list[BeliefExample]:
    examples = []

    for episode in episodes:
        transitions = episode.episode.transitions
        for index, transition in enumerate(transitions):
            for belief in questions:
                future = transitions[index : index + belief.horizon]
                target_by_option = belief.target(transition, future)
                traces = policy.render(
                    observation=transition.observation,
                    info={
                        **transition.info,
                        "candidate_action": transition.action,
                    },
                    questions=belief.question,
                )
                examples.append(
                    BeliefExample(
                        policy_input=traces[0],
                        target=tuple(
                            target_by_option[option]
                            for option in traces[0].option_ids
                        ),
                    )
                )

    return examples
```

The first version uses factual one-hot outcomes for actions that were actually
taken. Repeated outcomes or emulator branches may later produce soft targets,
but the dataset and Brier loss do not change.

## Loss functions

Losses are plain functions.

### RLOO actor loss

```python
def rloo_loss(
    logits: Tensor,
    selected_options: Tensor,
    advantages: Tensor,
) -> Tensor:
    log_probabilities = logits.log_softmax(dim=-1)
    selected = log_probabilities.gather(
        dim=-1,
        index=selected_options[:, None],
    ).squeeze(-1)
    return -(advantages.detach() * selected).mean()
```

This is on-policy REINFORCE with a leave-one-out baseline. Perform one optimizer
update per collected batch. If old data is reused, importance correction is
required; the first implementation should simply reject stale model versions.

### Brier belief loss

```python
def brier_loss(
    logits: Tensor,
    targets: Tensor,
) -> Tensor:
    probabilities = logits.softmax(dim=-1)
    return (probabilities - targets).square().sum(dim=-1).mean()
```

### Reference retention

```python
def forward_kl_loss(
    logits: Tensor,
    reference_logits: Tensor,
) -> Tensor:
    reference = reference_logits.softmax(dim=-1)
    return torch.nn.functional.kl_div(
        logits.log_softmax(dim=-1),
        reference,
        reduction="batchmean",
    )
```

### Combined update

```python
actor_logits = policy.forward(actor_batch.policy_inputs)
belief_logits = policy.forward(belief_batch.policy_inputs)

actor = rloo_loss(
    actor_logits,
    actor_batch.selected_options,
    actor_batch.advantages,
)
belief = brier_loss(
    belief_logits,
    belief_batch.targets,
)

loss = actor + config.brier_weight * belief

if replay_batch is not None:
    logits = policy.forward(replay_batch.policy_inputs)
    with torch.no_grad():
        reference_logits = reference_policy.forward(replay_batch.policy_inputs)
    retention = forward_kl_loss(logits, reference_logits)
    loss = loss + config.retention_weight * retention

optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
optimizer.step()
```

No trainer class is necessary. This belongs in an executable training script
until repeated use reveals genuinely shared orchestration.

## Minimal package changes

```text
decisionworld/
  policy.py
    PolicyInput
    PolicyTrace
    TrainablePolicy

  wrappers.py
    EpisodeRecorder
    RecordedTransition
    RecordedEpisode

  trajectories.py
    TrainingEpisode
    record_episode()
    record_group()

  training/
    datasets.py
      ActorExample
      BeliefExample
      BeliefQuestion
      episodes_to_rloo_dataset()
      episodes_to_belief_dataset()

    losses.py
      rloo_loss()
      brier_loss()
      forward_kl_loss()

examples/
  train_mario_rloo.py
```

Do not add:

```text
branching.py
objectives.py
trainer.py
rendering.py
```

unless a concrete second implementation proves those abstractions are needed.

## Configuration

One ordinary dataclass is sufficient:

```python
@dataclass(frozen=True)
class TrainingConfig:
    group_size: int = 8
    max_episode_steps: int = 512
    learning_rate: float = 1e-5
    brier_weight: float = 0.2
    retention_weight: float = 0.05
    max_grad_norm: float = 1.0
```

Environment reward coefficients stay in the reward wrapper. Sampling
temperature stays in `CategoricalActionPolicy`.

## Train/serve parity

The local trainable policy and SGLang must agree on:

- model and tokenizer revision;
- chat template;
- decision prompt format version;
- answer position;
- label token IDs and option ordering;
- VLM image resizing, normalization, and frame ordering.

One parity test is sufficient as the contract:

```python
local = policy.render(observation, info, questions)
served = sglang_decisions(
    policy.encode_state(observation, info),
    questions,
    return_prompt_token_ids=True,
)

assert local.input_ids == served.prompt_token_ids
assert local.label_token_ids == served.label_token_ids
assert_close(
    policy.probabilities(local),
    served.probabilities,
    atol=parity_tolerance,
)
```

The policy owns the local rendering implementation. Existing
`SGLangTrainingCompiler` can be reduced to parity/export utilities instead of
becoming a separate training architecture.

## Tests

1. `EpisodeRecorder` captures the exact pre-state, action, reward, post-state,
   and termination flags.
2. `EpisodeRecorder` publishes correct return, length, and domain statistics.
3. `record_episode()` pairs every recorded transition with one policy trace.
4. `record_group()` uses one environment seed and distinct policy RNG seeds.
5. No model update occurs until an entire group finishes.
6. Hand-calculated RLOO returns produce the expected advantages.
7. An episode never contributes to its own leave-one-out baseline.
8. `rloo_loss()` reinforces positive-advantage actions and suppresses negative
   ones.
9. `brier_loss()` is zero when prediction equals the target.
10. Belief conversion observes only the declared future horizon.
11. Local policy rendering matches SGLang for text and image decisions.
12. Stale `model_version` rows are rejected by the training script.

## First implementation

Implement in this order:

1. Add generic `EpisodeRecorder` and episode-statistics tests.
2. Add `PolicyTrace` to the local trainable policy.
3. Record grouped episodes from a deterministic maze.
4. Add `episodes_to_rloo_dataset()` and `rloo_loss()`.
5. Confirm maze return improves without a critic.
6. Add factual belief conversion and `brier_loss()`.
7. Confirm held-out Brier score improves.
8. Add SGLang text parity tests.
9. Add VLM parity.
10. Run the same pipeline on Mario.

This is the complete core design. Snapshot branching, PPO clipping, step-level
advantages, distributed rollout workers, and soft counterfactual targets are
later optimizations, not prerequisites.
