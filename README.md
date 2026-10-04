# DecisionWorld

DecisionWorld works with ordinary Gymnasium environments. Environments that need to
interact with the same live system receive the same domain-owned state object:

- `MarioPlayEnvironment` observes and controls Mario;
- `MarioGenerationEnvironment` observes and extends a `RollingLevel`.

## Gymnasium API

First-party environments are registered and accept normal Gymnasium wrappers:

```python
import gymnasium as gym
import decisionworld

env = gym.make("DecisionWorld/Maze-v0")
env = gym.wrappers.RecordEpisodeStatistics(env)
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(1)
```

Third-party environments stay unchanged. Attach language-facing action semantics
with `DecisionWrapper`, then build a policy from the fully wrapped environment:

```python
from decisionworld import ActionSpec, DecisionWrapper, Policy

env = gym.make("CartPole-v1")
env = DecisionWrapper(
    env,
    instructions="Keep the pole upright.",
    actions={
        "left": ActionSpec(0, "Push the cart left."),
        "right": ActionSpec(1, "Push the cart right."),
    },
)
env = gym.wrappers.RecordEpisodeStatistics(env)
policy = Policy.from_env(env, client=client)
```

For pixel observations, apply Gymnasium's frame-stack wrapper before constructing
a `VisionPolicy`. A `(frames, height, width, channels)` observation is sent as an
ordered sequence of images, oldest to newest:

```python
from decisionworld import VisionPolicy

env = gym.wrappers.FrameStackObservation(pixel_env, stack_size=4)
env = DecisionWrapper(env, instructions="Choose an action.", actions=actions)
policy = VisionPolicy.from_env(env, client=client)
```

## Mario API

Create both environments over one `RollingLevel` when generation should happen
live:

```python
from decisionworld import MarioGenerationEnvironment, MarioPlayEnvironment, RollingLevel

state = RollingLevel(seed_tiles, config)
play_env = MarioPlayEnvironment(engine_backend, state)
edit_env = MarioGenerationEnvironment(state)

obs, info = play_env.reset(seed=42)
obs, reward, terminated, truncated, info = play_env.step(action)
```

Mario's default edit action carries its generation target and a row-major
`(14, 8)` NumPy tile array. Carrying the target lets the world reject output
that became stale while a remote policy was deciding.
The six play actions are available through `PlayerAction`:

```python
from decisionworld import PlayerAction

play_env.step(PlayerAction.RIGHT_JUMP)
```

## Structured-action player policy

Policies are environment-agnostic. The environment owns the observation
representation; `Policy` only maps that observation to an action:

```python
from typesafe_sdk import AsyncTypeSafeClient

from decisionworld import JevActionClient, Policy, to_json_tree
from decisionworld.mario import PLAYER_ACTION_CRITERIA, PLAYER_ACTION_IDS


jev = AsyncTypeSafeClient()
policy = Policy(
    play_env.observation_space,
    play_env.action_space,
    client=JevActionClient(jev),
    instructions="Choose Mario's next controller action.",
    criteria=PLAYER_ACTION_CRITERIA,
    decode=PLAYER_ACTION_IDS.__getitem__,
    state_encoder=lambda observation, info: to_json_tree(observation),
    normalize=lambda value: value.strip().lower(),
)

observation, info = play_env.reset(seed=42)
decision = await policy.act(observation, info=info)
observation, reward, terminated, truncated, info = play_env.step(
    decision.action
)
```

OpenJEV uses the same policy without changing Mario code:

```python
from decisionworld import OpenJevActionClient

policy.client = OpenJevActionClient(api_key)
```

DecisionWorld calls SGLang's native decision endpoint directly; there is no DecisionWorld
proxy server. The endpoint was added after SGLang 0.5.20, so pin a revision
containing commit `16d1c93b` until it appears in a release:

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen3.5-0.8B \
    --port 30000
```

The same launch can be represented in Python and started inside a local
process, Modal function, or another container:

```python
from decisionworld import SGLangActionClient
from decisionworld.decision import SGLangDeployment

server = SGLangDeployment(
    model="Qwen/Qwen3.5-0.8B",
    extra_args=("--dtype", "bfloat16"),
)
# server.command() is suitable for a container entrypoint.
# server.start() owns a local child process and waits for /health.

policy.client = SGLangActionClient(
    model="Qwen/Qwen3.5-0.8B",
    base_url="http://127.0.0.1:30000",
)
```

Vision-capable Qwen models use the same client. Pass an OpenAI-compatible
multimodal observation instead of symbolic state:

```python
from decisionworld import MultimodalInput

frame = MultimodalInput.from_image_bytes(
    png_bytes,
    text="Current Mario frame.",
)
action = await client.choose(
    state=frame,
    instructions="Choose the next action.",
    criteria={"left": "Move left", "right": "Move right", "jump": "Jump"},
)
```

For CleanRL-style pixel observations, the backend returns a `uint8` image and
declares a matching `Box` observation space. The reusable vision policy
consumes that observation directly:

```python
from decisionworld import VisionPolicy

policy = VisionPolicy(
    play_env.observation_space,
    play_env.action_space,
    client=client,
    instructions="Choose Mario's next controller action.",
    criteria=PLAYER_ACTION_CRITERIA,
    decode=PLAYER_ACTION_IDS.__getitem__,
    normalize=lambda value: value.strip().lower(),
)
```

SGLang's native `/v1/systemone` endpoint is text-only. DecisionWorld sends image
decisions to `/v1/chat/completions` with constrained one-token `A/B/C` labels
and returns the same `StructuredAction` shape. Use the same model processor,
chat template, `vlm_choice_v1` message builder, and label ordering during
LoRA/RL training to preserve train/serve parity.

Install the optional Modal integration:

```bash
pip install "decisionworld[modal]"
```

```python
from decisionworld.decision import ModalSGLangDeployment

ModalSGLangDeployment(
    model="Qwen/Qwen3.5-0.8B",
    gpu="L40S",
    secret_names=("huggingface",),
).deploy()
```

`deploy()` uses Modal's Python SDK directly and prints the HTTPS endpoint; use
that URL as `SGLangActionClient(base_url=...)`. It accepts
`environment_name`, `tag`, `strategy`, and `show_progress` arguments. The
helper mounts a persistent Hugging Face cache, starts and stops SGLang with the
container, exposes its native API, and configures serverless concurrency and
scale-down. The endpoint is public by default; set `requires_proxy_auth=True`
when the caller supplies Modal proxy authentication headers. The default
SGLang image tracks `dev` because native decision endpoints are newer than the
latest compatible release; set `image=` to a pinned SGLang tag or digest for
production.

The benchmark backends are deliberately separate:

- Native SGLang calls `/v1/systemone` on a causal language model.
- A learned decision head is exported as a Hugging Face
  `Qwen3ForSequenceClassification` checkpoint and served by SGLang's
  `/v1/score` endpoint.

See [Contrastive language models for DecisionWorld](docs/contrastive-language-models.md)
for the CLM dual-encoder training and evaluation proposal.

Native training examples are not rendered independently by DecisionWorld.
`SGLangTrainingCompiler` sends `/v1/decisions` requests with
`return_prompt_token_ids=true`, pins `prompt_format_version=1`, and stores the
exact prompt and label IDs used by SGLang. A changed server format therefore
fails dataset preparation instead of silently creating train/serve skew.

Install the optional SDK dependency with the TypeSafe package index:

```bash
python -m pip install "decisionworld[jev]" \
    --extra-index-url https://pypi.typesafe.ai/
```

The caller owns the supplied TypeSafe SDK client's lifecycle.

## Jev level generation

For zero-shot Jev, the example predicts two consecutive two-column sections:

```python
from decisionworld import CategoricalActionPolicy, MarioSectionGenerationPolicy

base_policy = MarioSectionGenerationPolicy(
    edit_env.observation_space,
    edit_env.action_space,
    client=JevActionClient(jev),
    tile_classes=tile_classes,
)
generator = CategoricalActionPolicy(base_policy, temperature=0.8)

observation, info = edit_env.reset()
decision = await generator.act(observation, info=info)
observation, reward, terminated, truncated, info = edit_env.step(
    decision.action
)
```

The returned semantic action contains two mappings such as
`{"type": "pipe", "height": 3}`. Each section can be `empty`, `block`,
`floating_block`, or `pipe`; the decoder emits a concrete 14×4 tile region and
constructs valid paired pipe tops and bodies. Wrap the proposal policy with
`CategoricalActionPolicy` for seeded sampling or `GreedyActionPolicy` for
deterministic argmax selection. Both wrappers operate on provider probabilities
and are domain-independent. `MarioGenerationPolicy` remains available for
unrestricted direct per-tile actions. The example sends the five immediately
preceding columns as compact ASCII rows.

### Run Jev on a static Mario level

The example harness uses MarioGPT's packaged Mario-AI-Framework runtime and a
direct in-process `MarioAgent` adapter:

```bash
python -m pip install jpype1
python -m pip install mario-gpt==0.1.3 --no-deps

python examples/run_mario.py \
    --output-dir artifacts/jev-mario \
    --timer 8 \
    --action-repeat 8
```

To use native SGLang instead of hosted Jev:

```bash
python examples/run_mario.py \
    --output-dir artifacts/sglang-mario \
    --client sglang \
    --sglang-url http://127.0.0.1:30000 \
    --model Qwen/Qwen3.5-0.8B \
    --timer 8 \
    --action-repeat 8
```

For live Qwen VLM control, install the vision extra and point the same harness
at the deployed Qwen3.8 endpoint:

```bash
python -m pip install "decisionworld[vision]"

python examples/run_mario.py \
    --output-dir artifacts/qwen38-mario \
    --client sglang \
    --vision \
    --sglang-url https://YOUR-MODAL-ENDPOINT \
    --model Qwen/Qwen3.8-27B-FP8 \
    --timer 8 \
    --action-repeat 8
```

The live Java bridge renders the current `MarioWorld` offscreen before every
action and passes the PNG in memory to `VisionPolicy`. No screen capture or
post-hoc replay is used for inference.

It writes:

- `trace.jsonl`: observations, Jev choices, actions, request IDs, and latency;
- `frames/`: live RGB observations used by the VLM;
- `gameplay.mp4`: a video rendered from the real engine observation stream;
- `result.json`: final status and completion.

Jump actions are pulsed during repeated-action windows so consecutive
`RIGHT_JUMP` decisions release and repress the jump button correctly.

## Infinite levels

`RollingLevel` is domain-owned shared state. Its seed is finite, but generation
can append fixed-width chunks while play advances:

```python
target_chunk, target_offset = state.frontier

if state.can_append(tile_batch.shape[1]):
    state.append_at(
        target_chunk,
        target_offset,
        tile_batch,
    )

# Called when play reaches a new chunk.
state.advance(player_chunk)
```

Generation is bounded by `MarioConfig.chunks_ahead`. When that lookahead is
full, generation pauses until Mario advances. Advancing also discards chunks
older than `MarioConfig.chunks_behind`, so memory use does not grow with the
distance travelled.

This initial implementation is forward-only: evicted chunks cannot be revisited.
Player and edit observations therefore use an `int64` chunk ID plus a
chunk-local offset instead of a bounded global X coordinate. Viewports,
generation context, and edit actions remain fixed-size.