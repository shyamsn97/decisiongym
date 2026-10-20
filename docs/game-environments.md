# Proposed Game Environments

**Status:** design proposal

**Date:** 2026-10-05

**Scope:** Slay the Spire, Pokémon Showdown, Balatro, and Minecraft adapters
for DecisionWorld.

## Executive summary

All four games can be exposed through DecisionWorld, but they should not be
implemented as if they have the same integration boundary.

| Priority | Environment | Recommended backend | Feasibility | Main risk |
| --- | --- | --- | --- | --- |
| 1 | Pokémon Showdown | Direct Pokémon Showdown `BattleStream` subprocess | High | Correctly encoding legal battle choices |
| 2 | Balatro | Jackdaw for training, checked against BalatroBot | Medium-high | Simulator drift from the commercial game |
| 3 | Slay the Spire | CommunicationMod over a managed game process | Medium | Incomplete and aging community protocol |
| 4 | Minecraft | Pinned MineRL container, or Craftium when exact Minecraft behavior is unnecessary | Medium-low | Runtime cost, reproducibility, and licensing |

The shared architecture should be:

1. Keep the game or simulator behind a small backend protocol.
2. Present a normal Gymnasium `DecisionEnv`.
3. Convert the legal commands at each decision point into a numbered,
   step-local action table.
4. Put the table and legal-action mask in the observation.
5. Let the policy choose a table slot rather than inventing a raw command.
6. Test the adapter with an in-process fake backend; keep the real game out of
   the default test suite.

This design fits the existing Mario and VizDoom adapters. It also avoids
redistributing commercial game binaries or assets.

## Goals

- Support symbolic or text-first decisions for all four domains.
- Preserve the ordinary Gymnasium `reset` and `step` API.
- Make every action offered to a model legal at the current decision point.
- Keep environment dynamics independent from model and policy code.
- Make seeded replay and backend version information visible when available.
- Support trajectory collection and `DecisionRecord` generation.
- Keep the core package installable without Java, Node, game binaries, or
  heavyweight simulators.

## Non-goals

- Reimplementing or distributing any commercial game.
- Claiming bit-exact fidelity where an upstream backend does not guarantee it.
- Supporting every game mode in the first release.
- Treating shaped reward as calibrated outcome supervision.
- Registering an environment with `gym.make()` when construction requires an
  external process, server, installation, or account.

## Shared DecisionWorld contract

### Backend injection

Each adapter should follow the existing backend pattern:

```python
class GameBackend(Protocol):
    def reset(self, *, seed: int | None, options: dict[str, object]) -> GameState:
        ...

    def step(self, command: str) -> GameState:
        ...

    def close(self) -> None:
        ...
```

The actual protocol can have game-specific typed methods. The important
boundary is that the environment owns Gymnasium behavior while the backend
owns process management and game I/O.

Real backends should be optional. Importing `decisionworld` must not launch a
process or require a game installation.

### Dynamic legal actions

These games do not have a useful static action list. A hand of cards, battle
request, shop, or inventory screen exposes a different legal set every step.
The adapter should normalize those commands into a bounded step-local table:

```text
legal_actions = [
  {"slot": 0, "command": "...", "description": "..."},
  {"slot": 1, "command": "...", "description": "..."},
]
```

The public action is `Discrete(max_actions)`. The observation contains:

- the current symbolic state or text rendering;
- a fixed-width action mask;
- descriptions for the currently occupied slots;
- a monotonic decision ID.

`step(slot)` resolves the slot against the table for the current decision ID.
An out-of-range, masked, or stale slot is an invalid action. It must not be
silently translated to a default command.

This representation is preferable to asking a model to emit backend command
syntax. It gives the decision head a complete, finite candidate set and keeps
command validation inside the environment.

The first implementation can encode the numbered options in the policy input
and use stable criteria such as `action_0` through `action_N`. A later shared
`LegalActionWrapper` could make this convention reusable across domains.

### Observation modes

Each adapter should expose one canonical observation mode first:

- `symbolic`: a JSON-compatible `gym.spaces.Dict`;
- `text`: a bounded text rendering generated from the symbolic state;
- `pixels`: only where visual behavior is part of the task.

Symbolic state should be the training default for Slay the Spire, Pokémon
Showdown, and Balatro. Minecraft should support pixels plus a small symbolic
task state when the backend provides it.

Raw backend payloads should not become the stable API. They change too easily
and often contain redundant, private, or version-specific fields.

### Episode and reward rules

Every environment should distinguish:

- `terminated=True`: the game or task reached a semantic terminal state;
- `truncated=True`: a configured step, wall-clock, or backend limit fired;
- environment reward: the declared task objective;
- optional shaping: a separate wrapper, never hidden in the base adapter.

`info["decisionworld"]` should include:

```text
backend
backend_version
decision_id
command
seed
outcome
termination_reason
```

When exact replay is unsupported, the environment should say so rather than
presenting the seed as a replay guarantee.

### Registration

Do not initially register these adapters as `DecisionWorld/*-v0`. Construct
them directly because they need a backend, external executable, or task
configuration. Registration is appropriate only if a backend can be created
locally with no hidden service and passes Gymnasium's environment checker.

### Training records

Trajectory conversion should emit `DecisionRecord` values with:

- `domain`: `slay_the_spire`, `pokemon_showdown`, `balatro`, or `minecraft`;
- `role`: character, format/player side, deck, or mission identity;
- `level_id`: seed, battle ID, stake/ante, or mission/world ID;
- `state`: canonical symbolic state or multimodal reference;
- `questions`: the ordered legal-action descriptions;
- `targets`: teacher probabilities, selected action, or observed outcomes.

The numbered slot is transient. Records must retain the command's semantic
description so they remain meaningful after replay.

## 1. Pokémon Showdown

### Recommended backend

Use the official-to-the-project
[Pokémon Showdown](https://github.com/smogon/pokemon-showdown) simulator as a
pinned Node subprocess. Its documented
[BattleStream API](https://github.com/smogon/pokemon-showdown/blob/master/sim/SIMULATOR.md)
supports direct, headless simulation without a WebSocket server, and its
[battle protocol](https://github.com/smogon/pokemon-showdown/blob/master/sim/SIM-PROTOCOL.md)
provides requests and updates.

[poke-env](https://poke-env.readthedocs.io/en/stable/) is useful as a reference
or fast prototype, especially for server-based self-play. A direct
`BattleStream` adapter is a cleaner long-term dependency for deterministic,
parallel local training.

This is a Pokémon Showdown API, not an API supplied by Nintendo or The Pokémon
Company.

### Initial scope

- Generation 9 singles.
- One configurable Showdown format.
- Team preview, move selection, switching, and forced switching.
- Self-play and scripted-opponent modes.
- Symbolic observations only.
- No ladder login, public-server automation, doubles, or visual assets.

### Environment contract

Suggested class:

```python
PokemonShowdownEnvironment(
    backend,
    *,
    format_id: str,
    player_team: str,
    opponent_team: str | None = None,
    opponent_policy=None,
    max_turns: int = 1_000,
)
```

Canonical observation fields:

- turn and request type;
- active Pokémon, revealed moves, status, boosts, and volatile effects;
- side conditions and weather/terrain;
- known party state for both sides;
- private information only for the controlled side;
- legal commands and action mask.

For singles, the backend command table should include legal `move` and
`switch` choices exactly as allowed by the current request. Team preview is a
separate request type. Doubles should wait because joint choices create a
larger combinatorial action set and need an explicit joint-action design.

### Rewards and outcomes

Base reward:

- `+1` win;
- `-1` loss;
- `0` tie or intermediate step.

Damage, knockouts, and switching heuristics belong in optional shaping
wrappers. The final outcome is the clean target for value estimation and
calibration.

Showdown accepts explicit simulator RNG state. Store the full seed and pinned
simulator commit in episode metadata.

### Tests

- Parse every request type in the initial scope.
- Never offer a disabled move or illegal switch.
- Resolve force-switch and team-preview requests.
- Run a seeded scripted battle to the same protocol outcome.
- Verify that one side never observes the opponent's private request.
- Test subprocess crash, malformed protocol, timeout, and clean shutdown.

### Acceptance criteria

- At least 1,000 seeded random-policy battles without protocol deadlock.
- Every submitted command came from the immediately preceding request.
- Two environments can run concurrently without stream cross-talk.
- A complete battle can be converted to DecisionWorld trajectories and
  training records.

## 2. Balatro

### Recommended backend

Use [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro), a Python
reimplementation intended for RL, for scalable training. Validate it
continuously against [BalatroBot](https://github.com/coder/balatrobot), a
community JSON-RPC mod that drives the installed game and supports headless,
fast execution.

Neither backend is a first-party Balatro API. Jackdaw must not be treated as an
authoritative simulator merely because it is faster. Seeded differential tests
against the live game are part of the adapter's correctness contract.

### Initial scope

- One unmodded game version.
- Standard run flow: blinds, hand play/discard, cash-out, shop, packs, and
  consumables.
- Symbolic observations.
- One training backend and one separately installed fidelity backend.
- No visual automation and no arbitrary community mods.

### Environment contract

Suggested classes:

```python
BalatroEnvironment(backend, *, stake, deck, max_decisions=10_000)
BalatroValidationBackend(endpoint)
```

Canonical observation fields:

- ante, round, blind, score target, hands, discards, money, and economy state;
- current hand and card properties;
- jokers, consumables, vouchers, deck changes, and relevant run modifiers;
- current phase;
- legal commands and action mask.

The command table should enumerate semantic actions such as:

- play a selected set of cards;
- discard a selected set;
- select or skip a blind;
- buy, sell, use, or skip an item;
- select pack contents;
- reroll or leave the shop.

Combinations must be generated by the backend and bounded explicitly. The
environment should not expose a huge fixed Cartesian action space containing
mostly illegal combinations.

### Rewards and outcomes

The base task needs a declared objective. Recommended presets:

- `survival`: sparse reward for clearing a blind and terminal run outcome;
- `score`: change in capped log score;
- `economy`: evaluation-only metrics, not a default reward.

Store raw score, chips, multiplier, ante reached, and win/loss in `info`.
Training experiments must name the selected reward preset.

### Fidelity testing

For a fixed game version and seed:

1. Reset Jackdaw and BalatroBot.
2. Compare the normalized initial state and legal actions.
3. Apply the same valid command to both.
4. Compare state transitions, RNG-dependent draws, score, money, and inventory.
5. Save the first divergence with both raw payloads.

Known intentional mismatches should be versioned fixtures, not broad ignored
fields. Upgrading either backend requires rerunning the corpus.

### Acceptance criteria

- A differential corpus covering every initial-scope phase.
- No unexplained divergence across the agreed seed corpus.
- Random legal play cannot crash the environment or enter an actionless,
  nonterminal state.
- Training can use Jackdaw without importing or launching BalatroBot.

## 3. Slay the Spire

### Recommended backend

Drive an installed copy through
[CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod), with
[ModTheSpire](https://github.com/kiooeht/ModTheSpire) and
[BaseMod](https://github.com/daviscook477/BaseMod). CommunicationMod exposes
structured game state and commands at decision points.

[gym-sts](https://github.com/kronion/gym-sts) demonstrates that this stack can
be wrapped and run headlessly, but it should be treated as a reference rather
than the maintained DecisionWorld dependency.

There is no first-party Slay the Spire RL API. The protocol is community
maintained and may not expose every game state or action.

### Initial scope

- Base game only, pinned version.
- Ironclad, Ascension 0.
- Combat and ordinary rewards/events.
- Symbolic observations.
- No workshop mods, custom characters, or Downfall.

### Environment contract

Suggested class:

```python
SlayTheSpireEnvironment(
    backend,
    *,
    character: str = "IRONCLAD",
    ascension: int = 0,
    max_decisions: int = 20_000,
)
```

Canonical observation fields:

- floor, act, room phase, HP, gold, keys, and map position;
- deck, draw/discard/exhaust piles, hand, relics, potions, and powers;
- enemies, intents, block, energy, and combat modifiers;
- screen type and pending choice;
- legal commands and action mask.

The command table should cover phase-specific choices:

- play a card with target when required;
- end turn;
- use or discard a potion;
- choose rewards, events, paths, campfire actions, and shop actions;
- confirm, skip, or proceed when legal.

Card plus target is one semantic candidate. This avoids a model choosing a
valid card followed by an invalid target.

### Rewards and outcomes

Default base reward:

- small reward for floor completion;
- larger reward for act completion;
- `+1` run victory;
- `-1` death.

The exact constants must be configuration, not hard-coded undocumented
behavior. Also report raw game score and terminal cause. For calibration work,
prefer explicit events such as survive combat, clear act, or win run.

### Process and replay behavior

Use one managed game process per environment. The backend is responsible for:

- launch and readiness;
- line framing and JSON validation;
- decision-point timeouts;
- graceful shutdown and forced cleanup;
- collecting game and mod versions.

CommunicationMod accepts seeds, but the adapter must not promise bit-identical
replay until tested for the pinned game/mod stack.

### Acceptance criteria

- Legal random play reaches multiple room and reward screen types.
- The environment survives a complete loss and a scripted act completion.
- No command is sent outside a decision point.
- Unsupported screens fail with a typed error containing the raw screen type.
- Tests use a fake backend; real-game smoke tests are opt-in.

## 4. Minecraft

### Recommended backend

For authentic Minecraft, use a pinned
[MineRL](https://github.com/minerllabs/minerl) runtime in a container with
locally acquired game assets. MineRL exposes Gym-style Minecraft 1.16.5 tasks
with pixel observations and keyboard/mouse-like actions.

[Project Malmo](https://github.com/microsoft/malmo) is archived and should not
be the new default. If exact Minecraft compatibility is unnecessary,
[Craftium](https://github.com/mikelma/craftium) is operationally cleaner, but it
is Luanti-based and must be described as Minecraft-like rather than Minecraft.

Minecraft is not one environment. Each mission defines its own observations,
reward, termination conditions, allowed commands, and reproducibility
requirements.

### Initial scope

Start with one bounded mission:

- single-agent;
- fixed world or small generated arena;
- obtain one named item or reach one landmark;
- discrete macro actions;
- RGB observation plus task inventory and pose;
- no public server, chat, unrestricted crafting, or long-horizon survival.

### Environment contract

Suggested class:

```python
MinecraftEnvironment(
    backend,
    mission,
    *,
    observation_mode="pixels+symbolic",
    action_repeat=1,
    max_steps=3_000,
)
```

Canonical observation fields:

- RGB frame;
- inventory subset relevant to the mission;
- health, hunger, pose, equipped item, and mission progress;
- previous macro action;
- backend tick and action mask.

The first action space should use a small, mission-specific set of macros:

- move/turn/look;
- jump;
- attack/use;
- select a relevant hotbar slot;
- craft one mission-relevant recipe when legal.

Do not expose arbitrary keyboard and camera combinations to a decision model in
the first version. A backend may translate one macro into several game ticks.
Record that duration in `info`.

`VisionPolicy` should receive frame stacks through Gymnasium's frame-stack
wrapper. Symbolic fields can be rendered alongside the images in a
`MultimodalInput`.

### Rewards and outcomes

The mission owns reward. The base adapter only forwards:

- backend reward;
- mission success;
- death;
- timeout;
- disconnect or backend failure.

Backend failure is a truncation, not a death. Reward shaping for distance,
inventory progress, or exploration should be an explicit mission wrapper.

### Reproducibility and operations

Assume that a reset seed is insufficient for exact replay until demonstrated.
Record:

- world or mission identifier;
- requested seed and observed spawn;
- MineRL/Minecraft/mod versions;
- container image digest;
- action-repeat and tick settings.

CI should never require Minecraft. Use a fake backend for contract tests and a
separate opt-in container smoke test. Cap startup time, episode wall time, and
orphan-process cleanup.

### Licensing boundary

Do not commit or publish Minecraft jars, extracted assets, credentials, or
generated images that contain redistributable game assets without review.
MineRL's repository license and package metadata have not always been
consistent; verify the pinned dependency's license before distribution.
Minecraft use must also comply with the current
[Minecraft EULA](https://www.minecraft.net/en-us/eula).

### Acceptance criteria

- The bounded mission can reset and terminate repeatedly without orphaned
  processes.
- Macro actions have deterministic adapter semantics, even if world dynamics
  are not bit-exact.
- Backend crash and timeout produce a clean truncation.
- The package and core tests contain no Minecraft binaries or assets.
- A documented container digest reproduces the smoke-test setup.

## Package layout

The proposed modules are:

```text
decisionworld/
  legal_actions.py
  slay_the_spire/
    __init__.py
    backend.py
    types.py
  pokemon_showdown/
    __init__.py
    backend.py
    protocol.py
    types.py
  balatro/
    __init__.py
    backend.py
    types.py
  minecraft/
    __init__.py
    backend.py
    missions.py
    types.py
tests/
  test_legal_actions.py
  test_slay_the_spire.py
  test_pokemon_showdown.py
  test_balatro.py
  test_minecraft.py
```

Optional dependencies should be separate extras so users install only what
they need. External executables and commercial games must still be installed
by the user; Python extras should not pretend to provide them.

## Implementation sequence

### Phase 0: shared action-table primitive

- Define the bounded legal-action table and stale decision-ID behavior.
- Add a state encoder that renders slot descriptions consistently.
- Test masking, serialization, overflow, invalid actions, and action history.

### Phase 1: Pokémon Showdown MVP

- Implement a managed `BattleStream` subprocess.
- Parse singles requests and protocol outcomes.
- Add scripted and random self-play.
- Add trajectory and `DecisionRecord` conversion.

This validates the dynamic-action design against an open, headless simulator
before commercial game processes are involved.

### Phase 2: Balatro training and validation pair

- Implement the Jackdaw backend.
- Implement the narrower BalatroBot validation backend.
- Build and gate on a seeded differential corpus.

### Phase 3: Slay the Spire process adapter

- Pin the game/mod protocol versions.
- Cover the initial screen-state matrix.
- Add opt-in real-game smoke tests and operational documentation.

### Phase 4: one Minecraft mission

- Choose authentic MineRL or explicitly Minecraft-like Craftium.
- Freeze a container/runtime.
- Implement one bounded mission before generalizing the interface.

## Release requirements

Every environment must have:

- a typed backend boundary;
- fake-backend unit tests;
- explicit action and observation spaces;
- action masks and stale-action rejection;
- timeout and cleanup behavior;
- backend/version metadata;
- documented reward and termination semantics;
- a license and asset-distribution note;
- at least one end-to-end trajectory example;
- an opt-in smoke test for the real backend.

An adapter is not ready merely because one episode can be played manually.
It is ready when legal actions, lifecycle failures, replay metadata, and
training serialization are all testable.

## Open decisions

1. Whether `LegalActionTable` belongs in core or remains private until two
   adapters use it.
2. The maximum candidate count accepted by the serving model and how overflow
   is represented.
3. Whether Showdown self-play is synchronous in one environment or composed
   from two policy endpoints.
4. Which Balatro game version and seed corpus define fidelity.
5. Whether Slay the Spire reward shaping belongs in the initial package.
6. Whether “Minecraft” must mean authentic Minecraft; if not, Craftium should
   be evaluated before accepting MineRL's operational burden.

## Source notes

- Pokémon Showdown simulator:
  <https://github.com/smogon/pokemon-showdown>
- Pokémon Showdown simulator API:
  <https://github.com/smogon/pokemon-showdown/blob/master/sim/SIMULATOR.md>
- Pokémon Showdown protocol:
  <https://github.com/smogon/pokemon-showdown/blob/master/sim/SIM-PROTOCOL.md>
- poke-env:
  <https://poke-env.readthedocs.io/en/stable/>
- Jackdaw:
  <https://github.com/TylerFlar/jackdaw-balatro>
- BalatroBot:
  <https://github.com/coder/balatrobot>
- CommunicationMod:
  <https://github.com/ForgottenArbiter/CommunicationMod>
- ModTheSpire:
  <https://github.com/kiooeht/ModTheSpire>
- BaseMod:
  <https://github.com/daviscook477/BaseMod>
- gym-sts:
  <https://github.com/kronion/gym-sts>
- MineRL:
  <https://github.com/minerllabs/minerl>
- Project Malmo:
  <https://github.com/microsoft/malmo>
- Craftium:
  <https://github.com/mikelma/craftium>
