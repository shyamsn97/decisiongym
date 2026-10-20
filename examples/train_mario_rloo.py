from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import modal

ROOT = Path(__file__).resolve().parents[1]
JAVA_SOURCES = ROOT / "examples/java"
DEFAULT_LEVEL = ROOT / "examples/levels/original-lvl-1.txt"


@dataclass(frozen=True)
class MarioTrainingConfig:
    model: str = "Qwen/Qwen3.5-0.8B"
    run_name: str = "mario-qwen35-08b-rloo"
    iterations: int = 1
    group_size: int = 2
    timer_seconds: int = 6
    action_repeat: int = 8
    temperature: float = 1.0
    learning_rate: float = 1e-6
    clip_ratio: float = 0.2
    kl_coefficient: float = 0.05
    target_kl: float = 0.05
    max_kl_coefficient: float = 2.0
    entropy_coefficient: float = 0.02
    target_entropy: float = 1.0
    max_entropy_coefficient: float = 1.0
    update_epochs: int = 2
    micro_batch_size: int = 8
    brier_weight: float = 0.05
    completion_scale: float = 100.0
    win_bonus: float = 100.0
    death_penalty: float = -25.0
    no_progress_penalty: float = -0.05
    progress_threshold: float = 0.005
    checkpoint_every: int = 5
    lora_rank: int = 8
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.run_name:
            raise ValueError("run_name cannot be empty")
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if self.group_size < 2:
            raise ValueError("group_size must be at least two")
        if self.timer_seconds <= 0 or self.action_repeat <= 0:
            raise ValueError("timer_seconds and action_repeat must be positive")
        if not 0.0 < self.clip_ratio < 1.0:
            raise ValueError("clip_ratio must be between zero and one")
        if self.kl_coefficient < 0.0 or self.entropy_coefficient < 0.0:
            raise ValueError("KL and entropy coefficients cannot be negative")
        if self.target_kl <= 0.0 or self.target_entropy <= 0.0:
            raise ValueError("KL and entropy targets must be positive")
        if self.max_kl_coefficient < self.kl_coefficient:
            raise ValueError("maximum KL coefficient is below its initial value")
        if self.max_entropy_coefficient < self.entropy_coefficient:
            raise ValueError("maximum entropy coefficient is below its initial value")
        if self.update_epochs <= 0:
            raise ValueError("update_epochs must be positive")
        if self.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if self.checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be positive")


APP_NAME = "decisionworld-mario-rloo"
HF_CACHE = "/cache/huggingface"
CHECKPOINTS = "/checkpoints"
REMOTE_JAVA = "/root/decisionworld-java"
REMOTE_LEVEL = "/root/original-lvl-1.txt"

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("openjdk-17-jdk-headless", "git")
    .uv_pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "pillow>=10",
        "numpy>=1.26",
        "gymnasium>=0.29,<2",
        "jpype1>=1.5",
        "mario-gpt==0.1.3",
        "accelerate>=1.0",
        "peft>=0.17",
    )
    .uv_pip_install(
        "transformers @ git+https://github.com/huggingface/transformers.git@main",
    )
    .env({"HF_HOME": HF_CACHE, "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("decisionworld", copy=True)
    .add_local_dir(JAVA_SOURCES, REMOTE_JAVA, copy=True)
    .add_local_file(DEFAULT_LEVEL, REMOTE_LEVEL, copy=True)
)

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name(
    "decisionworld-huggingface-cache",
    create_if_missing=True,
)
checkpoint_volume = modal.Volume.from_name(
    "decisionworld-training-checkpoints",
    create_if_missing=True,
)


@app.function(
    image=image,
    gpu="L40S",
    timeout=6 * 60 * 60,
    volumes={HF_CACHE: hf_volume, CHECKPOINTS: checkpoint_volume},
)
def train(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    import io
    import json
    import math
    import os
    import subprocess
    import tempfile
    from importlib.metadata import distribution

    import jpype
    import jpype.imports
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from decisionworld.decision.sglang import multimodal_choice_messages
    from decisionworld.mario.types import (
        PLAYER_ACTION_CRITERIA,
        PlayerAction,
    )
    from decisionworld.training.losses import (
        brier_loss,
        categorical_entropy,
        clipped_policy_loss,
        forward_kl_loss,
    )

    config = MarioTrainingConfig(**config_dict)
    torch.manual_seed(config.seed)
    device = torch.device("cuda")

    def mario_asset(relative: str) -> Path:
        package = distribution("mario-gpt")
        path = Path(package.locate_file(Path("mario_gpt") / relative))
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    jar = mario_asset("simulator/PlayAstar.jar")
    image_dir = mario_asset("simulator/img")
    java_output = Path(tempfile.mkdtemp(prefix="decisionworld-java-"))
    java_files = (Path(REMOTE_JAVA) / "decisionworld/bridge/LiveFrameMarioBatch.java",)
    subprocess.run(
        [
            "javac",
            "-classpath",
            str(jar),
            "-d",
            str(java_output),
            *(str(path) for path in java_files),
        ],
        check=True,
    )
    jpype.startJVM(classpath=[str(java_output), str(jar)])
    LiveFrameMarioBatch = jpype.JClass("decisionworld.bridge.LiveFrameMarioBatch")

    processor = AutoProcessor.from_pretrained(config.model)
    base_model = AutoModelForImageTextToText.from_pretrained(
        config.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    base_model.config.use_cache = False
    model = get_peft_model(
        base_model,
        LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_rank * 2,
            lora_dropout=0.0,
            bias="none",
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
    )

    action_ids = tuple(PlayerAction)
    action_options = tuple(PLAYER_ACTION_CRITERIA)
    action_descriptions = dict(PLAYER_ACTION_CRITERIA)

    def label_token_ids(count: int) -> torch.Tensor:
        labels = tuple(chr(ord("A") + index) for index in range(count))
        token_ids = []
        for label in labels:
            encoded = processor.tokenizer.encode(
                label,
                add_special_tokens=False,
            )
            if len(encoded) != 1:
                raise RuntimeError(
                    f"decision label {label!r} is not one token: {encoded!r}"
                )
            token_ids.append(encoded[0])
        return torch.tensor(token_ids, device=device, dtype=torch.long)

    def model_inputs(
        pngs: list[bytes],
        *,
        instructions: str,
        criteria: Dict[str, str],
    ) -> Dict[str, Any]:
        conversations = []
        for png in pngs:
            frame = Image.open(io.BytesIO(png)).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": frame},
                        {
                            "type": "text",
                            "text": "This is the current Super Mario game frame.",
                        },
                    ],
                }
            ]
            conversations.append(
                multimodal_choice_messages(
                    messages,
                    instructions,
                    criteria,
                )
            )
        inputs = processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
        return {
            name: value.to(device) if hasattr(value, "to") else value
            for name, value in inputs.items()
        }

    def decision_logits(
        pngs: list[bytes],
        *,
        instructions: str,
        criteria: Dict[str, str],
    ) -> torch.Tensor:
        inputs = model_inputs(
            pngs,
            instructions=instructions,
            criteria=criteria,
        )
        output = model(**inputs, use_cache=False)
        labels = label_token_ids(len(criteria))
        attention_mask = inputs["attention_mask"]
        positions = (
            attention_mask.shape[1] - 1 - attention_mask.flip(dims=(1,)).argmax(dim=1)
        )
        batch_indices = torch.arange(len(pngs), device=device)
        answer_logits = output.logits[batch_indices, positions].float()
        return answer_logits.index_select(1, labels)

    @dataclass
    class ActionRecord:
        png: bytes
        selected_option: int
        completion: float
        old_log_probability: float
        probabilities: tuple[float, ...]
        reference_logits: tuple[float, ...]
        reward: float = 0.0
        advantage: float = 0.0

    @dataclass
    class Episode:
        records: list[ActionRecord]
        episode_return: float
        completion: float
        won: bool
        status: str

    level = Path(REMOTE_LEVEL).read_text(encoding="utf-8")

    def action_buttons(
        action: PlayerAction,
        *,
        hold_jump: bool,
    ) -> list[bool]:
        buttons = [False] * 5
        if action in (PlayerAction.LEFT, PlayerAction.LEFT_JUMP):
            buttons[0] = True
        if action in (PlayerAction.RIGHT, PlayerAction.RIGHT_JUMP):
            buttons[1] = True
        if hold_jump and action in (
            PlayerAction.JUMP,
            PlayerAction.LEFT_JUMP,
            PlayerAction.RIGHT_JUMP,
        ):
            buttons[4] = True
        return buttons

    def play_group(iteration: int) -> list[Episode]:
        batch = LiveFrameMarioBatch()
        batch.initialize(
            level,
            config.timer_seconds,
            str(image_dir) + os.sep,
            config.group_size,
        )
        records: list[list[ActionRecord]] = [[] for _ in range(config.group_size)]
        actions = [PlayerAction.NOOP] * config.group_size
        repeats = [0] * config.group_size
        generators = [
            torch.Generator(device=device).manual_seed(
                config.seed + iteration * config.group_size + index
            )
            for index in range(config.group_size)
        ]

        while any(batch.isRunning(index) for index in range(config.group_size)):
            due = [
                index
                for index in range(config.group_size)
                if batch.isRunning(index) and repeats[index] == 0
            ]
            if due:
                pngs = [bytes(frame) for frame in batch.renderFrames(due)]
                model.eval()
                with torch.no_grad():
                    logits = decision_logits(
                        pngs,
                        instructions=(
                            "Choose Mario's controller action. Prefer safe "
                            "forward progress and avoid death."
                        ),
                        criteria=action_descriptions,
                    )
                    scaled_logits = logits / config.temperature
                    probabilities = F.softmax(scaled_logits, dim=-1)
                    with model.disable_adapter():
                        reference_logits = decision_logits(
                            pngs,
                            instructions=(
                                "Choose Mario's controller action. Prefer safe "
                                "forward progress and avoid death."
                            ),
                            criteria=action_descriptions,
                        )
                for row, index in enumerate(due):
                    selected = int(
                        torch.multinomial(
                            probabilities[row],
                            num_samples=1,
                            generator=generators[index],
                        ).item()
                    )
                    actions[index] = action_ids[selected]
                    probability = probabilities[row, selected]
                    records[index].append(
                        ActionRecord(
                            png=pngs[row],
                            selected_option=selected,
                            completion=float(batch.completion(index)),
                            old_log_probability=float(probability.log().cpu()),
                            probabilities=tuple(
                                float(value) for value in probabilities[row].cpu()
                            ),
                            reference_logits=tuple(
                                float(value) for value in reference_logits[row].cpu()
                            ),
                        )
                    )
                    repeats[index] = config.action_repeat

            buttons = []
            for index in range(config.group_size):
                if batch.isRunning(index):
                    repeats[index] -= 1
                buttons.append(
                    action_buttons(
                        actions[index],
                        hold_jump=repeats[index] > 0,
                    )
                )
            batch.step(buttons)

        episodes = []
        for index, episode_records in enumerate(records):
            completion = float(batch.completion(index))
            status = str(batch.status(index))
            won = "WIN" in status.upper()
            lost = "LOSE" in status.upper()
            for record_index, record in enumerate(episode_records):
                next_completion = (
                    episode_records[record_index + 1].completion
                    if record_index + 1 < len(episode_records)
                    else completion
                )
                delta = next_completion - record.completion
                record.reward = config.completion_scale * delta
                if delta <= 0.0:
                    record.reward += config.no_progress_penalty
                if record_index + 1 == len(episode_records):
                    if won:
                        record.reward += config.win_bonus
                    elif lost:
                        record.reward += config.death_penalty
            episodes.append(
                Episode(
                    records=episode_records,
                    episode_return=sum(record.reward for record in episode_records),
                    completion=completion,
                    won=won,
                    status=status,
                )
            )
        return episodes

    history = []
    checkpoint_dir = Path(CHECKPOINTS) / config.run_name

    def save_checkpoint() -> None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint_dir)
        processor.save_pretrained(checkpoint_dir)
        (checkpoint_dir / "training-result.json").write_text(
            json.dumps(
                {"config": asdict(config), "history": history},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        checkpoint_volume.commit()

    current_kl_coefficient = config.kl_coefficient
    current_entropy_coefficient = config.entropy_coefficient
    for iteration in range(config.iterations):
        episodes = play_group(iteration)
        returns = [episode.episode_return for episode in episodes]
        returns_to_go = []
        for episode in episodes:
            running_return = 0.0
            episode_returns_to_go = []
            for record in reversed(episode.records):
                running_return = record.reward + running_return
                episode_returns_to_go.append(running_return)
            returns_to_go.append(tuple(reversed(episode_returns_to_go)))
        max_steps = max(len(values) for values in returns_to_go)
        for step in range(max_steps):
            active = [
                index
                for index, values in enumerate(returns_to_go)
                if step < len(values)
            ]
            for index in active:
                others = [
                    returns_to_go[other][step] for other in active if other != index
                ]
                episodes[index].records[step].advantage = (
                    returns_to_go[index][step] - sum(others) / len(others)
                    if others
                    else 0.0
                )

        advantages = [
            episode.records[0].advantage if episode.records else 0.0
            for episode in episodes
        ]
        actor_records = [record for episode in episodes for record in episode.records]
        actor_rows = sum(len(episode.records) for episode in episodes)
        advantage_mean = sum(record.advantage for record in actor_records) / actor_rows
        advantage_variance = (
            sum((record.advantage - advantage_mean) ** 2 for record in actor_records)
            / actor_rows
        )
        advantage_scale = max(math.sqrt(advantage_variance), 1e-6)
        epoch_actor_losses = []
        epoch_entropies = []
        epoch_kls = []
        grad_norms = []
        for _ in range(config.update_epochs):
            optimizer.zero_grad(set_to_none=True)
            actor_value = 0.0
            entropy_value = 0.0
            kl_value = 0.0
            model.train()
            for start in range(0, actor_rows, config.micro_batch_size):
                records = actor_records[start : start + config.micro_batch_size]
                logits = (
                    decision_logits(
                        [record.png for record in records],
                        instructions=(
                            "Choose Mario's controller action. Prefer safe "
                            "forward progress and avoid death."
                        ),
                        criteria=action_descriptions,
                    )
                    / config.temperature
                )
                selected = torch.tensor(
                    [record.selected_option for record in records],
                    device=device,
                )
                old_log_probabilities = torch.tensor(
                    [record.old_log_probability for record in records],
                    device=device,
                )
                record_advantages = torch.tensor(
                    [
                        (record.advantage - advantage_mean) / advantage_scale
                        for record in records
                    ],
                    device=device,
                )
                reference_logits = (
                    torch.tensor(
                        [record.reference_logits for record in records],
                        device=device,
                    )
                    / config.temperature
                )
                policy_loss = clipped_policy_loss(
                    logits,
                    selected,
                    old_log_probabilities,
                    record_advantages,
                    clip_ratio=config.clip_ratio,
                )
                entropy = categorical_entropy(logits)
                kl_loss = forward_kl_loss(logits, reference_logits)
                weight = len(records) / actor_rows
                loss = weight * (
                    policy_loss
                    + current_kl_coefficient * kl_loss
                    - current_entropy_coefficient * entropy
                )
                loss.backward()
                actor_value += weight * float(policy_loss.detach().cpu())
                entropy_value += weight * float(entropy.detach().cpu())
                kl_value += weight * float(kl_loss.detach().cpu())
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )
            optimizer.step()
            epoch_actor_losses.append(actor_value)
            epoch_entropies.append(entropy_value)
            epoch_kls.append(kl_value)
            grad_norms.append(float(grad_norm.detach().cpu()))

        belief_value = 0.0
        belief_criteria = {
            "yes": "Mario advances by at least the requested amount.",
            "no": "Mario does not advance by the requested amount.",
        }
        belief_rows = 0
        belief_positives = 0
        optimizer.zero_grad(set_to_none=True)
        for episode_index, episode in enumerate(episodes):
            if len(episode.records) < 2:
                continue
            record_index = (iteration + episode_index) % (len(episode.records) - 1)
            record = episode.records[record_index]
            next_record = episode.records[record_index + 1]
            selected_action = action_options[record.selected_option]
            logits = decision_logits(
                [record.png],
                instructions=(
                    "After taking the candidate action "
                    f"{selected_action!r}, will Mario advance by at least "
                    f"{config.progress_threshold:.3f} completion before the "
                    "next decision?"
                ),
                criteria=belief_criteria,
            )[0]
            progressed = (
                next_record.completion - record.completion >= config.progress_threshold
            )
            target = torch.tensor(
                [1.0 if progressed else 0.0, 0.0 if progressed else 1.0],
                device=device,
            )
            belief_loss = brier_loss(logits[None, :], target[None, :])
            weighted = config.brier_weight * belief_loss / config.group_size
            weighted.backward()
            belief_value += float(belief_loss.detach().cpu())
            belief_rows += 1
            belief_positives += int(progressed)

        if belief_rows:
            belief_grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )
            optimizer.step()
        else:
            belief_grad_norm = torch.tensor(math.nan)
        action_frequencies = {
            action_options[index]: sum(
                record.selected_option == index for record in actor_records
            )
            for index in range(len(action_options))
        }
        unique_trajectories = len(
            {
                tuple(record.selected_option for record in episode.records)
                for episode in episodes
            }
        )
        rollout_entropy = (
            sum(
                -sum(
                    probability * math.log(max(probability, 1e-12))
                    for probability in record.probabilities
                )
                for record in actor_records
            )
            / actor_rows
        )
        used_kl_coefficient = current_kl_coefficient
        used_entropy_coefficient = current_entropy_coefficient
        measured_kl = epoch_kls[-1]
        measured_entropy = epoch_entropies[-1]
        if measured_kl > config.target_kl:
            current_kl_coefficient = min(
                config.max_kl_coefficient,
                current_kl_coefficient * min(2.0, measured_kl / config.target_kl),
            )
        elif measured_kl < config.target_kl / 2.0:
            current_kl_coefficient = max(
                config.kl_coefficient,
                current_kl_coefficient / 1.25,
            )
        if measured_entropy < config.target_entropy:
            current_entropy_coefficient = min(
                config.max_entropy_coefficient,
                current_entropy_coefficient
                * min(2.0, config.target_entropy / max(measured_entropy, 1e-6)),
            )
        elif measured_entropy > config.target_entropy * 1.2:
            current_entropy_coefficient = max(
                config.entropy_coefficient,
                current_entropy_coefficient / 1.1,
            )
        metrics = {
            "iteration": iteration,
            "returns": returns,
            "advantages": advantages,
            "completion": [episode.completion for episode in episodes],
            "status": [episode.status for episode in episodes],
            "decisions": [len(episode.records) for episode in episodes],
            "actor_rows": actor_rows,
            "action_frequencies": action_frequencies,
            "unique_trajectories": unique_trajectories,
            "rollout_entropy": rollout_entropy,
            "actor_loss": epoch_actor_losses[-1],
            "mean_entropy": epoch_entropies[-1],
            "mean_kl": epoch_kls[-1],
            "advantage_mean": advantage_mean,
            "advantage_scale": advantage_scale,
            "kl_coefficient": used_kl_coefficient,
            "next_kl_coefficient": current_kl_coefficient,
            "entropy_coefficient": used_entropy_coefficient,
            "next_entropy_coefficient": current_entropy_coefficient,
            "epoch_actor_losses": epoch_actor_losses,
            "epoch_entropies": epoch_entropies,
            "epoch_kls": epoch_kls,
            "belief_rows": belief_rows,
            "belief_positive_rate": (
                belief_positives / belief_rows if belief_rows else math.nan
            ),
            "mean_brier": (belief_value / belief_rows if belief_rows else math.nan),
            "actor_grad_norms": grad_norms,
            "belief_grad_norm": float(belief_grad_norm.detach().cpu()),
        }
        history.append(metrics)
        print(json.dumps(metrics, sort_keys=True))
        if (
            iteration + 1
        ) % config.checkpoint_every == 0 or iteration + 1 == config.iterations:
            save_checkpoint()

    jpype.shutdownJVM()
    return {
        "checkpoint": str(checkpoint_dir),
        "config": asdict(config),
        "history": history,
    }


def run_training(config: MarioTrainingConfig) -> Dict[str, Any]:
    """Run an ephemeral Modal training app directly from Python."""

    with modal.enable_output(), app.run():
        return train.remote(asdict(config))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-name",
        default="mario-qwen35-08b-rloo",
    )
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--timer-seconds", type=int, default=6)
    parser.add_argument("--action-repeat", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--kl-coefficient", type=float, default=0.05)
    parser.add_argument("--target-kl", type=float, default=0.05)
    parser.add_argument("--max-kl-coefficient", type=float, default=2.0)
    parser.add_argument("--entropy-coefficient", type=float, default=0.02)
    parser.add_argument("--target-entropy", type=float, default=1.0)
    parser.add_argument("--max-entropy-coefficient", type=float, default=1.0)
    parser.add_argument("--update-epochs", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--brier-weight", type=float, default=0.05)
    parser.add_argument("--death-penalty", type=float, default=-25.0)
    parser.add_argument("--no-progress-penalty", type=float, default=-0.05)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = MarioTrainingConfig(
        run_name=args.run_name,
        iterations=args.iterations,
        group_size=args.group_size,
        timer_seconds=args.timer_seconds,
        action_repeat=args.action_repeat,
        learning_rate=args.learning_rate,
        clip_ratio=args.clip_ratio,
        kl_coefficient=args.kl_coefficient,
        target_kl=args.target_kl,
        max_kl_coefficient=args.max_kl_coefficient,
        entropy_coefficient=args.entropy_coefficient,
        target_entropy=args.target_entropy,
        max_entropy_coefficient=args.max_entropy_coefficient,
        update_epochs=args.update_epochs,
        micro_batch_size=args.micro_batch_size,
        brier_weight=args.brier_weight,
        death_penalty=args.death_penalty,
        no_progress_penalty=args.no_progress_penalty,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
    )
    result = run_training(config)
    print(result)


if __name__ == "__main__":
    main()
