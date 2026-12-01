#!/usr/bin/env python3
"""Minimal multi-game RL training entrypoint for decisiongym."""

from __future__ import annotations

import argparse
import json
from functools import partial

from decisiongym import TransformersDecisionPolicy
from decisiongym.train import GRPOTrainer, RLConfig, RLOOTrainer
from envs import make_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a System-1 VLM decision policy")
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--envs", default="snake,maze,sokoban")
    parser.add_argument("--algo", choices=("rloo", "grpo"), default="rloo")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--kl-target", type=float, default=0.05)
    parser.add_argument("--entropy-coef", type=float, default=0.02)
    parser.add_argument("--entropy-target", type=float, default=1.0)
    parser.add_argument("--update-epochs", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--checkpoint-dir", default="checkpoints/decisiongym")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env_names = [name.strip() for name in args.envs.split(",") if name.strip()]
    env_factories = {name: partial(make_env, name) for name in env_names}

    policy = TransformersDecisionPolicy(args.model)
    if args.lora_rank > 0:
        from peft import LoraConfig, get_peft_model

        policy.model = get_peft_model(
            policy.model,
            LoraConfig(
                r=args.lora_rank,
                lora_alpha=args.lora_rank * 2,
                lora_dropout=0.05,
                bias="none",
                target_modules="all-linear",
                exclude_modules=r".*(vision|visual).*",
            ),
        )

    config = RLConfig(
        lr=args.lr,
        kl_coef=args.kl_coef,
        kl_target=args.kl_target,
        entropy_coef=args.entropy_coef,
        entropy_target=args.entropy_target,
        update_epochs=args.update_epochs,
        micro_batch_size=args.micro_batch_size,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every=args.checkpoint_every,
    )
    trainer_cls = RLOOTrainer if args.algo == "rloo" else GRPOTrainer
    trainer = trainer_cls(policy, config)

    trainer.fit(
        env_factories,
        iterations=args.iterations,
        group_size=args.group_size,
        seed=args.seed,
        on_step=lambda metrics: print(json.dumps(metrics, sort_keys=True)),
    )


if __name__ == "__main__":
    main()
