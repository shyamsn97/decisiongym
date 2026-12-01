"""LiquidAI/d1-2B rollout & pure RL (GRPO) on Super Mario Bros via Modal.

Supports two modes:
1. ``--mode rollout``: Run a live Mario rollout with ``LiquidAI/d1-2B`` via
   ``TransformersDecisionPolicy``, save ``gameplay.mp4`` + ``summary.json``.
2. ``--mode rl``: Pure RL (GRPO) on ``LiquidAI/d1-2B`` using PEFT LoRA +
   d1's native ``state_attention``, save merged checkpoint + ``gameplay.mp4``.

Usage
-----
Single Mario rollout:

    modal run examples/modal_mario_rl.py --mode rollout

Pure RL smoke run (2 iterations, group_size=4):

    modal run examples/modal_mario_rl.py --mode rl --iterations 2 --group-size 4

Full RL run (detached):

    modal run --detach examples/modal_mario_rl.py \\
        --mode rl --iterations 50 --group-size 8 --timer 15
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import modal

APP_NAME = "decisiongym-mario-rl"
DEFAULT_MODEL = os.environ.get("DECISION_MODEL", "LiquidAI/d1-2B")
HF_CACHE = "/cache/huggingface"
CHECKPOINTS = "/checkpoints"

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name(
    "decisiongym-huggingface-cache",
    create_if_missing=True,
)
checkpoint_volume = modal.Volume.from_name(
    "decisiongym-mario-rl-checkpoints",
    create_if_missing=True,
)

train_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install(
        "build-essential",
        "ffmpeg",
        "openjdk-17-jdk-headless",
        "git",
    )
    .uv_pip_install(
        "torch>=2.5",
        "torchvision",
        "transformers>=5.19",
        "peft>=0.17",
        "accelerate>=1.0",
        "einops",
        "pillow>=10",
        "numpy>=1.26",
        "gymnasium>=0.29,<2",
        "jpype1>=1.5",
        "mario-gpt==0.1.3",
        "hf-transfer",
    )
    .env(
        {
            "HF_HOME": HF_CACHE,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("decisiongym", "envs", copy=True)
)


def _make_mario_wrapped(*, timer: int, action_repeat: int):
    from decisiongym import ActionHistory, DecisionWrapper
    from envs.mario import MARIO_ACTIONS, MarioEnv, PlayerAction

    base = MarioEnv(timer=timer, action_repeat=action_repeat)
    with_history = ActionHistory(
        base,
        size=4,
        format_action=lambda a: PlayerAction(int(a)).name.lower(),
    )
    return DecisionWrapper(
        with_history,
        instruction=(
            "You are playing Super Mario Bros. Choose Mario's next "
            "controller action from the current game frame. Prefer "
            "safe forward progress to the right while jumping over "
            "enemies, pipes, walls, and gaps."
        ),
        actions=MARIO_ACTIONS,
        image_size=(256, 240),
    )


def _encode_mp4_bytes(frames: Sequence[Any], *, fps: int = 8) -> Optional[bytes]:
    if not frames:
        return None
    import numpy as np

    h, w, _ = frames[0].shape
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "frag_keyframe+empty_moov",
            "-f",
            "mp4",
            "pipe:1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None and proc.stdout is not None
    raw = b"".join(np.ascontiguousarray(f[..., :3], dtype=np.uint8).tobytes() for f in frames)
    out, _ = proc.communicate(raw)
    return out if proc.returncode == 0 else None


@app.function(
    image=train_image,
    gpu=os.environ.get("DECISION_GPU", "L40S"),
    timeout=30 * 60,
    volumes={HF_CACHE: hf_volume},
)
def rollout_mario(
    *,
    model: str = DEFAULT_MODEL,
    episodes: int = 1,
    timer: int = 15,
    action_repeat: int = 8,
    greedy: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    from decisiongym import TransformersDecisionPolicy, rollout_group
    from envs.mario import PlayerAction

    policy = TransformersDecisionPolicy(model)
    eps = rollout_group(
        lambda: _make_mario_wrapped(timer=timer, action_repeat=action_repeat),
        policy,
        group_size=episodes,
        seed=seed,
        greedy=greedy,
        env_name="mario",
        compute_ref_logits=False,
    )
    hf_volume.commit()

    frames = [s.input.frame for s in eps[0].steps if s.input.frame is not None]
    video_bytes = _encode_mp4_bytes(frames, fps=8)

    ep_summaries = []
    for ep in eps:
        counts: Dict[str, int] = {}
        for s in ep.steps:
            name = PlayerAction(int(s.action)).name.lower()
            counts[name] = counts.get(name, 0) + 1
        ep_summaries.append(
            {
                "seed": ep.seed,
                "steps": ep.length,
                "return": round(ep.total_return, 4),
                "action_counts": counts,
            }
        )

    return {
        "model": model,
        "episodes": ep_summaries,
        "mean_return": round(sum(e.total_return for e in eps) / len(eps), 4),
        "video_bytes": video_bytes,
    }


@app.function(
    image=train_image,
    gpu=os.environ.get("DECISION_GPU", "L40S"),
    timeout=6 * 60 * 60,
    volumes={HF_CACHE: hf_volume, CHECKPOINTS: checkpoint_volume},
)
def train_mario_rl(
    *,
    model_name: str = DEFAULT_MODEL,
    algo: str = "grpo",
    iterations: int = 2,
    group_size: int = 4,
    timer: int = 10,
    action_repeat: int = 8,
    lr: float = 2e-5,
    lora_rank: int = 16,
    kl_coef: float = 0.05,
    entropy_coef: float = 0.02,
    update_epochs: int = 2,
    micro_batch_size: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoProcessor

    from decisiongym import DecisionInput, DecisionPolicy, rollout_group
    from decisiongym.train import GRPOTrainer, RLConfig, RLOOTrainer
    from envs.mario import PlayerAction

    # 1. Load LiquidAI/d1-2B cleanly WITHOUT calling model.system_one()
    base_model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)

    # Import d1's own prompt / media / state_attention helpers from its remote code package
    pkg_name = type(base_model).__module__.rsplit(".", 1)[0]
    prompt_mod = importlib.import_module(f"{pkg_name}.prompt")
    media_mod = importlib.import_module(f"{pkg_name}.media")
    attn_mod = importlib.import_module(f"{pkg_name}.attention")
    state_attention = attn_mod.state_attention

    # Attach LoRA to LFM3 attention, short-conv, and MLP layers (freeze vision_tower)
    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj",
            "out_proj",
            "gate_proj",
            "w1",
            "w2",
            "w3",
        ],
        exclude_modules=r".*vision_tower.*",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.print_trainable_parameters()

    class D1LoRAPolicy(DecisionPolicy):
        """Differentiable LiquidAI/d1-2B policy using d1's native prompt + state_attention."""

        def __init__(self) -> None:
            self.model = peft_model
            self.device = next(self.model.parameters()).device

        def _forward_one(self, item: DecisionInput) -> torch.Tensor:
            question = {
                "type": "choice",
                "instructions": item.instruction,
                "criteria": {str(aid): desc for aid, desc in item.actions.items()},
            }
            rendered = prompt_mod.render(
                item.text or "Use the image to choose Mario's next action.",
                {"action": question},
                media_count=1 if item.frame is not None else 0,
            )
            # Extract the prompt string and alias -> token_id mapping from d1's renderer
            if isinstance(rendered, tuple):
                prompt_text = rendered[0]
            elif hasattr(rendered, "text"):
                prompt_text = rendered.text
            else:
                prompt_text = str(rendered)

            aliases = prompt_mod.aliases(len(item.action_ids))
            alias_token_ids = torch.tensor(
                [tokenizer.encode(a, add_special_tokens=False)[-1] for a in aliases],
                device=self.device,
                dtype=torch.long,
            )

            if item.frame is not None:
                img = Image.fromarray(
                    np.ascontiguousarray(item.frame[..., :3], dtype=np.uint8)
                )
                images = media_mod.prepare([img]) if hasattr(media_mod, "prepare") else [img]
                inputs = processor(
                    text=[prompt_text],
                    images=images,
                    return_tensors="pt",
                )
            else:
                inputs = tokenizer([prompt_text], return_tensors="pt")

            inputs = {
                k: v.to(self.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }
            prompt_len = int(inputs["input_ids"].shape[1])
            with state_attention(self.model, [prompt_len]):
                out = self.model(**inputs, use_cache=False)
            last_logits = out.logits[0, -1].float()
            return last_logits.index_select(0, alias_token_ids)

        def logits(self, inputs: Sequence[DecisionInput]) -> torch.Tensor:
            return torch.stack([self._forward_one(item) for item in inputs], dim=0)

        def reference_logits(self, inputs: Sequence[DecisionInput]) -> torch.Tensor:
            with torch.no_grad(), self.model.disable_adapter():
                return self.logits(inputs).detach()

        def parameters(self):
            return [p for p in self.model.parameters() if p.requires_grad]

        def train(self) -> None:
            self.model.train()

        def eval(self) -> None:
            self.model.eval()

    policy = D1LoRAPolicy()

    run_id = (
        f"mario-{algo}-{model_name.split('/')[-1].lower()}-"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    )
    run_dir = Path(CHECKPOINTS) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    config = RLConfig(
        lr=lr,
        kl_coef=kl_coef,
        entropy_coef=entropy_coef,
        update_epochs=update_epochs,
        micro_batch_size=micro_batch_size,
    )
    trainer_cls = GRPOTrainer if algo.lower() == "grpo" else RLOOTrainer
    trainer = trainer_cls(policy, config)

    def _on_step(row: Dict[str, Any]) -> None:
        print(json.dumps(row, sort_keys=True), flush=True)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    history = trainer.fit(
        {"mario": lambda: _make_mario_wrapped(timer=timer, action_repeat=action_repeat)},
        iterations=iterations,
        group_size=group_size,
        seed=seed,
        on_step=_on_step,
    )

    # Evaluate final RL policy and render gameplay.mp4
    policy.eval()
    eval_eps = rollout_group(
        lambda: _make_mario_wrapped(timer=timer, action_repeat=action_repeat),
        policy,
        group_size=1,
        seed=seed + 1000,
        greedy=True,
        env_name="mario",
        compute_ref_logits=False,
    )
    eval_frames = [s.input.frame for s in eval_eps[0].steps if s.input.frame is not None]
    video_bytes = _encode_mp4_bytes(eval_frames, fps=8)
    if video_bytes:
        (run_dir / "gameplay.mp4").write_bytes(video_bytes)

    # Save LoRA adapter + merged checkpoint with d1 remote code files & auto_map preserved
    adapter_dir = run_dir / "adapter"
    merged_dir = run_dir / "merged"
    peft_model.save_pretrained(adapter_dir)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)

    base_snap = Path(snapshot_download(model_name, local_files_only=True))
    for pattern in ("*.py", "LICENSE*", "calibration.json"):
        for src in base_snap.glob(pattern):
            shutil.copy2(src, merged_dir / src.name)
    base_cfg = json.loads((base_snap / "config.json").read_text(encoding="utf-8"))
    if "auto_map" in base_cfg:
        merged_cfg_path = merged_dir / "config.json"
        merged_cfg = json.loads(merged_cfg_path.read_text(encoding="utf-8"))
        merged_cfg["auto_map"] = base_cfg["auto_map"]
        merged_cfg_path.write_text(
            json.dumps(merged_cfg, indent=2) + "\n", encoding="utf-8"
        )

    eval_counts: Dict[str, int] = {}
    for s in eval_eps[0].steps:
        name = PlayerAction(int(s.action)).name.lower()
        eval_counts[name] = eval_counts.get(name, 0) + 1

    summary = {
        "run_id": run_id,
        "model": model_name,
        "algo": algo,
        "iterations": iterations,
        "group_size": group_size,
        "history": history,
        "eval_return": round(eval_eps[0].total_return, 4),
        "eval_steps": eval_eps[0].length,
        "eval_action_counts": eval_counts,
        "merged_dir": str(merged_dir),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    checkpoint_volume.commit()
    hf_volume.commit()
    return {**summary, "video_bytes": video_bytes}


@app.local_entrypoint()
def main(
    mode: str = "rollout",
    model: str = DEFAULT_MODEL,
    algo: str = "grpo",
    iterations: int = 2,
    group_size: int = 4,
    timer: int = 12,
    action_repeat: int = 8,
    lr: float = 2e-5,
    lora_rank: int = 16,
    seed: int = 42,
    output_dir: str = "",
) -> None:
    if mode == "rollout":
        out = Path(output_dir or "runs/mario-d1-2b")
        out.mkdir(parents=True, exist_ok=True)
        res = rollout_mario.remote(
            model=model,
            episodes=1,
            timer=timer,
            action_repeat=action_repeat,
            seed=seed,
        )
        video_bytes = res.pop("video_bytes", None)
        if video_bytes:
            (out / "gameplay.mp4").write_bytes(video_bytes)
        (out / "summary.json").write_text(
            json.dumps(res, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(res, indent=2))
    else:
        out = Path(output_dir or f"runs/mario-{algo}")
        out.mkdir(parents=True, exist_ok=True)
        res = train_mario_rl.remote(
            model_name=model,
            algo=algo,
            iterations=iterations,
            group_size=group_size,
            timer=timer,
            action_repeat=action_repeat,
            lr=lr,
            lora_rank=lora_rank,
            seed=seed,
        )
        video_bytes = res.pop("video_bytes", None)
        if video_bytes:
            (out / "gameplay.mp4").write_bytes(video_bytes)
        (out / "summary.json").write_text(
            json.dumps(res, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(res, indent=2))
