from __future__ import annotations

import base64
import importlib
import io
import json
import math
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import torch
import torch.nn.functional as F

from decisiongym.wrapper import DecisionInput


@dataclass(frozen=True)
class ActionOutput:
    """Batched decision output from a DecisionPolicy."""

    actions: Tuple[int, ...]
    option_indices: Tuple[int, ...]
    log_probs: torch.Tensor
    probs: torch.Tensor
    logits: torch.Tensor


class DecisionPolicy(ABC):
    """Base interface for System-1 decision models producing logits over actions."""

    @abstractmethod
    def logits(self, inputs: Sequence[DecisionInput]) -> torch.Tensor:
        """Return raw decision logits of shape [batch, num_actions]."""

    def reference_logits(self, inputs: Sequence[DecisionInput]) -> torch.Tensor:
        """Return frozen reference logits for KL regularization."""
        with torch.no_grad():
            return self.logits(inputs).detach()

    @torch.no_grad()
    def act(
        self,
        inputs: Sequence[DecisionInput],
        *,
        temperature: float = 1.0,
        greedy: bool = False,
        generators: Optional[Sequence[torch.Generator]] = None,
    ) -> ActionOutput:
        if not inputs:
            raise ValueError("inputs cannot be empty")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        raw_logits = self.logits(inputs).float()
        scaled = raw_logits / temperature
        log_probs_all = F.log_softmax(scaled, dim=-1)
        probs = log_probs_all.exp()

        option_indices: List[int] = []
        actions: List[int] = []
        for row, item in enumerate(inputs):
            if greedy:
                index = int(probs[row].argmax().item())
            else:
                gen = generators[row] if generators is not None else None
                index = int(
                    torch.multinomial(probs[row], num_samples=1, generator=gen).item()
                )
            option_indices.append(index)
            actions.append(item.action_ids[index])

        idx_tensor = torch.tensor(
            option_indices,
            device=raw_logits.device,
            dtype=torch.long,
        )
        selected_log_probs = log_probs_all.gather(1, idx_tensor[:, None]).squeeze(1)
        return ActionOutput(
            actions=tuple(actions),
            option_indices=tuple(option_indices),
            log_probs=selected_log_probs,
            probs=probs,
            logits=raw_logits,
        )

    def parameters(self):
        return ()

    def train(self) -> None:
        pass

    def eval(self) -> None:
        pass


def format_decision_messages(item: DecisionInput) -> List[Dict[str, Any]]:
    """Format a DecisionInput into a compact A/B/C... chat prompt."""

    lines = [item.instruction, ""]
    if item.text:
        lines.extend([item.text, ""])
    lines.append("Choose exactly one option letter:")
    for idx, desc in enumerate(item.action_descriptions):
        label = chr(ord("A") + idx)
        lines.append(f"{label}. {desc}")
    prompt_text = "\n".join(lines)

    if item.frame is not None:
        from PIL import Image

        image = Image.fromarray(np.ascontiguousarray(item.frame, dtype=np.uint8))
        content: Any = [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt_text},
        ]
    else:
        content = prompt_text

    return [{"role": "user", "content": content}]


class TransformersDecisionPolicy(DecisionPolicy):
    """Thin in-process HuggingFace Transformers DecisionPolicy.

    Supports any HF checkpoint:
    - Native System-1 models exposing ``model.system_one(...)`` (e.g. ``LiquidAI/d1-2B``).
    - Generative VLMs/LLMs (e.g. ``Qwen/Qwen3.5-0.8B``) scored via single-pass
      ``A/B/C...`` next-token logits.
    """

    def __init__(
        self,
        model_name: str = "LiquidAI/d1-2B",
        *,
        model: Any = None,
        processor: Any = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        trust_remote_code: bool = True,
    ) -> None:
        self.model_name = model_name
        resolved_device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.device = torch.device(resolved_device)
        self.dtype = dtype or (
            torch.float32 if self.device.type == "cpu" else torch.bfloat16
        )
        self.model = model or self._load_model(model_name, trust_remote_code)
        self.processor = processor
        self._label_cache: Dict[int, torch.Tensor] = {}

        if self.processor is None:
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(
                model_name, trust_remote_code=trust_remote_code
            )
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Detect Liquid d1-style System-1 models (exposes prompt/media/attention modules)
        base = self._base_model()
        self._d1_prompt: Any = None
        self._d1_state_attention: Any = None
        self._d1_image_markup: str = ""
        self._d1_lead: str = ""
        if hasattr(base, "system_one"):
            pkg = type(base).__module__.rsplit(".", 1)[0]
            self._d1_prompt = importlib.import_module(f"{pkg}.prompt")
            media_mod = importlib.import_module(f"{pkg}.media")
            self._d1_state_attention = importlib.import_module(
                f"{pkg}.attention"
            ).state_attention
            self._d1_image_markup = media_mod.template_markup(self.processor, "image")
            self._d1_lead = self._d1_prompt.default_lead(
                base.config.model_type, self.tokenizer
            )

    def _base_model(self) -> Any:
        return (
            self.model.get_base_model()
            if hasattr(self.model, "get_base_model")
            else self.model
        )

    def _load_model(self, model_name: str, trust_remote_code: bool) -> Any:
        from transformers import (
            AutoConfig,
            AutoModel,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
        )

        if trust_remote_code:
            cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
            if "AutoModel" in (getattr(cfg, "auto_map", None) or {}):
                return AutoModel.from_pretrained(
                    model_name, trust_remote_code=True, dtype=self.dtype
                ).to(self.device)

        kwargs = {"dtype": self.dtype, "trust_remote_code": trust_remote_code}
        try:
            return AutoModelForImageTextToText.from_pretrained(model_name, **kwargs).to(
                self.device
            )
        except Exception:
            return AutoModelForCausalLM.from_pretrained(model_name, **kwargs).to(
                self.device
            )

    def _label_token_ids(self, count: int) -> torch.Tensor:
        if count not in self._label_cache:
            ids = [
                self.tokenizer.encode(chr(ord("A") + i), add_special_tokens=False)[0]
                for i in range(count)
            ]
            self._label_cache[count] = torch.tensor(
                ids, device=self.device, dtype=torch.long
            )
        return self._label_cache[count]

    def _d1_forward_one(self, item: DecisionInput) -> torch.Tensor:
        from PIL import Image

        q = self._d1_prompt.Choice(
            item.instruction,
            {str(aid): desc for aid, desc in item.actions.items()},
        )
        prompt_text = self._d1_prompt.render(
            self.tokenizer,
            item.text or "Use the attached image to decide.",
            q,
            bos=self.tokenizer.bos_token or "",
            lead=self._d1_lead,
            media=self._d1_image_markup if item.frame is not None else "",
        )
        alias_ids = torch.tensor(
            [
                tok_id
                for _, tok_id in self._d1_prompt.aliases(
                    self.tokenizer, [str(aid) for aid in item.action_ids]
                )
            ],
            device=self.device,
            dtype=torch.long,
        )

        if item.frame is not None:
            img = Image.fromarray(
                np.ascontiguousarray(item.frame[..., :3], dtype=np.uint8)
            )
            inputs = self.processor(
                text=[prompt_text],
                images=[img],
                return_tensors="pt",
            )
        else:
            inputs = self.tokenizer([prompt_text], return_tensors="pt")

        inputs = {
            k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()
        }
        prompt_lens = torch.tensor(
            [int(inputs["input_ids"].shape[1])],
            device=self.device,
            dtype=torch.long,
        )
        with self._d1_state_attention(self.model, prompt_lens):
            out = self.model(**inputs, use_cache=False)
        return out.logits[0, -1].float().index_select(0, alias_ids)

    def logits(self, inputs: Sequence[DecisionInput]) -> torch.Tensor:
        if self._d1_prompt is not None:
            return torch.stack([self._d1_forward_one(item) for item in inputs], dim=0)
        counts = {len(item.actions) for item in inputs}
        if len(counts) != 1:
            raise ValueError(f"batched logits require uniform action count: {counts}")
        conversations = [format_decision_messages(item) for item in inputs]
        batch = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
        batch = {
            k: v.to(self.device) if hasattr(v, "to") else v for k, v in batch.items()
        }
        output = self.model(**batch, use_cache=False)
        mask = batch["attention_mask"]
        positions = mask.shape[1] - 1 - mask.flip(dims=(1,)).argmax(dim=1)
        idx = torch.arange(len(inputs), device=self.device)
        last_logits = output.logits[idx, positions].float()
        return last_logits.index_select(1, self._label_token_ids(next(iter(counts))))

    def reference_logits(self, inputs: Sequence[DecisionInput]) -> torch.Tensor:
        if hasattr(self.model, "disable_adapter"):
            with torch.no_grad(), self.model.disable_adapter():
                return self.logits(inputs).detach()
        return super().reference_logits(inputs)

    def parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def train(self) -> None:
        self.model.train()

    def eval(self) -> None:
        self.model.eval()


def _encode_png_b64(frame: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(frame[..., :3], dtype=np.uint8)).save(
        buf, format="PNG"
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


class RemoteDecisionPolicy(DecisionPolicy):
    """HTTP DecisionPolicy calling any ``POST /v1/systemone`` endpoint.

    Swappable across SGLang (>=0.5.21), vLLM, llama.cpp, mistral.rs,
    Liquid AI API, TypeSafe / Jev, or any user-deployed ``/v1/systemone`` server.
    """

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "default",
        api_key: Optional[str] = None,
        timeout: float = 120.0,
        max_workers: int = 8,
        image_mode: Literal["auto", "images", "assets"] = "auto",
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_workers = max_workers
        if image_mode == "auto":
            self.image_mode: Literal["images", "assets"] = (
                "assets"
                if ("typesafe.ai" in self.base_url or "openrouter.ai" in self.base_url)
                else "images"
            )
        else:
            self.image_mode = image_mode
        self.extra_headers = dict(extra_headers or {})
        self.extra_body = dict(extra_body or {})

    def _endpoint(self) -> str:
        if self.base_url.endswith("/v1/systemone"):
            return self.base_url
        return f"{self.base_url}/v1/systemone"

    def _build_payload(
        self, item: DecisionInput
    ) -> Tuple[Dict[str, Any], Dict[str, str]]:
        criteria = {str(aid): desc for aid, desc in item.actions.items()}
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict[str, Any] = {
            "model": self.model,
            "questions": {
                "action": {
                    "type": "choice",
                    "instructions": item.instruction,
                    "criteria": criteria,
                }
            },
            **self.extra_body,
        }

        if item.frame is not None:
            b64 = _encode_png_b64(item.frame)
            if self.image_mode == "assets":
                headers.setdefault("TypeSafe-Danger-Zone-Images", "true")
                payload["assets"] = {
                    "frame": {
                        "type": "image",
                        "format": "png",
                        "data_base64": b64,
                    }
                }
                payload["state"] = (
                    {"frame": "frame", "context": item.text}
                    if item.text
                    else {"frame": "frame"}
                )
            else:
                payload["images"] = [f"data:image/png;base64,{b64}"]
                payload["state"] = item.text or "Use the attached image to decide."
        else:
            payload["state"] = item.text or "Choose the best action."

        return payload, headers

    def _query_one(self, item: DecisionInput) -> List[float]:
        payload, headers = self._build_payload(item)
        req = Request(
            self._endpoint(),
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"SystemOne HTTP {exc.code} at {self._endpoint()}: {detail}"
            ) from exc

        answer = (body.get("answers") or {}).get("action")
        if not isinstance(answer, Mapping):
            raise RuntimeError(f"SystemOne response missing answers.action: {body}")
        probs_map = answer.get("probabilities") or {}
        return [
            math.log(max(float(probs_map.get(str(aid), 0.0)), 1e-8))
            for aid in item.action_ids
        ]

    def logits(self, inputs: Sequence[DecisionInput]) -> torch.Tensor:
        if len(inputs) == 1:
            rows = [self._query_one(inputs[0])]
        else:
            workers = min(self.max_workers, len(inputs))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(self._query_one, inputs))
        return torch.tensor(rows, dtype=torch.float32)


__all__ = [
    "ActionOutput",
    "DecisionPolicy",
    "RemoteDecisionPolicy",
    "TransformersDecisionPolicy",
    "format_decision_messages",
]
