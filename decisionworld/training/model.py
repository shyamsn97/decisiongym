from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as error:  # pragma: no cover - optional training dependency
    raise RuntimeError("training models require PyTorch") from error

from decisionworld.training.examples import DecisionOutput


class DecisionProjection(nn.Module):
    """Matched tied-token or learned decision projection."""

    def __init__(
        self,
        hidden_size: int,
        *,
        output: DecisionOutput,
        max_options: int = 255,
        label_token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.output = output
        self.max_options = max_options
        if output is DecisionOutput.CLASSIFICATION_HEAD:
            self.head: Optional[nn.Linear] = nn.Linear(hidden_size, max_options)
            self.register_buffer("label_token_ids", None)
        else:
            if label_token_ids is None or len(label_token_ids) < max_options:
                raise ValueError("tied-token readout requires all label token IDs")
            self.head = None
            self.register_buffer(
                "label_token_ids",
                torch.tensor(
                    tuple(label_token_ids[:max_options]),
                    dtype=torch.long,
                ),
            )

    def forward(
        self,
        slot_hidden: torch.Tensor,
        option_counts: torch.Tensor,
        *,
        lm_head_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.head is not None:
            logits = self.head(slot_hidden).float()
        else:
            if lm_head_weight is None:
                raise ValueError("tied-token readout requires lm_head_weight")
            weights = lm_head_weight[self.label_token_ids]
            logits = F.linear(slot_hidden, weights).float()
        columns = torch.arange(
            self.max_options,
            device=logits.device,
        )[None, :]
        return logits.masked_fill(
            columns >= option_counts[:, None],
            float("-inf"),
        )


def decision_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy supporting hard or soft target distributions."""

    if targets.ndim == 1:
        return F.cross_entropy(logits, targets)
    if targets.shape != logits.shape:
        raise ValueError("soft targets must match the logits shape")
    log_probabilities = F.log_softmax(logits, dim=-1)
    safe_targets = torch.nan_to_num(targets.float())
    terms = torch.where(
        safe_targets > 0,
        safe_targets * log_probabilities,
        torch.zeros_like(log_probabilities),
    )
    return -terms.sum(dim=-1).mean()


def gather_answer_hidden(
    hidden: torch.Tensor,
    answer_batch: torch.Tensor,
    answer_token_indices: torch.Tensor,
) -> torch.Tensor:
    if hidden.ndim != 3:
        raise ValueError("hidden states must have shape [batch, tokens, width]")
    return hidden[answer_batch, answer_token_indices]


def load_sequence_classifier(
    model_name_or_path: str,
    *,
    num_labels: int,
    **kwargs: Any,
) -> Any:
    """Load a standard HF decision-head model that SGLang can serve."""

    if num_labels < 2:
        raise ValueError("a decision head requires at least two labels")
    try:
        from transformers import AutoModelForSequenceClassification
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "sequence-classifier export requires transformers"
        ) from error
    kwargs.setdefault("ignore_mismatched_sizes", True)
    return AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
        **kwargs,
    )


def export_sequence_classifier(
    model: Any,
    output_directory: Union[str, Path],
    *,
    labels: Sequence[str],
    tokenizer: Optional[Any] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save a trained head as an SGLang-compatible HF checkpoint."""

    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError("labels must contain at least two distinct values")
    config = getattr(model, "config", None)
    if config is None or not hasattr(model, "save_pretrained"):
        raise ValueError("model must be a Hugging Face pretrained model")
    score = getattr(model, "score", None)
    out_features = getattr(score, "out_features", len(labels))
    if int(out_features) != len(labels):
        raise ValueError(
            f"classification head has {out_features} outputs, expected {len(labels)}"
        )
    config.num_labels = len(labels)
    config.id2label = {index: str(label) for index, label in enumerate(labels)}
    config.label2id = {str(label): index for index, label in enumerate(labels)}
    config.decisionworld_decision_head = {
        "format": "sequence_classification_v1",
        **dict(metadata or {}),
    }
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination)
    if tokenizer is not None:
        tokenizer.save_pretrained(destination)
    return destination
