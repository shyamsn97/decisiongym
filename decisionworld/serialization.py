from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any, Mapping

import numpy as np


def to_json_tree(value: Any) -> Any:
    """Convert common environment values into a JSON-compatible value tree."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return to_json_tree(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return to_json_tree(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): to_json_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_tree(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"value is not JSON serializable: {type(value).__name__}")
