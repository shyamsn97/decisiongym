from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class MultimodalInput:
    """OpenAI-style messages containing images and optional text."""

    messages: Sequence[Mapping[str, Any]]
    mm_processor_kwargs: Optional[Mapping[str, Any]] = None
    media_io_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None

    @classmethod
    def from_image_url(
        cls,
        url: str,
        *,
        text: Optional[str] = None,
        detail: Optional[str] = None,
        mm_processor_kwargs: Optional[Mapping[str, Any]] = None,
        media_io_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> "MultimodalInput":
        image_url: Dict[str, Any] = {"url": url}
        if detail is not None:
            image_url["detail"] = detail
        content = [{"type": "image_url", "image_url": image_url}]
        if text:
            content.append({"type": "text", "text": text})
        return cls(
            messages=({"role": "user", "content": content},),
            mm_processor_kwargs=mm_processor_kwargs,
            media_io_kwargs=media_io_kwargs,
        )

    @classmethod
    def from_image_bytes(
        cls,
        data: bytes,
        *,
        media_type: str = "image/png",
        text: Optional[str] = None,
        detail: Optional[str] = None,
        mm_processor_kwargs: Optional[Mapping[str, Any]] = None,
        media_io_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> "MultimodalInput":
        encoded = base64.b64encode(data).decode("ascii")
        return cls.from_image_url(
            f"data:{media_type};base64,{encoded}",
            text=text,
            detail=detail,
            mm_processor_kwargs=mm_processor_kwargs,
            media_io_kwargs=media_io_kwargs,
        )

    @classmethod
    def from_image_array(
        cls,
        image: np.ndarray,
        *,
        image_format: str = "PNG",
        text: Optional[str] = None,
        detail: Optional[str] = None,
        mm_processor_kwargs: Optional[Mapping[str, Any]] = None,
        media_io_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> "MultimodalInput":
        """Encode a Gym-style uint8 image observation."""

        try:
            from PIL import Image
        except ImportError as error:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "array image observations require the 'vision' extra"
            ) from error
        pixels = np.asarray(image)
        if pixels.dtype != np.uint8 or pixels.ndim not in (2, 3):
            raise ValueError("image observations must be 2D/3D uint8 arrays")
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format=image_format)
        return cls.from_image_bytes(
            buffer.getvalue(),
            media_type="image/" + image_format.lower(),
            text=text,
            detail=detail,
            mm_processor_kwargs=mm_processor_kwargs,
            media_io_kwargs=media_io_kwargs,
        )

    @classmethod
    def from_image_arrays(
        cls,
        images: Sequence[np.ndarray],
        *,
        text: Optional[str] = None,
        detail: Optional[str] = None,
        mm_processor_kwargs: Optional[Mapping[str, Any]] = None,
        media_io_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> "MultimodalInput":
        """Encode a chronological sequence of Gym image observations."""

        content = []
        for image in images:
            encoded = cls.from_image_array(
                image,
                detail=detail,
            )
            content.append(encoded.messages[0]["content"][0])
        if text:
            content.append({"type": "text", "text": text})
        return cls(
            messages=({"role": "user", "content": content},),
            mm_processor_kwargs=mm_processor_kwargs,
            media_io_kwargs=media_io_kwargs,
        )
