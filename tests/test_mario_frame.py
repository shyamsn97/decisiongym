import io

import numpy as np
import pytest

from decisionworld.mario.frame import centered_ascii_frame, decode_png_frame


def test_frame_is_full_height_and_centered_on_mario():
    rows = [
        "-----",
        "--g--",
        "XXXXX",
    ]

    frame = centered_ascii_frame(rows, 2, width=5)

    assert frame == (
        "-----",
        "--g--",
        "XXXXX",
    )


def test_frame_pads_past_the_level_edges():
    rows = ["MX"]

    assert centered_ascii_frame(rows, 0, width=7) == ("---MX--",)


def test_frame_rejects_an_even_width():
    with pytest.raises(ValueError, match="odd"):
        centered_ascii_frame(["X"], 0, width=4)


def test_decode_png_frame_returns_rgb_observation():
    Image = pytest.importorskip("PIL.Image")
    encoded = io.BytesIO()
    Image.new("RGBA", (5, 4), (10, 20, 30, 128)).save(
        encoded,
        format="PNG",
    )

    frame = decode_png_frame(encoded.getvalue())

    assert frame.shape == (4, 5, 3)
    assert frame.dtype == np.uint8
    assert frame[0, 0].tolist() == [10, 20, 30]
