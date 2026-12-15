"""The faster 2023 scorer gives the same answers: text read several at a time,
tags read from two threads."""
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from web.chargedup import calibrate, scorebox


def clock_crop(text: str) -> np.ndarray:
    im = np.full((60, 150, 3), 255, np.uint8)
    cv2.putText(im, text, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
    return im


@pytest.mark.skipif(not shutil.which("tesseract"), reason="tesseract")
def test_read_many_same_as_one_by_one():
    texts = ["15", "120", "7", "135", "0", "48", "2:15"]
    crops = [clock_crop(t) for t in texts]
    one = [scorebox.read_number(c, True, False) for c in crops]
    many = scorebox.read_many([(scorebox._prep(c, True), False) for c in crops])
    assert many == one
    assert many[1] == "120"


def test_tags_from_two_threads():
    """pupil_apriltags crashed (segfault) when two threads decoded at once."""
    rng = np.random.default_rng(0)
    views = [rng.integers(0, 255, (180, 320, 3), dtype=np.uint8) for _ in range(16)]
    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(calibrate.decode_tags, views))
    assert out == [calibrate.decode_tags(v) for v in views]
