import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "mini-services" / "paddleocr-service"))

import master_pipeline as mp


def test_corner_floodfill_preserves_thin_1px_left_right_speech_bubbles():
    """A 1px-bordered white speech bubble near the left/right white margin must
    NEVER be flood-filled or clipped horizontally or vertically."""
    img = np.full((800, 720, 3), 255, dtype=np.uint8)
    # Dark panel art in center
    img[180:620, 120:600] = (40, 45, 55)
    # 1px black-bordered white speech bubble sitting near the LEFT edge (x=20..180, y=60..160)
    cv2.rectangle(img, (20, 60), (180, 160), (0, 0, 0), 1)
    cv2.putText(img, "HELLO", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    # 1px black-bordered white speech bubble sitting near the RIGHT edge (x=540..700, y=640..740)
    cv2.rectangle(img, (540, 640), (700, 740), (0, 0, 0), 1)
    cv2.putText(img, "WORLD", (555, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    x0, y0, x1, y1 = mp._content_bbox_corner_floodfill(img)
    assert x0 <= 20, f"Left bubble clipped! x0={x0} > 20"
    assert x1 >= 700, f"Right bubble clipped! x1={x1} < 700"
    assert y0 <= 60, f"Top bubble clipped! y0={y0} > 60"
    assert y1 >= 740, f"Bottom bubble clipped! y1={y1} < 740"


def test_clean_source_text_fixes_real_chap001_sfx_garble_and_word_merges():
    cases = [
        ('ARE CALLED "HUNTERS." BOOM CRASH', 'ARE CALLED "HUNTERS."'),
        ('MOST PERILOUS TEST OF ALL, DOUBLE DUNGEON! A', 'MOST PERILOUS TEST OF ALL, DOUBLE DUNGEON!'),
        ('HUFF HUFF', ''),
        ('AVOID DEATH. BOOMBOOM', 'AVOID DEATH.'),
        ('BEEP BEEP WITH MY LAST BREATH...', 'WITH MY LAST BREATH...'),
        ('JOLT...I WOKE UP IN A HOSPITAL ROOM.', 'I WOKE UP IN A HOSPITAL ROOM.'),
        ('FROM THAT DAY ON, I HADA NEW ABILITY.', 'FROM THAT DAY ON, I HAD A NEW ABILITY.'),
        ('HAAAH!! GNIO LEVEL UP.', 'LEVEL UP.'),
        # Real dialogue with soft SFX words inside sentences must stay untouched
        ('The crash destroyed the dungeon gate.', 'The crash destroyed the dungeon gate.'),
        ('STOP!', 'STOP!'),
    ]
    for raw, expected in cases:
        got = mp._clean_source_text(raw)
        assert got == expected, f"Mismatch for {raw!r}: expected {expected!r}, got {got!r}"
