"""Derive literal word boxes from paired Paddle recognition lines and fragments."""

from collections import Counter
from collections.abc import Mapping
from math import isfinite
import re


ASSEMBLY_REVISION = "paddle-line-literal-v1"
_WORD = re.compile(r"\S+")


def _check_box(box, width, height):
    if (not isinstance(box, list) or len(box) != 4 or any(
            type(value) not in (int, float) or (type(value) is float and not isfinite(value)) for value in box
    )):
        raise ValueError("Expected four finite Paddle fragment coordinates")
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Paddle fragment lies outside native image bounds or has no area")


def _assemble_line(line, fragments, boxes):
    if "".join(fragments) != line:
        return [], "literal_mismatch"
    tokens = list(_WORD.finditer(line))
    contributing_boxes = [[] for _ in tokens]
    offset = 0
    for fragment, box in zip(fragments, boxes, strict=True):
        end = offset + len(fragment)
        if fragment.strip():
            hits = [index for index, match in enumerate(tokens) if offset < match.end() and match.start() < end]
            if len(hits) != 1:
                return [], "fragment_spans_multiple_words"
            contributing_boxes[hits[0]].append(box)
        offset = end

    words = []
    for token, sources in zip(tokens, contributing_boxes, strict=True):
        left, top, right, bottom = zip(*sources, strict=True)
        words.append((token[0], [min(left), min(top), max(right), max(bottom)]))
    return words, None


def assemble_paddle_words(raw: Mapping) -> tuple[list, dict]:
    """Return words and alignment counts from the native raw JSON mapping.

    Reconcile Unicode codepoints within one recognizer line. Recognized
    whitespace delimits words. Geometry is the covering native rectangle of
    contributing fragments. A line without exact alignment or with a fragment
    covering multiple words retains its original nonblank fragments.
    """
    if not isinstance(raw, Mapping):
        raise ValueError("Expected native Paddle result mapping")
    size = raw.get("native_size")
    if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or n < 1 for n in size):
        raise ValueError("Expected positive native Paddle image size")
    lines, word_lines, box_lines = (raw.get(key) for key in ("rec_texts", "text_word", "text_word_boxes"))
    if (not all(isinstance(value, list) for value in (lines, word_lines, box_lines))
            or len(lines) != len(word_lines) or len(lines) != len(box_lines)):
        raise ValueError("Paddle recognition line arrays do not align")

    words = []
    fallback_reasons = Counter()
    for line, fragments, boxes in zip(lines, word_lines, box_lines, strict=True):
        if not isinstance(fragments, list) or not isinstance(boxes, list) or len(fragments) != len(boxes):
            raise ValueError("Paddle recognition line fragment counts do not align")
        if not isinstance(line, str) or any(not isinstance(part, str) for part in fragments):
            raise ValueError("Expected literal Paddle line and fragment text")
        literal_fragments = [(part, box) for part, box in zip(fragments, boxes, strict=True) if part.strip()]
        for _, box in literal_fragments:
            _check_box(box, *size)
        assembled, fallback = _assemble_line(line, fragments, boxes)
        if fallback:
            fallback_reasons[fallback] += 1
            words.extend((part, list(box)) for part, box in literal_fragments)
        else:
            words.extend(assembled)
    fallback_total = sum(fallback_reasons.values())
    return words, {"aligned_lines": len(lines) - fallback_total, "fallback_lines": fallback_total,
                   "fallback_reasons": dict(sorted(fallback_reasons.items()))}
