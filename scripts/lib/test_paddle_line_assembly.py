"""Literal PP-OCR line assembly preserves text and requires native evidence."""

from copy import deepcopy
from math import inf

import pytest

from scripts.lib.paddle_line_assembly import assemble_paddle_words


def page(text, fragments, boxes=None):
    if boxes is None:
        boxes = [[4 + 10 * index, 12, 12 + 10 * index, 26] for index in range(len(fragments))]
    return {"native_size": [200, 120], "rec_texts": [text], "text_word": [fragments], "text_word_boxes": [boxes]}


@pytest.mark.parametrize(("text", "fragments", "expected"), [
    ("Ácido úrico", ["Á", "cido", " ", "ú", "rico"], ["Ácido", "úrico"]),
    ("≤0,1 10³/µL", ["≤", "0", ",", "1", " ", "10", "³", "/", "µ", "L"], ["≤0,1", "10³/µL"]),
    ("4 4", ["4", " ", "4"], ["4", "4"]),
    ("44", ["4", "4"], ["44"]),
    ("4,4 %", ["4", ",", "4", " %"], ["4,4", "%"]),
    ("9,69 10*3/uL", ["9", ",", "69", " ", "10", "*", "3", "/", "uL"], ["9,69", "10*3/uL"]),
])
def test_assembly_preserves_exact_recognition_and_only_recognized_spaces(text, fragments, expected):
    raw = page(text, fragments)
    original = deepcopy(raw)
    words, diagnostics = assemble_paddle_words(raw)
    assert [word for word, _ in words] == expected
    assert diagnostics == {"aligned_lines": 1, "fallback_lines": 0, "fallback_reasons": {}}
    assert raw == original


def test_value_and_unit_geometry_are_unions_of_native_fragments():
    raw = page("4,4 %", ["4", ",", "4", " %"], [
        [12, 10, 16, 21], [16, 12, 17, 23], [18, 9, 23, 21], [27, 10, 35, 24],
    ])
    words, _ = assemble_paddle_words(raw)
    assert words == [("4,4", [12, 9, 23, 23]), ("%", [27, 10, 35, 24])]


@pytest.mark.parametrize(("text", "fragments", "reason"), [
    ("4.4", ["4", ",", "4"], "literal_mismatch"),
    ("4 4", ["4 4"], "fragment_spans_multiple_words"),
])
def test_unproved_alignment_retains_original_fragments(text, fragments, reason):
    raw = page(text, fragments)
    words, diagnostics = assemble_paddle_words(raw)
    assert words == list(zip(fragments, raw["text_word_boxes"][0]))
    assert diagnostics == {"aligned_lines": 0, "fallback_lines": 1, "fallback_reasons": {reason: 1}}


def test_two_detected_lines_do_not_merge_and_blank_boxes_do_not_become_words():
    raw = page("4", ["4"])
    raw["rec_texts"] += ["", "4"]
    raw["text_word"] += [[""], ["4"]]
    raw["text_word_boxes"] += [[[0, 0, 0, 0]], [[4, 25, 10, 39]]]
    words, diagnostics = assemble_paddle_words(raw)
    assert words == [("4", [4, 12, 12, 26]), ("4", [4, 25, 10, 39])]
    assert diagnostics == {"aligned_lines": 3, "fallback_lines": 0, "fallback_reasons": {}}


@pytest.mark.parametrize(("mutator", "diagnostic"), [
    (lambda raw: raw.pop("rec_texts"), "line arrays"),
    (lambda raw: raw["text_word"].clear(), "line arrays"),
    (lambda raw: raw["text_word_boxes"][0].pop(), "fragment counts"),
    (lambda raw: raw["text_word"][0].__setitem__(0, None), "literal"),
    (lambda raw: raw["native_size"].__setitem__(0, True), "image size"),
    (lambda raw: raw["text_word_boxes"][0][0].__setitem__(2, 201), "native image bounds"),
    (lambda raw: raw["text_word_boxes"][0][0].__setitem__(2, inf), "finite"),
])
def test_shapes_and_native_nonblank_boxes_must_be_valid(mutator, diagnostic):
    raw = page("4,4", ["4", ",", "4"])
    mutator(raw)
    with pytest.raises(ValueError, match=diagnostic):
        assemble_paddle_words(raw)
