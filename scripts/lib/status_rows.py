"""Propose the printed status-only rows that the numeric row projection drops.

`ocr_rows.predict_page` pairs a test name with a number, so a row whose result is a printed absence such as
"No realizado" or "Not performed" yields no candidate. This module reads the same OCR words and adds one candidate for
each such row. The candidate's value is the text as read, so an OCR misread stays visible to the scorer. Its `status`
is the code of the matched lexicon entry. `ocr_rows.py` is frozen and only read here.

Rules (Day 17 design, decision 3):

- **Cells.** A line is split into cells at gaps of at least one text height, the frozen projection's column gap. A
  result cell ends before an adjoining unit. The first cell is the test name and must contain letters.
- **Result column.** Under a recognized result heading, the column spans from that heading to the next word on the
  heading line, so a previous-result column lies outside it. When numbers are printed as the first cell after a test
  name, their column must be overlapped too. Without either, nothing is proposed.
- **Status cell.** It is the first cell after the test name that lies in the result column.
- **Scope.** Only lines where the numeric projection made no proposal, accepted or review.
- **Matching.** The case-folded, accent-stripped and whitespace-folded text must be within an edit distance of 2 of a
  whole lexicon literal. A tie between different codes is not proposed.
- **Wrapping.** When a status cell holds two letters or more but does not match on its own, the first result-column
  cell of the next line is joined to it with one space. That line may also hold a wrapped test name, but no numeric proposal, and
  its cell must not match a literal on its own: then it is that row's status.
"""

from collections.abc import Mapping
import math
from statistics import median
import unicodedata

from .ocr_rows import (
    NAME_HEADINGS, OTHER_HEADINGS, RESULT_HEADINGS, UNIT, UNIT_HEADINGS, Word, _candidate, _same_line, _words,
)


STATUS_REVISION = "status-rows-v1"
MAX_DISTANCE = 2
# A wrapped continuation is the next text line: its centre lies within this many text heights below the status line.
_WRAP_LINES = 2.5


def fold(text):
    """Case-fold, strip accents and fold whitespace to single spaces."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).split())


def read_lexicon(value):
    """Validate `[{"literal": str, "code": str}, ...]` and return sorted `(folded literal, code)` pairs."""
    if not isinstance(value, list) or not value:
        raise ValueError("status_lexicon must be a nonempty list of literal and code entries")
    codes = {}
    for entry in value:
        if not isinstance(entry, dict) or entry.keys() != {"literal", "code"}:
            raise ValueError("Each status_lexicon entry must contain exactly a literal and a code")
        literal, code = entry["literal"], entry["code"]
        if not isinstance(literal, str) or not isinstance(code, str) or not fold(literal) or not code.strip():
            raise ValueError("A status_lexicon literal and code must be nonempty strings")
        if codes.setdefault(fold(literal), code) != code:
            raise ValueError(f"status_lexicon assigns two codes to the literal {literal!r}")
    return tuple(sorted(codes.items()))


def _distance(a, b, limit):
    """Levenshtein distance, or `limit + 1` once it is certainly larger than `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (left != right)))
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def _match(text, entries):
    key = fold(text)
    scored = [(distance, code) for literal, code in entries
              if (distance := _distance(key, literal, MAX_DISTANCE)) <= MAX_DISTANCE]
    if not scored:
        return None
    best = min(distance for distance, _ in scored)
    codes = {code for distance, code in scored if distance == best}
    return codes.pop() if len(codes) == 1 else None


def _line(words, seed):
    return sorted((word for word in words if _same_line(word, seed)), key=lambda word: (word.left, word.right, word.text))


def _cells(line, scale):
    cells = []
    for word in line:
        if cells and word.left - cells[-1][-1].right < scale:
            cells[-1].append(word)
        else:
            cells.append([word])
    return cells


def _value_words(cell):
    """A result cell ends before an adjoining unit, as in the frozen projection's reading."""
    end = next((index for index, word in enumerate(cell) if index and UNIT.fullmatch(word.text)), len(cell))
    return cell[:end]


def _overlaps(cell, span):
    left, right = span
    return cell[0].left < right and max(word.right for word in cell) > left


def _line_marks(words, proposals, scale):
    """The OCR words that the numeric proposals' test and value points name."""
    marks = []
    for entry in proposals:
        if not isinstance(entry, Mapping):
            raise ValueError("Numeric proposals must be predict_page entries")
        for field in ("test_point", "value_point"):
            point = entry.get(field)
            if (not isinstance(point, list) or len(point) != 2
                    or not all(type(n) in (int, float) and math.isfinite(n) for n in point)):
                raise ValueError("Numeric proposals need finite test and value points")
            found = [word for word in words if [word.x, word.y] == point]
            # A point that names no word still marks its line, at an ordinary text height.
            marks.extend(found or [Word("", point[0], point[0], point[0], point[1], scale, "")])
    return marks


def _headings(words, scale):
    """Recognized result headings, accepted as the frozen projection accepts them, each with its column span."""
    found = []
    for result in words:
        if result.key not in RESULT_HEADINGS:
            continue
        line = [word for word in words if _same_line(result, word) and word != result]
        names = [word for word in line if word.x < result.x and word.key in NAME_HEADINGS]
        others = [word for word in line if word.x > result.x and word.key in UNIT_HEADINGS | OTHER_HEADINGS]
        if not (names or others):
            continue
        following = min((word for word in line if word.x > result.x), key=lambda word: word.left, default=None)
        found.append((result, (result.left - scale, following.left if following else math.inf)))
    return found


def _numeric_column(words, scale):
    """The largest cluster (the leftmost on a tie) of numbers printed as the first cell after a test name, or None."""
    spans = []
    for word in words:
        if not _candidate(word):
            continue
        cells = _cells(_line(words, word), scale)
        if len(cells) > 1 and cells[1][0] == word and any(other.key for other in cells[0]):
            spans.append((word.left, word.right))
    clusters = []
    for left, right in sorted(spans):
        if clusters and left <= clusters[-1][1] + scale:
            clusters[-1] = [clusters[-1][0], max(clusters[-1][1], right), clusters[-1][2] + 1]
        else:
            clusters.append([left, right, 1])
    if not clusters:
        return None
    left, right, _ = max(clusters, key=lambda cluster: cluster[2])
    return left, right


def _heading_spans(word, headings):
    """Spans of the nearest heading line above a word: None on a page without headings, [] above every heading."""
    if not headings:
        return None
    above = [(head, span) for head, span in headings if head.y < word.y and not _same_line(head, word)]
    if not above:
        return []
    nearest = max(above, key=lambda item: item[0].y)[0]
    return [span for head, span in above if _same_line(head, nearest)]


def _in_column(cell, spans, numeric):
    if spans is None and numeric is None:
        return False
    if spans is not None and not any(_overlaps(cell, span) for span in spans):
        return False
    return numeric is None or _overlaps(cell, numeric)


def _result_cell(cells, spans, numeric):
    """The first cell after the test name that lies in the result column, as (index, value words)."""
    for index, cell in enumerate(cells[1:], 1):
        value = _value_words(cell)
        if _in_column(value, spans, numeric):
            return index, value
    return None, None


def _covered(word, marks):
    return any(_same_line(word, mark) for mark in marks)


def _continuation(words, status, spans, numeric, marks, scale):
    """The wrapped remainder of a status cell: the next line's first result-column cell, or None."""
    first = status[0]
    below = [word for word in words
             if 0 < word.y - first.y <= _WRAP_LINES * scale and not any(_same_line(word, w) for w in status)
             and _in_column([word], spans, numeric)]
    if not below:
        return None
    nearest = min(below, key=lambda word: (word.y, word.left))
    cell = next((value for cell in _cells(_line(words, nearest), scale)
                 if _in_column(value := _value_words(cell), spans, numeric)), None)
    return None if cell is None or _covered(cell[0], marks) else cell


def status_candidates(words, numeric_proposals, lexicon, *, width, height):
    """Return candidates for printed status-only rows the numeric projection did not propose.

    `words` are the OCR `(text, [left, top, right, bottom])` boxes given to `predict_page`, and `numeric_proposals`
    are its accepted and review entries. Each candidate has `fields`, `anchors` and a `status` code. Its anchors are
    word centres in page pixels: the first test-name word, the first status word and, if one is read, the unit.
    """
    entries = read_lexicon(lexicon)
    if not all(type(n) in (int, float) and math.isfinite(n) and n > 0 for n in (width, height)):
        raise ValueError("page dimensions must be finite and positive")
    words = _words(words)
    if not words:
        return []
    scale = median(word.h for word in words)
    marks = _line_marks(words, numeric_proposals, scale)
    headings, numeric = _headings(words, scale), _numeric_column(words, scale)
    candidates, used = [], set()
    for seed in words:
        spans = _heading_spans(seed, headings)
        line = _line(words, seed)
        cells = _cells(line, scale)
        index, status = _result_cell(cells, spans, numeric)
        if index is None or status[0] != seed:
            continue
        label = cells[0]
        if not any(word.key for word in label) or _covered(seed, marks) or _covered(label[0], marks):
            continue
        text = " ".join(word.text for word in status)
        code = _match(text, entries)
        consumed = list(status)
        if code is None:
            # Only a word fragment of two letters or more can wrap (a speck cannot), and a next-line cell that
            # matches on its own is its own row's status.
            if sum(len(word.key) for word in status) < 2:
                continue
            rest = _continuation(words, status, spans, numeric, marks, scale)
            if rest is None or _match(" ".join(word.text for word in rest), entries) is not None:
                continue
            text = f"{text} {' '.join(word.text for word in rest)}"
            code = _match(text, entries)
            consumed.extend(rest)
        # Each OCR word belongs to one status at most: the first row, in reading order, that completes a literal.
        if code is None or any(word in used for word in consumed):
            continue
        used.update(consumed)
        fields = {"test_name": " ".join(word.text for word in label), "value": text}
        anchors = {"test_name": [label[0].x, label[0].y], "value": [seed.x, seed.y]}
        end = max(word.right for word in status)
        units = {word for word in line if word.left >= end and UNIT.fullmatch(word.text)}
        if len(units) == 1:
            unit = units.pop()
            fields["unit"], anchors["unit"] = unit.text, [unit.x, unit.y]
        candidates.append({"fields": fields, "anchors": anchors, "status": code})
    return candidates
