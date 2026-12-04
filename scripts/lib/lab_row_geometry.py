"""Locate prediction anchors in registered, clipped cells in the image frame."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import isfinite


def _coordinate(value):
    if type(value) is int:
        return value
    if type(value) is float and isfinite(value):
        numerator, denominator = value.as_integer_ratio()
        return numerator if denominator == 1 else Fraction(numerator, denominator)
    raise ValueError("Image coordinates must be finite numbers")


def _point(raw):
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        raise ValueError("An image point must contain two coordinates")
    return _coordinate(raw[0]), _coordinate(raw[1])


def _edge(first, second):
    x, y = first
    a, b = y - second[1], second[0] - x
    return a, b, a * x + b * y


def _contains(bounds, point):
    left, top, right, bottom = bounds
    x, y = point
    return left <= x <= right and top <= y <= bottom


@dataclass(frozen=True, slots=True)
class _Cell:
    row_index: int | None
    role: str
    vertices: tuple
    bounds: tuple
    edges: tuple


def _cell(item, frame):
    if not isinstance(item, (tuple, list)) or len(item) != 3:
        raise ValueError("Expected a cell row index, role and polygon")
    row_index, role, polygon = item
    if row_index is not None and (type(row_index) is not int or row_index < 0):
        raise ValueError("Expected a nonnegative cell row index or None")
    if not isinstance(role, str) or not role.strip():
        raise ValueError("Expected a nonempty cell role")
    if not isinstance(polygon, (tuple, list)) or len(polygon) < 3:
        raise ValueError("A cell polygon needs at least three vertices")
    vertices = tuple(map(_point, polygon))
    if len(set(vertices)) != len(vertices) or any(not _contains(frame, p) for p in vertices):
        raise ValueError("Cell polygon vertices must be distinct and inside the image frame")

    pairs = pairwise((*vertices, vertices[0]))
    signed_twice_area = sum(x0 * y1 - y0 * x1 for (x0, y0), (x1, y1) in pairs)
    if not signed_twice_area:
        raise ValueError("A cell polygon must have positive area")
    if signed_twice_area < 0:
        vertices = vertices[::-1]
    edges = tuple(_edge(first, second) for first, second in pairwise((*vertices, vertices[0])))
    if any(a * x + b * y < limit for a, b, limit in edges for x, y in vertices):
        raise ValueError("A cell polygon must be convex with vertices in boundary order")
    xs, ys = zip(*vertices)
    return _Cell(row_index, role, vertices, (min(xs), min(ys), max(xs), max(ys)), edges)


def _interiors_overlap(first, second):
    # Convex polygons are separated by an edge normal if their interiors are
    # disjoint. Equal projection endpoints allow touching borders or vertices.
    for a, b, _ in (*first.edges, *second.edges):
        first_projection = [a * x + b * y for x, y in first.vertices]
        second_projection = [a * x + b * y for x, y in second.vertices]
        if max(first_projection) <= min(second_projection) or max(second_projection) <= min(first_projection):
            return False
    return True


@dataclass(frozen=True, slots=True)
class _PageGeometry:
    width: int
    height: int
    cells: tuple[_Cell, ...]

    def locate(self, point):
        """Return the strict-interior cell, with a separate boundary outcome."""
        x, y = _point(point)
        if not (0 <= x < self.width and 0 <= y < self.height):
            return None, None, "outside_page"
        boundary = False
        for cell in self.cells:
            if not _contains(cell.bounds, (x, y)):
                continue
            offsets = [a * x + b * y - limit for a, b, limit in cell.edges]
            nearest = min(offsets)
            if nearest > 0:
                return cell.row_index, cell.role, "inside"
            if nearest == 0:
                boundary = True
        return None, None, "boundary" if boundary else "outside_cell"


def build_geometry(image_size, cells):
    """Prepare one page with convex cells in continuous top-left pixel coordinates."""
    if (not isinstance(image_size, (tuple, list)) or len(image_size) != 2
            or any(type(size) is not int or size < 1 for size in image_size)):
        raise ValueError("Image size must contain positive integer width and height")
    width, height = image_size
    try:
        input_cells = iter(cells)
    except TypeError as exc:
        raise ValueError("Expected an iterable of image cells") from exc

    # Keep the supplied binary-float coordinates exact. Near-zero rounded
    # determinants can misclassify boundary points. See Shewchuk's analysis
    # at https://www.cs.cmu.edu/~quake/robust.html.
    frame = (0, 0, width, height)
    prepared = sorted((_cell(item, frame) for item in input_cells), key=lambda cell: cell.bounds[0])
    for index, first in enumerate(prepared):
        _, top, right, bottom = first.bounds
        for other_index in range(index + 1, len(prepared)):
            second = prepared[other_index]
            left, other_top, _, other_bottom = second.bounds
            if left >= right:
                break
            if max(top, other_top) < min(bottom, other_bottom) and _interiors_overlap(first, second):
                raise ValueError("Cell polygons have overlapping interiors")
    return _PageGeometry(width, height, tuple(prepared))
