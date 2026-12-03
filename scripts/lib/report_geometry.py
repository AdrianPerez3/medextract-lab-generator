"""Project PDF cell polygons through ordered registered raster transforms."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import isfinite


def _number(value, label):
    try:
        if type(value) in (int, float) and isfinite(value):
            return Fraction(value)
    except OverflowError:
        pass
    raise ValueError(f"{label} must contain finite numbers")


def _point(values, label):
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError(f"{label} must contain two coordinates")
    return tuple(_number(value, label) for value in values)


def _size(values, *, pixels=False):
    point = _point(values, "Canvas size")
    if min(point) <= 0 or (pixels and any(type(value) is not int for value in values)):
        raise ValueError("Canvas dimensions must be positive, with integer dimensions for rasters")
    return point


def _inside(point, size):
    x, y = point
    return 0 <= x <= size[0] and 0 <= y <= size[1]


def _project(matrix, point):
    x, y = point
    nx, ny, w = (a * x + b * y + c for a, b, c in matrix)
    return (nx / w, ny / w) if w else None


def _inverse_matrix(matrix):
    (a, b, c), (d, e, f), (g, h, i) = matrix
    adjugate = ((e * i - f * h, c * h - b * i, b * f - c * e),
                (f * g - d * i, a * i - c * g, c * d - a * f),
                (d * h - e * g, b * g - a * h, a * e - b * d))
    if not a * adjugate[0][0] + b * adjugate[1][0] + c * adjugate[2][0]:
        raise ValueError("Projection matrix is singular")
    # A nonzero global scale has no effect after homogeneous division.
    return adjugate


def _area(polygon):
    return sum(x * next_y - y * next_x for (x, y), (next_x, next_y) in pairwise((*polygon, polygon[0])))


def _source_polygon(vertices, size):
    polygon = tuple(_point(point, "Polygon vertex") for point in vertices)
    if len(polygon) < 3 or len(set(polygon)) != len(polygon) or not all(_inside(p, size) for p in polygon):
        raise ValueError("Source polygon needs distinct vertices inside the PDF frame")
    area = _area(polygon)
    if not area:
        raise ValueError("Source polygon needs positive area")
    direction = 1 if area > 0 else -1
    for (ax, ay), (bx, by) in pairwise((*polygon, polygon[0])):
        if any(direction * ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) < 0 for x, y in polygon):
            raise ValueError("Source polygon must be convex with vertices in boundary order")
    return polygon


def _clip_boundary(polygon, axis, limit, lower):
    def keep(point):
        return point[axis] >= limit if lower else point[axis] <= limit

    clipped = []
    previous = polygon[-1]
    previous_inside = keep(previous)
    for current in polygon:
        inside = keep(current)
        if inside != previous_inside:
            t = (limit - previous[axis]) / (current[axis] - previous[axis])
            clipped.append(tuple(a + t * (b - a) for a, b in zip(previous, current)))
        if inside:
            clipped.append(current)
        previous, previous_inside = current, inside
    return tuple(dict.fromkeys(clipped))


def _clip_canvas(polygon, size):
    width, height = size
    for axis, limit, lower in ((0, 0, True), (0, width, False), (1, 0, True), (1, height, False)):
        polygon = _clip_boundary(polygon, axis, limit, lower)
        if len(polygon) < 3:
            return ()
    return polygon if _area(polygon) else ()


@dataclass(frozen=True, slots=True)
class _Stage:
    incoming_size: tuple
    canvas_size: tuple
    matrix: tuple
    inverse: tuple


@dataclass(frozen=True, slots=True)
class ProjectedPolygon:
    """Image polygon, one-based clipping stages and any reason it is empty."""

    polygon: tuple[tuple[float, float], ...]
    clipped_stages: tuple[int, ...]
    empty_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ReportProjection:
    _pdf_size: tuple
    _clean_size: tuple
    _scale: tuple
    _stages: tuple[_Stage, ...]

    def forward(self, point):
        """Map a PDF landmark to final image pixels or return None if clipped."""
        source = _point(point, "PDF landmark")
        if not _inside(source, self._pdf_size):
            return None
        mapped = tuple(value * scale for value, scale in zip(source, self._scale))
        for stage in self._stages:
            mapped = _project(stage.matrix, mapped)
            if mapped is None or not _inside(mapped, stage.canvas_size):
                return None
        return tuple(map(float, mapped))

    def inverse(self, point):
        """Map a surviving image landmark back to PDF points."""
        mapped = _point(point, "Image landmark")
        canvas = self._stages[-1].canvas_size if self._stages else self._clean_size
        if not _inside(mapped, canvas):
            return None
        for stage in reversed(self._stages):
            mapped = _project(stage.inverse, mapped)
            if mapped is None or not _inside(mapped, stage.incoming_size):
                return None
        return tuple(float(value / scale) for value, scale in zip(mapped, self._scale))

    def project_polygon(self, vertices):
        """Project and clip a convex PDF cell without replacing it by a rectangle."""
        if not isinstance(vertices, (tuple, list)):
            raise ValueError("Source polygon must be an array of vertices")
        if not vertices:
            return ProjectedPolygon((), (), "empty_source")
        sx, sy = self._scale
        polygon = tuple((sx * x, sy * y) for x, y in _source_polygon(vertices, self._pdf_size))
        clipped = []
        for index, stage in enumerate(self._stages, 1):
            polygon = tuple(_project(stage.matrix, point) for point in polygon)
            if not all(_inside(point, stage.canvas_size) for point in polygon):
                clipped.append(index)
                polygon = _clip_canvas(polygon, stage.canvas_size)
                if not polygon:
                    return ProjectedPolygon((), tuple(clipped), "outside_canvas")
        return ProjectedPolygon(tuple(tuple(map(float, point)) for point in polygon), tuple(clipped))


def build_projection(pdf_size, clean_size, stages=()):
    """Build a projection using measured raster dimensions and forward matrices.

    The source PDF uses top-left points. Image coordinates use continuous
    pixel edges, with the top-left pixel center at (0.5, 0.5). Each stage gives
    its row-major matrix and output pixel size. OpenCV center-indexed matrices
    require conjugation by the half-pixel translation before use here.
    """
    pdf_size = _size(pdf_size)
    clean_size = _size(clean_size, pixels=True)
    scale = tuple(pixels / points for pixels, points in zip(clean_size, pdf_size))
    incoming = clean_size
    prepared = []
    try:
        ordered = iter(stages)
    except TypeError as exc:
        raise ValueError("Projection stages must be iterable") from exc
    for stage in ordered:
        if not isinstance(stage, (tuple, list)) or len(stage) != 2:
            raise ValueError("Each projection stage needs a matrix and canvas size")
        matrix, canvas = stage
        canvas = _size(canvas, pixels=True)
        if (not isinstance(matrix, (tuple, list)) or len(matrix) != 3
                or any(not isinstance(row, (tuple, list)) or len(row) != 3 for row in matrix)):
            raise ValueError("Projection matrix must be 3 by 3")
        matrix = tuple(tuple(_number(value, "Projection matrix") for value in row) for row in matrix)
        inverse = _inverse_matrix(matrix)
        # Test all corners in the incoming canvas. The denominator is affine,
        # so a change of sign or a zero implies a horizon within that frame.
        a, b, c = matrix[2]
        denominators = [a * x + b * y + c for x in (0, incoming[0]) for y in (0, incoming[1])]
        if min(denominators) <= 0 <= max(denominators):
            raise ValueError("Projection horizon intersects the incoming canvas")
        prepared.append(_Stage(incoming, canvas, matrix, inverse))
        incoming = canvas
    return ReportProjection(pdf_size, clean_size, scale, tuple(prepared))
