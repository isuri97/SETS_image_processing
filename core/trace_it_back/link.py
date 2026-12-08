"""Link detected symbols to Kraken text lines.

Same geometry as `layout.associate`, but the lines come from Kraken instead
of being tracked in the ink mask. Relations:

  brace   member      line on the left whose x-height zone the brace spans
          borderline  line on the left in which the brace merely ends
          note        line(s) on the right at the height of the cusp
  rule    underlines  the line directly above the rule
  circle  marks       the set of lines of the circle's own column around its
                      height (see link_circle); `side` says where the circle
                      is: in the "left" or "right" margin of that column, or "inline"
  other   on          line whose polygon overlaps the mark
          near        no overlap, but a baseline within 1 LS
  any     none        no line found (e.g. closing strokes in blank paper)

Kraken often runs one line straight through a brace (the name on the left
and the note on the right become one line). Such a line is split at the
brace, and `part` is the piece on the relevant side.

All sizes are in line spacings (LS).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from shapely.geometry import box as sbox

from braces import Brace
from kraken_seg import KLine
from layout import BraceGroup, TextLine
from marks import Mark

Box = tuple[int, int, int, int]  # x, y, w, h

XHEIGHT = 0.5  # height of the x-height zone above the baseline, in LS


@dataclass
class Link:
    """One symbol-to-line relation (or a symbol with no line: relation "none")."""

    symbol_id: str
    kind: str
    bbox: Box
    attrs: dict
    relation: str
    line: KLine | None = None
    part: Box | None = None  # the piece of the line on the relevant side of a brace
    coverage: float | None = None
    side: str = ""  # circles: "left" / "right" of the marked line, or "inline"


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def cusp_y(brace: Brace) -> int:
    """Row of the brace's cusp (its right-most pixels)."""
    ys, xs = np.where(brace.mask)
    return int(np.median(ys[xs >= xs.max() - 2]))


def _coverage(band: tuple[float, float], span: tuple[int, int]) -> float:
    """Share of `band` that lies inside `span`."""
    lo, hi = band
    return max(0.0, min(hi, span[1]) - max(lo, span[0])) / max(hi - lo, 1.0)


def _part(line: KLine, x0: float, x1: float) -> Box | None:
    """Box of the piece of `line` between columns x0 and x1."""
    _, y, _, h = line.bbox
    piece = line.polygon.intersection(sbox(x0, y - 1, x1, y + h + 1))
    if piece.is_empty:
        return None
    a, b, c, d = piece.bounds
    return int(a), int(b), int(c - a + 1), int(d - b + 1)


def line_end(line: KLine, fillers: list[Box], ls: int, max_jump: float = 1.5) -> float:
    """Right end of `line`, carried on by the line fillers that continue it.

    Fillers ("re re", "ee") pad a name out to its brace. They are painted out
    before Kraken runs, so the Kraken line stops at the last word. A filler
    continues the line if it starts within `max_jump` LS of the current end
    and its box overlaps the line's x-height zone; fillers are chained.
    """
    end, grew = line.x_max, True
    while grew:
        grew = False
        yb = line.y_at(end)
        for fx, fy, fw, fh in fillers:
            if fx + fw > end and fx - end <= max_jump * ls and fy <= yb and fy + fh >= yb - XHEIGHT * ls:
                end, grew = fx + fw, True
    return end


# --------------------------------------------------------------------------
# braces
# --------------------------------------------------------------------------
def link_brace(b: Brace, sid: str, lines: list[KLine], column: tuple[int, int], ls: int,
               min_cover: float = 0.8, low_cover: float = 0.25, reach: float = 3.0,
               note_reach: float = 4.0, fillers: list[Box] = ()) -> list[Link]:
    """Member lines on the left of a brace and the note on its right.

    A line on the left must end within `reach` LS of the brace; line fillers
    (`fillers`, their boxes) that continue the line count towards its end.
    """
    x, _, w, _ = b.bbox
    bx0, bx1 = x, x + w - 1
    lo, hi = column
    xh = XHEIGHT * ls
    attrs = {"brace_kind": b.kind, "arms": b.arms}
    out: list[Link] = []

    def new(relation: str, line: KLine, part: Box, cov: float) -> Link:
        return Link(sid, "brace", b.bbox, attrs, relation, line, part, round(cov, 2))

    # ---- left: lines that end at the brace (or run through it)
    for ln in lines:
        if ln.x_min > bx0 - 0.5 * ls:
            continue
        end = line_end(ln, fillers, ls)  # last word, or the last filler after it
        if end < bx0 - reach * ls:
            continue
        yb = ln.y_at(min(end, bx0))  # where the line meets the brace
        cov = _coverage((yb - xh, yb), b.span)
        part = _part(ln, lo, bx0)
        if cov < low_cover or part is None or part[2] < 0.5 * ls:
            continue
        out.append(new("member" if cov >= min_cover else "borderline", ln, part, cov))

    # ---- right: lines starting near the brace, seeded at the cusp and grown to neighbours
    cands = []
    for ln in lines:
        start = max(ln.x_min, bx1 + 1)
        if ln.x_max < bx1 + 0.5 * ls or start - bx1 > note_reach * ls:
            continue
        yb = ln.y_at(start)
        cov = _coverage((yb - xh, yb), b.span)
        part = _part(ln, bx1 + 1, hi)
        if cov < min_cover or part is None or part[2] < 0.5 * ls:
            continue
        cands.append((yb - xh / 2, ln, part, cov))
    if cands:
        cy = cusp_y(b)
        seed = min(cands, key=lambda c: abs(c[0] - cy))
        if abs(seed[0] - cy) <= 1.2 * ls:
            chosen, grew = [seed], True
            while grew:
                grew = False
                for c in cands:
                    if c not in chosen and min(abs(c[0] - u[0]) for u in chosen) <= 1.4 * ls:
                        chosen.append(c)
                        grew = True
            out += [new("note", ln, part, cov) for _, ln, part, cov in sorted(chosen, key=lambda c: c[0])]

    return out or [Link(sid, "brace", b.bbox, attrs, "none")]


# --------------------------------------------------------------------------
# other marks
# --------------------------------------------------------------------------
def link_mark(m: Mark, sid: str, lines: list[KLine], ls: int) -> Link:
    """The one line a rule, slash, dash, circle or filler belongs to."""
    x, y, w, h = m.bbox
    cx, cy = x + w / 2, y + h / 2

    def new(relation: str, line: KLine | None = None) -> Link:
        return Link(sid, m.kind, m.bbox, m.attrs, relation, line)

    if m.kind == "rule":  # the heading it underlines
        above = [(cy - ln.y_at(cx), ln) for ln in lines if ln.x_max >= x and ln.x_min <= x + w]
        above = [(d, ln) for d, ln in above if 0 <= d <= 1.5 * ls]
        return new("underlines", min(above, key=lambda t: t[0])[1]) if above else new("none")

    region = sbox(x, y, x + w, y + h)
    overlap = [(ln.polygon.intersection(region).area, ln) for ln in lines]
    area, best = max(overlap, key=lambda t: t[0], default=(0.0, None))
    if area > 0:
        return new("on", best)
    near = [(abs(cy - (ln.y_at(cx) - XHEIGHT * ls / 2)), ln) for ln in lines
            if ln.x_min - 0.5 * ls <= cx <= ln.x_max + 0.5 * ls]
    near = [(d, ln) for d, ln in near if d <= ls]
    return new("near", min(near, key=lambda t: t[0])[1]) if near else new("none")


def link_circle(m: Mark, sid: str, lines: list[KLine], column: tuple[int, int], ls: int,
                around: int = 1, reach: float = 6.0, max_dy: float = 0.75, below: float = 1.5,
                align: float = 1.5) -> list[Link]:
    """The set of lines a circle marks, usually from the left or right margin.

    Only lines of the circle's own column (`column`, split at the gutter)
    are considered; a line belongs to the column that holds its middle.

    1. anchor: the nearest line that ends within `reach` LS of the circle
       horizontally, with its x-height zone within `max_dy` LS of the
       circle's centre. If there is none, the nearest such line starting
       below the circle, within `below` LS: a margin mark often sits just
       above the first line of the entry it marks. The anchor's position
       gives `side`: the circle is in the "left" or "right" margin of the
       column, or "inline".
    2. set: the anchor plus the lines within `around` lines of it in height
       that are aligned with it on the circle's side (their start, or end
       for a right-margin circle, within `align` LS of the anchor's), so a
       heading or a note further across the column is left out. Returned
       top to bottom; around=0 returns the anchor only.

    Without an anchor the circle falls back to the on / near rule of `link_mark`.
    """
    x, y, w, h = m.bbox
    cx, cy = x + w / 2, y + h / 2
    lo, hi = column
    own = [ln for ln in lines if lo <= (ln.x_min + ln.x_max) / 2 < hi]

    def height(ln: KLine) -> float:
        """Middle of the line's x-height zone, at the column of the circle (clamped to the line)."""
        return ln.y_at(min(max(cx, ln.x_min), ln.x_max)) - XHEIGHT * ls / 2

    def placed(ln: KLine) -> tuple[str, float]:
        """Where the circle is relative to `ln`, and the horizontal gap between them."""
        if ln.x_min <= cx <= ln.x_max:
            return "inline", 0.0
        if cx < ln.x_min:
            return "left", max(0.0, ln.x_min - (x + w))
        return "right", max(0.0, x - ln.x_max)

    near = [(placed(ln), height(ln) - cy, ln) for ln in own]
    near = [((side, gap), dy, ln) for (side, gap), dy, ln in near if gap <= reach * ls]
    level = [c for c in near if abs(c[1]) <= max_dy * ls]
    under = [c for c in near if max_dy * ls < c[1] <= below * ls]
    cands = level or under
    if not cands:
        return [link_mark(m, sid, own, ls)]
    (side, _), _, anchor = min(cands, key=lambda c: (abs(c[1]), c[0][1]))

    y0 = height(anchor)
    if side == "left":
        aligned = lambda ln: abs(ln.x_min - anchor.x_min) <= align * ls  # noqa: E731
    elif side == "right":
        aligned = lambda ln: abs(ln.x_max - anchor.x_max) <= align * ls  # noqa: E731
    else:
        aligned = lambda ln: ln.x_min <= cx <= ln.x_max  # noqa: E731
    group = sorted((ln for ln in own if ln is anchor or (aligned(ln) and abs(height(ln) - y0) <= (around + 0.5) * ls)),
                   key=height)
    return [Link(sid, m.kind, m.bbox, m.attrs, "marks", ln, side=side) for ln in group]


# --------------------------------------------------------------------------
# drop-in for layout.associate
# --------------------------------------------------------------------------
GROUP_FIELD = {"member": "members", "borderline": "borderline", "note": "note"}


def associate_kraken(braces: list[Brace], lines: list[KLine], gutter_x: int, page_width: int,
                     ls: int, **brace_kw) -> list[BraceGroup]:
    """Same output as `layout.associate`, but every line is a Kraken line.

    Each TextLine box is the piece of the Kraken line on the brace's side
    (left for members, right for the note), so downstream code - overlays,
    result.json, symbols.csv, the graph - is unchanged.
    """
    columns = [(0, gutter_x), (gutter_x, page_width)]
    groups = []
    for b in braces:
        x, _, w, _ = b.bbox
        col = int(x + w / 2 > gutter_x)
        g = BraceGroup(b, col)
        for lk in link_brace(b, "", lines, columns[col], ls, **brace_kw):
            if lk.line is None:
                continue
            px, _, pw, _ = lk.part
            centre = int(lk.line.y_at(px + pw / 2) - XHEIGHT * ls / 2)
            getattr(g, GROUP_FIELD[lk.relation]).append(TextLine(centre, lk.part, lk.coverage))
        groups.append(g)
    return groups


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def link_all(braces: list[Brace], marks: list[Mark], lines: list[KLine], gutter_x: int,
             page_width: int, ls: int, circle_around: int = 1, **brace_kw) -> list[Link]:
    """Link every brace (ids B1, B2, ... as in run.py) and every mark (slash_1, ...).

    `circle_around`: lines above and below the anchor line that a circle marks.
    """
    columns = [(0, gutter_x), (gutter_x, page_width)]
    links: list[Link] = []
    fillers = [m.bbox for m in marks if m.kind == "filler"]
    for i, b in enumerate(braces, 1):
        x, _, w, _ = b.bbox
        links += link_brace(b, f"B{i}", lines, columns[int(x + w / 2 > gutter_x)], ls,
                            fillers=fillers, **brace_kw)
    count: Counter = Counter()
    for m in marks:
        count[m.kind] += 1
        sid = f"{m.kind}_{count[m.kind]}"
        if m.kind == "circle":
            x, _, w, _ = m.bbox
            links += link_circle(m, sid, lines, columns[int(x + w / 2 > gutter_x)], ls, circle_around)
        else:
            links.append(link_mark(m, sid, lines, ls))
    return links


