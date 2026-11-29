"""Find visually similar words on a page and cluster them (transcription-free word spotting).

Input : the page image + Kraken lines (baseline + polygon) from kraken_lines.py
Steps
  1. straighten each line along its baseline and mask it to its polygon
  2. split the line into words at wide vertical gaps in the ink
  3. describe each word image by its shape (HOG on a size-normalised image + profiles)
  4. cluster word descriptors (agglomerative, cosine distance) and keep repeated shapes
Output: <stem>_word_clusters.png (one row of examples per cluster),
        <stem>_word_overlay.png (words coloured by cluster), <stem>_words.json

Usage
  python word_clusters.py                       # page.png + out_kraken/page_kraken.json
  python word_clusters.py scan.jpg --lines out_kraken/scan_kraken.json --threshold 0.35
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter1d
from skimage.feature import hog

import page_polygons as pp

SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass
class Word:
    id: str
    line_id: str
    quad: np.ndarray            # 4 corner points on the page (follows the baseline slope)
    image: np.ndarray = field(repr=False)   # straightened grey crop, white background
    ink: np.ndarray = field(repr=False)     # straightened binary crop
    feature: np.ndarray | None = field(default=None, repr=False)
    pixels: np.ndarray | None = field(default=None, repr=False)
    aspect: float = 1.0
    cluster: int = -1


# ---------------------------------------------------------------- 1. straighten lines
def straighten_line(gray: np.ndarray, ink: np.ndarray, baseline: np.ndarray, polygon: np.ndarray,
                    char_h: float):
    """Rotate the line so its baseline is horizontal; keep only pixels inside the polygon."""
    H, W = gray.shape
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
    x0, y0, w, h = cv2.boundingRect(polygon.astype(np.int32))
    x0, y0 = max(0, x0), max(0, y0)
    w, h = min(W - x0, w), min(H - y0, h)
    if w < 4 or h < 4:
        return None
    g = np.where(mask[y0:y0 + h, x0:x0 + w] > 0, gray[y0:y0 + h, x0:x0 + w], 255).astype(np.uint8)
    b = (ink[y0:y0 + h, x0:x0 + w] & (mask[y0:y0 + h, x0:x0 + w] > 0)).astype(np.uint8)

    bl = baseline[np.argsort(baseline[:, 0])]
    dx, dy = bl[-1] - bl[0]
    angle = np.degrees(np.arctan2(dy, max(dx, 1)))
    centre = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(centre, angle, 1.0)
    g = cv2.warpAffine(g, M, (w, h), borderValue=255)
    b = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    # page coordinates of a point (u, v) in the straightened crop
    Minv = cv2.invertAffineTransform(M)
    to_page = lambda pts: (np.c_[pts, np.ones(len(pts))] @ Minv.T) + [x0, y0]
    return g, b.astype(bool), to_page


# ---------------------------------------------------------------- 2. words
def split_words(ink: np.ndarray, char_h: float, gap: float = 0.4, min_w: float = 0.8):
    """Word spans = runs of ink columns separated by gaps wider than `gap` x char height.

    Superscripts and dots inside a word do not create gaps because the projection uses
    the whole line height; short pieces are merged into their nearest neighbour.
    """
    prof = gaussian_filter1d(ink.sum(0).astype(float), 1.0)
    cols = np.nonzero(prof > 0.5)[0]
    if cols.size == 0:
        return []
    g = max(2, int(gap * char_h))
    breaks = np.nonzero(np.diff(cols) > g)[0]
    spans = list(zip(np.r_[cols[0], cols[breaks + 1]], np.r_[cols[breaks], cols[-1]] + 1))
    # merge fragments narrower than min_w * char_h into the closer neighbour
    merged = True
    while merged and len(spans) > 1:
        merged = False
        for i, (a, b) in enumerate(spans):
            if b - a >= min_w * char_h:
                continue
            left = a - spans[i - 1][1] if i > 0 else np.inf
            right = spans[i + 1][0] - b if i < len(spans) - 1 else np.inf
            j = i - 1 if left <= right else i + 1
            lo, hi = min(spans[j][0], a), max(spans[j][1], b)
            spans[min(i, j)] = (lo, hi)
            del spans[max(i, j)]
            merged = True
            break
    return [(int(a), int(b)) for a, b in spans if b - a >= min_w * char_h]


# ---------------------------------------------------------------- 3. features
def word_feature(ink: np.ndarray, char_h: float, size=(48, 160)) -> np.ndarray | None:
    """Shape descriptor robust to small size/stroke differences.

    * tight crop around the ink, padded, resized to a fixed box (aspect kept, centred)
    * HOG (stroke directions on a grid) + upper/lower contour + ink column profile
    * log aspect ratio, so long and short words do not match
    """
    ys, xs = np.nonzero(ink)
    if ys.size < 0.3 * char_h ** 2:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = ink[y0:y1, x0:x1].astype(np.uint8) * 255
    crop = cv2.dilate(crop, np.ones((2, 2), np.uint8))           # even out stroke width
    Hn, Wn = size
    s = min(Hn / crop.shape[0], Wn / crop.shape[1])
    rs = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                    interpolation=cv2.INTER_AREA)
    canvas = np.zeros(size, np.uint8)
    oy, ox = (Hn - rs.shape[0]) // 2, (Wn - rs.shape[1]) // 2
    canvas[oy:oy + rs.shape[0], ox:ox + rs.shape[1]] = rs
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)

    h = hog(canvas, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
            feature_vector=True)
    b = canvas > 64
    occ = b.any(0)
    top = np.where(occ, b.argmax(0), Hn) / Hn
    bot = np.where(occ, Hn - b[::-1].argmax(0), 0) / Hn
    colp = b.sum(0) / Hn
    pool = lambda v: v.reshape(-1, 8).mean(1)                    # 160 -> 20 bins
    prof = np.r_[pool(top), pool(bot), pool(colp)]
    aspect = np.log((x1 - x0) / max(1, y1 - y0))

    def l2(v):
        n = np.linalg.norm(v)
        return v / n if n else v
    return np.r_[l2(h), 0.6 * l2(prof), [0.8 * aspect]]


# ---------------------------------------------------------------- 3b. pixel similarity
def pixel_image(gray: np.ndarray, ink: np.ndarray, size=(40, 120), blur: float = 1.0) -> np.ndarray:
    """Token as a normalised ink-darkness image.

    * tight crop around the ink; background (outside the ink, slightly dilated) set to 0
    * intensity = ink darkness (255 - grey), so faint and dark ink are comparable after
      normalisation
    * resized to a fixed box (height and width), lightly blurred so 1-2 px stroke
      misalignments do not dominate, then zero-mean / unit-norm (for correlation)
    """
    ys, xs = np.nonzero(ink)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = cv2.dilate(ink[y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    dark = np.where(m, 255.0 - gray[y0:y1, x0:x1].astype(float), 0.0)
    im = cv2.resize(dark, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    if blur:
        im = cv2.GaussianBlur(im, (0, 0), blur)
    im -= im.mean()
    n = np.linalg.norm(im)
    return im / n if n else im


def pixel_distances(words: list, max_shift: int = 4, aspect_tol: float = 1.6) -> np.ndarray:
    """Pairwise distance = 1 - best normalised cross-correlation over small shifts.

    Shifts of up to `max_shift` px (in the 40x120 box) absorb slant / position jitter.
    Pairs whose width/height ratios differ by more than `aspect_tol` x are set to 1
    (resizing to a fixed box would otherwise make "di" look like "Francesco").
    """
    P = np.stack([w.pixels for w in words])                      # (n, H, W)
    n, H, W = P.shape
    asp = np.array([w.aspect for w in words])
    best = np.full((n, n), -1.0)
    pad = np.pad(P, ((0, 0), (max_shift, max_shift), (max_shift, max_shift)))
    flat = P.reshape(n, -1)
    for dy in range(-max_shift, max_shift + 1, 2):
        for dx in range(-max_shift, max_shift + 1, 2):
            S = pad[:, max_shift + dy:max_shift + dy + H, max_shift + dx:max_shift + dx + W]
            best = np.maximum(best, flat @ S.reshape(n, -1).T)
    best = np.maximum(best, best.T)                               # symmetric
    D = 1.0 - best
    ratio = np.maximum(asp[:, None], asp[None, :]) / np.minimum(asp[:, None], asp[None, :])
    D[ratio > aspect_tol] = 1.0
    np.fill_diagonal(D, 0.0)
    return np.clip(D, 0, 2)


# ---------------------------------------------------------------- 3c. accuracy refinements
def rank_normalise(D: np.ndarray) -> np.ndarray:
    """Map each distance to its percentile among all pairs, so two measures are comparable."""
    iu = np.triu_indices(len(D), 1)
    v = D[iu]
    r = np.empty_like(v)
    r[np.argsort(v)] = np.linspace(0, 1, len(v))
    R = np.zeros_like(D)
    R[iu] = r
    return R + R.T


def mutual_knn_filter(D: np.ndarray, k: int = 5) -> np.ndarray:
    """Keep a pair's distance only if each token is among the other's k nearest neighbours.

    A look-alike may be close to a word, but a true repeat is close *in both directions*
    (each is one of the other's best matches). Non-mutual pairs are pushed to distance 1.
    """
    n = len(D)
    k = min(k, n - 1)
    nn = np.argsort(D + np.eye(n) * 9, axis=1)[:, :k]
    is_nn = np.zeros((n, n), bool)
    is_nn[np.repeat(np.arange(n), k), nn.ravel()] = True
    out = D.copy()
    out[~(is_nn & is_nn.T)] = 1.0
    np.fill_diagonal(out, 0.0)
    return out


def prune_outliers(labels: np.ndarray, D: np.ndarray, factor: float = 1.25) -> np.ndarray:
    """Drop members whose mean distance to the rest of their group is far above the group's
    typical value (e.g. "Tomaso" inside a "Francesco" group). Dropped tokens become singletons."""
    labels = labels.copy()
    nxt = labels.max() + 1
    for c in np.unique(labels):
        idx = np.nonzero(labels == c)[0]
        if len(idx) < 3:
            continue
        sub = D[np.ix_(idx, idx)]
        mean_d = sub.sum(1) / (len(idx) - 1)
        med = np.median(mean_d)
        for j, md in zip(idx, mean_d):
            if md > factor * med:
                labels[j] = nxt
                nxt += 1
    return labels


# ---------------------------------------------------------------- 4. clustering
def cluster_words(words: list[Word], threshold: float = 0.25, min_size: int = 2,
                  method: str = "shape", mutual_k: int = 0, prune: bool = False,
                  max_pixel: float = 0.5) -> int:
    """Complete-linkage agglomerative clustering on cosine distance.

    Complete linkage requires *every* pair inside a cluster to be within `threshold`,
    which avoids the long chains (one big mixed cluster) that average linkage produced.
    Lower threshold = stricter, purer clusters. Singletons stay cluster -1.
    """
    from scipy.spatial.distance import pdist

    from scipy.spatial.distance import squareform

    pool = [w for w in words if w.cluster != -2]            # -2 = too long, likely unsplit words
    if method in ("pixel", "combined"):
        Dp = pixel_distances(pool)                           # 1 - max cross-correlation
    if method in ("shape", "combined"):
        X = np.stack([w.feature for w in pool])
        Ds = squareform(pdist(X, "cosine"))                  # HOG / profile shape features
    if method == "pixel":
        D = Dp
    elif method == "shape":
        D = Ds
    else:
        # Two independent views must agree: average of percentile ranks, and the
        # aspect-ratio veto from the pixel measure is kept.
        D = 0.5 * (rank_normalise(Dp) + rank_normalise(Ds))
        D[Dp >= 1.0] = 1.0
        # absolute check: the pixels themselves must be clearly similar, however the
        # pair ranks relative to the rest of the page
        D[Dp > max_pixel] = 1.0
    if mutual_k:
        D = mutual_knn_filter(D, mutual_k)
    Z = linkage(squareform(D, checks=False), method="complete")
    labels = fcluster(Z, t=threshold, criterion="distance")
    if prune:
        labels = prune_outliers(labels, D)
    ids, counts = np.unique(labels, return_counts=True)
    keep = [i for i, c in zip(ids, counts) if c >= min_size]
    # Order clusters by tightness (mean pairwise distance): the most reliable repeats first.
    tight = {i: D[np.ix_(labels == i, labels == i)][np.triu_indices((labels == i).sum(), 1)].mean()
             for i in keep}
    order = sorted(keep, key=lambda i: tight[i])
    remap = {old: new for new, old in enumerate(order)}
    for w, lab in zip(pool, labels):
        w.cluster = remap.get(lab, -1)
    return len(order)


# ---------------------------------------------------------------- pipeline
def extract_words(rgb: np.ndarray, lines_json: dict, max_w: float = 10.0) -> tuple[list[Word], float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = pp.ink_mask(rgb)
    char_h = pp.estimate_char_height(ink)
    words: list[Word] = []
    for ln in lines_json["lines"]:
        bl = np.array(ln["baseline"], float)
        poly = np.array(ln["polygon"], float)
        if len(bl) < 2 or len(poly) < 3:
            continue
        out = straighten_line(gray, ink, bl, poly, char_h)
        if out is None:
            continue
        g, b, to_page = out
        for k, (a, e) in enumerate(split_words(b, char_h)):
            wi = b[:, a:e]
            rows = np.nonzero(wi.any(1))[0]
            if rows.size == 0:
                continue
            r0, r1 = rows.min(), rows.max() + 1
            quad = to_page(np.array([[a, r0], [e, r0], [e, r1], [a, r1]], float))
            w = Word(f"{ln['id']}_w{k + 1:02d}", ln["id"], quad,
                     g[r0:r1, a:e].copy(), wi[r0:r1].copy())
            if (r1 - r0) < 0.5 * char_h or ((r1 - r0) < 0.9 * char_h and (e - a) > 4 * char_h):
                continue                                     # ruled line / flourish, not a word
            w.feature = word_feature(w.ink, char_h)
            if w.feature is not None:
                w.pixels = pixel_image(w.image, w.ink)
                w.aspect = (e - a) / max(1, r1 - r0)
                if (e - a) > max_w * char_h:                 # several words left unsplit
                    w.cluster = -2
                words.append(w)
    return words, char_h


def palette(n: int) -> list[tuple[int, int, int]]:
    hsv = np.stack([np.linspace(0, 179, n, endpoint=False), np.full(n, 200), np.full(n, 210)], 1)
    return [tuple(int(c) for c in cv2.cvtColor(np.uint8([[h]]), cv2.COLOR_HSV2RGB)[0, 0]) for h in hsv]


def contact_sheet(words: list[Word], n_clusters: int, per_row: int = 10, h: int = 44) -> np.ndarray:
    rows = []
    cols = palette(max(n_clusters, 1))
    for c in range(n_clusters):
        members = [w for w in words if w.cluster == c][:per_row]
        tiles = [np.full((h, 70, 3), 255, np.uint8)]
        cv2.putText(tiles[0], f"#{c} ({sum(w.cluster == c for w in words)})", (2, h // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, cols[c], 1, cv2.LINE_AA)
        for w in members:
            im = w.image
            s = h / im.shape[0]
            im = cv2.resize(im, (max(1, int(im.shape[1] * s)), h))
            tiles += [cv2.cvtColor(im, cv2.COLOR_GRAY2RGB), np.full((h, 8, 3), 255, np.uint8)]
        row = np.hstack(tiles)
        cv2.rectangle(row, (0, 0), (row.shape[1] - 1, h - 1), cols[c], 1)
        rows.append(row)
    if not rows:
        return np.full((50, 300, 3), 255, np.uint8)
    W = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((3, 3), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    return np.vstack(rows)


def overlay(rgb: np.ndarray, words: list[Word], n_clusters: int) -> np.ndarray:
    vis = rgb.copy()
    cols = palette(max(n_clusters, 1))
    for w in words:
        q = w.quad.astype(np.int32)
        if w.cluster >= 0:
            cv2.polylines(vis, [q], True, cols[w.cluster], 3, cv2.LINE_AA)
            cv2.putText(vis, str(w.cluster), tuple(q[0] + [0, -4]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, cols[w.cluster], 2, cv2.LINE_AA)
        else:
            cv2.polylines(vis, [q], True, (170, 170, 170), 1, cv2.LINE_AA)
    return vis


def run(image="page.png", lines="out_kraken/page_kraken.json", out_dir="out_words",
        threshold: float | None = None, min_size: int = 2, method: str = "combined",
        mutual_k: int = 5, prune: bool = True, max_pixel: float = 0.5,
        verbose: bool = True) -> dict:
    """method: "combined" (pixel + shape must agree, default), "pixel" or "shape".
    mutual_k: link two tokens only if each is in the other's k nearest neighbours (0 = off).
    prune: remove group members that are much less similar than the rest."""
    if threshold is None:
        threshold = {"pixel": 0.55, "shape": 0.25, "combined": 0.06}[method]
    path = pp.resolve_image(image)
    lines_path = Path(lines) if Path(lines).is_file() else SCRIPT_DIR / lines
    rgb = np.array(Image.open(path).convert("RGB"))
    words, char_h = extract_words(rgb, json.loads(lines_path.read_text()))
    n = cluster_words(words, threshold, min_size, method, mutual_k, prune, max_pixel)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    Image.fromarray(contact_sheet(words, n)).save(out / f"{stem}_word_clusters.png")
    Image.fromarray(overlay(rgb, words, n)).save(out / f"{stem}_word_overlay.png")
    (out / f"{stem}_words.json").write_text(json.dumps({
        "image": stem, "method": method, "threshold": threshold,
        "words": [{"id": w.id, "line": w.line_id, "cluster": w.cluster,
                   "quad": w.quad.round().astype(int).tolist()} for w in words],
        "clusters": {str(c): [w.id for w in words if w.cluster == c] for c in range(n)},
    }, indent=1))
    if verbose:
        clustered = sum(w.cluster >= 0 for w in words)
        print(f"[{stem}] words: {len(words)} | clusters: {n} | words in clusters: {clustered}")
        print(f"[{stem}] wrote {out}")
    return {"words": words, "n_clusters": n, "char_h": char_h}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Cluster visually similar words on a page.")
    ap.add_argument("image", nargs="?", default="page.png")
    ap.add_argument("--lines", default="out_kraken/page_kraken.json", help="kraken_lines.py JSON")
    ap.add_argument("--out", default="out_words")
    ap.add_argument("--method", choices=["combined", "pixel", "shape"], default="combined",
                    help="combined = pixel and shape must agree; pixel; shape")
    ap.add_argument("--threshold", type=float, default=None,
                    help="lower = stricter (defaults: combined 0.06, pixel 0.55, shape 0.25)")
    ap.add_argument("--min-size", type=int, default=2)
    ap.add_argument("--mutual-k", type=int, default=5, help="mutual nearest-neighbour check (0 = off)")
    ap.add_argument("--no-prune", action="store_true", help="keep outlier members in groups")
    ap.add_argument("--max-pixel", type=float, default=0.5,
                    help="combined mode: pairs with pixel distance above this never match")
    a = ap.parse_args()
    run(a.image, a.lines, a.out, a.threshold, a.min_size, a.method, a.mutual_k,
        not a.no_prune, a.max_pixel)