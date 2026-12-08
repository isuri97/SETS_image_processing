"""Symbols and their Kraken lines: upload pages, inspect every symbol, save CSV.

Self-contained: it calls the detectors and Kraken directly, so it does not
depend on batch.py, run.py or the SETS graph.

  1. detect   braces and marks (recognition_of_symbols/experiment_1)
  2. segment  Kraken text lines on the page with the marks painted out
     read     (optional) Kraken recognition of every line, with a recognition model
  3. link     each symbol to its lines (link.py): member / borderline / note
              for braces; on / near / underlines for the other marks
  4. inspect  pick a page and a symbol: its Kraken lines are drawn as polygons
  5. save     uploads_kraken/<run>/results/symbol_lines.csv and lines.csv

Start with:  streamlit run kraken_app.py   (or press Run in PyCharm)
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# =========================================================================== #
# CONFIG
# =========================================================================== #
PROJECT_DIR = next(p for p in Path(__file__).resolve().parents if (p / "core").is_dir())
MODULE_DIRS = [  # the last one is searched first
    "core/trace_it_back",                        # kraken_seg.py, link.py, export.py
    "core/recognition_of_symbols/experiment_1",  # braces, marks, strokes, preprocess, layout
]
UPLOAD_ROOT = PROJECT_DIR / "uploads_kraken"
IMAGE_TYPES = ["jpg", "jpeg", "png", "tif", "tiff"]
REC_MODEL = PROJECT_DIR / "data3" / "test" / "PRIMA_HTR.mlmodel"  # default recognition model (OCR)
# =========================================================================== #

for d in MODULE_DIRS:
    sys.path.insert(0, str(PROJECT_DIR / d))

from braces import detect_braces  # noqa: E402
from export import LINE_FIELDS, LINK_FIELDS, add_entity, add_relationship, line_row, link_row, write_csv  # noqa: E402
from kraken_seg import KLine, load_model, load_recogniser, read, segment  # noqa: E402
from layout import gutter  # noqa: E402
from link import Link, link_all  # noqa: E402
from marks import detect_marks  # noqa: E402
from preprocess1 import load  # noqa: E402
from strokes import line_spacing, stroke_width  # noqa: E402

COLOURS = {  # BGR
    "member": (200, 90, 0), "borderline": (230, 170, 90), "note": (60, 150, 0),
    "on": (0, 140, 255), "near": (0, 200, 255), "underlines": (160, 60, 160),
    "marks": (200, 0, 200),
}
SYMBOL_COLOUR = (40, 40, 220)


# --------------------------------------------------------------------------- #
# Processing
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the Kraken model ...")
def kraken_model(path: str):
    """Loaded once per server and model path; "" means Kraken's default model."""
    return load_model(path or None)


@st.cache_resource(show_spinner="Loading the recognition model ...")
def recogniser(path: str, device: str):
    """Loaded once per server, model path and device; None without a path."""
    return load_recogniser(path, device) if path else None


def detect(path: str) -> dict:
    """Braces and marks of one page, plus a mask of all of them."""
    page = load(path)
    ls, sw = line_spacing(page.ink), stroke_width(page.ink)
    braces = detect_braces(page.ink, ls, sw)
    symbol_mask = np.zeros_like(page.ink)
    for b in braces:
        symbol_mask |= b.mask
    gx = gutter(page.ink, ls)
    marks = detect_marks(page, symbol_mask.copy(), gx, ls, sw)
    for m in marks:
        symbol_mask |= m.mask
    return {"page": page, "ls": ls, "gutter": gx, "braces": braces, "marks": marks, "mask": symbol_mask}


def paint_out(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The page with the symbols inpainted, so Kraken sees text only."""
    remove = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
    return cv2.inpaint(bgr, remove, 5, cv2.INPAINT_TELEA)


def process_page(path: Path, model, rec, device: str, circle_around: int = 1) -> dict:
    """Detect, segment (and, with a recognition model, read) and link one page."""
    d = detect(str(path))
    page = d["page"]
    text_only = paint_out(page.bgr, d["mask"])
    lines = read(text_only, rec, model, device) if rec is not None else segment(text_only, model, device)
    links = link_all(d["braces"], d["marks"], lines, d["gutter"], page.ink.shape[1], d["ls"], circle_around)
    return {"name": path.stem, "bgr": page.bgr, "lines": lines, "links": links,
            "offset": getattr(page, "offset", (0, 0))}  # crop position in the photograph


def run_all(files, model_path: str, rec_path: str, device: str, circle_around: int = 1) -> None:
    """Save the uploads, process every page and write the CSV files."""
    run = UPLOAD_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    (run / "images").mkdir(parents=True)
    (run / "results").mkdir()
    model = kraken_model(model_path)
    rec = recogniser(rec_path, device)
    pages, link_rows, line_rows = {}, [], []
    bar = st.progress(0.0)
    for n, f in enumerate(files, 1):
        path = run / "images" / Path(f.name).name
        path.write_bytes(f.getbuffer())
        bar.progress(n / len(files), text=f"{path.name} ({n}/{len(files)})")
        try:
            p = process_page(path, model, rec, device, circle_around)
        except Exception as exc:
            st.warning(f"{path.name}: {type(exc).__name__}: {exc}")
            continue
        pages[p["name"]] = p
        link_rows += [link_row(p["name"], lk, p["offset"]) for lk in p["links"]]
        line_rows += [line_row(p["name"], ln, p["offset"]) for ln in p["lines"]]
    bar.empty()
    links_df = add_entity(add_relationship(pd.DataFrame(link_rows, columns=LINK_FIELDS)))  # + travel together, nationality
    links_df.to_csv(run / "results" / "symbol_lines_raw.csv", index=False)  # unedited, kept as is
    links_df.insert(0, "keep", True)
    save_links(run, links_df)
    write_csv(run / "results" / "lines.csv", LINE_FIELDS, line_rows)
    st.session_state.update(run=run, pages=pages, links_df=links_df)


TABLE_COLS = ["keep", "relation", "relationship", "entity_name", "entity_value", "side", "part_text", "line_text", "coverage", "line_id",
              "part_x", "part_y", "part_w", "part_h", "line_x", "line_y", "line_w", "line_h"]
EDITABLE = ["keep", "relation", "relationship", "entity_name", "entity_value", "side", "part_text"]


def save_links(run: Path, df: pd.DataFrame) -> None:
    """results/symbol_lines.csv: the kept rows only, with the edits, without `keep`.

    The detector's unedited output stays in results/symbol_lines_raw.csv.
    """
    df[df["keep"].astype(bool)].drop(columns="keep").to_csv(run / "results" / "symbol_lines.csv", index=False)


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def line_piece(lk: Link, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Mask of the Kraken line polygon used by `lk`, and its baseline points.

    A line that runs through a brace is cut to the brace's side (`lk.part`),
    so the member and the note pieces of one Kraken line do not overlap.
    """
    region = np.zeros(shape, np.uint8)
    cv2.fillPoly(region, [lk.line.boundary.astype(np.int32)], 1)
    base = lk.line.baseline
    if lk.part is not None:
        x, _, w, _ = lk.part
        region[:, :x] = 0
        region[:, x + w :] = 0
        xs = np.linspace(max(x, base[:, 0].min()), min(x + w, base[:, 0].max()), 50)
        base = np.stack([xs, [lk.line.y_at(v) for v in xs]], 1)
    return region, base.astype(np.int32)


def draw(bgr: np.ndarray, links: list[Link], lines: list[KLine], show_all: bool,
         boxes: set | None = None) -> np.ndarray:
    """Kraken line polygons of `links`, shaded by relation; symbols (`boxes`, default:
    those of `links`) in red."""
    img = cv2.addWeighted(bgr, 0.6, np.full_like(bgr, 255), 0.4, 0)
    if show_all:
        for ln in lines:
            cv2.polylines(img, [ln.boundary.astype(np.int32)], True, (175, 175, 175), 1)
    pieces = [(COLOURS.get(lk.relation, (120, 120, 120)), *line_piece(lk, img.shape[:2])) for lk in links if lk.line is not None]
    shade = img.copy()
    for colour, region, _ in pieces:
        shade[region.astype(bool)] = colour
    img = cv2.addWeighted(shade, 0.3, img, 0.7, 0)
    for colour, region, base in pieces:
        outline, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, outline, -1, colour, 2)
        cv2.polylines(img, [base], False, colour, 2)
    for x, y, w, h in (boxes if boxes is not None else {lk.bbox for lk in links}):
        cv2.rectangle(img, (x, y), (x + w, y + h), SYMBOL_COLOUR, 2)
    return img


def crop_to(img: np.ndarray, links: list[Link], pad: int = 40) -> np.ndarray:
    """Crop around the symbol and its lines."""
    boxes = [links[0].bbox] + [lk.line.bbox for lk in links if lk.line is not None]
    x0 = max(0, min(b[0] for b in boxes) - pad)
    y0 = max(0, min(b[1] for b in boxes) - pad)
    x1 = min(img.shape[1], max(b[0] + b[2] for b in boxes) + pad)
    y1 = min(img.shape[0], max(b[1] + b[3] for b in boxes) + pad)
    return img[y0:y1, x0:x1]


def legend() -> str:
    def swatch(c):
        return f"<span style='color:rgb({c[2]},{c[1]},{c[0]})'>■</span>"
    items = [f"{swatch(SYMBOL_COLOUR)} symbol"] + [f"{swatch(c)} {r}" for r, c in COLOURS.items()]
    return " &nbsp; ".join(items)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def symbol_label(sid: str, links: list[Link]) -> str:
    """e.g. "B1 · brace · 4 member, 2 note"."""
    counts: dict[str, int] = {}
    for lk in links:
        counts[lk.relation] = counts.get(lk.relation, 0) + 1
    rel = ", ".join(f"{n} {r}" for r, n in counts.items())
    return f"{sid} · {links[0].kind} · {rel}"


def inspector(show_all: bool) -> None:
    pages, df = st.session_state.pages, st.session_state.links_df
    if "entity_name" not in df.columns:  # a run processed before these columns existed
        df = st.session_state.links_df = add_entity(df)
    if not pages:
        st.info("No page could be processed.")
        return
    name = st.selectbox("Page", sorted(pages))
    p = pages[name]

    by_symbol: dict[str, list[Link]] = {}
    for lk in p["links"]:
        by_symbol.setdefault(lk.symbol_id, []).append(lk)
    kinds = sorted({lks[0].kind for lks in by_symbol.values()})
    kind = st.radio("Symbol type", ["all"] + kinds, horizontal=True)
    ids = [s for s, lks in by_symbol.items() if kind == "all" or lks[0].kind == kind]
    if not ids:
        st.write("No symbols of this type.")
        return
    sid = st.selectbox("Symbol", ids, format_func=lambda s: symbol_label(s, by_symbol[s]))

    links = by_symbol[sid]  # same order as this symbol's rows in the table
    left, right = st.columns([3, 2])
    with right:
        rows = df[(df["page"] == name) & (df["symbol_id"] == sid)]
        shown = rows[TABLE_COLS]
        edited = st.data_editor(
            shown, hide_index=True, key=f"edit_{st.session_state.run.name}_{name}_{sid}",
            disabled=[c for c in TABLE_COLS if c not in EDITABLE],
            column_config={"keep": st.column_config.CheckboxColumn(
                "keep", help="Untick to leave this row out of the saved CSV")})
        if not edited[EDITABLE].equals(shown[EDITABLE]):  # write the edits back and save
            df.loc[rows.index, EDITABLE] = edited[EDITABLE].to_numpy()
            df["keep"] = df["keep"].astype(bool)
            st.session_state.links_df = df
            save_links(st.session_state.run, df)
        st.caption("Untick keep to drop a row; relation, relationship, entity_name, entity_value, "
                   "side and part_text can be edited. Changes are saved to symbol_lines.csv at once (the unedited output "
                   "stays in symbol_lines_raw.csv).")
    with left:
        kept = [lk for lk, k in zip(links, edited["keep"]) if k]
        img = draw(p["bgr"], kept, p["lines"], show_all, boxes={links[0].bbox})
        st.image(crop_to(img, links), channels="BGR")
        st.markdown(legend(), unsafe_allow_html=True)

    with st.expander("Whole page: all symbols and their kept Kraken lines"):
        page_keep = df.loc[df["page"] == name, "keep"].tolist()
        kept_page = [lk for lk, k in zip(p["links"], page_keep) if k]
        st.image(draw(p["bgr"], kept_page, p["lines"], True, boxes={lk.bbox for lk in p["links"]}),
                 channels="BGR")


def main() -> None:
    st.set_page_config(page_title="Symbols and Kraken lines", layout="wide")
    st.title("Symbols and their Kraken lines")

    with st.sidebar:
        st.header("Kraken")
        model_path = st.text_input("Segmentation model (.mlmodel)", "",
                                   help="Leave empty for Kraken's default model.")
        rec_path = st.text_input("Recognition model (.mlmodel)",
                                 str(REC_MODEL) if REC_MODEL.is_file() else "",
                                 help="Full path to a Kraken recognition model. Leave empty to skip OCR.")
        rec_path = rec_path.strip().strip('"').strip("'")
        if not rec_path:
            st.warning("No recognition model: lines only, no OCR text.")
        elif not Path(rec_path).is_file():
            st.error(f"Not a file: {rec_path}")
        else:
            st.success(f"OCR with {Path(rec_path).name}")
        device = st.selectbox("Device", ["cpu", "cuda:0", "mps"])
        circle_around = st.slider("Circle: lines above and below", 0, 5, 1,
                                  help="A circle marks the line at its height plus this many lines "
                                       "above and below it, in its own column. 0 = one line.")
        show_all = st.checkbox("Show all Kraken lines", value=True)
        if "run" in st.session_state:
            results = st.session_state.run / "results"
            st.caption(f"Run: {st.session_state.run.name}")
            st.download_button("Download symbol_lines.csv", (results / "symbol_lines.csv").read_bytes(),
                               file_name=f"symbol_lines_{st.session_state.run.name}.csv", mime="text/csv")
            st.download_button("Download lines.csv", (results / "lines.csv").read_bytes(),
                               file_name=f"lines_{st.session_state.run.name}.csv", mime="text/csv")

    with st.expander("1. Upload", expanded="run" not in st.session_state):
        files = st.file_uploader("Page images", accept_multiple_files=True, type=IMAGE_TYPES)
        bad_model = bool(rec_path) and not Path(rec_path).is_file()
        if st.button("Process", type="primary", disabled=not files or bad_model):
            with st.spinner("Detecting symbols, segmenting and reading lines ..."):
                run_all(files, model_path, rec_path, device, circle_around)

    if "run" in st.session_state:
        st.subheader("2. Inspect")
        inspector(show_all)


def running_in_streamlit() -> bool:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    return get_script_run_ctx() is not None


if __name__ == "__main__":
    if running_in_streamlit():
        main()
    else:  # launched from PyCharm's Run button
        from streamlit.web import cli
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
        sys.exit(cli.main())

