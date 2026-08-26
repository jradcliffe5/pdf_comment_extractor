#!/usr/bin/env python3
"""
extract_pdf_comments.py

Extracts PDF annotations (comments/highlights/etc.) to CSV/JSON with page, location,
and an estimated text line number.

Requires: PyMuPDF (fitz)
    pip install pymupdf
"""

import argparse
import csv
import json
import re
import sys
import textwrap
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, cast

import fitz  # PyMuPDF

# Embedded animations (Screen / RichMedia annotations) make MuPDF emit an
# "cannot create appearance stream" error for every one of them; the warnings are
# noise here and would otherwise bury real messages.
try:
    fitz.TOOLS.mupdf_display_errors(False)
except AttributeError:  # pragma: no cover - very old PyMuPDF
    pass


@dataclass
class LineInfo:
    """Normalized page line metadata used to align annotations with text rows."""
    idx: int  # 1-based line number on the page (fallback ordering)
    bbox: Tuple[float, float, float, float]  # (x0, y0, x1, y1)
    text: str
    pdf_number: Optional[int] = None  # explicit line number printed in the PDF if detected
    column: int = 0  # 0 = left column, 1 = right column, 2 = full-width


@dataclass
class AnnotRecord:
    """Portable representation of an annotation suitable for CSV/JSON serialization."""
    page: Optional[int]  # 1-based in PDF; None for manual entries
    type: str
    author: Optional[str]
    comment_text: Optional[str]
    quoted_text: Optional[str]
    line_number: Optional[int]
    line_number_end: Optional[int]  # last line of a multi-line annotation; equals line_number for single-line
    context_line_text: Optional[str]
    bbox: Tuple[float, float, float, float]


def _page_get_text(page: fitz.Page, mode: str, **kwargs: Any) -> Any:
    """Compatibility wrapper for Page.get_text across PyMuPDF versions."""
    page_any = cast(Any, page)
    if hasattr(page_any, "get_text"):
        return page_any.get_text(mode, **kwargs)

    clip = kwargs.get("clip")
    textpage = page.get_textpage(clip=clip)
    mode_lower = mode.lower()
    if mode_lower == "dict":
        return textpage.extractDICT()
    if mode_lower == "text":
        return textpage.extractTEXT()
    raise ValueError(f"Unsupported text extraction mode: {mode}")


@dataclass
class PageIndex:
    """Everything we need to locate an annotation on a page."""
    lines: List[LineInfo]
    marker_rects: List[Tuple[float, float, float, float]]  # margin line-number boxes
    words: List[Tuple[Any, ...]]  # page.get_text("words") output
    width: float
    has_printed_numbers: bool = False


def _column_of(bbox: Tuple[float, float, float, float], page_width: float) -> int:
    """Classify a line box as left column (0), right column (1) or full width (2)."""
    span = bbox[2] - bbox[0]
    if page_width <= 0:
        return 2
    if span > 0.6 * page_width:
        return 2
    return 0 if (bbox[0] + bbox[2]) / 2.0 < page_width / 2.0 else 1


def _collect_raw_lines(page: fitz.Page) -> Tuple[List[Tuple[Tuple[float, float, float, float], str]],
                                                 List[Tuple[Tuple[float, float, float, float], int]]]:
    """
    Split a page's text lines into body lines and margin line-number candidates.

    A candidate marker is a text line consisting solely of digits.  It is only
    accepted as a printed line number if it sits outside the horizontal extent of
    the body text (i.e. in the margin), which keeps stray in-column numbers such as
    years or equation labels from being mistaken for line numbers.
    """
    raw = _page_get_text(page, "dict")
    body: List[Tuple[Tuple[float, float, float, float], str]] = []
    candidates: List[Tuple[Tuple[float, float, float, float], int]] = []

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue  # not text
        for line in block.get("lines", []):
            txt = "".join(span.get("text", "") for span in line.get("spans", []))
            txt_norm = " ".join(txt.split())
            if not txt_norm:
                continue
            bbox = cast(Tuple[float, float, float, float], tuple(line.get("bbox", [0, 0, 0, 0])))
            if re.fullmatch(r"\d{1,4}", txt_norm):
                candidates.append((bbox, int(txt_norm)))
            else:
                body.append((bbox, txt_norm))

    if not body:
        return body, []

    body_x0 = min(b[0][0] for b in body)
    body_x1 = max(b[0][2] for b in body)
    markers = [
        (bbox, value) for bbox, value in candidates
        if bbox[2] <= body_x0 + 1.0 or bbox[0] >= body_x1 - 1.0
    ]
    return body, markers


def _build_rows(body: List[Tuple[Tuple[float, float, float, float], str]],
                page_width: float) -> List[LineInfo]:
    """
    Merge the raw text lines into visual rows.

    PyMuPDF frequently splits one printed row into several 'lines' (inline maths,
    footnote runs, ragged spans).  Fragments in the same column whose vertical
    extents overlap belong to the same printed row, so they are stitched back
    together in left-to-right order.
    """
    tagged = [(_column_of(bbox, page_width), bbox, text) for bbox, text in body]
    # Order: full-width rows first, then left column, then right column.
    tagged.sort(key=lambda item: (0 if item[0] == 2 else item[0] + 1, item[1][1], item[1][0]))

    rows: List[Tuple[int, List[float], List[Tuple[float, str]]]] = []
    for col, bbox, text in tagged:
        if rows and rows[-1][0] == col:
            prev = rows[-1][1]
            overlap = min(prev[3], bbox[3]) - max(prev[1], bbox[1])
            min_height = max(min(prev[3] - prev[1], bbox[3] - bbox[1]), 1e-6)
            if overlap > 0.5 * min_height:
                prev[0] = min(prev[0], bbox[0])
                prev[1] = min(prev[1], bbox[1])
                prev[2] = max(prev[2], bbox[2])
                prev[3] = max(prev[3], bbox[3])
                rows[-1][2].append((bbox[0], text))
                continue
        rows.append((col, [bbox[0], bbox[1], bbox[2], bbox[3]], [(bbox[0], text)]))

    lines: List[LineInfo] = []
    for idx, (col, bbox, fragments) in enumerate(rows, start=1):
        text = " ".join(frag for _, frag in sorted(fragments, key=lambda f: f[0]))
        lines.append(LineInfo(
            idx=idx,
            bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
            text=" ".join(text.split()),
            column=col,
        ))
    return lines


# How far past the outermost margin marker a column's numbering may be extended.
EXTRAPOLATION_LIMIT = 12


def _assign_pdf_numbers(lines: List[LineInfo],
                        markers: List[Tuple[Tuple[float, float, float, float], int]],
                        page_width: float) -> None:
    """
    Propagate printed margin line numbers onto every row.

    Journals such as A&A print a number every fifth or tenth line.  Each marker is
    anchored to the row beside it, then the rows in between are numbered by
    interpolating between neighbouring anchors (which keeps the numbering monotonic
    and exact at the anchors even when display maths makes the row count drift).
    Rows outside the anchored range are offset from the nearest anchor.
    """
    if not lines or not markers:
        return

    # Anchor each marker to the row it sits beside.  The marker has to be just
    # outside that row horizontally, otherwise a right-margin number would happily
    # attach itself to a row in the left column at the same height.
    gap_limit = max(0.08 * page_width, 24.0)
    anchors: Dict[int, int] = {}
    for mbox, value in markers:
        m_center = (mbox[1] + mbox[3]) / 2.0
        m_height = max(mbox[3] - mbox[1], 1.0)
        best_idx: Optional[int] = None
        best_delta: Optional[float] = None
        for i, ln in enumerate(lines):
            x0, y0, x1, y1 = ln.bbox
            beside_row = (-2.0 <= x0 - mbox[2] <= gap_limit) or (-2.0 <= mbox[0] - x1 <= gap_limit)
            if not beside_row:
                continue
            delta = abs((y0 + y1) / 2.0 - m_center)
            if delta > max(y1 - y0, m_height) * 1.5:
                continue
            if best_delta is None or delta < best_delta:
                best_idx, best_delta = i, delta
        if best_idx is not None and best_idx not in anchors:
            anchors[best_idx] = value

    if not anchors:
        return

    by_column: Dict[int, List[int]] = {}
    for i, ln in enumerate(lines):
        by_column.setdefault(ln.column, []).append(i)

    for col, indices in by_column.items():
        anchored = [(pos, anchors[i]) for pos, i in enumerate(indices) if i in anchors]
        if not anchored:
            continue
        anchored.sort()
        for pos, i in enumerate(indices):
            before = [a for a in anchored if a[0] <= pos]
            after = [a for a in anchored if a[0] >= pos]
            if before and after and before[-1][0] != after[0][0]:
                p0, v0 = before[-1]
                p1, v1 = after[0]
                value = v0 + int(round((pos - p0) * (v1 - v0) / float(p1 - p0)))
            else:
                # Outside the anchored span: step off the nearest anchor, but only
                # for a short way, so headers, footers and captions well away from
                # the numbered body do not acquire invented line numbers.
                p0, v0 = min(anchored, key=lambda a: abs(a[0] - pos))
                if abs(pos - p0) > EXTRAPOLATION_LIMIT:
                    continue
                value = v0 + (pos - p0)
            if value >= 1:
                lines[i].pdf_number = value


def build_page_index(page: fitz.Page) -> PageIndex:
    """Build the row/marker/word index used to place annotations on a page."""
    body, markers = _collect_raw_lines(page)
    width = float(page.rect.width)
    lines = _build_rows(body, width)
    _assign_pdf_numbers(lines, markers, width)
    try:
        words = list(_page_get_text(page, "words") or [])
    except (ValueError, AttributeError):
        words = []  # older PyMuPDF: fall back to clip-based text extraction
    marker_rects = [bbox for bbox, _ in markers]
    return PageIndex(
        lines=lines,
        marker_rects=marker_rects,
        words=words,
        width=width,
        has_printed_numbers=any(ln.pdf_number is not None for ln in lines),
    )


def _rect_from_quads(quads: List[fitz.Quad]) -> fitz.Rect:
    """
    Compute a bounding rectangle that covers all quad points.
    """
    # Union all quad rectangles to cover multi-span highlights.
    rect = None
    for q in quads:
        r = q.rect
        rect = r if rect is None else rect | r
    return rect if rect is not None else fitz.Rect(0, 0, 0, 0)


def _overlap_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    """Length of the overlap between two 1-D intervals."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def _rect_column(rect: fitz.Rect, page_width: float) -> int:
    """Column that an annotation rectangle belongs to."""
    return _column_of((rect.x0, rect.y0, rect.x1, rect.y1), page_width)


def _candidate_lines(lines: List[LineInfo], rect: fitz.Rect, page_width: float) -> List[LineInfo]:
    """
    Restrict the search to rows that could plausibly hold the annotation.

    Without this, a tall highlight in one column also matches rows at the same
    height in the neighbouring column, which is how quoted text and context used to
    come from the wrong half of the page.
    """
    horizontal = [ln for ln in lines if _overlap_1d(rect.x0, rect.x1, ln.bbox[0], ln.bbox[2]) > 0]
    if horizontal:
        return horizontal
    col = _rect_column(rect, page_width)
    same_column = [ln for ln in lines if ln.column == col]
    return same_column or lines


def _best_line_for_rect(lines: List[LineInfo], rect: fitz.Rect,
                        page_width: float = 0.0) -> Optional[LineInfo]:
    """
    Find the line that best matches a rectangle:
    - Prefer maximum vertical overlap (IoU-ish on Y),
    - Break ties with horizontal overlap, then nearest center distance.
    """
    best = None
    best_score = -1.0

    for ln in _candidate_lines(lines, rect, page_width):
        x0, y0, x1, y1 = ln.bbox

        # Score vertical overlap first so we align to the right text row.
        vy = _overlap_1d(rect.y0, rect.y1, y0, y1)
        denom = max(rect.y1 - rect.y0, y1 - y0, 1e-6)
        vy_iou = vy / denom  # normalized vertical overlap

        # Horizontal overlap helps separate adjacent columns.
        hx = _overlap_1d(rect.x0, rect.x1, x0, x1)
        denomx = max(rect.x1 - rect.x0, x1 - x0, 1e-6)
        hx_iou = hx / denomx

        # score: prioritize vertical overlap, then horizontal
        score = vy_iou * 0.8 + hx_iou * 0.2

        if score > best_score:
            best_score = score
            best = ln

    return best


def _line_range_for_rect(lines: List[LineInfo], rect: fitz.Rect,
                         page_width: float = 0.0) -> Tuple[Optional[LineInfo], Optional[LineInfo]]:
    """
    Return the first and last rows (top to bottom) that the rect covers, staying
    within the column the annotation actually lives in.
    """
    candidates = _candidate_lines(lines, rect, page_width)
    rect_height = rect.y1 - rect.y0

    def covers(ln: LineInfo) -> bool:
        """Ignore the sliver of the neighbouring row that a highlight box usually
        clips: without a threshold every single-line highlight is reported as
        spanning two lines."""
        overlap = _overlap_1d(rect.y0, rect.y1, ln.bbox[1], ln.bbox[3])
        height = max(min(ln.bbox[3] - ln.bbox[1], rect_height), 1e-6)
        return overlap >= 0.35 * height

    overlapping = [ln for ln in candidates if covers(ln)]
    if not overlapping:
        overlapping = [
            ln for ln in candidates
            if _overlap_1d(rect.y0, rect.y1, ln.bbox[1], ln.bbox[3]) > 0
        ]
    if not overlapping:
        best = _best_line_for_rect(lines, rect, page_width)
        return best, best
    overlapping.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))
    return overlapping[0], overlapping[-1]


def _annotation_type(annot: fitz.Annot) -> str:
    """Normalize annotation subtype to a friendly label."""
    sub = (annot.type[1] if isinstance(annot.type, tuple) else str(annot.type)) or ""
    sub = sub.upper()
    # Map PyMuPDF subtype codes to human readable tokens.
    mapping = {
        "TEXT": "Text",
        "HIGHLIGHT": "Highlight",
        "UNDERLINE": "Underline",
        "SQUIGGLY": "Squiggly",
        "STRIKEOUT": "Strikeout",
        "FREETEXT": "FreeText",
        "INK": "Ink",
        "STAMP": "Stamp",
        "POLYGON": "Polygon",
        "POLYLINE": "Polyline",
        "SQUARE": "Square",
        "CIRCLE": "Circle",
        "LINE": "Line",
        "CARETS": "Caret",
        "FILEATTACH": "FileAttachment",
        "REDACT": "Redact",
    }
    return mapping.get(sub, sub.title() or "Unknown")


# Boilerplate labels that viewers write into /Subj when the reviewer left no note.
# Treating them as comment text turns a plain deletion into 'Replace "x" with
# "Cross-Out"'.
GENERIC_SUBJECTS = {
    "cross-out", "crossout", "highlight", "underline", "squiggly",
    "sticky note", "note", "comment", "comment on text", "text box",
    "inserted text", "replace text", "replacement text", "callout",
    "typewriter", "pencil", "drawing", "attachment", "stamp",
}


def _extract_popup_text(annot: fitz.Annot) -> Optional[str]:
    """
    Get the comment / popup content for the annotation if present.
    In PyMuPDF: annot.info.get('content') usually holds the text.
    """
    # Favor content, but fall back to subject for old-style PDFs.
    info = annot.info or {}
    raw = info.get("content")
    if not raw:
        subject = " ".join(str(info.get("subject") or "").split())
        raw = "" if subject.lower() in GENERIC_SUBJECTS else subject
    if not raw:
        return None
    txt = " ".join(str(raw).split())
    return txt if txt else None


def _extract_author(annot: fitz.Annot) -> Optional[str]:
    """Pull a cleaned author name from annotation metadata when available."""
    info = annot.info or {}
    author = info.get("title") or info.get("name")
    if not author:
        return None
    author = " ".join(str(author).split())
    return author if author else None


def _strip_margin_numbers(text: str) -> str:
    """
    Remove standalone page/line numbers that often get captured at the edges of highlights.
    Only trims numeric tokens at the boundaries so inline numeric content is preserved.
    """

    def is_margin_number(token: str) -> bool:
        stripped = token.strip("()[]:;,.")
        if not stripped:
            return False
        if stripped.isdigit():
            return True
        if "-" in stripped:
            parts = stripped.split("-")
            if all(part.isdigit() for part in parts if part):
                return True
        return False

    tokens = text.split()
    start = 0
    end = len(tokens)

    while start < end and is_margin_number(tokens[start]):
        start += 1
    while end > start and is_margin_number(tokens[end - 1]):
        end -= 1

    cleaned = tokens[start:end]
    return " ".join(cleaned)


def _normalize_snippet(text: str) -> str:
    """
    Normalize raw text extracted from highlight regions:
    - collapse line breaks,
    - stitch hyphenated line breaks,
    - strip stray margin numbers per line and at boundaries.
    """
    if not text:
        return ""
    cleaned = text.replace("\u00ad", "")  # soft hyphen
    cleaned = cleaned.replace("\r\n", "\n")
    # Drop standalone line/page numbers that sit on their own lines.
    cleaned = re.sub(r"^\s*\d{1,4}\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", cleaned)
    # Handle hyphenated breaks that had a numeric line number in between.
    cleaned = re.sub(r"(\w)-\s*\n\s*\d{1,4}\s*\n\s*(\w)", r"\1\2", cleaned)

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    filtered: List[str] = []
    for line in lines:
        if re.fullmatch(r"\d{1,4}", line):
            continue
        filtered.append(line)

    segments: List[str] = []
    carry: Optional[str] = None
    pending_symbols: List[str] = []
    for line in filtered:
        if carry is not None:
            if re.fullmatch(r"[^\w]+", line):
                pending_symbols.append(line)
                continue
            line = carry + line
            carry = None
        if line.endswith("-"):
            carry = line[:-1]
            continue
        if re.fullmatch(r"[^\w]+", line):
            segments.append(line)
            continue
        segments.append(line)
        if pending_symbols:
            segments.extend(pending_symbols)
            pending_symbols.clear()
    if carry:
        segments.append(carry)
    if pending_symbols:
        segments.extend(pending_symbols)

    cleaned = " ".join(segments)
    cleaned = " ".join(cleaned.split())
    cleaned = _strip_margin_numbers(cleaned)
    return cleaned


def _word_in_rect(word: Tuple[Any, ...], rect: fitz.Rect, fraction: float = 0.5) -> bool:
    """True when at least `fraction` of the word's box lies inside rect."""
    wr = fitz.Rect(word[0], word[1], word[2], word[3])
    area = abs(wr.get_area())
    if area <= 0:
        return False
    inter = wr & rect
    if inter.is_empty:
        return False
    return abs(inter.get_area()) >= fraction * area


def _clean_word_run(words: List[str]) -> str:
    """Join extracted words back into a sentence, healing hyphenated line breaks."""
    text = " ".join(words)
    text = text.replace("­", "")  # soft hyphen
    # A hyphen followed by whitespace is a line-break hyphen; stitch the word.
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    text = " ".join(text.split())
    return _strip_margin_numbers(text)


def _chars_in_quads(page: fitz.Page, quads: List[fitz.Quad]) -> str:
    """Text of the individual glyphs whose centres fall inside the given quads."""
    try:
        raw = _page_get_text(page, "rawdict")
    except (ValueError, AttributeError):
        return ""

    picked: List[Tuple[int, int, int, int, str]] = []
    for b_i, block in enumerate(raw.get("blocks", [])):
        if block.get("type") != 0:
            continue
        for l_i, line in enumerate(block.get("lines", [])):
            for s_i, span in enumerate(line.get("spans", [])):
                for c_i, ch in enumerate(span.get("chars", [])):
                    bbox = ch.get("bbox")
                    if not bbox:
                        continue
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0
                    if any(fitz.Point(cx, cy) in q.rect for q in quads):
                        picked.append((b_i, l_i, s_i, c_i, ch.get("c", "")))
    picked.sort()
    return " ".join("".join(c for *_, c in picked).split())


def _extract_quoted_text_for_quads(page: fitz.Page, quads: List[fitz.Quad],
                                   index: Optional[PageIndex] = None) -> str:
    """
    For highlight/underline/etc., extract the text under each quad.

    Word boxes are used rather than a raw clip of the region: clipping returns the
    spans in storage order, which interleaves inline maths with the surrounding
    prose and produces scrambled quotes.  Selecting whole words and re-sorting them
    into reading order keeps the quote readable, and margin line numbers swept up by
    the highlight are dropped.
    """
    if index is not None and index.words:
        marker_rects = [fitz.Rect(*mr) for mr in index.marker_rects]
        # Half a word inside the highlight means the word was highlighted.
        selected: Dict[Tuple[int, int, int], Tuple[Any, ...]] = {}
        for q in quads:
            r = q.rect
            for w in index.words:
                if any(_word_in_rect(w, mr, fraction=0.5) for mr in marker_rects):
                    continue  # printed margin line number, not part of the quote
                if _word_in_rect(w, r):
                    selected[(w[5], w[6], w[7])] = w
        if selected:
            cleaned = _clean_word_run([selected[k][4] for k in sorted(selected)])
            if cleaned:
                return cleaned

        # No whole word qualified, so the mark covers part of one token - a single
        # letter of a word, or a fragment of run-together maths.  Fall back to the
        # characters actually under the mark rather than dropping the quote.
        partial = _chars_in_quads(page, quads)
        if partial:
            return partial

    # Fallback: clip the region and normalize whatever comes back.
    raw_snippets = []
    for q in quads:
        t = _page_get_text(page, "text", clip=q.rect)  # raw text within the clip
        if not t:
            continue
        t = t.strip()
        if t:
            raw_snippets.append(t)
    # Deduplicate while keeping order
    seen = set()
    ordered_snippets: List[str] = []
    for snippet in raw_snippets:
        if snippet not in seen:
            ordered_snippets.append(snippet)
            seen.add(snippet)
    return _normalize_snippet("\n".join(ordered_snippets))


def _quads_from_annot(annot: fitz.Annot) -> List[fitz.Quad]:
    """
    Return a list of fitz.Quad for annotation if it has vertices (highlight, etc.).
    """
    quads = []
    try:
        v = annot.vertices
        if not v:
            return []
        # Vertices arrive flat; regroup them in sets of four for each quad.
        pts = [fitz.Point(p) for p in v]
        for i in range(0, len(pts), 4):
            quad = fitz.Quad(pts[i], pts[i + 1], pts[i + 2], pts[i + 3])
            quads.append(quad)
    except Exception:
        pass
    return quads


def _merge_strikeout_replacements(records: List[AnnotRecord]) -> List[AnnotRecord]:
    """
    Combine Strikeout + adjacent Text/Caret/FreeText pairs on the same page into a
    single 'Replace' record.  Two annotations are considered paired when they share
    the same page and their vertical centres are within two line-heights of each other.
    """
    used: set = set()
    merged: List[AnnotRecord] = []

    for i, rec in enumerate(records):
        if i in used:
            continue
        if rec.type != "Strikeout":
            merged.append(rec)
            continue

        rec_y_center = (rec.bbox[1] + rec.bbox[3]) / 2.0
        line_height = max(rec.bbox[3] - rec.bbox[1], 12.0)

        partner_idx = None
        for j, other in enumerate(records):
            if j in used or j == i:
                continue
            if other.page != rec.page:
                continue
            if other.type not in {"Text", "Caret", "FreeText"}:
                continue
            other_y_center = (other.bbox[1] + other.bbox[3]) / 2.0
            if abs(rec_y_center - other_y_center) <= line_height * 2:
                partner_idx = j
                break

        if partner_idx is not None:
            partner = records[partner_idx]
            used.add(i)
            used.add(partner_idx)
            replacement_text = partner.comment_text or partner.quoted_text
            merged.append(AnnotRecord(
                page=rec.page,
                type="Replace",
                author=rec.author or partner.author,
                comment_text=replacement_text,
                quoted_text=rec.quoted_text,
                line_number=rec.line_number,
                line_number_end=rec.line_number_end,
                context_line_text=rec.context_line_text,
                bbox=rec.bbox,
            ))
        else:
            merged.append(rec)

    return merged


# Annotation subtypes that carry no reviewer comment: embedded media, form fields,
# hyperlinks and popup shells.  Papers with embedded animations or figure hyperlinks
# otherwise produce a long tail of empty rows.
NON_COMMENT_SUBTYPES = {
    "SCREEN", "WIDGET", "LINK", "POPUP", "MOVIE", "SOUND",
    "PRINTERMARK", "TRAPNET", "WATERMARK", "3D", "RICHMEDIA",
}

MARKUP_TYPES = {"Highlight", "Underline", "Strikeout", "Squiggly"}


def _raw_subtype(annot: fitz.Annot) -> str:
    """Uppercased raw annotation subtype token."""
    sub = annot.type[1] if isinstance(annot.type, tuple) else str(annot.type)
    return (sub or "").upper()


def extract_annotations(doc: fitz.Document, include_all: bool = False) -> List[AnnotRecord]:
    """Walk every page in the document and collect normalized annotation metadata."""
    records: List[AnnotRecord] = []

    for pno in range(doc.page_count):
        page = doc.load_page(pno)
        index = build_page_index(page)
        lines = index.lines

        # Walk every annotation on the page and capture its metadata.
        annot = page.first_annot
        while annot:
            current = annot
            annot = annot.next

            if not include_all and _raw_subtype(current) in NON_COMMENT_SUBTYPES:
                continue

            a_type = _annotation_type(current)
            author = _extract_author(current)
            comment = _extract_popup_text(current)

            quoted_text = None
            rect = current.rect

            # For highlight-style annots, use quads to both locate and extract the quoted text
            if a_type in MARKUP_TYPES:
                quads = _quads_from_annot(current)
                if quads:
                    rect = _rect_from_quads(quads)
                    quoted_text = _extract_quoted_text_for_quads(page, quads, index) or None
                else:
                    # fallback to rect clip
                    qt = _page_get_text(page, "text", clip=rect)
                    quoted_text = _normalize_snippet(qt) or None if qt else None

            if not include_all and not comment and not quoted_text and a_type not in MARKUP_TYPES:
                continue  # nothing a referee wrote, and nothing highlighted

            # Find the range of lines covered by the annotation rectangle
            if lines:
                first_line, last_line = _line_range_for_rect(lines, rect, index.width)
            else:
                first_line = last_line = None

            # Never mix printed line numbers with our own row ordinals: on a page
            # that prints them, an unnumbered row reports no line at all.
            def line_number_of(ln: Optional[LineInfo]) -> Optional[int]:
                if ln is None:
                    return None
                if ln.pdf_number is not None:
                    return ln.pdf_number
                return None if index.has_printed_numbers else ln.idx

            line_num = line_number_of(first_line)
            line_num_end = line_number_of(last_line) if last_line is not first_line else line_num
            if line_num is None:
                line_num = line_num_end
            elif line_num_end is None:
                line_num_end = line_num
            if line_num is not None and line_num_end is not None and line_num_end < line_num:
                line_num, line_num_end = line_num_end, line_num
            context_text = first_line.text if first_line else None

            rec = AnnotRecord(
                page=pno + 1,
                type=a_type,
                author=author,
                comment_text=comment,
                quoted_text=quoted_text,
                line_number=line_num,
                line_number_end=line_num_end,
                context_line_text=context_text,
                bbox=(float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)),
            )
            records.append(rec)

    return _merge_strikeout_replacements(records)


def write_csv(path: str, records: List[AnnotRecord]) -> None:
    """Write annotation records to a CSV file with a consistent column order."""
    fieldnames = [
        "page",
        "type",
        "author",
        "comment_text",
        "quoted_text",
        "line_number",
        "line_number_end",
        "context_line_text",
        "bbox",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row = asdict(r)
            # pretty-print bbox
            row["bbox"] = ",".join(f"{v:.2f}" for v in r.bbox)
            # CSV library handles quoting automatically here.
            writer.writerow(row)


def write_json(path: str, records: List[AnnotRecord]) -> None:
    """Serialize annotation records as JSON to the given path."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f, ensure_ascii=False, indent=2)


def _quote_for_display(text: str) -> str:
    """Return a deterministic single-quoted version of the provided snippet."""
    # Quote text in a stable way for single-line referee bullets.
    sanitized = text.replace('"', "'")
    return f'"{sanitized}"'


def _report_line_for_record(record: AnnotRecord) -> str:
    """Format an annotation as a one-line referee-style summary."""
    location_parts: List[str] = []
    if record.page is not None:
        location_parts.append(f"Page {record.page}")
    if record.line_number is not None:
        end = record.line_number_end
        if end is not None and end != record.line_number:
            location_parts.append(f"lines {record.line_number}-{end}")
        else:
            location_parts.append(f"line {record.line_number}")
    location = ", ".join(location_parts)

    def normalize(text: Optional[str]) -> str:
        return " ".join(text.split()) if text else ""

    comment = normalize(record.comment_text)
    quote = normalize(record.quoted_text)
    context = normalize(record.context_line_text)

    quote_display = _quote_for_display(quote) if quote else ""
    annot_type = record.type or "Annotation"

    body: str
    if annot_type == "Replace":
        if quote and comment:
            body = f"Replace {quote_display} with {_quote_for_display(comment)}"
        elif quote:
            body = f"Remove {quote_display}"
        elif comment:
            body = comment
        else:
            body = "(No annotation text)"
    elif annot_type == "Strikeout" and quote:
        if comment:
            body = f"Replace {quote_display} with {_quote_for_display(comment)}"
        else:
            body = f"Remove {quote_display}"
    elif annot_type == "Highlight":
        if comment:
            body = comment
            if quote and quote_display not in comment:
                body = f"{body} (Quote: {quote_display})"
        elif quote:
            body = quote
        elif context:
            body = context
        else:
            body = "(No annotation text)"
    elif annot_type == "Underline" and quote:
        body = f"Underline {quote_display}"
        if comment:
            body = f"{body}: {comment}"
    elif annot_type == "Squiggly" and quote:
        body = f"Reconsider {quote_display}"
        if comment:
            body = f"{body}: {comment}"
    elif annot_type == "Manual":
        body = comment or context or "(No annotation text)"
    elif annot_type == "Caret":
        if comment:
            body = f"Insert {_quote_for_display(comment)}"
            if quote:
                body = f"{body} (Context: {quote_display})"
        elif quote:
            body = f"Insert {quote_display}"
        elif context:
            body = f"Insert text near: {context}"
        else:
            body = "Insert text"
    elif annot_type in {"Text", "FreeText"}:
        body = comment or context or "(No annotation text)"
    else:
        if comment and quote:
            body = f"{annot_type}: {comment} (Quote: {quote_display})"
        elif comment:
            body = f"{annot_type}: {comment}" if annot_type else comment
        elif quote:
            body = f"{annot_type}: {quote_display}" if annot_type else quote_display
        elif context:
            body = context
        else:
            body = "(No annotation text)"

    body = body.strip()

    return f"{location}: {body}" if location else body


def write_text_report(path: Optional[str], records: List[AnnotRecord]) -> None:
    """Emit a plain-text report where each annotation occupies its own paragraph."""
    # Collapse each annotation into a single referee-style line.
    lines = [_report_line_for_record(r) for r in records]

    if path:
        with open(path, "w", encoding="utf-8") as f:
            if lines:
                f.write("\n\n".join(lines))
                f.write("\n")
    else:
        for idx, line in enumerate(lines):
            if idx:
                sys.stdout.write("\n")
            sys.stdout.write(f"{line}\n")


def _split_manual_blocks(text: str) -> List[List[str]]:
    """Break free-form manual comments into paragraph blocks separated by blank lines."""
    blocks: List[List[str]] = []
    current: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def load_manual_comments(paths: List[str]) -> List[AnnotRecord]:
    """Load manual annotations from external text files and adapt them to AnnotRecord."""
    manual_records: List[AnnotRecord] = []
    pattern = re.compile(r"^Page\s+(\d+)(?:\s*,?\s*line\s+(\d+))?\s*:\s*(.*)$", re.IGNORECASE)

    for manual_path in paths:
        path = Path(manual_path)
        try:
            content = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            print(f"Warning: manual comment file not found: {manual_path}", file=sys.stderr)
            continue
        except OSError as exc:
            print(f"Warning: could not read manual comment file {manual_path}: {exc}", file=sys.stderr)
            continue

        for block in _split_manual_blocks(content):
            if not block:
                continue

            first = block[0].strip()
            page: Optional[int] = None
            line_number: Optional[int] = None
            body_parts: List[str]

            match = pattern.match(first)
            if match:
                page = int(match.group(1))
                if match.group(2):
                    line_number = int(match.group(2))
                first_body = match.group(3).strip()
                remaining = block[1:]
                if first_body:
                    body_parts = [first_body, *remaining]
                else:
                    body_parts = remaining
            else:
                body_parts = block

            comment_text = " ".join(part.strip() for part in body_parts if part.strip())
            if not comment_text:
                continue

            manual_records.append(
                AnnotRecord(
                    page=page,
                    type="Manual",
                    author=None,
                    comment_text=comment_text,
                    quoted_text=None,
                    line_number=line_number,
                    line_number_end=line_number,
                    context_line_text=comment_text,
                    bbox=(0.0, 0.0, 0.0, 0.0),
                )
            )

    return manual_records


def _auto_output_path(pdf_path: str, kind: str) -> Path:
    """Derive a default output path next to the PDF for the requested format."""
    pdf = Path(pdf_path)
    stem = pdf.stem or "output"
    if kind == "json":
        filename = f"{stem}_comments.json"
    elif kind == "text":
        filename = f"{stem}_report.txt"
    else:
        filename = f"{stem}_comments.csv"
    return pdf.with_name(filename)


def main():
    """Parse CLI arguments and orchestrate extraction plus output generation."""
    usage_examples = textwrap.dedent(
        """\
        Examples:
          python extract_pdf_comments.py input.pdf -o comments.csv
          python extract_pdf_comments.py input.pdf --json -o comments.json
          python extract_pdf_comments.py input.pdf --text-report -o report.txt
          python extract_pdf_comments.py input.pdf --text-report --manual-text notes.txt
          python extract_pdf_comments.py input.pdf > comments.csv
        """
    )

    ap = argparse.ArgumentParser(
        description="Extract PDF comments / annotations with line numbers and locations.",
        epilog=usage_examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("pdf", help="Input PDF file")
    ap.add_argument("-o", "--output", help="Output file path (default: stdout CSV)", default=None)
    ap.add_argument(
        "--manual-text",
        metavar="PATH",
        action="append",
        default=[],
        help="Add manual comments from text files; repeat to include multiple files."
        " Each block separated by blank lines becomes a manual annotation.",
    )
    ap.add_argument(
        "--all-annots",
        action="store_true",
        help="Keep every annotation, including embedded media, form fields, links"
        " and other objects that carry no reviewer comment (skipped by default).",
    )
    format_group = ap.add_mutually_exclusive_group()
    format_group.add_argument("--json", action="store_true", help="Write JSON instead of CSV")
    format_group.add_argument(
        "--text-report",
        action="store_true",
        help="Write a plain-text report with one annotation per line",
    )
    args = ap.parse_args()

    doc = fitz.open(args.pdf)
    pdf_records = extract_annotations(doc, include_all=args.all_annots)

    manual_records: List[AnnotRecord] = []
    if args.manual_text:
        manual_records = load_manual_comments(args.manual_text)

    records = manual_records + pdf_records

    if args.text_report:
        if args.output:
            write_text_report(args.output, records)
        else:
            auto_path = _auto_output_path(args.pdf, "text")
            write_text_report(str(auto_path), records)
            print(f"No output specified; wrote text report to {auto_path}")
        return

    if args.json:
        payload = [asdict(r) for r in records]
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        else:
            auto_path = _auto_output_path(args.pdf, "json")
            with open(auto_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"No output specified; wrote JSON to {auto_path}")
        return

    if args.output:
        write_csv(args.output, records)
        return

    auto_path = _auto_output_path(args.pdf, "csv")
    write_csv(str(auto_path), records)
    print(f"No output specified; wrote CSV to {auto_path}")


if __name__ == "__main__":
    main()
