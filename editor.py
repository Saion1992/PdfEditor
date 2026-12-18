"""Layout-preserving PDF text editor for card-style pages.

Handles pages that are a full-page picture (with or without loose text on top)
by reading the page as cards + paragraphs, then redrawing the cards and setting
the text as real vector text. Pages with no picture are edited in place.
Untouched pages are never rewritten. A page is committed only if every check
passes; otherwise it is left as it was and the reason is reported.

Needs: pymupdf, numpy, opencv-python-headless, pydantic, and the `tesseract` binary.
"""
from __future__ import annotations

import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
import pymupdf as fitz

from models import EditPlan


@dataclass
class Config:
    ocr_language: str = "eng"
    dpi: int = 300
    line_height: float = 1.28        # preferred, multiple of font size
    min_line_height: float = 1.18    # tightest allowed when space runs out
    min_delta_ratio: float = 0.8     # may shrink a requested size increase to this share
    corner_radius_pt: float = 9.0
    right_padding_pt: float = 13.0
    fonts: dict = field(default_factory=lambda: {
        (False, False): "helv", (True, False): "hebo",
        (False, True): "heit", (True, True): "hebi"})


class EditError(RuntimeError):
    pass


@dataclass
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    line: tuple
    bold: bool = False
    italic: bool = False
    color: tuple = (0, 0, 0)


@dataclass
class Line:
    words: list

    x0 = property(lambda s: min(w.x0 for w in s.words))
    x1 = property(lambda s: max(w.x1 for w in s.words))
    y0 = property(lambda s: min(w.y0 for w in s.words))
    y1 = property(lambda s: max(w.y1 for w in s.words))
    text = property(lambda s: " ".join(w.text for w in s.words))


@dataclass
class Paragraph:
    lines: list
    role: str = "body"      # body | heading | label
    size: float = 0.0       # points
    baseline: float = 0.0   # pixels, first line
    leading: float = 0.0    # pixels
    justified: bool = False
    words: list = field(default_factory=list)


@dataclass
class Card:
    box: tuple              # x0, y0, x1, y1 in pixels
    fill: tuple
    border: tuple | None
    paragraphs: list = field(default_factory=list)
    pills: list = field(default_factory=list)   # (box, fill)
    icons: list = field(default_factory=list)   # (box)


# ------------------------------------------------------------ text helpers

_PUNCT = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def _key(token: str) -> str:
    return token.translate(_PUNCT).casefold()


def find_tokens(words: list, target: str) -> list[int]:
    """Start indexes of `target` in `words`, matching whole words only.

    Trailing punctuation on the last word is allowed, so "he" finds "he," but
    never the "he" inside "the".
    """
    want = [_key(t) for t in target.split()]
    have = [_key(w.text) for w in words]
    hits = []
    for i in range(len(have) - len(want) + 1):
        window = have[i:i + len(want)]
        if window[:-1] == want[:-1] and re.fullmatch(
                re.escape(want[-1]) + r"[^\w]*", window[-1]):
            hits.append(i)
    return hits


def replace_words(words: list, start: int, target: str, replacement: str) -> list:
    n = len(target.split())
    old = words[start:start + n]
    tail = old[-1].text[len(target.split()[-1]):]
    new = replacement.split()
    if new and tail and not new[-1].endswith(tail):
        new[-1] += tail
    out = [Word(t, 0, 0, 0, 0, old[0].line,
                old[min(i, n - 1)].bold, old[min(i, n - 1)].italic, old[0].color)
           for i, t in enumerate(new)]
    return words[:start] + out + words[start + n:]


# ------------------------------------------------------------ page reading

def render(page, cfg) -> np.ndarray:
    pix = page.get_pixmap(dpi=cfg.dpi, colorspace=fitz.csRGB, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def dominant(pixels: np.ndarray) -> tuple:
    flat = pixels.reshape(-1, 3)
    packed = (flat[:, 0].astype(np.int32) << 16) | (flat[:, 1].astype(np.int32) << 8) | flat[:, 2]
    v = int(np.bincount(packed).argmax())
    return (v >> 16, (v >> 8) & 255, v & 255)


def near(img, color, tol=2) -> np.ndarray:
    return (np.abs(img.astype(np.int16) - np.array(color, np.int16)).max(axis=2) <= tol)


def detect_cards(img: np.ndarray, cfg) -> list[Card]:
    """Large flat-coloured boxes that differ from the page background."""
    h, w = img.shape[:2]
    bg = dominant(img)
    small = img[::4, ::4]
    colors = Counter(map(tuple, small.reshape(-1, 3)))
    found = []
    for color, count in colors.most_common(24):
        color = tuple(int(c) for c in color)
        if count < small.shape[0] * small.shape[1] * 0.01 or max(
                abs(a - b) for a, b in zip(color, bg)) < 3:
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            near(img, color, 1).astype(np.uint8), 8)
        for i in range(1, n):
            x, y, cw, ch, _area = stats[i]
            if not (0.5 * w <= cw <= 0.95 * w and ch >= 0.04 * h):
                continue
            comp = labels[y:y + ch, x:x + cw] == i
            any_row = comp.any(axis=1)
            first = np.where(any_row, comp.argmax(axis=1), 0)
            last = np.where(any_row, cw - 1 - comp[:, ::-1].argmax(axis=1), 0)
            extent = np.where(any_row, last - first + 1, 0)
            # Full-width rows only: ignores stray patches touching a card.
            core = np.flatnonzero(extent >= 0.975 * np.percentile(extent[any_row], 90))
            if len(core) < 0.04 * h:
                continue
            left = int(np.median(first[core]))
            right = int(np.median(last[core]))
            pad = int(3 * cfg.dpi / 300)
            box = (x + left, y + max(core[0] - pad, 0),
                   x + right + 1, y + min(core[-1] + pad + 1, ch))
            border = None
            mid = (box[1] + box[3]) // 2
            for dx in range(1, 6):
                px = tuple(int(c) for c in img[mid, box[0] - dx])
                if max(abs(a - b) for a, b in zip(px, bg)) > 3:
                    border = px
                    break
            found.append(Card(box, color, border))
    found.sort(key=lambda c: c.box[1])
    cards = []
    for c in found:          # drop boxes nested in or duplicating another
        if not cards or c.box[1] >= cards[-1].box[3] - 0.01 * h:
            cards.append(c)
    return cards


def detect_parts(img, card, cfg):
    """Nested pills and round icons inside a card."""
    x0, y0, x1, y1 = card.box
    crop = img[y0:y1, x0:x1]
    fg = (~near(crop, card.fill, 6)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    k = cfg.dpi / 72
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        box = (x0 + x, y0 + y, x0 + x + w, y0 + y + h)
        if x <= 2 or y <= 2 or x + w >= x1 - x0 - 2 or y + h >= y1 - y0 - 2:
            continue
        if w > 6 * h and h > 12 * k and area > 0.6 * w * h:
            card.pills.append((box, dominant(img[box[1]:box[3], box[0]:box[2]])))
        elif 12 * k <= w <= 40 * k and 0.85 <= w / h <= 1.18 and area > 0.5 * w * h:
            card.icons.append(box)


def ocr_pass(img: np.ndarray, cfg, scale) -> list[Word]:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if np.median(gray) < 128:
        gray = 255 - gray
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    png = cv2.imencode(".png", gray)[1].tobytes()
    run = subprocess.run(
        [os.getenv("TESSERACT_CMD") or "tesseract", "stdin", "stdout", "-l", cfg.ocr_language, "--psm", "6",
         "--dpi", str(cfg.dpi * scale), "tsv"], input=png, capture_output=True, check=True)
    words = []
    for row in run.stdout.decode().splitlines()[1:]:
        f = row.split("\t")
        if len(f) < 12 or f[0] != "5" or not f[11].strip() or float(f[10]) < 30:
            continue
        x, y, w, h = (int(v) / scale for v in f[6:10])
        word = Word(f[11].strip(), x, y, x + w, y + h, tuple(f[1:5]))
        word.conf = float(f[10])
        words.append(word)
    return words


def ocr(img: np.ndarray, cfg) -> list[Word]:
    """Read at two scales. Words the passes disagree on are marked for review."""
    words, other = ocr_pass(img, cfg, 2), ocr_pass(img, cfg, 3)
    for w in words:
        cx, cy = (w.x0 + w.x1) / 2, (w.y0 + w.y1) / 2
        match = next((o for o in other if o.x0 <= cx <= o.x1 and o.y0 <= cy <= o.y1), None)
        if match is None or match.text != w.text:
            alternative = match.text if match else None
            if match and match.conf > w.conf:
                w.text, alternative = match.text, w.text
            w.doubt = alternative or "(not seen on second pass)"
        elif w.conf < 75:
            w.doubt = "(low confidence)"
    return words


def native_lines(page, cfg) -> list[list[Word]]:
    """Real (non-picture) text on the page. This is exact, so it beats OCR."""
    k, out = cfg.dpi / 72, []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            words = []
            for x0, y0, x1, y1, text, *_ in page.get_text("words", clip=line["bbox"]):
                span = line["spans"][0]
                words.append(Word(text, x0 * k, y0 * k, x1 * k, y1 * k, (),
                                  "Bold" in span["font"], bool(span["flags"] & 2),
                                  tuple(fitz.sRGB_to_rgb(span["color"]))))
            if words:
                out.append(words)
    return out


def merge_native(words: list, natives: list) -> tuple[list, list]:
    """Swap OCR words for real text wherever real text sits on top of them."""
    used = []
    for line in natives:
        mid = float(np.median([(w.y0 + w.y1) / 2 for w in line]))
        covered = [w for w in words if abs((w.y0 + w.y1) / 2 - mid) < 0.6 * (w.y1 - w.y0)]
        if not covered:
            continue
        for w in line:      # match the OCR box convention (ink, not font box)
            w.line = covered[0].line
            h = w.y1 - w.y0
            w.y0, w.y1 = w.y0 + 0.18 * h, w.y1 - 0.22 * h
        words = [w for w in words if w not in covered] + line
        used.append(line)
    return words, used


def read_words(img, card, cfg) -> list[Word]:
    """OCR one card, with icons blanked and pills read separately."""
    x0, y0, x1, y1 = card.box
    work = img.copy()
    for (a, b, c, d) in card.icons:
        work[b:d, a:c] = card.fill
    for (a, b, c, d), _ in card.pills:
        work[b:d, a:c] = card.fill
    m = 8
    regions = [((x0 + m, y0 + m, x1 - m, y1 - m), work, None)]
    regions += [((a + (d - b) // 2, b + 3, c - (d - b) // 2, d - 3), img, i)
                for i, ((a, b, c, d), _) in enumerate(card.pills)]
    words = []
    for (a, b, c, d), source, pill in regions:
        for w in ocr(source[b:d, a:c], cfg):
            w.x0, w.x1, w.y0, w.y1 = w.x0 + a, w.x1 + a, w.y0 + b, w.y1 + b
            if pill is not None:
                w.line = ("pill", pill) + w.line
            words.append(w)
    return words


def style_word(img, word, fill, cfg):
    """Find weight, slant and colour by comparing against rendered candidates."""
    a, b, c, d = (int(round(v)) for v in (word.x0, word.y0, word.x1, word.y1))
    crop = img[b:d, a:c].astype(np.float32)
    diff = np.abs(crop - np.array(fill, np.float32)).sum(axis=2)
    if diff.size == 0 or diff.max() < 30:
        return
    strong = crop[diff >= np.percentile(diff, 90)]
    word.color = tuple(int(v) for v in np.median(strong, axis=0))
    observed = diff / diff.max()
    scores, density = {}, {}
    for style, name in cfg.fonts.items():
        font = fitz.Font(name)
        doc = fitz.open()
        width = font.text_length(word.text, 100)
        page = doc.new_page(width=width + 10, height=160)
        tw = fitz.TextWriter(page.rect)
        tw.append((5, 115), word.text, font=font, fontsize=100)
        tw.write_text(page)
        pix = page.get_pixmap(colorspace=fitz.csGRAY)
        ink = 255 - np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        ys, xs = np.nonzero(ink > 40)
        doc.close()
        if len(xs) == 0:
            continue
        cand = cv2.resize(ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1],
                          (observed.shape[1], observed.shape[0]),
                          interpolation=cv2.INTER_AREA) / 255.0
        scores[style] = float(np.corrcoef(cand.ravel(), observed.ravel())[0, 1])
        density[style] = float(cand.mean())
    if len(scores) < 4:
        return
    word.italic = max(scores[(False, True)], scores[(True, True)]) > \
        max(scores[(False, False)], scores[(True, False)]) + 0.04
    regular, bold = density[(False, word.italic)], density[(True, word.italic)]
    word.weight = (float(observed.mean()) - regular) / max(bold - regular, 1e-6)
    word.bold = word.weight > 0.6 and \
        scores[(True, word.italic)] > scores[(False, word.italic)] - 0.02


def smooth_styles(words: list):
    """A lone lowercase word styled unlike both neighbours is a detection slip."""
    for i, w in enumerate(words):
        around = words[max(i - 1, 0):i] + words[i + 1:i + 2]
        if around and w.text.islower() and all(
                (n.bold, n.italic) != (w.bold, w.italic) for n in around):
            like = next((n for n in around if n.text.islower()), around[0])
            w.bold, w.italic = like.bold, like.italic


def fit_size(line: Line, cfg) -> float:
    natural = sum(fitz.Font(cfg.fonts[(w.bold, w.italic)]).text_length(w.text + " ", 1)
                  for w in line.words) - fitz.Font("helv").text_length(" ", 1)
    return (line.x1 - line.x0) / natural * 72 / cfg.dpi


def baseline_of(line: Line) -> float:
    flat = [w.y1 for w in line.words if not set("gjpqy,;()[]_/") & set(w.text)]
    return float(np.median(flat or [w.y1 for w in line.words]))


def build_paragraphs(words: list, cfg) -> list[Paragraph]:
    grouped = {}
    for w in words:
        grouped.setdefault(w.line, []).append(w)
    lines = sorted((Line(sorted(v, key=lambda w: w.x0)) for v in grouped.values()),
                   key=lambda l: l.y0)
    groups = []
    for ln in lines:
        size = fit_size(ln, cfg)
        if groups:
            prev = groups[-1][-1]
            step = baseline_of(ln) - baseline_of(prev)
            px = size * cfg.dpi / 72
            if (ln.words[0].line[0] != "pill" and prev.words[0].line[0] != "pill"
                    and abs(ln.x0 - prev.x0) < px
                    and 0.8 * px < step < 1.75 * px
                    and abs(size - fit_size(prev, cfg)) < 0.18 * size):
                groups[-1].append(ln)
                continue
        groups.append([ln])
    out = []
    for g in groups:
        para = Paragraph(g, words=[w for ln in g for w in ln.words])
        smooth_styles(para.words)
        wide = sorted(g, key=lambda l: l.x1 - l.x0)[len(g) // 2:]
        para.size = float(np.median([fit_size(ln, cfg) for ln in wide]))
        para.baseline = baseline_of(g[0])
        steps = [baseline_of(b) - baseline_of(a) for a, b in zip(g, g[1:])]
        para.leading = float(np.median(steps)) if steps else para.size * cfg.line_height * cfg.dpi / 72
        ends = [ln.x1 for ln in g[:-1]]
        gaps = [float(np.median([b.x0 - a.x1 for a, b in zip(ln.words, ln.words[1:])]))
                for ln in g[:-1] if len(ln.words) > 2]
        para.justified = (len(ends) >= 2 and max(ends) - min(ends) < 8
                          and len(gaps) >= 2 and max(gaps) > 1.2 * min(gaps))
        if para.justified:      # stretched gaps would inflate the fitted size
            last = g[-1]
            para.size = float(min(fit_size(last, cfg), para.size))
        if g[0].words[0].line[0] == "pill":
            para.role = "label"
        elif len(g) == 1 and all(w.bold for w in g[0].words) and len(g[0].words) <= 6:
            para.role = "heading"
        out.append(para)
    return out


def analyse(img, cfg, natives=()) -> list[Card]:
    cards = detect_cards(img, cfg)
    pending = list(natives)
    for card in cards:
        detect_parts(img, card, cfg)
        words = read_words(img, card, cfg)
        for w in words:
            fill = card.pills[w.line[1]][1] if w.line[0] == "pill" else card.fill
            style_word(img, w, fill, cfg)
        words, used = merge_native(words, [n for n in pending
                                           if card.box[1] <= n[0].y0 <= card.box[3]])
        pending = [n for n in pending if n not in used]
        card.paragraphs = build_paragraphs(words, cfg)
        body = [p for p in card.paragraphs if p.role == "body"]
        for p in body:
            p.size = max(q.size for q in body if q.size <= p.size * 1.1)
    if pending:
        raise EditError("Loose text outside the detected cards would be lost: "
                        + " ".join(w.text for w in pending[0])[:60])
    return cards


# ------------------------------------------------------------ editing

def apply_operations(cards, ops, cfg):
    paras = [p for c in cards for p in c.paragraphs]
    deltas = {id(p): 0.0 for p in paras}
    for op in ops:
        if op.operation == "replace_text":
            hits = [(p, i) for p in paras for i in find_tokens(p.words, op.target_text)]
            if len(hits) != 1:
                raise EditError(f"'{op.target_text}' matched {len(hits)} places; "
                                "give a longer, unique phrase")
            p, i = hits[0]
            p.words = replace_words(p.words, i, op.target_text, op.replacement_text)
        else:
            chosen = [p for p in paras if p.role == "body" and (
                not op.target_text or find_tokens(p.words, op.target_text))]
            if not chosen:
                raise EditError("No body text matched the font size change")
            for p in chosen:
                deltas[id(p)] = op.font_size_delta
    return deltas


# ------------------------------------------------------------ layout

def wrap(words, size_px, width, cfg):
    def length(w):
        return fitz.Font(cfg.fonts[(w.bold, w.italic)]).text_length(w.text, size_px)
    space = fitz.Font("helv").text_length(" ", size_px)
    lines, used = [[]], 0.0
    for w in words:
        wl = length(w)
        if wl > width:
            raise EditError(f"Word wider than its card: {w.text}")
        if lines[-1] and used + space + wl > width:
            lines.append([])
            used = 0.0
        used += wl + (space if lines[-1] else 0)
        lines[-1].append((w, wl))
    return lines, space


def plan_card(card, deltas, scale, leading_ratio, pad_ratio, cfg):
    """Return (height, placements) with y measured from the card's top."""
    k = cfg.dpi / 72
    x0, y0, x1, y1 = card.box
    placements, shift, prev_end, bottom = [], 0.0, None, 0.0
    lowest = max((ln.y1 for p in card.paragraphs for ln in p.lines), default=y0)
    for p in card.paragraphs:
        delta = deltas[id(p)]
        size = (p.size + (delta * scale if delta > 0 else delta)) * k
        lead = max(size * leading_ratio, p.leading * size / (p.size * k) * leading_ratio / cfg.line_height)
        left = min(ln.x0 for ln in p.lines)
        top = p.baseline - y0 + shift
        if p.role == "label":
            width = max(ln.x1 for ln in p.lines) - left
            lines = [[(w, fitz.Font(cfg.fonts[(w.bold, w.italic)]).text_length(w.text, size))
                      for w in p.words]]
            space = fitz.Font("helv").text_length(" ", size)
        else:
            right = max(ln.x1 for ln in p.lines) if p.justified else x1 - x0 and x1 - cfg.right_padding_pt * k
            width = right - left
            lines, space = wrap(p.words, size, width, cfg)
            top += (size - p.size * k) * 0.8
        if prev_end is not None:
            top = max(top, prev_end + size * 1.15)
        ys = [top + i * lead for i in range(len(lines))]
        placements.append((p, lines, space, size, left - x0, ys, width))
        prev_end = ys[-1]
        shift = ys[-1] - (baseline_of(p.lines[-1]) - y0)
        bottom = max(bottom, ys[-1] + size * 0.25)
    original_pad = y1 - lowest
    pad = min(max(original_pad, 8 * k), 14 * k) * pad_ratio
    return (bottom + pad) if card.paragraphs else (y1 - y0), placements


def footer_top(img, cards, bg) -> int:
    """First row below the last card that holds artwork or text."""
    x0, x1 = cards[0].box[0], cards[0].box[2]
    start = cards[-1].box[3] + 6
    rows = np.flatnonzero((~near(img[start:, x0 + 20:x1 - 20], bg, 6)).sum(axis=1) > 3)
    return start + int(rows[0]) if len(rows) else img.shape[0]


def solve(img, cards, deltas, cfg):
    k = cfg.dpi / 72
    gaps = [b.box[1] - a.box[3] for a, b in zip(cards, cards[1:])]
    base_gap = float(np.clip(np.median(gaps) if gaps else 6 * k, 5 * k, 9 * k))
    top = cards[0].box[1]
    limit = max(footer_top(img, cards, dominant(img)) - 3 * k, cards[-1].box[3])
    ratios = np.linspace(cfg.line_height, cfg.min_line_height, 4)
    for scale in (1.0, (1 + cfg.min_delta_ratio) / 2, cfg.min_delta_ratio):
        for i, ratio in enumerate(ratios):
            pad, gap = 1 - 0.12 * i, base_gap - (base_gap - 4.5 * k) * i / 3
            planned = [plan_card(c, deltas, scale, ratio, pad, cfg) for c in cards]
            spare = limit - top - sum(h for h, _ in planned) - gap * (len(cards) - 1)
            if spare >= 0:
                extra = min(spare / len(cards), 10 * k)
                y, out = top, []
                for card, (h, pl) in zip(cards, planned):
                    out.append((card, y, h + extra, pl))
                    y += h + extra + gap
                return out, limit
    raise EditError("Text cannot fit on the page at the requested size")


# ------------------------------------------------------------ drawing

def rounded(canvas, box, radius, fill, border=None, k=1.0):
    """Anti-aliased rounded rectangle drawn onto canvas."""
    S = 4
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    r = int(min(radius, h / 2, w / 2) * S)

    def mask(inset):
        m = np.zeros((h * S, w * S), np.uint8)
        a, b, c, d, rr = inset, inset, w * S - inset - 1, h * S - inset - 1, max(r - inset, 1)
        cv2.rectangle(m, (a + rr, b), (c - rr, d), 255, -1)
        cv2.rectangle(m, (a, b + rr), (c, d - rr), 255, -1)
        for cx in (a + rr, c - rr):
            for cy in (b + rr, d - rr):
                cv2.circle(m, (cx, cy), rr, 255, -1)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)[..., None] / 255.0

    region = canvas[y0:y1, x0:x1]
    layers = [(border, mask(0)), (fill, mask(int(0.6 * k * S)))] if border else [(fill, mask(0))]
    for color, m in layers:
        region[:] = np.rint(region * (1 - m) + np.array(color) * m)


def redraw(img, layout, limit, cfg) -> np.ndarray:
    k = cfg.dpi / 72
    out = img.copy()
    bg = dominant(img)
    cards = [c for c, *_ in layout]
    x0 = min(c.box[0] for c in cards) - 12
    x1 = max(c.box[2] for c in cards) + 12
    out[cards[0].box[1]:int(max(limit, cards[-1].box[3])), x0:x1] = bg
    for card, y, h, _ in layout:
        cx0, cy0, cx1, _cy1 = card.box
        rounded(out, (cx0, y, cx1, y + h), cfg.corner_radius_pt * k, card.fill, card.border, k)
        dy = int(round(y - cy0))
        for (a, b, c, d), fill in card.pills:
            rounded(out, (a, b + dy, c, d + dy), (d - b) / 2, fill)
        for (a, b, c, d) in card.icons:
            patch = img[b:d, a:c]
            keep = ~near(patch, card.fill, 3)
            out[b + dy:d + dy, a:c][keep] = patch[keep]
    return out


def write_text(page, layout, cfg) -> list:
    px = 72 / cfg.dpi
    fonts = {s: fitz.Font(n) for s, n in cfg.fonts.items()}
    written = []
    for card, y, _h, placements in layout:
        for p, lines, space, size, left, ys, width in placements:
            writers = {}
            for i, (line, ly) in enumerate(zip(lines, ys)):
                gap = space
                if p.justified and i < len(lines) - 1 and len(line) > 1:
                    gap = (width - sum(wl for _, wl in line)) / (len(line) - 1)
                x = card.box[0] + left
                for w, wl in line:
                    tw = writers.setdefault(w.color, fitz.TextWriter(page.rect))
                    font = fonts[(w.bold, w.italic)]
                    pos = (x * px, (y + ly) * px)
                    tw.append(pos, w.text, font=font, fontsize=size * px)
                    tw.append((pos[0] + wl * px, pos[1]), " ", font=fonts[(False, False)],
                              fontsize=size * px)
                    x += wl + gap
            for color, tw in writers.items():
                tw.write_text(page, color=tuple(v / 255 for v in color))
            written.append((card, y, _h, p))
    return written


# ------------------------------------------------------------ page editors

def has_picture(page) -> bool:
    return any(r.get_area() > 0.9 * page.rect.get_area()
               for img in page.get_images(full=True)
               for r in page.get_image_rects(img[0]))


def read_picture_page(page, cfg):
    """Read the picture on its own, so patches on top cannot clip its letters."""
    bare = fitz.open()
    base = bare.new_page(width=page.rect.width, height=page.rect.height)
    xref, rect = next((i[0], r) for i in page.get_images(full=True)
                      for r in page.get_image_rects(i[0])
                      if r.get_area() > 0.9 * page.rect.get_area())
    base.insert_image(rect, pixmap=fitz.Pixmap(page.parent, xref), keep_proportion=False)
    img = render(base, cfg)
    bare.close()
    return img, analyse(img, cfg, native_lines(page, cfg))


def edit_picture_page(page, ops, cfg) -> dict:
    img, cards = read_picture_page(page, cfg)
    if not cards:
        raise EditError("No text cards were detected on this page")
    deltas = apply_operations(cards, ops, cfg)
    layout, limit = solve(img, cards, deltas, cfg)
    clean = redraw(img, layout, limit, cfg)

    # The page becomes: repaired picture + our vector text.
    for xref in page.get_contents():
        page.parent.update_stream(xref, b" ")
    png = cv2.imencode(".png", cv2.cvtColor(clean, cv2.COLOR_RGB2BGR))[1].tobytes()
    page.insert_image(page.rect, stream=png, keep_proportion=False)
    written = write_text(page, layout, cfg)
    validate(page, written, cfg)
    review = []
    for *_, p in written:
        for i, w in enumerate(p.words):
            if getattr(w, "doubt", None):
                review.append({"word": w.text, "other_reading": w.doubt, "context":
                               " ".join(x.text for x in p.words[max(i - 4, 0):i + 5])})
    return {"paragraphs": [" ".join(w.text for w in p.words) for *_, p in written],
            "review": review}


def validate(page, written, cfg):
    """Every word present in its card, inside the card, with no line collisions."""
    px = 72 / cfg.dpi
    page_words = page.get_text("words")
    for card, y, h, p in written:
        box = fitz.Rect(card.box[0] * px, y * px, card.box[2] * px, (y + h) * px)
        inside = Counter(w[4] for w in page_words
                         if box.contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)))
        missing = Counter(w.text for w in p.words) - inside
        if missing:
            raise EditError(f"Validation: missing or clipped words {list(missing)[:5]}")
    rects = [fitz.Rect(w[:4]) for w in page_words]
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            hit = a & b
            if not hit.is_empty and hit.width > 1 and hit.height > 0.35 * min(a.height, b.height):
                raise EditError("Validation: overlapping text")


def edit_native_page(page, ops, cfg) -> dict:
    """Vector pages: rewrite only the affected blocks, leaving graphics alone."""
    edits = []
    blocks = [b for b in page.get_text("dict")["blocks"] if b["type"] == 0]
    for block in blocks:
        spans = [s for ln in block["lines"] for s in ln["spans"] if s["text"].strip()]
        words = [Word(t, 0, 0, 0, 0, (), bool(s["flags"] & 16), bool(s["flags"] & 2),
                      tuple(fitz.sRGB_to_rgb(s["color"])))
                 for s in spans for t in s["text"].split()]
        if words:
            edits.append({"rect": fitz.Rect(block["bbox"]), "words": words, "delta": 0.0,
                          "size": float(np.median([s["size"] for s in spans])),
                          "base": spans[0]["origin"][1], "changed": False})
    for op in ops:
        if op.operation == "replace_text":
            hits = [(e, i) for e in edits for i in find_tokens(e["words"], op.target_text)]
            if len(hits) != 1:
                raise EditError(f"'{op.target_text}' matched {len(hits)} places")
            e, i = hits[0]
            e["words"] = replace_words(e["words"], i, op.target_text, op.replacement_text)
            e["changed"] = True
        else:
            common = float(np.median([e["size"] for e in edits]))
            chosen = [e for e in edits if (find_tokens(e["words"], op.target_text)
                      if op.target_text else abs(e["size"] - common) < 1)]
            for e in chosen:
                e["delta"], e["changed"] = op.font_size_delta, True
    todo = [e for e in edits if e["changed"]]
    if not todo:
        raise EditError("Nothing on this page matched")
    drawings = [d["rect"] for d in page.get_drawings()]
    for e in todo:
        size, r = e["size"] + e["delta"], e["rect"]
        holders = [d for d in drawings if d.contains(r)]
        holder = min(holders, key=lambda d: d.get_area()) if holders else page.rect
        right = min(holder.x1 - cfg.right_padding_pt, page.rect.x1)
        lines, space = wrap(e["words"], size, max(right, r.x1) - r.x0, cfg)
        first = e["base"] + (size - e["size"]) * 0.8
        end = first + (len(lines) - 1) * size * cfg.line_height + size * 0.25
        area = fitz.Rect(r.x0, r.y0, max(right, r.x1), end)
        if end > holder.y1 - 2 or any(o is not e and area.intersects(o["rect"]) for o in edits):
            raise EditError("Larger text does not fit without moving other content")
        e.update(lines=lines, space=space, first=first, new_size=size)
    for e in todo:
        page.add_redact_annot(e["rect"], fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE,
                          graphics=fitz.PDF_REDACT_LINE_ART_NONE)
    for e in todo:
        for i, line in enumerate(e["lines"]):
            x = e["rect"].x0
            for w, wl in line:
                tw = fitz.TextWriter(page.rect)
                tw.append((x, e["first"] + i * e["new_size"] * cfg.line_height), w.text,
                          font=fitz.Font(cfg.fonts[(w.bold, w.italic)]), fontsize=e["new_size"])
                tw.write_text(page, color=tuple(v / 255 for v in w.color))
                x += wl + e["space"]
    text = " ".join(page.get_text().split())
    for e in todo:
        if any(w.text not in text for w in e["words"]):
            raise EditError("Validation: text missing after rewrite")
    return {"paragraphs": [" ".join(w.text for w in e["words"]) for e in todo]}


# ------------------------------------------------------------ public API

def extract_text(pdf_bytes: bytes, config: Config | None = None) -> dict:
    """{page: {"heading": str, "body": [paragraphs]}}. Only "body" can be edited."""
    cfg, pages = config or Config(), {}
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for number, page in enumerate(doc, start=1):
            heading, body = "", []
            if has_picture(page):
                try:
                    img, cards = read_picture_page(page, cfg)
                except EditError:       # e.g. a cover: readable, but not editable
                    img, cards = render(page, cfg), []
                top = cards[0].box[1] if cards else img.shape[0]
                heading = " ".join(w.text for w in ocr_pass(img[:top], cfg, 2))
                body = [" ".join(w.text for w in p.words)
                        for c in cards for p in c.paragraphs]
            else:
                body = [" ".join(b[4].split()) for b in page.get_text("blocks") if b[6] == 0]
            pages[number] = {"heading": heading, "body": body}
    return pages

def apply_edit_plan(pdf_bytes: bytes, plan: EditPlan,
                    config: Config | None = None) -> tuple[bytes, list[dict]]:
    if not pdf_bytes:
        raise ValueError("Empty PDF supplied.")
    cfg = config or Config()
    plan = EditPlan.model_validate(plan)
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    by_page = {}
    for op in plan.operations:
        if op.page > len(doc):
            raise ValueError(f"Page {op.page} does not exist")
        by_page.setdefault(op.page, []).append(op)
    reports = []
    for number, ops in sorted(by_page.items()):
        # Work on a one-page copy so a failure cannot damage the original.
        trial = fitz.open()
        trial.insert_pdf(doc, from_page=number - 1, to_page=number - 1)
        page = trial[0]
        try:
            editor = edit_picture_page if has_picture(page) else edit_native_page
            details = editor(page, ops, cfg)
            doc.insert_pdf(trial, start_at=number - 1)
            doc.delete_page(number)
            reports.append({"page": number, "status": "success", **details})
        except (EditError, subprocess.CalledProcessError) as exc:
            reports.append({"page": number, "status": "failed", "message": str(exc)})
        finally:
            trial.close()
    doc.subset_fonts()
    result = doc.tobytes(garbage=4, deflate=True)
    doc.close()
    return result, reports
