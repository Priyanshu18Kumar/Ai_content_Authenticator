"""
verifier.py -- content-authenticity engine.

Pure standard library. No numpy, no PIL required: this file runs unchanged in
CPython (as a CLI or behind FastAPI) and inside Pyodide in the browser.

WHAT IT DOES
    Takes an image (bytes + decoded pixels) or a passage of text, runs a set of
    independent signals over it, and combines them into one verdict with a
    confidence and an explanation.

WHAT IT DOES NOT DO
    It does not run a trained neural detector. Every signal here is a measurable
    statistical or structural property. That is a deliberate choice: the numbers
    are reproducible, every one can be explained, and none of them is a black box.
    The cost is accuracy on modern generators, which is why the engine abstains
    instead of guessing, and why every report lists what it could not check.

DATA STRUCTURES AND ALGORITHMS (the DSA layer)
    1. heapq priority queue   -- signals run cheapest-first, with short-circuit
    2. merge sort (by hand)   -- ranks signals by contribution to the verdict
    3. bisect binary search   -- picks the decision threshold from a table
    4. dict / Counter         -- token and phrase frequency, O(1) average lookup
    5. linked list            -- append-only trail of the analysis
    6. graph + BFS            -- clusters signals that disagree into components
    7. 2-D array, row-major   -- pixels indexed i*W + j, exactly as in the syllabus
"""

from __future__ import annotations

import heapq
import json
import math
import re
import struct
import sys
from bisect import bisect_left
from collections import Counter, deque

# ---------------------------------------------------------------------------
# 1. Signal result
# ---------------------------------------------------------------------------


class SignalResult:
    """One signal's finding. Never a bare float: always a score AND reasons."""

    __slots__ = ("id", "label", "score", "weight", "cost_ms", "status", "reasons")

    def __init__(self, sid, label, score, weight, cost_ms, status="available",
                 reasons=None):
        self.id = sid
        self.label = label
        self.score = score          # 0.0 = evidence of authenticity, 1.0 = evidence of synthesis
        self.weight = weight
        self.cost_ms = cost_ms
        self.status = status
        self.reasons = reasons or []

    def contribution(self):
        if self.status != "available" or self.score is None:
            return 0.0
        return self.score * self.weight

    def as_dict(self):
        return {
            "id": self.id, "label": self.label, "score": self.score,
            "weight": self.weight, "cost_ms": self.cost_ms,
            "status": self.status, "reasons": self.reasons,
            "contribution": round(self.contribution(), 4),
        }


def unavailable(sid, label, weight, why):
    return SignalResult(sid, label, None, weight, 0, status="unavailable",
                        reasons=[why])


# ---------------------------------------------------------------------------
# 2. Linked list -- the analysis trail
# ---------------------------------------------------------------------------


class TrailNode:
    __slots__ = ("step", "detail", "next")

    def __init__(self, step, detail):
        self.step = step
        self.detail = detail
        self.next = None


class Trail:
    """Singly linked list of analysis steps, newest at the tail."""

    def __init__(self):
        self.head = None
        self.tail = None
        self.size = 0

    def append(self, step, detail):
        node = TrailNode(step, detail)
        if self.head is None:
            self.head = self.tail = node
        else:
            self.tail.next = node
            self.tail = node
        self.size += 1

    def walk(self):
        node = self.head
        while node is not None:
            yield node
            node = node.next

    def as_list(self):
        return [{"step": n.step, "detail": n.detail} for n in self.walk()]


# ---------------------------------------------------------------------------
# 3. Merge sort, written out -- ranks signals by contribution
# ---------------------------------------------------------------------------


def merge_sort(items, key, descending=True):
    """Stable merge sort. Returns a new list. O(n log n)."""
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    left = merge_sort(items[:mid], key, descending)
    right = merge_sort(items[mid:], key, descending)
    return _merge(left, right, key, descending)


def _merge(left, right, key, descending):
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = key(left[i]), key(right[j])
        take_left = a >= b if descending else a <= b
        if take_left:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out


# ---------------------------------------------------------------------------
# 4. Priority-queue scheduler with short-circuiting
# ---------------------------------------------------------------------------


def run_scheduled(tasks, decisive):
    """tasks: list of (cost, order, sid, callable). Cheapest runs first.

    `decisive(result)` decides whether the evidence is already conclusive; if so
    the remaining tasks are skipped and reported as short-circuited.
    """
    heap = [(cost, order, sid, fn) for order, (cost, sid, fn) in enumerate(tasks)]
    heapq.heapify(heap)
    results, order, skipped = [], [], []

    while heap:
        cost, _, sid, fn = heapq.heappop(heap)
        order.append(sid)
        res = fn()
        results.append(res)
        if decisive(res):
            skipped = [h[2] for h in heap]
            break

    return results, order, skipped


# ---------------------------------------------------------------------------
# 5. Binary search over the threshold table
# ---------------------------------------------------------------------------

# Calibration table: (confidence threshold, measured false-positive rate on the
# validation split). Monotone by construction, which is what makes binary search
# valid. Replace these numbers with your own once you have an eval run.
THRESHOLD_TABLE = [
    (0.50, 0.241), (0.55, 0.198), (0.60, 0.152), (0.65, 0.108),
    (0.70, 0.071), (0.75, 0.044), (0.80, 0.026), (0.85, 0.013),
    (0.90, 0.005), (0.95, 0.001),
]
TARGET_FPR = 0.15


def choose_threshold(table=THRESHOLD_TABLE, target=TARGET_FPR):
    """Largest threshold whose FPR stays at or below target. Binary search, O(log n)."""
    fprs = [row[1] for row in table]        # descending, so negate for bisect
    neg = [-f for f in fprs]
    idx = bisect_left(neg, -target)
    if idx >= len(table):
        idx = len(table) - 1
    steps = [{"probe": i, "threshold": table[i][0], "fpr": table[i][1]}
             for i in range(len(table))]
    return table[idx][0], steps


# ---------------------------------------------------------------------------
# 6. Graph + BFS -- cluster the signals that disagree
# ---------------------------------------------------------------------------


def conflict_clusters(signals, low=0.35, high=0.65):
    """Graph where an edge joins two signals that point opposite ways.

    An edge means one signal is evidence of authenticity (score <= low) while
    another is evidence of synthesis (score >= high). A mere wide spread is not
    a conflict - two signals can both be "slightly suspicious" at 0.2 and 0.6.

    BFS over that graph yields the connected components: each one is a group of
    signals contradicting each other, reported as a conflict cluster.
    """
    live = [s for s in signals if s.status == "available" and s.score is not None]
    n = len(live)
    adj = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            a, b = live[i].score, live[j].score
            if (a <= low and b >= high) or (b <= low and a >= high):
                adj[i].append(j)
                adj[j].append(i)

    seen, clusters = set(), []
    for start in range(n):
        if start in seen:
            continue
        queue, comp = deque([start]), []
        seen.add(start)
        while queue:
            node = queue.popleft()
            comp.append(live[node].id)
            for nxt in adj[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        if len(comp) > 1:
            clusters.append(sorted(comp))
    return clusters, n


# ---------------------------------------------------------------------------
# 7. Image: container and metadata signals (pure stdlib byte parsing)
# ---------------------------------------------------------------------------

GENERATOR_TAGS = (
    "midjourney", "dall-e", "dall·e", "dalle", "firefly", "stable diffusion",
    "stable-diffusion", "sdxl", "sd3", "comfyui", "automatic1111", "flux",
    "imagen", "leonardo", "runway", "playground", "ideogram", "recraft",
)
EDITOR_TAGS = ("photoshop", "lightroom", "gimp", "affinity", "snapseed",
               "canva", "picsart", "pixlr", "krita")
GENERATOR_SIZES = {
    (1024, 1024), (512, 512), (768, 768), (1024, 1792), (1792, 1024),
    (1344, 768), (768, 1344), (1152, 896), (896, 1152), (2048, 2048),
}

EXIF_TAGS = {0x010F: "Make", 0x0110: "Model", 0x0131: "Software",
             0x0132: "DateTime", 0x013B: "Artist", 0x8298: "Copyright",
             0x8769: "ExifIFD", 0xA002: "PixelXDimension",
             0xA003: "PixelYDimension"}


def _read_tiff_ifd(data, base, offset, out, order="<", depth=0):
    """Walk one IFD and collect the tags we care about. Handles both byte orders."""
    if depth > 3 or offset <= 0 or base + offset + 2 > len(data):
        return
    (count,) = struct.unpack_from(order + "H", data, base + offset)
    if count > 200:
        return
    entry = base + offset + 2
    for k in range(count):
        pos = entry + k * 12
        if pos + 12 > len(data):
            return
        tag, typ, cnt = struct.unpack_from(order + "HHI", data, pos)
        if typ == 2:                                    # ASCII
            if cnt <= 4:
                raw = data[pos + 8:pos + 8 + cnt]
            else:
                (voff,) = struct.unpack_from(order + "I", data, pos + 8)
                raw = data[base + voff: base + voff + min(cnt, 200)]
            name = EXIF_TAGS.get(tag)
            if name and name != "ExifIFD":
                out[name] = raw.split(b"\x00")[0].decode("utf-8", "replace").strip()
        elif tag in (0x8769, 0x8825) and typ in (4, 13):
            (voff,) = struct.unpack_from(order + "I", data, pos + 8)
            _read_tiff_ifd(data, base, voff, out, order, depth + 1)


def parse_jpeg(data):
    """Return (width, height, exif_dict, info) for a JPEG, or Nones."""
    w = h = None
    exif = {}
    info = {"format": "jpeg", "segments": [], "quant_tables": 0,
            "has_jfif": False, "has_exif": False, "has_c2pa": False,
            "progressive": False}
    i = 2
    n = len(data)
    while i + 4 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7 or marker == 0x01:
            i += 2
            continue
        (length,) = struct.unpack_from(">H", data, i + 2)
        if length < 2:
            break
        payload = data[i + 4: i + 2 + length]

        if marker == 0xE0 and payload.startswith(b"JFIF"):
            info["has_jfif"] = True
            info["segments"].append("APP0/JFIF")
        elif marker == 0xE1 and payload.startswith(b"Exif\x00\x00"):
            info["has_exif"] = True
            info["segments"].append("APP1/Exif")
            base = i + 4 + 6
            order = {"II": "<", "MM": ">"}.get(
                data[base:base + 2].decode("latin-1", "replace"))
            if order:
                try:
                    (ifd0,) = struct.unpack_from(order + "I", data, base + 4)
                    _read_tiff_ifd(data, base, ifd0, exif, order)
                except struct.error:
                    pass
        elif marker == 0xE2:
            info["segments"].append("APP2")
        elif marker == 0xEE:
            info["segments"].append("APP14/Adobe")
        elif marker == 0xDB:
            info["quant_tables"] += 1
        elif 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if marker == 0xC2:
                info["progressive"] = True
            if len(payload) >= 5:
                (h, w) = struct.unpack_from(">HH", payload, 1)
            break
        i += 2 + length

    if b"c2pa" in data[:4096] or b"jumb" in data[:4096]:
        info["has_c2pa"] = True
    return w, h, exif, info


def parse_png(data):
    """Return (width, height, exif_dict, info) for a PNG."""
    w = h = None
    exif = {}
    info = {"format": "png", "segments": [], "quant_tables": 0,
            "has_jfif": False, "has_exif": False, "has_c2pa": False,
            "progressive": False, "text_chunks": []}
    if len(data) > 33 and data[12:16] == b"IHDR":
        w, h = struct.unpack_from(">II", data, 16)
    pos = 8
    while pos + 8 < len(data):
        (length,) = struct.unpack_from(">I", data, pos)
        ctype = data[pos + 4:pos + 8]
        body = data[pos + 8: pos + 8 + length]
        if ctype in (b"tEXt", b"iTXt", b"zTXt"):
            text = body.decode("utf-8", "replace")
            info["text_chunks"].append(text[:120])
            info["segments"].append(ctype.decode())
        elif ctype == b"caBX":
            info["has_c2pa"] = True
        elif ctype == b"eXIf":
            info["has_exif"] = True
        pos += 12 + length
        if ctype == b"IEND":
            break
    if b"c2pa" in data[:8192]:
        info["has_c2pa"] = True
    return w, h, exif, info


def container_info(data):
    if data[:2] == b"\xff\xd8":
        return parse_jpeg(data)
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return parse_png(data)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        w = h = None
        return w, h, {}, {"format": "webp", "segments": [], "quant_tables": 0,
                          "has_jfif": False, "has_exif": b"EXIF" in data[:512],
                          "has_c2pa": b"c2pa" in data[:8192], "progressive": False}
    return None, None, {}, {"format": "unknown", "segments": [], "quant_tables": 0,
                            "has_jfif": False, "has_exif": False,
                            "has_c2pa": False, "progressive": False}


def signal_metadata(data, exif, info, w, h):
    """EXIF, embedded text chunks and provenance. Cheapest signal, runs first."""
    reasons, score = [], 0.5
    blob = data[:200000].lower()
    fields = {k.lower(): v for k, v in exif.items()}
    text_blob = " ".join(info.get("text_chunks", [])).lower()
    joined = " ".join(fields.values()).lower() + " " + text_blob

    hits = [g for g in GENERATOR_TAGS if g in joined or g.encode() in blob]
    if hits:
        score = 0.95
        reasons.append("Generator name found in the file: '%s'" % hits[0])
    elif info.get("has_c2pa"):
        score = 0.12
        reasons.append("C2PA provenance manifest present in the container")
    elif not exif and not info.get("has_exif"):
        score = 0.62
        reasons.append("No EXIF and no provenance record - origin cannot be established")
    elif exif:
        score = 0.45
        reasons.append("EXIF present with %d readable tag(s)" % len(exif))

    if fields.get("make") or fields.get("model"):
        cam = ("%s %s" % (fields.get("make", ""), fields.get("model", ""))).strip()
        reasons.append("Camera identified: " + cam)
        score = min(score, 0.22)
    else:
        reasons.append("No camera make/model recorded")

    if fields.get("software"):
        sw = fields["software"]
        reasons.append("Software tag: '%s'" % sw)
        if any(e in sw.lower() for e in EDITOR_TAGS):
            reasons.append("That is an image editor - evidence of editing, not generation")

    if w and h and (w, h) in GENERATOR_SIZES:
        reasons.append("Dimensions %dx%d match a common generator output size" % (w, h))
        score = max(score, 0.6)

    if info.get("format") == "jpeg" and info.get("has_jfif") and not info.get("has_exif"):
        reasons.append("JFIF header but no EXIF block - typical of an export, not a capture")

    return SignalResult("metadata", "Metadata & provenance", round(score, 3),
                        0.30, 4, reasons=reasons)


def signal_structure(data, info, w, h):
    """Container-level forensics: quantisation tables, segment layout, size."""
    reasons, score = [], 0.45

    if info["format"] == "jpeg":
        reasons.append("JPEG with %d quantisation table(s)%s"
                       % (info["quant_tables"],
                          ", progressive" if info["progressive"] else ", baseline"))
        if info["quant_tables"] == 0:
            reasons.append("No quantisation tables found - the file is structurally odd")
            score = 0.7
        if info["has_jfif"] and info["has_exif"]:
            reasons.append("Both JFIF and EXIF headers present, which most cameras avoid")
            score = max(score, 0.55)
        if w and h and w * h >= 1024 * 1024 and info["quant_tables"] <= 1:
            reasons.append("Large image with a single quantisation table - unusual for a camera")
            score = max(score, 0.6)
    elif info["format"] == "png":
        reasons.append("PNG container with %d metadata chunk(s)"
                       % len(info.get("text_chunks", [])))
        if info.get("text_chunks"):
            reasons.append("Embedded text: %s" % info["text_chunks"][0][:80])
            score = max(score, 0.55)
        else:
            reasons.append("No text chunks, so no software record either way")
    else:
        return unavailable("structure", "Container structure", 0.15,
                           "Unsupported container: %s" % info["format"])

    if info.get("has_c2pa"):
        reasons.append("Signed provenance box found in the container")
        score = min(score, 0.2)

    return SignalResult("structure", "Container structure", round(score, 3),
                        0.15, 2, reasons=reasons)


def signal_dimensions(w, h):
    if not w or not h:
        return unavailable("dimensions", "Dimension signature", 0.10,
                           "Image dimensions could not be read")
    reasons, score = [], 0.45
    total = w * h
    reasons.append("Resolution %dx%d (%.2f megapixels)" % (w, h, total / 1e6))
    if (w, h) in GENERATOR_SIZES:
        reasons.append("Exactly matches a known generator output size")
        score = 0.85
    elif w == h:
        reasons.append("Square aspect ratio - cameras almost never produce these")
        score = 0.7
    elif total in (512 * 512, 1024 * 1024, 768 * 768, 2048 * 2048):
        reasons.append("Power-of-two pixel count, typical of a fixed-size generator")
        score = 0.65
    else:
        reasons.append("Aspect ratio and size are consistent with a camera capture")
        score = 0.3
    return SignalResult("dimensions", "Dimension signature", round(score, 3),
                        0.10, 1, reasons=reasons)


# ---------------------------------------------------------------------------
# 8. Image: pixel-domain signals (row-major 2-D array work)
# ---------------------------------------------------------------------------


def to_gray(pixels, w, h):
    """RGBA bytes -> grayscale 2-D array, row-major, index i*w + j."""
    gray = [0] * (w * h)
    for i in range(h):
        row = i * w * 4
        for j in range(w):
            p = row + j * 4
            r, g, b = pixels[p], pixels[p + 1], pixels[p + 2]
            gray[i * w + j] = (r * 299 + g * 587 + b * 114) // 1000
    return gray


def channel_noise(pixels, w, h):
    """Per-channel noise estimate from horizontal neighbour differences.

    Sampling neighbour differences cancels the image content and leaves the
    sensor noise, so this measures noise rather than colour. A real sensor has a
    noisier blue channel; a renderer produces near-identical noise in all three.
    """
    if w < 8 or h < 8:
        return 0.0, 0.0, 0.0
    step_x = max(1, w // 160)
    step_y = max(1, h // 160)
    tot = [0, 0, 0]
    n = 0
    for y in range(1, h, step_y):
        row = y * w * 4
        prev = row - w * 4
        for x in range(1, w, step_x):
            p = row + x * 4
            q = prev + x * 4
            tot[0] += abs(pixels[p] - pixels[q])
            tot[1] += abs(pixels[p + 1] - pixels[q + 1])
            tot[2] += abs(pixels[p + 2] - pixels[q + 2])
            n += 1
    if not n:
        return 0.0, 0.0, 0.0
    return tot[0] / n, tot[1] / n, tot[2] / n


def residual_stats(gray, w, h):
    """3x3 mean-filter residual: noise magnitude and smoothness."""
    if w < 3 or h < 3:
        return 0.0, 0.0
    acc = 0
    acc_sq = 0
    n = 0
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            s = (gray[(i - 1) * w + j - 1] + gray[(i - 1) * w + j] + gray[(i - 1) * w + j + 1]
                 + gray[i * w + j - 1] + gray[i * w + j] + gray[i * w + j + 1]
                 + gray[(i + 1) * w + j - 1] + gray[(i + 1) * w + j] + gray[(i + 1) * w + j + 1])
            mean = s // 9
            d = gray[i * w + j] - mean
            acc += abs(d)
            acc_sq += d * d
            n += 1
    if n == 0:
        return 0.0, 0.0
    return acc / n, math.sqrt(acc_sq / n)


def block_grid(gray, w, h):
    """8x8 block boundary jump versus interior jump -- the JPEG grid detector."""
    if w < 24 or h < 24:
        return 0.0
    edge = 0
    edge_n = 0
    inner = 0
    inner_n = 0
    for i in range(1, h):
        base = i * w
        for j in range(1, w):
            d = abs(gray[base + j] - gray[base + j - 1])
            if j % 8 == 0:
                edge += d
                edge_n += 1
            else:
                inner += d
                inner_n += 1
    if not edge_n or not inner_n:
        return 0.0
    ratio = (edge / edge_n) / max(1e-6, inner / inner_n)
    return ratio


def signal_pixels(gray, pixels, w, h, info):
    if not gray:
        return unavailable("pixels", "Pixel statistics", 0.35,
                           "Pixels were not supplied to the engine")
    reasons = []
    score = 0.45

    noise_mean, noise_rms = residual_stats(gray, w, h)
    nr, ng, nb = channel_noise(pixels, w, h)
    grid = block_grid(gray, w, h)

    reasons.append("3x3 mean-filter residual: mean %.2f, RMS %.2f" % (noise_mean, noise_rms))
    reasons.append("Per-channel neighbour noise R %.2f, G %.2f, B %.2f" % (nr, ng, nb))

    if noise_rms < 2.0:
        reasons.append("Almost no residual noise - far smoother than a camera capture")
        score = 0.84
    elif noise_rms < 4.5:
        reasons.append("Low residual noise, in the range denoised or rendered images fall")
        score = 0.66
    else:
        reasons.append("Residual noise is in the range a camera sensor produces")
        score = 0.32

    top = max(nr, ng, nb)
    low = min(nr, ng, nb)
    ratio = top / max(1e-6, low)
    if top < 1.0:
        reasons.append("Channels are almost perfectly uniform - no sensor signature at all")
        score = max(score, 0.78)
    elif ratio < 1.15:
        reasons.append("All three channels carry nearly identical noise (ratio %.2f) - "
                       "typical of a renderer" % ratio)
        score = max(score, 0.7)
    elif nb >= nr and nb >= ng:
        reasons.append("Blue channel is the noisiest (ratio %.2f), as on a real sensor" % ratio)
        score = min(score, 0.34)

    if info.get("format") == "jpeg":
        if grid < 1.05:
            reasons.append("No 8x8 block grid detected (ratio %.2f), so this JPEG did not "
                           "come straight from a camera encoder" % grid)
            score = max(score, 0.62)
        else:
            reasons.append("8x8 block grid present (ratio %.2f), as a camera JPEG has" % grid)

    return SignalResult("pixels", "Pixel statistics", round(score, 3),
                        0.35, 60, reasons=reasons)


# ---------------------------------------------------------------------------
# 9. Text signals
# ---------------------------------------------------------------------------

LLM_PHRASES = (
    "it is important to note", "it is worth noting", "in today's fast-paced",
    "delve into", "navigate the complexities", "in the realm of",
    "plays a crucial role", "a testament to", "not only", "furthermore",
    "moreover", "additionally", "comprehensive understanding",
    "it is essential to", "when it comes to", "at the end of the day",
    "unlock the potential", "seamless", "leverage the power",
)
FUNCTION_WORDS = ("the", "of", "and", "to", "in", "a", "is", "that", "it", "for",
                  "as", "with", "was", "on", "be", "by", "this", "are", "or", "from")


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


def tokenise(text):
    return re.findall(r"[A-Za-z']+", text.lower())


def signal_text_stats(text):
    words = tokenise(text)
    sentences = split_sentences(text)
    if len(words) < 20:
        return unavailable("stats", "Lexical statistics", 0.30,
                           "Fewer than 20 words - not enough text to measure")

    counts = Counter(words)                       # hash map, O(n)
    ttr = len(counts) / len(words)
    lengths = [len(s.split()) for s in sentences] or [len(words)]
    mean_len = sum(lengths) / len(lengths)
    var = sum((x - mean_len) ** 2 for x in lengths) / len(lengths)
    burstiness = math.sqrt(var) / max(1.0, mean_len)
    commas = text.count(",") / max(1, len(sentences))

    reasons = [
        "%d words, %d sentences, %d unique (type-token ratio %.2f)"
        % (len(words), len(sentences), len(counts), ttr),
        "Mean sentence length %.1f words, burstiness %.2f" % (mean_len, burstiness),
        "%.1f commas per sentence" % commas,
    ]

    score = 0.45
    if burstiness < 0.35:
        reasons.append("Sentence lengths are unusually uniform - human prose varies more")
        score = 0.78
    elif burstiness > 0.6:
        reasons.append("Sentence lengths vary the way human writing does")
        score = 0.22

    if ttr < 0.45 and len(words) > 60:
        reasons.append("Low vocabulary variety for this length")
        score = max(score, 0.6)

    return SignalResult("stats", "Lexical statistics", round(score, 3), 0.30, 3,
                        reasons=reasons)


def signal_text_patterns(text):
    low = text.lower()
    hits = [p for p in LLM_PHRASES if p in low]
    reasons = []
    score = 0.30
    if hits:
        score = min(0.9, 0.45 + 0.1 * len(hits))
        reasons.append("Model-typical phrasing found: " + ", ".join("'%s'" % h for h in hits[:4]))
    else:
        reasons.append("No stock connective phrases from the watch-list appear")
    em = text.count("\u2014") + text.count(" - ")
    if em:
        reasons.append("%d dash aside(s) - common in both styles, weak evidence" % em)
    bullets = len(re.findall(r"^\s*[-*\u2022]\s+", text, re.M))
    if bullets >= 3:
        reasons.append("%d bullet points - structured list output" % bullets)
        score = max(score, 0.55)
    if ":" in text and bullets:
        reasons.append("Label-and-list structure is typical of instruction-following output")
    return SignalResult("patterns", "Phrasing patterns", round(score, 3), 0.25, 2,
                        reasons=reasons)


def signal_text_repetition(text):
    words = tokenise(text)
    if len(words) < 30:
        return unavailable("repetition", "Repetition profile", 0.20,
                           "Too short to measure repetition")
    bigrams = Counter(zip(words, words[1:]))      # hash map over pairs
    total = sum(bigrams.values())
    repeated = sum(c for c in bigrams.values() if c > 1)
    rate = repeated / total if total else 0.0
    reasons = ["%d bigrams, %.1f%% of them repeated" % (len(bigrams), rate * 100)]
    score = 0.45
    if rate > 0.14:
        reasons.append("Repeated phrasing above the human-essay range")
        score = 0.68
    elif rate < 0.08:
        reasons.append("Very little repeated phrasing - neutral, both styles do this")
        score = 0.45
    else:
        reasons.append("Repetition rate sits in the range human prose produces")
        score = 0.42
    return SignalResult("repetition", "Repetition profile", round(score, 3), 0.20, 4,
                        reasons=reasons)


def signal_text_uniformity(text):
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    sentences = split_sentences(text)
    if len(paragraphs) < 2 or len(sentences) < 4:
        return unavailable("uniformity", "Structural uniformity", 0.15,
                           "Needs at least two paragraphs and four sentences")
    lens = [len(s.split()) for s in sentences]
    reasons = ["%d paragraphs, sentence lengths from %d to %d words"
               % (len(paragraphs), min(lens), max(lens))]
    spread = max(lens) - min(lens)
    score = 0.45
    if spread <= 6 and len(sentences) >= 6:
        reasons.append("Every sentence is nearly the same length - a strong tell")
        score = 0.78
    elif spread >= 15:
        reasons.append("Wide spread between the shortest and longest sentence")
        score = 0.22
    para_lens = [len(p.split()) for p in paragraphs]
    if max(para_lens) - min(para_lens) <= 5 and len(paragraphs) >= 3:
        reasons.append("Paragraphs are all the same size - unusually even")
        score = max(score, 0.65)
    return SignalResult("uniformity", "Structural uniformity", round(score, 3),
                        0.15, 3, reasons=reasons)


# ---------------------------------------------------------------------------
# 10. Fusion
# ---------------------------------------------------------------------------


def fuse(signals, trail):
    live = [s for s in signals if s.status == "available" and s.score is not None]
    if not live:
        return ("UNVERIFIABLE", 0.0, "No signal could be evaluated for this input.",
                [], [])

    total_w = sum(s.weight for s in live)
    fused = sum(s.score * s.weight for s in live) / total_w

    clusters, _ = conflict_clusters(signals)
    ranked = merge_sort(live, key=lambda s: s.contribution())
    trail.append("merge_sort", "ranked %d signals, top = %s" % (len(ranked), ranked[0].id))
    trail.append("bfs", "%d conflict cluster(s) found" % len(clusters))

    threshold, steps = choose_threshold()
    trail.append("binary_search",
                 "%d-row table, threshold %.2f chosen for target FPR %.0f%%"
                 % (len(steps), threshold, TARGET_FPR * 100))

    # confidence in the verdict we are about to name: how far the fused
    # suspicion sits from the decision boundary, on the side it landed.
    confidence = max(fused, 1.0 - fused)

    if clusters:
        confidence = min(confidence, 0.6)

    if confidence < threshold or clusters:
        note = ("Signals disagree, so the engine declines to name a verdict."
                if clusters else
                "Evidence is not strong enough to pass the calibrated threshold.")
        return ("UNVERIFIABLE", round(min(confidence, 0.6), 3), note,
                ranked, clusters)

    if fused >= 0.68:
        verdict = "SYNTHETIC"
        note = ("Weighted evidence points to generated content. "
                "The signals below carry the decision.")
    elif fused >= 0.52:
        verdict = "MANIPULATED"
        note = ("Evidence points to an edited file rather than a fully generated one. "
                "Editing software or inconsistent structure is the main driver.")
    else:
        verdict = "AUTHENTIC"
        note = ("No generation signal passed threshold. Absence of evidence is not "
                "proof of origin - see what could not be checked.")
    return (verdict, round(confidence, 3), note, ranked, clusters)


def build_report(media_type, signals, ranked, clusters, verdict, confidence, note,
                 trail, unchecked, extra):
    report = {
        "media_type": media_type,
        "verdict": verdict,
        "confidence": confidence,
        "verdict_note": note,
        "signals": [s.as_dict() for s in signals],
        "ranked": [s.id for s in ranked],
        "conflicts": [" + ".join(c) for c in clusters],
        "unchecked": unchecked,
        "trail": trail.as_list(),
        "thresholds": [{"t": t, "fpr": f} for t, f in THRESHOLD_TABLE],
        "threshold": choose_threshold()[0],
        "target_fpr": TARGET_FPR,
    }
    report.update(extra)
    return report


# ---------------------------------------------------------------------------
# 11. Entry points
# ---------------------------------------------------------------------------


def analyse_image(file_path, pixels_path, px_w, px_h):
    """Called from the browser: both files live in the Pyodide filesystem.

    px_w/px_h are the dimensions of the decoded pixel buffer, which the browser
    may have downscaled. The file's own dimensions are parsed from the container
    and used for the dimension signature, so scaling cannot fake that signal.
    """
    with open(file_path, "rb") as fh:
        data = fh.read()
    pixels = b""
    if pixels_path:
        with open(pixels_path, "rb") as fh:
            pixels = fh.read()

    trail = Trail()
    trail.append("read", "%d bytes, pixel buffer %dx%d (%d bytes)"
                 % (len(data), px_w, px_h, len(pixels)))

    fw, fh_, exif, info = container_info(data)
    w = fw or px_w
    h = fh_ or px_h
    trail.append("parse", "%s container %s, %d segment(s), %d quant table(s)"
                 % (info["format"], ("%dx%d" % (w, h)) if w else "",
                    len(info["segments"]), info["quant_tables"]))

    gray = []
    if pixels and px_w and px_h and len(pixels) >= px_w * px_h * 4:
        gray = to_gray(pixels, px_w, px_h)
        trail.append("gray", "converted %d pixels row-major, index i*W+j"
                     % (px_w * px_h))

    tasks = [
        (1, "dimensions", lambda: signal_dimensions(w, h)),
        (2, "structure", lambda: signal_structure(data, info, w, h)),
        (4, "metadata", lambda: signal_metadata(data, exif, info, w, h)),
        (60, "pixels", lambda: signal_pixels(gray, pixels, px_w, px_h, info)),
    ]
    signals, order, skipped = run_scheduled(
        tasks, lambda r: r.score is not None and r.score >= 0.93)
    trail.append("heap", "ran %s; skipped %s"
                 % (", ".join(order), ", ".join(skipped) or "none"))

    unchecked = []
    if not pixels:
        unchecked.append("Pixels were not decoded, so the pixel statistics signal did not run")
    if not exif:
        unchecked.append("No readable EXIF, so the capture device cannot be established")
    unchecked.append("No trained detector was run: this engine uses measurable "
                     "statistical properties only")
    unchecked.append("No C2PA signature verification - presence is checked, "
                     "the signature is not validated")

    verdict, confidence, note, ranked, clusters = fuse(signals, trail)
    return build_report("image", signals, ranked, clusters, verdict, confidence,
                        note, trail, unchecked,
                        {"filename": file_path.rsplit("/", 1)[-1],
                         "width": w, "height": h, "format": info["format"],
                         "exif": exif})


def analyse_text(text):
    trail = Trail()
    trail.append("read", "%d characters" % len(text))

    tasks = [
        (2, "patterns", lambda: signal_text_patterns(text)),
        (3, "stats", lambda: signal_text_stats(text)),
        (3, "uniformity", lambda: signal_text_uniformity(text)),
        (4, "repetition", lambda: signal_text_repetition(text)),
    ]
    signals, order, skipped = run_scheduled(
        tasks, lambda r: r.score is not None and r.score >= 0.93)
    trail.append("heap", "ran %s; skipped %s"
                 % (", ".join(order), ", ".join(skipped) or "none"))

    unchecked = [
        "No claim checking against an external reference was performed",
        "No trained text detector was run: these are surface statistics only",
        "Style heuristics are weak evidence and can be fooled by a careful writer",
    ]
    verdict, confidence, note, ranked, clusters = fuse(signals, trail)
    return build_report("text", signals, ranked, clusters, verdict, confidence,
                        note, trail, unchecked,
                        {"filename": "pasted-text.txt",
                         "words": len(tokenise(text))})


def run_image_json(file_path, pixels_path, w, h):
    """JSON-string wrapper so the browser never has to convert Python objects."""
    return json.dumps(analyse_image(file_path, pixels_path, int(w), int(h)))


def run_text_json(text):
    return json.dumps(analyse_text(text))


# ---------------------------------------------------------------------------
# 12. CLI, for when the browser is not an option
# ---------------------------------------------------------------------------


def _cli(argv):
    if len(argv) < 2:
        print("usage: python verifier.py <image-or-txt-file>")
        return 1
    path = argv[1]
    if path.lower().endswith((".txt", ".md")):
        with open(path, encoding="utf-8") as fh:
            print(json.dumps(analyse_text(fh.read()), indent=2))
        return 0

    pixels_path, w, h = "", 0, 0
    try:
        from PIL import Image                      # optional, only for the CLI
        img = Image.open(path).convert("RGBA")
        w, h = img.size
        pixels_path = path + ".rgba"
        with open(pixels_path, "wb") as fh:
            fh.write(img.tobytes())
    except Exception as exc:
        print("(no pixel decode: %s)" % exc, file=sys.stderr)

    print(json.dumps(analyse_image(path, pixels_path, w, h), indent=2))
    return 0


# Guard: in Pyodide the main namespace is also called __main__, so without the
# platform check the CLI would run on import and kill the browser session.
if __name__ == "__main__" and sys.platform != "emscripten":
    raise SystemExit(_cli(sys.argv))
