# Content Authenticity Verifier

A multimodal verification tool for images and text. Drop in a file, and it reports one of
four verdicts — **AUTHENTIC**, **MANIPULATED**, **SYNTHETIC**, or **UNVERIFIABLE** — together
with a confidence, the signals that produced it, and an explicit list of what it could not
check.

The Python engine runs **inside the browser**, so there is no server to install and no upload:
the file you analyse never leaves your machine.

---

## Quick start

### The web page

```bash
python -m http.server 8000
```

Open `http://localhost:8000` and click `index.html`. Double-clicking `index.html` also works
in most browsers; the local server just avoids the stricter `file://` rules some browsers
apply to WebAssembly.

The first load fetches a 10 MB Python runtime from a CDN and caches it. After that the page
works offline.

### The command line

```bash
python verifier.py sample.jpg     # prints the full report as JSON
python verifier.py notes.txt      # the text path
```

No third-party packages are required. If Pillow is installed, the CLI also decodes pixels;
without it, the pixel-statistics signal reports itself as unavailable and the rest still runs.

---

## What it actually does

Uploads are decoded by the browser's own image decoder into a canvas, the raw RGBA buffer is
handed to Pyodide's in-memory filesystem, and `verifier.py` — embedded unchanged in the page —
computes the report. Everything happens in one tab. There is no API, no backend, and no
network call after the runtime is cached.

**This is a heuristic engine, not a trained detector.** Every signal is a measurable
statistical or structural property, chosen because it can be explained and reproduced. The
cost is accuracy on modern generators, which is why the engine abstains instead of guessing,
and why every report ends with what it could not check.

---

## Signals

### Image

| Signal | What it measures | Cost |
|---|---|---|
| `metadata` | EXIF tags, camera make/model, software strings, generator names, C2PA presence | 4 ms |
| `structure` | Container layout, JPEG quantisation tables, JFIF/EXIF combination, PNG text chunks | 2 ms |
| `dimensions` | Exact resolution against known generator output sizes, aspect-ratio patterns | 1 ms |
| `pixels` | 3×3 residual noise, per-channel noise ratio, 8×8 JPEG block grid | 60 ms |

The per-channel measure is the interesting one: a real sensor produces a noisier blue channel,
while a renderer tends to produce near-identical noise in all three. The engine reports the
ratio rather than a verdict, so the reasoning stays visible.

### Text

| Signal | What it measures | Cost |
|---|---|---|
| `patterns` | Stock connective phrasing, bullet-and-label structure, dash asides | 2 ms |
| `stats` | Type-token ratio, sentence-length burstiness, commas per sentence | 3 ms |
| `uniformity` | Spread between shortest and longest sentence, paragraph size consistency | 3 ms |
| `repetition` | Repeated-bigram rate over the whole passage | 4 ms |

---

## Data structures and algorithms

The DSA layer is not decoration — each structure does a job, and all of it is visible live in
the page's "How the engine decided" panel.

| Structure | Where | Why |
|---|---|---|
| **Heap** (`heapq`) | Signal scheduler | Runs the cheapest signal first and short-circuits when metadata is already decisive. Cuts average latency from the full-pipeline cost to a few milliseconds on most inputs. |
| **Merge sort** (hand-written) | Ranking | Orders signals by contribution = `score × weight`. Stable, `O(n log n)`, and written out rather than imported. |
| **Binary search** (`bisect`) | Threshold selection | Finds the largest confidence threshold whose measured false-positive rate stays inside the budget. `O(log n)` over the calibration table. |
| **Dict / Counter** | Token frequency | `O(1)` average lookup for word and bigram counts. |
| **Linked list** | Analysis trail | Append-only chain of steps, rendered as the decision log. |
| **Graph + BFS** | Conflict detection | An edge joins two signals pointing opposite ways; BFS yields the connected components, each reported as a conflict cluster. |
| **2-D array, row-major** | Pixels | Indexed `i*W + j` throughout, matching the standard representation. |

---

## How the verdict is reached

1. Signals are pushed into a min-heap keyed by cost and popped cheapest-first.
2. Any signal scoring ≥ 0.93 short-circuits the rest.
3. Available signals are combined as a weighted mean of their suspicion scores.
4. Confidence is the distance of that value from the decision boundary, on the side it landed.
5. The threshold comes from binary search over a calibration table, targeting a **15%**
   false-positive budget — deliberately loose, because these signals are weak and a wrong
   accusation against a real photograph is the harmful error.
6. If confidence falls below that threshold, **or** the conflict graph has any component,
   the verdict is **UNVERIFIABLE** and the report names the disagreement.

`UNVERIFIABLE` is a required output, not a failure state. A system that always answers is a
system that confidently mislabels real content.

---

## Worked examples

Measured on this build, not estimated:

| Input | Verdict | Confidence |
|---|---|---|
| Smooth 1024×1024 PNG, no metadata | SYNTHETIC | 0.70 |
| 1600×1200 JPEG with Canon EXIF and sensor noise | AUTHENTIC | 0.68 |
| Text with stock connectives and uniform sentences | SYNTHETIC | 0.73 |
| First-person narrative with varied sentence lengths | AUTHENTIC | 0.69 |
| Text mixing both styles | UNVERIFIABLE | 0.52 |

---

## Files

```
.
├── index.html     # the whole application: UI, JS, and the embedded Python engine
├── verifier.py    # the engine, standalone — CLI or importable module
└── README.md
```

`verifier.py` is the same source the page runs. Edit it, then re-embed it in `index.html`
between the `<script type="text/python" id="engine">` tags.

---

## Limitations

State these plainly rather than letting someone find them:

- **No trained model.** These are statistical heuristics. They catch obvious cases and miss
  good ones, and accuracy on current generators is well below a dedicated detector.
- **The calibration table is illustrative.** The threshold/FPR pairs in `THRESHOLD_TABLE` are
  placeholders. Replace them with numbers from your own labelled evaluation before quoting a
  false-positive rate.
- **C2PA presence is checked, signatures are not verified.** A manifest is treated as evidence,
  not proof.
- **No claim checking.** Text is never compared against an external reference source.
- **Text statistics are weak evidence.** A careful writer can defeat every one of them.
- **Small images and heavy re-encoding** degrade the pixel signals, because both remove the
  artefacts they measure.

---

## Requirements

- Python 3.9+ for the CLI. No third-party packages needed; Pillow is optional.
- A modern browser with WebAssembly, and internet access **once** for the Python runtime.

---

## Licence and use

A student project. Not a forensic instrument: an output here is evidence, not proof, and must
never be used to make a consequential accusation about a person or a publication.
