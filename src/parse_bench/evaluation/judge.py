"""Regrade one published ParseBench-2 subset with a blinded image panel."""

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from io import BytesIO
from pathlib import Path

from parse_bench.evaluation.blind_panel import NEON, OPUS, RUBRIC, SOL, Ballot, decide, request_ballot


def page_image(path: Path) -> bytes:
    """Make one identical, metadata-free PNG for all judges. ParseBench-2 cases contain one source page."""
    from PIL import Image, ImageOps

    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        with pdfium.PdfDocument(path) as doc:
            if len(doc) != 1:
                raise ValueError(f"Expected a single-page benchmark PDF: {path}")
            with closing(doc[0]) as page:
                scale = min(3.0, 2400 / max(page.get_size()))
                with closing(page.render(scale=scale)) as bitmap:
                    pixels = bitmap.to_pil().convert("RGB")
    else:
        with Image.open(path) as source:
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError(f"Expected a single image: {path}")
            rgba = ImageOps.exif_transpose(source).convert("RGBA")
            pixels = Image.new("RGB", rgba.size, "white")
            pixels.paste(rgba, mask=rgba.getchannel("A"))
    pixels.info.clear()
    pixels.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
    while True:
        stream = BytesIO()
        pixels.save(stream, format="PNG")
        if stream.tell() <= 4_500_000:
            return stream.getvalue()
        pixels.thumbnail(tuple(max(1, int(n * 0.85)) for n in pixels.size), Image.Resampling.LANCZOS)


def _records(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _candidates(path: Path, selected: set[str], known: set[str]) -> dict[str, str]:
    texts = {}
    for row in _records(path):
        key = row["request"]["example_id"]
        if key not in known:
            raise ValueError(f"Candidate record {key} in {path} is outside this subset")
        if key not in selected:
            continue
        if key in texts:
            raise ValueError(f"Duplicate candidate record {key} in {path}")
        output = row["output"]
        if output.get("task_type", "parse") != "parse" or not isinstance(output.get("markdown"), str):
            raise ValueError(f"Expected normalized parse Markdown for {key} in {path}")
        texts[key] = output["markdown"]
    return texts


def _file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _setup(db: sqlite3.Connection, config: dict) -> None:
    db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK (id = 1), config TEXT NOT NULL)")
    db.execute("""CREATE TABLE IF NOT EXISTS ballots (
        case_id TEXT, image_sha256 TEXT, model TEXT, swapped INTEGER, ballot TEXT NOT NULL,
        PRIMARY KEY (case_id, image_sha256, model, swapped))""")
    db.execute("""CREATE TABLE IF NOT EXISTS decisions (
        case_id TEXT PRIMARY KEY, image_sha256 TEXT, outcome TEXT NOT NULL, stage TEXT NOT NULL)""")
    serialized = json.dumps(config, sort_keys=True)
    with db:
        db.execute("INSERT OR IGNORE INTO run VALUES (1, ?)", (serialized,))
        if db.execute("SELECT config FROM run WHERE id = 1").fetchone()[0] != serialized:
            raise ValueError("This report belongs to different inputs or settings. Choose a new report path.")


def _grade(db, key: str, image: bytes, first: str, second: str, max_distance: int) -> str:
    digest = hashlib.sha256(image).hexdigest()

    def vote(model: str, swapped: bool) -> Ballot:
        slot = (key, digest, model, int(swapped))
        # Serialize a paid call for a slot. A successful earlier vote survives a later provider failure.
        with db:
            db.execute("BEGIN IMMEDIATE")
            saved = db.execute(
                "SELECT ballot FROM ballots WHERE case_id=? AND image_sha256=? AND model=? AND swapped=?", slot
            ).fetchone()
            if saved:
                return Ballot.model_validate_json(saved[0])
            a, b = (second, first) if swapped else (first, second)
            result = request_ballot(model, image, a, b)
            db.execute("INSERT INTO ballots VALUES (?, ?, ?, ?, ?)", (*slot, result.model_dump_json()))
        return result

    first_swapped = bool(hashlib.sha256(key.encode()).digest()[0] % 2)
    outcome, stage = decide(vote, first_swapped, max_distance)
    with db:
        db.execute("INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?)", (key, digest, outcome, stage))
    return outcome


def judge_subset(
    subset: str,
    first: str,
    second: str,
    report: str = "output/judgments.sqlite",
    limit: int | None = None,
    max_distance: int = 10,
    dry_run: bool = False,
) -> None:
    """Blindly compare two published subset JSONL files against the original page images.

    Args:
        subset: Dataset manifest such as data_parsebench-2/charts.jsonl, beside its source document directory.
        first: First pipeline's published results/<pipeline>/<subset>.jsonl.
        second: Second pipeline's file for the same subset.
        report: Local SQLite file with ballots and decisions. Reuse to resume or increase limit.
        limit: Maximum cases in deterministic hash order; omitted runs the whole subset.
        max_distance: Largest allowed spread of signed first-minus-second score margins in a consensus (0–200).
        dry_run: Validate the result pairing and render every selected page, with zero model calls.
    """
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    if type(max_distance) is not int or not 0 <= max_distance <= 200:
        raise ValueError("max_distance must be an integer between 0 and 200")
    manifest = Path(subset)
    root = manifest.resolve().parent
    docs = {}
    for row in _records(manifest):
        key = row["id"]
        path = (root / row["document"]).resolve()
        if key in docs or not path.is_relative_to(root):
            raise ValueError(f"Duplicate case or invalid document path: {key}")
        docs[key] = path
    keys = sorted(docs, key=lambda key: hashlib.sha256(key.encode()).digest())[:limit]
    if not keys:
        raise ValueError("Empty subset manifest")
    selected, known = set(keys), set(docs)
    left, right = (_candidates(Path(path), selected, known) for path in (first, second))
    if not dry_run:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    with closing(sqlite3.connect(":memory:" if dry_run else report, timeout=120)) as db:
        if not dry_run:
            _setup(
                db,
                {
                    "protocol": 1,
                    "models": [OPUS, SOL, NEON],
                    "rubric": RUBRIC,
                    "max_distance": max_distance,
                    "subset_sha256": _file_hash(manifest),
                    "first_sha256": _file_hash(Path(first)),
                    "second_sha256": _file_hash(Path(second)),
                },
            )
        for key in keys:
            try:
                image = page_image(docs[key])
                if key not in left or key not in right:
                    missing = (
                        "both" if key not in left and key not in right else ("first" if key not in left else "second")
                    )
                    outcome = f"missing_{missing}"
                    if not dry_run:
                        with db:
                            db.execute(
                                "INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?)",
                                (key, hashlib.sha256(image).hexdigest(), outcome, "input"),
                            )
                elif dry_run:
                    outcome = "ready"
                else:
                    outcome = _grade(db, key, image, left[key], right[key], max_distance)
                counts[outcome] += 1
            except Exception as exc:
                raise RuntimeError(f"Could not judge {key}: {exc}") from exc
    print(json.dumps({"selected": len(keys), "dry_run": dry_run, "outcomes": counts}, sort_keys=True))
