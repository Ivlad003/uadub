"""A work folder as the web editor sees it: project, parts and line records, and saving a line.

Nothing here knows about HTTP. Edits are written to `review.md` and `.review-export.json` the way a
hand edit of `review.md` would end up; `units.json` is only read (the pipeline imports the edits).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

from ..config import Options
from ..fit import SPILL
from ..review import (REVIEW, SNAPSHOT, block_header, carry_marks, export_review, line_stats, parse_review,
                      resolved_edit, review_hash, set_line, to_plus)

MAX_TEXT = 2000  # characters of one text field


class Conflict(Exception):
    """The line in review.md is not the one the edit started from."""

    def __init__(self, record: dict):
        super().__init__("conflict")
        self.record = record


@dataclass(frozen=True)
class Part:
    n: int
    start: float  # range in the input, seconds
    end: float
    work: Path


def read_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_text(path: Path, text: str) -> None:
    """Replace a file in one step, so a pipeline reading it sees the old or the new text, never half."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_parts(master: Path) -> list[Part]:
    """The parts of a long video (plan.json), or one part that is the work folder itself."""
    master = Path(master)
    plan = read_json(master / "plan.json", None)
    if isinstance(plan, dict) and plan.get("parts"):
        return [Part(int(p["n"]), float(p["start"]), float(p["end"]), master / "parts" / f"{int(p['n']):02d}")
                for p in plan["parts"]]
    meta = read_json(master / "meta.json", {})
    return [Part(1, 0.0, float(meta.get("duration") or 0.0), master)]


def review_valid(work: Path) -> bool:
    """review.md belongs to the current translation (the rule `cli._review_step` imports by)."""
    state = read_json(work / "state.json", {})
    return (work / REVIEW).exists() and bool(state.get("translate")) and state.get("review_export") == state.get("translate")


def tts_key(work: Path, opt: Options) -> dict:
    """The tts stage's fingerprint as `cli.run_pipeline` would compute it for this folder now."""
    return replace(opt, workdir=str(work)).fingerprint("tts") | {"review": review_hash(work)}


def ensure_review(work: Path, opt: Options, preview=None) -> bool:
    """Export review.md when it is missing or belongs to an older translation, as the --review pause
    does. True when it was written. Nothing happens while the folder has no translation.

    The export puts the texts of units.json into new files, and those files are part of the tts
    fingerprint. A dub that was current stays current: its fingerprint is moved to the new files, so
    opening the editor does not make the next run re-voice everything.
    preview: optional `(uk, tts) -> str` for the НАГОЛОСИ lines (see `save_line`)."""
    state_path = work / "state.json"
    state = read_json(state_path, {})
    if not state.get("translate") or not (work / "units.json").exists() or review_valid(work):
        return False
    current = state.get("tts") is not None and state.get("tts") == tts_key(work, opt)
    export_review(work, preview=(lambda u: preview(u.get("uk", ""), u.get("tts") or "")) if preview else None)
    state["review_export"] = state.get("translate")
    if current:
        state["tts"] = tts_key(work, opt)
    write_text(state_path, json.dumps(state, ensure_ascii=False, indent=2))
    return True


def pending(work: Path, opt: Options) -> bool:
    """The folder's result does not reflect its review.md and stress dictionaries: the next run redoes it."""
    state = read_json(work / "state.json", {})
    if not state.get("translate"):
        return False
    if opt.only == "translation":  # no dub: the run only merges the edits into the text files
        return any(r["edited"] for r in line_records(work))
    return state.get("tts") != tts_key(work, opt) or "mix" not in state or "mux" not in state


def _voiced(u: dict) -> tuple[str, str]:
    """The texts in units.json in review.md's form: `+` marks, an empty TTS when it repeats UK."""
    uk = u.get("uk", "")
    tts = to_plus(u["tts"]) if u.get("tts") else ""
    return uk, "" if tts == uk else tts


def _record(u: dict, uk: str, tts: str, work: Path) -> dict:
    v_uk, v_tts = _voiced(u)
    clip = None
    if u.get("tts_len") and "dub_start" in u and "dub_end" in u:
        clip = {"len": u["tts_len"], "dub_start": u["dub_start"], "dub_end": u["dub_end"],
                "speed": u.get("speed", 1.0), "over_slot": u["dub_end"] > u["slot_end"] + SPILL + 0.05,
                "file": (work / "tts" / f"{u['id']:04d}.wav").exists()}
    return {"id": u["id"], "start": u["start"], "end": u["end"], "slot_end": u["slot_end"],
            "gender": u.get("gender"), "src": u.get("text", ""), "uk": uk, "tts": tts,
            "voiced": {"uk": v_uk, "tts": v_tts}, "edited": (uk, tts) != (v_uk, v_tts),
            **line_stats(u, uk, tts), "clip": clip,
            # the translator gave up and left the source text; true until the user writes a translation
            "untranslated": bool(u.get("untranslated")) and uk == u.get("text", "")}


def _current(work: Path, units: list[dict]) -> dict[int, tuple[str, str]]:
    """{id: (uk, tts)} as the next run will read them: review.md over units.json, when it is valid."""
    if not review_valid(work):
        return {}
    edits = parse_review((work / REVIEW).read_text(encoding="utf-8"))
    snap = read_json(work / SNAPSHOT, {})
    return {u["id"]: resolved_edit(edits[u["id"]], snap.get(str(u["id"]), {}), u) for u in units if u["id"] in edits}


def line_records(work: Path) -> list[dict]:
    units = read_json(work / "units.json", [])
    current = _current(work, units)
    return [_record(u, *current.get(u["id"], _voiced(u)), work) for u in units]


def _clean(text) -> str:
    if not isinstance(text, str):
        raise ValueError("text")
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_TEXT:
        raise ValueError("long")
    return text


def save_line(work: Path, uid: int, uk, tts, base: dict | None = None, *, preview=None) -> tuple[dict, str | None]:
    """Write one line's translation and spoken text into review.md and return (its record, a note).

    base: {"uk", "tts"} the edit started from; when the file holds something else (a hand edit, an
    agent) nothing is written and Conflict carries the current record.
    preview: optional `(uk, tts) -> str` giving the block's read-only НАГОЛОСИ line (StyleTTS2).
    Note «tts_mismatch»: the translation was rewritten and the spoken text, which was more than the
    old translation with stress marks, was left as it is. Raises KeyError for an unknown line,
    ValueError for bad texts, LookupError when review.md is not the current translation's."""
    uk, tts = _clean(uk), _clean(tts)
    units = read_json(work / "units.json", [])
    u = next((x for x in units if x.get("id") == uid), None)
    if u is None:
        raise KeyError(uid)
    current = _current(work, units)
    if uid not in current:
        raise LookupError("review")
    cur_uk, cur_tts = current[uid]
    if base is not None and (base.get("uk"), base.get("tts")) != (cur_uk, cur_tts):
        raise Conflict(_record(u, cur_uk, cur_tts, work))
    note = None
    if tts and tts == cur_tts and uk != cur_uk:  # the translation changed under an untouched spoken text
        carried = carry_marks(cur_uk, cur_tts, uk)
        if carried is None:
            note = "tts_mismatch"
        else:
            tts = carried
    if tts == uk:
        tts = ""
    path = work / REVIEW
    text = set_line(path.read_text(encoding="utf-8"), uid, uk, tts, header=block_header(u, uk, tts),
                    stress=preview(uk, tts) if preview else None)
    write_text(path, text)
    snap = read_json(work / SNAPSHOT, {})
    snap[str(uid)] = {"uk": uk, "tts": tts}  # both fields were set on purpose: the next import takes them as they are
    write_text(work / SNAPSHOT, json.dumps(snap, ensure_ascii=False))
    return _record(u, uk, tts, work), note


def says_word(work: Path, word: str) -> bool:
    """Whether a line of this folder, as it will be read aloud, has this word form (no stress marks, any case)."""
    from ..stress import _WORD
    from ..textnorm import to_speech_text

    plain = lambda w: w.replace("+", "").replace("\u0301", "").replace("’", "'").replace("ʼ", "'").lower()  # noqa: E731
    want = plain(word)
    return any(plain(w) == want for r in line_records(work) for w in _WORD.findall(to_speech_text(r["tts"] or r["uk"])))


def part_info(part: Part, opt: Options) -> dict:
    units = read_json(part.work / "units.json", None)
    lines = units if isinstance(units, list) else []
    state = read_json(part.work / "state.json", {})
    return {"n": part.n, "start": part.start, "end": part.end, "lines": len(lines),
            "translated": bool(state.get("translate")) and any(u.get("uk") for u in lines),
            "pending": pending(part.work, opt)}


def project_info(master: Path) -> dict:
    master = Path(master)
    opt = Options.load(master / "options.json")
    state = read_json(master / "state.json", {})
    parts = load_parts(master)
    failed = state.get("failed") if isinstance(state.get("failed"), dict) else {}
    return {"name": Path(opt.input).name, "input": opt.input, "output": opt.output, "voice": opt.voice,
            "engine": opt.engine, "source_lang": opt.text_lang, "only": opt.only,
            "split": (master / "plan.json").exists() and len(parts) > 0 and parts[0].work != master,
            "duration": parts[-1].end if parts else 0.0, "failed": failed,
            "parts": [part_info(p, opt) for p in parts]}
