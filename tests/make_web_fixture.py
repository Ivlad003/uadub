"""A work folder for trying the web editor without models: a test-pattern video and beeps for speech.

    python tests/make_web_fixture.py DIR [--parts N] [--hevc] [--serve]

DIR gets `talk.mp4` and the work folder `talk.uadub/` as a finished run would leave it (`--hevc`:
`talk.mkv`, which a browser cannot play, so the editor makes its proxy). `--serve` opens the editor on
it with a stub in place of the pipeline: «Застосувати» imports the edits and "voices" each line as one
beep per syllable, so a changed text is audible and visible without any model.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from uadub import audio as A  # noqa: E402
from uadub.config import STAGES, Options  # noqa: E402
from uadub.fit import place_clips  # noqa: E402
from uadub.review import REVIEW, export_review, import_review, review_hash  # noqa: E402
from uadub.textnorm import syllables, to_speech_text  # noqa: E402

RATE = 5.5  # syllables per second of the fake voice
LINES = [  # (seconds, gender, source, translation, spoken text)
    (2.6, "female", "Welcome to the old castle on the hill.", "Ласкаво просимо до старого замку на пагорбі.", ""),
    (3.2, "female", "The lock on this gate is five hundred years old.", "Замок на цій брамі має п'ятсот років.",
     "Зам+ок на цій брамі має п'ятсот років."),
    (2.4, "male", "It weighs 12 kilograms.", "Він важить 12 кілограмів.", "Він важить дванадцять кілограмів."),
    (3.0, "male", "The key was kept by the head of the guard.", "Ключ зберігав начальник варти.", ""),
    (2.2, "female", "Nobody could open it without him.", "Без нього ніхто не міг його відчинити.", ""),
    (3.4, "female", "In 1648 the castle survived a long siege.", "У 1648 році замок витримав довгу облогу.",
     "У тисяча шістсот сорок восьмому році замок витримав довгу облогу."),
    (1.6, "male", "Look at the walls.", "Погляньте на мури, які будували понад сорок років із місцевого каменю.", ""),
    (2.8, "male", "They are three meters thick.", "Вони завтовшки три метри.", ""),
    (2.5, "female", "This road leads to the river.", "Ця дорога веде до річки.", ""),
    (3.1, "female", "Merchants paid a toll for every cart.", "Купці платили мито за кожен віз.", ""),
    (2.0, "male", "OK, let's go inside.", "OK, let's go inside.", ""),
    (3.3, "male", "The great hall is on the second floor.", "Велика зала розташована на другому поверсі.", ""),
    (2.7, "female", "Mind the stairs, they are steep.", "Обережно на сходах, вони круті.", ""),
    (2.9, "female", "Thank you for visiting us today.", "Дякуємо, що завітали до нас сьогодні.", ""),
]
GAPS = [0.8, 0.5, 1.1, 0.4, 0.9, 0.6, 1.3, 0.5, 1.0, 0.4, 1.2, 0.6, 0.5, 0.7]  # before each line
UNTRANSLATED = {11}  # line numbers (from 1) the "translator" gave up on
TAIL = 1.5  # seconds after the last line


def beeps(n_syl: int, length: float, hz: float, sr: int) -> np.ndarray:
    """`n_syl` pulses of a tone in `length` seconds: the fake voice."""
    t = np.arange(max(1, round(length * sr)), dtype=np.float32) / sr
    env = np.abs(np.sin(math.pi * max(1, n_syl) * t / max(length, 1e-3))) ** 0.6
    return (0.25 * env * np.sin(2 * math.pi * hz * t)).astype(np.float32)


def timeline() -> tuple[list[dict], float]:
    units, t = [], 0.0
    for i, ((dur, gender, src, uk, tts), gap) in enumerate(zip(LINES, GAPS), 1):
        t += gap
        u = {"id": i, "start": round(t, 3), "end": round(t + dur, 3), "text": src, "uk": uk, "gender": gender,
             "max_syl": max(3, math.floor(dur * RATE)), "max_words": max(2, round(dur * RATE / 2.4))}
        if tts:
            u["tts"] = tts
        if i in UNTRANSLATED:
            u["untranslated"] = True
        units.append(u)
        t += dur
    return units, round(t + TAIL, 3)


def set_slots(units: list[dict], duration: float) -> None:
    for u, nxt in zip(units, [*units[1:], None]):
        u["slot_end"] = round(min(nxt["start"] - 0.05, u["end"] + 1.5) if nxt else min(duration, u["end"] + 1.0), 3)


def spoken_syllables(u: dict) -> int:
    return syllables(to_speech_text(u.get("tts") or u.get("uk") or ""))


def voice(work: Path, opt: Options, duration: float, *, part: bool, log=None) -> None:
    """The stub's tts + mix: a clip per line, the placement the real mix computes, and the dub file."""
    sr = opt.sample_rate
    units = json.loads((work / "units.json").read_text(encoding="utf-8"))
    clips = work / "tts"
    clips.mkdir(exist_ok=True)
    for old in clips.glob("*.wav"):
        old.unlink()
    for k, u in enumerate(units, 1):
        n = spoken_syllables(u)
        y = beeps(n, n / RATE, 660.0 if u.get("gender") == "female" else 440.0, sr)
        A.write(clips / f"{u['id']:04d}.wav", y, sr)
        u["tts_len"] = round(len(y) / sr, 3)
        if log:
            log(k, len(units))
    placed = place_clips(units, [u["tts_len"] for u in units], max_speed=opt.max_speed)
    mix = 0.004 * np.random.default_rng(1).standard_normal(round(duration * sr)).astype(np.float32)
    for u, p in zip(units, placed):
        n = spoken_syllables(u)
        y = beeps(n, u["tts_len"] / p["speed"], 660.0 if u.get("gender") == "female" else 440.0, sr)
        at = round(p["start"] * sr)
        y = y[: max(0, len(mix) - at)]
        mix[at: at + len(y)] += y
        u.update(dub_start=round(p["start"], 3), speed=round(p["speed"], 3),
                 dub_end=round(p["start"] + len(y) / sr, 3))
    (work / "units.json").write_text(json.dumps(units, ensure_ascii=False, indent=2), encoding="utf-8")
    if part:  # a finished part keeps its dub as FLAC and no mix.wav
        A.write_flac(work / "dub.flac", mix, sr)
    else:
        A.write(work / "mix.wav", mix, sr)


def finish_state(work: Path, opt: Options) -> None:
    state = {s: opt.fingerprint(s) for s in STAGES}
    state["review_export"] = state["translate"]
    state["tts"]["review"] = review_hash(work)
    (work / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def make_input(path: Path, units: list[dict], duration: float, sr: int, hevc: bool) -> None:
    y = 0.01 * np.random.default_rng(0).standard_normal(round(duration * sr)).astype(np.float32)
    for u in units:
        length = u["end"] - u["start"]
        b = beeps(max(1, round(length * 4)), length, 300.0 if u.get("gender") == "female" else 200.0, sr)
        at = round(u["start"] * sr)
        y[at: at + len(b)] += b[: len(y) - at]
    wav = path.with_name("orig.wav")
    A.write(wav, y, sr)
    codec = ["-c:v", "libx265", "-tag:v", "hvc1"] if hevc else ["-c:v", "libx264"]
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size=640x360:rate=25:duration={duration}", "-i", str(wav), *codec,
                    "-pix_fmt", "yuv420p", "-g", "25", "-c:a", "aac", "-b:a", "128k", "-shortest", str(path)],
                   check=True)
    wav.unlink()


def make(root: Path, parts: int = 0, hevc: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    units, duration = timeline()
    inp = root / ("talk.mkv" if hevc else "talk.mp4")
    work = root / "talk.uadub"
    work.mkdir(exist_ok=True)
    opt = Options(input=str(inp), output=str(root / "talk.uk.mp4"), workdir=str(work), voice="st", llm="fixture",
                  part_minutes=(duration / parts / 60 if parts else None))
    make_input(inp, units, duration, opt.sample_rate, hevc)
    duration = A.duration(inp)
    opt.save(work / "options.json")
    if not parts:
        set_slots(units, duration)
        (work / "units.json").write_text(json.dumps(units, ensure_ascii=False, indent=2), encoding="utf-8")
        (work / "meta.json").write_text(json.dumps({"duration": duration}), encoding="utf-8")
        voice(work, opt, duration, part=False)
        export_review(work)
        finish_state(work, opt)
        return work
    cuts = [0.0]
    for k in range(1, parts):  # cut in the pause nearest to an even split
        gaps = [(a["end"] + b["start"]) / 2 for a, b in zip(units, units[1:])]
        cuts.append(round(min(gaps, key=lambda g: abs(g - duration * k / parts)), 3))
    cuts.append(duration)
    plan = {"duration": duration, "sample_rate": opt.sample_rate, "part_minutes": opt.part_minutes, "input": str(inp),
            "parts": [{"n": k + 1, "start": a, "end": b, "pause": 0.5, "fallback": False}
                      for k, (a, b) in enumerate(zip(cuts, cuts[1:]))]}
    (work / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    from dataclasses import replace

    for p in plan["parts"]:
        w = work / "parts" / f"{p['n']:02d}"
        w.mkdir(parents=True, exist_ok=True)
        po = replace(opt, workdir=str(w), clip_start=p["start"], clip_end=p["end"],
                     output=str(root / "talk.uk.parts" / f"{p['n']:02d}.uk.mp4"))
        po.save(w / "options.json")
        mine = [dict(u) for u in units if p["start"] <= u["start"] < p["end"]]
        for i, u in enumerate(mine, 1):
            u.update(id=i, start=round(u["start"] - p["start"], 3), end=round(u["end"] - p["start"], 3))
        set_slots(mine, p["end"] - p["start"])
        (w / "units.json").write_text(json.dumps(mine, ensure_ascii=False, indent=2), encoding="utf-8")
        (w / "meta.json").write_text(json.dumps({"duration": p["end"] - p["start"]}), encoding="utf-8")
        voice(w, po, p["end"] - p["start"], part=True)
        export_review(w)
        finish_state(w, po)
    (work / "state.json").write_text(json.dumps({"failed": {}}, ensure_ascii=False), encoding="utf-8")
    return work


def apply(work: Path) -> None:
    """The stub pipeline behind «Застосувати»: what `uadub --rerun` prints and changes, with beeps."""
    opt = Options.load(work / "options.json")
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8")) if (work / "plan.json").exists() else None
    print(f"uadub: {Path(opt.input).name} → {Path(opt.output).name}  (голос: {opt.voice}, LLM: {opt.llm})\n", flush=True)
    jobs = ([(work / "parts" / f"{p['n']:02d}", p["end"] - p["start"], f"[частина {p['n']}/{len(plan['parts'])}] ")
             for p in plan["parts"]] if plan else
            [(work, json.loads((work / "meta.json").read_text(encoding="utf-8"))["duration"], "")])
    t_all = time.time()
    for w, duration, tag in jobs:
        po = Options.load(w / "options.json")
        state = json.loads((w / "state.json").read_text(encoding="utf-8"))
        for i, stage in enumerate(STAGES[:4], 1):
            print(f"{tag}[{i}/7] {stage} — вже готово, пропускаю", flush=True)
        if (w / REVIEW).exists() and state.get("review_export") == state.get("translate"):
            n = import_review(w)
            if n:
                print(f"   • застосовано правки з {REVIEW}: {n} реплік", flush=True)
        fp = po.fingerprint("tts") | {"review": review_hash(w)}
        if state.get("tts") == fp:
            for i, stage in enumerate(STAGES[4:], 5):
                print(f"{tag}[{i}/7] {stage} — вже готово, пропускаю", flush=True)
            continue
        print(f"{tag}[5/7] Озвучую (заглушка: сигнал на кожен склад)…", flush=True)

        def bar(k: int, n: int) -> None:
            time.sleep(0.12)
            sys.stderr.write(f"\r{100 * k // n:3d}%|{'█' * (20 * k // n):<20}| {k}/{n}")
            sys.stderr.flush()

        voice(w, po, duration, part=bool(plan), log=bar)
        sys.stderr.write("\n")
        print("   ✓ озвучено", flush=True)
        for i, title in ((6, "Зводжу звук"), (7, "Збираю відео")):
            print(f"{tag}[{i}/7] {title}…", flush=True)
            time.sleep(0.4)
            print("   ✓ 0.4 с", flush=True)
        state.update({s: po.fingerprint(s) for s in STAGES[4:]})
        state["tts"] = fp
        (w / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nГотово за {(time.time() - t_all) / 60:.1f} хв (заглушка: відео не збирається).", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--parts", type=int, default=0, help="make a long-video folder with this many parts")
    ap.add_argument("--hevc", action="store_true", help="HEVC in Matroska: the editor has to make a proxy")
    ap.add_argument("--serve", action="store_true", help="open the editor on the folder, with the stub pipeline")
    ap.add_argument("--apply", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.apply:
        apply(args.dir.resolve())
        return
    work = make(args.dir.resolve(), args.parts, args.hevc)
    print(work)
    if args.serve:
        from uadub.web.app import serve

        serve(work, apply_cmd=[sys.executable, str(Path(__file__).resolve()), "--apply", str(work)])


if __name__ == "__main__":
    main()
