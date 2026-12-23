"""Command line entry point: `uadub video.mp4` → video.uk.mp4 (+ .srt)."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

from .config import (CLOUD_DEFAULT_FEMALE, CLOUD_DEFAULT_MALE, CLOUD_LLM, CLOUD_TTS, CLOUD_VOICES, DEFAULT_LLM,
                     DEFAULT_SEP_MODEL, FAST_SEP_MODEL, LANGS, OMNI_MODEL, ST_MODEL, ST_SPACE, ST_VOICES, STAGES,
                     UKR_VOICES, WHISPER_ASR, Options, default_llm, find_cloud_voice, find_st_voice)

HEAVY = {"separate", "asr", "translate", "tts"}  # each gets a fresh process → memory fully freed
STAGE_TITLES = {
    "extract": "Витягую аудіо",
    "separate": "Відокремлюю голос від фону",
    "asr": "Розпізнаю мову оригіналу",
    "translate": "Перекладаю українською (локальна LLM)",
    "tts": "Озвучую українською",
    "mix": "Зводжу звук",
    "mux": "Збираю відео",
}

EMOTION_DEFAULT = 0.6

VOICE_HELP = (
    "Два типи голосів. Точні наголоси, без клонування (StyleTTS2): st (чоловічий), st:<ім'я> (31 голос, "
    "див. --list-voices), duo:st (чоловік/жінка за висотою голосу мовця). "
    "Клонування, але наголоси бувають неточні (OmniVoice): "
    "clone — голос оригінального спікера; "
    "clone:/шлях/до/зразка.wav — клонувати голос із вашого зразка (наприклад, українського диктора); "
    "omni:'female, young adult' — згенерувати голос за описом (OmniVoice); "
    "duo — два голоси OmniVoice, чоловічий/жіночий за висотою голосу мовця (для фільмів і дорам); "
    "duo:dmytro,tetiana — те саме швидкими готовими голосами. "
    "Швидкі прості голоси (роботизовані): dmytro (за замовч.), oleksa, mykyta, tetiana, lada. "
    "Хмарний голос через OpenRouter (не офлайн, платно, без локальних моделей; розуміє наголоси): "
    "openrouter (Dmytro), openrouter:<ім'я> (див. --list-voices), duo:openrouter (чоловік/жінка), "
    "openrouter:<модель>@<голос> — інша модель OpenRouter"
)


def cloud_parts(opt: Options, state: dict | None = None, redo: str | None = None) -> list[str]:
    """What a run with these options sends to openrouter.ai, in the user's words; empty = nothing.
    With the work folder's `state`, recognition and translation that are done and still current are
    left out. The voice is always named: an edited line is voiced again."""
    from .llm import is_openrouter_llm

    done, stale = set(), state is None
    for stage in STAGES:
        stale = stale or redo == stage or state.get(stage) != opt.fingerprint(stage)
        if not stale:
            done.add(stage)
    parts = []
    if opt.asr_backend == "openrouter" and not opt.subs and "asr" not in done:
        parts.append("звук відео (розпізнавання)")
    if is_openrouter_llm(opt.llm) and "translate" not in done:
        parts.append("текст відео (переклад)")
    if opt.engine == "cloud" and opt.only not in TEXT_MODES:
        parts.append("український текст (озвучення)")
    return parts


def _env_defaults() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("PYTHONUTF8", "1")  # UTF-8 console for spawn stage children on Windows


def _child(stage: str, workdir: str) -> None:
    _env_defaults()
    from .stages import STAGE_FUNCS

    STAGE_FUNCS[stage](Options.load(Path(workdir) / "options.json"))


def _run_stage(stage: str, opt: Options) -> None:
    if stage not in HEAVY:
        from .stages import STAGE_FUNCS

        try:
            STAGE_FUNCS[stage](opt)
        except RuntimeError as e:  # ffmpeg failures: the message already holds the useful part
            raise SystemExit(f"\nЕтап «{stage}» завершився з помилкою:\n{e}") from None
        return
    proc = mp.get_context("spawn").Process(target=_child, args=(stage, str(opt.work)))
    proc.start()
    try:
        proc.join()
    except KeyboardInterrupt:
        proc.terminate()
        proc.join()
        raise
    if proc.exitcode != 0:
        raise SystemExit(f"\nЕтап «{stage}» завершився з помилкою (код {proc.exitcode}). Подробиці вище.\n"
                         f"Після виправлення просто запустіть ту саму команду — готові етапи буде пропущено.")


def _save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def _terms_hint(domain: str | None) -> str:
    if domain:
        return (f"Фаховий переклад («{domain}»): терміни як у фахівців, усталені англіцизми лишаються\n"
                "      (фреймворк, деплой); кнопки й меню — як на екрані («Use this model»). Без «юзати», «дефолтний».")
    return ("Без англіцизмів: кнопки, меню й терміни — українською («Use this model» → «Використати цю модель»);\n"
            "      латиницею лише власні назви (LM Studio, Hugging Face). Ніяких «юз зіс модел», «брауз», «рантайм».")


_STRESS_RULE = {
    "st": "+ перед наголошеною голосною (зам+ок), лише в TTS: і stress.txt, один на слово; рядок НАГОЛОСИ:\n"
          "      показує, як буде прочитано. Перевірити слово: uadub --stress-lookup замок",
    "ukr": "+ перед наголошеною голосною (зам+ок), лише в TTS: і stress.txt — синтезатор його розуміє.\n"
           "      Перевірити слово: uadub --stress-lookup замок",
    "omni": "у цього голосу + дає англійський акцент — лише для слів, які ви почули неправильно "
            "(для точних наголосів: --voice st)",
}


class UserStop(SystemExit):
    """The user deliberately stopped the run (review pause): a long run must not go on to the next part."""


def _review_pause(opt: Options, state: dict, state_path: Path, review: bool, review_with: str | None,
                  force_agent: bool = False) -> None:
    from .review import AGENTS, LOCAL_STRESS, REVIEW, agent_prompt, export_review, review_domain, run_agent
    from .stress import DEFAULT_DICT
    from .term import agent_command_line, copy_to_clipboard, link, open_in_editor

    w = opt.work
    if not (w / REVIEW).exists() or state.get("review_export") != state.get("translate"):
        export_review(w)
        state["review_export"] = state.get("translate")
        _save_state(state_path, state)
    else:
        from .review import refresh_agents

        refresh_agents(w)  # instructions follow the current uadub version; review.md keeps your edits
    if review_with:
        done = state.get("agent_review") or {}
        if done.get("spec") == review_with and done.get("translate") == state.get("translate") and not force_agent:
            print(f"   • сценарій уже перевірено агентом ({review_with}) — пропускаю "
                  f"(ще раз: --redo review)", flush=True)
        elif run_agent(review_with, w):  # a failed or missing agent reviewed nothing: try again next run
            state["agent_review"] = {"spec": review_with, "translate": state.get("translate")}
            _save_state(state_path, state)
    if not review:
        print(f"   • сценарій: {link(w / REVIEW)}", flush=True)
        return
    domain = review_domain(w)
    prompt = agent_prompt(opt.engine, domain)
    claude_cmd = agent_command_line(w, prompt, platform=sys.platform)
    opencode_cmd = agent_command_line(w, prompt, platform=sys.platform, agent="opencode run")
    src = opt.text_lang
    pronounce = Path.home() / ".config" / "uadub" / "pronounce.txt"
    print(f"""
⏸  Пауза перед озвученням: перевірте переклад і вимову, потім натисніть Enter.

ФАЙЛИ (клікніть або скопіюйте шлях)
   Сценарій для правок:       {link(w / REVIEW)}
   Оригінал із таймінгами:    {link(w / f"{src}.srt")}
   Наголоси цього відео:      {link(w / LOCAL_STRESS)}
   Наголоси для всіх відео:   {link(DEFAULT_DICT)}
   Вимова назв (усі відео):   {link(pronounce)}   (рядки «LM Studio = ел-ем студіо»)
   Інструкція для агента:     {link(w / AGENTS)}

ЯК ЧИТАТИ review.md (один блок — одна репліка)
   ## 0007  00:12.3–00:15.8 · чол. голос · слот 3.5 с · складів 17/19   ← не змінювати
   {src.upper()}:  оригінал (розпізнаний автоматично, можливі помилки)     ← не змінювати
   UK:  переклад, він же субтитри                                      ← правити
   TTS: як читати вголос; порожньо = читати як UK                      ← правити
   НАГОЛОСИ: як синтезатор поставить наголоси (лише голос st)          ← не змінювати

ПРАВИЛА
   1. Спершу прочитайте оригінал цілком: перекладаємо за змістом і логікою мовця, а не дослівно.
      Речення можна перебудовувати; помилки розпізнавання в оригіналі — перекладати те, що мали на увазі.
   2. Ідіоми й крилаті вирази — українськими відповідниками, не дослівно:
      a piece of cake → простіше простого · break the ice → розтопити кригу · once in a blue moon → раз на сто років
      · when it comes to → коли йдеться про. Слова-паразити (kind of, you know, like) зазвичай пропускаємо.
   3. {_terms_hint(domain)}
   4. Довжина: «складів X/Y» — Y уміщається в таймінг; до +10 % можна, «⚠ задовго» — скоротіть.
   5. Рід: «чол./жін. голос» у заголовку — хто говорить (я зробив / я зробила); співрозмовник — зі змісту.
   6. TTS: числа й дати словами в правильному відмінку («о 8:30» → «о восьмій тридцять»),
      назви кирилицею так, як їх вимовляють (GitHub → ґітхаб, API → ей-пі-ай).
   7. Наголос: {_STRESS_RULE.get(opt.engine, _STRESS_RULE["omni"])}.
      Слово, що повторюється з помилкою, — у stress.txt (один рядок: кілом+етр).

АГЕНТ (Claude Code або opencode в іншому вікні терміналу; правила для нього — в AGENTS.md)
   {claude_cmd}
   {opencode_cmd}
""", flush=True)
    if not sys.stdin.isatty():
        raise UserStop("Запустіть ту саму команду без --review, щоб озвучити з правками.")
    while True:
        answer = input("Enter — озвучити з правками · o — відкрити сценарій · s — наголоси відео · "
                       "c — скопіювати команду для Claude Code · q — вийти: ").strip().lower()
        if answer == "":
            return
        if answer in ("q", "й", "quit", "exit"):
            raise UserStop("Зупинено. Щоб озвучити з правками, запустіть ту саму команду без --review.")
        if answer in ("o", "щ"):
            open_in_editor(w / REVIEW)
        elif answer in ("s", "і", "ы"):
            open_in_editor(w / LOCAL_STRESS)
        elif answer in ("c", "с"):
            print("   ✓ скопійовано в буфер обміну" if copy_to_clipboard(claude_cmd) else f"   {claude_cmd}")


def run_pipeline(opt: Options, *, redo: str | None = None, stop_after: str | None = None,
                 review: bool = False, review_with: str | None = None, text: bool = False,
                 prefix: str = "", summary: bool = True) -> None:
    w = opt.work
    w.mkdir(parents=True, exist_ok=True)
    opt.save(w / "options.json")
    state_path = w / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    dirty = False
    t_all = time.time()
    titles = dict(STAGE_TITLES)
    from .llm import is_agent_llm

    if is_agent_llm(opt.llm):
        titles["translate"] = f"Перекладаю українською ({opt.llm.partition(':')[0]})"
    elif opt.llm.startswith("openrouter:"):
        titles["translate"] = "Перекладаю українською (OpenRouter, хмара)"
    elif opt.llm.startswith("ollama:"):
        titles["translate"] = "Перекладаю українською (локальна LLM, Ollama)"
    titles["asr"] = ("Читаю субтитри" if opt.subs
                     else f"Розпізнаю {LANGS.get(opt.source_lang, (opt.source_lang,))[0]} мову"
                     + (" (OpenRouter, хмара)" if opt.asr_backend == "openrouter" else ""))
    if opt.engine == "cloud":
        titles["tts"] = "Озвучую українською (OpenRouter, хмара)"
    if opt.text_lang == "uk":
        titles["translate"] = "Готую український текст (субтитри вже українською)"
    if opt.only == "transcript":
        titles["translate"] = f"Вичитую транскрипцію ({opt.llm.partition(':')[0] if opt.llm.count(':') else 'локальна LLM'})"
    if opt.only == "audio":
        titles["mux"] = "Збираю аудіо"
    for i, stage in enumerate(STAGES, 1):
        fp = opt.fingerprint(stage)
        if stage == "tts" and state.get("translate"):
            from .review import review_hash

            _review_step(opt, state, state_path, review, review_with, redo)
            fp = opt.fingerprint(stage)  # again: the review may have added words to stress.txt
            fp["review"] = review_hash(w)
        if redo == stage:
            dirty = True
        if not dirty and state.get(stage) == fp:
            print(f"{prefix}[{i}/{len(STAGES)}] {titles[stage]} — вже готово, пропускаю", flush=True)
            if stage == stop_after:
                _after_stop(opt, state, state_path, stage, review, review_with, redo, text, summary, t_all)
                return
            continue
        dirty = True
        for s in STAGES[STAGES.index(stage):]:
            state.pop(s, None)
        if "translate" not in state:  # a new translation: the review of the old one no longer applies
            state.pop("review_export", None)
            state.pop("agent_review", None)
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        print(f"{prefix}[{i}/{len(STAGES)}] {titles[stage]}…", flush=True)
        t0 = time.time()
        _run_stage(stage, opt)
        print(f"   ✓ {time.time() - t0:.1f} с", flush=True)
        state[stage] = fp
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        if stage == stop_after:
            _after_stop(opt, state, state_path, stage, review, review_with, redo, text, summary, t_all)
            return
    if not summary:
        return
    from .term import link

    print(f"\nГотово за {(time.time() - t_all) / 60:.1f} хв:\n"
          f"   {'Аудіо:' if opt.only == 'audio' else 'Відео:':<16}{link(opt.output)}\n"
          f"   Субтитри:       {link(Path(opt.output).with_suffix('.srt'))}\n"
          f"   Робоча папка:   {link(w)}")
    _print_texts(opt, text)


TEXT_MODES = ("transcript", "translation")  # --only values whose deliverable is text


def _review_step(opt: Options, state: dict, state_path: Path, review: bool, review_with: str | None,
                 redo: str | None) -> None:
    """The review pause (--review / --review-with) and the import of review.md edits into units.json."""
    from .review import REVIEW, import_review

    w = opt.work
    if review or review_with:
        _review_pause(opt, state, state_path, review, review_with, force_agent=redo == "review")
    if (w / REVIEW).exists():
        if state.get("review_export") == state.get("translate"):
            n = import_review(w)
            if n:
                print(f"   • застосовано правки з {REVIEW}: {n} реплік", flush=True)
        else:
            print(f"   • {REVIEW} застарів (переклад змінився) — не застосовую", flush=True)


def _after_stop(opt: Options, state: dict, state_path: Path, stage: str, review: bool, review_with: str | None,
                redo: str | None, text: bool, summary: bool, t_all: float) -> None:
    """--stop-after / --only transcript|translation: the review of a text deliverable and the summary."""
    if stage == "translate" and opt.only == "translation" and state.get("translate"):
        _review_step(opt, state, state_path, review, review_with, redo)
    if not summary:
        return
    from .term import link

    if opt.only in TEXT_MODES:
        print(f"\nГотово за {(time.time() - t_all) / 60:.1f} хв:")
        _print_texts(opt, True)
        print(f"   Робоча папка:   {link(opt.work)}")
        return
    print(f"\nЗупинено після етапу «{stage}». Для зручного редагування перекладу запустіть з --review.")
    _print_texts(opt, text)


def _print_texts(opt: Options, enabled: bool) -> None:
    """--text (and the text modes of --only): the transcript and the translation as files, with links."""
    if not enabled:
        return
    from .term import link
    from .texts import write_texts

    files = write_texts(opt.work, opt.input, opt.output, opt.text_lang, only=opt.only)
    if not files:
        print("   (тексти з'являться після етапу перекладу)")
        return
    print("   Файли:" if opt.only in TEXT_MODES else "   Тексти:")
    for label, path in files:
        print(f"     {label + ':':<21}{link(path)}")


def default_output(inp: Path, *, has_video: bool, only: str | None) -> Path:
    """<name>.uk.<ext> next to the input: the input's container for a video, .m4a for audio-only
    input and for --only audio. Text modes never write it, but texts are placed next to it."""
    if only == "audio" or not has_video:
        ext = ".m4a"
    else:
        ext = inp.suffix.lower() if inp.suffix.lower() in {".mp4", ".mov", ".m4v", ".mkv"} else ".mkv"
    return inp.with_name(f"{inp.stem}.uk{ext}")


def _hf_cached(repo: str, cache: Path | None = None) -> bool:
    """A snapshot of `repo` sits in the Hub cache, whatever its files are called (StyleTTS2 ships config.yml)."""
    try:
        if cache is None:
            from huggingface_hub.constants import HF_HUB_CACHE

            cache = Path(HF_HUB_CACHE)
        snaps = cache / f"models--{repo.replace('/', '--')}" / "snapshots"
        return snaps.is_dir() and any(p.is_dir() and any(p.iterdir()) for p in snaps.iterdir())
    except Exception:
        return False


def prefetch_plan(opt: Options, all_engines: bool) -> dict:
    """What `--prefetch` downloads for this setup; pure, so it can be tested."""
    from .asr import CT2_WHISPER, ONNX_PARAKEET
    from .llm import is_local_mlx

    plan: dict = {"hf_repos": [], "onnx_models": [], "ct2_models": [], "ollama_models": []}
    if opt.asr_backend == "openrouter":
        pass  # recognition runs in the cloud: nothing to download
    elif opt.asr_backend == "mlx":
        plan["hf_repos"].append(opt.asr_model)
        if all_engines and WHISPER_ASR not in plan["hf_repos"]:
            plan["hf_repos"].append(WHISPER_ASR)  # other source languages (Korean, …)
    elif opt.asr_backend == "onnx":
        plan["onnx_models"].append(opt.asr_model)
        if all_engines:
            plan["ct2_models"].append(CT2_WHISPER)
    else:
        plan["ct2_models"].append(opt.asr_model)
        if all_engines:
            plan["onnx_models"].append(ONNX_PARAKEET)
    if is_local_mlx(opt.llm):
        plan["hf_repos"].append(opt.llm)
    elif opt.llm.startswith("ollama:"):
        plan["ollama_models"].append(opt.llm.partition(":")[2])
    if opt.engine == "cloud" and not all_engines:
        return plan  # the voice runs in the cloud too
    if all_engines or opt.engine == "omni":
        plan["hf_repos"].append(OMNI_MODEL)
    if all_engines or opt.engine == "st":
        plan["hf_repos"].append(ST_MODEL)
    return plan


def prefetch(opt: Options, all_engines: bool) -> None:
    """Download every model the chosen setup needs, so later runs work fully offline."""
    from huggingface_hub import snapshot_download

    plan = prefetch_plan(opt, all_engines)
    for repo in plan["hf_repos"]:
        print(f"• {repo}", flush=True)
        snapshot_download(repo)
    for name in plan["onnx_models"]:
        print(f"• {name} (onnx-asr)", flush=True)
        from .asr import _onnx_model_dir

        _onnx_model_dir(name)  # real files: onnxruntime refuses the symlinks of the HF cache
    for name in plan["ct2_models"]:
        print(f"• {name} (faster-whisper)", flush=True)
        from .asr import prefetch_ct2

        prefetch_ct2(name)
    for name in plan["ollama_models"]:
        print(f"• ollama pull {name}", flush=True)
        import shutil
        import subprocess

        if shutil.which("ollama"):
            subprocess.run(["ollama", "pull", name], check=False)
        else:
            print(f"   Ollama не встановлено — https://ollama.com; потім: ollama pull {name}", flush=True)
    print("• модель сепарації", opt.sep_model, flush=True)
    from audio_separator.separator import Separator

    from .config import CACHE_DIR

    Separator(model_file_dir=str(CACHE_DIR / "separator")).download_model_and_data(opt.sep_model)
    if all_engines or opt.engine == "ukr":
        print("• ukrainian-tts (+ словник наголосів)", flush=True)
        from .tts import UkrTTSEngine

        UkrTTSEngine("dmytro").synth("Перевірка наголосів.")
    if all_engines or opt.engine == "st":
        print("• StyleTTS2-ukrainian + голоси", flush=True)
        from huggingface_hub import hf_hub_download

        for name in ST_VOICES:
            hf_hub_download(ST_SPACE, f"voices/{name}.pt", repo_type="space")
    if all_engines or opt.engine == "omni":
        print("• OmniVoice: перший прогін", flush=True)
        from .tts import OmniEngine

        OmniEngine(steps=8).model.generate(text="Перевірка.", language="uk", num_step=4)
    print("• модель наголосів (stanza uk)", flush=True)  # needed by every engine (st) and by translate
    from .stress import StressFixer

    StressFixer("auto").apply("Старий замок.")
    print("\nУсе завантажено — далі uadub працює офлайн.")


def print_voices() -> None:
    from .config import ST_DEFAULT_FEMALE, ST_DEFAULT_MALE

    label = {"male": "чол.", "female": "жін.", "child": "дит."}
    print("Точні наголоси, без клонування — StyleTTS2-ukrainian (--voice st:<ім'я>):")
    for g in ("male", "female", "child"):
        names = [n for n, x in ST_VOICES.items() if x == g]
        if names:
            print(f"  {label[g]}: " + ", ".join(names))
    print(f"  за замовчуванням: st = {ST_DEFAULT_MALE}; duo:st = {ST_DEFAULT_MALE} + {ST_DEFAULT_FEMALE}")
    print("  приклад: --voice \"st:Марта Мольфар\"  (можна коротко: st:марта)")
    print("\nКлонування / голос за описом — OmniVoice (наголоси бувають неточні):")
    print("  clone · clone:зразок.wav · \"omni:male, middle-aged\" · \"omni:female, young adult\" · duo")
    print("  опис: male/female · child, teenager, young adult, middle-aged, elderly · low/high pitch")
    print("\nШвидкі прості (роботизовані) — ukrainian-tts:")
    print("  " + ", ".join(UKR_VOICES) + " · duo:dmytro,tetiana")
    print(f"\nХмарні через OpenRouter (не офлайн, платно; розуміють наголоси) — {CLOUD_TTS} (--voice openrouter:<ім'я>):")
    for g in ("male", "female"):
        print(f"  {label[g]}: " + ", ".join(n for n, x in CLOUD_VOICES.items() if x == g))
    print(f"  за замовчуванням: openrouter = {CLOUD_DEFAULT_MALE}; duo:openrouter = {CLOUD_DEFAULT_MALE} + {CLOUD_DEFAULT_FEMALE}")
    print("  інша модель OpenRouter: --voice \"openrouter:<модель>@<голос>\"")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="uadub",
        description="Локальний AI-дубляж відео українською: з англійської, корейської та інших мов (Apple Silicon, офлайн).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Приклади:\n"
            "  uadub lecture.mp4 --voice st            # точні наголоси (StyleTTS2), без клонування\n"
            "  uadub talk.mp4 --voice clone            # голос оригінального спікера (наголоси бувають неточні)\n"
            "  uadub --list-voices                     # усі голоси\n"
            "  uadub talk.mp4 --voice clone:diktor.wav # голос із вашого зразка\n"
            "  uadub vlog.mp4 --voice tetiana --no-separate   # закадровий переклад поверх оригіналу\n"
            "  uadub talk.mp4 --review                 # пауза: правите сценарій перед озвученням\n"
            "  uadub talk.mp4 --review-with claude:sonnet   # агент перевіряє сценарій і одразу озвучує (+ --review — пауза)\n"
            "  uadub talk.mp4 --voice clone            # повторний запуск: перероблюються лише потрібні етапи\n"
            "  uadub drama.mkv --from ko --voice duo   # дорама: чоловічі/жіночі репліки різними голосами\n"
            "  uadub drama.mkv --from ko --subs drama.ko.srt   # з готових субтитрів (точніше за розпізнавання)\n"
            "  uadub drama.mkv --from ko --subs drama.uk.srt --subs-lang uk   # українські субтитри → лише озвучити\n"
            "  uadub --prefetch                        # завантажити всі моделі наперед\n"
        ),
    )
    p.add_argument("input", nargs="?", help="відео або аудіо (мова оригіналу — --from, за замовч. англійська)")
    p.add_argument("-o", "--output", help="куди зберегти результат (за замовчуванням <назва>.uk.mp4)")
    p.add_argument("--voice", default=None, help=VOICE_HELP)
    p.add_argument("--gender", choices=["male", "female"], help="рід мовця для граматики (зробив/зробила)")
    p.add_argument("--ref-text", help="текст, який звучить у зразку для clone:<файл> (інакше розпізнається)")
    p.add_argument("--llm", default=None, metavar="MODEL",
                   help=f"модель перекладу: на Apple Silicon локальна MLX ({DEFAULT_LLM}), на інших платформах Ollama "
                        "(gemma3:12b або gemma4:26b-a4b за обсягом відеопам'яті), ollama:<модель> або агент "
                        "claude[:модель], opencode[:провайдер/модель], codex[:модель], gemini[:модель] — через вашу "
                        "підписку, не офлайн; openrouter:<модель> — модель на OpenRouter за вашим ключем, не офлайн. "
                        "За замовч. — змінна UADUB_LLM")
    p.add_argument("--from", dest="source_lang", default="en", metavar="LANG",
                   help="мова відео: en (за замовч.), ko — корейська, ja, zh, es, fr, de… (не en → Whisper)")
    p.add_argument("--subs", metavar="FILE", help="взяти готові субтитри .srt/.vtt замість розпізнавання мови")
    p.add_argument("--subs-lang", metavar="LANG",
                   help="мова цих субтитрів (за замовч. = --from); uk — субтитри вже українською, лише озвучити")
    p.add_argument("--asr", default=None, help=argparse.SUPPRESS)
    p.add_argument("--asr-backend", choices=["auto", "mlx", "onnx", "ctranslate", "openrouter"], default="auto",
                   help="розпізнавання: auto (MLX на Apple Silicon, інакше onnx для англійської і ctranslate "
                        "для інших мов), mlx, onnx (Parakeet v3 через onnx-asr), ctranslate (faster-whisper), "
                        "openrouter (у хмарі, не офлайн)")
    p.add_argument("--cloud", action="store_true",
                   help="усе в хмарі через OpenRouter, без локальних моделей: розпізнавання, переклад і голос "
                        "(те саме, що --asr-backend openrouter --llm openrouter:… --voice openrouter --no-separate). "
                        "Не офлайн і платно; потрібен ключ у змінній OPENROUTER_API_KEY або у файлі "
                        "~/.config/uadub/openrouter.key")
    p.add_argument("--device", choices=["cuda", "mps", "cpu"], default=None, help=argparse.SUPPRESS)
    p.add_argument("--glossary", help="файл термінів: рядки «English = Українська»")
    p.add_argument("--no-separate", action="store_true",
                   help="не відокремлювати фон: класичний закадровий переклад поверх приглушеного оригіналу")
    p.add_argument("--text", action="store_true",
                   help="зберегти транскрипцію оригіналу й переклад окремими .txt поруч із відео "
                        "(<назва>.en.txt, <назва>.uk.txt, <назва>.en-uk.txt, наголоси — <назва>.uk.stress.txt) і показати посилання")
    p.add_argument("--only", choices=["transcript", "translation", "audio"], metavar="ЩО",
                   help="лише частина роботи: transcript — вичитана LLM транскрипція оригіналу (<назва>.<мова>.srt і .txt), "
                        "translation — переклад текстом (<назва>.uk.srt, .uk.txt, двомовний .txt), "
                        "audio — дубляж як аудіофайл <назва>.uk.m4a без відео")
    p.add_argument("--drop-original", action="store_true", help="не додавати оригінальну звукову доріжку")
    p.add_argument("--max-speed", type=float, default=1.25, help="максимальне прискорення мовлення (1.25)")
    p.add_argument("--pace", type=float, default=5.6, help="темп дубляжу, складів за секунду, однаковий для всіх реплік (5.6)")
    p.add_argument("--duck", type=float, help="приглушення фону під час мовлення, дБ (-4; без сепарації -13)")
    p.add_argument("--emotion", nargs="?", type=float, const=EMOTION_DEFAULT, default=0.0, metavar="K",
                   help=f"голоси st: брати інтонацію кожної репліки з оригіналу (тембр лишається українським). "
                        f"K від 0 до 1 — наскільки сильно (без числа — {EMOTION_DEFAULT}). "
                        "Для clone інтонація й так копіюється")
    p.add_argument("--domain", nargs="?", const="auto", default=None, metavar="СФЕРА",
                   help="фаховий переклад: термінологія сфери відео, зокрема усталені англіцизми (фреймворк, деплой); "
                        "кнопки інтерфейсу — як на екрані. Без СФЕРИ сфера визначається автоматично, або вкажіть її: "
                        "--domain \"медицина\". Без прапорця — проста літературна мова для всіх")
    p.add_argument("--steps", type=int, default=16, help="кроки OmniVoice: 16 ≈ реальний час, 32 — повільніше й трохи чистіше")
    p.add_argument("--fast", action="store_true", help="швидша сепарація фону (htdemucs, ~3× швидше, трохи гірше)")
    p.add_argument("--sep-model", help=argparse.SUPPRESS)
    p.add_argument("--stress", choices=["auto", "dict", "off"], default="auto",
                   help="наголоси: auto — словник + омографи за контекстом (за замовч.), dict — лише словник, off")
    p.add_argument("--stress-dict", help="додатковий словник наголосів (крім ~/.config/uadub/stress.txt): рядки «замо́к» або «зам+ок»")
    p.add_argument("--part-minutes", type=float, metavar="ХВ",
                   help="довге відео: різати звук у паузах на частини ~ХВ хвилин, обробляти по черзі й склеїти "
                        "(за замовч. автоматично для відео довших за 45 хв, частини по 15 хв; 0 — не різати)")
    p.add_argument("--keep-parts", action="store_true",
                   help="довге відео: не видаляти превʼю частин (<назва>.uk.parts/) після склеювання")
    p.add_argument("--review", action="store_true",
                   help="пауза перед озвученням: редагуєте сценарій review.md (вручну, Claude Code чи opencode), потім Enter")
    p.add_argument("--review-with", metavar="HARNESS[:MODEL]", default=os.environ.get("UADUB_REVIEW_WITH") or None,
                   help="автоматична перевірка сценарію агентом перед озвученням: claude, opencode, codex, gemini, "
                        "з моделлю через двокрапку (claude:sonnet, opencode:anthropic/claude-sonnet-4-5, codex:gpt-5, "
                        "gemini:gemini-2.5-pro) або власна команда з {prompt}. Без --review — одразу озвучує. "
                        "За замовч. — змінна UADUB_REVIEW_WITH")
    p.add_argument("--redo", choices=STAGES + ["review"],
                   help="примусово переробити етап і всі наступні (review — ще раз перевірити агентом)")
    p.add_argument("--web", action="store_true",
                   help="відкрити вебредактор готового перекладу в браузері: плеєр, тексти, наголоси, «Застосувати»")
    p.add_argument("--rerun", metavar="WORKDIR", help=argparse.SUPPRESS)  # the web editor's «Застосувати»
    p.add_argument("--stop-after", choices=STAGES, help="зупинитися після етапу (напр. translate)")
    p.add_argument("--workdir", help="папка проміжних файлів (за замовч. <назва>.uadub поруч із відео)")
    p.add_argument("--stress-lookup", nargs="+", metavar="СЛОВО",
                   help="показати наголоси слова за словником (усі варіанти з граматичними ознаками) і ваш stress.txt")
    p.add_argument("--list-voices", action="store_true", help="показати всі голоси")
    p.add_argument("--doctor", action="store_true", help="показати, що встановлено і чого бракує (пристрій, бекенди, Ollama, ffmpeg)")
    p.add_argument("--prefetch", action="store_true", help="лише завантажити моделі (з --all — для всіх голосів)")
    p.add_argument("--all", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> None:
    _env_defaults()
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    if args.doctor:
        from .doctor import collect, render

        text, ok = render(collect(lang=args.source_lang))
        print(text, flush=True)
        sys.exit(0 if ok else 1)
    if args.rerun:
        rerun(Path(args.rerun))
        return
    if args.web:
        open_web(args.input, args.workdir)
        return

    if args.cloud:  # everything through OpenRouter; what the user set explicitly stays
        args.llm = args.llm or f"openrouter:{CLOUD_LLM}"
        args.asr_backend = "openrouter" if args.asr_backend == "auto" else args.asr_backend
        args.no_separate = True
    voice = (args.voice or ("openrouter" if args.cloud else "dmytro")).strip()
    if voice.lower() in UKR_VOICES:
        voice = voice.lower()
    elif voice.lower() in ("openrouter", "duo:openrouter"):
        voice = voice.lower()
    elif voice.lower().startswith("openrouter:"):
        spec = voice[11:].strip()
        name = spec if "@" in spec else find_cloud_voice(spec)
        if not name or name.startswith("@") or name.endswith("@"):
            raise SystemExit(f"Невідомий хмарний голос «{spec}». Є: {', '.join(CLOUD_VOICES)} "
                             "або openrouter:<модель>@<голос>")
        voice = "openrouter:" + name
    elif voice.lower().startswith("duo:openrouter:"):
        pair = [find_cloud_voice(v) for v in voice[15:].split(",")]
        if len(pair) != 2 or not all(pair):
            raise SystemExit(f"duo:openrouter:<чоловічий>,<жіночий> — імена з: {', '.join(CLOUD_VOICES)}")
        voice = "duo:openrouter:" + ",".join(pair)
    elif voice.lower() in ("st", "duo:st"):
        voice = voice.lower()
    elif voice.startswith("st:"):
        name = find_st_voice(voice[3:])
        if not name:
            raise SystemExit(f"Невідомий голос StyleTTS2 «{voice[3:]}». Список: uadub --list-voices")
        voice = "st:" + name
    elif voice.startswith("duo:st:"):
        pair = [find_st_voice(v) for v in voice[7:].split(",")]
        if len(pair) != 2 or not all(pair):
            raise SystemExit("duo:st:<чоловічий>,<жіночий> — імена з uadub --list-voices")
        voice = "duo:st:" + ",".join(pair)
    elif voice.startswith("duo:"):
        pair = [v.strip().lower() for v in voice[4:].split(",")]
        if len(pair) != 2 or any(v not in UKR_VOICES for v in pair):
            raise SystemExit(f"duo:<чоловічий>,<жіночий> з готових голосів: {', '.join(UKR_VOICES)}")
        voice = "duo:" + ",".join(pair)
    elif not (voice in ("clone", "duo") or voice.startswith("clone:") or voice.startswith("omni:")):
        raise SystemExit(f"Невідомий голос «{voice}».\n{VOICE_HELP}")
    if voice.startswith("clone:") and not Path(voice[6:]).expanduser().exists():
        raise SystemExit(f"Файл зразка голосу не знайдено: {voice[6:]}")

    if args.list_voices:
        print_voices()
        return
    if args.stress_lookup:
        from .stress import lookup

        work = Path.cwd() if (Path.cwd() / "stress.txt").exists() else None  # run inside a .uadub folder
        print("\n\n".join(lookup(wd, work) for wd in args.stress_lookup))
        return
    if args.subs and not Path(args.subs).expanduser().exists():
        raise SystemExit(f"Файл субтитрів не знайдено: {args.subs}")
    if args.source_lang not in LANGS:
        print(f"Увага: мова «{args.source_lang}» не в списку перевірених ({', '.join(LANGS)}), пробую через Whisper.")
    import platform as _platform

    from .asr import choose_asr_backend, default_asr_model, has_mlx

    if not args.llm:
        from .llm import detect_vram

        args.llm = os.environ.get("UADUB_LLM") or default_llm(platform=sys.platform, machine=_platform.machine(),
                                                              vram_gb=detect_vram())

    asr_backend = choose_asr_backend(args.source_lang, platform=sys.platform, machine=_platform.machine(),
                                     has_mlx=has_mlx(), wanted=args.asr_backend)
    if args.prefetch:
        opt = Options(input="", output="", workdir="", voice=voice, llm=args.llm,
                      asr_model=args.asr or default_asr_model(asr_backend, args.source_lang), asr_backend=asr_backend,
                      device=args.device,
                      sep_model=args.sep_model or (FAST_SEP_MODEL if args.fast else DEFAULT_SEP_MODEL))
        prefetch(opt, all_engines=args.all)
        return
    if not args.input:
        build_parser().print_help()
        sys.exit(1)

    inp = Path(args.input).expanduser().resolve()
    if not inp.exists():
        raise SystemExit(f"Файл не знайдено: {inp}")
    from . import audio as A

    A.require_ffmpeg()
    if args.output:
        out = Path(args.output).expanduser().resolve()
    else:
        out = default_output(inp, has_video=A.has_stream(inp, "video"), only=args.only)
    work = Path(args.workdir).expanduser().resolve() if args.workdir else inp.with_name(f"{inp.stem}.uadub")

    opt = Options(
        input=str(inp), output=str(out), workdir=str(work), voice=voice, gender=args.gender,
        ref_text=args.ref_text, llm=args.llm, separate=not args.no_separate,
        asr_model=args.asr or default_asr_model(asr_backend, args.source_lang), asr_backend=asr_backend,
        device=args.device,
        source_lang=args.source_lang,
        subs=str(Path(args.subs).expanduser().resolve()) if args.subs else None,
        subs_lang=args.subs_lang,
        glossary=str(Path(args.glossary).expanduser().resolve()) if args.glossary else None,
        keep_original=not args.drop_original, max_speed=args.max_speed, pace=args.pace, duck_db=args.duck,
        omni_steps=args.steps,
        sep_model=args.sep_model or (FAST_SEP_MODEL if args.fast else DEFAULT_SEP_MODEL),
        stress=args.stress,
        stress_dict=str(Path(args.stress_dict).expanduser().resolve()) if args.stress_dict else None,
        emotion=min(max(args.emotion or 0.0, 0.0), 1.0),
        domain=(args.domain or "").strip() or None,
        part_minutes=args.part_minutes, keep_parts=args.keep_parts, only=args.only,
    )
    if opt.emotion and opt.engine != "st":
        print("Увага: --emotion працює лише з голосами StyleTTS2 (st, st:<ім'я>, duo:st)"
              + ("; clone і так копіює інтонацію оригіналу." if opt.engine == "omni" else "."), flush=True)
        opt.emotion = 0.0
    _run(opt, redo=args.redo, stop_after=args.stop_after, review=args.review, review_with=args.review_with,
         text=args.text)


def _run(opt: Options, *, redo: str | None = None, stop_after: str | None = None, review: bool = False,
         review_with: str | None = None, text: bool = False) -> None:
    """Run the pipeline for ready options: the offline switch, the split into parts, the stages."""
    from . import audio as A
    from .asr import is_cached
    from .llm import is_agent_llm, is_local_mlx

    inp, out, voice = Path(opt.input), Path(opt.output), opt.voice
    needed = ([opt.llm] if is_local_mlx(opt.llm) else [])
    if opt.engine == "omni":
        needed.append(OMNI_MODEL)
    if opt.engine == "st":
        needed.append(ST_MODEL)
    if is_cached(opt.asr_backend, opt.asr_model, hf_cached=_hf_cached) and all(_hf_cached(r) for r in needed):
        os.environ["HF_HUB_OFFLINE"] = "1"  # everything is local → never touch the network

    if is_agent_llm(opt.llm):
        print(f"Увага: переклад через {opt.llm.partition(':')[0]} — текст відео надсилається в хмару.", flush=True)
    try:
        state = json.loads((opt.work / "state.json").read_text())
    except (OSError, ValueError):
        state = None
    cloud = cloud_parts(opt, state if isinstance(state, dict) else None, redo)
    if cloud:
        from . import openrouter

        try:
            openrouter.need_key()
        except openrouter.OpenRouterError as e:
            raise SystemExit(str(e)) from None
        print("Увага: не офлайн. На openrouter.ai надсилаються: " + ", ".join(cloud)
              + ". Запити платні, рахунок іде на ваш ключ.", flush=True)
    extra = f", інтонація оригіналу {opt.emotion:g}" if opt.emotion else ""
    if opt.domain:
        extra += ", фаховий переклад" + ("" if opt.domain == "auto" else f" ({opt.domain})")
    what = {"transcript": "лише транскрипція", "translation": "лише переклад", "audio": "лише аудіо"}.get(opt.only or "", "")
    print(f"uadub: {inp.name} → {out.name if opt.only not in TEXT_MODES else what}  "
          f"(голос: {voice}{extra}, LLM: {opt.llm}{', ' + what if what and opt.only == 'audio' else ''})\n", flush=True)
    stop_after = stop_after or ("translate" if opt.only in TEXT_MODES else None)
    from .parts import choose_part_minutes, load_or_make_plan, run_long

    minutes = choose_part_minutes(opt, A.duration(inp))
    if minutes:
        if review:
            print("Порада: --review зупинятиметься перед озвученням кожної частини; "
                  "для довгого відео зручніше --review-with.", flush=True)
        plan = load_or_make_plan(opt.work, inp, minutes, opt.sample_rate)
        run_long(opt, plan, redo=redo, stop_after=stop_after, review=review, review_with=review_with, text=text)
        return
    run_pipeline(opt, redo=redo, stop_after=stop_after, review=review, review_with=review_with, text=text)


def saved_options(work: Path) -> Options:
    """The options of the last run in a work folder; the folder may have been moved since."""
    path = Path(work) / "options.json"
    if not path.exists():
        raise SystemExit(f"У папці {work} немає options.json — це не робоча папка uadub. "
                         f"Спершу запустіть переклад: uadub <відео>")
    try:
        opt = Options.load(path)
    except (ValueError, TypeError):
        raise SystemExit(f"Не вдалося прочитати {path}. Запустіть переклад ще раз: uadub <відео>") from None
    opt.workdir = str(Path(work))
    return opt


def rerun(work: Path) -> None:
    """Run the pipeline again with the options saved in a work folder (the web editor's «Застосувати»).

    Stage fingerprints decide what is redone: after edits of review.md or stress.txt it is
    tts → mix → mux of the edited parts. No review flags, so nothing waits for Enter."""
    from . import audio as A

    work = Path(work).expanduser().resolve()
    opt = saved_options(work)
    if not Path(opt.input).exists():
        raise SystemExit(f"Файл не знайдено: {opt.input}")
    A.require_ffmpeg()
    _run(opt)


def web_workdir(inp: str | None, workdir: str | None, cwd: Path | None = None) -> Path:
    """The work folder `--web` opens: --workdir, a folder given in place of the video, <video>.uadub
    next to the video, or the current folder when it is a work folder."""
    if workdir:
        return Path(workdir).expanduser().resolve()
    if inp:
        path = Path(inp).expanduser().resolve()
        return path if path.is_dir() else path.with_name(f"{path.stem}.uadub")
    cwd = Path(cwd or Path.cwd())
    if (cwd / "options.json").exists():
        return cwd.resolve()
    raise SystemExit("Вкажіть відео або робочу папку: uadub <відео> --web")


def open_web(inp: str | None, workdir: str | None) -> None:
    work = web_workdir(inp, workdir)
    opt = saved_options(work)
    try:
        from .web.app import serve
    except ImportError:
        raise SystemExit("Для вебредактора бракує двох невеликих пакетів (starlette, uvicorn). Встановіть їх так:\n"
                         f'   uv pip install --python "{sys.executable}" "starlette>=0.40" "uvicorn>=0.30"') from None
    from . import audio as A

    A.require_ffmpeg()
    if not Path(opt.input).exists():
        print(f"Увага: файл {opt.input} не знайдено — редагувати тексти можна, відтворення і "
              f"«Застосувати» не працюватимуть.", flush=True)
    serve(work)

if __name__ == "__main__":
    main()
