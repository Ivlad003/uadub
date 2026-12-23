from pathlib import Path

from uadub.fit import place_clips, st_speed, target_duration
from uadub.llm import extract_json
from uadub.segments import assign_slots, build_units, merge_tokens_to_words
from uadub.srt import make_cues, wrap
from uadub.textnorm import latin_to_cyrillic, syllables, to_speech_text


def test_syllables_ukrainian_exact():
    assert syllables("Привіт, як справи?") == 5  # при-віт як спра-ви
    assert syllables("їжак") == 2
    assert syllables("API") == 3


def test_speech_text_numbers_and_latin():
    s = to_speech_text("Ціна $5 і 10% знижки на GitHub")
    assert "5" not in s and "10" not in s and "%" not in s and "$" not in s
    assert "доларів" in s and "відсотків" in s
    assert not any("a" <= c.lower() <= "z" for c in s)


def test_latin_acronyms_spelled():
    assert latin_to_cyrillic("AI") == "ей-ай"
    assert latin_to_cyrillic("Python") == "Пітон"


def test_merge_tokens():
    toks = [{"text": " Hel", "start": 0.0, "end": 0.2}, {"text": "lo", "start": 0.2, "end": 0.4},
            {"text": " world", "start": 0.5, "end": 0.9}]
    assert [w["w"] for w in merge_tokens_to_words(toks)] == ["Hello", "world"]


def test_build_units_merges_short_and_slots():
    sents = [
        {"start": 0.0, "end": 0.6, "text": "Okay."},
        {"start": 0.8, "end": 3.0, "text": "Today we talk about dubbing."},
        {"start": 5.0, "end": 8.0, "text": "It is a long and complicated topic."},
    ]
    units = build_units(sents)
    assert len(units) == 2 and units[0]["text"].startswith("Okay. Today")
    assign_slots(units, 10.0, tail=0.8)
    assert units[0]["slot_end"] == 3.8  # tail-limited
    assert units[1]["slot_end"] == 8.8
    assign_slots(units, 8.2, tail=0.8)
    assert units[1]["slot_end"] == 8.2  # video end


def test_place_clips_speedup_and_spill():
    units = [{"start": 0.0, "end": 2.0, "slot_end": 2.5}, {"start": 2.6, "end": 4.0, "slot_end": 5.0}]
    plan = place_clips(units, [2.3, 3.6], max_speed=1.25, spill=0.0)
    assert plan[0]["speed"] == 1.0  # fits, and leaves a 0.3 s gap before the next line
    assert abs(plan[1]["speed"] - 1.25) < 1e-6  # needs 1.5x, capped
    assert plan[1]["start"] == 2.6
    plan = place_clips(units, [3.5, 1.0], max_speed=1.25, spill=0.0)
    assert plan[0]["speed"] == 1.25 and plan[1]["start"] > 2.6  # spill pushes next line


def test_place_clips_small_overrun_is_not_stretched():
    # A line 0.3 s over its slot keeps its pace: the overrun spills and the next line starts late.
    units = [{"start": 0.0, "end": 2.0, "slot_end": 2.5}, {"start": 2.6, "end": 4.0, "slot_end": 5.0}]
    plan = place_clips(units, [2.8, 1.0], max_speed=1.25)
    assert plan[0]["speed"] == 1.0
    assert plan[1]["start"] > 2.6
    # Beyond the allowed spill it is stretched to fit `avail + spill`, not the bare slot.
    plan = place_clips(units, [3.5, 1.0], max_speed=1.25, spill=0.5)
    assert abs(plan[0]["speed"] - 3.5 / 3.0) < 1e-3
    # Tiny stretches (< 8 %) are skipped: 3.2 s into 3.0 s would be 1.067.
    plan = place_clips(units, [3.2, 1.0], max_speed=1.25, spill=0.5)
    assert plan[0]["speed"] == 1.0


def test_target_duration():
    assert target_duration(2.0, 3.0, 1.25) is None
    assert target_duration(3.0, 2.0, 1.25) == 2.4
    assert target_duration(2.2, 2.0, 1.25) == 2.0


def test_extract_json_variants():
    assert extract_json('```json\n{"lines": []}\n```') == {"lines": []}
    assert extract_json('Sure! {"lines": [{"id": 1}]} hope it helps') == {"lines": [{"id": 1}]}
    assert extract_json('<think>hmm</think>[1, 2]') == [1, 2]


def test_srt_cues_split():
    assert wrap("one two three", 7) == ["one two", "three"]
    units = [{"start": 0.0, "end": 6.0, "uk": "слово " * 30}, {"start": 7.0, "end": 8.0, "uk": "ні"}]
    cues = make_cues(units, "uk")
    assert len(cues) >= 3 and cues[-1][2] == "ні"
    assert all(b > a for a, b, _ in cues)


def test_plus_before_vowel_is_stress_not_plus():
    assert to_speech_text("зам+ок і C+") .startswith("зам+ок")
    assert "плюс" in to_speech_text("2 + 2")


def test_stress_parsing_and_arpa(tmp_path):
    from uadub.stress import StressFixer, load_dict, parse_marked, to_arpa

    assert parse_marked("замо\u0301к") == ("замок", 1)
    assert parse_marked("зам+ок") == ("замок", 1)
    assert parse_marked("за´мок") == ("замок", 0)
    assert parse_marked("замОк") == ("замок", 1)
    assert parse_marked("Замок") is None
    assert to_arpa("замок", 1) == "[Z AA0 M AO1 K]"
    assert to_arpa("джерело", 2) == "[JH EH0 R EH0 L AO1]"
    assert to_arpa("сьогодні", 1) == "[S Y AO0 HH AO1 D N IY0]"
    d = tmp_path / "stress.txt"
    d.write_text("# коментар\nзамок = замо\u0301к\nвип+адок\n", encoding="utf-8")
    assert load_dict([d]) == {"замок": 1, "випадок": 1}
    fx = StressFixer("dict", [d])
    assert fx.apply("Новий замок, а не випадок.") == "Новий [Z AA0 M AO1 K], а не [V IH0 P AA1 D AO0 K]."
    assert StressFixer("dict", [d], target="acute").apply("Замок") == "Замо\u0301к"
    assert fx.apply("рук+а") == "[R UW0 K AA1]"  # explicit marks in text always win
    assert StressFixer("off", [d]).apply("замо\u0301к") == "замок"
    from uadub.stress import apply_marks, variant_caps
    assert apply_marks("Новий замок, старий замок.", {1: 1, 3: 0}) == "Новий замо\u0301к, старий за\u0301мок."
    assert variant_caps("замок", 0) == "зАмок"


def test_review_roundtrip(tmp_path):
    import json

    from uadub.review import export_review, import_review, parse_review, to_plus

    assert to_plus("замо́к і ру́ки") == "зам+ок і р+уки"
    units = [
        {"id": 1, "start": 0.0, "end": 2.0, "slot_end": 2.5, "text": "The castle.", "uk": "Замок.", "max_syl": 10},
        {"id": 2, "start": 3.0, "end": 5.0, "slot_end": 5.5, "text": "Five apples.", "uk": "5 яблук.",
         "tts": "П'ять яблук.", "max_syl": 10},
        {"id": 3, "start": 6.0, "end": 8.0, "slot_end": 8.5, "text": "Hi.", "uk": "Привіт.", "max_syl": 10},
    ]
    (tmp_path / "units.json").write_text(json.dumps(units, ensure_ascii=False))
    path = export_review(tmp_path)
    text = path.read_text()
    assert "## 0001" in text and "EN:  The castle." in text and (tmp_path / "AGENTS.md").exists()
    text = text.replace("UK:  Замок.", "UK:  Замок.").replace("TTS: \n\n## 0002", "TTS: Зам+ок.\n\n## 0002", 1)
    text = text.replace("UK:  5 яблук.", "UK:  П'ять яблук!")  # UK edited, old TTS untouched → TTS dropped
    text = text.replace("UK:  Привіт.", "UK:  Вітаю.")
    path.write_text(text)
    assert set(parse_review(text)) == {1, 2, 3}
    assert import_review(tmp_path) == 3
    out = {u["id"]: u for u in json.loads((tmp_path / "units.json").read_text())}
    assert out[1]["tts"] == "Зам+ок." and out[1]["uk"] == "Замок."
    assert out[2]["uk"] == "П'ять яблук!" and "tts" not in out[2]
    assert out[3]["uk"] == "Вітаю."
    assert (tmp_path / "uk.srt").exists()


def test_read_subs_and_word_sentences(tmp_path):
    from uadub.segments import words_to_sentences
    from uadub.subs import read_subs

    srt = tmp_path / "a.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,500\n<i>- 오빠, 어디 가요?</i>\n\n"
                   "2\n00:00:03,000 --> 00:00:05,000\n- 회사에 가야 돼.\n- 왜?\n\n", encoding="utf-8")
    subs = read_subs(srt)
    assert [s["text"] for s in subs] == ["오빠, 어디 가요?", "회사에 가야 돼. 왜?"]
    assert subs[0]["start"] == 1.0 and subs[1]["end"] == 5.0
    vtt = tmp_path / "b.vtt"
    vtt.write_text("WEBVTT\n\n00:01.000 --> 00:02.000\n안녕\n", encoding="utf-8")
    assert read_subs(vtt)[0]["text"] == "안녕"
    words = [{"w": "오빠,", "start": 0.0, "end": 0.4}, {"w": "어디", "start": 0.5, "end": 0.8},
             {"w": "가요?", "start": 0.8, "end": 1.2}, {"w": "회사에", "start": 2.5, "end": 3.0},
             {"w": "가야", "start": 3.0, "end": 3.3}, {"w": "돼", "start": 3.3, "end": 3.6}]
    sents = words_to_sentences(words)
    assert [s["text"] for s in sents] == ["오빠, 어디 가요?", "회사에 가야 돼"]


def test_clone_window_respects_voice_pitch():
    from uadub.stages import _clone_window

    units = [{"start": 0.0, "end": 1.0}, {"start": 1.2, "end": 2.0}, {"start": 2.2, "end": 5.0}]
    assert _clone_window(units, 1) == (0, 2)  # no pitch info → borrow neighbours
    assert _clone_window(units, 1, [110.0, 220.0, 115.0]) == (1, 1)  # neighbours are another voice
    assert _clone_window(units, 1, [210.0, 220.0, 115.0]) == (0, 1)


def test_snap_to_speech():
    import numpy as np

    from uadub.segments import snap_to_speech

    sr = 1000
    y = np.zeros(6 * sr)
    y[1000:2500] = 0.5 * np.sin(np.arange(1500))  # speech 1.0–2.5 s
    y[3200:4000] = 0.5 * np.sin(np.arange(800))  # speech 3.2–4.0 s
    s = [{"start": 0.0, "end": 2.2, "text": "a"}, {"start": 3.4, "end": 4.3, "text": "b"}]
    assert snap_to_speech(s, y, sr) == 2
    assert abs(s[0]["start"] - 0.95) < 0.02 and abs(s[0]["end"] - 2.55) < 0.06
    assert abs(s[1]["start"] - 3.15) < 0.02 and abs(s[1]["end"] - 4.05) < 0.02


def test_find_suspect_anglicisms():
    from uadub.translate import find_suspects

    known = {"натисніть", "кнопку", "модель", "відкрийте", "налаштування", "використати", "цю"}.__contains__
    u = {"uk": "Натисніть «use this model» і відкрийте рантайм у LM Studio, чекбокс у налаштування"}
    assert find_suspects(u, known, set()) == ["model", "this", "use", "рантайм", "чекбокс"]
    assert find_suspects({"uk": "Натисніть «Використати цю модель»"}, known, set()) == []


def test_omni_duration_never_drawn_out():
    from uadub.stages import _omni_duration

    class Eng:
        def __init__(self, est):
            self.est = est

        def natural_duration(self, text, prompt):
            return self.est

    text = "Ви натискаєте на квантування, і з'явиться вікно."  # 17 syllables
    pace = 17 / 5.6
    assert _omni_duration(Eng(9.0), text, None, 10.0, 1.25, 5.6) == round(pace, 3)  # inflated → the dub's pace
    assert _omni_duration(Eng(3.1), text, None, 10.0, 1.25, 5.6) == 3.1  # within ±5 % of the pace: kept
    assert _omni_duration(Eng(2.8), text, None, 10.0, 1.25, 5.6) == round(pace, 3)  # 8 % fast → the pace
    assert _omni_duration(Eng(2.8), text, None, 2.0, 1.25, 5.6) == round(pace / 1.25, 3)  # too long for slot → faster


def test_styletts_text_preparation():
    from uadub.tts import prepare_st_text, split_sentences

    assert prepare_st_text("Новий зам+ок") == "Новий замо́к."
    assert prepare_st_text("ви́си́ть") == "ви́сить."  # two allowed stresses → first
    assert prepare_st_text("«Так» — ні!") == "Так: ні!"
    assert split_sentences("Так. Ну. Сьогодні ми перевіримо модель! А потім ще одну?") == [
        "Так. Ну. Сьогодні ми перевіримо модель!", "А потім ще одну?"]


def test_engine_aware_review_texts():
    from uadub.review import agent_prompt, agent_task, header, parse_review

    assert "НАГОЛОСИ:" in agent_task("st") and "stress.txt" in agent_task("st")
    assert "НЕ виправляй" in agent_task("omni")
    assert "наголоси не чіпай" in agent_prompt("omni") and "НАГОЛОСИ" in agent_prompt("st")
    assert "--voice st" in header("omni") and "НАГОЛОСИ:" in header("st")
    text = "## 0001  00:00.0–00:02.0\nEN:  Hi.\nUK:  Привіт.\nTTS: \nНАГОЛОСИ: Прив+іт.\n"
    assert parse_review(text) == {1: {"uk": "Привіт.", "tts": ""}}


def test_sentence_start_stress_prefers_common_word():
    import re

    from uadub.tts import prepare_st_text

    def fake(text):  # mimics ukrainian-word-stress: capitalised word looked up as a proper noun
        text = re.sub(r"\bКоли\b", "Ко\u0301ли", text)
        text = re.sub(r"\bколи\b", "коли\u0301", text)
        return text.replace("модель", "моде\u0301ль")

    out = prepare_st_text("Коли модель готова. Я знаю, коли.", fake)
    assert out.startswith("Коли\u0301 моде\u0301ль")
    assert "знаю, коли\u0301." in out
    assert prepare_st_text("Київ", lambda x: x.replace("Київ", "Ки\u0301їв")).startswith("Ки\u0301їв")


def test_emotion_fingerprint_only_when_on(tmp_path):
    from uadub.config import Options

    base = dict(input="a.mp4", output="a.uk.mp4", workdir=str(tmp_path))
    assert "emotion" not in Options(voice="st", **base).fingerprint("tts")
    assert Options(voice="st", emotion=0.8, **base).fingerprint("tts")["emotion"] == 0.8
    assert "emotion" not in Options(voice="clone", emotion=0.8, **base).fingerprint("tts")


def test_salvage_lines_with_echoed_fields_and_cutoff():
    from uadub.translate import _salvage_lines

    reply = ('{"lines": [{"id": 1, "src": "오빠", "max_syl": 8, "uk": "Оппа, вже йдеш?", "tts": "Оппа"},'
             '{"id": 2, "speaker": "male", "uk": "Так."}, {"id": 3, "src": "응", "uk": "Обрі')
    got = _salvage_lines(reply)
    assert [x["id"] for x in got] == [1, 2] and got[0]["tts"] == "Оппа" and got[1]["uk"] == "Так."


def test_write_texts(tmp_path):
    import json

    from uadub.texts import write_texts

    units = [{"start": 0.0, "end": 1.0, "text": "Hello there.", "uk": "Привіт."},
             {"start": 1.2, "end": 2.0, "text": "How are you?", "uk": "Як справи?"},
             {"start": 65.0, "end": 66.0, "text": "Bye.", "uk": "Бувай."}]
    (tmp_path / "units.json").write_text(json.dumps(units))
    files = dict(write_texts(tmp_path, "/x/video.mp4", str(tmp_path / "video.uk.mp4"), "en"))
    assert (tmp_path / "video.en.txt").read_text() == "[00:00] Hello there. How are you?\n\n[01:05] Bye.\n"
    assert (tmp_path / "video.uk.txt").read_text().startswith("[00:00] Привіт. Як справи?")
    assert "EN: Bye.\nUK: Бувай." in (tmp_path / "video.en-uk.txt").read_text()
    assert len(files) == 3


def test_stress_lookup_formatting():
    from uadub.stress import _describe, _plus_at

    assert _plus_at("замок", 4) == "зам+ок"
    assert _describe(["Case=Nom", "Gender=Masc", "Number=Sing", "upos=NOUN"]) == "іменник ч. р. одн. наз."


def test_agent_command_specs():
    from uadub.review import agent_command

    c = agent_command("claude:sonnet", "P")
    assert c[:3] == ["claude", "-p", "P"] and c[c.index("--model") + 1] == "sonnet"
    assert "--model" not in agent_command("claude", "P")
    assert agent_command("opencode:ollama/qwen3:8b", "P") == ["opencode", "run", "-m", "ollama/qwen3:8b", "P"]
    assert agent_command("codex:gpt-5", "P")[-3:] == ["-m", "gpt-5", "P"]
    assert agent_command("gemini", "P")[-2:] == ["-p", "P"]
    assert agent_command("my-agent --fast", "P") == ["my-agent", "--fast", "P"]


def test_llm_spec_kinds():
    from uadub.llm import is_agent_llm, is_local_mlx

    assert is_agent_llm("claude") and is_agent_llm("claude:sonnet") and is_agent_llm("opencode:ollama/qwen3:8b")
    assert not is_agent_llm("mlx-community/gemma-4-26b-a4b-it-4bit") and not is_agent_llm("ollama:qwen3")
    assert is_local_mlx("mlx-community/gemma-4-26b-a4b-it-4bit") and not is_local_mlx("ollama:qwen3")


def test_salvage_timeline_keeps_pieces_at_their_time():
    import numpy as np

    from uadub.audio import salvage_timeline, silent_fraction

    sr, total = 100, 10.0
    calls = []

    def decode(pos):  # the "decoder" dies at 3 s and at 6 s of the source
        calls.append(pos)
        end = 3.0 if pos < 3 else 6.0 if pos < 6 else total
        y = np.ones((round((end - pos) * sr), 2), np.float32) * (pos + 1)
        return y, end == total

    y, runs = salvage_timeline(decode, total, sr, skip=0.5)
    assert len(y) == 1000 and runs == 3
    assert calls == [0.0, 3.5, 6.5]
    assert y[0, 0] == 1 and y[299, 0] == 1  # first run: 0–3 s
    assert not y[300:350].any()  # skipped past the failure → silence
    assert y[350, 0] == 4.5 and y[599, 0] == 4.5  # second run starts exactly at 3.5 s
    assert y[650, 0] == 7.5 and y[-1, 0] == 7.5
    assert abs(silent_fraction(y, sr) - 0.1) < 1e-9


def test_salvage_timeline_gives_up_on_a_dead_decoder():
    import numpy as np

    from uadub.audio import salvage_timeline, silent_fraction

    y, runs = salvage_timeline(lambda pos: (np.zeros((0, 2), np.float32), False), 5.0, 100, skip=0.5)
    assert len(y) == 500 and runs == 10
    assert silent_fraction(y, 100) == 1.0


def test_domain_fingerprint_only_when_on(tmp_path):
    from uadub.config import Options

    base = dict(input="a.mp4", output="a.uk.mp4", workdir=str(tmp_path), voice="st")
    assert "domain" not in Options(**base).fingerprint("translate")
    assert Options(domain="auto", **base).fingerprint("translate")["domain"] == "auto"
    assert Options(domain="медицина", **base).fingerprint("translate")["domain"] == "медицина"


def test_domain_prompts():
    from uadub.translate import SYSTEM, anglicism_system, brief_system, terms_rule

    kw = dict(gender_rule="g", glossary="", src_name="English", lang_rules="")
    plain = SYSTEM.format(**kw, terms_rule=terms_rule(None))
    expert = SYSTEM.format(**kw, terms_rule=terms_rule("IT / розробка ПЗ"))
    assert "No anglicisms" in plain and "фреймворк" not in plain
    assert "specialists in IT / розробка ПЗ" in expert and "фреймворк" in expert and "«Use this model»" in expert
    assert '"domain"' in brief_system("English", "", None) and "квантування" in brief_system("English", "", None)
    assert "деплой" in brief_system("English", "", "auto")
    assert "«медицина»" in brief_system("English", "", "медицина")
    assert "proper Ukrainian equivalents" in anglicism_system(None)
    assert "specialists in IT" in anglicism_system("IT") and "{fix_rule}" not in anglicism_system("IT")


def test_translate_units_specialist_mode():
    import json as _json

    from uadub.translate import translate_units

    seen, logs = [], []

    class FakeLLM:
        def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
            seen.append(system)
            if system.startswith("You prepare a translation brief"):
                return _json.dumps({"domain": "IT / розробка ПЗ", "summary": "Про деплой.",
                                    "glossary": [{"src": "deploy", "uk": "деплой"}]})
            if system.startswith("You are an expert audiovisual translator"):
                ids = [l["id"] for l in _json.loads(user)["lines"]]
                return _json.dumps({"lines": [{"id": i, "uk": "Робимо деплой."} for i in ids]})
            return _json.dumps({"lines": []})

    units = [{"id": 1, "text": "Let's deploy.", "start": 0.0, "end": 2.0, "slot_end": 2.0}]
    info = translate_units(FakeLLM(), units, rate=6.0, gender="male", glossary_path=None, stress="off",
                           domain="auto", log=logs.append)
    assert info["domain"] == "IT / розробка ПЗ" and info["domain_mode"]
    assert any("сфера: IT / розробка ПЗ (фаховий переклад)" in l for l in logs)
    translate_prompt = next(s for s in seen if s.startswith("You are an expert audiovisual translator"))
    assert "specialists in IT / розробка ПЗ" in translate_prompt and "деплой" in translate_prompt
    assert units[0]["uk"] == "Робимо деплой."  # glossary jargon is not "fixed" away
    assert not any("прибираю" in l for l in logs)

    seen.clear(), logs.clear()
    units = [{"id": 1, "text": "Let's deploy.", "start": 0.0, "end": 2.0, "slot_end": 2.0}]
    info = translate_units(FakeLLM(), units, rate=6.0, gender="male", glossary_path=None, stress="off",
                           log=logs.append)
    assert not info["domain_mode"] and any(l.endswith("сфера: IT / розробка ПЗ") for l in logs)
    assert "No anglicisms" in next(s for s in seen if s.startswith("You are an expert audiovisual translator"))


def test_review_texts_follow_domain_mode(tmp_path):
    import json as _json

    from uadub.config import Options
    from uadub.review import agent_prompt, agent_task, header, review_domain

    assert "без англіцизмів" in header("st") and "Без англіцизмів" in agent_task("st")
    assert "фреймворк" in header("st", "IT") and "без англіцизмів" not in header("st", "IT")
    task = agent_task("st", "en.srt", "IT")
    assert "Без англіцизмів" not in task and "фахівці сфери «IT»" in task and "усталені — лишай" in task
    assert "без англіцизмів" in agent_prompt("st") and "«IT»" in agent_prompt("st", "IT")

    base = dict(input="a.mp4", output="a.uk.mp4", workdir=str(tmp_path), voice="st")
    Options(**base).save(tmp_path / "options.json")
    assert review_domain(tmp_path) is None
    Options(domain="auto", **base).save(tmp_path / "options.json")
    assert review_domain(tmp_path) == "сфера відео"
    (tmp_path / "brief.json").write_text(_json.dumps({"domain": "IT / розробка ПЗ"}), encoding="utf-8")
    assert review_domain(tmp_path) == "IT / розробка ПЗ"
    Options(domain="медицина", **base).save(tmp_path / "options.json")
    assert review_domain(tmp_path) == "медицина"


def test_anglicism_pass_takes_spelling_of_kept_ui_label():
    import json as _json

    from uadub.translate import _dictionary_lookup, fix_anglicisms

    if _dictionary_lookup() is None:
        return  # dictionary not installed

    class FakeLLM:
        def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
            assert "specialists in IT" in system
            ids = [l["id"] for l in _json.loads(user)["lines"]]
            return _json.dumps({"lines": [{"id": i, "uk": "Натисніть «use this model».",
                                           "tts": "Натисніть юз зіс модел."} for i in ids]})

    units = [{"id": 1, "text": "Click use this model.", "uk": "Натисніть «use this model».", "max_syl": 12}]
    assert fix_anglicisms(FakeLLM(), units, domain="IT", log=lambda m: None) == 0
    assert units[0]["uk"] == "Натисніть «use this model»." and units[0]["tts"] == "Натисніть юз зіс модел."


def test_spell_latin_fills_missing_tts_only():
    import json as _json

    from uadub.translate import spell_latin

    asked = []

    class FakeLLM:
        def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
            lines = _json.loads(user)["lines"]
            asked.extend(l["id"] for l in lines)
            return _json.dumps({"lines": [{"id": l["id"], "tts": "Натисніть юз зіс модел."} for l in lines]})

    units = [{"id": 1, "uk": "Натисніть «Use this model»."},
             {"id": 2, "uk": "Відкрийте LM Studio.", "tts": "Відкрийте ел-ем студіо."},
             {"id": 3, "uk": "Усе готово."}]
    assert spell_latin(FakeLLM(), units, log=lambda m: None) == 1
    assert asked == [1] and units[0]["tts"] == "Натисніть юз зіс модел."
    assert units[1]["tts"] == "Відкрийте ел-ем студіо." and "tts" not in units[2]


def test_existing_and_fit_length(tmp_path):
    import numpy as np

    from uadub import audio as A

    wav = tmp_path / "vocals.wav"
    assert A.existing(wav) == wav  # nothing there: the name itself
    A.write_flac(tmp_path / "vocals.flac", np.zeros((10, 2), np.float32), 44100)
    assert A.existing(wav) == tmp_path / "vocals.flac"
    A.write(wav, np.zeros((10, 2), np.float32), 44100)
    assert A.existing(wav) == wav  # WAV wins
    y = np.ones((5, 2), np.float32)
    assert A.fit_length(y, 3).shape == (3, 2)
    padded = A.fit_length(y, 8)
    assert padded.shape == (8, 2) and not padded[5:].any()
    assert A.fit_length(np.ones(4, np.float32), 6).shape == (6,)


def test_to_flac_replaces_wav(tmp_path):
    import numpy as np
    import soundfile as sf

    from uadub import audio as A

    wav = tmp_path / "background.wav"
    A.write(wav, np.full((441, 2), 0.25, np.float32), 44100)
    out = A.to_flac(wav)
    assert out == tmp_path / "background.flac" and not wav.exists()
    y, sr = sf.read(str(out), dtype="float32")
    assert sr == 44100 and y.shape == (441, 2) and abs(float(y[0, 0]) - 0.25) < 1e-4


def _sine_m4a(path, seconds=4, rate=48000):
    import subprocess

    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency=440:sample_rate={rate}:duration={seconds}", "-c:a", "aac", str(path)],
                   check=True)
    return path


def test_extract_audio_clip_is_sample_exact(tmp_path):
    import soundfile as sf

    from uadub import audio as A

    src = _sine_m4a(tmp_path / "src.m4a")
    A.extract_audio(src, tmp_path / "a.wav", 44100, start=1.0, length=1.5)
    assert sf.info(str(tmp_path / "a.wav")).frames == 66150


def test_salvage_audio_clip_is_sample_exact(tmp_path):
    from uadub import audio as A

    src = _sine_m4a(tmp_path / "src.m4a")
    y, runs = A._salvage_audio(src, 44100, start=1.0, length=1.5)
    assert y.shape == (66150, 2) and runs == 1 and abs(y).max() > 0.05


def test_part_fingerprints_only_when_set(tmp_path):
    from uadub.config import Options

    base = dict(input="a.mp4", output="a.uk.mp4", workdir=str(tmp_path), voice="st")
    plain = Options(**base)
    for stage in ("extract", "translate", "mix", "mux"):
        assert not {"clip", "shared_brief", "edge", "loudness_target"} & set(plain.fingerprint(stage))
    (tmp_path / "b.json").write_text("{}")
    (tmp_path / "e.json").write_text("{}")
    part = Options(**base, clip_start=10.0, clip_end=20.0, shared_brief=str(tmp_path / "b.json"),
                   edge_context=str(tmp_path / "e.json"), loudness_target=-19.5)
    assert part.fingerprint("extract")["clip"] == [10.0, 20.0]
    before = part.fingerprint("translate")
    (tmp_path / "b.json").write_text('{"a": 1}')
    after = part.fingerprint("translate")
    assert after["shared_brief"] != before["shared_brief"] and after["edge"] == before["edge"]
    assert part.fingerprint("mix")["loudness_target"] == -19.5
    assert part.fingerprint("mix")["clip"] == [10.0, 20.0] and part.fingerprint("mux")["clip"] == [10.0, 20.0]


def _test_video(path, seconds=6):
    import subprocess

    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=25:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=300:sample_rate=44100:duration={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def test_mux_clip_preview_and_audio_only(tmp_path):
    import numpy as np

    from uadub import audio as A

    dub = tmp_path / "dub.flac"
    A.write_flac(dub, np.zeros((44100 * 2, 2), np.float32), 44100)
    video = _test_video(tmp_path / "v.mp4")
    out = tmp_path / "p.uk.mp4"
    A.mux(video, dub, out, srt=None, keep_original=True, clip=(2.0, 2.0))
    assert abs(A.duration(out) - 2.0) < 0.15 and A.has_stream(out, "video")
    import subprocess

    grainy = tmp_path / "grainy.mp4"  # a real-looking ~400 kbps source (testsrc alone compresses to nothing)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=320x240:rate=25:duration=6", "-vf", "noise=alls=40:allf=t",
                    "-c:v", "libx264", "-b:v", "300k", "-pix_fmt", "yuv420p", str(grainy)], check=True)
    A.mux(grainy, dub, out, srt=None, keep_original=False, clip=(2.0, 2.0))
    source_rate = A.video_bitrate(A.probe(grainy))
    assert source_rate and A.video_bitrate(A.probe(out)) <= 1.5 * source_rate  # previews never outgrow the source
    podcast = _sine_m4a(tmp_path / "pod.m4a", seconds=6)
    out = tmp_path / "p.uk.m4a"
    A.mux(podcast, dub, out, srt=None, keep_original=True, clip=(2.0, 2.0))
    assert abs(A.duration(out) - 2.0) < 0.15 and not A.has_stream(out, "video")


def test_cleanup_part_compresses_stems(tmp_path):
    import numpy as np

    from uadub import audio as A
    from uadub.stages import _cleanup_part

    for name in ("audio.wav", "vocals.wav", "background.wav", "mix.wav"):
        A.write(tmp_path / name, np.zeros((100, 2), np.float32), 44100)
    _cleanup_part(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["background.flac", "vocals.flac"]
    A.write(tmp_path / "audio.wav", np.zeros((100, 2), np.float32), 44100)  # --no-separate part
    for name in ("vocals.flac", "background.flac"):
        (tmp_path / name).unlink()
    _cleanup_part(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["audio.flac"]


def _speechy_db(total, frame=0.05):
    import numpy as np

    db = np.full(int(round(total / frame)), -20.0)
    db[::5] = -65.0  # short gaps between words: sets the silence floor, never a 0.5 s pause
    return db


def test_part_minutes_for():
    from uadub.parts import part_minutes_for

    assert part_minutes_for(44 * 60, None) == 0 and part_minutes_for(46 * 60, None) == 15.0
    assert part_minutes_for(20 * 60, 5) == 5 and part_minutes_for(20 * 60, 15) == 0
    assert part_minutes_for(5 * 3600, 0) == 0


def test_find_cuts_prefers_longest_pause_and_falls_back():
    from uadub.parts import FRAME, find_cuts

    total = 3600.0
    db = _speechy_db(total)

    def quiet(a, b):
        db[int(round(a / FRAME)):int(round(b / FRAME))] = -70.0

    quiet(800, 800.6)  # inside the first window but shorter
    quiet(950, 952)  # the longest pause near 900 s
    quiet(1700, 1701)  # inside the second window (951 + 900 ± 180)
    cuts = find_cuts(db, total, 900.0)
    # a word gap right after a pause may extend it by one 50 ms frame
    assert abs(cuts[0]["time"] - 951.0) < 0.06 and abs(cuts[0]["pause"] - 2.0) < 0.06 and not cuts[0]["fallback"]
    assert abs(cuts[1]["time"] - 1700.5) < 0.06 and not cuts[1]["fallback"]
    assert len(cuts) == 3 and cuts[2]["fallback"]  # no pause near 2600 s: quietest window, flagged
    assert abs(cuts[2]["time"] - 2600.5) < 1.0  # equal loudness everywhere → nearest the target


def test_find_cuts_merges_a_short_tail():
    from uadub.parts import find_cuts

    assert len(find_cuts(_speechy_db(2000.0), 2000.0, 900.0)) == 1  # 900 + 1100, not 900 + 900 + 200
    assert find_cuts(_speechy_db(1100.0), 1100.0, 900.0) == []


def test_frame_db_pads_unknown_tail_with_nan(tmp_path):
    import subprocess

    import numpy as np

    from uadub.parts import frame_db

    src = tmp_path / "a.m4a"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=48000:duration=3",
                    "-af", "volume=enable='between(t,1,2)':volume=0", "-c:a", "aac", str(src)], check=True)
    db = frame_db(src, 3.0)
    assert len(db) == 60 and np.nanmax(db[24:36]) < np.nanmin(db[2:16]) - 30
    longer = frame_db(src, 4.0)  # e.g. the decoder died early on a damaged track
    assert len(longer) == 80 and np.isnan(longer[-15:]).all()


def test_plan_is_sample_aligned_and_reused(tmp_path, monkeypatch):
    from uadub import parts

    calls = []

    def fake_db(video, total, frame=parts.FRAME):
        calls.append(1)
        return _speechy_db(total, frame)

    monkeypatch.setattr(parts, "frame_db", fake_db)
    monkeypatch.setattr(parts.A, "duration", lambda p: 2000.123)
    plan = parts.load_or_make_plan(tmp_path, tmp_path / "v.mp4", 15.0, 44100, log=lambda m: None)
    assert len(plan["parts"]) == 2 and plan["parts"][-1]["end"] == 2000.123
    assert plan["parts"][0]["end"] == plan["parts"][1]["start"]
    assert all(abs(p["start"] * 44100 - round(p["start"] * 44100)) < 1e-6 for p in plan["parts"])
    assert plan["parts"][-1]["pause"] is None and "частин" in parts.format_plan(plan)
    parts.load_or_make_plan(tmp_path, tmp_path / "v.mp4", 15.0, 44100, log=lambda m: None)
    assert len(calls) == 1  # same input and settings: plan reused, part caches stay valid
    parts.load_or_make_plan(tmp_path, tmp_path / "v.mp4", 10.0, 44100, log=lambda m: None)
    assert len(calls) == 2


def test_frame_db_fails_when_nothing_decodes(tmp_path):
    import pytest

    from uadub.parts import frame_db

    junk = tmp_path / "x.mp4"
    junk.write_text("not media")
    with pytest.raises(SystemExit) as e:
        frame_db(junk, 3.0)
    assert "x.mp4" in str(e.value)


def test_corrupt_plan_json_is_replanned(tmp_path, monkeypatch):
    from uadub import parts

    monkeypatch.setattr(parts, "frame_db", lambda v, t, frame=parts.FRAME: _speechy_db(t, frame))
    monkeypatch.setattr(parts.A, "duration", lambda p: 2000.0)
    (tmp_path / "plan.json").write_text('{"input": "tru')
    plan = parts.load_or_make_plan(tmp_path, tmp_path / "v.mp4", 15.0, 44100, log=lambda m: None)
    assert len(plan["parts"]) == 2


def test_long_brief_map_reduce_and_fallback():
    import json as _json

    from uadub import translate as T

    units = [{"text": "a" * 100} for _ in range(30)]
    chunks = T.chunk_units(units, limit=1000)
    assert [len(c) for c in chunks] == [9, 9, 9, 3]

    class FakeLLM:
        def __init__(self, merge_ok):
            self.merge_ok, self.briefs = merge_ok, 0

        def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
            if system.startswith("You merge partial"):
                return _json.dumps({"summary": "Усе відео.", "domain": "IT",
                                    "glossary": [{"src": "deploy", "uk": "деплой"}]}) if self.merge_ok else "oops"
            self.briefs += 1
            return _json.dumps({
                "summary": f"Частина {self.briefs}.", "domain": "IT", "address": "ви",
                "speaker_gender": "female" if self.briefs == 2 else "male",
                "glossary": [{"src": "deploy", "uk": "деплой" if self.briefs == 1 else "розгортання"},
                             {"src": f"t{self.briefs}", "uk": "x"}],
                "characters": [{"name": "Bob", "uk": "Боб", "gender": "male"}], "idioms": [], "asr_fixes": []})

    llm = FakeLLM(True)
    brief = T.long_brief(llm, units, limit=1000, log=lambda m: None)
    assert llm.briefs == 4 and brief["summary"] == "Усе відео."
    brief = T.long_brief(FakeLLM(False), units, limit=1000, log=lambda m: None)  # merge reply is broken
    assert brief["speaker_gender"] == "male" and brief["address"] == "ви" and brief["domain"] == "IT"
    assert [g["uk"] for g in brief["glossary"] if g["src"] == "deploy"] == ["деплой"]
    assert len(brief["characters"]) == 1 and brief["summary"].startswith("Частина 1.")
    single = T.long_brief(FakeLLM(True), units[:3], limit=1000, log=lambda m: None)
    assert single["summary"] == "Частина 1."  # one chunk: no merge call
    forced = T.long_brief(FakeLLM(False), units, domain="медицина", limit=1000, log=lambda m: None)
    assert forced["domain"] == "медицина"

    class CrashingMerge(FakeLLM):  # e.g. a ValueError or a timeout from the backend, not a RuntimeError
        def chat(self, system, user, **kw):
            if system.startswith("You merge partial"):
                raise TimeoutError("backend stalled")
            return super().chat(system, user, **kw)

    logs = []
    brief = T.long_brief(CrashingMerge(True), units, limit=1000, log=logs.append)
    assert brief["address"] == "ви" and any("за правилами" in m for m in logs)
    assert [m for m in logs if "шматок" in m] == [f"   • бриф: шматок {i}/4" for i in range(1, 5)]

    class GreedyMerge(FakeLLM):  # the merge ignores the glossary limit
        def chat(self, system, user, **kw):
            if system.startswith("You merge partial"):
                return _json.dumps({"summary": "S", "glossary": [{"src": f"t{i}", "uk": "x"} for i in range(60)]})
            return super().chat(system, user, **kw)

    assert len(T.long_brief(GreedyMerge(True), units, limit=1000, log=lambda m: None)["glossary"]) == 25
    assert len(T.long_brief(GreedyMerge(True), units, domain="IT", limit=1000, log=lambda m: None)["glossary"]) == 40
    from uadub.parts import brief_summary

    assert brief_summary({"domain": "IT", "glossary": [{}, {}]}) == "   • бриф готовий: сфера «IT», термінів у глосарії: 2"


def test_context_window_adds_edges():
    from uadub.translate import _context_window

    units = [{"text": f"line {i}"} for i in range(3)]
    assert _context_window(units, 0, 3) == "» line 0\n» line 1\n» line 2"
    text = _context_window(units, 0, 3, {"before": "PREV", "after": "NEXT"})
    assert text.startswith("PREV\n") and text.endswith("\nNEXT")


def test_translate_units_uses_shared_brief_and_edges():
    import json as _json

    from uadub.translate import translate_units

    seen = []

    class FakeLLM:
        def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
            seen.append((system, user))
            if system.startswith("You are an expert audiovisual translator"):
                ids = [l["id"] for l in _json.loads(user)["lines"]]
                return _json.dumps({"lines": [{"id": i, "uk": "Робимо деплой."} for i in ids]})
            return _json.dumps({"lines": []})

    units = [{"id": 1, "text": "Let's deploy.", "start": 0.0, "end": 2.0, "slot_end": 2.0}]
    translate_units(FakeLLM(), units, rate=6.0, gender="male", glossary_path=None, stress="off",
                    shared_brief={"summary": "S", "glossary": [{"src": "deploy", "uk": "деплой"}]},
                    edge={"before": "PREVIOUS PART", "after": ""}, log=lambda m: None)
    assert not any(s.startswith("You prepare a translation brief") for s, _ in seen)
    system, user = next(x for x in seen if x[0].startswith("You are an expert audiovisual translator"))
    assert "deploy → деплой" in system and "PREVIOUS PART" in user


def test_assemble_concatenates_parts_in_sync(tmp_path):
    import json as _json
    import subprocess

    import numpy as np

    from uadub import audio as A
    from uadub.parts import assemble

    video = _test_video(tmp_path / "v.mp4", seconds=6)
    items = []
    for n, (start, end) in enumerate([(0.0, 2.5), (2.5, 6.0)], 1):
        w = tmp_path / f"p{n}"
        w.mkdir()
        A.write_flac(w / "dub.flac", np.full((round((end - start) * 44100), 2), 0.1, np.float32), 44100)
        (w / "units.json").write_text(_json.dumps(
            [{"id": 1, "start": 0.5, "end": 1.5, "slot_end": 2.0, "text": f"Hi {n}", "uk": f"Привіт {n}"}]))
        items.append((w, start))
    out = tmp_path / "v.uk.mp4"
    assemble(video, items, out, tmp_path / "master", src_lang="en", keep_original=True)
    assert abs(A.duration(out) - 6.0) < 0.1 and A.has_stream(out, "video")
    a = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration",
                        "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout
    assert abs(float(a) - 6.0) < 0.06
    srt = out.with_suffix(".srt").read_text(encoding="utf-8")
    assert "00:00:03,000" in srt and "Привіт 2" in srt  # second part's line shifted by 2.5 s
    units = _json.loads((tmp_path / "master" / "units.json").read_text())
    assert [u["id"] for u in units] == [1, 2] and units[1]["start"] == 3.0


def _long_fixture(tmp_path, monkeypatch, fail):
    import json as _json

    from uadub import cli, parts
    from uadub.config import Options

    opt = Options(input=str(tmp_path / "long.mp4"), output=str(tmp_path / "long.uk.mp4"),
                  workdir=str(tmp_path / "long.uadub"), voice="st")
    plan = {"duration": 30.0, "sample_rate": 44100, "part_minutes": 0.2, "parts": [
        {"n": 1, "start": 0.0, "end": 10.0, "pause": 1.0, "fallback": False},
        {"n": 2, "start": 10.0, "end": 20.0, "pause": 0.8, "fallback": False},
        {"n": 3, "start": 20.0, "end": 30.0, "pause": None, "fallback": False}]}
    calls, assembled = [], []

    def fake_run(po, *, redo=None, stop_after=None, review=False, review_with=None, text=False,
                 prefix="", summary=True):
        n = int(po.work.name)
        calls.append((n, stop_after, po.shared_brief, po.loudness_target))
        po.work.mkdir(parents=True, exist_ok=True)
        (po.work / "transcript.json").write_text(_json.dumps([{"start": 0, "end": 1, "text": f"part {n}"}]))
        (po.work / "meta.json").write_text(_json.dumps({"duration": 10.0}))
        if stop_after == "asr":
            return
        if n in fail:
            raise SystemExit("\nЕтап «tts» завершився з помилкою (код 1).")
        if not (po.work / "dub.flac").exists():
            (po.work / "dub.flac").write_bytes(b"x")
            (po.work / "units.json").write_text("[]")

    def fake_assemble(video, items, out, master, **kw):
        assembled.append([n for n, _ in enumerate(items, 1)])
        Path(out).write_bytes(b"video")

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    monkeypatch.setattr(parts, "build_shared_brief",
                        lambda master, works: (master / "long_brief.json").write_text("{}"))
    monkeypatch.setattr(parts, "speech_loudness", lambda w, sr: -20.0)
    monkeypatch.setattr(parts, "assemble", fake_assemble)
    return opt, plan, calls, assembled


def test_run_long_isolates_failures_and_resumes(tmp_path, monkeypatch):
    import pytest

    from uadub import parts

    fail = {2}
    opt, plan, calls, assembled = _long_fixture(tmp_path, monkeypatch, fail)
    with pytest.raises(SystemExit) as e:
        parts.run_long(opt, plan)
    assert "02" in str(e.value) and not assembled
    assert [c[0] for c in calls if c[1] == "asr"] == [1, 2, 3]  # phase 1 for all parts first
    phase3 = [c for c in calls if c[1] is None]
    assert [c[0] for c in phase3] == [1, 2, 3]  # part 3 still made after part 2 failed
    assert all(c[2] and c[2].endswith("long_brief.json") and c[3] == -20.0 for c in phase3)
    assert (tmp_path / "long.uadub" / "edge" / "02.json").exists()
    import json as _json

    state = _json.loads((tmp_path / "long.uadub" / "state.json").read_text())
    assert list(state["failed"]) == ["2"] and "tts" in state["failed"]["2"]
    fail.clear()
    calls.clear()
    parts.run_long(opt, plan)
    assert assembled == [[1, 2, 3]]
    assert not _json.loads((tmp_path / "long.uadub" / "state.json").read_text())["failed"]


def test_run_long_reassembles_when_a_part_changes(tmp_path, monkeypatch):
    import os

    from uadub import parts

    opt, plan, calls, assembled = _long_fixture(tmp_path, monkeypatch, set())
    parts.run_long(opt, plan)
    parts.run_long(opt, plan)
    assert len(assembled) == 1  # nothing changed: no second assembly
    dub = tmp_path / "long.uadub" / "parts" / "02" / "dub.flac"
    dub.write_bytes(b"re-dubbed after a review.md edit")
    os.utime(dub, ns=(dub.stat().st_atime_ns, dub.stat().st_mtime_ns + 10**9))
    parts.run_long(opt, plan)
    assert len(assembled) == 2
    assert not (tmp_path / "long.uk.parts").exists()  # previews removed without --keep-parts


def test_run_long_reassembles_when_keep_original_changes(tmp_path, monkeypatch):
    from dataclasses import replace

    from uadub import parts

    opt, plan, calls, assembled = _long_fixture(tmp_path, monkeypatch, set())
    parts.run_long(opt, plan)
    parts.run_long(replace(opt, keep_original=not opt.keep_original), plan)
    assert len(assembled) == 2


def test_run_long_user_stop_ends_the_run(tmp_path, monkeypatch):
    import pytest

    from uadub import cli, parts

    opt, plan, calls, assembled = _long_fixture(tmp_path, monkeypatch, set())

    def stopper(po, **kw):
        calls.append(int(po.work.name))
        raise cli.UserStop("Зупинено.")

    monkeypatch.setattr(cli, "run_pipeline", stopper)
    with pytest.raises(cli.UserStop):
        parts.run_long(opt, plan)
    assert calls == [1]


def test_run_long_loudness_failure_is_a_part_failure_and_early_stop(tmp_path, monkeypatch):
    import pytest

    from uadub import parts

    opt, plan, calls, assembled = _long_fixture(tmp_path, monkeypatch, set())

    def bad(w, sr):
        if w.name == "02":
            raise RuntimeError("broken stems")
        return -20.0

    monkeypatch.setattr(parts, "speech_loudness", bad)
    with pytest.raises(SystemExit) as e:
        parts.run_long(opt, plan)
    assert "02" in str(e.value) and "broken stems" in str(e.value)
    calls.clear()
    monkeypatch.setattr(parts, "speech_loudness", lambda w, sr: -20.0)
    parts.run_long(opt, plan, stop_after="extract")
    assert {c[1] for c in calls} == {"extract"}


def test_no_separate_after_part_cleanup_extracts_audio_again(tmp_path):
    import numpy as np

    from uadub import audio as A
    from uadub.config import Options
    from uadub.stages import _cleanup_part, stage_separate

    src = _sine_m4a(tmp_path / "src.m4a")
    w = tmp_path / "part"
    w.mkdir()
    for name in ("audio.wav", "vocals.wav", "background.wav", "mix.wav"):
        A.write(w / name, np.zeros((100, 2), np.float32), 44100)
    _cleanup_part(w)  # separated part: audio.wav is gone, stems are FLAC
    assert not A.existing(w / "audio.wav").exists()
    opt = Options(input=str(src), output=str(tmp_path / "o.m4a"), workdir=str(w), separate=False,
                  clip_start=1.0, clip_end=2.5)
    stage_separate(opt)  # the user reruns the part with --no-separate
    assert (w / "audio.wav").exists() and not A.existing(w / "vocals.wav").exists()
    assert A.read(w / "audio.wav")[0].shape == (66150, 2)


def test_damaged_part_goes_on_but_whole_file_stops(tmp_path, monkeypatch):
    import subprocess

    import numpy as np
    import pytest
    import soundfile as sf

    from uadub import audio as A

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", f"{A._DECODE_ERROR}\n" * 3)

    monkeypatch.setattr(A.subprocess, "run", fake_run)
    monkeypatch.setattr(A, "_salvage_audio",
                        lambda v, sr, start=0.0, length=None: (np.zeros((round((length or 3.0) * sr), 2), np.float32), 7))
    A.extract_audio(tmp_path / "v.mp4", tmp_path / "part.wav", 1000, start=5.0, length=2.0)
    assert sf.info(str(tmp_path / "part.wav")).frames == 2000  # a silent part, the long run goes on
    with pytest.raises(SystemExit):
        A.extract_audio(tmp_path / "v.mp4", tmp_path / "whole.wav", 1000)


def test_choose_part_minutes_keeps_whole_runs_and_subs(tmp_path):
    import json as _json

    import pytest

    from uadub.config import Options
    from uadub.parts import choose_part_minutes

    notes = []
    base = dict(input="v.mp4", output="v.uk.mp4", workdir=str(tmp_path / "w"))
    long = 60 * 60
    assert choose_part_minutes(Options(**base), long, log=notes.append) == 15.0 and not notes
    assert choose_part_minutes(Options(**base), 30 * 60, log=notes.append) == 0
    # --subs: automatic split falls back to the whole pipeline; an explicit split is an error
    assert choose_part_minutes(Options(**base, subs="v.srt"), long, log=notes.append) == 0
    assert len(notes) == 1 and "--subs" in notes[0]
    with pytest.raises(SystemExit):
        choose_part_minutes(Options(**base, subs="v.srt", part_minutes=10), long, log=notes.append)
    # a work folder of an earlier whole run stays whole (its caches are kept)
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "state.json").write_text(_json.dumps({"extract": {}, "separate": {}}))
    notes.clear()
    assert choose_part_minutes(Options(**base), long, log=notes.append) == 0
    assert len(notes) == 1 and "--part-minutes 15" in notes[0]
    assert choose_part_minutes(Options(**base, part_minutes=15), long, log=notes.append) == 15.0
    (tmp_path / "w" / "plan.json").write_text("{}")  # an earlier long run: stays in part mode
    assert choose_part_minutes(Options(**base), long, log=notes.append) == 15.0


def test_parts_word_plural():
    from uadub.parts import parts_word

    assert [parts_word(n) for n in (1, 2, 4, 5, 11, 12, 14, 21, 22, 25, 111)] == [
        "1 частина", "2 частини", "4 частини", "5 частин", "11 частин", "12 частин", "14 частин",
        "21 частина", "22 частини", "25 частин", "111 частин"]


def test_non_object_plan_json_is_replanned(tmp_path, monkeypatch):
    from uadub import parts

    monkeypatch.setattr(parts, "frame_db", lambda v, t, frame=parts.FRAME: _speechy_db(t, frame))
    monkeypatch.setattr(parts.A, "duration", lambda p: 2000.0)
    (tmp_path / "plan.json").write_text("[1, 2]")
    plan = parts.load_or_make_plan(tmp_path, tmp_path / "v.mp4", 15.0, 44100, log=lambda m: None)
    assert len(plan["parts"]) == 2 and "2 частини" in parts.format_plan(plan)


def test_run_long_stop_after_mux_assembles(tmp_path, monkeypatch):
    from uadub import parts

    opt, plan, calls, assembled = _long_fixture(tmp_path, monkeypatch, set())
    parts.run_long(opt, plan, stop_after="mux")
    assert assembled == [[1, 2, 3]]


def test_run_long_remakes_a_missing_part_dub(tmp_path, monkeypatch):
    from uadub import parts

    opt, plan, calls, assembled = _long_fixture(tmp_path, monkeypatch, set())
    parts.run_long(opt, plan)
    from uadub import cli

    redos = []
    fake = cli.run_pipeline
    real_dub = tmp_path / "long.uadub" / "parts" / "02" / "dub.flac"

    def no_dub(po, **kw):  # phase 3 sees the state "done" and does not recreate the file
        redos.append((int(po.work.name), kw.get("redo")))
        if kw.get("redo") == "mix":
            fake(po, **kw)

    monkeypatch.setattr(cli, "run_pipeline", no_dub)
    real_dub.unlink()
    parts.run_long(opt, plan)
    assert (2, "mix") in redos and real_dub.exists() and len(assembled) == 2


def test_brief_child_reports_progress(tmp_path, monkeypatch, capsys):
    import json as _json

    from uadub import llm as L
    from uadub import parts
    from uadub.config import Options

    class FakeLLM:
        def chat(self, system, user, **kw):
            return _json.dumps({"summary": "S", "domain": "IT", "glossary": [{"src": "a", "uk": "б"}]})

        def close(self):
            pass

    monkeypatch.setattr(L, "make_llm", lambda spec: FakeLLM())
    Options(input="v.mp4", output="v.uk.mp4", workdir=str(tmp_path)).save(tmp_path / "options.json")
    w = tmp_path / "parts" / "01"
    w.mkdir(parents=True)
    (w / "transcript.json").write_text(_json.dumps([{"text": "Hello."}]))
    parts._brief_child(str(tmp_path), [str(w)])
    out = [line for line in capsys.readouterr().out.splitlines()]
    assert all(line.strip() for line in out)  # no stray blank lines
    assert "   • бриф: шматок 1/1" in out and out[-1] == "   • бриф готовий: сфера «IT», термінів у глосарії: 1"
    assert _json.loads((tmp_path / "long_brief.json").read_text())["domain"] == "IT"


def test_place_clips_per_line_caps():
    # A line already at the pace ceiling gets its own, lower cap; below `min_stretch` it is left alone.
    units = [{"start": 0.0, "end": 2.0, "slot_end": 2.5}, {"start": 2.6, "end": 4.0, "slot_end": 5.0}]
    plan = place_clips(units, [3.5, 1.0], max_speed=1.25, spill=0.5, caps=[1.04, 1.25])
    assert plan[0]["speed"] == 1.0 and plan[1]["start"] > 2.6
    plan = place_clips(units, [3.5, 1.0], max_speed=1.25, spill=0.5, caps=[1.1, 1.25])
    assert abs(plan[0]["speed"] - 1.1) < 1e-6


def test_pace_cap():
    from uadub.fit import pace_cap

    assert pace_cap(2.0, 10, 1.15) == 1.15  # 5 syl/s: room up to 7.5
    assert abs(pace_cap(2.0, 14, 1.15) - 7.5 * 2.0 / 14) < 1e-6  # 7 syl/s: only ~1.07 left
    assert pace_cap(2.0, 20, 1.15) == 1.0  # already past the ceiling
    assert pace_cap(2.0, 0, 1.15) == 1.15  # no syllables: engine cap only


def test_place_clips_keeps_a_breath_between_lines():
    # When a line overruns, the next one starts after a natural pause, not glued at 50 ms.
    units = [{"start": 0.0, "end": 2.0, "slot_end": 2.5}, {"start": 2.6, "end": 4.0, "slot_end": 5.0}]
    plan = place_clips(units, [2.8, 1.0], max_speed=1.25)
    assert abs(plan[1]["start"] - (2.8 + 0.5)) < 1e-6  # the speaker paused 0.6 s here → clamped to 0.5


def test_budgets_reserve_a_pause_and_assume_a_natural_pace():
    from uadub.translate import set_budgets

    units = [{"start": 0.0, "end": 2.0, "slot_end": 2.8}, {"start": 3.0, "end": 4.0, "slot_end": 4.1}]
    set_budgets(units, rate=4.8, max_speed=1.25)
    # (2.8 − 0.3 s pause) × 4.8 syl/s × 1.1 = 13.2 → 13; the old formula gave 2.8 × 4.8 × 1.2 = 16
    assert units[0]["max_syl"] == 13
    # the reserve never eats into the spoken part of the line: max(1.0, 1.1 − 0.3) × 4.8 × 1.1 = 5
    assert units[1]["max_syl"] == 5


def test_version_numbers_after_a_latin_name_are_read_digit_by_digit():
    assert to_speech_text("модель Qwen 3.6.") == "модель квен три шість."
    assert to_speech_text("Python 3.12 вийшов") == "пайтон три дванадцять вийшов"
    assert "один кома п'ять" in to_speech_text("версія 1.5")  # a plain decimal keeps the comma


def test_match_spectrum_moves_the_dub_towards_the_reference():
    import numpy as np
    from uadub.audio import match_spectrum

    rng = np.random.default_rng(0)
    sr = 24000
    white = rng.standard_normal(sr * 4).astype(np.float32)
    bright = np.diff(white, prepend=0.0).astype(np.float32)  # reference: tilted up
    dull = np.convolve(white, np.ones(8) / 8, mode="same").astype(np.float32)  # dub: tilted down

    def tilt(y):
        spec = np.abs(np.fft.rfft(y)) ** 2
        f = np.fft.rfftfreq(len(y), 1 / sr)
        lo, hi = spec[(f > 200) & (f < 800)].mean(), spec[(f > 3000) & (f < 6000)].mean()
        return 10 * np.log10(hi / lo)

    before = abs(tilt(dull) - tilt(bright))  # ~33 dB apart
    out = match_spectrum(dull, bright, sr, max_db=40.0)
    assert len(out) == len(dull)
    assert abs(tilt(out) - tilt(bright)) < 3.0  # unclamped: the tilt is matched
    # the default ±6 dB clamp moves the tilt by about 12 dB and no more
    after = abs(tilt(match_spectrum(dull, bright, sr)) - tilt(bright))
    assert before - 14 < after < before - 8


def test_st_engine_speed_compensates_the_nonlinear_response():
    # Measured: StyleTTS2 `speed` 1.1 shortens a line by ~6–8 %, 1.2 by ~17 %, 1.3 by ~25 %; 1.4 jumps.
    from uadub.fit import st_engine_speed

    assert st_engine_speed(1.0) == 1.0
    assert abs(st_engine_speed(1.08) - 1.1) < 1e-6
    assert abs(st_engine_speed(1.16) - 1.2) < 1e-6
    assert st_engine_speed(1.5) == 1.35  # never into the region where the engine garbles


def test_unify_pronunciations_makes_a_name_sound_the_same_in_every_line():
    from uadub.translate import unify_pronunciations

    units = [
        {"id": 1, "uk": "Для LM Studio опцій немає.", "tts": "Для ел ем студіо опцій немає."},
        {"id": 2, "uk": "Відкриється LM Studio з посиланням.", "tts": "Відкриється ел ем студіо з посиланням."},
        {"id": 3, "uk": "В LM Studio ми оберемо варіант.", "tts": "В ель ем студіо ми оберемо варіант."},
        {"id": 4, "uk": "Прокрутіть до LM Studio, і це знову відкриє.", "tts": "Прокрутіть до ел-ем студіо, і це знову відкриє."},
        {"id": 5, "uk": "Той самий список із Hugging Face.", "tts": "Той самий список із хаґінґ фейс."},
        {"id": 6, "uk": "Без латинки.", "tts": None},
    ]
    changed = unify_pronunciations(units)
    # «LM» is an acronym: StyleTTS2 says our hyphenated letter spelling clearly, the LLM's loose
    # «ел ем» / «ель ем» is slurred. So the term takes textnorm's form in every line.
    assert changed == 3
    assert units[0]["tts"] == "Для ел-ем студіо опцій немає."
    assert units[2]["tts"] == "В ел-ем студіо ми оберемо варіант."
    assert units[3]["tts"] == "Прокрутіть до ел-ем студіо, і це знову відкриє."
    assert units[4]["tts"] == "Той самий список із хаґінґ фейс."  # a plain name seen once is left alone


def test_unify_pronunciations_majority_for_plain_names():
    from uadub.translate import unify_pronunciations

    units = [
        {"id": 1, "uk": "Відкрийте Hugging Face.", "tts": "Відкрийте хаґінґ фейс."},
        {"id": 2, "uk": "На Hugging Face є список.", "tts": "На хагінг фейс є список."},
        {"id": 3, "uk": "Знову Hugging Face.", "tts": "Знову хаґінґ фейс."},
    ]
    assert unify_pronunciations(units) == 1
    assert units[1]["tts"] == "На хаґінґ фейс є список."


def test_budgets_also_give_a_word_count():
    # LLMs count words far better than syllables: ~2.4 syllables per Ukrainian word.
    from uadub.translate import set_budgets

    units = [{"start": 0.0, "end": 5.0, "slot_end": 5.8}]
    set_budgets(units, rate=4.8, max_speed=1.25)
    assert units[0]["max_syl"] == 29
    assert units[0]["max_words"] == 12


def test_lost_facts_flags_dropped_names_numbers_and_labels():
    from uadub.translate import lost_facts

    old = "Натисніть «Використати цю модель», щоб завантажити Qwen 3.6 з Hugging Face."
    assert lost_facts(old, "Натисніть кнопку, щоб завантажити Qwen 3.6 з Hugging Face.") == ["«Використати цю модель»"]
    assert lost_facts(old, "Натисніть «Використати цю модель» і завантажте Qwen з Hugging Face.") == ["3.6"]
    assert lost_facts(old, "Натисніть «Використати цю модель», щоб завантажити Qwen 3.6.") == ["Hugging Face"]
    assert lost_facts(old, "Натисніть «Використати цю модель» — і Qwen 3.6 завантажиться з Hugging Face.") == []
    # case and quote style do not matter
    assert lost_facts("Кнопка «Завантажити» тут.", "Кнопка „завантажити“ — тут.") == []


def test_unify_pronunciations_prefers_the_brief():
    from uadub.translate import unify_pronunciations

    units = [
        {"id": 1, "uk": "Відкрийте Hugging Face.", "tts": "Відкрийте хагінг фейс."},
        {"id": 2, "uk": "На Hugging Face є список.", "tts": "На хагінг фейс є список."},
    ]
    assert unify_pronunciations(units, {"Hugging Face": "хаґінґ фейс"}) == 2
    assert units[0]["tts"] == "Відкрийте хаґінґ фейс."
    assert units[1]["tts"] == "На хаґінґ фейс є список."


def test_glossary_pronunciations_from_the_brief():
    from uadub.translate import glossary_pronunciations

    gl = [{"src": "LM Studio", "uk": "LM Studio", "say": "ел-ем студіо"},
          {"src": "quantization", "uk": "квантування"},
          {"src": "Hugging Face", "uk": "Hugging Face", "say": "Hugging Face"},  # not Cyrillic: ignored
          {"src": "GitHub", "uk": "GitHub", "say": "ґіт+хаб"}]  # stress marks are stripped
    assert glossary_pronunciations(gl) == {"LM Studio": "ел-ем студіо", "GitHub": "ґітхаб"}


def test_unify_pronunciations_two_names_in_one_line():
    # Replacing the first name must not shift the span of the second one («еем-ел-екс» bug).
    from uadub.translate import unify_pronunciations

    units = [
        {"id": 1, "uk": "Оберіть LM Studio чи MLX.", "tts": "Оберіть ель ем студіо чи ем-ел-ікс."},
        {"id": 2, "uk": "Знову LM Studio.", "tts": "Знову ел-ем студіо."},
    ]
    unify_pronunciations(units)
    assert units[0]["tts"] == "Оберіть ел-ем студіо чи ем-ел-екс."


def test_clean_tts_rejects_garbage_letters():
    from uadub.translate import _clean_tts

    assert _clean_tts("файл завеликий", "файл завеликий через відсутність відеокар粹карти.") == ""
    assert _clean_tts("LM Studio тут", "ел-ем студіо тут") == "ел-ем студіо тут"


def test_st_speed_targets_one_pace_in_both_directions():
    from uadub.fit import st_speed

    # 12 syllables in 2.88 s = 4.2 syl/s: sped up to the target pace 5.6 → ratio 5.6/4.17 = 1.344 → cap 1.35
    assert abs(st_speed(2.88, 12, 3.5, pace=5.6) - 5.6 * 2.88 / 12) < 1e-6
    # 41 syllables in 5.02 s = 8.2 syl/s: slowed down towards the pace, as far as the engine allows (0.89)
    assert abs(st_speed(5.02, 41, 8.0, pace=5.6) - 0.89) < 1e-6
    # within ±5 % of the pace: untouched
    assert st_speed(2.70, 15, 3.0, pace=5.6) == 1.0  # 5.56 syl/s
    # slowing down never makes the line miss its slot: 20 syl in 2.9 s (6.9 syl/s) would want 0.81 → fits exactly
    assert abs(st_speed(2.9, 20, 3.1, pace=5.6) - 2.9 / 3.1) < 1e-6
    # too long for the slot: sped up to fit, still never past the ceiling
    assert abs(st_speed(3.16, 17, 2.96, pace=5.6) - 3.16 / 2.96) < 1e-6
    assert abs(st_speed(2.75, 20, 1.84, pace=5.6) - 7.5 * 2.75 / 20) < 1e-6


def test_st_engine_speed_slows_down_too():
    from uadub.fit import st_engine_speed

    # Measured: engine 0.9 → 5 % longer, 0.85 → 11 %, 0.8 → 15 %.
    assert abs(st_engine_speed(0.95) - (1 - 0.05 * 1.4)) < 1e-6
    assert st_engine_speed(0.7) == 0.85  # never below the region that still sounds natural


def test_place_clips_mirrors_the_original_pause_after_an_overrun():
    # The first line overruns; the second starts after the pause the speaker made there (0.4 s),
    # clamped to 0.2–0.5 s.
    units = [{"start": 0.0, "end": 2.0, "slot_end": 2.5}, {"start": 2.4, "end": 4.0, "slot_end": 5.0},
             {"start": 4.0, "end": 5.0, "slot_end": 5.5}]
    plan = place_clips(units, [2.8, 1.9, 0.5], max_speed=1.25)
    assert abs(plan[1]["start"] - (2.8 + 0.4)) < 1e-6
    assert abs(plan[2]["start"] - (plan[1]["start"] + 1.9 + 0.2)) < 1e-6  # no pause in the original → 0.2
    units[1]["start"] = 3.0  # a 1 s pause in the original → at most 0.5
    plan = place_clips(units, [3.5, 1.9, 0.5], max_speed=1.25, spill=0.0, caps=[1.0, 1.0, 1.0])
    assert abs(plan[1]["start"] - (3.5 + 0.5)) < 1e-6


def test_emotion_strength_fades_on_short_lines():
    from uadub.fit import emotion_strength

    assert emotion_strength(0.6, 14) == 0.6  # 14+ syllables: full strength
    assert abs(emotion_strength(0.6, 9) - 0.3) < 1e-9  # halfway
    assert abs(emotion_strength(0.6, 5) - 0.18) < 1e-9  # short lines keep 30 %
    assert emotion_strength(0.0, 20) == 0.0


def test_shortening_rejects_an_undershoot():
    from uadub.translate import shorten_ok

    # 26 syllables for a budget of 24 (8 % over): a rewrite of 14 syllables threw away too much
    assert not shorten_ok(old_syl=26, new_syl=14, max_syl=24)
    assert shorten_ok(old_syl=26, new_syl=22, max_syl=24)
    # a line twice the budget may legitimately come back short
    assert shorten_ok(old_syl=48, new_syl=14, max_syl=24)
    assert not shorten_ok(old_syl=26, new_syl=26, max_syl=24)  # not shorter at all


def test_letter_names_are_stressed_on_the_last_letter():
    from uadub.tts import stress_letter_names

    assert stress_letter_names("ел-ем студіо або ем-ел-екс і пі-сі.") == "ел-е\u0301м студіо або ем-ел-е\u0301кс і пі-сі\u0301."
    assert stress_letter_names("оупен-ей-ай і чат-джі-пі-ті") == "оупен-ей-а\u0301й і чат-джі-пі-ті\u0301"
    assert stress_letter_names("ві-рем і мак-о-ес") == "ві-рем і мак-о-ес"  # not letter chains


def test_stress_fallback_by_prefix():
    from uadub.stress import stress_by_prefix

    # «відфільтруєте» is not in the dictionary, «фільтруєте» is: the stress moves with the stem
    assert stress_by_prefix("відфільтруєте", {"фільтруєте": 1}) == 2  # vowel index in the long word
    assert stress_by_prefix("двобітну", {"бітну": 0}) == 1
    assert stress_by_prefix("вийти", {"йти": 0}) is None  # «ви-» takes the stress itself: not derived this way
    assert stress_by_prefix("незнайоме", {}) is None


def test_budgets_follow_the_dub_pace_for_engines_that_control_duration():
    from uadub.translate import set_budgets

    units = [{"start": 0.0, "end": 5.0, "slot_end": 5.8}]
    set_budgets(units, rate=5.6, max_speed=1.25, fill=1.05)  # st/omni: the pace itself, +5 % tolerance
    assert units[0]["max_syl"] == 32  # 5.5 × 5.6 × 1.05 = 32.3


def test_expand_ok_accepts_only_a_fuller_line_within_budget():
    from uadub.translate import expand_ok, needs_expansion

    assert needs_expansion(syl=16, max_syl=29, src="And when you click that, it will ask you to open an LM Studio")
    assert not needs_expansion(syl=24, max_syl=29, src="And when you click that, it will ask you")  # 83 %: fine
    assert not needs_expansion(syl=5, max_syl=12, src="Okay. So.")  # nothing to restore from
    assert expand_ok(old_syl=16, new_syl=26, max_syl=29)
    assert not expand_ok(old_syl=16, new_syl=15, max_syl=29)  # not longer
    assert not expand_ok(old_syl=16, new_syl=34, max_syl=29)  # over the budget


def test_homograph_fallback_marks_the_first_dictionary_variant():
    from uadub.translate import _fallback_marks

    ask = [{"id": "0:2", "_options": [0, 1]}, {"id": "0:5", "_options": [1, 2]}, {"id": "3:1", "_options": [0, 2]}]
    marks = {0: {2: 1}}  # the two votes agreed on the first word only
    assert _fallback_marks(ask, marks, broad=False) == {0: {2: 1}}
    assert _fallback_marks(ask, marks, broad=True) == {0: {2: 1, 5: 1}, 3: {1: 0}}


def test_builtin_stress_for_tech_names_and_bit_words():
    from uadub.stress import StressFixer

    fixer = StressFixer("dict", [], target="acute")
    assert fixer.apply("хаґінґ фейс, двобітну версію, її список") == "ха́ґінґ фейс, двобі́тну версію, ї́ї список".replace("ї́ї", "її́")
    # OmniVoice (ARPAbet) does not get these: a transcription would add an English accent
    assert StressFixer("dict", [], target="arpa").apply("хаґінґ фейс") == "хаґінґ фейс"


def test_line_start_shared_by_mix_and_tts():
    from uadub.fit import line_start

    u = {"start": 2.4, "end": 4.0}
    assert line_start(u, None, None) == 2.4  # first line: on time
    assert line_start(u, 2.0, 2.0) == 2.4  # previous ended early: on time
    assert abs(line_start(u, 2.8, 2.0) - 3.2) < 1e-9  # ran late: after the speaker's own 0.4 s pause
    assert abs(line_start(u, 2.8, 2.4) - 3.0) < 1e-9  # no pause in the original → 0.2
    assert abs(line_start(u, 2.8, 1.0) - 3.3) < 1e-9  # a 1.4 s pause → at most 0.5


def test_repeated_starts():
    from uadub.translate import repeated_starts

    units = [{"uk": "Після фільтрації оберіть модель."}, {"uk": "Після фільтрації я оберу цю."},
             {"uk": "Тож натисніть."}, {"uk": "тож далі."}, {"uk": ""}]
    assert repeated_starts(units) == [1, 3]


def test_letter_names_stressed_at_line_start_too():
    from uadub.tts import stress_letter_names

    assert stress_letter_names("Ел-ем студіо.") == "Ел-е́м студіо."


def test_prepare_st_text_drops_a_trailing_comma():
    from uadub.tts import prepare_st_text

    assert prepare_st_text("натисніть «використати цю модель»,") == "натисніть використати цю модель."
    assert prepare_st_text("далі —") == "далі."


def test_st_speed_lets_a_short_line_use_its_time():
    from uadub.fit import st_speed

    # 7 syllables that the speaker took 2.7 s to say: at the pace the dub would fill 46 % of that time,
    # so the line stays at the slow edge of the band (pace − 10 %) instead of being hurried to the pace
    assert st_speed(1.4, 7, 2.9, pace=5.6, spoken_s=2.7) == 1.0  # natural 5.0 syl/s ≈ 5.04: kept
    assert abs(st_speed(1.4, 7, 2.9, pace=5.6) - 5.6 * 1.4 / 7) < 1e-6  # without the hint: to the pace
    assert abs(st_speed(1.08, 7, 2.9, pace=5.6, spoken_s=2.7) - 0.89) < 1e-6  # fast take: slowed as far as allowed
    assert abs(st_speed(2.5, 15, 3.0, pace=5.6, spoken_s=2.8) - 5.6 / 6.0) < 1e-6  # fills its time: just the pace rule


def test_expand_outcome():
    from uadub.translate import expand_outcome

    assert expand_outcome(old_syl=7, new_syl=15, max_syl=15) == "accept"
    assert expand_outcome(old_syl=29, new_syl=57, max_syl=42) == "shorten"  # 136 %: usable after a trim
    assert expand_outcome(old_syl=7, new_syl=22, max_syl=15) == "reject"  # 147 %: a trim will not get there
    assert expand_outcome(old_syl=7, new_syl=6, max_syl=15) == "reject"


def test_redo_translate_drops_stale_review(tmp_path, monkeypatch):
    """A rerun of translate with the same fingerprint must not let the old review.md overwrite it (B1)."""
    import json

    import pytest

    from uadub import cli
    from uadub.config import Options
    from uadub.review import REVIEW

    runs: list[str] = []

    def fake_stage(stage, opt):
        if stage == "translate":
            runs.append(stage)
            units = [{"id": 1, "start": 0.0, "end": 2.0, "slot_end": 2.0, "text": "Hi.",
                      "uk": f"Переклад {len(runs)}.", "max_syl": 10}]
            (opt.work / "units.json").write_text(json.dumps(units, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(cli, "_run_stage", fake_stage)
    opt = Options(input=str(tmp_path / "a.mp4"), output=str(tmp_path / "a.uk.mp4"),
                  workdir=str(tmp_path / "w"), voice="st")
    with pytest.raises(cli.UserStop):  # stdin is not a tty: the pause exports review.md and stops
        cli.run_pipeline(opt, review=True, summary=False)
    path = opt.work / REVIEW
    path.write_text(path.read_text(encoding="utf-8").replace("UK:  Переклад 1.", "UK:  Моя правка."),
                    encoding="utf-8")
    cli.run_pipeline(opt, summary=False)
    assert json.loads((opt.work / "units.json").read_text(encoding="utf-8"))[0]["uk"] == "Моя правка."

    cli.run_pipeline(opt, redo="translate", summary=False)
    assert runs == ["translate", "translate"]
    assert json.loads((opt.work / "units.json").read_text(encoding="utf-8"))[0]["uk"] == "Переклад 2."


def test_llm_passes_survive_wrong_shaped_lines():
    """Valid JSON of the wrong shape (B2): every pass keeps the current text instead of crashing."""
    import json as _json

    from uadub.translate import _expand, _shorten, _vary_starts, fix_anglicisms, spell_latin, translate_units

    shapes = ['{"lines": null}', '{"lines": [1, "x", null]}', '{"lines": {"id": 1, "uk": "Привіт."}}',
              '{"lines": [{"id": null, "uk": 5}, {"id": "1", "uk": null}]}']
    for reply in shapes:
        class FakeLLM:
            def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
                if system.startswith("You prepare a translation brief"):
                    return _json.dumps({"summary": "Привітання."})
                return reply

        units = [{"id": 1, "text": "Hello there.", "start": 0.0, "end": 2.0, "slot_end": 2.0}]
        translate_units(FakeLLM(), units, rate=6.0, gender="male", glossary_path=None, stress="off",
                        log=lambda *_: None)
        assert units[0]["uk"] == "Hello there."  # fallback to the source text

        units = [{"id": 1, "text": "Hello there.", "uk": "Привіт усім.", "max_syl": 4, "max_words": 2}]
        _shorten(FakeLLM(), units, units=units, context=None, attempt=1)
        assert _expand(FakeLLM(), units, units=units, context=None) == []
        _vary_starts(FakeLLM(), units, units=units, context=None)
        assert units[0]["uk"] == "Привіт усім."
        units = [{"id": 1, "text": "Use the API.", "uk": "Юзайте API.", "max_syl": 8}]
        fix_anglicisms(FakeLLM(), units, log=lambda *_: None)
        spell_latin(FakeLLM(), units, log=lambda *_: None)
        assert units[0]["uk"] == "Юзайте API." and "tts" not in units[0]


def test_ask_turns_backend_failures_into_retries_and_runtime_error():
    """A transport error from the backend (B3) is retried, then reported as RuntimeError."""
    import subprocess

    import pytest

    from uadub.translate import _ask

    class Flaky:
        calls = 0

        def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
            self.calls += 1
            if self.calls == 1:
                raise OSError("connection reset")
            return '{"lines": [{"id": 1, "uk": "Так."}]}'

    llm = Flaky()
    assert _ask(llm, "s", "u", max_tokens=10) == {"lines": [{"id": 1, "uk": "Так."}]}
    assert llm.calls == 2

    class Dead:
        calls = 0

        def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
            self.calls += 1
            raise subprocess.TimeoutExpired("claude", 900)

    dead = Dead()
    with pytest.raises(RuntimeError, match="900"):
        _ask(dead, "s", "u", max_tokens=10)
    assert dead.calls == 1  # a timeout is not retried: it would repeat and triple the wait


def test_brief_glossary_of_wrong_shape_is_ignored():
    """A brief whose glossary is not a list of dicts (B4) must not crash translate; dict entries survive."""
    import json as _json

    from uadub.translate import translate_units

    for glossary in ("none", ["LM Studio", {"src": "deploy", "uk": "деплой"}, None, 7]):
        seen = []

        class FakeLLM:
            def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
                seen.append(system)
                if system.startswith("You prepare a translation brief"):
                    return _json.dumps({"summary": "Про деплой.", "glossary": glossary})
                if system.startswith("You are an expert audiovisual translator"):
                    return _json.dumps({"lines": [{"id": 1, "uk": "Робимо деплой."}]})
                return _json.dumps({"lines": []})

        units = [{"id": 1, "text": "Let's deploy.", "start": 0.0, "end": 2.0, "slot_end": 2.0}]
        translate_units(FakeLLM(), units, rate=6.0, gender="male", glossary_path=None, stress="off",
                        domain="auto", log=lambda *_: None)
        assert units[0]["uk"] == "Робимо деплой."
        if isinstance(glossary, list):
            assert "деплой" in next(s for s in seen if s.startswith("You are an expert audiovisual translator"))


def test_hf_cached_accepts_any_snapshot_file(tmp_path):
    """The offline switch must see a cached repo whatever its files are called (StyleTTS2 has config.yml) (B5)."""
    from uadub.cli import _hf_cached

    snap = tmp_path / "models--patriotyk--styletts2_ukrainian_multispeaker" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.yml").write_text("x")
    assert _hf_cached("patriotyk/styletts2_ukrainian_multispeaker", cache=tmp_path)
    (tmp_path / "models--a--empty" / "snapshots").mkdir(parents=True)
    assert not _hf_cached("a/empty", cache=tmp_path)
    assert not _hf_cached("a/missing", cache=tmp_path)


def test_failed_review_agent_is_not_recorded(tmp_path, monkeypatch):
    """An agent that exits non-zero or is not installed did not review anything (B6)."""
    import json

    from uadub import cli
    from uadub.config import Options
    from uadub.review import run_agent

    opt = Options(input=str(tmp_path / "a.mp4"), output=str(tmp_path / "a.uk.mp4"),
                  workdir=str(tmp_path / "w"), voice="st")
    opt.work.mkdir()
    opt.save(opt.work / "options.json")
    assert run_agent("true", opt.work) is True
    assert run_agent("false", opt.work) is False
    assert run_agent("uadub-no-such-command-xyz", opt.work) is False

    def fake_stage(stage, o):
        if stage == "translate":
            (o.work / "units.json").write_text(json.dumps(
                [{"id": 1, "start": 0.0, "end": 2.0, "slot_end": 2.0, "text": "Hi.", "uk": "Привіт.", "max_syl": 10}],
                ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(cli, "_run_stage", fake_stage)
    cli.run_pipeline(opt, review_with="false", summary=False)
    assert "agent_review" not in json.loads((opt.work / "state.json").read_text())
    cli.run_pipeline(opt, review_with="true", redo="review", summary=False)
    assert json.loads((opt.work / "state.json").read_text())["agent_review"]["spec"] == "true"


def test_unify_pronunciations_keeps_declined_forms():
    """A declined form of the same spelling is the same name, not a variant to normalise (B7)."""
    from uadub.translate import unify_pronunciations

    units = [{"id": 1, "uk": "GitHub є.", "tts": "ґітхаб є."},
             {"id": 2, "uk": "На GitHub є.", "tts": "На ґітхабі є."},
             {"id": 3, "uk": "GitHub є.", "tts": "ґітхаб є."},
             {"id": 4, "uk": "На GitHub є.", "tts": "На гітхабі є."}]
    assert unify_pronunciations(units, {}) == 1
    assert [u["tts"] for u in units] == ["ґітхаб є.", "На ґітхабі є.", "ґітхаб є.", "На ґітхаб є."]
    units = [{"id": 1, "uk": "Пишу на Python.", "tts": "Пишу на пайтоні."},
             {"id": 2, "uk": "Python є.", "tts": "пітон є."}]
    assert unify_pronunciations(units, {"Python": "пайтон"}) == 1
    assert [u["tts"] for u in units] == ["Пишу на пайтоні.", "пайтон є."]


def test_digits_after_letters_are_spoken():
    """«M1», «H100», «x86»: a digit glued to a letter is still a number (B8)."""
    for text, words in (("M1 Pro", "один"), ("H100", "сто"), ("x86", "вісімдесят шість")):
        s = to_speech_text(text)
        assert words in s and not any(c.isdigit() for c in s), (text, s)
    assert to_speech_text("M1 Pro").startswith("ем один")


def test_clean_tts_keeps_apostrophe_and_rejects_russian_letters():
    """The modifier apostrophe is Ukrainian; ы э ъ ё are not (B9)."""
    from uadub.translate import _clean_tts

    assert _clean_tts("5 штук", "пʼять штук") == "пʼять штук"
    assert _clean_tts("5 штук", "п'ять штук") == "п'ять штук"
    for bad in ("это мы", "ёлка", "объём", "мы были"):
        assert _clean_tts("x", bad) == "", bad


def test_parse_review_joins_continuation_lines():
    """A UK:/TTS: value wrapped onto the next line is one value, not a silently cut one (B10)."""
    from uadub.review import parse_review

    text = ("## 0001  00:00.0–00:02.0 · слот 2.0 с · складів 5/10\nEN:  Hi there.\nUK:  Привіт,\nце довгий рядок.\n"
            "TTS: Привіт,\nце довгий рядок для озвучення.\nНАГОЛОСИ: Приві́т\n\n"
            "## 0002  00:03.0–00:04.0 · слот 1.0 с · складів 2/5\nEN:  Bye.\nUK:  Бувай.\nTTS: \n\n"
            "---\n\n**Немає в словнику (можливі англіцизми чи помилки, перевірте):** апка\n")
    items = parse_review(text)
    assert items[1] == {"uk": "Привіт, це довгий рядок.", "tts": "Привіт, це довгий рядок для озвучення."}
    assert items[2] == {"uk": "Бувай.", "tts": ""}


def test_cover_art_is_not_a_video_stream(tmp_path):
    """An mp3 with embedded cover art is audio-only: output .m4a, no one-frame "video" (B11)."""
    import subprocess

    import numpy as np

    from uadub import audio as A

    cover = tmp_path / "cover.png"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:size=64x64:d=1",
                    "-frames:v", "1", str(cover)], check=True)
    song = tmp_path / "song.mp3"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=44100:duration=3", "-i", str(cover), "-map", "0:a", "-map", "1:v",
                    "-c:a", "libmp3lame", "-c:v", "copy", "-disposition:v:0", "attached_pic", "-id3v2_version", "3",
                    str(song)], check=True)
    assert any(s.get("codec_type") == "video" for s in A.probe(song)["streams"])  # ffprobe does list the picture
    assert A.has_stream(song, "audio") and not A.has_stream(song, "video")
    dub = tmp_path / "dub.flac"
    A.write_flac(dub, np.zeros((44100 * 2, 2), np.float32), 44100)
    out = tmp_path / "song.uk.m4a"
    A.mux(song, dub, out, srt=None, keep_original=True)
    kinds = [s["codec_type"] for s in A.probe(out)["streams"]]
    assert kinds == ["audio", "audio"]


def test_mux_tags_the_original_track_with_its_language(tmp_path):
    """The kept original track carries the source language, not always English (B12)."""
    import numpy as np

    from uadub import audio as A

    dub = tmp_path / "dub.flac"
    A.write_flac(dub, np.zeros((44100 * 2, 2), np.float32), 44100)
    out = tmp_path / "v.uk.mkv"  # mkv keeps the title tag; mp4 stores only the language
    A.mux(_test_video(tmp_path / "v.mp4"), dub, out, srt=None, keep_original=True, lang="ko")
    audio = [s for s in A.probe(out)["streams"] if s["codec_type"] == "audio"]
    assert audio[0]["tags"]["language"] == "ukr"
    assert audio[1]["tags"]["language"] == "kor" and audio[1]["tags"]["title"] == "Korean (original)"
    from uadub.config import Options

    base = dict(input="a.mp4", output="a.uk.mp4", workdir=str(tmp_path), voice="st")
    assert "source_lang" not in Options(**base).fingerprint("mux")  # English caches stay valid
    assert Options(source_lang="ko", **base).fingerprint("mux")["source_lang"] == "ko"


def test_homograph_fallback_prefers_grammar_and_skips_both():
    """Unsettled homographs take the grammar-resolved variant; «both» leaves the word unmarked (B13)."""
    from uadub.translate import _fallback_marks

    ask = [{"id": "0:2", "_options": [0, 1], "_resolved": 1}, {"id": "0:5", "_options": [1, 2], "_resolved": 2},
           {"id": "3:1", "_options": [0, 2], "_resolved": None}, {"id": "3:4", "_options": [0, 1], "_resolved": 0}]
    marks = {0: {2: 0}}  # the votes agreed on the first word: that choice stands
    assert _fallback_marks(ask, marks, broad=True, undecided={"3:4"}) == {0: {2: 0, 5: 2}, 3: {1: 0}}
    assert _fallback_marks(ask, marks, broad=False, undecided={"3:4"}) == {0: {2: 0}}


def test_resolve_homographs_both_leaves_word_unmarked(monkeypatch):
    import json as _json

    from uadub import stress, translate

    class FakeFinder:
        def __init__(self, broad=False):
            pass

        def find(self, text):
            return [{"n": 1, "word": "руки", "options": [0, 1], "resolved": 0}] if "руки" in text else []

    monkeypatch.setattr(stress, "HomographFinder", FakeFinder)

    def llm(answer):
        class FakeLLM:
            def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
                ids = [i["id"] for i in _json.loads(user)["items"]]
                return _json.dumps({"items": [{"id": i, "answer": answer} for i in ids]})
        return FakeLLM()

    units = [{"id": 1, "uk": "немає руки"}]
    translate.resolve_homographs(llm("both"), units, broad=True, log=lambda *_: None)
    assert "́" not in units[0].get("tts", "")
    units = [{"id": 1, "uk": "немає руки"}]
    translate.resolve_homographs(llm("хм"), units, broad=True, log=lambda *_: None)  # no usable answer
    assert units[0]["tts"] == "немає ру́ки"  # the dictionary's grammar pick, not the first variant


def test_anglicism_pass_rejects_rewrites_that_lose_facts_or_balloon():
    """A de-anglicised rewrite must keep the facts and stay within reach of the budget (B14)."""
    import json as _json

    from uadub.translate import _dictionary_lookup, fix_anglicisms

    if _dictionary_lookup() is None:
        return  # dictionary not installed

    def llm(uk):
        class FakeLLM:
            def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
                ids = [l["id"] for l in _json.loads(user)["lines"]]
                return _json.dumps({"lines": [{"id": i, "uk": uk} for i in ids]})
        return FakeLLM()

    def unit():
        return [{"id": 1, "text": "Click «Save» in the app.", "uk": "Клікніть «Save» в апці.", "max_syl": 10}]

    units = unit()
    assert fix_anglicisms(llm("Натисніть у застосунку."), units, log=lambda *_: None) == 0  # label lost
    assert units[0]["uk"] == "Клікніть «Save» в апці."
    units = unit()
    long = "Натисніть кнопку «Save», яка розташована у верхньому правому куті вікна застосунку на панелі."
    assert fix_anglicisms(llm(long), units, log=lambda *_: None) == 0  # three times the budget
    assert units[0]["uk"] == "Клікніть «Save» в апці."
    units = unit()
    assert fix_anglicisms(llm("Натисніть «Save» у застосунку."), units, log=lambda *_: None) == 1
    assert units[0]["uk"] == "Натисніть «Save» у застосунку."


# ---- --only transcript|translation|audio (ADR-037) --------------------------------------------

def test_only_flag_parses_and_enters_fingerprint_only_for_transcript(tmp_path):
    import pytest

    from uadub.cli import build_parser, default_output
    from uadub.config import Options

    p = build_parser()
    assert p.parse_args(["x.mp4"]).only is None
    assert p.parse_args(["x.mp4", "--only", "audio"]).only == "audio"
    with pytest.raises(SystemExit):
        p.parse_args(["x.mp4", "--only", "video"])
    base = dict(input="a.mp4", output="a.uk.mp4", workdir=str(tmp_path), voice="st")
    assert "only" not in Options(**base).fingerprint("translate")
    assert Options(only="transcript", **base).fingerprint("translate")["only"] == "transcript"
    for mode in ("translation", "audio"):  # the same translation as a full run: the cache is shared
        assert "only" not in Options(only=mode, **base).fingerprint("translate")
    assert default_output(Path("/v/clip.mp4"), has_video=True, only=None) == Path("/v/clip.uk.mp4")
    assert default_output(Path("/v/clip.mp4"), has_video=True, only="audio") == Path("/v/clip.uk.m4a")
    assert default_output(Path("/v/pod.mp3"), has_video=False, only=None) == Path("/v/pod.uk.m4a")
    assert default_output(Path("/v/clip.mkv"), has_video=True, only="transcript") == Path("/v/clip.uk.mkv")


def test_proofread_units_fixes_text_and_keeps_raw_on_bad_replies():
    import json as _json

    from uadub.translate import proofread_units

    seen = []

    class FakeLLM:
        def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
            seen.append((system, user))
            ids = [l["id"] for l in _json.loads(user)["lines"]]
            lines = [{"id": 1, "text": "I want to download Qwen 3.6."}, {"id": 99, "text": "ghost"},
                     {"id": 3, "text": ""}, {"id": 4, "text": "a " * 40}]
            return _json.dumps({"lines": [l for l in lines if l["id"] in ids or l["id"] == 99]})

    units = [{"id": 1, "text": "i want to download quen 3.6", "start": 0.0, "end": 2.0},
             {"id": 2, "text": "so let's go back", "start": 2.0, "end": 3.0},
             {"id": 3, "text": "okay", "start": 3.0, "end": 3.5},
             {"id": 4, "text": "a short one", "start": 3.5, "end": 4.0}]
    brief = {"summary": "About LM Studio.", "asr_fixes": [{"heard": "quen", "meant": "Qwen"}],
             "glossary": [{"src": "LM Studio", "uk": "LM Studio"}]}
    assert proofread_units(FakeLLM(), units, src_name="English", brief=brief, log=lambda *_: None) == 1
    assert units[0]["text"] == "I want to download Qwen 3.6." and units[0]["text_raw"] == "i want to download quen 3.6"
    assert units[1]["text"] == "so let's go back" and "text_raw" not in units[1]  # not in the reply: raw stays
    assert units[2]["text"] == "okay"  # empty correction rejected
    assert units[3]["text"] == "a short one"  # a rewrite 10× the length is not a correction
    system, user = seen[0]
    assert "quen" in system and "Qwen" in system and "English" in system  # the brief's fixes guide the pass
    assert "max_syl" not in user

    class Broken:
        def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
            return '{"lines": null}'

    units = [{"id": 1, "text": "raw", "start": 0.0, "end": 1.0}]
    assert proofread_units(Broken(), units, src_name="English", brief={}, log=lambda *_: None) == 0
    assert units[0]["text"] == "raw"


def test_write_texts_per_mode(tmp_path):
    import json

    from uadub.config import Options
    from uadub.texts import write_texts

    work = tmp_path / "w"
    work.mkdir()
    Options(input=str(tmp_path / "clip.mp4"), output=str(tmp_path / "clip.uk.mp4"), workdir=str(work),
            voice="st").save(work / "options.json")
    units = [{"id": 1, "start": 0.0, "end": 2.0, "slot_end": 2.0, "text": "Hello there.", "max_syl": 10},
             {"id": 2, "start": 5.0, "end": 7.0, "slot_end": 7.0, "text": "Bye.", "max_syl": 10}]
    (work / "units.json").write_text(json.dumps(units, ensure_ascii=False), encoding="utf-8")
    (work / "en.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nHello there.\n", encoding="utf-8")
    assert write_texts(work, str(tmp_path / "clip.mp4"), str(tmp_path / "clip.uk.mp4"), "en") == []  # no translation yet
    files = write_texts(work, str(tmp_path / "clip.mp4"), str(tmp_path / "clip.uk.mp4"), "en", only="transcript")
    assert [p.name for _, p in files] == ["clip.en.txt", "clip.en.srt"]
    assert (tmp_path / "clip.en.txt").read_text(encoding="utf-8") == "[00:00] Hello there.\n\n[00:05] Bye.\n"
    assert (tmp_path / "clip.en.srt").read_text(encoding="utf-8").startswith("1\n")

    for u, uk in zip(units, ("Привіт.", "Бувай.")):
        u["uk"] = uk
    (work / "units.json").write_text(json.dumps(units, ensure_ascii=False), encoding="utf-8")
    (work / "uk.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nПривіт.\n", encoding="utf-8")
    files = write_texts(work, str(tmp_path / "clip.mp4"), str(tmp_path / "clip.uk.mp4"), "en", only="translation")
    names = [p.name for _, p in files]
    assert "clip.uk.srt" in names and "clip.uk.txt" in names and "clip.en-uk.txt" in names
    assert "clip.uk.stress.txt" not in names  # stress is for voicing, not for a text deliverable


def test_mux_audio_only_drops_the_video(tmp_path):
    import numpy as np

    from uadub import audio as A

    dub = tmp_path / "dub.flac"
    A.write_flac(dub, np.zeros((44100 * 2, 2), np.float32), 44100)
    out = tmp_path / "v.uk.m4a"
    A.mux(_test_video(tmp_path / "v.mp4"), dub, out, srt=None, keep_original=True, audio_only=True)
    assert [s["codec_type"] for s in A.probe(out)["streams"]] == ["audio", "audio"]


def _fake_translate_stage(ran: list[str], uk: bool):
    import json

    def fake_stage(stage, opt):
        ran.append(stage)
        if stage == "translate":
            units = [{"id": 1, "start": 0.0, "end": 2.0, "slot_end": 2.0, "text": "Hello there.", "max_syl": 10},
                     {"id": 2, "start": 5.0, "end": 7.0, "slot_end": 7.0, "text": "Bye.", "max_syl": 10}]
            if uk:
                for u, t in zip(units, ("Привіт.", "Бувай.")):
                    u["uk"] = t
                (opt.work / "uk.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nПривіт.\n", encoding="utf-8")
            (opt.work / "units.json").write_text(json.dumps(units, ensure_ascii=False), encoding="utf-8")
            (opt.work / "en.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nHello there.\n", encoding="utf-8")
    return fake_stage


def test_only_transcript_stops_after_translate_and_writes_texts(tmp_path, monkeypatch, capsys):
    from uadub import cli
    from uadub.config import Options

    ran: list[str] = []
    monkeypatch.setattr(cli, "_run_stage", _fake_translate_stage(ran, uk=False))
    opt = Options(input=str(tmp_path / "clip.mp4"), output=str(tmp_path / "clip.uk.mp4"),
                  workdir=str(tmp_path / "w"), voice="st", only="transcript")
    cli.run_pipeline(opt, stop_after="translate")
    assert ran == ["extract", "separate", "asr", "translate"]
    assert (tmp_path / "clip.en.txt").exists() and (tmp_path / "clip.en.srt").exists()
    out = capsys.readouterr().out
    assert "Транскрипція" in out and "Готово" in out and "Зупинено" not in out


def test_only_translation_pauses_for_review_then_writes_edited_texts(tmp_path, monkeypatch):
    import pytest

    from uadub import cli
    from uadub.config import Options
    from uadub.review import REVIEW

    ran: list[str] = []
    monkeypatch.setattr(cli, "_run_stage", _fake_translate_stage(ran, uk=True))
    opt = Options(input=str(tmp_path / "clip.mp4"), output=str(tmp_path / "clip.uk.mp4"),
                  workdir=str(tmp_path / "w"), voice="st", only="translation")
    with pytest.raises(cli.UserStop):  # stdin is not a tty: review.md is exported, the run pauses
        cli.run_pipeline(opt, stop_after="translate", review=True)
    assert ran == ["extract", "separate", "asr", "translate"] and (opt.work / REVIEW).exists()
    path = opt.work / REVIEW
    path.write_text(path.read_text(encoding="utf-8").replace("UK:  Бувай.", "UK:  До зустрічі."), encoding="utf-8")
    cli.run_pipeline(opt, stop_after="translate")
    assert ran == ["extract", "separate", "asr", "translate"]  # nothing redone, nothing voiced
    assert "До зустрічі." in (tmp_path / "clip.uk.srt").read_text(encoding="utf-8")
    assert "До зустрічі." in (tmp_path / "clip.uk.txt").read_text(encoding="utf-8")


def test_stage_translate_proofreads_in_transcript_mode(tmp_path, monkeypatch):
    import json as _json

    from uadub import llm as L
    from uadub import stages
    from uadub.config import Options

    class FakeLLM:
        def chat(self, system, user, *, max_tokens=4096, temperature=0.3):
            if system.startswith("You prepare a translation brief"):
                return _json.dumps({"summary": "About Qwen.", "asr_fixes": [{"heard": "quen", "meant": "Qwen"}]})
            assert system.startswith("You proofread"), system[:40]
            ids = [l["id"] for l in _json.loads(user)["lines"]]
            return _json.dumps({"lines": [{"id": i, "text": "I want Qwen 3.6."} for i in ids]})

        def close(self):
            pass

    monkeypatch.setattr(L, "make_llm", lambda spec: FakeLLM())
    work = tmp_path / "w"
    work.mkdir()
    (work / "meta.json").write_text(_json.dumps({"duration": 10.0}))
    (work / "transcript.json").write_text(_json.dumps([{"start": 0.0, "end": 2.0, "text": "i want quen 3.6"}]))
    opt = Options(input=str(tmp_path / "clip.mp4"), output=str(tmp_path / "clip.uk.mp4"), workdir=str(work),
                  voice="st", only="transcript")
    stages.stage_translate(opt)
    units = _json.loads((work / "units.json").read_text(encoding="utf-8"))
    assert units[0]["text"] == "I want Qwen 3.6." and units[0]["text_raw"] == "i want quen 3.6"
    assert "uk" not in units[0]
    assert (work / "en.srt").exists() and not (work / "uk.srt").exists()
    assert _json.loads((work / "brief.json").read_text(encoding="utf-8"))["proofread"] == 1


def test_stage_mux_audio_only(tmp_path):
    import numpy as np

    from uadub import audio as A
    from uadub import stages
    from uadub.config import Options

    work = tmp_path / "w"
    work.mkdir()
    A.write(work / "mix.wav", np.zeros((44100 * 2, 2), np.float32), 44100)
    (work / "uk.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nПривіт.\n", encoding="utf-8")
    out = tmp_path / "v.uk.m4a"
    opt = Options(input=str(_test_video(tmp_path / "v.mp4")), output=str(out), workdir=str(work), voice="st",
                  only="audio")
    stages.stage_mux(opt)
    kinds = [s["codec_type"] for s in A.probe(out)["streams"]]
    assert kinds == ["audio", "audio", "subtitle"] and (tmp_path / "v.uk.srt").exists()


def test_run_long_text_mode_assembles_texts_without_audio(tmp_path, monkeypatch):
    import json as _json

    from uadub import cli, parts
    from uadub.config import Options

    opt = Options(input=str(tmp_path / "long.mp4"), output=str(tmp_path / "long.uk.mp4"),
                  workdir=str(tmp_path / "long.uadub"), voice="st", only="transcript")
    plan = {"duration": 20.0, "sample_rate": 44100, "part_minutes": 0.2, "parts": [
        {"n": 1, "start": 0.0, "end": 10.0, "pause": 1.0, "fallback": False},
        {"n": 2, "start": 10.0, "end": 20.0, "pause": None, "fallback": False}]}
    stops = []

    def fake_run(po, *, redo=None, stop_after=None, review=False, review_with=None, text=False, prefix="",
                 summary=True):
        n = int(po.work.name)
        stops.append(stop_after)
        po.work.mkdir(parents=True, exist_ok=True)
        (po.work / "transcript.json").write_text(_json.dumps([{"start": 0, "end": 1, "text": f"part {n}"}]))
        (po.work / "meta.json").write_text(_json.dumps({"duration": 10.0}))
        if stop_after == "translate":
            (po.work / "units.json").write_text(_json.dumps(
                [{"id": 1, "start": 0.0, "end": 1.0, "slot_end": 1.0, "text": f"Part {n}.", "max_syl": 5}]))

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    monkeypatch.setattr(parts, "build_shared_brief", lambda master, works: (master / "long_brief.json").write_text("{}"))
    monkeypatch.setattr(parts, "speech_loudness", lambda w, sr: -20.0)
    monkeypatch.setattr(parts, "assemble", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no audio assembly")))
    parts.run_long(opt, plan, stop_after="translate")
    assert stops == ["asr", "asr", "translate", "translate"]
    units = _json.loads((opt.work / "units.json").read_text(encoding="utf-8"))
    assert [u["text"] for u in units] == ["Part 1.", "Part 2."] and units[1]["start"] == 10.0
    assert (tmp_path / "long.en.srt").exists() and (tmp_path / "long.en.txt").exists()
    assert not (tmp_path / "long.uk.mp4").exists()


def test_assemble_audio_only_passes_through(tmp_path, monkeypatch):
    from uadub import audio as A
    from uadub import parts

    seen = {}
    monkeypatch.setattr(A, "_run", lambda cmd: Path(cmd[-1]).write_bytes(b"flac"))
    monkeypatch.setattr(A, "mux", lambda *a, **k: seen.update(k))
    (tmp_path / "p1").mkdir()
    (tmp_path / "p1" / "units.json").write_text('[{"id": 1, "start": 0.0, "end": 1.0, "text": "Hi.", "uk": "Привіт."}]')
    (tmp_path / "p1" / "dub.flac").write_bytes(b"x")
    master = tmp_path / "m"
    out = tmp_path / "long.uk.m4a"
    parts.assemble(tmp_path / "long.mp4", [(tmp_path / "p1", 0.0)], out, master, src_lang="en", keep_original=True,
                   audio_only=True)
    assert seen["audio_only"] is True and seen["lang"] == "en"


def test_choose_asr_backend_by_platform_and_language(tmp_path):
    from uadub.asr import CT2_WHISPER, ONNX_PARAKEET, choose_asr_backend, default_asr_model
    from uadub.config import DEFAULT_ASR, WHISPER_ASR, Options

    mac = dict(platform="darwin", machine="arm64", has_mlx=True)
    assert choose_asr_backend("en", **mac) == "mlx" and choose_asr_backend("ko", **mac) == "mlx"
    assert choose_asr_backend("en", platform="darwin", machine="arm64", has_mlx=False) == "onnx"
    assert choose_asr_backend("en", platform="linux", machine="x86_64", has_mlx=False) == "onnx"
    assert choose_asr_backend("ko", platform="win32", machine="AMD64", has_mlx=False) == "ctranslate"
    assert choose_asr_backend("en", wanted="ctranslate", **mac) == "ctranslate"  # forced
    import pytest
    with pytest.raises(ValueError):
        choose_asr_backend("en", wanted="nemo", **mac)
    assert default_asr_model("mlx", "en") == DEFAULT_ASR and default_asr_model("mlx", "ko") == WHISPER_ASR
    assert default_asr_model("onnx", "en") == ONNX_PARAKEET and default_asr_model("ctranslate", "ja") == CT2_WHISPER

    base = dict(input="a.mp4", output="a.uk.mp4", workdir=str(tmp_path), voice="st")
    assert "asr_backend" not in Options(**base).fingerprint("asr")  # Mac caches stay valid
    fp = Options(asr_backend="onnx", asr_model=ONNX_PARAKEET, **base).fingerprint("asr")
    assert fp["asr_backend"] == "onnx" and fp != Options(**base).fingerprint("asr")  # Review Focus 5
    from uadub.cli import build_parser
    assert build_parser().parse_args(["x.mp4"]).asr_backend == "auto"
    assert build_parser().parse_args(["x.mp4", "--asr-backend", "onnx"]).asr_backend == "onnx"


def test_whisper_words_filters_hallucinations_and_silence():
    from uadub.asr import whisper_words

    segs = [{"text": "Thanks for watching", "no_speech_prob": 0.1, "avg_logprob": -0.3,
             "words": [{"word": " Thanks", "start": 0.0, "end": 0.4}]},
            {"text": "mumble", "no_speech_prob": 0.9, "avg_logprob": -1.5,
             "words": [{"word": " mumble", "start": 1.0, "end": 1.3}]},
            {"text": "오빠, 어디 가요?", "no_speech_prob": 0.0, "avg_logprob": -0.2,
             "words": [{"word": " 오빠,", "start": 2.0, "end": 2.4}, {"word": " 어디", "start": 2.5, "end": 2.8},
                       {"word": " 가요?", "start": 2.9, "end": 3.2}]}]
    words = whisper_words(segs)
    assert [w["w"] for w in words] == ["오빠,", "어디", "가요?"]  # the short English hallucination and the silent segment are dropped
    assert words[0]["start"] == 2.0 and words[-1]["end"] == 3.2


def test_transcribe_dispatches_by_backend(monkeypatch, tmp_path):
    from uadub import asr

    calls = []
    monkeypatch.setattr(asr, "_mlx_sentences", lambda wav, lang, model, total: calls.append(("mlx", model)) or [])
    monkeypatch.setattr(asr, "_onnx_sentences", lambda wav, lang, model, device: calls.append(("onnx", model)) or [])
    monkeypatch.setattr(asr, "_ct2_sentences", lambda wav, lang, model, device: calls.append(("ct2", model)) or [])
    wav = tmp_path / "a.wav"
    asr.transcribe(wav, lang="en", model="m1", backend="mlx", total=10.0)
    asr.transcribe(wav, lang="en", model="m2", backend="onnx", total=10.0)
    asr.transcribe(wav, lang="ko", model="m3", backend="ctranslate", total=10.0)
    assert calls == [("mlx", "m1"), ("onnx", "m2"), ("ct2", "m3")]
    import pytest
    with pytest.raises(ValueError):
        asr.transcribe(wav, lang="en", model="m", backend="nemo", total=1.0)


def test_tokens_to_sentences_from_onnx_asr():
    from uadub.asr import tokens_to_sentences

    tokens = ["Hel", "lo", " there", ".", " Bye", "!", "", " now"]
    stamps = [0.00, 0.10, 0.30, 0.50, 2.00, 2.20, 2.30, 2.40]
    sents = tokens_to_sentences(tokens, stamps)
    assert [s["text"] for s in sents] == ["Hello there.", "Bye!", "now"]  # first token without a space starts a word
    assert sents[0]["words"][0] == {"w": "Hello", "start": 0.0, "end": 0.3}  # a word ends where the next token starts
    assert sents[0]["start"] == 0.0 and sents[0]["end"] == 2.0  # the sentence ends at the next token's start
    assert sents[-1]["words"][-1]["end"] == 2.48  # last token: start + tail (Review Focus 4)
    assert tokens_to_sentences([], []) == []


def test_missing_backend_names_the_extra(monkeypatch, tmp_path):
    import importlib.util

    import pytest

    from uadub import asr

    real_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name.startswith("onnx_asr") else real_find(name, *a))
    with pytest.raises(asr.MissingBackend, match=r"uadub\[cpu\]"):  # Review Focus 3
        asr.transcribe(tmp_path / "a.wav", lang="en", model=asr.ONNX_PARAKEET, backend="onnx", total=1.0)


def test_ort_providers_follow_the_device():
    from uadub.device import ort_providers

    assert ort_providers("cuda") == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert ort_providers("mps") == ["CPUExecutionProvider"]  # CoreML runs out of memory on Parakeet v3
    assert ort_providers("cpu") == ["CPUExecutionProvider"]


def test_device_choice_prefers_cuda_then_mps_then_cpu():
    from uadub.device import choose

    assert choose(None, cuda=True, mps=False) == "cuda"
    assert choose(None, cuda=False, mps=True) == "mps"
    assert choose(None, cuda=False, mps=False) == "cpu"
    assert choose("cpu", cuda=True, mps=True) == "cpu"  # --device wins
    assert choose(None, cuda=True, mps=False, env="cpu") == "cpu"  # UADUB_DEVICE wins over detection
    import pytest
    with pytest.raises(ValueError):
        choose("tpu", cuda=False, mps=False)


def test_onnx_model_dir_is_reused_offline_and_download_errors_name_prefetch(monkeypatch, tmp_path):
    import huggingface_hub
    import pytest

    from uadub import asr

    def no_hub(*a, **k):
        raise AssertionError("the Hub must not be touched")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", no_hub)
    folder = tmp_path / asr.ONNX_PARAKEET
    folder.mkdir()
    for f in asr.ONNX_FILES:
        (folder / f).write_bytes(b"x")
    assert asr._onnx_model_dir(asr.ONNX_PARAKEET, tmp_path) == str(folder)

    (folder / "vocab.txt").unlink()  # something missing → download, whose failure is explained
    with pytest.raises(RuntimeError, match="--prefetch"):
        asr._onnx_model_dir(asr.ONNX_PARAKEET, tmp_path)


def test_ct2_segments_become_whisper_dicts():
    from types import SimpleNamespace as NS

    from uadub.asr import ct2_segments_to_dicts, whisper_words

    segs = [NS(text=" Hello there.", no_speech_prob=0.05, avg_logprob=-0.2,
               words=[NS(word=" Hello", start=0.0, end=0.4), NS(word=" there.", start=0.5, end=0.9)]),
            NS(text=" ...", no_speech_prob=0.95, avg_logprob=-2.0, words=None)]
    dicts = ct2_segments_to_dicts(iter(segs))
    assert dicts[0]["words"] == [{"word": " Hello", "start": 0.0, "end": 0.4}, {"word": " there.", "start": 0.5, "end": 0.9}]
    assert dicts[1]["words"] == []
    assert [w["w"] for w in whisper_words(dicts)] == ["Hello", "there."]


def test_pick_env_and_explicit_prefer(monkeypatch):
    from uadub.device import pick

    monkeypatch.setenv("UADUB_DEVICE", "cpu")
    assert pick(None) == "cpu"
    assert pick("mps") == "mps"  # an explicit choice beats the environment


def test_st2_engine_resolves_device_through_pick_once(monkeypatch):
    import sys
    import types

    import uadub.device
    from uadub import tts

    seen, used = [], {}

    class FakeStyleTTS2:
        def __init__(self, hf_path, device):
            used["device"] = device

        def eval(self):
            pass

    fake_models = types.ModuleType("styletts2_inference.models")
    fake_models.StyleTTS2 = FakeStyleTTS2
    fake_pkg = types.ModuleType("styletts2_inference")
    fake_pkg.models = fake_models
    fake_stress = types.ModuleType("ukrainian_word_stress")
    fake_stress.Stressifier = lambda **kw: None
    fake_stress.StressSymbol = types.SimpleNamespace(CombiningAcuteAccent=0)
    monkeypatch.setitem(sys.modules, "styletts2_inference", fake_pkg)
    monkeypatch.setitem(sys.modules, "styletts2_inference.models", fake_models)
    monkeypatch.setitem(sys.modules, "ukrainian_word_stress", fake_stress)
    monkeypatch.setattr(uadub.device, "pick", lambda prefer=None: (seen.append(prefer), "cpu")[1])

    tts.St2Engine(device="mps")
    assert seen == ["mps"] and used["device"] == "cpu"


def test_ukrtts_engine_keeps_cpu_on_apple_silicon(monkeypatch, tmp_path):
    import sys
    import types

    import uadub.device
    from uadub import tts

    got = {}

    class FakeTTS:
        def __init__(self, cache_folder, device):
            got["device"] = device

    fake_tts = types.ModuleType("ukrainian_tts.tts")
    fake_tts.TTS = FakeTTS
    fake_pkg = types.ModuleType("ukrainian_tts")
    fake_pkg.tts = fake_tts
    monkeypatch.setitem(sys.modules, "ukrainian_tts", fake_pkg)
    monkeypatch.setitem(sys.modules, "ukrainian_tts.tts", fake_tts)
    monkeypatch.setattr(tts, "CACHE_DIR", tmp_path)

    for picked, expected in (("mps", "cpu"), ("cuda", "cuda"), ("cpu", "cpu")):
        monkeypatch.setattr(uadub.device, "pick", lambda prefer=None, p=picked: p)
        tts.UkrTTSEngine("dmytro")
        assert got["device"] == expected


def test_default_llm_and_ollama_model_by_vram():
    from uadub.config import DEFAULT_LLM, OLLAMA_LARGE, OLLAMA_SMALL, default_llm, parse_vram, pick_ollama_model

    assert parse_vram("8188\n") == 8.0  # MiB → GB (rounded to 0.1)
    assert parse_vram("12288\n24564\n") == 24.0  # two cards: the largest (Review Focus 1)
    assert parse_vram("") is None and parse_vram("NVIDIA-SMI has failed") is None
    assert pick_ollama_model(None) == OLLAMA_SMALL and pick_ollama_model(8.0) == OLLAMA_SMALL
    assert pick_ollama_model(16.0) == OLLAMA_SMALL and pick_ollama_model(18.0) == OLLAMA_LARGE
    assert default_llm(platform="darwin", machine="arm64", vram_gb=None) == DEFAULT_LLM
    assert default_llm(platform="linux", machine="x86_64", vram_gb=24.0) == f"ollama:{OLLAMA_LARGE}"
    assert default_llm(platform="win32", machine="AMD64", vram_gb=None) == f"ollama:{OLLAMA_SMALL}"


def test_ollama_errors_name_the_fix(monkeypatch):
    import urllib.error
    import urllib.request

    import pytest

    from uadub.llm import OllamaLLM

    def refused(*a, **k):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", refused)
    with pytest.raises(RuntimeError, match="ollama serve"):
        OllamaLLM("gemma3:12b").chat("s", "u")

    def not_found(*a, **k):
        raise urllib.error.HTTPError("http://127.0.0.1:11434/api/chat", 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", not_found)
    with pytest.raises(RuntimeError, match="ollama pull gemma3:12b"):  # Review Focus 2
        OllamaLLM("gemma3:12b").chat("s", "u")


def test_clipboard_and_editor_commands_per_platform():
    from uadub.term import clipboard_command, editor_command

    have = {"pbcopy", "clip", "wl-copy", "xclip", "notepad", "open"}
    which = lambda name: name if name in have else None  # noqa: E731
    assert clipboard_command("darwin", which) == ["pbcopy"]
    assert clipboard_command("win32", which) == ["clip"]
    assert clipboard_command("linux", which) == ["wl-copy"]
    assert clipboard_command("linux", lambda n: n if n == "xclip" else None) == ["xclip", "-selection", "clipboard"]
    assert clipboard_command("linux", lambda n: None) is None
    p = "C:\\Відео\\my clip.uadub\\review.md"
    assert editor_command(p, platform="win32", env={}, which=which) == ["notepad", p]
    assert editor_command(p, platform="darwin", env={}, which=which) == ["open", "-t", p]
    assert editor_command(p, platform="linux", env={"EDITOR": "code --wait"}, which=which) == ["code", "--wait", p]
    assert editor_command(p, platform="linux", env={}, which=lambda n: None) is None
    quoted = '"C:\\Program Files\\Editor\\ed.exe" --wait'
    assert editor_command(p, platform="win32", env={"EDITOR": quoted}, which=which) == [
        "C:\\Program Files\\Editor\\ed.exe",
        "--wait",
        p,
    ]


def test_doctor_report_names_problems_and_fixes():
    from uadub.doctor import render

    good = {"platform": "linux", "machine": "x86_64", "python": "3.12.4", "uadub": "0.1.0", "torch": "2.8.0+cu128",
            "torch_cuda": True, "onnxruntime": "1.22.0", "ort_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "ctranslate2": "4.6.0", "mlx": False, "driver": "570.86", "vram_gb": 24.0, "asr_backend": "onnx",
            "llm": "ollama:gemma3:27b", "ollama_up": True, "ollama_models": ["gemma3:27b"], "ffmpeg": "/usr/bin/ffmpeg",
            "cache_dir": "/home/u/.cache/uadub", "cache_gb": 9.3}
    text, ok = render(good)
    assert ok and "CUDA: так" in text and "gemma3:27b" in text and "ffmpeg" in text
    bad = dict(good, torch_cuda=False, ollama_up=False, ollama_models=[], ffmpeg=None)
    text, ok = render(bad)
    assert not ok
    assert "ollama serve" in text and "ffmpeg" in text and "CUDA: ні" in text
    missing_model = dict(good, ollama_models=["llama3:8b"])
    text, ok = render(missing_model)
    assert not ok and "ollama pull gemma3:27b" in text
    nomlx = {"platform": "darwin", "machine": "arm64", "mlx": False, "torch": None, "torch_cuda": False,
             "asr_backend": "onnx", "llm": "ollama:gemma3:12b", "ffmpeg": "/opt/homebrew/bin/ffmpeg"}
    text, ok = render(nomlx)
    assert not ok and "[mac,cpu,dev]" in text and "драйвер" not in text.split("Що виправити")[1]
    nogpu = dict(good, torch_cuda=False, driver=None, vram_gb=None)
    text, ok = render(nogpu)
    assert ok and "CUDA: ні" in text
    mac = {"platform": "darwin", "machine": "arm64", "mlx": True, "asr_backend": "mlx",
           "llm": "mlx-community/gemma-4-26b-a4b-it-4bit", "ffmpeg": "/opt/homebrew/bin/ffmpeg"}
    text, ok = render(mac)
    assert ok and "MLX" in text


def test_prefetch_plan_per_backend(tmp_path):
    from uadub.asr import CT2_WHISPER, ONNX_PARAKEET
    from uadub.cli import prefetch_plan
    from uadub.config import DEFAULT_ASR, DEFAULT_LLM, OMNI_MODEL, ST_MODEL, WHISPER_ASR, Options

    base = dict(input="", output="", workdir="", voice="st")
    mac = prefetch_plan(Options(asr_backend="mlx", asr_model=DEFAULT_ASR, llm=DEFAULT_LLM, **base), all_engines=True)
    assert DEFAULT_ASR in mac["hf_repos"] and WHISPER_ASR in mac["hf_repos"] and DEFAULT_LLM in mac["hf_repos"]
    assert ST_MODEL in mac["hf_repos"] and OMNI_MODEL in mac["hf_repos"] and mac["ollama_models"] == []
    pc = prefetch_plan(Options(asr_backend="onnx", asr_model=ONNX_PARAKEET, llm="ollama:gemma3:12b", **base), all_engines=False)
    assert pc["onnx_models"] == [ONNX_PARAKEET] and pc["ct2_models"] == [] and pc["ollama_models"] == ["gemma3:12b"]
    assert not any("mlx-community" in r for r in pc["hf_repos"]) and ST_MODEL in pc["hf_repos"]
    pc_all = prefetch_plan(Options(asr_backend="onnx", asr_model=ONNX_PARAKEET, llm="ollama:gemma3:12b", **base), all_engines=True)
    assert pc_all["ct2_models"] == [CT2_WHISPER]


def test_install_scripts_exist_and_parse():
    import shutil
    import subprocess

    root = Path(__file__).resolve().parents[1]
    sh, ps1 = root / "install.sh", root / "install.ps1"
    assert sh.exists() and ps1.exists()
    assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0  # syntax only
    assert ps1.read_bytes().startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Windows PowerShell 5.1
    assert "trap" in sh.read_text(encoding="utf-8") and "git" in sh.read_text(encoding="utf-8")
    sh_text = sh.read_text(encoding="utf-8")
    assert "--overrides" in sh_text and "--torch-backend" in sh_text
    assert "--prefetch --voice st" in sh_text
    text = ps1.read_text(encoding="utf-8-sig")
    assert "uv tool install" in text and "ollama" in text.lower() and "--doctor" in text
    assert "LASTEXITCODE" in text and "Git.Git" in text
    assert "--overrides" in text and "--torch-backend" in text
    assert "--prefetch --voice st" in text
    assert "$env:Path + " in text  # Refresh-Path keeps the session PATH
    if shutil.which("pwsh"):
        assert subprocess.run(["pwsh", "-NoProfile", "-Command", f"[void][scriptblock]::Create((Get-Content -Raw '{ps1}'))"]).returncode == 0


def test_ollama_probe_reports_server_and_model(monkeypatch):
    import io
    import json
    import urllib.error
    import urllib.request

    import pytest

    from uadub.llm import OllamaLLM

    def refused(*a, **k):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", refused)
    with pytest.raises(RuntimeError, match="ollama serve"):
        OllamaLLM("gemma3:12b").probe()

    def listing(names):
        class R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return lambda *a, **k: R(json.dumps({"models": [{"name": n} for n in names]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", listing(["llama3:8b"]))
    with pytest.raises(RuntimeError, match="ollama pull gemma3:12b"):
        OllamaLLM("gemma3:12b").probe()
    monkeypatch.setattr(urllib.request, "urlopen", listing(["gemma3:12b"]))
    OllamaLLM("gemma3:12b").probe()
    monkeypatch.setattr(urllib.request, "urlopen", listing(["gemma3:latest"]))
    OllamaLLM("gemma3").probe()


def test_offline_switch_recognises_onnx_and_ct2_caches(tmp_path):
    from uadub.asr import CT2_REPOS, ONNX_FILES, is_cached

    never = lambda repo: False  # noqa: E731
    d = tmp_path / "onnx" / "m"
    d.mkdir(parents=True)
    for f in ONNX_FILES:
        (d / f).write_text("x")
    assert is_cached("onnx", "m", hf_cached=never, cache=tmp_path)
    (d / ONNX_FILES[-1]).unlink()
    assert not is_cached("onnx", "m", hf_cached=never, cache=tmp_path)
    seen = []
    assert is_cached("ctranslate", "large-v3-turbo", hf_cached=lambda r: seen.append(r) or True)
    assert seen == [CT2_REPOS["large-v3-turbo"]] == ["Systran/faster-whisper-large-v3-turbo"]
    seen.clear()
    assert is_cached("mlx", "org/model", hf_cached=lambda r: seen.append(r) or True)
    assert seen == ["org/model"]


def test_agent_command_line_per_platform(tmp_path):
    from uadub.term import agent_command_line

    d = tmp_path / "my dir"
    mac = agent_command_line(d, "say 'hi'", platform="darwin")
    assert mac.startswith("cd '") and " && claude '" in mac
    win = agent_command_line(d, 'say "hi" $x', platform="win32", agent="opencode run")
    assert "&&" not in win and win.startswith("cd '") and f"; opencode run " in win
    assert '"say ""hi"" `$x"' in win


# ---------------------------------------------------------------------------
# Web editor (docs/superpowers/specs/2026-12-23-web-editor-design.md)
_REVIEW_MD = (
    "# header\n\n"
    "## 0001  00:00.0–00:02.0 · слот 2.5 с · складів 2/10\nEN:  The castle.\nUK:  Замок.\nTTS: \nНАГОЛОСИ: З+амок.\n\n"
    "## 0002  00:03.0–00:05.0 · слот 2.5 с · складів 3/10\nEN:  Five apples.\nUK:  5 яблук\n   і груша.\n"
    "TTS: П'ять яблук\n  і груша.\n\n"
    "---\n\n**Немає в словнику:** слово\n"
)


def test_set_line_replaces_one_block_and_keeps_the_rest():
    import pytest

    from uadub.review import parse_review, set_line

    out = set_line(_REVIEW_MD, 2, "Шість яблук.", "")
    assert parse_review(out) == {1: {"uk": "Замок.", "tts": ""}, 2: {"uk": "Шість яблук.", "tts": ""}}
    head = _REVIEW_MD[: _REVIEW_MD.index("## 0002")]
    assert out.startswith(head) and out.endswith("---\n\n**Немає в словнику:** слово\n")
    assert "груша" not in out  # the wrapped continuation lines went with their values
    out = set_line(_REVIEW_MD, 1, "Замок.", "Зам+ок.", header="## 0001  новий", stress="Зам+ок.")
    assert "## 0001  новий\nEN:  The castle.\nUK:  Замок.\nTTS: Зам+ок.\n" in out
    assert "НАГОЛОСИ: Зам+ок.\n\n## 0002" in out and out.endswith(_REVIEW_MD[_REVIEW_MD.index("## 0002"):])
    # a TTS: line deleted by hand comes back under UK:; a missing НАГОЛОСИ: line is added when asked for
    cut = _REVIEW_MD.replace("TTS: \nНАГОЛОСИ: З+амок.\n", "")
    assert "UK:  Замок.\nTTS: Зам+ок.\n\n## 0002" in set_line(cut, 1, "Замок.", "Зам+ок.")
    assert "UK:  Замок.\nTTS: \nНАГОЛОСИ: З+амок.\n\n## 0002" in set_line(cut, 1, "Замок.", "", stress="З+амок.")
    with pytest.raises(KeyError):
        set_line(_REVIEW_MD, 7, "x", "")


def test_carry_marks_keeps_stress_of_words_that_stay():
    from uadub.review import carry_marks

    assert carry_marks("Замок відчинено.", "Зам+ок відчинено.", "Замок зачинено.") == "Зам+ок зачинено."
    assert carry_marks("Замок відчинено.", "Зам+ок відчинено.", "Двері зачинено.") == ""
    assert carry_marks("Замок.", "Замо́к.", "Той замок") == "Той зам+ок"  # an acute works; the new word keeps its case
    assert carry_marks("Замок і замок.", "З+амок і зам+ок.", "Замок, а не замок.") == "З+амок, а не зам+ок."
    assert carry_marks("5 яблук.", "П'ять яблук.", "6 яблук.") is None  # TTS was a respelling: not ours to rewrite
    assert carry_marks("Замок.", "", "Двері.") == ""


def test_stress_variants_and_dictionary_entries(tmp_path, monkeypatch):
    import pytest

    from uadub import stress

    monkeypatch.setattr(stress, "DEFAULT_DICT", tmp_path / "global.txt")
    work = tmp_path / "w"
    work.mkdir()
    readings = {b"x": [(["upos=NOUN", "Case=Nom"], [2]), (["upos=NOUN", "Case=Gen"], [4]), (["upos=NOUN", "Case=Acc"], [2])],
                b"y": [([], [2])], b"z": [(["upos=NOUN"], [2, 6])]}
    fake = ({"замок": [b"x"], "Замок": [b"y"], "помилка": [b"z"]}, readings.__getitem__)
    info = stress.variants(" зам+ок ", work, dictionary=fake)
    assert info["word"] == "замок" and info["own"] is None and info["installed"]
    assert [(v["marked"], v["notes"]) for v in info["forms"][0]["variants"]] == [
        ("з+амок", ["іменник наз.", "іменник знах."]), ("зам+ок", ["іменник род."])]
    assert not info["forms"][0]["both_ok"] and not info["forms"][0]["proper"]
    proper = stress.variants("Замок", work, dictionary=fake)["forms"]
    assert [f["proper"] for f in proper] == [False, True] and proper[1]["variants"][0]["notes"] == ["усі форми"]
    assert stress.variants("помилка", work, dictionary=fake)["forms"][0]["both_ok"]
    assert stress.variants("слово", work, dictionary=fake)["forms"] == []

    path = work / "stress.txt"
    path.write_text("# наголоси\nкілом+етр  # довжина\nзамок = замо́к\nв+ипадок зам+ок\n", encoding="utf-8")
    assert stress.set_entry(path, "З+амок") == "з+амок"
    assert path.read_text(encoding="utf-8") == "# наголоси\nкілом+етр  # довжина\nв+ипадок\nз+амок\n"
    assert stress.variants("замок", work, dictionary=fake)["own"] == "з+амок"
    assert stress.set_entry(tmp_path / "new" / "stress.txt", "кіломе́тр") == "кілом+етр"
    for bad in ("замок", "два сл+ова", "word", "зам+к"):
        with pytest.raises(ValueError):
            stress.set_entry(path, bad)


def _web_folder(tmp_path, monkeypatch, *, voice="st"):
    """A finished work folder without audio: three lines, a current review.md, a recorded tts stage."""
    import json

    from uadub import stress
    from uadub.config import STAGES, Options
    from uadub.review import export_review, review_hash

    monkeypatch.setattr(stress, "DEFAULT_DICT", tmp_path / "global-stress.txt")
    w = tmp_path / "talk.uadub"
    w.mkdir()
    opt = Options(input=str(tmp_path / "talk.mp4"), output=str(tmp_path / "talk.uk.mp4"), workdir=str(w), voice=voice,
                  llm="x")
    opt.save(w / "options.json")
    units = [
        {"id": 1, "start": 0.5, "end": 2.5, "slot_end": 3.0, "text": "The lock is old.", "uk": "Замок старий.",
         "tts": "Замо\u0301к старий.", "max_syl": 10, "gender": "male", "tts_len": 1.0, "dub_start": 0.5,
         "dub_end": 1.5, "speed": 1.0},
        {"id": 2, "start": 3.0, "end": 5.0, "slot_end": 5.5, "text": "It weighs 12 kg.", "uk": "Він важить 12 кг.",
         "tts": "Він важить дванадцять кілограмів.", "max_syl": 10},
        {"id": 3, "start": 6.0, "end": 7.0, "slot_end": 7.2, "text": "Go.", "uk": "Ходімо просто зараз усі разом.",
         "max_syl": 5, "tts_len": 2.0, "dub_start": 6.0, "dub_end": 8.0, "speed": 1.25},
    ]
    (w / "units.json").write_text(json.dumps(units, ensure_ascii=False), encoding="utf-8")
    (w / "meta.json").write_text(json.dumps({"duration": 9.0}), encoding="utf-8")
    state = {s: opt.fingerprint(s) for s in STAGES}
    (w / "state.json").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr("uadub.review._stress_preview", lambda *a, **k: None)  # no dictionary in the tests
    export_review(w)
    state["review_export"] = state["translate"]
    state["tts"] = opt.fingerprint("tts") | {"review": review_hash(w)}
    (w / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return w, opt


def test_web_line_records_and_saving(tmp_path, monkeypatch):
    import json

    import pytest

    from uadub.review import import_review, parse_review
    from uadub.web.project import Conflict, line_records, pending, project_info, save_line

    w, opt = _web_folder(tmp_path, monkeypatch)
    one, two, three = line_records(w)
    assert (one["uk"], one["tts"], one["edited"], one["src"]) == ("Замок старий.", "Зам+ок старий.", False, "The lock is old.")
    assert one["clip"] == {"len": 1.0, "dub_start": 0.5, "dub_end": 1.5, "speed": 1.0, "over_slot": False, "file": False}
    assert two["clip"] is None and (two["syl"], two["max_syl"], two["over_budget"]) == (10, 10, False)
    assert three["over_budget"] and three["clip"]["over_slot"] and three["tts"] == ""
    assert not pending(w, opt) and project_info(w)["parts"] == [
        {"n": 1, "start": 0.0, "end": 9.0, "lines": 3, "translated": True, "pending": False}]

    # the translation changes under a spoken text that was the translation with a stress mark: the mark is carried
    rec, note = save_line(w, 1, "Замок  дуже старий. ", "Зам+ок старий.", {"uk": "Замок старий.", "tts": "Зам+ок старий."})
    assert (rec["uk"], rec["tts"], rec["edited"], note) == ("Замок дуже старий.", "Зам+ок дуже старий.", True, None)
    assert pending(w, opt) and rec["voiced"] == {"uk": "Замок старий.", "tts": "Зам+ок старий."}
    # … under a respelling: it stays, with a note; a spoken text equal to the translation is stored as empty
    rec, note = save_line(w, 2, "Він важить 15 кг.", "Він важить дванадцять кілограмів.")
    assert (rec["tts"], note) == ("Він важить дванадцять кілограмів.", "tts_mismatch")
    rec, note = save_line(w, 3, "Ходімо.", "Ходімо.")
    assert (rec["tts"], rec["syl"], rec["over_budget"], note) == ("", 3, False, None)
    text = (w / "review.md").read_text(encoding="utf-8")
    assert "· складів 3/5\n" in text and "⚠ задовго" not in text.split("## 0003")[1]
    assert parse_review(text)[2] == {"uk": "Він важить 15 кг.", "tts": "Він важить дванадцять кілограмів."}
    # the base no longer matches the file (a hand edit, an agent): nothing is written
    with pytest.raises(Conflict) as c:
        save_line(w, 3, "Ходімо вже.", "", {"uk": "Ходімо просто зараз усі разом.", "tts": ""})
    assert c.value.record["uk"] == "Ходімо." and "Ходімо вже." not in (w / "review.md").read_text(encoding="utf-8")
    with pytest.raises(KeyError):
        save_line(w, 9, "x", "")
    with pytest.raises(ValueError):
        save_line(w, 1, "x" * 3000, "")
    # the pipeline's own import reads exactly what the editor shows, the kept respelling included
    assert import_review(w) == 3
    units = {u["id"]: u for u in json.loads((w / "units.json").read_text(encoding="utf-8"))}
    assert units[2]["uk"] == "Він важить 15 кг." and units[2]["tts"] == "Він важить дванадцять кілограмів."
    assert units[1]["tts"] == "Зам+ок дуже старий." and "tts" not in units[3]
    assert not any(r["edited"] for r in line_records(w))
    # a newer translation makes review.md stale: the editor refuses to write into it
    state = json.loads((w / "state.json").read_text(encoding="utf-8"))
    state["translate"]["version"] = -1
    (w / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(LookupError):
        save_line(w, 1, "x", "")


def test_web_export_keeps_a_finished_dub_current(tmp_path, monkeypatch):
    import json

    from uadub.review import review_hash
    from uadub.web.project import ensure_review, line_records, load_parts, pending, review_valid

    w, opt = _web_folder(tmp_path, monkeypatch)
    for name in ("review.md", ".review-export.json", "stress.txt", "AGENTS.md"):  # a run that never paused for review
        (w / name).unlink()
    state = json.loads((w / "state.json").read_text(encoding="utf-8"))
    del state["review_export"]
    state["tts"] = opt.fingerprint("tts") | {"review": review_hash(w)}
    (w / "state.json").write_text(json.dumps(state), encoding="utf-8")
    assert not review_valid(w) and not pending(w, opt) and line_records(w)[0]["tts"] == "Зам+ок старий."
    assert ensure_review(w, opt) and review_valid(w) and (w / "stress.txt").exists()
    assert not pending(w, opt)  # opening the editor must not make the next run re-voice everything
    assert not ensure_review(w, opt)
    (w / "stress.txt").write_text("зам+ок\n", encoding="utf-8")
    assert pending(w, opt)  # … but a real change does

    master = tmp_path / "long.uadub"
    master.mkdir()
    (master / "plan.json").write_text(json.dumps({"parts": [{"n": 1, "start": 0, "end": 300.5}, {"n": 2, "start": 300.5, "end": 580}]}))
    parts = load_parts(master)
    assert [(p.n, p.start, p.end, p.work.name) for p in parts] == [(1, 0.0, 300.5, "01"), (2, 300.5, 580.0, "02")]
    assert load_parts(w)[0].work == w and load_parts(w)[0].end == 9.0


def test_web_media_choices(tmp_path):
    from uadub.web.media import browser_playable, clip_file, dub_file, proxy_command, proxy_path

    def info(fmt, video=None, audio="aac", pix="yuv420p"):
        streams = ([{"codec_type": "video", "codec_name": video, "pix_fmt": pix}] if video else []) + (
            [{"codec_type": "audio", "codec_name": audio}] if audio else [])
        return {"format": {"format_name": fmt}, "streams": streams}

    mp4 = "mov,mp4,m4a,3gp,3g2,mj2"
    assert browser_playable(info(mp4, "h264"), ".mp4") and browser_playable(info(mp4, "h264", None), ".mov")
    assert not browser_playable(info(mp4, "hevc"), ".mp4")
    assert not browser_playable(info(mp4, "h264", pix="yuv420p10le"), ".mp4")
    assert not browser_playable(info(mp4, "h264", "ac3"), ".mp4")
    assert not browser_playable(info("matroska,webm", "h264"), ".mkv")
    assert browser_playable(info("matroska,webm", "vp9", "opus"), ".webm")
    assert browser_playable(info("mp3", None, "mp3"), ".mp3") and browser_playable(info("wav", None, "pcm_s16le"), ".wav")
    assert browser_playable(info(mp4, None, "aac"), ".m4a") and not browser_playable(info(mp4, None, "alac"), ".m4a")
    assert not browser_playable(info("avi", "mpeg4", "mp3"), ".avi")
    cmd = proxy_command(tmp_path / "in.mkv", tmp_path / "out.mp4", video=True, encoder=("-c:v", "libx264"))
    assert cmd[:6] == ["ffmpeg", "-nostdin", "-hide_banner", "-y", "-i", str(tmp_path / "in.mkv")]
    assert "0:a:0?" in cmd and "-force_key_frames" in cmd and cmd[-1] == str(tmp_path / "out.mp4")
    assert "-vn" in proxy_command(tmp_path / "in.wma", tmp_path / "out.m4a", video=False)
    assert proxy_path(tmp_path, video=True).name == "proxy.mp4" and proxy_path(tmp_path, video=False).name == "proxy.m4a"
    assert dub_file(tmp_path) is None and clip_file(tmp_path, 3) is None
    (tmp_path / "dub.flac").write_bytes(b"x")
    assert dub_file(tmp_path).name == "dub.flac"
    (tmp_path / "mix.wav").write_bytes(b"x")
    (tmp_path / "tts").mkdir()
    (tmp_path / "tts" / "0003.wav").write_bytes(b"x")
    assert dub_file(tmp_path).name == "mix.wav" and clip_file(tmp_path, 3).name == "0003.wav"


def test_web_job_log_and_process_group():
    from uadub.web.jobs import LogBuffer, job_env, kill_command, popen_group

    log = LogBuffer(keep=3)
    log.feed("[1/7] Крок…\n\r 10%|#".encode())
    assert log.since(0) == (["[1/7] Крок…"], 1) and log.current == "10%|#"
    data = "\r 50%|###\r100%|#####\n   ✓ 2 с\n".encode()
    log.feed(data[:7])  # a chunk may end inside a character or a line
    log.feed(data[7:])
    assert log.since(1) == (["100%|#####", "   ✓ 2 с"], 3) and log.current == ""
    log.feed(b"a\nb\n\n")
    assert log.since(0) == (["   ✓ 2 с", "a", "b"], 5) and log.since(4) == (["b"], 5) and log.since(9) == ([], 5)
    assert popen_group("darwin") == {"start_new_session": True} and "creationflags" in popen_group("win32")
    assert kill_command(42, "linux") is None and kill_command(42, "win32") == ["taskkill", "/PID", "42", "/T", "/F"]
    assert job_env({"A": "1"})["PYTHONUNBUFFERED"] == "1"


def test_web_access_check():
    from uadub.web.app import check_access

    ok = dict(token="secret", port=8717)
    assert check_access("/", "127.0.0.1:8717", None, "secret", **ok) == "login"
    assert check_access("/", "127.0.0.1:8717", None, "wrong", **ok) == "forbidden"
    assert check_access("/", "localhost:8717", "secret", None, **ok) == "ok"
    assert check_access("/api/project", "127.0.0.1:8717", "secret", None, **ok) == "ok"
    assert check_access("/api/project", "127.0.0.1:8717", None, "secret", **ok) == "forbidden"  # the token only logs in at /
    assert check_access("/media/input", "127.0.0.1:8717", "other", None, **ok) == "forbidden"
    assert check_access("/api/project", "evil.example:8717", "secret", None, **ok) == "forbidden"  # DNS rebinding
    assert check_access("/api/project", "127.0.0.1:9999", "secret", None, **ok) == "forbidden"
    assert check_access("/static/app.js", "127.0.0.1:8717", None, None, **ok) == "ok"


def test_web_api(tmp_path, monkeypatch):
    import sys
    import time

    import pytest

    pytest.importorskip("starlette")
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from uadub.web.app import create_app

    w, _ = _web_folder(tmp_path, monkeypatch)

    class NoDictionary:  # the stress row without the dictionary: the user's own marks
        def for_work(self, work, opt):
            return (lambda uk, tts: tts or uk), False

    stub = [sys.executable, "-c", "print('[5/7] Озвучую…'); print('готово')"]
    app = create_app(w, token="tok", port=8717, apply_cmd=stub, previewer=NoDictionary())
    c = TestClient(app, base_url="http://127.0.0.1:8717", follow_redirects=False)
    assert c.get("/api/project").status_code == 403
    assert c.get("/", params={"t": "bad"}).status_code == 403
    r = c.get("/", params={"t": "tok"})
    assert r.status_code == 303 and r.headers["location"] == "/" and "httponly" in r.headers["set-cookie"].lower()
    assert "samesite=strict" in r.headers["set-cookie"].lower()
    page = c.get("/")
    assert page.status_code == 200 and "default-src 'self'" in page.headers["content-security-policy"]
    assert c.get("/static/app.js").status_code == 200
    assert c.get("/api/project", headers={"host": "evil.example"}).status_code == 403

    p = c.get("/api/project").json()
    assert p["name"] == "talk.mp4" and p["engine"] == "st" and p["media"] == {"url": None, "state": "missing", "video": False}
    assert p["parts"][0]["dub"] is None and not p["parts"][0]["pending"] and p["job"]["state"] == "idle"
    lines = c.get("/api/parts/1/lines").json()
    assert lines["editable"] and [x["id"] for x in lines["lines"]] == [1, 2, 3]
    assert c.get("/api/parts/7/lines").status_code == 404
    assert c.get("/api/parts/1/stress").json() == {"full": False, "lines": {
        "1": "Зам+ок старий.", "2": "Він важить дванадцять кілограмів.", "3": "Ходімо просто зараз усі разом."}}

    base = {"uk": "Ходімо просто зараз усі разом.", "tts": ""}
    r = c.put("/api/parts/1/lines/3", json={"uk": "Ходімо.", "tts": "", "base": base})
    assert r.status_code == 200 and r.json()["line"]["edited"] and r.json()["line"]["stress"] == "Ходімо."
    r = c.put("/api/parts/1/lines/3", json={"uk": "Ходімо вже.", "tts": "", "base": base})
    assert r.status_code == 409 and r.json()["error"] == "conflict" and r.json()["line"]["uk"] == "Ходімо."
    assert c.put("/api/parts/1/lines/9", json={"uk": "x", "tts": ""}).status_code == 404
    assert c.put("/api/parts/1/lines/3", json={"uk": 5}).status_code == 400
    assert c.put("/api/parts/1/lines/3", content=b"{").status_code == 400
    assert c.get("/api/project").json()["parts"][0]["pending"]

    r = c.put("/api/stress", json={"word": "Зам+ок", "scope": "video"})
    assert r.json() == {"entry": "зам+ок", "files": 1} and (w / "stress.txt").read_text(encoding="utf-8").endswith("зам+ок\n")
    assert c.put("/api/stress", json={"word": "замок", "scope": "video"}).status_code == 400
    assert c.put("/api/stress", json={"word": "зам+ок", "scope": "nowhere"}).status_code == 400
    assert c.put("/api/stress", json={"word": "кілом+етр", "scope": "all"}).json()["entry"] == "кілом+етр"
    assert (tmp_path / "global-stress.txt").read_text(encoding="utf-8") == "кілом+етр\n"
    assert c.get("/api/stress/variants", params={"word": "замок"}).json()["own"] == "зам+ок"

    assert c.post("/api/job", json={"kind": "apply"}).json()["error"] == "missing_input"  # no input video here
    (tmp_path / "talk.mp4").write_bytes(b"")
    assert c.post("/api/job", json={"kind": "nope"}).status_code == 400
    assert c.post("/api/job", json={"kind": "apply"}).json()["state"] in ("running", "done")
    for _ in range(100):
        job = c.get("/api/job", params={"since": 0}).json()
        if job["state"] != "running":
            break
        time.sleep(0.05)
    assert (job["kind"], job["state"], job["lines"]) == ("apply", "done", ["[5/7] Озвучую…", "готово"])
    assert c.get("/api/job", params={"since": 1}).json()["lines"] == ["готово"]
    assert c.delete("/api/job").json() == {"cancelled": False}
    assert c.get("/media/parts/1/dub").status_code == 404 and c.get("/media/parts/1/clips/1").status_code == 404
    (w / "mix.wav").write_bytes(b"RIFF0123456789")
    r = c.get("/media/parts/1/dub", headers={"range": "bytes=4-7"})
    assert r.status_code == 206 and r.content == b"0123" and r.headers["content-type"] == "audio/wav"


def test_web_cli_entry_points(tmp_path, monkeypatch):
    import pytest

    from uadub.cli import build_parser, saved_options, web_workdir

    args = build_parser().parse_args(["talk.mp4", "--web"])
    assert args.web and args.rerun is None and "--rerun" not in build_parser().format_help()
    video = tmp_path / "my talk.mp4"
    assert web_workdir(str(video), None) == (tmp_path / "my talk.uadub").resolve()
    assert web_workdir(str(video), str(tmp_path / "w")) == (tmp_path / "w").resolve()
    folder = tmp_path / "x.uadub"
    folder.mkdir()
    assert web_workdir(str(folder), None) == folder.resolve()  # the work folder itself in place of the video
    with pytest.raises(SystemExit):
        web_workdir(None, None, cwd=tmp_path)
    with pytest.raises(SystemExit) as e:
        saved_options(folder)
    assert "options.json" in str(e.value)
    w, _ = _web_folder(tmp_path, monkeypatch)
    moved = tmp_path / "moved.uadub"
    w.rename(moved)
    assert saved_options(moved).workdir == str(moved) and web_workdir(None, None, cwd=moved) == moved.resolve()


# ---- cloud mode on OpenRouter (ADR-040) --------------------------------------------------------

def test_openrouter_key_lookup(tmp_path, monkeypatch):
    import pytest

    from uadub import openrouter

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv(openrouter.KEY_ENV, raising=False)
    assert openrouter.key_file() == tmp_path / ".config" / "uadub" / "openrouter.key"
    assert openrouter.find_key() is None
    with pytest.raises(openrouter.OpenRouterError) as e:
        openrouter.need_key()
    assert openrouter.KEY_ENV in str(e.value) and "openrouter.key" in str(e.value)
    openrouter.key_file().parent.mkdir(parents=True)
    openrouter.key_file().write_text("  from-file\n", encoding="utf-8")
    assert openrouter.need_key() == "from-file"
    monkeypatch.setenv(openrouter.KEY_ENV, "from-env ")
    assert openrouter.need_key() == "from-env"  # the variable wins


def test_openrouter_request_retries_and_explains():
    import io
    import urllib.error

    import pytest

    from uadub import openrouter

    class Reply:
        headers = {"Content-Type": "application/json"}

        def __init__(self, data):
            self.data = data

        def read(self):
            return self.data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def http_error(code, body=b""):
        return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(body))

    calls, naps = [], []

    def opener(req, timeout):
        calls.append(req)
        if len(calls) == 1:
            raise http_error(429)
        if len(calls) == 2:
            raise urllib.error.URLError("down")
        return Reply(b'{"ok": 1}')

    data, kind = openrouter.request("/x", {"a": 1}, key="secret", opener=opener, sleep=naps.append)
    assert data == b'{"ok": 1}' and "json" in kind and len(calls) == 3 and naps == [2.0, 4.0]
    assert calls[0].get_header("Authorization") == "Bearer secret" and calls[0].get_method() == "POST"
    assert calls[0].full_url == openrouter.API + "/x" and b'"a": 1' in calls[0].data
    assert set(k.lower() for k in calls[0].headers) == {"content-type", "authorization"}  # nothing about the user

    def refuse(code, body=b""):
        def opener(req, timeout):
            calls.append(req)
            raise http_error(code, body)
        return opener

    calls.clear()
    with pytest.raises(openrouter.OpenRouterError) as e:  # a bad key is not retried, and is not echoed
        openrouter.request("/x", {}, key="secret", opener=refuse(401, b'{"error": {"message": "No auth"}}'), sleep=naps.append)
    assert e.value.code == 401 and len(calls) == 1 and "ключ" in str(e.value) and "No auth" in str(e.value)
    assert "secret" not in str(e.value)
    with pytest.raises(openrouter.OpenRouterError) as e:
        openrouter.request("/x", {}, key="k", opener=refuse(402), sleep=naps.append)
    assert "коштів" in str(e.value)
    calls.clear()
    with pytest.raises(openrouter.OpenRouterError):  # busy all the way: given up after the retries
        openrouter.request("/x", {}, key="k", retries=2, opener=refuse(503), sleep=naps.append)
    assert len(calls) == 3

    calls.clear()
    openrouter.request("/models", key="", opener=lambda req, timeout: calls.append(req) or Reply(b"{}"))
    assert calls[0].get_method() == "GET" and calls[0].get_header("Authorization") is None  # the public catalogue


def test_openrouter_calls_build_the_right_bodies(monkeypatch):
    import base64
    import json

    import pytest

    from uadub import openrouter

    sent = []

    def fake(reply, kind="application/json"):
        def request(path, body=None, **kw):
            sent.append((path, body))
            return reply, kind
        monkeypatch.setattr(openrouter, "request", request)

    fake(json.dumps({"choices": [{"message": {"content": "так"}}], "usage": {"cost": 0.001}}).encode())
    assert openrouter.chat("m", "sys", "user", max_tokens=10, temperature=0.1) == ("так", {"cost": 0.001})
    path, body = sent[-1]
    assert path == "/chat/completions" and body["model"] == "m" and body["max_tokens"] == 10
    assert [m["role"] for m in body["messages"]] == ["system", "user"] and "response_format" not in body
    fake(b'{"error": {"message": "model is overloaded"}}')
    with pytest.raises(openrouter.OpenRouterError, match="overloaded"):
        openrouter.chat("m", "s", "u")

    fake(b"ID3-audio", "audio/mpeg")
    assert openrouter.speech("tts", "Привіт", "Dmytro", speed=1.2, fmt="wav") == b"ID3-audio"
    assert sent[-1] == ("/audio/speech", {"model": "tts", "input": "Привіт", "response_format": "wav",
                                          "voice": "Dmytro", "speed": 1.2})
    openrouter.speech("tts", "Привіт", None, speed=1.0)
    assert "speed" not in sent[-1][1] and "voice" not in sent[-1][1]  # nothing the model may not know
    fake(b'{"error": {"message": "voice not found"}}')
    with pytest.raises(openrouter.OpenRouterError, match="voice not found"):
        openrouter.speech("tts", "x", "nobody")

    fake(b'{"text": "hi", "words": []}')
    assert openrouter.transcribe("stt", b"\x00\x01", "flac", language="en")["text"] == "hi"
    path, body = sent[-1]
    assert path == "/audio/transcriptions" and body["language"] == "en" and body["response_format"] == "verbose_json"
    assert body["input_audio"] == {"data": base64.b64encode(b"\x00\x01").decode(), "format": "flac"}
    assert body["timestamp_granularities"] == ["word", "segment"]

    catalogue = [{"id": "other"}, {"id": "tts", "output_modalities": [{"supported_parameters": {
        "voice": {"values": ["Dmytro", "Oksana"]}, "response_format": {"values": ["mp3", "wav"]},
        "speed": {"min": 0.5, "max": 1.5}}}]}]
    assert openrouter.speech_model("tts", catalogue) == {"voices": ["Dmytro", "Oksana"], "formats": ["mp3", "wav"],
                                                         "speed": (0.5, 1.5)}
    assert openrouter.speech_model("unknown", catalogue) == {"voices": [], "formats": [], "speed": None}

    def down(path, body=None, **kw):
        raise openrouter.OpenRouterError("offline")

    monkeypatch.setattr(openrouter, "request", down)
    assert openrouter.speech_model("tts")["speed"] is None  # no catalogue: the request itself decides


def test_cloud_voices_and_options(tmp_path):
    from uadub.config import (CLOUD_DEFAULT_FEMALE, CLOUD_DEFAULT_MALE, CLOUD_TTS, CLOUD_VOICES, Options, cloud_voice,
                              find_cloud_voice, is_cloud_voice)
    from uadub.tts import parse_voice

    base = dict(input="a.mp4", output="a.uk.mp4", workdir=str(tmp_path))
    assert is_cloud_voice("openrouter") and is_cloud_voice("openrouter:Oksana") and is_cloud_voice("duo:openrouter")
    assert not is_cloud_voice("dmytro") and not is_cloud_voice("st") and not is_cloud_voice("duo:st")
    assert find_cloud_voice("oksana") == "Oksana" and find_cloud_voice("nobody") is None
    assert cloud_voice("") == (CLOUD_TTS, CLOUD_DEFAULT_MALE) and cloud_voice("Olena") == (CLOUD_TTS, "Olena")
    assert cloud_voice("elevenlabs/eleven-v3@george") == ("elevenlabs/eleven-v3", "george")
    assert parse_voice("openrouter") == ("cloud", f"{CLOUD_TTS}@{CLOUD_DEFAULT_MALE}")
    assert parse_voice("openrouter:Oksana") == ("cloud", f"{CLOUD_TTS}@Oksana")
    assert parse_voice("openrouter:elevenlabs/eleven-v3@george") == ("cloud", "elevenlabs/eleven-v3@george")
    assert parse_voice("duo:openrouter") == ("cloud_duo", f"{CLOUD_TTS}@{CLOUD_DEFAULT_MALE},{CLOUD_TTS}@{CLOUD_DEFAULT_FEMALE}")
    assert parse_voice("duo:openrouter:Ostap,Olena") == ("cloud_duo", f"{CLOUD_TTS}@Ostap,{CLOUD_TTS}@Olena")
    assert parse_voice("duo:st")[0] == "st_duo" and parse_voice("dmytro") == ("preset", "dmytro")  # the others as before
    assert set(CLOUD_VOICES.values()) == {"male", "female"}

    cloud = Options(voice="openrouter", **base)
    assert cloud.engine == "cloud" and cloud.speaker_gender == "male"
    assert Options(voice="openrouter:Oksana", **base).speaker_gender == "female"
    assert Options(voice="duo:openrouter", **base).engine == "cloud"
    # the cloud voice has its own version; the local engines keep theirs, so their caches survive
    assert cloud.fingerprint("tts")["version"] == 1
    assert Options(voice="st", **base).fingerprint("tts")["version"] == 9
    assert Options(voice="dmytro", **base).fingerprint("tts")["version"] == 4
    assert Options(voice="clone", **base).fingerprint("tts")["version"] == 4
    assert cloud.fingerprint("tts") != Options(voice="openrouter:Oksana", **base).fingerprint("tts")


def test_openrouter_llm_is_chosen_and_counts_cost(monkeypatch):
    from uadub import openrouter
    from uadub.llm import OpenRouterLLM, is_agent_llm, is_local_mlx, is_openrouter_llm, make_llm

    llm = make_llm("openrouter:google/gemma-4-26b-a4b-it")
    assert isinstance(llm, OpenRouterLLM) and llm.model == "google/gemma-4-26b-a4b-it"
    assert is_openrouter_llm("openrouter:x") and not is_local_mlx("openrouter:x") and not is_agent_llm("openrouter:x")
    assert is_local_mlx("mlx-community/gemma") and not is_openrouter_llm("ollama:gemma3:12b")
    seen = []

    def chat(model, system, user, **kw):
        seen.append((model, system, user, kw))
        return "відповідь", {"cost": "0.002"}

    monkeypatch.setattr(openrouter, "chat", chat)
    assert llm.chat("sys", "user", max_tokens=7, temperature=0.2) == "відповідь"
    assert seen == [("google/gemma-4-26b-a4b-it", "sys", "user", {"max_tokens": 7, "temperature": 0.2})]
    assert llm.calls == 1 and abs(llm.cost - 0.002) < 1e-9


def test_cloud_asr_chunks_and_word_times():
    import numpy as np

    from uadub.asr import (BACKENDS, chunk_plan, choose_asr_backend, close_word_ends, default_asr_model, is_cached,
                           openrouter_words)
    from uadub.config import CLOUD_ASR, CLOUD_WHISPER

    assert "openrouter" in BACKENDS
    assert default_asr_model("openrouter", "en") == CLOUD_ASR and default_asr_model("openrouter", "ko") == CLOUD_WHISPER
    assert choose_asr_backend("en", platform="darwin", machine="arm64", has_mlx=True, wanted="openrouter") == "openrouter"
    assert choose_asr_backend("en", platform="darwin", machine="arm64", has_mlx=True) == "mlx"  # never by itself
    assert is_cached("openrouter", CLOUD_ASR, hf_cached=lambda repo: False)  # nothing to download

    sr = 1000
    y = np.ones(sr * 25, dtype="float32")
    y[8000:8400] = 0  # the only pauses
    y[17000:17400] = 0
    plan = chunk_plan(y, sr, max_s=10, search_s=4)
    assert plan[0][0] == 0 and plan[-1][1] == len(y) and all(a[1] == b[0] for a, b in zip(plan, plan[1:]))
    assert all(b - a <= 10 * sr for a, b in plan)
    assert 8000 <= plan[0][1] <= 8400 and 17000 <= plan[1][1] <= 17400  # cut in the pauses
    assert chunk_plan(y[:9000], sr, max_s=10) == [(0, 9000)] and chunk_plan(y[:0], sr) == []

    resp = {"words": [{"word": " Hi", "start": 0, "end": 0}, {"word": "all,", "start": 0.4, "end": 0.6},
                      {"word": "", "start": 1, "end": 1}, {"word": "bad"}, {"word": "bye", "start": 3.0, "end": 3.0}]}
    words = openrouter_words(resp, 10.0)
    assert words == [{"w": "Hi", "start": 10.0, "end": 10.0}, {"w": "all,", "start": 10.4, "end": 10.6},
                     {"w": "bye", "start": 13.0, "end": 13.0}]
    # Parakeet in the cloud: zero-length words → a word lasts until the next one, a pause stays a pause
    assert [w["end"] for w in close_word_ends(words)] == [10.4, 11.2, 13.08]
    fine = [{"w": "a", "start": 0.0, "end": 0.3}, {"w": "b", "start": 0.5, "end": 0.9}, {"w": "c", "start": 1.0, "end": 1.4}]
    assert close_word_ends([dict(w) for w in fine]) == fine  # real ends are left alone
    assert close_word_ends([]) == []

    # Whisper: silence and sign-off segments go, with the words inside them
    resp = {"segments": [{"start": 0, "end": 2, "text": "Hello there.", "no_speech_prob": 0.1, "avg_logprob": -0.2},
                         {"start": 2, "end": 4, "text": "Thanks for watching!", "no_speech_prob": 0.2, "avg_logprob": -0.3},
                         {"start": 4, "end": 6, "text": "mm", "no_speech_prob": 0.9, "avg_logprob": -1.5}],
            "words": [{"word": "Hello", "start": 0.1, "end": 0.5}, {"word": "there.", "start": 0.6, "end": 1.0},
                      {"word": "Thanks", "start": 2.1, "end": 2.5}, {"word": "mm", "start": 4.5, "end": 4.8}]}
    assert [w["w"] for w in openrouter_words(resp)] == ["Hello", "there."]
    # an answer without word times: words spread over their segment
    assert openrouter_words({"segments": [{"start": 1, "end": 3, "text": "one two"}]}) == [
        {"w": "one", "start": 1.0, "end": 2.0}, {"w": "two", "start": 2.0, "end": 3.0}]


def test_cloud_engine_caches_takes(tmp_path, monkeypatch):
    import numpy as np
    import pytest

    from uadub import audio, openrouter
    from uadub.tts import CloudEngine, clamp_speed, cloud_clip_key

    assert cloud_clip_key("m", "v", 1.0, "текст") == cloud_clip_key("m", "v", 1.004, "текст")
    assert len({cloud_clip_key("m", "v", 1.0, "текст"), cloud_clip_key("m", "v", 1.1, "текст"),
                cloud_clip_key("m", "w", 1.0, "текст"), cloud_clip_key("n", "v", 1.0, "текст"),
                cloud_clip_key("m", "v", 1.0, "те́кст")}) == 5
    assert clamp_speed(1.7, (0.5, 1.5)) == 1.5 and clamp_speed(0.2, (0.5, 1.5)) == 0.5
    assert clamp_speed(1.234, (0.5, 1.5)) == 1.23 and clamp_speed(1.2, None) == 1.0

    asked = []

    def speech(model, text, voice, *, speed=None, fmt="mp3", key=None):
        asked.append((model, text, voice, speed, fmt, key))
        return b"audio"

    monkeypatch.setattr(openrouter, "need_key", lambda: "k")
    monkeypatch.setattr(openrouter, "speech_model", lambda model: {"voices": ["Dmytro", "Oksana"], "formats": ["mp3", "wav"],
                                                                   "speed": (0.5, 1.5)})
    monkeypatch.setattr(openrouter, "speech", speech)
    monkeypatch.setattr(audio, "decode_bytes", lambda data, sr: np.full(sr // 10, 0.25, dtype="float32"))
    cache = tmp_path / "tts-cache"
    eng = CloudEngine("tts", cache=cache)
    assert eng.fmt == "wav" and eng.speed_range == (0.5, 1.5)  # lossless when the model offers it
    eng.check_voice("Dmytro")
    with pytest.raises(RuntimeError, match="Oksana"):
        eng.check_voice("Nobody")
    a = eng.synth("Приві́т", "Dmytro")
    assert asked == [("tts", "Приві́т", "Dmytro", 1.0, "wav", "k")] and len(a) == eng.sr // 10
    assert np.allclose(eng.synth("Приві́т", "Dmytro"), a, atol=1e-3) and len(asked) == 1  # from the cache
    eng.synth("Приві́т", "Dmytro", 9.0)  # past the model's range: asked at its limit
    assert asked[-1][3] == 1.5 and (eng.requests, eng.chars, eng.hits) == (2, 2 * len("Приві́т"), 0)
    old = cache / "stale.flac"
    old.write_bytes(b"x")

    again = CloudEngine("tts", cache=cache)  # the next run: an unchanged line costs nothing
    again.synth("Приві́т", "Dmytro")
    again.synth("Нова репліка", "Dmytro")
    assert (again.requests, again.hits) == (1, 1) and len(asked) == 3
    assert again.prune() == 2 and not old.exists() and len(list(cache.iterdir())) == 2  # the 1.5× take and the stray file


def test_cloud_fit_asks_for_a_second_take_only_when_needed():
    import numpy as np

    from uadub.stages import _cloud_fit

    class Eng:
        sr = 1000

        def __init__(self, speed_range, natural_s):
            self.speed_range, self.natural_s, self.asked = speed_range, natural_s, []

        def synth(self, text, voice, speed=1.0):
            self.asked.append(speed)
            return np.full(int(self.natural_s / speed * self.sr), 0.5, dtype="float32")

    text = "Сьогодні ми поговоримо про дубляж відео."
    natural = syllables(text) / 6.0
    eng = Eng((0.5, 1.5), natural)  # at the pace and inside the slot: one take
    y = _cloud_fit(eng, text, "v", text, slot_s=5.0, max_speed=1.25, pace=6.0)
    assert eng.asked == [1.0] and abs(len(y) / eng.sr - natural) < 0.01
    eng = Eng((0.5, 1.5), 4.0)  # drawn out and too long: a faster take, never past the limit
    y = _cloud_fit(eng, text, "v", text, slot_s=3.0, max_speed=1.25, pace=6.0)
    assert len(eng.asked) == 2 and 1.0 < eng.asked[1] <= 1.35 and len(y) < 4.0 * eng.sr
    eng = Eng((0.5, 1.1), 4.0)  # the model's own ceiling is lower
    _cloud_fit(eng, text, "v", text, slot_s=3.0, max_speed=1.25, pace=6.0)
    assert eng.asked[1] <= 1.1
    eng = Eng(None, 4.0)  # a model without a speed setting keeps its take
    _cloud_fit(eng, text, "v", text, slot_s=3.0, max_speed=1.25, pace=6.0)
    assert eng.asked == [1.0]


def test_cloud_cli_preset_warning_and_prefetch(tmp_path, monkeypatch):
    from uadub.cli import cloud_parts, prefetch_plan
    from uadub.config import CLOUD_ASR, CLOUD_LLM, Options

    base = dict(input="a.mp4", output="a.uk.mp4", workdir=str(tmp_path))
    local = Options(voice="st", llm="mlx-community/gemma", asr_backend="mlx", **base)
    assert cloud_parts(local) == []  # nothing leaves the machine by default
    cloud = Options(voice="openrouter", llm=f"openrouter:{CLOUD_LLM}", asr_backend="openrouter", asr_model=CLOUD_ASR, **base)
    parts = cloud_parts(cloud)
    assert len(parts) == 3 and "звук" in parts[0] and "переклад" in parts[1] and "озвучення" in parts[2]
    assert len(cloud_parts(Options(voice="openrouter", llm="mlx-community/gemma", asr_backend="mlx", **base))) == 1
    assert len(cloud_parts(Options(voice="st", llm=f"openrouter:{CLOUD_LLM}", asr_backend="mlx", **base))) == 1
    text_only = Options(voice="openrouter", llm=f"openrouter:{CLOUD_LLM}", asr_backend="openrouter", only="translation", **base)
    assert len(cloud_parts(text_only)) == 2  # no voice in a text-only run
    with_subs = Options(voice="st", llm="mlx-community/gemma", asr_backend="openrouter", subs="a.srt", **base)
    assert cloud_parts(with_subs) == []  # ready subtitles: nothing to recognise
    # an apply in the editor: recognition and translation are done, only the voice is named
    state = {s: cloud.fingerprint(s) for s in ("extract", "separate", "asr", "translate", "tts", "mix", "mux")}
    assert cloud_parts(cloud, state) == [parts[2]]
    assert cloud_parts(cloud, state, redo="translate") == parts[1:]
    assert cloud_parts(cloud, {}) == parts

    plan = prefetch_plan(cloud, all_engines=False)
    assert plan == {"hf_repos": [], "onnx_models": [], "ct2_models": [], "ollama_models": []}  # nothing to download


def test_pitch_without_librosa():
    import numpy as np

    from uadub.stages import FEMALE_F0, _pitch_autocorr

    sr = 16000
    t = np.arange(sr * 2) / sr
    for f in (90, 120, 180, 230, 310):  # a voice-like tone: the fundamental and three overtones
        tone = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3, 4)).astype("float32")
        assert abs(_pitch_autocorr(tone, sr) - f) < 0.02 * f
    assert _pitch_autocorr(np.zeros(sr, dtype="float32"), sr) is None
    assert _pitch_autocorr(np.random.default_rng(0).normal(size=sr).astype("float32"), sr) is None  # nothing periodic
    assert _pitch_autocorr(np.zeros(100, dtype="float32"), sr) is None
    assert 120 < FEMALE_F0 < 180
