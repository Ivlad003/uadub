# uadub — Specification, Requirements and Architecture Decisions

Status: living document · Last updated: 2026-10-03 · Owner: Kosmodev

This document collects the requirements, design and architecture decisions (ADRs) behind **uadub**,
a local AI dubbing tool that turns a foreign-language video into a Ukrainian-dubbed one. It was
reconstructed from the design conversation in which the tool was built, so it also records why each
decision was taken and which alternatives were rejected.

---

## 1. Goal

Pass a video, get it back dubbed into Ukrainian, as simply as possible:

```bash
uadub video.mp4 --voice st      # → video.uk.mp4 + video.uk.srt
```

The original music and background stay. The original audio is kept as a second track, and Ukrainian
subtitles are embedded. By default everything runs offline on the user's MacBook.

### 1.1 Context

- User: Ukrainian-speaking senior engineer; personal (pet) project.
- Primary machine: MacBook Pro M1 Pro, 32 GB RAM, 512 GB disk, macOS 26. A desktop with an RTX 4060
  also exists, but it is not a target platform.
- Project location: `~/Documents/pet_project/uadub` (uv-managed Python 3.12 venv; `uadub` symlinked into `~/.local/bin`).
- Inspiration: overcrash66/video-translator and Huanshere/VideoLingo, plus research into open-dubbing,
  pyVideoTrans, VoiceStudio and others.

### 1.2 Initial choices made by the user

| Question | Choice |
|---|---|
| Deliverable | Research plus a working CLI |
| Voice | Both modes (preset voices and voice cloning) behind a switch |
| Connectivity | 100 % offline |
| Install target | Installed and tested directly on the user's Mac |

---

## 2. Requirements

### 2.1 Functional requirements

| ID | Requirement | Status |
|---|---|---|
| FR-1 | One command: video (or audio) in, Ukrainian-dubbed video out | ✅ |
| FR-2 | Preserve background music/effects; replace only the voice | ✅ |
| FR-3 | Keep the original audio as a second track (optional `--drop-original`) | ✅ |
| FR-4 | Ukrainian subtitles: embedded and as a separate `.srt` | ✅ |
| FR-5 | Audio-only input supported (→ `.m4a`) | ✅ |
| FR-6 | Selectable voices: fast presets, voice cloning, voice design, accurate-stress voices | ✅ |
| FR-7 | Correct Ukrainian word stress | ✅ (StyleTTS2 path) |
| FR-8 | Natural, less robotic voice | ✅ (OmniVoice / StyleTTS2) |
| FR-9 | Pause before voicing to edit the script by hand or with Claude Code / opencode (`--review`) | ✅ |
| FR-10 | Clickable and copyable file links in the terminal | ✅ |
| FR-11 | Korean source (dramas) plus other languages; use existing subtitles as input | ✅ |
| FR-12 | Male/female voices chosen per line for dialogue (`duo`) | ✅ |
| FR-13 | No anglicisms in the translation (default; `--domain` allows the field's established jargon, ADR-026); no drawn-out speech | ✅ |
| FR-14 | Translation by meaning, not literally; idioms replaced with Ukrainian equivalents; use the whole transcript as context | ✅ |
| FR-15 | Reproduce the original intonation (`--emotion`) | ✅ (StyleTTS2, experimental) |
| FR-16 | Save the original transcript, the translation, the stressed text and a bilingual text as `.txt`, with links (`--text`) | ✅ |
| FR-17 | Dictionary lookup for stress (`--stress-lookup`) usable by humans and agents | ✅ |
| FR-18 | Fully automatic review by an agent, with model choice (`--review-with harness:model`) | ✅ |
| FR-19 | Translation through an agent CLI (Claude, opencode, Codex, Gemini) as an option (`--llm harness:model`) | ✅ |
| FR-20 | Documentation: English README (primary) plus Ukrainian README | ✅ |
| FR-21 | Long videos (4–7 h): automatic parts cut at pauses, one shared brief, previews, one result | ✅ |
| FR-22 | Local web editor (`--web`): player with original and dub, per-line text and stress editing, apply from the page | ✅ first milestone (M1a, ADR-039); audition of one line, source editing and the configurator are planned |
| FR-23 | Cloud mode without local models (`--cloud`): recognition, translation and voice through OpenRouter with the user's key; opt-in, with a warning and the cost | ✅ (ADR-040) |

### 2.2 Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 | Runs offline after a one-time `uadub --prefetch --all` (cloud LLM and agent options and the cloud mode of ADR-040 are opt-in exceptions) |
| NFR-2 | Fits in 32 GB unified memory: only one heavy model is resident at a time; long videos are processed in parts, so RAM does not grow with the length (ADR-027) |
| NFR-3 | Re-running a command is cheap: finished stages are cached and only affected stages are redone |
| NFR-4 | Quality is measurable: round-trip ASR intelligibility (CER/WER), speaking pace, pitch range |
| NFR-5 | Console UX in Ukrainian; code, comments and the primary docs in English |
| NFR-6 | Licences are respected and documented (OmniVoice weights are non-commercial; pedalboard is GPL-3.0) |

### 2.3 Hardware requirements

| | Apple Silicon Mac | Linux + NVIDIA | Windows + NVIDIA |
|---|---|---|---|
| ASR | parakeet-mlx / mlx-whisper | onnx-asr (CUDA) / faster-whisper | same as Linux |
| LLM | mlx-lm Gemma 4 26B-A4B | Ollama gemma3:12b (< 18 GB VRAM) / gemma4:26b-a4b (18 GB and more) | same |
| TTS, separation | PyTorch MPS | PyTorch CUDA | PyTorch CUDA |
| RAM / VRAM | 32 GB comfortable | 8 GB VRAM minimum (gemma3:12b), 18 GB and more for gemma4:26b-a4b | same |
| Disk for models | ~25 GB | ~20 GB plus the Ollama model (8–16 GB) | same |
| Verified | yes | CPU backends (ONNX Parakeet, faster-whisper) on the Mac; install scripts, Linux container check and CUDA runs pending (Task 13 / a rented GPU) | by users |

Translation in the cloud (`--llm claude:…`) lowers the memory need on every platform (about 16 GB RAM
on a Mac). Intel Macs and AMD cards are not supported.

---

## 3. Architecture

### 3.1 Pipeline

```
video ─ffmpeg→ audio ─BS-RoFormer→ vocals + background
  vocals ─Parakeet v3 (EN) / Whisper large-v3-turbo (other)→ timed sentences
     ─snap to speech, pitch → speaker gender per line
     ─LLM: brief → sense-for-sense translation with context → shorten → anglicism fix → homograph stress
     ─[--review / --review-with: human or agent edits review.md + stress.txt]
     ─TTS: StyleTTS2 / OmniVoice / ukrainian-tts, fitted to the original timing (+ --emotion prosody)
background + voice (ducking, loudness match, limiter) ─ffmpeg→ video.uk.mp4 + .srt (+ --text files)
```

Stages: `extract → separate → asr → translate → tts → mix → mux`.

### 3.2 Modules

| Module | Responsibility |
|---|---|
| `cli.py` | Argument parsing, stage orchestration in subprocesses, state cache, `--review` pause, final links |
| `config.py` | `Options` dataclass, models, voices, per-stage fingerprints |
| `stages.py` | Implementation of all seven stages, clip fitting, clone windows, `--emotion` styles |
| `translate.py` | Prompts (brief, translate, shorten, anglicisms, homographs), JSON salvage, syllable budgets |
| `llm.py` | LLM backends: MLX (Mac default), Ollama (default elsewhere), agent CLIs, `OpenRouterLLM` (opt-in, ADR-040) |
| `asr.py` | ASR seam: adapters `mlx`, `onnx`, `ctranslate`; `choose_asr_backend` (ADR-038); the opt-in `openrouter` adapter with `chunk_plan`, `openrouter_words`, `close_word_ends` (ADR-040) |
| `openrouter.py` | OpenRouter client for the opt-in cloud backends: key lookup, `request` with retries, `chat`, `speech`, `transcribe`, `speech_model` (ADR-040) |
| `device.py` | One device choice (`--device`, `UADUB_DEVICE`; cuda → mps → cpu) |
| `doctor.py` | `uadub --doctor` |
| `tts.py` | `St2Engine`, `OmniEngine`, `UkrTTSEngine`, `CloudEngine` with its take cache (ADR-040); stress-text preparation |
| `stress.py` | Stress dictionaries, homograph finder, ARPAbet, `--stress-lookup` |
| `review.py` | `review.md` / `AGENTS.md` export and import, agent launcher (`harness:model`); `set_line`, `carry_marks` for single-line edits |
| `web/` | The browser editor (ADR-039): `app.py` server and access check, `project.py` line records and saving, `media.py` playable files and the proxy, `jobs.py` the background job, `preview.py` the stress row, `static/` the page |
| `textnorm.py` | Syllables, numbers → words, pronunciations, Latin → Cyrillic |
| `segments.py`, `fit.py`, `srt.py`, `subs.py` | Units and slots, placement, subtitles, subtitle input |
| `texts.py` | `--text` output files |
| `term.py` | OSC 8 links, clipboard, editor |

### 3.3 Work folder

`<video>.uadub/` sits next to the input and holds:

- intermediates: `audio.wav`, `vocals.wav`, `background.wav`, `transcript.json`, `units.json`, `brief.json`, `tts/`, `mix.wav`;
- `state.json` (stage fingerprints) and `options.json`;
- review files: `review.md`, `.review-export.json`, `AGENTS.md`, `stress.txt`, `<src>.srt`, `uk.srt`;
- `web/proxy.mp4` (or `proxy.m4a`): the copy the web editor plays when a browser cannot play the input;
- `tts-cache/`: the takes of a cloud voice, one file per (model, voice, speed, text), so unchanged lines are not requested again (ADR-040).

User-wide files:

- `~/.config/uadub/stress.txt` — stress dictionary for all videos;
- `~/.config/uadub/pronounce.txt` — how names are read;
- `~/.config/uadub/openrouter.key` — the OpenRouter key for the cloud mode, when it is not in `OPENROUTER_API_KEY`.

---

## 4. Architecture Decision Records

Format: Context → Decision → Consequences. Status is *Accepted* unless noted.

### ADR-001: Apple Silicon and MLX as the runtime
- **Context:** The target is an M1 Pro, and the work must be local and reasonably fast.
- **Decision:** Use MLX for ASR (parakeet-mlx, mlx-whisper) and the LLM (mlx-lm). PyTorch on MPS runs
  the TTS engines.
- **Consequences:** Good speed on Mac. (Later, ADR-038 added Linux/Windows with NVIDIA behind the same stages; Intel Macs stay unsupported.)

### ADR-002: One process per heavy stage, with a fingerprint cache
- **Context:** The LLM (~15 GB), separator, ASR and TTS cannot all stay resident in 32 GB.
- **Decision:** Each stage runs in a `spawn` subprocess. `state.json` stores a fingerprint of the
  options that affect each stage, and a mismatch reruns that stage and the ones after it. Fingerprint
  versions are bumped when prompts change. New fields are added only when non-default, so old caches survive.
- **Consequences:** Peak memory equals one model. Changing `--voice` revoices without re-translating.
  Killing a run can leave orphaned children, which must be killed by hand.

### ADR-003: Source separation with BS-RoFormer (htdemucs with `--fast`)
- **Decision:** `audio-separator[cpu]` with `model_bs_roformer_ep_317_sdr_12.9755.ckpt` by default
  (best SDR, ~1× real time); `htdemucs` with `--fast` (~3× faster). For 4-stem models the background
  is computed as mix − vocals.
- **Consequences:** Clean background. `audioread` and the `[cpu]` extra are required dependencies.

### ADR-004: ASR — Parakeet for English, Whisper for other languages
- **Decision:** `parakeet-tdt-0.6b-v3` (precise timestamps) for English, `whisper-large-v3-turbo` for other
  languages. Whisper and subtitle timings are snapped to real speech, and a hallucination filter is applied.
- **Consequences:** Accurate English timing; Korean and others are supported. Existing subtitles
  (`--subs`) can replace ASR, and Ukrainian subtitles (`--subs-lang uk`) skip translation.

### ADR-005: Speaker gender from pitch
- **Decision:** The per-line median F0 is computed with librosa yin; above 165 Hz the line is female.
  Gender drives Ukrainian grammar (зробив/зробила) and `duo` voice selection.
- **Consequences:** Cheap, and 16/16 correct on the Korean test. Children, shouting or whispering can
  fool it, so gender is shown in `review.md`.

### ADR-006: Local LLM translation — Gemma 4 26B-A4B (4-bit) via mlx-lm
- **Decision:** Default `mlx-community/gemma-4-26b-a4b-it-4bit` (~45 tok/s), with thinking disabled.
  The first attempt is greedy, retries use temperature 0.2 and 0.4, and well-formed lines are salvaged
  from broken JSON. `ollama:<model>` is an alternative.
- **Consequences:** Offline, good quality, peak ~15 GB.

### ADR-007: VideoLingo-style translation with a brief, chunks and context
- **Decision:**
  1. A brief of the whole transcript: summary, characters, glossary, idioms, ASR fixes.
  2. Chunks of 20 lines, each with previous and next lines plus a ~5,000-character
     `transcript_context` window (current lines marked `»`).
  3. One output per input id; lines are never merged or split.
- **Consequences:** Consistent terminology and coherent sense-for-sense translation.

### ADR-008: Translation style — meaning first, idioms, no anglicisms
- **Context:** The user reported literal translations, anglicisms and over-abridged lines.
- **Decision:** The prompt has three parts:
  - "How to work":
    - A — meaning first, using the transcript context;
    - B — infer ASR errors ("Quen" → Qwen);
    - C — idioms and set phrases get established Ukrainian equivalents, with examples
      ("when it comes to" → «коли йдеться про»); fillers are dropped.
  - Numbered rules: no anglicisms (UI labels translated, Latin only for proper names), a Cyrillic `tts` field, no stress marks.
  - A dedicated anglicism-fix pass on suspect words (unknown Cyrillic words, lowercase Latin).
  - Korean and Japanese get extra rules: Kontsevych/Kovalenko transliteration, forms of address, ти/ви.
- **Consequences:** Natural Ukrainian. The shorten pass must keep sentences grammatical; a rule with a
  wrong/right example was added after «Коли справа стає завантаження».

### ADR-009: Timing by syllable budgets, not time-stretch
- **Decision:** Ukrainian syllables are counted as vowels. Each line gets
  `max_syl = slot × rate × fill`, where rate is engine-specific (`ukr` 5.3, `omni` 6.2, `st` 4.8) and
  `fill = min(max_speed, 1.3) × 0.96`. Lines over budget are condensed by the LLM (up to two passes).
  A line may spill up to 0.8 s into the next pause. Speed is capped by `--max-speed` (1.25), and
  Rubber Band (pedalboard) stretching is a fallback only (how much of a fallback: ADR-028).
- **Consequences:** Few artefacts and consistent pacing.

### ADR-010: Three TTS engines behind one `--voice` switch
| Engine | Option | Strength | Weakness |
|---|---|---|---|
| ukrainian-tts (ESPnet) | `dmytro`, `tetiana`, … , `duo:a,b` | fast, MIT | robotic |
| OmniVoice | `clone`, `clone:file`, `omni:<desc>`, `duo` | natural; clones the speaker; copies intonation | ignores stress marks; carries the source accent; weights non-commercial |
| StyleTTS2-ukrainian | `st`, `st:<name>`, `duo:st` | accurate stress; 31 native voices; RTF ~0.2; MIT | no cloning; flat newsreader prosody without `--emotion` |

- **Decision:** All three are kept. Recommended: `st` for accuracy, `clone` for the speaker's timbre,
  and `duo:st` for dramas.
- **Consequences:** The user picks the trade-off: "cloning with stress problems" vs "no cloning,
  correct stress".

### ADR-011: OmniVoice pacing — explicit duration
- **Context:** Speech was drawn out (median 5.2 vs 6.0 syl/s). OmniVoice estimated duration from text
  that included ARPAbet brackets.
- **Decision:** Estimate duration on the plain text, clamp the rate to 5.0–7.5 syl/s, and always pass
  an explicit duration. Unspeakable lines (".", "♪") are skipped.
- **Consequences:** 0 drawn-out lines on the test clip.

### ADR-012: Clone references — pitch-aware windows
- **Decision:** Each line is cloned from its own audio, extended with neighbours of the same speaker
  (gap ≤ 0.8 s, pitch within ~3.5 semitones, 4–12 s long).
- **Consequences:** In dialogue a man's line never gets a woman's reference. Cross-language cloning
  (Korean) still has an accent, so `duo` or `duo:st` is recommended for dramas (CER 0.023 vs 0.33).

### ADR-013: Word stress strategy
- **Context:** Stress errors were the most audible issue.
- **Decision:**
  - The dictionary is lang-uk `ukrainian-word-stress` (2.9 M forms from «Словники України») with
    Stanza POS context.
  - True homographs (unresolvable by POS) are resolved by the LLM from sentence meaning: two passes
    in reversed order, answering with the variant text or "both".
  - Common function words are skipped.
  - User notation is `+` before the stressed vowel; internally a combining acute is used.
  - StyleTTS2 and ukrainian-tts take acute accents directly.
  - OmniVoice ignores marks, so marked words are rewritten as ARPAbet. Because that adds an English
    accent, it is used only for homographs and user dictionary words.
  - Dictionaries: global, per-video and `--stress-dict`; `--stress auto|dict|off`.
- **Consequences:** Accurate stress on StyleTTS2 (verified by ear and by round-trip ASR).
  OmniVoice stays imperfect by design.
- **Fix:** ukrainian-word-stress looks capitalised words up as proper nouns («Ко́ли»), so
  sentence-initial words are stressified lower-cased as well, and the common-word stress wins.

### ADR-014: Human/agent review loop (`--review`)
- **Decision:** After translation:
  - **`review.md`:**
    - one block per line: header with timing, gender, slot and syllables X/Y with ⚠;
    - read-only source line;
    - editable `UK:` (subtitles) and `TTS:` (speech);
    - read-only `НАГОЛОСИ:` preview (st only).
  - **Edit tracking:** a `.review-export.json` snapshot detects edits.
  - **`AGENTS.md`:** engine-aware instructions — understand the content first, idioms, anglicisms,
    gender, numbers/names, and stress (fix for st, never for omni).
  - **Console pause:** shows files, how to read `review.md`, rules 1–7 and ready-made agent commands.
    Keys: Enter / o / s / c / q (Ukrainian layout too).
  - **Import:** edits are imported only if the export matches the current translation. `AGENTS.md`
    is refreshed on every pause.
- **Consequences:** The human stays in control; edits survive reruns, and only the voice is redone.

### ADR-015: Agent review — `--review-with harness[:model]`
- **Decision:**
  - **Harnesses:**
    - `claude` (`-p`, acceptEdits, `--model`);
    - `opencode` (`run -m provider/model`);
    - `codex` (`exec`, workspace-write sandbox, `-m`);
    - `gemini` (`--approval-mode auto_edit`, `--skip-trust`, `-m`);
    - any custom command with `{prompt}`.
  - **Permissions:** the agent may edit files in the work folder and run only `uadub --stress-lookup`.
  - **Flow:** without `--review` voicing starts right away; with it, the pause follows.
  - **Repeat runs:** the review does not repeat for the same harness and translation; `--redo review`
    forces it.
  - **Default:** `UADUB_REVIEW_WITH` env.
- **Consequences:** Fully automatic quality pass. Speed depends on the model; a free opencode model
  took over 15 minutes.

### ADR-016: Stress verification by dictionary, not by rules
- **Context:** The user asked to put "modern Ukrainian stress rules" into the prompt.
- **Decision:** Ukrainian stress is free and mobile, and the norm lives in dictionaries, not rules.
  So instead:
  1. `uadub --stress-lookup WORD…` prints every dictionary variant with grammar and the user's `stress.txt`
     entry, and flags "both allowed" (по́милка/поми́лка).
  2. `AGENTS.md` gets a "check with the dictionary, not from memory" rule plus a pitfalls cheat sheet
     (ви- perfectives, numerals, loanwords, mobile stress, frequent errors), with every example
     verified against the dictionary.
  3. Online dictionaries (goroh, r2u) are not bundled, because of offline and licensing concerns.
- **Consequences:** Agents check with the same dictionary the synthesizer uses.

### ADR-017: Prosody transfer — `--emotion [K]`
- **Context:** StyleTTS2 sounds flat. The question was whether it can voice with intonation.
- **Decision:**
  - StyleTTS2's 256-dimensional style vector is timbre (first 128) plus prosody (last 128).
  - Per line, the prosody half is computed from the original vocal clip with the model's own
    `predictor_encoder` and blended as `(1−K)·voice + K·original`. Default K = 0.6. The strength fades
    on short lines (`fit.emotion_strength`: full at 14+ syllables, 30 % at 5): measured on the test
    clip, the original line's prosody makes the sentence arc steep, and a short sentence then ends
    5–6 semitones below its median (the speaker ends lines flat, +0.1), which sounds like every
    sentence slamming shut. K = 1.0 widened the range (6.9 vs 6.6 semitones) but worsened that.
  - Opposite-sex lines keep the plain style. Short lines borrow same-speaker neighbours (1.5–6 s).
- **Measured on the test clip:** pitch range (10–90 %) 4.6 → 6.7 semitones (original speaker 6.9);
  25/28 lines wider; CER 0.073 → 0.075; drawn-out lines 2 → 0. Korean `duo:st --emotion`: CER 0.011.
- **Consequences:** More expressive speech with the same intelligibility. The voice is slightly lower.
  Experimental; only for `st` voices.

### ADR-018: Translation via agent CLIs — `--llm harness[:model]`
- **Decision:** `AgentCLILLM` runs `claude`, `opencode`, `codex` or `gemini` headless in an empty
  temporary folder, without tools, as a plain text model. It uses the same prompts and the CLI's own
  login. Thinking is disabled (`MAX_THINKING_TOKENS=0`, overridable with `UADUB_AGENT_THINKING`),
  because it made Claude calls 3–6× slower. Codex uses low reasoning effort. A cloud warning is printed.
  Default from `UADUB_LLM`.
- **Measured:** `claude:haiku` translated the whole clip in 92 s, vs ~136 s for Gemma.
- **Consequences:** Not offline when used. Codex and Gemini depend on the user's account: on the test
  Mac the ChatGPT plan rejected the models, and the free Gemini Code Assist tier is discontinued.

### ADR-019: Text outputs — `--text`
- **Decision:** Next to the output video, write:
  - `<name>.<src>.txt` (original) and `<name>.uk.txt` (translation): paragraphs split at pauses of
    2 s or more, each with a timestamp;
  - `<name>.uk.stress.txt` (every stress marked with an acute; exact for st, dictionary-based for other voices);
  - `<name>.<src>-uk.txt` (bilingual, line by line).

  Links are printed at the end, and also on `--stop-after`.
- **Consequences:** Reading and checking without opening the video. The stress file is output only.

### ADR-020: Robust JSON handling
- **Context:** The Korean translation once failed because the model echoed input fields and the output was truncated.
- **Decision:**
  - The prompt forbids echoing fields.
  - Token budget is 400 + 260 per line.
  - Salvage parses each `{…}` object regardless of field order or extra fields.
  - On repeated failure a chunk is split in halves recursively; as a last resort the source text is kept.
- **Consequences:** A single bad reply no longer kills the stage.

### ADR-021: Mixing and muxing
- **Decision:**
  - Mixing: pedalboard and pyloudnorm loudness match, ducking (−4 dB separated, −13 dB voice-over style), limiter.
  - Muxing: video stream copied; Ukrainian audio is the default track and the original is second.
  - Subtitles: `mov_text` for mp4/m4a/mov (the srt codec failed in the ipod muxer).
- **Consequences:** Fast mux, compatible files.

### ADR-022: Terminal UX
- **Decision:**
  - OSC 8 clickable links, `pbcopy` copy, `$EDITOR` / `open` for editing.
  - Ukrainian stage titles that show which LLM is translating.
  - `HF_HUB_OFFLINE=1` is set automatically when all models are cached.

### ADR-023: Documentation language
- **Decision:** `README.md` in English (primary) and `README.uk.md` in Ukrainian, cross-linked. This
  spec is in English.

### ADR-024: Deployment workflow (development-time)
- **Context:** The code was developed in a cloud workspace and deployed to the Mac through a file bridge.
- **Decision:**
  - Uniquely timestamped tarballs, because re-committing the same path served stale content.
  - Extracted in the project, and `pytest` is run there.
  - Long jobs run in the background with log polling (the remote shell has a 60 s limit).
- **Consequences:** Reproducible deploys. Not relevant to end users.

### ADR-025: Damaged audio tracks
- **Context:** Recordings with corrupt AAC packets (cut from a damaged OBS file) made the extract
  stage fail. ffmpeg either drops bad packets, which shifts all later audio, or dies with
  `Error reinitializing filters` when a garbage packet "changes" the sample rate. A garbage packet
  can also leave the decoder in a broken state, so later good packets fail too. Apple's `aac_at`
  decoder stalls the same way.
- **Decision:**
  - `extract_audio` runs one ffmpeg call with `-max_error_rate 1.0`. If its stderr has no decoder
    errors, the result is used as before.
  - Otherwise `salvage_timeline` assembles a buffer of the input's length. It restarts ffmpeg with a
    fresh decoder (`-ss pos`, `-reinit_filter 0`, `aresample=async=1`) 0.5 s past the last decoded
    sample each time a run dies, and writes every piece at its own timestamp. Gaps stay silent.
  - The console reports how much is silent. More than 90% silent aborts with a plain message.
  - Non-heavy stages turn `RuntimeError` into a one-message `SystemExit` without a traceback.
- **Consequences:** The dub stays in sync with the video, and the damaged parts become silence. A
  badly damaged 23-minute file takes about 25 s to salvage. The extract fingerprint is unchanged,
  because clean files decode exactly as before.


### ADR-026: Field detection and the specialist mode (`--domain`)
- **Context:** The plain style of ADR-008 (no anglicisms, every term translated) suits a general
  audience. Talks for specialists, such as software developers, sound unnatural without the jargon
  they actually use («деплой», «пул-реквест»).
- **Decision:**
  - The brief always returns `domain`, the field of the video. It is printed in both modes but
    changes nothing in the plain mode, whose prompts are unchanged.
  - `--domain` (`Options.domain = "auto"`) or `--domain FIELD` switches to the specialist mode. Rule
    5 of the translation prompt asks for the field's professional terminology, including
    established anglicisms. On-screen UI labels stay in Latin in quotes. Slang and ad-hoc
    transliterations of ordinary words are still banned.
  - The brief's glossary collects the field's jargon (up to 40 entries). Its words are exempt from
    the anglicism pass, whose prompt changes to "replace only what specialists would not say".
  - `review.md`, the generated `AGENTS.md`, the agent prompt and the `--review` hint use the same
    rule. The "not in the dictionary" list drops glossary jargon.
  - A spelling pass (`spell_latin`) asks for a Cyrillic `tts` for every line that still has Latin
    text and no `tts`, because the letter-by-letter fallback reads «Use this model» as «асе тіс
    модел». The anglicism pass also keeps a `tts` it returns for a line it left unchanged.
  - `domain` enters the translate fingerprint only when set, so existing caches survive.
- **Consequences:** One flag gives a plain or a specialist dub of the same video. Quality in
  narrow fields depends on how well the LLM knows the jargon; `--glossary` overrides it.

### ADR-027: Long videos in parts
- **Context:** A 4–7 h input kept whole needs ~1.3 GB per hour per audio copy in separation and
  mixing, its brief sees only the first and last 12,000 characters, and one failure loses a whole
  stage. The user cut recordings by hand and got 21 files with drifting terminology.
- **Decision:**
  - Inputs over 45 min (or `--part-minutes N`, when longer than 1.5 × N) are planned into parts cut
    at the middle of the longest pause within ±3 min of each target (`uadub/parts.py`). The plan is
    stored in `plan.json` and reused. The automatic split is skipped (with a one-line note) when the
    work folder already holds a whole run without a plan, or with `--subs`.
  - Only the audio is cut. Each part is an ordinary work folder (`parts/NN`) with `clip_start/end`;
    extract and mix are sample-exact, so the parts add up to the input. A part whose audio is almost
    all lost to damage is dubbed as near-silence instead of stopping the run (a whole input still stops).
  - Phase 1 runs extract → asr for all parts; phase 2 builds one brief by map-reduce over the whole
    transcript (in a spawn subprocess); phase 3 translates (with neighbouring text), voices and
    mixes each part with one loudness target, writes `dub.flac` and a preview (video bitrate capped
    at the source's), and compresses stems. A part whose `dub.flac` went missing is mixed again before
    assembly. `--stop-after mux` means the whole job, assembly included.
  - The parts' dubs are concatenated by ffmpeg and muxed once over the original video. A failed part
    does not stop the others; a rerun resumes.
  - A failed part is recorded in the shared work folder's `state.json` (`failed`) with its last error
    line. If a part fails in phase 1 the run stops before phases 2 and 3, because the brief needs
    every transcript; rerun to continue.
  - With `--review` the pause happens per part in phase 3; `q` at a pause stops the whole run.
- **Consequences:** Peak RAM depends on the part length, not the video length. Previews appear as
  each part finishes (phase 3). Disk: ~10 GB for 7 h in the work folder. `--subs` is not supported in
  part mode yet: with an automatic split the input is processed whole (more RAM), and an explicit
  `--part-minutes N` with `--subs` is an error.

### ADR-028: One pace band, no double speed-up
- **Context:** The `st` dub sounded uneven: lines sped up and slowed down from one to the next. On
  `examples/ab/clip.mp4` the pace ran from 4.2 to 11.1 syl/s (p10–p90 4.8–8.2). Two causes:
  `_st_fit` re-synthesised a long line faster (up to 1.35×) and then the mix stretched it *again*
  with Rubber Band for any overrun above 0.1 s, each line by its own factor (16 of 28 lines,
  1.03–1.14×); and short lines StyleTTS2 spoke slowly (4.2–4.9 syl/s) were left alone, next to
  neighbours pushed to 7–8.
- **Decision:**
  - `fit.st_speed` picks the StyleTTS2 re-synthesis speed from a pace band (`MIN_RATE` 5.0,
    `MAX_RATE` 7.5 syl/s, shared with OmniVoice): a line is sped up to reach the floor and to fit its
    slot, but never past the ceiling or `min(1.35, --max-speed + 0.1)`. A line already faster than
    the ceiling is not sped up at all: a rushed line is less intelligible than a late one.
    StyleTTS2's `speed` is not linear (1.1 shortens a line by ~7 %, 1.2 by ~17 %, 1.4 garbles), so
    `fit.st_engine_speed` maps the wanted ratio to the engine value, `1 + 1.25 × (ratio − 1)`, capped
    at 1.35 (tts version 6).
  - `fit.place_clips` lets a line run `spill` = 0.5 s past its slot untouched (the next line starts
    late and the timeline catches up at the next gap); only a longer overrun is stretched, to fit
    `avail + spill`, and stretches under 8 % are skipped (`min_stretch` 1.03 → 1.08).
  - For engines that already fit their lines (`st`, `omni`) the mix may re-stretch by at most 1.15
    (`MIX_RESTRETCH`); `ukr` keeps the full `--max-speed`, since the mix is its only fitting. The
    ceiling holds in the mix too: `fit.pace_cap` lowers each line's cap to what keeps it under
    `MAX_RATE`, so a line the engine already voiced at 7.5 syl/s is not stretched again.
  - The mix summary counts a line as "over its slot" only past `slot_end + SPILL`.
  - Fingerprints: tts (st) version 5, mix version 2. Translate is untouched.
- **Consequences:** On the test clip (`st`, `--emotion 0.8`): p10–p90 4.8–8.2 → 4.9–7.4 syl/s,
  rushed lines 3 → 0, lines stretched in the mix 16 → 9 (all ≤ 1.15), slowest line 4.2 → 4.7. The
  price is drift: in continuous speech the dub starts up to ~1 s after the original line and catches
  up at the next pause. Lines far over their syllable budget (the LLM failed to shorten them) now
  spill instead of being rushed; a third shortening pass in translate is the deferred follow-up.

### ADR-029: Pauses between lines and budgets for a natural pace
- **Context:** The `st` dub sounded breathless. The speaker on the test clip pauses a median 0.34 s
  between sentences; the dub had 0.05 s at 25 of 27 joins. Three causes: Parakeet sentence ends run
  into the next sentence, so the pause was inside the slot and budgeted as speaking time
  (`snap_to_speech` ran only for Whisper and subtitles); `set_budgets` assumed every line would be
  sped up 1.2× (`fill = max_speed × 0.96`) while the prompt asks for lines close to `max_syl`, so
  translations were systematically long and the dub drifted ~1 s late; and `place_clips` glued a
  late line to the previous one with `min_gap` 0.05.
- **Decision:**
  - `snap_to_speech` runs for every ASR source (asr version 4).
  - `set_budgets` keeps `PAUSE_RESERVE` 0.3 s of the slot for the pause (never cutting into the
    spoken part of the line) and assumes only 40 % of the allowed speed-up:
    `fill = 1 + (min(max_speed, 1.3) − 1) × 0.4` (1.1 by default). Translate version 14.
  - `place_clips` keeps `BREATH` 0.25 s between a line that overran and the next.
  - The style rule of the prompt names the concessive calque «як би ви не …» → «хоч як ви …».
- **Consequences:** Measured in `tests/pace.py` (pauses, late start). Shorter translations also mean
  fewer stretched lines and less drift; the cost is a one-time re-run of asr → mux for old folders.

### ADR-030: Spectrum match of the dub to the original speaker
- **Context:** Against the separated vocals the StyleTTS2 voice measured +6 dB at 80–160 Hz and
  −3 … −9 dB from 315 Hz to 11.5 kHz: boomy and dull, sitting apart from the background.
- **Decision:** `audio.match_spectrum` compares the long-term spectra of the louder frames of the
  dub and of `vocals.wav` in 1/3-octave bands (80 Hz–10 kHz), clamps the difference to ±6 dB and
  applies it as a zero-phase FIR before loudness matching. Only when the source was separated
  (without separation the reference would contain music). Mix version 3.
- **Consequences:** The dub takes the microphone's tonal balance, not its reverb or noise. The clamp
  keeps the TTS from being pushed into hiss above its own bandwidth.

### ADR-031: One pronunciation per name
- **Context:** The LLM fills the `tts` field of each line on its own, so the same name came out
  differently from line to line: «ел ем студіо», «ель ем студіо», «ел-ем студіо». The roundtrip check
  showed the loose forms slurred (the ASR heard «лмстіо» five times) while textnorm's hyphenated
  letter spelling was heard as «LM Studio» six times out of seven.
- **Decision:** `translate.unify_pronunciations` runs after all translation passes. For every Latin
  term in `uk` it finds the pronunciation inside `tts` (the span between the neighbouring Cyrillic
  words). A term that contains an acronym (`LM`, `MLX`, `API`, `PC`) takes textnorm's spelling in
  every line; any other name that occurs in several lines takes the most frequent LLM spelling.
- **Consequences:** Names sound the same throughout a video. On the test clip 6 lines were changed.
  Replacements within one line are applied right to left, so two names in a line keep their offsets.
  `_clean_tts` also drops an LLM `tts` that contains letters of another script (Gemma occasionally
  emits a CJK character mid-word); the deterministic normalizer then reads the subtitle text.

### ADR-032: Prompt revision for length, spoken style and consistency
- **Context:** On the test clip 23 of 28 lines came back over budget and went through two shortening
  passes that cut facts («Це те саме, що й нижче» lost what to click). Four lines in a row began with
  «Тож», two neighbours began with the same phrase, the brief chose «ти» for a tutorial, and version
  numbers were read «три кома шість». LLMs do not count syllables; they count words reasonably well.
- **Decision:**
  - Every line carries `max_words` (= `max_syl` / 2.4) next to `max_syl`; the length rule says "at
    most max_words, shorter is fine", not "close to max_syl", and gives the order in which to condense.
  - New rules: spoken style (short sentences, verbs instead of genitive chains, no participial
    constructions, spoken connectives) and continuity (no two neighbouring lines starting with the
    same word, no phrase repeated from the previous line, varied connectives). English idiom examples
    moved to `LANG_RULES["en"]`.
  - The brief gets a `style` field (register, humour, how the speaker addresses the viewer), a rule
    for `address` («ви» for an audience, «ти» only between close people; default «ви»), and a `say`
    pronunciation per Latin glossary name, which `unify_pronunciations` uses first (ADR-031).
  - `SHORTEN_SYSTEM` sees the neighbouring lines, the summary and style, the syllable surplus and
    `max_words`, cuts in a fixed order (fillers → repetition → synonyms → rebuild) and never drops
    facts, labels or the object of an instruction; the second pass is told it is the second pass.
    A rewrite is rejected by `translate.lost_facts` when a quoted label, a number or a Latin name of
    the previous version is missing.
  - The `tts` rule spells abbreviations with hyphens and versions digit by digit. Translate version 15.
- **Consequences:** Fewer and safer shortenings; a consistent voice across lines. Measured by the number
  of lines sent to shortening, repeated line starts and a manual read of the 28 lines.

### ADR-033: One pace for the whole dub, pauses that mirror the speaker
- **Context:** Listening to the `st` dub: "drawn-out, then suddenly faster, every sentence an island".
  Measured on the test clip: the pace ran 4.9–6.2 syl/s between lines because `st_speed` only sped
  slow lines up to a floor; pauses were either exactly 0.25 s (12 of 27 joins, the constant breath
  after an overrun) or 0.5–2.7 s of silence where the translation came out 25–30 % shorter than the
  original line (the shortening pass overshot: 26 syllables for a budget of 39); the speaker's own
  pauses are 0–0.6 s with a spread of 0.15.
- **Decision:**
  - `fit.st_speed` targets one pace, `--pace` (5.6 syl/s, ±5 %), in both directions: slow lines are
    sped up, fast lines slowed down (engine value ≥ 0.85, measured: 0.9 lengthens a line by 5 %).
    The slot comes second (never past the pace ceiling); slowing down never makes a line miss its
    slot. `_omni_duration` uses the same pace for OmniVoice. tts versions: st 7, omni 4.
  - `fit.place_clips`: after a line that ran late, the next one starts after the pause the speaker
    made at that point, clamped to 0.2–0.5 s, instead of a constant 0.25 (mix version 4).
  - StyleTTS2 lines are synthesised in order, and each is fitted to the time really left: the same
    `fit.line_start` rule the mix uses tells where the line will start when the previous one ran
    late, so the engine speeds up a little (never past the ceiling) instead of the mix stretching.
  - A translation that would fill less than 80 % of the time the speaker took is spoken at the slow
    edge of the band (pace − 10 %) rather than hurried to the pace (`st_speed(spoken_s=…)`), so the
    hole after it is smaller. tts version 9.
  - Translation: budgets for `st`/`omni` follow the pace (`spoken × pace × 1.05`; with lines fitted
    to the time really left, lines at budget no longer go to the stretcher); the length rule
    asks for 80–100 % of `max_words`; `translate.shorten_ok` rejects a rewrite under 70 % of the
    budget unless the line was over it by more than 30 %; a line that still comes out under 70 % of
    its budget (the model condenses long lines on its own) goes through an expansion pass
    (`EXPAND_SYSTEM`): the model overshoots the budget by 30–50 % more often than not, so a rewrite
    up to 1.4× the budget is kept and trimmed once, and reverted if still over 1.15×
    (`expand_outcome`); a third shortening pass takes the lines still over by 15 % (they are what
    makes the dub drift); two neighbouring lines that begin with the same word (`repeated_starts`)
    are sent to `VARY_SYSTEM`. Translate version 19.
- **Consequences:** On the test clip (`st --emotion`): pace p10–p90 4.9–6.2 → 5.4–7.3 syl/s with the
  median at the pace (5.6), lines stretched in the mix 0, the dub starts at most 0.46 s late (was
  0.97), silence where the speaker still talks 13.3 s → 4.2 s, two gaps over 1 s (were five),
  translation length 0.94 of the original's (p10 0.83, was 0.66). Expressiveness that came from
  pace variation is gone on purpose: the user asked for an even, moderate delivery.

### ADR-034: Stress for StyleTTS2 — function words, letter names, unknown words
- **Context:** 23 of 164 multi-vowel words on the test clip reached the engine without a stress mark,
  so it guessed: pronoun homographs skipped by `HomographFinder` (са́мий/сами́й, сама́, самі́),
  letter-by-letter acronyms («ел-ем», «ем-ел-екс») and words the dictionary does not know
  («двобітну», «відфільтруєте»).
- **Decision:**
  - `HomographFinder(broad=True)` for the `st` engine: function words with two dictionary variants
    are sent to the LLM too (the skip lists exist for OmniVoice, where each mark becomes ARPAbet).
  - `tts.stress_letter_names`: a chain of letter names is stressed on its last letter («ел-е́м»,
    «ем-ел-е́кс», «пі-сі́»), applied in `prepare_st_text` only, so OmniVoice is unchanged.
  - `stress.stress_by_prefix`: a word the dictionary does not know takes the stress of its stem after
    a derivational prefix («відфільтру́єте» ← «фільтру́єте»; «ви-» excluded, it attracts the stress).
  - `stress.BUILTIN_STRESS`: frequent tech names and words outside the dictionary («ха́ґінґ»,
    «двобі́тну», «її́»), merged under the user's dictionary for the acute target only.
  - Homographs the two LLM votes did not settle take the dictionary's first variant (st only), and
    `STRESS_SYSTEM` names the frequent pairs (са́мий/сама́, ро́змір, пра́вильний).
  - A neural accentor (`theodotus/ukrainian-accentor-transformer`, CTranslate2, 42 MB) was evaluated
    as the fallback for the remaining unknown words and deferred; see "Rejected or deferred".
- **Consequences:** Multi-vowel words reaching the engine without a mark: 23 of 164 → 0 of 188 on
  the test clip. The LLM makes more stress choices per video (a few seconds). Roundtrip CER on the
  Ukrainian words is unchanged; the ASR's spelling of «LM Studio» still dominates the raw number.

### ADR-035: Review state follows the translation run; LLM replies are validated in one place
- **Context:** A full code review (2026-10-21) found four ways a run could silently go wrong or die:
  after `--redo translate` (or `--redo asr`) the translate fingerprint is unchanged, so
  `state.review_export` still matched it and `import_review` overwrote the *new* translation with the
  old `review.md`; a well-formed JSON reply of the wrong shape (`{"lines": null}`, a list of strings,
  one object instead of an array, a non-string `uk`) raised in every editing pass; a transport error
  (`TimeoutExpired` from an agent CLI, `OSError`/`HTTPError` from Ollama) escaped `_ask`, which only
  caught `ValueError`; and a brief whose `glossary` was not a list of dicts crashed the stage.
- **Decision:**
  - `run_pipeline` drops `review_export` and `agent_review` from `state.json` whenever the translate
    stage is popped, so a rerun of translate is a new translation: an existing `review.md` is
    reported as stale and not applied, and the next `--review` re-exports it (the old file is kept
    as `review.old.md`). A rerun of the agent review follows the same rule.
  - `translate._reply_items(data, key)` is the only reader of the list an LLM reply holds under
    `lines`/`items`: it drops anything that is not a dict and removes `uk`/`tts` fields that are not
    strings. All seven passes go through it.
  - `_ask` treats an exception from the backend like bad JSON: it is retried with the next
    temperature and reported as `RuntimeError` after the last attempt, except a timeout, which is
    reported at once (a second 900 s wait would most likely time out too).
  - The brief's `glossary` is filtered to dict entries, like `idioms`, `asr_fixes` and `characters`.
- **Consequences:** `--redo translate` works with a `review.md` in the folder. No fingerprint
  changes: valid replies produce the same output as before. Unit tests cover each case.

### ADR-036: Ten medium defects from the 2026-10-21 review
- **Context:** The same review found defects that did not stop a run but produced a wrong result or
  a wrong promise: the offline switch (ADR-022) never engaged for `st`, because `_hf_cached` looked
  for `config.json` and the StyleTTS2 repository ships `config.yml`; a review agent that failed or
  was not installed was recorded as a successful review; `unify_pronunciations` (ADR-031) replaced a
  declined form («на ґітхабі») with the nominative; a digit glued to a letter («M1», «H100») was
  never spoken, and the acronym branch of unify wrote that into every line; `_clean_tts` discarded
  a `tts` with the modifier apostrophe ʼ (U+02BC) and accepted Russian letters; a `UK:`/`TTS:` value
  wrapped onto a second line in `review.md` was cut at the first line; an mp3 with cover art counted
  as a video and was muxed into a one-frame `.mkv`; the kept original track was always tagged
  `eng` / "English (original)"; unsettled homographs took the dictionary's first variant instead of
  the grammar-resolved one, and «both» still marked the word for `st`; and the anglicism pass
  accepted any rewrite after the length passes had run.
- **Decision:**
  - `_hf_cached` checks for a non-empty snapshot directory of the repository, whatever its files are called.
  - `review.run_agent` returns whether the agent ran and exited 0; `agent_review` is recorded only
    then, so the next run tries again (console says so).
  - `unify_pronunciations` treats a spelling that is the canonical one plus up to three letters of
    an ending (or vice versa) as the same name and leaves it alone.
  - `textnorm._NUMBER` only refuses a digit preceded by a digit; a number glued to letters gets a
    space on each side («M1 Pro» → «ем один Про», «H100» → «ейч сто»).
  - `_clean_tts` keeps `'`, `’`, `ʼ` and rejects a `tts` with `ё ы э ъ`.
  - `parse_review` joins the lines that follow a `UK:`/`TTS:` key up to the next key or a blank line.
  - `audio.streams(info, kind)` drops attached pictures; `has_stream` and `mux` use it, so an mp3
    with cover art is audio-only (`.m4a`, no video map).
  - `mux(..., lang=)` tags the original track with the source language (`config.LANG_TAGS`, ISO 639-2,
    `und` otherwise) and titles it "<Language> (original)". `source_lang` enters the mux fingerprint
    only when it is not `en`, so English caches stay valid.
  - `HomographFinder.find`'s `resolved` index travels with each question; `_fallback_marks` uses it
    before the first variant, and a word the LLM answered «both» for (in either vote) is left unmarked.
  - `fix_anglicisms` rejects a rewrite that `lost_facts` flags, or that is longer than the line and
    over `ANGLICISM_CEILING` (1.3) × the budget.
  - Translate version 20 (unify, `_clean_tts`, homograph marks and the anglicism rule change what
    the stage writes); tts, mix and mux follow by the cascade.
- **Consequences:** Offline runs with `st` make no network requests; a failed agent review is visible
  and retried; names keep their case endings; numbers in product names are spoken; Korean and other
  sources get the right track language; podcasts with cover art come out as `.m4a`. One re-translation
  of existing work folders.

### ADR-037: Text and audio deliverables (`--only`)
- **Context:** The user wants, for friends and the community, three things that are not a dubbed
  video: a corrected transcript of the original, the translation as text, and the dub as an audio
  file. `--stop-after translate --text` got close for the translation, but there was no proofread
  transcript (the brief's `asr_fixes` only guided the translator) and no audio-only output.
- **Decision:**
  - One flag, `--only transcript|translation|audio` (`Options.only`), combinable with every other
    option. `cli.default_output` gives `.m4a` for `audio`; text modes never write the video path but
    place their files next to it.
  - `transcript`: the translate stage runs in proofread mode. The brief is built as usual (summary,
    glossary, `asr_fixes`; the shared brief in part mode), then `translate.proofread_units` sends
    the lines in chunks of 20 with three neighbouring lines of context to `PROOFREAD_SYSTEM` in the
    source language: fix misheard words and names, punctuation, sentence boundaries and noise
    fillers; never paraphrase, shorten, merge or split. Replies go through `_ask` and
    `_reply_items`; a correction that is empty or outside 0.5–1.5× the raw word count is rejected.
    The raw line is kept as `text_raw`. The stage writes `units.json`, `brief.json`
    (with `proofread`, the count) and `<src>.srt`, no `uk.srt`. `only=transcript` enters the
    translate fingerprint; the other modes do not, so `translation` and a later full run share one
    translation.
  - `translation`: the pipeline stops after translate. `--review` / `--review-with` run at that
    point (`cli._review_step`, shared with the tts-time review) and the edits land in the files.
  - `audio`: `audio.mux(audio_only=True)` leaves the video stream out; previews and the final
    assembly of a long video do the same.
  - Deliverables are written by `texts.write_texts(only=…)`: `<name>.<src>.txt` + `<name>.<src>.srt`
    for `transcript`; `<name>.uk.srt`, `<name>.uk.txt`, `<name>.<src>.txt`, `<name>.<src>-uk.txt`
    for `translation` (no stress file: that one is for voicing); `<name>.uk.m4a` + `<name>.uk.srt`
    for `audio`. Long videos: `parts.assemble_texts` merges the parts' lines into the master folder
    without concatenating audio.
- **Consequences:** One command per deliverable, the same cache and review loop. The proofread
  costs one LLM pass over the transcript (about a third of a translation).

---

### ADR-038: Linux and Windows with NVIDIA
- **Context:** Friends and the community want to dub on PCs with an NVIDIA card, not only on an Apple
  Silicon Mac. The pipeline was MLX-only (ADR-001). The author has no CUDA machine, so the port had
  to keep the Mac path unchanged, be testable on the Mac through CPU backends, and be verified on a
  rented GPU afterwards.
- **Decision:**
  - ASR seam `uadub/asr.py` with three adapters: `mlx` (parakeet-mlx / mlx-whisper, unchanged),
    `onnx` (onnx-asr, `nemo-parakeet-tdt-0.6b-v3`; its files are copied to `~/.cache/uadub/onnx`
    because onnxruntime refuses the symlinked Hugging Face cache) and `ctranslate` (faster-whisper
    `large-v3-turbo`). `choose_asr_backend`: auto gives `mlx` on Apple Silicon with MLX installed,
    otherwise `onnx` for English and `ctranslate` for other languages. `--asr-backend` overrides it.
    `asr_backend` enters the asr fingerprint only when it is not `mlx`, so Mac caches survive.
  - `device.py`: one choice for PyTorch stages (`--device`, `UADUB_DEVICE`; cuda, then mps, then cpu).
    ukrainian-tts stays on CPU on Macs.
  - LLM: Ollama is the default off the Mac. `OLLAMA_SMALL = gemma3:12b` under 18 GB of VRAM,
    `OLLAMA_LARGE = gemma4:26b-a4b` (the Gemma 4 26B-A4B the Mac uses) from 18 GB; VRAM comes from
    `nvidia-smi`. Ollama failures give clear Ukrainian messages.
  - `uadub --doctor` prints the machine, backends, Ollama and ffmpeg, and what is missing.
  - Packaging: extras `mac`, `cpu`, `cuda`; MLX packages sit behind
    `sys_platform == 'darwin' and platform_machine == 'arm64'`; `av<17` with faster-whisper. The
    PyTorch CUDA index (`cu128`) is set in `[tool.uv.sources]` for dev installs; `install.sh` and
    `install.ps1` pass `--torch-backend auto|cpu` and `--overrides` (numpy>=2.0) themselves, because
    `uv tool install` ignores `[tool.uv]`. The scripts install uv, `uadub[cuda]`, Ollama and the
    models, then run `--doctor`.
  - Windows: clipboard through `clip`, editor `notepad`, UTF-8 console and `PYTHONUTF8=1` for stage
    children.
  - Verification ladder: (1) CPU backends on the Mac (below); (2) the Linux container check
    `tests/linux_cpu_check.sh`; (3) a rented CUDA GPU (Task 13); (4) Windows by users.
  - Fingerprints of translate, tts, mix and mux are unchanged.
- **Measured** (clip `examples/ab/clip.mp4`, English, 2 minutes, Mac M1 Pro, 2026-10-22; ONNX
  Parakeet on CPU with `UADUB_DEVICE=cpu --device cpu`, translation by Claude `claude-fable-5-1`,
  `--voice st`):

  | | MLX path (two Mac runs, 2026-10-21) | ONNX on CPU |
  |---|---|---|
  | ASR sentences / words | 32 / 500 | 32 / 499 |
  | ASR time | n/a (cached) | 17.1 s (20.6 s in an earlier run) |
  | Stage times | n/a (not recorded) | extract 0.3 s, separate 122.8 s, asr 17.1 s, translate 296.7 s, tts 87.5 s, mix 1.9 s |
  | Round-trip CER / WER | 0.040 and 0.042 / 0.120 and 0.148 | 0.056 / 0.164 |
  | Pace median (syl/s), p10–p90 | 5.5 and 5.6; 5.3–6.3 and 5.2–6.3 | 5.6, 5.1–6.3 |
  | Drawn-out / rushed lines | n/a (not recorded) | 2 / 0 |
  | Lines stretched in the mix | 0 | 0 |

  The CER is 0.015 above the Mac run, inside the ±0.02 target; the transcripts differ by one word
  and the translation was a fresh cloud run, so part of the gap is translator variance. Other
  checks: faster-whisper large-v3-turbo int8 on CPU on the Korean sample
  (`examples/korean/drama.ko.mp4`) took 24.6 s and gave 13 sentences against 16 with MLX Whisper,
  the first three sentences and five start times identical. The CoreML execution provider ran out
  of memory on Parakeet v3 (M1 Pro), so ONNX on the Mac uses CPU. Not measured yet: the install scripts, the Linux
  container check (`tests/linux_cpu_check.sh`, disk was full) and any CUDA run (Task 13); the CUDA
  speed and quality numbers are to be added to this ADR after Task 13.
- **Consequences:** One platform matrix (§2.3). The Mac path is unchanged: same backends, same
  fingerprints, caches survive. Windows is verified by users, not by us. The pure-logic parts
  (backend choice, VRAM choice, command building) are unit-tested; backend behaviour is verified
  by the runs above. AMD cards and Intel Macs remain unsupported.

### ADR-039: The web editor is a window onto the review files
- **Context:** The review loop works through a text editor or an agent (ADR-014, ADR-015). Checking
  a dub needs ears and eyes at the same moment: hear the line, see its text, fix the stress, hear it
  again. The user asked for a local web interface: a player, the track in short pieces, editing of
  the transcript, the translation and the stress, and playing and editing it in parts. Design:
  `docs/superpowers/specs/2026-12-23-web-editor-design.md`.
- **Decision:**
  - `uadub <video> --web` serves one work folder on `127.0.0.1`. The editor adds no second source of
    truth: an edit is written into `review.md` (`review.set_line`, one block replaced, every other
    byte kept) and into `stress.txt`, the files `--review` already uses. `units.json` is only read.
    The CLI stays the engine: «Застосувати» is the child process `python -m uadub.cli --rerun
    <workdir>` (hidden flag: the saved `options.json`, no review flags, so no pause), and the stage
    fingerprints decide what is redone, as after a hand edit.
  - A save also updates the line's entry in `.review-export.json`. `import_review` drops a `TTS:`
    that was left unchanged under a rewritten `UK:`; the editor sets both fields on purpose, so the
    import must take them as they are. When the translation changes under a `TTS:` that was the
    translation with stress marks, the marks of the words that stay are carried
    (`review.carry_marks`); a `TTS:` that was a respelling is kept and the user is told to check it.
  - Every save carries the texts it started from. If `review.md` holds something else (a hand edit,
    an agent), nothing is written and the page shows both versions (HTTP 409).
  - Opening the editor on a run that never paused for review exports `review.md` and `stress.txt`.
    Both are part of the tts fingerprint, so the export alone would re-voice everything. A dub that
    was current before the export keeps a current fingerprint (`web.project.ensure_review`): the
    export writes the texts of `units.json`, and importing them back changes nothing that is voiced.
  - Stress row: for StyleTTS2 the server holds one `Stressifier` (dictionary and Stanza tagger, the
    same the export in the CLI's main process loads) and shows every word as it will be read; for
    the other voices, and without the dictionary, it shows the user's marks and dictionary words
    (`StressFixer`, no model). `stress.variants` gives the dictionary's readings as data (the text
    of `--stress-lookup` is rendered from it). A fix goes to the line (`+` in `TTS:`), to the video
    (`<work>/stress.txt`; in a long video to the parts that say the word, because an entry re-voices
    a part) or to all videos (`~/.config/uadub/stress.txt`).
  - Media: the input is played as it is when browsers can play it (H.264 8-bit, VP9 or AV1 in
    MP4/WebM with AAC, MP3 or Opus; plain audio formats); otherwise a 480p H.264 proxy with a
    keyframe every second is made once in `<work>/web/`. The dub is the part's `mix.wav`, or
    `dub.flac` for a finished part of a long video, played by a second audio element that follows
    the video's clock (a jump for gaps above 150 ms, otherwise up to 8 % faster or slower).
  - One job at a time (the apply run or the proxy), a child in its own process group
    (`start_new_session`; `CREATE_NEW_PROCESS_GROUP` and `taskkill /T` on Windows), so a cancel also
    ends the stage subprocesses. Its output is kept as numbered lines and polled by the page;
    carriage-return progress replaces itself.
  - Access: bound to `127.0.0.1`; a random key in the printed address sets an `HttpOnly`,
    `SameSite=Strict` cookie that every `/api` and `/media` request needs; requests with a foreign
    `Host` are refused (DNS rebinding); files are served by role, never by a path from the request;
    the page inserts texts as text and runs under `default-src 'self'`.
  - Server: Starlette and uvicorn, in the optional extra `web` (FastAPI would add pydantic for
    nothing). The page is plain ES modules with no third-party code and no build step, shipped in
    the package.
- **Rejected:** a database or a project file of the editor's own (two sources of truth, and agents
  and the terminal would not see the edits); writing `units.json` from the server (the pipeline
  rewrites it; a race); running stages inside the server process (the one-heavy-model rule, ADR-002);
  a desktop shell (Electron, Tauri) for a tool that already has a terminal.
- **Measured:** no model runs in this milestone, so there are no CER or pace numbers. Verified on a
  synthetic work folder (`tests/make_web_fixture.py`: a test-pattern video, beeps for speech, a stub
  in place of the pipeline) in headless Chrome 159: after the switch to the dub the two clocks
  stayed within 6 ms of each other over 5 s; a line played alone stopped within 20 ms of its end;
  the 480p proxy of a 50-second HEVC/Matroska input took 4 s. `--rerun` on that folder skipped all
  seven stages when nothing was edited and, after an edit, imported it and started the tts stage
  (which stopped there: the test machine had no PyTorch and no models).
  Not verified: a real apply run with models, the stress row and the dictionary variants with the
  dictionary installed, Safari and Firefox, Windows.
- **Consequences:** Hand edits, agents and the browser work on the same files in any order. An apply
  re-voices every line of an edited part (the tts stage has no per-line cache yet); after a failed
  or cancelled apply the "edited" marks are gone because the texts were already imported, and only
  the header says that changes are not applied. Next milestones: a resident voice process to hear
  one edited line (M1b), per-clip keys so that only changed lines are voiced (M2), source editing
  with re-translation of selected lines (M3), the configurator (M4), the production player (M5).

### ADR-040: Cloud mode on OpenRouter — opt-in backends for recognition, translation and voice
- **Context:** The local install is about 25 GB of models plus PyTorch. The user asked whether uadub
  can work without it, through OpenRouter, and whether «Застосувати» in the web editor (ADR-039)
  can then run on a machine with no models. A probe on 2026-12-23 measured the service before any
  code was written (numbers under Evidence).
- **Decision:**
  1. **One client.** `openrouter.py` uses only the standard library: chat, speech and
     transcription calls, retries with a growing pause on busy and rate-limit answers, error texts
     in Ukrainian. The key comes from `OPENROUTER_API_KEY` or `~/.config/uadub/openrouter.key`
     (looked up at call time), and is never printed, logged or written. Requests carry no header
     that names the user or the project.
  2. **Three backends behind the existing seams,** each opt-in by itself:
     `--asr-backend openrouter` (`asr.py`), `--llm openrouter:<model>` (`OpenRouterLLM` in
     `llm.py`), and the voices `openrouter[:name]`, `duo:openrouter[:male,female]`,
     `openrouter:<model>@<voice>` (`CloudEngine` in `tts.py`, engine `"cloud"`).
  3. **`--cloud` is a preset, not a mode.** It fills the three options the user did not set and
     implies `--no-separate`. There is no new `Options` field, so saved options, `--rerun` and the
     editor work unchanged.
  4. **Recognition.** The 16 kHz mono track goes as FLAC in pieces of at most 240 s, cut in the
     quietest 0.3 s of a piece's last 20 s, four requests at a time; word times are shifted by the
     piece's start. Parakeet in the cloud reports a word's end as the start of its last token (46 of
     94 words had no length), so when more than 20 % of the words are zero-length a word ends where
     the next one starts, at most 0.6 s later; `snap_to_speech` then tightens every line as for
     the other backends. Whisper answers pass the same silence and sign-off filter as local Whisper.
  5. **Voice.** The text is prepared by the same function as for StyleTTS2 (`prepare_st_text`), so
     the editor's stress row shows what is sent: the user's marks and dictionary words as acute
     accents, and a mark on every word when the stress dictionary is installed. That function also
     simplifies punctuation for StyleTTS2 (a spaced dash becomes a colon, quotes are dropped); the
     cloud voice gets the same simplified text. Natural takes
     are requested four at a time; the fit then walks the lines in order (ADR-028, ADR-033) and asks
     for a second take at the model's own `speed`, whose range comes from the public catalogue and
     is capped as for StyleTTS2. A model without `speed` keeps its take.
  6. **Per-line cache.** Every take is kept as `<work>/tts-cache/<sha1(model, voice, speed,
     text)>.flac` and the folder is pruned to what the last run used. A rerun or an apply asks the
     cloud only for the lines that changed: the first half of M2 from ADR-039, for this voice only.
  7. **Warning and cost.** `_run` checks the key before any stage and prints what this run sends
     (recognition and translation that are already done are not named); each stage prints its
     requests and the cost OpenRouter reported.
  8. **Stress wording.** Where the code asks "does this voice take a mark for every word" the
     cloud engine is treated like `st` (homograph step, stress row of the editor, text export,
     review texts); without the dictionary the review file uses the plain `+` wording of `ukr`.
  9. **Light install.** `requirements-cloud.txt` with `uv pip install --no-deps -e .` gives a
     107 MB environment without PyTorch. Speaker pitch (ADR-005) falls back to a numpy
     autocorrelation when librosa is missing, so gender and `duo:openrouter` work there.
- **Alternatives:**
  - *An OpenAI-compatible SDK as a dependency:* not needed for three JSON calls.
  - *ElevenLabs v3 as the default voice:* it followed stress marks 8 of 8, but ignored `speed`
    (1.03× shorter at 1.2) and costs four times as much; available as `openrouter:<model>@<voice>`.
  - *Heavy packages moved out of the base dependencies into an extra:* the clean packaging answer,
    deferred because it changes every install path and needs the Linux container check.
  - *Guessing the speed before the first take, to halve the voice cost:* deferred; it would make
    the pace less exact. Measured: 1.6–1.7 requests per line.
- **Evidence** (2026-12-23, an environment without PyTorch and without models):
  - Probe. Parakeet on 32.9 s of English: CER 0.000 / WER 0.000 against the script, 1.5 s.
    Translation through `translate_units`: 8 lines in, 8 out, 3 calls, 14 s. Seven speech models
    read a Ukrainian passage with round-trip CER 0.000, plain and with an acute on every word.
    Stress (8 two-syllable words, the mark on either vowel, 3 takes each; "follows" = every take
    apart and at least 8 dB between the two placings): ElevenLabs v3 8/8, Inworld TTS-2 6/8 (8/8 in
    the right direction), MiniMax 3/8, ElevenLabs Multilingual v2 2/8, Fish 2/8, Gemini 1/8.
    Speed 1.2: Inworld 1.19× shorter, ElevenLabs v3 1.03×.
  - `uadub --cloud` on the `tests/make_sample.sh` clip (53.8 s): 34 s, 1 + 4 + 17 requests, about
    $0.027 (voice 92 %). Pace: median 5.7 syl/s, p10–p90 5.5–7.1, no drawn-out or rushed line,
    none stretched in the mix, 2 of 10 past their slot. The voiced lines re-transcribed with
    `openai/whisper-large-v3` on OpenRouter: CER 0.017 / WER 0.061 (voice only, and another
    recogniser than `tests/roundtrip.py`, so not comparable with the rows of section 6).
  - Recognition of 5.4 minutes (six copies of the clip): 2 requests, 5.2 s, $0.0054, 852 words in
    order, the six copies word for word equal, also across the cut at 228.85 s.
  - Editor (headless Chrome): one line edited and one stress set, then apply: 7 s, 3 new requests,
    13 takes from the cache, only those two clips changed, the new dub played in the page.
  - `duo:openrouter` on a man/woman clip: gender 6 of 6 by the numpy pitch, the woman's lines in
    the female voice (184–238 Hz against 97–140 Hz), feminine grammar in her translation.
  - Part mode: a 161.5 s video with `--part-minutes 1`: 2 parts, output and input durations equal
    within 0.0003 s.
  - Not verified: anything by ear (stress, naturalness); the cloud voice with a mark on every word
    (the stress dictionary was not installed); cloud recognition of languages other than English
    and Ukrainian; `tests/roundtrip.py` (needs local Parakeet); `tests/linux_cpu_check.sh` (Docker
    was not running; `pyproject.toml` is unchanged by this ADR); Windows.
- **Consequences:** uadub has a path where nothing is local, so NFR-1 holds for the default only.
  A run costs money: about $2 per hour of video with the default models. Exact stress stays with
  StyleTTS2. The cloud voice depends on a third party whose models, voices and prices can change;
  the defaults are constants in `config.py` and the model's voices, formats and speed range are
  read from the catalogue at run time. The second take per line costs about 1.6× the characters.

---

## 5. Rejected or deferred alternatives

| Alternative | Why not (yet) |
|---|---|
| Stress via "rules" in the prompt | Ukrainian stress is lexical; the dictionary plus lookup is more reliable (ADR-016) |
| ARPAbet for every OmniVoice word | Adds an English accent; restricted to homographs and user words (ADR-013) |
| Batch OmniVoice synthesis | Slower on MPS because of padding; batch = 1 |
| Cross-language `clone` for dramas | Strong accent (CER 0.33); `duo` / `duo:st` recommended |
| Contextual ByT5 stress model (lang-uk ukrainian-tts-preprocessing, 92.5 % word accuracy) | Researched as a reference; dictionary + Stanza + LLM homographs chosen instead |
| Higgs TTS with emotion tags | Heavy; better suited to the RTX desktop; not integrated |
| Neural accentor `theodotus/ukrainian-accentor-transformer` as the fallback for unknown words | Evaluated (CTranslate2, 42 MB, ~17 ms per word): 14/20 on a word list, two stresses on «розмір»/«правильний»/«сама», no stress on loanwords («студіо»), loops on isolated short words without a decode cap. Dictionary + prefixes + `BUILTIN_STRESS` cover the test clip; revisit if unknown words stay frequent on other material |
| Third shortening pass for lines far over budget | Would bump translate (minutes per video); ADR-028 lets such lines spill instead of rushing them, measure first |
| Online stress dictionaries (goroh, r2u) | Breaks offline; licensing |
| Lip-sync, multi-speaker diarization | Out of scope for now |

---

## 6. Quality evidence

| Check | Result |
|---|---|
| English sample, round trip | WER ~0.10–0.12 |
| OmniVoice clip after the pacing fix | CER 0.067 / WER 0.125; 0 drawn-out lines |
| StyleTTS2 clip | CER 0.069–0.075; stresses verified |
| StyleTTS2 voice scan | 30/31 voices CER 0.000 on a test sentence |
| Korean `duo` / `duo:st --emotion` | CER 0.023 / 0.011; pitch gender 16/16 |
| `--emotion` pitch range | 4.6 → 6.7 semitones (original 6.9) |
| Cloud mode (`--cloud`, ADR-040), sample clip | pace median 5.7 syl/s, 0 drawn-out lines; voiced lines re-transcribed in the cloud: CER 0.017 / WER 0.061; 34 s and about $0.027 for 54 s of video |
| Unit tests | 164 in `tests/test_logic.py`; last run (2026-12-23, an environment without PyTorch): 161 passed, the 3 that import torch failed on the import |

Tools: `tests/roundtrip.py` (intelligibility), `tests/pace.py` (syl/s), and sample generators for EN/KO.

---

## 7. CLI reference (summary)

| Option | Meaning |
|---|---|
| `--voice` | `st`, `st:<name>`, `duo:st[:m,f]`, `clone`, `clone:file`, `omni:<desc>`, `duo`, presets, `duo:a,b`; cloud (ADR-040): `openrouter[:name]`, `duo:openrouter[:m,f]`, `openrouter:<model>@<voice>` |
| `--emotion [K]` | StyleTTS2 takes the original intonation (0–1, default 0.6; fades on short lines) |
| `--pace X` | one pace for the whole dub, syllables per second (5.6, ADR-033) |
| `--from LANG`, `--subs FILE`, `--subs-lang LANG` | source language / existing subtitles |
| `--llm M` | MLX model, `ollama:<m>`, `claude|opencode|codex|gemini[:model]`, or `openrouter:<model>` (env `UADUB_LLM`) |
| `--cloud` | preset for the three OpenRouter backends plus `--no-separate`; needs `OPENROUTER_API_KEY` or `~/.config/uadub/openrouter.key` (ADR-040) |
| `--review`, `--review-with H[:M]`, `--redo review` | human pause / agent review (env `UADUB_REVIEW_WITH`) |
| `--web` | browser editor of a translated work folder: player, texts, stress, apply (ADR-039; env `UADUB_WEB_PORT`) |
| `--text` | `.txt` transcript, translation, stressed text, bilingual |
| `--only transcript\|translation\|audio` | only the proofread original, only the translation (text) or only the dub as `.m4a` (ADR-037) |
| `--stress auto|dict|off`, `--stress-dict F`, `--stress-lookup W…` | stress control and dictionary lookup |
| `--glossary F`, `--gender m/f` | terminology, grammar gender |
| `--domain [FIELD]` | specialist translation for the detected or given field (ADR-026) |
| `--part-minutes N`, `--keep-parts` | long videos in parts (ADR-027) |
| `--no-separate`, `--fast`, `--duck DB`, `--max-speed X`, `--steps N` | audio and pacing |
| `--drop-original`, `-o`, `--workdir`, `--redo STAGE`, `--stop-after STAGE` | output and pipeline control |
| `--asr-backend auto\|mlx\|onnx\|ctranslate\|openrouter` | speech recognition backend; auto: MLX on Apple Silicon, otherwise onnx (English) or ctranslate (ADR-038); `openrouter` is the cloud one and is never picked by auto (ADR-040) |
| `--doctor` | print the machine, backends and what is missing |
| `--prefetch [--all]`, `--list-voices` | setup |

---

## 8. Open items and ideas

- Measure the actual peak RAM per stage and publish the numbers in the README (currently estimates).
- Some StyleTTS2 lines with brand names run at ~4.2–4.4 syl/s.
- Decimal numbers in versions ("3.6" → «три шість») could be spoken as «три крапка шість».
- An agent may edit read-only `НАГОЛОСИ:` lines; this is harmless (ignored) but could be warned about.
- Possible: speaker diarization for more than two voices, and Higgs TTS emotion control.
- Web editor (ADR-039): run a real apply with models and check the stress row with the dictionary
  installed; then M1b (hear one edited line), M2 (voice only changed lines), M3 (edit the source and
  re-translate selected lines), M4 (configurator), M5 (production player). The install scripts do
  not add the `web` extra yet.
- Cloud mode (ADR-040): listen to the cloud voice with a stress mark on every word and decide
  whether that stays the default; check cloud recognition on Korean and Japanese; a light install
  from the install scripts (today it is `requirements-cloud.txt` by hand); the take cache for the
  local voices as well; a text preparation of its own for the cloud voice, which keeps dashes and
  quotes.
