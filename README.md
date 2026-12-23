# uadub — local AI dubbing into Ukrainian

**English** · [Українська](README.uk.md)

One command: an English (or Korean, Japanese, …) video goes in, the same video comes out with a
Ukrainian voice track, the original music and background preserved, and Ukrainian subtitles.
Everything runs **offline on an Apple Silicon Mac or a Linux/Windows PC with NVIDIA** (tested on a MacBook Pro M1 Pro, 32 GB; the PC path is described in [Linux and Windows with NVIDIA](#linux-and-windows-with-nvidia)).
If you would rather not download 25 GB of models, the opt-in [cloud mode](#cloud-mode-without-local-models---cloud) does the same job through OpenRouter.

```bash
uadub lecture.mp4 --voice st          # → lecture.uk.mp4 + lecture.uk.srt
```

## Contents

- [Install](#install)
- [Linux and Windows with NVIDIA](#linux-and-windows-with-nvidia)
- [Cloud mode without local models (`--cloud`)](#cloud-mode-without-local-models---cloud)
- [Quick start](#quick-start)
- [Choosing a voice](#choosing-a-voice)
- [Reviewing the script before voicing (`--review`)](#reviewing-the-script-before-voicing---review)
- [Editing in the browser (`--web`)](#editing-in-the-browser---web)
- [Translation quality](#translation-quality)
- [Only the text or only the audio (`--only`)](#only-the-text-or-only-the-audio---only)
- [Word stress](#word-stress)
- [Korean, other languages and subtitles](#korean-other-languages-and-subtitles)
- [All options](#all-options)
- [How it works](#how-it-works)
- [Performance and quality](#performance-and-quality)
- [Limitations](#limitations)
- [Project layout](#project-layout)
- [Credits and licences](#credits-and-licences)

## Install

```bash
brew install ffmpeg
git clone <this repo> ~/Documents/pet_project/uadub && cd ~/Documents/pet_project/uadub
uv venv --python 3.12 && uv pip install -e ".[mac,cpu,web,dev]"
ln -sf "$PWD/.venv/bin/uadub" ~/.local/bin/uadub     # make `uadub` available everywhere
uadub --prefetch --all                               # download every model once (~25 GB)
```

After the prefetch nothing touches the network: when all models are cached uadub sets
`HF_HUB_OFFLINE=1` by itself. Python 3.12, macOS 14+, about 25 GB of disk for models.

To install the tool without cloning the repo (`uv tool install` ignores the repo's `[tool.uv]` section, so pass the numpy override yourself):

```bash
printf 'numpy>=2.0\n' > /tmp/uadub-overrides.txt
uv tool install --overrides /tmp/uadub-overrides.txt "uadub[mac] @ git+https://github.com/Ivlad003/uadub.git"
```

The `[mac]` extra carries `audio-separator[cpu]` (the CPU ONNX Runtime the separator needs); the MLX packages come
from platform markers in the main dependencies. The `[web]` extra adds the two small packages of the
[browser editor](#editing-in-the-browser---web).

## Linux and Windows with NVIDIA

uadub also runs on a PC with an NVIDIA card (8 GB VRAM or more). One command installs everything:

```bash
# Linux
curl -LsSf https://raw.githubusercontent.com/Ivlad003/uadub/main/install.sh | bash
# Windows (PowerShell)
irm https://raw.githubusercontent.com/Ivlad003/uadub/main/install.ps1 | iex
```

The scripts land on `main` with the next release; until then they are on the `cuda-port` branch.

The script installs uv, `uadub[cuda]`, Ollama and the models, then runs `uadub --doctor`. On these
platforms speech recognition uses Parakeet v3 through ONNX Runtime (English) and Whisper
large-v3-turbo through CTranslate2 (other languages); the translator is a local Ollama model chosen
by your card's memory:

| VRAM | Translator |
|---|---|
| under 18 GB | `ollama:gemma3:12b` |
| 18 GB and more | `ollama:gemma4:26b-a4b` |

`--llm ollama:<model>` or `UADUB_LLM` override it; `--llm claude:…` is the fast cloud alternative.
`uadub --doctor` prints what is installed and what is missing; paste its output when asking for help.
Without an NVIDIA card the same install works with `uadub[cpu]` (slow). What is verified: Mac: full
pipeline; Linux: the CPU backends (ONNX Parakeet, faster-whisper) are verified on the Mac, while the
install scripts, the Linux container check and CUDA runs are pending (a rented GPU); Windows: by users. Known limits: AMD cards and Intel Macs are not supported.

## Cloud mode without local models (`--cloud`)

By default uadub never touches the network. `--cloud` is the opposite trade: nothing is downloaded
(no 25 GB of models, no PyTorch) and the three heavy steps run on [OpenRouter](https://openrouter.ai)
with your own key. It is **not offline and it is paid**.

| Step | Model on OpenRouter (default) | Switch for this step alone |
|---|---|---|
| Speech recognition | `nvidia/parakeet-tdt-0.6b-v3` for English, `openai/whisper-large-v3` for other languages | `--asr-backend openrouter` |
| Translation | `google/gemma-4-26b-a4b-it`, the same model family as the local default | `--llm openrouter:<model>` |
| Voice | `inworld/inworld-tts-2` with eight Ukrainian voices | `--voice openrouter`, `openrouter:<name>`, `duo:openrouter` |

```bash
export OPENROUTER_API_KEY=sk-or-…                  # or one line in ~/.config/uadub/openrouter.key
uadub video.mp4 --cloud                            # → video.uk.mp4, voice Dmytro
uadub video.mp4 --cloud --voice openrouter:Oksana  # see --list-voices
uadub video.mp4 --cloud --voice duo:openrouter     # male/female per line
uadub video.mp4 --web                              # edit lines and apply from the browser
```

A light install is enough for this mode (about 110 MB, 19 packages):

```bash
brew install ffmpeg
git clone <this repo> && cd uadub
uv venv --python 3.12
uv pip install --no-deps -e .
uv pip install -r requirements-cloud.txt
```

- **What leaves the machine.** Before it starts, uadub prints what this run sends to openrouter.ai:
  the sound of the video (recognition), its text (translation), the Ukrainian text (voicing). Each
  stage prints the cost OpenRouter reported. The key is read from `OPENROUTER_API_KEY` or
  `~/.config/uadub/openrouter.key`, is never printed, and the requests carry no name of you or of
  the project. `uadub --doctor` says whether a key is found.
- **Cost and time.** A 54-second test clip took 34 s and about $0.03; that is roughly $2 per hour of
  video, almost all of it the voice. Recognition of 5.4 minutes of speech took 5 s and $0.005.
- **The original sound stays under the voice.** `--cloud` implies `--no-separate` (voice-over
  style), because separating a voice from music needs a local model.
- **Stress.** The cloud voice receives stress as acute accents. In the light install only your own
  `+` marks and `stress.txt` words are sent and the voice stresses the rest itself. In the full
  install the dictionary marks every word, as for StyleTTS2. Inworld TTS-2 moved the stress to the
  marked vowel in 6 of 8 two-syllable test words, and toward it in all 8; `--voice st` remains the
  choice when stress must be exact.
- **Every line is voiced once.** Takes are kept in `<work>/tts-cache`, so a rerun, or «Застосувати»
  in the [browser editor](#editing-in-the-browser---web), asks the cloud only for the lines that
  changed: after editing 2 of 10 lines the apply made 3 requests and took 7 s.
- **Mixing with local models** works in any combination, for example cloud translation with the
  local voice: `uadub video.mp4 --voice st --llm openrouter:google/gemma-4-26b-a4b-it`.
- **Another speech model:** `--voice "openrouter:<model>@<voice>"`. An unknown voice name is
  answered with the model's list. Models differ in how well they follow stress marks (ElevenLabs v3
  8 of 8 in the same test, but it barely follows the speed setting; MiniMax 3 of 8; Gemini 1 of 8).
- Videos over 45 minutes are cut into parts as usual; recognition sends the audio in pieces of up to
  4 minutes, cut in pauses.

## Quick start

```bash
uadub video.mp4 --voice st                     # accurate Ukrainian stress, no cloning
uadub video.mp4 --voice clone                  # the original speaker's voice (stress may be off)
uadub video.mp4 --voice st --emotion           # …with the intonation of the original lines
uadub video.mp4 --voice st --review            # pause before voicing to check the translation
uadub drama.mkv --from ko --voice duo:st       # Korean drama: male and female lines, two voices
uadub talk.mp4 --voice st --domain             # for specialists: field jargon, UI labels as on screen
uadub lecture.mp4 --voice st                   # over 45 min: dubbed in parts cut at pauses
uadub --list-voices                            # every available voice
```

The result is `video.uk.mp4` next to the input: the video stream is copied without re-encoding,
audio track 1 is Ukrainian (default), track 2 is the original (`--drop-original` removes it), plus
embedded Ukrainian subtitles and a separate `video.uk.srt`. Audio-only files work too (→ `.m4a`).

All intermediate files live in `video.uadub/` next to the video. Running the same command again
skips finished stages and redoes only what your changed options affect — e.g. switching `--voice`
re-voices the lines without recognising or translating them again.

## Choosing a voice

There are two kinds of voices. Pick by what matters more for the video:

| | **Accurate stress** — StyleTTS2-ukrainian | **Cloning** — OmniVoice |
|---|---|---|
| Option | `st`, `st:<name>`, `duo:st` | `clone`, `clone:sample.wav`, `"omni:<description>"`, `duo` |
| Word stress | every word stressed from a 2.9-million-form dictionary with grammatical context; homographs chosen by the LLM; your own fixes with `+` | sometimes wrong; the model ignores stress marks |
| Voices | 31 native Ukrainian voices (13 male, 17 female, 1 child) | the original speaker, your sample, or a voice designed from a description |
| Speed on M1 Pro | ~0.2 s per second of speech | ~1–1.5 s per second of speech |
| Licence | MIT | code Apache-2.0, weights non-commercial |

```bash
uadub video.mp4 --voice st                        # default male StyleTTS2 voice
uadub video.mp4 --voice "st:Марта Мольфар"         # any of the 31 voices (prefix works: st:марта)
uadub video.mp4 --voice duo:st                    # male/female per line, detected from voice pitch
uadub video.mp4 --voice clone                     # each line in its own speaker's voice
uadub video.mp4 --voice clone:announcer.wav       # your 5–15 s sample (a Ukrainian voice → no accent)
uadub video.mp4 --voice "omni:female, young adult" --steps 32
uadub video.mp4 --voice duo                       # two OmniVoice voices, male/female per line
uadub video.mp4 --voice openrouter:Oksana         # a cloud voice, not offline (see the cloud mode)
```

### Intonation of the original (`--emotion`)

StyleTTS2 voices read evenly, like a newsreader. Add `--emotion` and each line keeps the chosen Ukrainian
voice's timbre but takes its intonation from the original line: rises and falls, energy, pace.
It works because StyleTTS2 stores *who speaks* (timbre) and *how* (prosody) in separate halves of
its style vector. uadub takes the prosody half from the original line's voice, cut out of the
separated vocal track.

```bash
uadub video.mp4 --voice st --emotion          # strength 0.6, softer on short lines
uadub video.mp4 --voice st --emotion 1.0      # 0…1; more = closer to the original's manner
uadub drama.mkv --from ko --voice duo:st --emotion
```

On the test clip the pitch range of the dub grew from 4.6 to 6.7 semitones (the original speaker has
6.9) with the same intelligibility. Lines spoken by the opposite sex to the voice keep the plain
style, because a man's voice with a woman's pitch contour sounds wrong. OmniVoice `clone` copies
intonation anyway, so the flag is only for `st` voices.

There are also fast but robotic preset voices from `ukrainian-tts`: `dmytro` (the default),
`oleksa`, `mykyta`, `tetiana`, `lada`, and `duo:dmytro,tetiana`.

## Reviewing the script before voicing (`--review`)

`uadub video.mp4 --voice st --review` translates, places stress and then **pauses** before voicing.
The terminal shows clickable paths to every file, the editing rules, and ready-made commands for
an AI agent. The work folder now contains:

| File | What it is |
|---|---|
| `review.md` | the script: one block per line |
| `en.srt` (or `ko.srt` …) | the original transcript with timings |
| `stress.txt` | stress dictionary for this video |
| `AGENTS.md` | instructions for Claude Code / opencode |

A block in `review.md`:

```
## 0013  00:41.8–00:44.2 · чол. голос · слот 2.4 с · складів 12/13   ← do not edit
EN:  There's two ways to download a model from this page.            ← do not edit
UK:  Є два способи завантажити модель.                               ← translation = subtitles
TTS:                                                                ← how to read it; empty = as UK
НАГОЛОСИ: Є два сп+особи завант+ажити мод+ель.                      ← how StyleTTS2 will stress it
```

Edit `UK:` and `TTS:` by hand, or let an agent do it. Then press Enter in the uadub window and voicing
continues with your edits. Keys at the pause:

| Key | Action |
|---|---|
| Enter | voice the script with your edits |
| `o` | open `review.md` in `$EDITOR` (or the default text editor) |
| `s` | open this video's `stress.txt` |
| `c` | copy the Claude Code command to the clipboard |
| `q` | quit; run the same command later to continue |

### Automatic review by an agent (`--review-with`)

An AI agent can review the script on its own before voicing. The format is `harness[:model]`:

```bash
uadub video.mp4 --voice st --review-with claude                     # Claude Code, default model
uadub video.mp4 --voice st --review-with claude:sonnet              # Claude Code with a chosen model
uadub video.mp4 --voice st --review-with opencode:anthropic/claude-sonnet-4-5   # opencode: provider/model
uadub video.mp4 --voice st --review-with opencode:ollama/qwen3:8b   # fully local via Ollama
uadub video.mp4 --voice st --review-with codex:gpt-5                # Codex CLI
uadub video.mp4 --voice st --review-with gemini:gemini-2.5-pro      # Gemini CLI
uadub video.mp4 --voice st --review-with claude --review            # agent first, then pause for you
```

- Without `--review` the agent edits the script and voicing starts right away. With `--review` you get the
  usual pause afterwards to check its edits.
- The agent may only edit `review.md` and `stress.txt` in the work folder and run `uadub --stress-lookup`.
- Running the same command again does not repeat the review. A different harness or model, a new
  translation, or `--redo review` runs it again. An agent that failed or was not installed does not
  count as a review: the next run tries again.
- Any other tool works as a custom command: `--review-with "my-agent --flag {prompt}"`.
- To always use an agent, set it once: `export UADUB_REVIEW_WITH=claude:sonnet`.

`AGENTS.md` adapts to the voice. For StyleTTS2 the agent checks every `НАГОЛОСИ:` line and fixes wrong
stress with `+`, checking doubtful words against the dictionary with `uadub --stress-lookup`. For OmniVoice it is told not to touch stress, because marks there add an accent.
Edits persist: change `review.md` or `stress.txt` later, run the same command, and only the voice is redone.

## Editing in the browser (`--web`)

`uadub video.mp4 --web` opens a local editor for a video that is already translated: the player on
the left, the lines on the right. It is a window onto the files the `--review` loop uses
(`review.md`, `stress.txt`), so the terminal, an agent and the browser can be mixed freely.

```bash
uadub video.mp4 --voice st     # the usual run first (or stop it early with --stop-after translate)
uadub video.mp4 --web          # prints the address and opens the browser; Ctrl+C stops it
```

What you can do there:

- **Listen.** Play the video with the original sound or with the dub. Two lanes under the player
  show where every original line and every dubbed line sits; `▶ оригінал` and `▶ дубляж` on a line
  play just that line.
- **Fix the text.** Click a line and edit `Переклад` (the translation, which is also the subtitle)
  or `Як читати` (the `TTS:` field: numbers in words, names in Cyrillic). An edit is saved into
  `review.md` a second after you stop typing, and the syllable count against the budget is updated.
- **Fix the stress.** The row under the fields shows the line with its stress marks: for StyleTTS2
  every word as the synthesiser will read it, for the other voices your own marks. Click a word,
  click the stressed vowel (the dictionary's variants are listed with their grammar) and choose
  where the fix applies: this line (`+` in `Як читати`), this video (`stress.txt` in the work
  folder) or all videos (`~/.config/uadub/stress.txt`).
- **Apply.** `Застосувати` runs uadub again with the options of the last run. The log is shown in
  the page and the run can be cancelled. As after a hand edit of `review.md`, only the voice, the
  mix and the final file are redone; in a long video only the edited parts, then the joining.

Good to know:

- The editor needs the work folder of an earlier run (`<name>.uadub/`, or `--workdir DIR`). The
  folder can be given in place of the video: `uadub video.uadub --web`.
- It needs two small packages (the `web` extra). If they are missing, `uadub --web` prints the
  exact command that installs them into uadub's own environment.
- A file the browser cannot play (HEVC, Matroska, AC-3 sound …) gets a 480p copy in
  `<work folder>/web/`, made once. The original is never changed.
- The server listens on `127.0.0.1` only, on port 8717 or the next free one (`UADUB_WEB_PORT`
  chooses another). The address carries a one-time key, so other computers and other web pages
  cannot reach it. Nothing is sent to the network.
- In a long video pick a part at the top. Times are counted from the start of the part, as in
  that part's `review.md`.
- Every line of a part is voiced again on `Застосувати`, even when one line changed. For the
  2-minute sample with StyleTTS2 that took about a minute and a half (M1 Pro, CPU device).
- Not there yet: hearing one edited line before applying, editing the original text, changing
  timings, and starting a new video from the browser.

## Translation quality

The translation runs on a local LLM (Gemma 4 26B-A4B by default) with these rules:

- **Meaning first.** Before translating, the model reads a brief of the whole video (topic, tone,
  line of argument) and a window of about 5,000 characters of the original around each block.
  It translates sense for sense: sentences are rebuilt, word order changes, and implicit links
  are made explicit.
- **Speech-recognition errors** in the original (e.g. "Quen 3.6" for "Qwen 3.6") are detected and
  translated as what was meant.
- **Idioms and set phrases** get Ukrainian equivalents instead of literal translations
  (*a piece of cake* → «простіше простого», *break the ice* → «розтопити кригу», *once in a blue moon* →
  «раз на сто років»). The brief collects every idiom in the video first, so they are handled consistently.
- **No anglicisms.** UI labels and ordinary terms are translated («Використати цю модель», «квантування»).
  Only proper names stay in Latin script. A separate pass finds words that look like English written
  in Cyrillic and rewrites them. For an audience of specialists, see `--domain` below.
- **Timing.** Every line gets a syllable budget, because Ukrainian syllables are exactly its vowels.
  Lines that would not fit are condensed without dropping facts.
- **Even pace.** Every line is spoken at the same pace (`--pace`, 5.6 syllables per second, ±5 %): slow lines
  are spoken a little faster, fast ones a little slower, and no line is ever rushed past 7.5 syllables per
  second to fit its slot. A line
  may instead run up to half a second into the following pause; the next line starts a touch later and
  the timeline catches up at the next gap. Only longer overruns are time-stretched, and gently.
- **Room to breathe.** Line boundaries are tightened to the actual speech, so the speaker's pauses stay
  pauses: the translation is budgeted for the spoken part of the line plus a natural pace, and a line
  that runs late starts the next one after the pause the speaker made there (0.2–0.5 s).
- **Names sound the same.** A product name or acronym is pronounced the same way in every line: acronyms
  are spelled letter by letter by uadub itself, other names follow the most common form the translator used.
- **Timbre.** When the source was separated, the dub's tonal balance is matched to the original
  speaker's microphone (a gentle, ±6 dB spectral correction), so it sits in the background instead of
  sounding boomy and dull next to it.
- **One voice.** The brief records the speaker's register (casual or formal, jokes, how they address the viewer),
  and the translator is asked for spoken sentences: short, verb-driven, no two neighbouring lines starting
  the same way. Lines that still run long are condensed in a fixed order, a line that came out far shorter
  than its time is completed from the original, and a rewrite that drops a label, a number or a name is
  rejected.
- **Grammar.** Speaker gender (detected from voice pitch) drives я зробив/я зробила. A glossary keeps
  terms consistent; add your own with `--glossary terms.txt` (`English = Українська` per line).

### Translating for specialists (`--domain`)

The brief always detects the field of the video (IT, medicine, finance, cooking…) and prints it as
`• сфера: …`. By default the translation is still plain literary Ukrainian for everyone. With
`--domain` it is written for specialists in that field:

- the jargon Ukrainian professionals actually say, including established anglicisms
  (*deploy* → «деплой», *pull request* → «пул-реквест», *framework* → «фреймворк»), and native
  terms where those are the established ones («база даних»);
- button, menu and setting names stay as they appear on screen, in Latin script and in quotes
  (натисніть «Use this model»), and are spelled out in Cyrillic for the voice;
- slang and ad-hoc transliterations of ordinary words («юзати», «дефолтний») are still removed;
- the review rules (`review.md`, the agent's `AGENTS.md`) switch to the same style.

```bash
uadub talk.mp4 --domain                 # detect the field automatically
uadub talk.mp4 --domain "медицина"      # or name it yourself if the guess is wrong
```

Put `--domain` without a value after the file name, not right before it, or the file name is
taken as the field. Turning the flag on or off re-runs translation (the cache keeps the rest).
Your `--glossary` entries still win, which helps in narrow fields.

### Long videos (`--part-minutes`)

Videos longer than 45 minutes are dubbed in parts automatically:

- the audio is cut at pauses into parts of about 15 minutes (the plan is printed first);
- every part is recognised first, then one brief is built for the whole video, so terms, address
  and `--domain` stay the same everywhere;
- each finished part appears as a preview in `<name>.uk.parts/NN.uk.mp4`;
- at the end the parts are joined into one `<name>.uk.mp4` and `<name>.uk.srt` over the original
  video (no re-encoding of the video), and the previews are deleted.

The plan comes first:

```
Довге відео (1:12:30) → 5 частин по ~15 хв, розрізи в паузах:
  01  0:00:00–0:14:41   пауза 1,2 с
  02  0:14:41–0:29:58   пауза 0,9 с
  …
```

Memory does not grow with the video length. Running the same command again continues where it
stopped:

- if a part fails, the others continue; the error is saved in `state.json` in the work folder;
- if a part fails while it is still being recognised, the run stops before the shared brief (it
  needs every transcript);
- a part whose audio is almost entirely damaged is dubbed as silence with a warning instead of
  stopping the whole video;
- to fix one part, edit `<name>.uadub/parts/NN/review.md` (it exists after a run with `--review`
  or `--review-with`) and rerun: only that part is re-voiced and the result is re-joined;
- with `--review` the pause happens for each part; `q` stops the whole run.

```bash
uadub lecture.mp4                       # automatic for videos over 45 min
uadub lecture.mp4 --part-minutes 8      # shorter parts for a Mac with less memory
uadub lecture.mp4 --part-minutes 0      # never split
uadub lecture.mp4 --keep-parts          # keep the part previews
```

The work folder needs about 10 GB for 7 hours; previews take about as much space as the
original video for the parts done so far (`--keep-parts` keeps them). `--subs` does not work with parts yet: with `--subs` a
long video is processed whole (`--subs` with an explicit `--part-minutes N` is an error). A work folder
of an earlier whole run (for example, started before this feature) is continued whole; add
`--part-minutes 15` to split it.

### Translating with Claude, opencode, Codex or Gemini (`--llm`)

The local Gemma model is the default. Instead, translation can go through an agent CLI you already use,
with the same prompts and rules. The format is `harness[:model]`:

```bash
uadub video.mp4 --voice st --llm claude:sonnet
uadub video.mp4 --voice st --llm opencode:anthropic/claude-sonnet-4-5
uadub video.mp4 --voice st --llm codex:<model>       # a model your Codex account allows
uadub video.mp4 --voice st --llm gemini:gemini-2.5-pro
uadub video.mp4 --voice st --llm ollama:qwen3:30b    # local Ollama server, still offline
```

- The text of the video goes to that provider, so the run is no longer offline. Speech recognition
  and voicing stay local (unless you chose their cloud backends too). uadub prints a warning.
- `--llm openrouter:<model>` is a third kind: a model on OpenRouter called directly with your key,
  without an agent CLI (see [Cloud mode](#cloud-mode-without-local-models---cloud)).
- It uses the CLI's own login or subscription. The CLI runs headless in an empty temporary folder
  without tools and is used only as a text model.
- Each request starts the CLI again, which adds a few seconds per call. A 10-minute video makes
  about 10–20 calls.
- Switching `--llm` re-translates. Recognition is not redone.
- To make it the default: `export UADUB_LLM=claude:sonnet`.
- It combines with `--review-with`: for example, translate with `--llm claude:sonnet` and review
  with `--review-with opencode:<model>`.

## Only the text or only the audio (`--only`)

Not every video needs a dubbed video back. `--only` stops at the deliverable you want; everything
else (voices, `--review`, `--llm`, `--from`, long videos) works as usual.

```bash
uadub talk.mp4 --only transcript                # talk.en.srt + talk.en.txt: the proofread original
uadub talk.mp4 --only translation --review      # talk.uk.srt + talk.uk.txt + talk.en-uk.txt
uadub talk.mp4 --only audio --voice st          # talk.uk.m4a: the dub as an audio file
```

- `transcript`: the recognition is proofread by the LLM in the original language: misheard words
  and names (the brief's recognition fixes and glossary guide it), punctuation and sentence
  boundaries. Nothing is paraphrased or shortened, and the timing stays; the raw line is kept in
  `units.json` as `text_raw`. No translation is made.
- `translation`: the usual translation, written as subtitles and text. With `--review` the pause
  comes right after the translation, and your edits land in the files. A later full run reuses
  this translation.
- `audio`: the complete dub as `<name>.uk.m4a` (Ukrainian voice over the background, the original
  as a second track, subtitles inside) plus `<name>.uk.srt`. The video stream is left out.

## Word stress

- **StyleTTS2 (`--voice st…`)** stresses every word from the
  [ukrainian-word-stress](https://github.com/lang-uk/ukrainian-word-stress) dictionary (2.9 M word
  forms from *Словники України*), using Stanza grammar for context. Homographs the dictionary cannot
  settle (за́мок/замо́к) are resolved by the LLM from the meaning of the sentence. A `+` before a vowel
  (`зам+ок`) is a real stress mark here.
- **OmniVoice** ignores stress marks ([#52](https://github.com/k2-fsa/OmniVoice/issues/52),
  [#65](https://github.com/k2-fsa/OmniVoice/issues/65)). uadub can force a stress by rewriting the word as
  an ARPAbet transcription (`[Z AA0 M AO1 K]`), but that adds an English accent. So it is used only for
  true homographs and for words you add yourself.
- **Your dictionaries:** `~/.config/uadub/stress.txt` (all videos) and `video.uadub/stress.txt` (one
  video), one word per line (`кілом+етр` or `кіломе́тр`). `~/.config/uadub/pronounce.txt` sets how names
  are read (`LM Studio = ел-ем студіо`).
- `--stress dict` turns off automatic homograph marking, and `--stress off` turns off all marks.

## Korean, other languages and subtitles

`--from ko` (also `ja`, `zh`, `es`, `fr`, `de`, `it`, `pl`, `pt`, `tr`) switches speech recognition to
Whisper large-v3-turbo and translates from that language. For Korean:

- names follow the Kontsevych system (системa Концевича), consistently;
- forms of address (오빠, 선배, 씨 …) are rendered naturally;
- dialogue lines of different characters are never merged.

| Voice for dramas | Result on the test dialogue |
|---|---|
| `--voice duo:st` | accurate stress, male/female voices |
| `--voice duo` | natural OmniVoice voices, male/female |
| `--voice clone` | the actors' timbre, but a strong Korean accent — not recommended |
| one voice + `--no-separate` | classic single-voice voice-over on top of the quieted original |

Existing subtitles are more accurate than speech recognition: `--subs drama.ko.srt` (or `.vtt`).
Ukrainian subtitles can simply be voiced with `--subs drama.uk.srt --subs-lang uk`.

## All options

| Option | Meaning |
|---|---|
| `-o FILE` | output file (default `<name>.uk.mp4`) |
| `--voice V` | voice, see [Choosing a voice](#choosing-a-voice) and `--list-voices` |
| `--emotion [K]` | StyleTTS2 voices take the intonation of each original line, K = 0…1 (0.6 without a number; fades on short lines) |
| `--pace X` | pace of the dub, syllables per second, the same for every line (5.6) |
| `--steps N` | OmniVoice quality steps: 16 (default, ~real time) or 32 (slower, cleaner) |
| `--from LANG` | language of the video (`en` default, `ko`, `ja`, …) |
| `--subs FILE`, `--subs-lang LANG` | use existing subtitles instead of recognition |
| `--review` | pause before voicing to edit the script |
| `--review-with HARNESS[:MODEL]` | automatic review by `claude`, `opencode`, `codex` or `gemini` (with an optional model) or a custom command |
| `--redo review` | run the agent review again |
| `--web` | open the browser editor of a translated video: player, texts, stress, apply (see [Editing in the browser](#editing-in-the-browser---web)) |
| `--glossary FILE` | your term list, `English = Українська` |
| `--domain [FIELD]` | translate for specialists: field jargon and established anglicisms, on-screen UI labels kept; the field is detected unless given |
| `--part-minutes N` | long videos: parts of ~N min cut at pauses (automatic above 45 min; 0 = never) |
| `--keep-parts` | keep the part previews after joining |
| `--gender male/female` | speaker gender for grammar (otherwise from the voice or detected) |
| `--stress auto/dict/off`, `--stress-dict FILE` | stress handling, extra stress dictionary |
| `--no-separate` | keep the original audio quieted under the voice (voice-over style) |
| `--fast` | faster background separation (htdemucs) |
| `--max-speed X` | maximum speed-up of a line (1.25); st/omni lines are re-stretched in the mix by at most 1.15 |
| `--duck DB` | background level while the voice speaks (−4 dB; −13 dB with `--no-separate`) |
| `--text` | also save the original transcript and the translation as `.txt` files next to the video (`<name>.en.txt`, `<name>.uk.txt`, side by side in `<name>.en-uk.txt`, with every stress marked in `<name>.uk.stress.txt`); links are printed at the end |
| `--only transcript\|translation\|audio` | only part of the job: the proofread original as `.srt` + `.txt`, the translation as `.srt` + `.txt`, or the dub as `<name>.uk.m4a` without video (see [Only the text or only the audio](#only-the-text-or-only-the-audio---only)) |
| `--drop-original` | do not keep the original audio track |
| `--llm M` | translation model: another MLX model, `ollama:<model>`, an agent `claude[:model]`, `opencode[:provider/model]`, `codex[:model]`, `gemini[:model]` (not offline), or `openrouter:<model>` (not offline, your OpenRouter key); default from `UADUB_LLM` |
| `--cloud` | everything through OpenRouter, no local models: the same as `--asr-backend openrouter --llm openrouter:google/gemma-4-26b-a4b-it --voice openrouter --no-separate`; not offline, paid, needs `OPENROUTER_API_KEY` (see [Cloud mode](#cloud-mode-without-local-models---cloud)) |
| `--redo STAGE`, `--stop-after STAGE` | force a stage again / stop after it |
| `--workdir DIR` | where intermediate files go (default `<name>.uadub/` next to the video) |
| `--stress-lookup WORD…` | show a word's stress variants from the dictionary, with grammar, and your `stress.txt` entry |
| `--asr-backend auto\|mlx\|onnx\|ctranslate\|openrouter` | speech recognition backend; auto picks MLX on Apple Silicon, otherwise onnx for English and ctranslate for other languages; `openrouter` recognises in the cloud (not offline) |
| `--doctor` | print the machine, backends and what is missing |
| `--prefetch [--all]`, `--list-voices` | download models; list voices |

## How it works

```
video ─ffmpeg→ audio ─BS-RoFormer→ voice + background
   voice ─Parakeet v3 / Whisper (MLX)→ timed transcript ─snap to speech, pitch → speaker gender
      ─Gemma 4 (MLX): brief → sense-for-sense translation with context → anglicisms → homograph stress
      ─[--review: you / Claude Code / opencode edit review.md]
      ─StyleTTS2 / OmniVoice / ukrainian-tts → lines fitted to the original timing
background + voice (ducking, loudness match, limiter) ─ffmpeg→ video.uk.mp4 + .srt
```

| Stage | Model / tool |
|---|---|
| Background separation | `audio-separator`: BS-RoFormer (htdemucs with `--fast`) |
| Speech recognition | `parakeet-mlx` (English), `mlx-whisper` large-v3-turbo (other languages) |
| Translation | `mlx-lm` with `gemma-4-26b-a4b-it-4bit` (or any MLX / Ollama model) |
| Voice | StyleTTS2-ukrainian · OmniVoice · ukrainian-tts |
| Stress | `ukrainian-word-stress` + Stanza, LLM for homographs, `ipa-uk` for StyleTTS2 |
| Timing | syllable budget, the TTS speed / duration controls, Rubber Band (pedalboard) as a fallback |

Every heavy stage runs in its own process, so only one model sits in memory at a time (peak ~15 GB
for the LLM).

Long videos run the same stages part by part (ADR-027):

1. extract → separate → asr for every part, each a time range of the original;
2. one brief for the whole transcript, built chunk by chunk and merged (in its own process);
3. translate (with the neighbouring parts' text as context) → tts → mix to one loudness target →
   preview, part by part;
4. ffmpeg joins the parts' audio and muxes it once over the untouched original video.

Ideas borrowed from other projects: VideoLingo (brief, chunked translation with context,
shortening pass), open-dubbing (lines may spill into the following pause, capped speed-up),
pyVideoTrans / VoiceStudio (length budget before synthesis), and OmniVoice (generating the exact
duration instead of stretching).

## Performance and quality

On an M1 Pro, 32 GB:

| Stage | Time |
|---|---|
| Background separation, BS-RoFormer / htdemucs | ~1× / ~0.4× real time |
| Speech recognition, Parakeet / Whisper | ~0.1× / ~0.3× real time |
| Translation (Gemma 4 26B, all passes) | ~1.5–2 min per minute of video |
| Voice, StyleTTS2 / OmniVoice (16 steps) / ukrainian-tts | ~0.2× / ~1× / ~0.4× real time |

A 10-minute video takes about 30–40 minutes end to end. A 16-minute video dubbed in four parts
took 44 minutes (≈2.8× real time; background separation is the largest share), so a 7-hour video
takes most of a day. Peak memory is the same as for a short video.

Quality was checked by transcribing the dubbed track back and comparing it with the script. The
word error rate is 0.07–0.14, and most "errors" are numbers that the recogniser wrote as digits.
All 31 StyleTTS2 voices transcribed back perfectly on a test sentence.

## Limitations

- OmniVoice cloning carries the original accent (English, Korean) into Ukrainian. For clean
  Ukrainian use `--voice st` or clone a Ukrainian sample.
- OmniVoice weights are non-commercial. Check every model's licence before monetising content.
- Speaker gender comes from voice pitch, which children, shouting or whispering can fool. It is
  shown in `review.md`.
- Overlapping speech and singing are handled poorly. There is no lip-sync and no multi-speaker
  diarization (yet).
- A damaged audio track (corrupt AAC packets) is salvaged rather than rejected. The broken parts
  become silence, stay in sync with the video, and are not translated. The console prints how many
  seconds were lost.
- Long videos are cut in pauses. When there is no pause within ±3 minutes of a target (music,
  constant noise), the cut falls in the quietest second nearby, is marked in the plan, and may
  split a word.
- The cloud mode is not offline and is billed by OpenRouter. It has no voice/music separation, its
  voice follows stress marks most of the time but not always, and it has been tested on short
  English clips only: cloud recognition of Korean, Japanese and other languages, and the cloud
  voice with a stress mark on every word, have not been checked by ear.

## Project layout

```
uadub/cli.py        CLI, stages in separate processes, state cache, the --review pause
uadub/asr.py        speech recognition backends: MLX, ONNX Runtime (Parakeet), CTranslate2 (Whisper)
uadub/device.py     device choice for PyTorch stages (cuda, mps, cpu)
uadub/doctor.py     `uadub --doctor`: machine, backends, what is missing
uadub/openrouter.py the OpenRouter client of the opt-in cloud mode: recognition, translation, voice
uadub/stages.py     extract → separate → asr → translate → tts → mix → mux
uadub/parts.py      long videos: cut plan at pauses, part runs, shared brief, joining
uadub/audio.py      ffmpeg: extraction (salvages damaged tracks), loudness, mux
uadub/translate.py  prompts: brief, sense-for-sense translation, shortening, anglicisms, homographs
uadub/tts.py        StyleTTS2, OmniVoice and ukrainian-tts engines
uadub/stress.py     stress dictionaries, homographs, ARPAbet for OmniVoice
uadub/review.py     review.md / AGENTS.md export and import, agent launcher
uadub/web/          the browser editor (`--web`): server, project and line model, media, jobs, the page
uadub/textnorm.py   syllables, numbers → words, name pronunciation, Latin → Cyrillic
uadub/segments.py   sentence units, timing slots, snapping to speech
uadub/fit.py        placing lines on the timeline
uadub/subs.py       reading .srt / .vtt
uadub/term.py       clickable terminal links, clipboard, editor
tests/              unit tests, sample generators (EN/KO), quality checks (roundtrip, pace)
requirements-cloud.txt  the packages of a light install for the cloud mode
```

## Credits and licences

Built on [Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) /
[parakeet-mlx](https://github.com/senstella/parakeet-mlx),
[Whisper](https://github.com/openai/whisper) / [mlx-whisper](https://github.com/ml-explore/mlx-examples),
[Gemma](https://ai.google.dev/gemma) via [mlx-lm](https://github.com/ml-explore/mlx-lm),
[audio-separator](https://github.com/nomadkaraoke/python-audio-separator),
[StyleTTS2-ukrainian](https://huggingface.co/patriotyk/styletts2_ukrainian_multispeaker) (patriotyk),
[OmniVoice](https://github.com/k2-fsa/OmniVoice), [ukrainian-tts](https://github.com/robinhad/ukrainian-tts),
[ukrainian-word-stress](https://github.com/lang-uk/ukrainian-word-stress), [ipa-uk](https://github.com/patriotyk/ipa-uk),
and [pedalboard](https://github.com/spotify/pedalboard); the browser editor runs on
[Starlette](https://github.com/encode/starlette) and [uvicorn](https://github.com/encode/uvicorn).
The cloud mode calls models hosted through [OpenRouter](https://openrouter.ai) (by default Parakeet, Whisper, Gemma
and [Inworld TTS](https://inworld.ai)); their terms and prices are the providers' own.
Each keeps its own licence. Note that OmniVoice weights are non-commercial and pedalboard is GPL-3.0.
