# Local web editor (`uadub --web`) — design

Date: 2026-12-23. Status: approved in conversation on 2026-12-23; milestone M1a was implemented the
same day without a separate plan document (the user's choice). §19 lists where the code differs
from this text; the decision record is ADR-039 in `spec.md`. Sub-project C of the "features for friends" plan
(A: `--only` deliverables, ADR-037; B: Linux/Windows with NVIDIA, ADR-038).

## 1. Intent

Today the script of a dub is reviewed blind. `--review` pauses the run, the user edits `review.md`
in a text editor, cannot hear a line, and learns whether a stress fix worked only after the whole
video has been voiced again.

What the user asked for (2026-12-23), in their order:

1. a video player;
2. the audio track cut into short clips;
3. a player that plays the audio in parts;
4. translating the transcript in parts;
5. an editor of the transcript and the translation, to fix texts and word stress;
6. playing and editing part by part;
7. a production player whose audio track is made of many files, so that a viewer can write to
   support about a part of the video;

plus a configurator (choosing the options in the browser).

The user chose the editor first. This spec covers the editor: milestone M1 in detail and M2 in
outline (§14). Item 4, the transcript half of item 5, the configurator and item 7 are later
milestones with their own specs; §18 lists what is still open about them.

Success for M1: for a video that is dubbed, or only translated, `uadub talk.mp4 --web` opens a page
where the user

- watches the video with the dub or with the original sound;
- clicks a line and hears just that line, original or dub;
- edits the translation, the spoken text and the stress of any word;
- hears the edited line a few seconds later;
- presses one button to get the re-voiced result,

without opening `review.md` or going back to the terminal.

Non-goals of M1: starting a new dub from the browser; editing the source transcript and
re-translating; changing line timings, splitting or merging lines; waveforms; access from another
machine or several users at once; a hosted player.

## 2. Constraints

- **Offline** (NFR-1, AGENTS.md rule 3). The server listens on `127.0.0.1` only. Every script,
  style and font ships inside the package; nothing is loaded from a CDN.
- **One heavy model resident** (NFR-2, rule 2). The server process loads no speech, recognition or
  translation model; the stress dictionary with its Stanza tagger is the one exception, as in the
  CLI's main process today (§5). A voice process and a pipeline run never hold a model at the same
  time.
- **The CLI stays the engine.** A work folder edited in the browser must stay valid for a later
  terminal run, and the other way round. No second source of truth.
- **Caches survive** (rule 1). M1 changes no stage output, so no fingerprint is bumped.
- **No build step.** `uv tool install` must deliver a working interface; neither users nor
  developers need Node.
- **Three platforms** (ADR-038). macOS, Linux and Windows; every process-handling detail has a
  Windows branch.
- **Languages** (rule 4). Interface text in Ukrainian; code and comments in English.
- **Part mode** (rule 10). A long video is a master folder with one work folder per part; the
  editor opens it as one project.

## 3. Approach chosen

"A window onto the review files, with the CLI as the engine."

- The editor shows the lines of `units.json` and writes edits to the two files the `--review` loop
  already uses: `review.md` (`UK:` and `TTS:` of a line) and `stress.txt`. The pipeline already
  imports `review.md` on every run when it matches the current translation (`cli._review_step`),
  and the tts fingerprint already contains a hash of both files (`review.review_hash`). So an edit
  made in the browser, by hand or by a review agent is the same thing, and the pipeline needs no
  new concept.
- "Apply" starts the ordinary pipeline for the folder in a child process and shows its log.
- Hearing an edited line before applying comes from a resident voice process that synthesises one
  line on request and writes nothing into the work folder ("audition").
- Server: Starlette and uvicorn, in a new extra `web`. Interface: static ES modules with no
  third-party code (the draft's vendored Preact and htm were dropped, §19).

Rejected alternatives:

| Alternative | Why not |
|---|---|
| The editor writes `units.json` directly | The next terminal run's `import_review` overwrites it from the older `review.md`; needs new state rules in the pipeline |
| A new edits store that replaces `review.md` | Breaks hand editing and `--review-with` agents; needs a migration |
| Gradio or Streamlit | No synced video with a per-line player and inline stress editing without fighting the framework; a heavy dependency |
| FastAPI | It is Starlette plus pydantic; about ten endpoints with hand-written validation do not need it |
| Standard-library `http.server` | No dependency, but Range requests, path safety and streaming would be written by hand |
| React with Vite | Needs Node and a build artefact in the wheel |
| Mixing in the browser (Web Audio: background plus clips) | Instant, but it would not sound like the real mix: spectrum match, loudness, ducking and the limiter live in `stage_mix` |
| Cutting the original into per-line files | Not needed: the player seeks to the line |

## 4. What the user sees

Start: `uadub talk.mp4 --web` (with `--workdir DIR` when the folder is elsewhere). The command
prints the address and opens the browser. A folder without a translation gets a message telling the
user to run `uadub talk.mp4` first (until the configurator exists, §14).

One screen:

- **Header.** File name, voice, the state of the result ("up to date", "N lines edited", "running"),
  the `Застосувати` button.
- **Left: the player.** The video (for audio-only input, a position bar), a switch
  `Оригінал / Дубляж`, and a strip with the lines of the current part as blocks on two lanes,
  original and dub; a click seeks.
- **Right: the lines of the current part.** One row per line: id and time, play-original,
  play-dub, the source text, the translation, syllables used / budget (a warning above +10 %, the
  rule `review.md` uses), badges (edited, untranslated, over its slot).
- **The selected row expands.** `Переклад` (a textarea), `Як читати` (the `TTS:` field; empty
  means "as the translation"), the stress row, the `Прослухати` button.
- **Stress row.** The line as the synthesiser will stress it: each word a chip with its stressed
  vowel highlighted. A click on a word shows its vowels (pick one), the dictionary's variants with
  grammar notes, and the scope of the fix: this line, this video, all videos.
- **Long video.** A part selector with every part's state; the rest of the screen shows one part.
- **Keyboard.** Space: play or pause. Up and Down: previous and next line. Enter: play the line.
  Ctrl/Cmd+Enter: audition.

Behaviour:

- While the video plays, the current line is highlighted and scrolled into view (a toggle).
- Play-original plays `start`–`end` of the line with the video's own sound and stops.
  Play-dub plays `dub_start`–`dub_end` with the dub and stops.
- An edit is saved when the field loses focus and after one second without typing.
- A line whose saved text differs from the text that was voiced is "edited": its badge shows, its
  play-dub button still plays the old clip, and `Прослухати` plays the new text.
- `Застосувати` opens a panel with the pipeline's log and progress and a cancel button. When the
  run ends the media and the lines reload.

Stress controls follow the per-engine rules the review instructions already state
(`review._STRESS_HELP`):

| Engine | Stress row | Per-line mark and dictionary entry |
|---|---|---|
| `st` (StyleTTS2) | every word with the stress the synthesiser will use | yes |
| `ukr` (ukrainian-tts) | the words with the user's marks only (the engine stresses the rest itself) | yes |
| `omni` (OmniVoice) | the words with the user's marks only | yes, as a last resort, with the warning that a marked word is read with an English accent |

## 5. Architecture

```
browser ⇄ server (uvicorn on 127.0.0.1)      JSON, files, stress dictionary and preview
             ├─ voice process (spawn, on demand)    one TTS engine in memory; audition only
             └─ job (child process, one at a time)  python -m uadub.cli --rerun <workdir>
                                                    → the stages in their own spawn children, as today
```

The model slot: the voice process is stopped before a job starts and is started again by the next
audition request. They never run together.

The stress preview (the dictionary and Stanza) runs in the server process, loaded on first use.
This is what `review.export_review` already does in the CLI's main process.

| File | Responsibility |
|---|---|
| `uadub/web/app.py` (new) | Starlette application: routes, access check (§12), static files |
| `uadub/web/project.py` (new) | Pure: a work folder → project, parts and line records (§6) |
| `uadub/web/media.py` (new) | Which file plays as video, original and dub; the browser-playable decision; the proxy command |
| `uadub/web/jobs.py` (new) | One job: command, process group, log buffer, cancel |
| `uadub/web/voice.py` (new) | The audition process and its protocol |
| `uadub/web/preview.py` (new) | The stress row: one `Stressifier` for the server, or the user's marks only |
| `uadub/web/static/` (new) | `index.html`, `app.js`, `player.js`, `api.js`, `util.js`, `app.css` |
| `uadub/review.py` | `set_line` (rewrite one block of `review.md`), `carry_marks` (§8) |
| `uadub/stress.py` | `variants(word)`: the structured form of `lookup`; writing a dictionary entry |
| `uadub/stages.py` | `VoiceSession` taken out of `stage_tts` (M1b, §10) |
| `uadub/cli.py` | `--web`; the hidden `--rerun WORKDIR`; the tail of `main` becomes one function both use |
| `pyproject.toml` | extra `web`: `starlette`, `uvicorn`; `httpx` joins `dev` for the API tests |

## 6. Data

Nothing new is stored in M1. The server derives everything from files that exist:

- **Project**: `options.json` (voice, engine, languages, output), `state.json` (which stages are
  done, failed parts), `plan.json` when the video was split, the duration from the plan or from
  `meta.json`.
- **Part**: number, `start` and `end` in the input, its work folder, its state. A video that was
  not split is one part that starts at 0 and whose folder is the work folder itself, so the
  interface has one code path.
- **Line**: from the part's `units.json`, with the texts of `review.md` laid over it:

```
id, start, end, slot_end, gender        timing in the part, the detected voice
src                                     the source line (read-only in M1)
uk, tts                                 current texts: review.md when it is valid, else units.json
voiced: {uk, tts}                       the texts in units.json, i.e. what the clip was made from
edited                                  uk or tts differs from voiced
syl, max_syl, over_budget, untranslated the numbers review.md prints in a block's header
clip: {len, dub_start, dub_end, speed}  from units.json once the line is voiced and mixed, else null
stress                                  the line as it will be stressed, `+` notation (st only)
```

Times in the API are seconds inside the part; the client adds the part's `start` for the video.

## 7. API

All routes sit under `/api`, take and return JSON, and need the access cookie (§12).

| Route | Meaning |
|---|---|
| `GET /api/project` | project, parts, media descriptions (§9), the running job if any |
| `GET /api/parts/{n}/lines` | the line records of a part |
| `PUT /api/parts/{n}/lines/{id}` | body `{uk, tts, base: {uk, tts}}` → the saved line; 409 with the current line when `base` no longer matches the file |
| `GET /api/parts/{n}/stress` | `{full, lines: {id: text}}`: every line with its stress marks; `full` when StyleTTS2's own stressing is shown |
| `GET /api/stress/variants?word=&part=` | the dictionary's stress variants with grammar notes, and the user's entry |
| `PUT /api/stress` | body `{word: "зам+ок", scope: "video" \| "all", part}` → adds or replaces the dictionary entry |
| `POST /api/parts/{n}/lines/{id}/audition` | body `{uk, tts}` (may be unsaved) → `audio/wav` |
| `POST /api/job` | body `{kind: "apply" \| "proxy"}`; 409 when one is running |
| `GET /api/job?since=N` | state, log lines after N, the progress line |
| `DELETE /api/job` | cancel |
| `GET /media/input`, `/media/parts/{n}/dub`, `/media/parts/{n}/clips/{id}` | files, with Range |

The job log is polled once a second (`since`), not streamed: simpler, and it survives a reload of
the page.

## 8. Editing rules

- **Where edits live.** `review.md` and `stress.txt` of the part's folder, and
  `~/.config/uadub/stress.txt` for the "all videos" scope. The server never calls `import_review`:
  the pipeline does, on the next run, exactly as for a hand edit.
- **Export.** When a part has no `review.md`, or `state.review_export` differs from
  `state.translate`, the server calls `review.export_review` and records `review_export`, the rule
  `cli._review_pause` applies. A translation that was run again therefore gets a fresh `review.md`
  (the old one stays as `review.old.md`), and the page says so.
- **Writing a line.** `review.set_line(text, id, uk, tts)` replaces the `UK:` and `TTS:` values of
  one block and refreshes that block's syllable count and `НАГОЛОСИ:` line; every other byte of the
  file stays. The file is written to a temporary name and renamed.
- **Conflicts.** A save carries the texts the edit started from. If the file holds something else
  (a hand edit, an agent), the server answers 409 with the current line and the page shows both.
- **Validation.** The part and the id exist; the texts are strings of at most 2,000 characters;
  line breaks become spaces. The page warns, and does not block, when `Як читати` holds Latin
  letters or digits (review rule 6: numbers and names as they are spoken).
- **Stress scopes.** "This line" writes the mark into `TTS:` (`+` before the vowel; an empty `TTS:`
  first becomes a copy of the translation). "This video" and "all videos" write a dictionary entry,
  replacing an entry for the same word.
- **Marks follow the text.** When the translation of a line is edited and its `TTS:` was the old
  translation with stress marks only, `review.carry_marks` rebuilds `TTS:` from the new
  translation, keeping the marks of the words that did not change. A `TTS:` that differs in words
  is left alone and the page warns that it no longer matches the translation.
- **Folders that stop at the text.** With `only = transcript` the lines are read-only. With
  `only = translation` editing works and "apply" is replaced by a note that this folder produces
  text only.

## 9. Media

- **Video.** The input file itself when the browser can play it: an `mp4`, `m4v`, `mov` or `webm`
  container with H.264, VP8, VP9 or AV1 video and AAC, MP3, Opus or Vorbis audio (decided from
  `ffprobe` by a pure function). Otherwise a proxy is made once, `web/proxy.mp4` in the master
  folder: 480p H.264 (the encoder choice of `audio._video_encoder`), a keyframe every second, the
  original audio as AAC. Making it is a job with progress, started on first open.
- **Original sound.** The audio of the video element, unmuted. No separate file.
- **Dub.** Per part: `mix.wav` when it exists, else `dub.flac` (a finished part keeps only that),
  read through the same fallback as `audio.existing`. The page plays it in an audio element slaved
  to the video: on play and seek `audio.currentTime = video.currentTime − part.start`; while
  playing, a drift above 60 ms is corrected.
- **Audio-only input.** No video element; the original plays in an audio element of its own.
- **Raw clip.** `tts/NNNN.wav` is served for a "voice only" button in the expanded row: the take
  before the stretch, the spectrum match and the background.
- **Folder not voiced yet.** No dub and no clips: the switch and the dub buttons are disabled, the
  rest works.

## 10. Audition (M1b)

- `VoiceSession` is taken out of `stage_tts`: it builds the engine and what the lines share
  (StyleTTS2 voices and `--emotion` styles, OmniVoice prompts and clone windows) and voices one
  unit. `stage_tts` becomes a loop over a session. This is a refactor that must not change the
  output: one real run on `examples/ab/clip.mp4` before and after, CER/WER and pace reported
  (AGENTS.md, definition of done).
- The voice process (`multiprocessing` `spawn`, as the stages) holds a session for the part and
  answers "voice this text for line N" with samples. It writes nothing into the work folder. It
  exits after ten idle minutes and before any job.
- The line is fitted to its slot with the neighbours' current clip lengths from `units.json`, the
  rule `stage_tts` uses. So an audition has the final words, stress, voice and pace, but not the
  mix: no background, no spectrum match, no loudness match.
- The first audition waits for the model to load; the page shows that state.

## 11. Apply job

- Command: `python -m uadub.cli --rerun <workdir>`. `--rerun` is hidden from `--help`; it loads
  `options.json` and runs what `main` runs after it has built `Options`: the offline switch, the
  part decision, then `run_long` or `run_pipeline`. No review flags, so there is no pause.
- What gets redone is decided by the fingerprints as today: the edited parts' tts → mix → mux, then
  the assembly of a long video.
- The child runs in its own process group (POSIX session; `CREATE_NEW_PROCESS_GROUP` on Windows).
  Cancel ends the whole group (`killpg`; `taskkill /T /F` on Windows), so no stage child is left
  writing into the folder (AGENTS.md gotcha).
- Output: stdout and stderr through one pipe, split on `\n` and `\r`; the last 500 lines are kept;
  a line that ended with `\r` (a progress bar) replaces the previous one.
- One job at a time. Saving stays possible while a job runs: the files are replaced by a rename,
  and an edit that arrives after the pipeline has read `review.md` stays "edited" until the next
  apply (the tts fingerprint is taken before the stage starts, so that run is not recorded as
  covering it).

## 12. Access and safety

The server can start jobs and read the video, so a web page open in the same browser must not be
able to use it.

- It binds to `127.0.0.1`. The port is `UADUB_WEB_PORT` or 8717, or the next free one.
- A random token is made at start and is part of the address the CLI opens. The first request with
  it sets a cookie (`HttpOnly`, `SameSite=Strict`); every `/api` and `/media` request needs the
  cookie. No CORS headers are sent.
- Requests whose `Host` is not `127.0.0.1` or `localhost` with the server's port are refused
  (DNS rebinding).
- Files are served by role (the video, a part's dub, a clip by its number), never by a path from
  the request.
- The interface inserts texts as text, never as HTML.

## 13. Long videos

- A master folder with `plan.json` is a project with N parts; each part's lines, `review.md` and
  dub come from `parts/NN`.
- A part that is not translated yet (a run stopped in phase 1 or 2) shows as "not ready".
- Editing one part and applying re-voices that part and joins the result again, the behaviour the
  README already describes for hand edits of `parts/NN/review.md`.
- The proxy video, when one is needed, is made once for the whole input.

## 14. Milestones and order of work

| | Scope | Needs models |
|---|---|---|
| **M1a** | `--web`, server, access check; project and line records; player with the original/dub switch and per-line play; editing of translation, spoken text and stress; dictionary scopes; apply job with log and cancel; parts; docs | no (see §15) |
| **M1b** | `VoiceSession` refactor and audition | yes |
| **M2** | Incremental voicing: each clip records a key of what it was made from (text, voice, style, slot, pace), and `stage_tts` voices only lines whose key changed. A changed line that shifts the next line's slot changes that line's key too, so the cascade is exact. Apply then takes seconds for a few lines, in the terminal as well | yes |
| **M3** | Editing the source line and translating selected lines again with the existing brief | yes |
| **M4** | Configurator: start a dub from the browser, voices with samples, `--doctor` report | yes |
| **M5** | Production player | separate spec |

Order inside M1a: (1) `review.set_line`, `carry_marks`, `stress.variants` with tests; (2)
`web/project.py` and `web/media.py` with tests; (3) the server, `--web`, the fixture folder; (4)
player and line list; (5) editing and stress; (6) `--rerun` and the job panel; (7) parts; (8) docs.

## 15. Testing and verification

- **Unit tests** (`tests/test_logic.py`, rule 8): `set_line` on blocks with wrapped values and on
  the last block; `carry_marks`; `variants`; line records (overlay, `edited`, budgets); part
  offsets; the browser-playable decision; the proxy and job commands; the kill command per
  platform; log splitting on `\r`; the token and `Host` checks.
- **API tests** with Starlette's test client on a fixture folder: read, save, conflict (409),
  stale `review.md`, Range on media, refusal without the cookie.
- **Fixture.** `tests/make_web_fixture.py` builds a work folder without any model: a short test
  video from ffmpeg, `units.json` with a dozen lines, tone clips in `tts/`, a `mix.wav`. It is
  what M1a is developed and checked against, and a second fixture has two parts.
- **In the browser.** Each M1a step is checked by hand in the page on the fixture: play, seek,
  switch, edit, reload, apply (the fixture's apply is a stub command).
- **Real runs.** M1b and M2 change `stage_tts`: one real run on `examples/ab/clip.mp4` each, with
  CER/WER and pace before and after. M1a ends with one real session on a dubbed clip.
- No JavaScript test runner in M1 (it would bring Node); logic that needs tests lives in Python.

## 16. Documentation

- `README.md` and `README.uk.md`: a section "Editing in the browser (`--web`)" after the review
  section, the options table, the project layout.
- `spec.md`: ADR-039 summarising §3, §5, §8 and §12; FR-22; the CLI table.
- `AGENTS.md`: the code map rows for `uadub/web/`; a rule that the server process loads no TTS,
  ASR or LLM model and that browser edits go through `review.md`.
- Credits: Starlette and uvicorn (BSD-3-Clause), Preact (MIT), htm (Apache-2.0).

## 17. Risks

| Risk | Mitigation |
|---|---|
| A terminal run and the editor work on one folder at the same time | M1 guards only its own jobs; the README says so. A lock file written by `run_pipeline` is a later option |
| Video and dub drift apart in the browser (two media elements) | Correction above 60 ms; if it is audible, the fallback is a preview file with the dub muxed in |
| Seeking is slow in a large `mix.wav` or in FLAC | Local Range requests; if it is slow, the dub is also written as AAC for the page |
| The stress preview makes the first load slow and the server heavier (Stanza, PyTorch) | Lines are sent first, previews follow per line and are cached by text and dictionary hash; only for `st` voices |
| The `VoiceSession` refactor changes the output | One real run with metrics before and after; no fingerprint bump unless they differ |
| Starlette's file response without Range in the installed version | Pin the version that has it; a 30-line Range response of our own otherwise |
| The proxy of a 7-hour video takes long | It is a job with progress; lines and original sound of a browser-playable input work without it |
| This checkout has no models and no `.venv` | M1a is built on the fixture; M1b and M2 wait for the environment (about 25 GB of models) |

## 18. Open questions

1. **Item 4, "translating the transcript in parts".** Assumed for M3: after the source line is
   fixed, the selected lines are translated again. The other reading is a progressive workflow
   (translate a chunk, review it, translate the next). To be confirmed before M3.
2. **Item 7, the production player.** Where it is hosted, who the viewers are and where a report
   goes are not known. The likely form is an HLS audio rendition with a segment-to-line map, so a
   fix replaces single segments. Nothing in M1–M4 depends on it.
3. **Timing edits, split and merge.** Left out of the editor for now; they change line ids, slots
   and budgets.
4. **The configurator** (M4) decides how a project is picked without a terminal: a path field, a
   list of recent folders, or both.

## 19. As built (M1a, 2026-12-23)

Done: steps 1–8 of §14's M1a list. Where the code differs from the text above:

- **No Preact.** The page is plain ES modules (`app.js`, `player.js`, `api.js`, `util.js`), about
  1,000 lines, with one small DOM helper. No vendored file, no licence to carry, nothing to update.
- **A save also updates `.review-export.json`.** `import_review` drops a `TTS:` left unchanged under
  a rewritten `UK:`. The editor sets both fields on purpose, so the line's snapshot entry is set to
  what was saved and the import takes the texts as they are.
- **The export keeps a finished dub current** (`web.project.ensure_review`). `review.md` and
  `stress.txt` are part of the tts fingerprint, so opening the editor on a run that never paused for
  review would have made the next run re-voice everything.
- **`pending`** per part: the tts fingerprint the next run would compute differs from the recorded
  one (or mix/mux are missing). This, not the per-line "edited" flag, drives the header and the
  apply button: it also covers dictionary changes, and a failed or cancelled apply, after which the
  texts are already imported and no line is "edited" any more.
- **Stress row for every voice.** `GET /api/parts/{n}/stress` returns the full StyleTTS2 row when
  the dictionary is available, otherwise the user's marks and dictionary words. The line record has
  no `stress` field; a save returns the new row with the line.
- **"This video" in a long video** writes the entry into the `stress.txt` of the parts that say the
  word (and the open part), because an entry re-voices a whole part.
- **`only = translation`**: apply is allowed. The run merges the edits into `units.json` and
  rewrites the text files (checked with the real CLI on the fixture folder).
- **`untranslated`** is true only while the text is still the source the translator left.
- **Dub sync** is a jump for gaps above 150 ms, aimed ahead by the measured start latency, and up
  to 8 % faster or slower below that (the draft said a 60 ms correction). A line played in the dub
  ends on the dub's clock.
- **The strip** shows a 60-second window that pages with the playhead when a part is longer than
  90 seconds.
- **Port**: `UADUB_WEB_PORT` or 8717, then the next 19, then any free one. `UADUB_WEB_NO_OPEN=1`
  keeps the browser closed (used by the fixture and by tests).

Not done from the M1a text:

- the warning when `Як читати` holds Latin letters or digits (§8);
- the audition button (M1b by design);
- the install scripts do not add the `web` extra, and `tests/linux_cpu_check.sh` was not run after
  the `pyproject.toml` change (Docker was not running on the development machine);
- no run with real models: the stress row and the dictionary variants with the dictionary
  installed, and a real apply, are unverified.
