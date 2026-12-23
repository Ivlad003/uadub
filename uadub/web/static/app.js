// The editor page: header, player, the lines of one part, saving, the stress popover, the job panel.

import { api, explain, ApiError } from "/static/api.js";
import { Player } from "/static/player.js";
import { $, h, put, clock, tokens, occurrence, setMark, markWord } from "/static/util.js";

const STRIP_WINDOW = 60;  // seconds the strip shows of a part longer than a minute and a half
const SAVE_DELAY = 1000;  // ms without typing before a line is saved

const S = {
  project: null,
  partN: null,
  part: null,          // the entry of project.parts that is open
  rows: [],            // one per line, in order
  byId: new Map(),
  editable: false,
  selected: null,      // row
  now: null,           // row under the playhead
  stress: { full: false, lines: {} },   // the stress row of every line; full: every word is marked (StyleTTS2)
  job: { seq: -1, next: 0, timer: 0, running: false, kind: null },
  stripPage: -1,
};

const el = {
  fileName: $("#file-name"), voice: $("#voice"), parts: $("#parts"), status: $("#status"), apply: $("#apply"),
  screen: $("#screen"), overlay: $("#overlay"), pp: $("#pp"), clock: $("#clock"), follow: $("#follow"),
  strip: $("#strip"), stripInner: $("#strip-inner"), laneOrig: $("#lane-orig"), laneDub: $("#lane-dub"),
  playhead: $("#playhead"), stripRange: $("#strip-range"), lines: $("#lines"),
  job: $("#job"), jobTitle: $("#job-title"), jobState: $("#job-state"), jobProgress: $("#job-progress"),
  jobLog: $("#job-log"), jobCancel: $("#job-cancel"), jobClose: $("#job-close"), pop: $("#pop"),
};

const player = new Player($("#video"), $("#dub"), { time: onTime, mode: onMode, partEnd: onPartEnd });

// ---------------------------------------------------------------------------------------------
// project and header

async function loadProject() {
  const p = S.project = await api.project();
  document.title = `${p.name} — uadub`;
  el.fileName.textContent = p.name;
  el.fileName.title = p.input;
  el.voice.textContent = `голос: ${p.voice}`;
  S.part = p.parts.find((x) => x.n === S.partN) || null;
  renderParts();
  renderMedia();
  S.job.running = p.job.state === "running";
  S.job.kind = p.job.kind;
  renderStatus();
  return p;
}

function renderParts() {
  const p = S.project;
  el.parts.hidden = !p.split;
  if (!p.split) return;
  put(el.parts, ...p.parts.map((part) => {
    const failed = p.failed[String(part.n)];
    const title = failed ? `Не вдалося: ${failed}` : !part.translated ? "Ще не перекладено"
      : part.pending ? "Є незастосовані зміни" : `${clock(part.start)}–${clock(part.end)}`;
    return h("button", {
      class: [failed && "failed", !part.translated && "raw", part.pending && "pending"].filter(Boolean).join(" "),
      "aria-current": part.n === S.partN ? "true" : null, title,
      onclick: () => openPart(part.n),
    }, `${part.n} · ${clock(part.start).slice(0, -2)}`);
  }));
}

function renderMedia() {
  const m = S.project.media;
  el.screen.classList.toggle("audio-only", !!m.url && !m.video);
  player.setSource(m.url);
  const say = (...kids) => { el.overlay.hidden = false; put(el.overlay, ...kids); };
  if (m.url) el.overlay.hidden = true;
  else if (m.state === "missing") {
    say(h("div", null, "Файл не знайдено:"), h("div", null, S.project.input),
        h("div", null, "Тексти редагувати можна; відтворення і «Застосувати» не працюватимуть."));
  } else if (m.state === "making") {
    say("Браузер не відтворює цей формат. Готую копію для перегляду — оригінал не змінюється…");
    watchJob(false);
  } else {
    say(h("div", null, "Браузер не відтворює цей формат."),
        h("button", { onclick: () => startJob("proxy") }, "Підготувати копію для перегляду"));
  }
  for (const b of document.querySelectorAll(".seg button")) {
    if (b.dataset.mode === "dub") {
      b.disabled = !(S.part && S.part.dub);
      b.title = b.disabled ? "Цю частину ще не озвучено" : "";
    }
  }
}

function renderStatus() {
  const p = S.project;
  if (!p) return;
  const pendingParts = p.parts.filter((x) => x.pending).length;
  const raw = p.parts.filter((x) => !x.translated).length;
  const failed = Object.keys(p.failed).length;
  const edited = S.rows.filter((r) => r.line.edited).length;
  let text, cls = "";
  if (S.job.running) text = S.job.kind === "proxy" ? "Готую відео для перегляду…" : "Застосовую зміни…";
  else if (p.only === "transcript") text = "Лише транскрипція: перегляд без редагування";
  else if (pendingParts) {
    cls = "pending";
    text = p.split ? `Незастосовані зміни в частинах: ${pendingParts}` : "Є незастосовані зміни";
    if (edited) text += ` · змінено реплік: ${edited}`;
  } else if (failed) { cls = "bad"; text = `Не вдалися частини: ${failed}`; }
  else if (raw) text = p.split ? `Ще не перекладено частин: ${raw}` : "Обробку не завершено";
  else { cls = "ok"; text = p.only === "translation" ? "Тексти збережено" : "Дубляж відповідає тексту"; }
  el.status.textContent = text;
  el.status.className = cls;
  const can = !S.job.running && p.only !== "transcript" && p.media.state !== "missing" && (pendingParts || raw || failed);
  el.apply.disabled = !can;
  el.apply.classList.toggle("primary", !!can);
  el.apply.title = S.job.running ? "Завдання вже виконується"
    : p.only === "translation" ? "Записати правки в тексти"
    : pendingParts ? "Озвучити змінені репліки і зібрати результат заново" : raw || failed ? "Продовжити обробку" : "Змін немає";
}

let projectTimer = 0;
function refreshProjectSoon() {
  clearTimeout(projectTimer);
  projectTimer = setTimeout(() => loadProject().catch(() => {}), 400);
}

// ---------------------------------------------------------------------------------------------
// the lines of a part

async function openPart(n, { keep = false, autoplay = false } = {}) {
  await flushSaves();
  closePop();
  const keepId = keep && S.partN === n && S.selected ? S.selected.line.id : null;
  S.partN = n;
  S.part = S.project.parts.find((x) => x.n === n);
  renderParts();
  let data;
  try {
    data = await api.lines(n);
  } catch (e) {
    put(el.lines, h("div", { class: "banner" }, explain(e)));
    return;
  }
  S.editable = data.editable;
  S.rows = data.lines.map(makeRow);
  S.byId = new Map(S.rows.map((r) => [r.line.id, r]));
  S.selected = S.now = null;
  S.stress = { full: false, lines: {} };
  const banners = [];
  if (!S.rows.length || !S.part.translated) {
    banners.push(h("div", { class: "banner" },
      S.rows.length ? "Цю частину ще не перекладено. " : "У цій папці ще немає реплік. ",
      "Запустіть обробку в терміналі (", h("code", null, "uadub <відео>"), ") або натисніть «Застосувати»."));
  } else if (!S.editable) {
    banners.push(h("div", { class: "banner" }, S.project.only === "transcript"
      ? "Папку створено з --only transcript: тут лише перегляд."
      : "Сценарій review.md застарів (переклад змінився) — зачекайте завершення обробки й оновіть сторінку."));
  }
  put(el.lines, ...banners, ...S.rows.map((r) => r.el));
  el.lines.scrollTop = 0;
  player.setPart({ start: S.part.start, end: S.part.end }, S.part.dub);
  renderMedia();
  buildStrip();
  renderStatus();
  if (keepId !== null && S.byId.has(keepId)) select(S.byId.get(keepId), { seek: false });
  if (autoplay) player.play();
  api.stress(n).then((st) => {
    if (S.partN !== n) return;
    S.stress = st;
    if (S.selected) renderStress(S.selected);
  }).catch(() => {});
}

function makeRow(line) {
  const row = { line, dirty: false, saving: false, again: false, timer: 0, note: null, conflict: null, editor: null };
  row.badges = h("span", { class: "badges" });
  row.syl = h("span", { class: "syl" });
  row.uk = h("p", { class: "uk" });
  row.playOrig = h("button", { title: "Програти цю репліку в оригіналі", onclick: (e) => { e.stopPropagation(); playLine(row, "orig"); } }, "▶ оригінал");
  row.playDub = h("button", { onclick: (e) => { e.stopPropagation(); playLine(row, "dub"); } }, "▶ дубляж");
  row.el = h("article", { class: "line", dataset: { id: line.id }, onclick: () => { if (S.selected !== row) select(row); } },
    h("div", { class: "line-head" },
      h("span", { class: "num" }, String(line.id).padStart(4, "0")),
      h("span", { class: "time" }, `${clock(line.start)}–${clock(line.end)}`),
      row.playOrig, row.playDub, row.badges, row.syl),
    h("p", { class: "src" }, line.src),
    row.uk);
  paint(row);
  return row;
}

function paint(row) {
  const l = row.line;
  const badge = (cls, text, title) => h("span", { class: `badge ${cls}`, title }, text);
  put(row.badges, 
    l.edited && badge("edited", "змінено", "Текст відрізняється від озвученого: натисніть «Застосувати»"),
    l.untranslated && badge("warn", "не перекладено", "Переклад цієї репліки не вдався — впишіть його"),
    l.clip && l.clip.over_slot && badge("warn", "не вміщається", "Озвучена репліка довша за свій проміжок — скоротіть текст"),
    l.clip && l.clip.speed > 1.001 && badge("", `×${l.clip.speed.toFixed(2)}`, "Прискорено, щоб уміститися в проміжок"));
  row.syl.textContent = `${l.syl}/${l.max_syl} скл.` + (l.over_budget ? " ⚠" : "");
  row.syl.className = "syl" + (l.over_budget ? " over" : "");
  row.syl.title = l.over_budget ? "Складів більше, ніж уміщається в таймінг: озвучка прискориться" : "Складів у репліці / скільки вміщається";
  put(row.uk, l.uk || "—", l.tts && h("span", { class: "tts" }, `читати: ${l.tts}`));
  const voiced = !!(l.clip && S.part && S.part.dub);
  row.playDub.disabled = !voiced;
  row.playDub.title = !voiced ? "Цю репліку ще не озвучено"
    : l.edited ? "Програти озвучений (старий) варіант" : "Програти цю репліку в дубляжі";
}

function ensureEditor(row) {
  if (row.editor) return;
  const field = (cls, placeholder) => h("textarea", {
    class: cls, rows: 1, placeholder, readOnly: !S.editable, spellcheck: true, lang: "uk",
    oninput: () => onInput(row), onblur: () => { if (row.dirty) save(row); },
    onkeydown: (e) => {
      if (e.key === "Enter") { e.preventDefault(); e.target.blur(); }
      else if (e.key === "Escape") e.target.blur();
    },
  });
  row.ukEl = field("f-uk", "");
  row.ttsEl = field("f-tts", "як у перекладі");
  row.chips = h("div", { class: "chips" });
  row.stressCap = h("span");
  row.msg = h("div");
  row.state = h("div", { class: "save-state" });
  row.editor = h("div", { class: "edit", onclick: (e) => e.stopPropagation() },
    h("label", null, "Переклад (він же субтитри)", row.ukEl),
    h("label", null, "Як читати — лише якщо вимова відрізняється: числа словами, назви кирилицею, наголос через + (зам+ок)", row.ttsEl),
    h("div", { class: "stress" }, row.stressCap, row.chips),
    row.msg, row.state);
  row.el.append(row.editor);
}

function fill(row) {
  row.ukEl.value = row.line.uk;
  row.ttsEl.value = row.line.tts;
  autosize(row);
}

function autosize(row) {
  for (const t of [row.ukEl, row.ttsEl]) {
    t.style.height = "auto";
    t.style.height = `${t.scrollHeight + 2}px`;
  }
}

function select(row, { seek = true } = {}) {
  closePop();
  const prev = S.selected;
  if (prev && prev !== row) {
    if (prev.dirty) save(prev);
    prev.el.classList.remove("sel");
    prev.editor.hidden = true;
  }
  S.selected = row;
  ensureEditor(row);
  if (!row.dirty) fill(row);
  row.editor.hidden = false;
  row.el.classList.add("sel");
  autosize(row);
  renderStress(row);
  renderNotes(row);
  row.el.scrollIntoView({ block: "nearest" });
  markStrip();
  if (seek) player.seek(row.line.start);
}

function playLine(row, mode) {
  if (S.selected !== row) select(row, { seek: false });
  const l = row.line;
  if (mode === "dub" && l.clip) player.playRange("dub", l.clip.dub_start, l.clip.dub_end);
  else player.playRange("orig", l.start, l.end);
}

// ---------------------------------------------------------------------------------------------
// saving

const values = (row) => ({
  uk: row.ukEl.value.replace(/\s+/g, " ").trim(),
  tts: row.ttsEl.value.replace(/\s+/g, " ").trim(),
});

function onInput(row) {
  row.dirty = true;
  autosize(row);
  setState(row, "", "не збережено…");
  clearTimeout(row.timer);
  row.timer = setTimeout(() => save(row), SAVE_DELAY);
}

function setState(row, cls, text) {
  row.state.className = `save-state ${cls}`;
  row.state.textContent = text;
}

async function save(row, { keepalive = false, force = null } = {}) {
  clearTimeout(row.timer);
  if (!row.editor || !S.editable) return;
  if (row.saving) { row.again = true; return; }
  const sent = force || values(row);
  if (sent.uk === row.line.uk && sent.tts === row.line.tts) {
    row.dirty = false;
    setState(row, "", "");
    return;
  }
  row.saving = true;
  setState(row, "", "зберігаю…");
  const n = S.partN;
  try {
    const { line, note } = await api.save(n, row.line.id, { ...sent, base: { uk: row.line.uk, tts: row.line.tts } }, keepalive);
    if (S.partN !== n) return;
    row.line = line;
    row.note = note;
    row.conflict = null;
    if (line.stress !== undefined) S.stress.lines[line.id] = line.stress;
    const now = values(row);
    if (force || (now.uk === sent.uk && now.tts === sent.tts)) {  // nothing typed while it was on its way
      row.dirty = false;
      if (force || document.activeElement !== row.ukEl) row.ukEl.value = line.uk;
      if (force || document.activeElement !== row.ttsEl) row.ttsEl.value = line.tts;  // marks carried, or emptied as a repeat of UK
      autosize(row);
      setState(row, "ok", "збережено у review.md");
    } else row.timer = setTimeout(() => save(row), 500);
    paint(row);
    renderStress(row);
    renderNotes(row);
    buildStrip();
    refreshProjectSoon();
  } catch (e) {
    if (e instanceof ApiError && e.status === 409 && e.body.error === "conflict") {
      row.conflict = e.body.line;
      setState(row, "bad", "не збережено");
      renderNotes(row);
    } else setState(row, "bad", `не збережено: ${explain(e)}`);
  } finally {
    row.saving = false;
    if (row.again) { row.again = false; save(row); }
  }
}

function flushSaves(keepalive = false) {
  return Promise.all(S.rows.filter((r) => r.dirty).map((r) => save(r, { keepalive })));
}

function renderNotes(row) {
  const out = [];
  if (row.conflict) {
    const theirs = row.conflict;
    out.push(h("div", { class: "note bad" },
      "Цю репліку змінили у файлі review.md поза редактором. У файлі зараз: ",
      h("em", null, `«${theirs.uk}»`), theirs.tts ? ` (читати: «${theirs.tts}»)` : "", ".", h("br"),
      h("button", { onclick: () => { row.line = theirs; row.conflict = null; row.dirty = false; fill(row); paint(row); renderNotes(row); renderStress(row); setState(row, "", ""); } }, "Взяти з файла"),
      h("button", { onclick: () => { const mine = values(row); row.line = theirs; row.conflict = null; renderNotes(row); save(row, { force: mine }); } }, "Зберегти мій варіант")));
  }
  if (row.note === "tts_mismatch") {
    out.push(h("div", { class: "note" }, "Переклад змінено, а поле «Як читати» лишилося старим — звірте його, бо озвучується саме воно."));
  }
  if (row.line.untranslated) {
    out.push(h("div", { class: "note" }, "Перекладач не впорався з цією реплікою — у перекладі стоїть оригінал."));
  }
  put(row.msg, ...out);
}

// ---------------------------------------------------------------------------------------------
// stress

const ENGINE_HINT = {
  st: "Наголоси, як їх прочитає синтезатор. Клацніть слово, щоб виправити.",
  ukr: "Цей голос сам ставить наголоси; тут видно лише ваші позначки і слова з ваших словників. Клацніть слово, щоб задати наголос.",
  omni: "Цей голос сам ставить наголоси. Позначка — крайній засіб: позначене слово звучить з акцентом.",
  cloud: "Наголоси, як їх отримає хмарний голос. Клацніть слово, щоб виправити.",
};
const NO_DICTIONARY = {
  st: "Словник наголосів недоступний — видно лише ваші позначки і слова з ваших словників. Клацніть слово, щоб задати наголос.",
  cloud: "Словника наголосів немає, тож хмарний голос ставить наголоси сам; тут видно ваші позначки і слова з ваших словників. Клацніть слово, щоб задати наголос.",
};

/** The line as it will be read, with stress marks; until the server has sent it, the text with the user's marks. */
function stressText(row) {
  const fromServer = S.stress.lines[String(row.line.id)];
  return { text: fromServer ?? (row.line.tts || row.line.uk), full: S.stress.full && fromServer !== undefined };
}

function renderStress(row) {
  if (!row.editor) return;
  const { text, full } = stressText(row);
  const engine = S.project.engine;
  row.stressCap.textContent = !full && NO_DICTIONARY[engine] ? NO_DICTIONARY[engine] : ENGINE_HINT[engine] || "";
  const toks = tokens(text);
  put(row.chips, ...toks.map((t, i) => {
    if (!t.word) return t.text;
    const letters = [];
    let v = 0;
    for (const ch of t.plain) {
      const vowel = "аеєиіїоуюя".includes(ch.toLowerCase());
      letters.push(vowel && v === t.mark ? h("b", null, ch) : ch);
      if (vowel) v += 1;
    }
    if (t.vowels < 2 || !S.editable) return h("span", null, letters);
    return h("button", { title: "Виправити наголос", onclick: (e) => openPop(row, toks, i, e.currentTarget) }, letters);
  }));
}

function closePop() {
  el.pop.hidden = true;
  el.pop.replaceChildren();
}

function openPop(row, toks, at, anchor) {
  const tok = toks[at];
  const nth = occurrence(toks, at);
  let pick = tok.mark;
  let scope = "line";
  const letters = h("div", { class: "pop-word" });
  const dict = h("div", { class: "pop-dict" }, "Шукаю у словнику…");
  const ok = h("button", { class: "primary", onclick: apply }, "Поставити наголос");
  const drawWord = () => {
    let v = 0;
    put(letters, ...[...tok.plain].map((ch) => {
      if (!"аеєиіїоуюя".includes(ch.toLowerCase())) return ch;
      const idx = v++;
      return h("button", { "aria-pressed": String(idx === pick), onclick: () => { pick = idx; drawWord(); } }, ch);
    }));
    ok.disabled = pick === null;
  };
  drawWord();
  const radio = (value, label) => h("label", null,
    h("input", { type: "radio", name: "scope", value, checked: value === scope, onchange: () => { scope = value; } }), label);
  put(el.pop, 
    letters,
    h("div", null, "Клацніть наголошену голосну."),
    dict,
    h("fieldset", null, h("legend", null, "Де застосувати"),
      radio("line", "лише в цій репліці"),
      radio("video", S.project.split ? "у цьому відео (частини, де є це слово)" : "у цьому відео"),
      radio("all", "в усіх відео (ваш словник)")),
    S.project.engine === "omni" && h("div", { class: "pop-warn" }, "Голос-клон читає позначене слово з англійським акцентом — ставте позначку, лише якщо без неї гірше."),
    h("div", { class: "pop-actions" }, h("button", { onclick: closePop }, "Скасувати"), ok));
  el.pop.hidden = false;
  const box = anchor.getBoundingClientRect();
  const width = el.pop.offsetWidth;
  el.pop.style.left = `${Math.max(8, Math.min(box.left, window.innerWidth - width - 8))}px`;
  const below = box.bottom + 6;
  el.pop.style.top = `${below + el.pop.offsetHeight > window.innerHeight ? Math.max(8, box.top - el.pop.offsetHeight - 6) : below}px`;

  api.variants(S.partN, tok.plain).then((info) => {
    if (el.pop.hidden || !el.pop.contains(dict)) return;
    const out = [];
    if (info.own) out.push(h("div", null, "У вашому словнику: ", h("b", null, info.own)));
    if (!info.installed) out.push("Словник наголосів не встановлено — оберіть голосну самі.");
    else if (!info.forms.length) out.push("Слова немає у словнику — оберіть голосну самі (за орфоепічним словником).");
    for (const f of info.forms) {
      for (const v of f.variants) {
        const idx = [...v.marked.slice(0, v.marked.indexOf("+"))].filter((c) => "аеєиіїоуюя".includes(c.toLowerCase())).length;
        out.push(h("button", { onclick: () => { pick = idx; drawWord(); } },
          h("b", null, v.marked), ` — ${v.notes.join("; ")}`, f.proper ? " (власна назва)" : ""));
      }
      if (f.variants.length > 1 && !f.proper) {
        out.push(f.both_ok ? "Обидва наголоси допустимі." : "Кілька варіантів: оберіть за змістом речення.");
      }
    }
    put(dict, ...out);
  }).catch(() => put(dict, "Словник зараз недоступний — оберіть голосну самі."));

  async function apply() {
    closePop();
    if (scope === "line") {
      const mine = values(row);
      const marked = setMark(mine.tts || mine.uk, tok.plain, nth, pick)
        // the word is not written in the line (a number, an abbreviation): take the whole spoken form
        ?? setMark(toks.map((t) => t.text).join(""), tok.plain, nth, pick);
      if (marked === null) return;
      save(row, { force: { uk: mine.uk, tts: marked } });
      return;
    }
    const word = markWord(tok.plain.toLowerCase(), pick);
    try {
      await flushSaves();
      const done = await api.addStress({ word, scope, part: S.partN });
      setState(row, "ok", scope === "all" ? `додано до вашого словника: ${done.entry}` : `додано до словника цього відео: ${done.entry}`);
      const st = await api.stress(S.partN);
      S.stress = st;
      renderStress(row);
      refreshProjectSoon();
    } catch (e) {
      setState(row, "bad", `наголос не збережено: ${explain(e)}`);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// player, strip, keyboard

function stripWindow() {
  const len = player.len;
  return len > STRIP_WINDOW * 1.5 ? STRIP_WINDOW : len || 1;
}

function buildStrip() {
  const len = player.len || 1;
  const block = (row, from, to, cls) => h("i", {
    class: cls, dataset: { id: row.line.id }, title: `${String(row.line.id).padStart(4, "0")} · ${row.line.uk}`,
    style: `left:${(from / len) * 100}%;width:${(Math.max(0.05, to - from) / len) * 100}%`,
  });
  put(el.laneOrig, ...S.rows.map((r) => block(r, r.line.start, r.line.end, "")));
  put(el.laneDub, ...S.rows.filter((r) => r.line.clip && r.line.clip.dub_end > r.line.clip.dub_start).map((r) =>
    block(r, r.line.clip.dub_start, r.line.clip.dub_end, [r.line.edited && "edited", r.line.clip.over_slot && "late"].filter(Boolean).join(" "))));
  el.stripInner.style.width = `${(len / stripWindow()) * 100}%`;
  S.stripPage = -1;
  markStrip();
  onTime(player.rel, player.playing);
}

function markStrip() {
  const id = S.selected ? String(S.selected.line.id) : null;
  for (const b of el.strip.querySelectorAll("i")) b.classList.toggle("sel", b.dataset.id === id);
}

function onTime(rel, playing) {
  const len = player.len || 1, win = stripWindow();
  const page = Math.min(Math.floor(rel / win), Math.max(0, Math.ceil(len / win) - 1));
  if (page !== S.stripPage) {
    S.stripPage = page;
    el.stripInner.style.transform = `translateX(${(-page * win / len) * 100}%)`;
    el.stripRange.textContent = win < len ? `${clock(page * win).slice(0, -2)}–${clock(Math.min(len, (page + 1) * win)).slice(0, -2)}` : "";
  }
  el.playhead.style.left = `${((rel - page * win) / win) * 100}%`;
  el.clock.textContent = `${clock(rel)} / ${clock(len)}`;
  el.pp.textContent = playing ? "❚❚" : "▶";
  el.pp.setAttribute("aria-label", playing ? "Пауза" : "Відтворити");
  const dub = player.mode === "dub";
  const cur = S.rows.find((r) => {
    const l = r.line;
    return dub && l.clip ? rel >= l.clip.dub_start && rel < l.clip.dub_end : rel >= l.start && rel < l.end;
  }) || null;
  if (cur !== S.now) {
    if (S.now) S.now.el.classList.remove("now");
    S.now = cur;
    if (cur) {
      cur.el.classList.add("now");
      const typing = document.activeElement && document.activeElement.tagName === "TEXTAREA";
      if (playing && el.follow.checked && !typing && el.pop.hidden) cur.el.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }
}

function onMode(mode) {
  for (const b of document.querySelectorAll(".seg button")) b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
}

function onPartEnd() {
  const parts = S.project.parts;
  const next = parts[parts.findIndex((x) => x.n === S.partN) + 1];
  if (next && next.translated) openPart(next.n, { autoplay: true });
}

el.pp.addEventListener("click", () => player.toggle());
for (const b of document.querySelectorAll(".seg button")) b.addEventListener("click", () => player.setMode(b.dataset.mode));
el.strip.addEventListener("click", (e) => {
  const box = el.strip.getBoundingClientRect();
  const win = stripWindow();
  const id = e.target.dataset && e.target.dataset.id;
  if (id && S.byId.has(Number(id))) select(S.byId.get(Number(id)), { seek: false });
  player.seek(Math.max(0, S.stripPage) * win + ((e.clientX - box.left) / box.width) * win);
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { closePop(); return; }
  const t = e.target;
  if (t.tagName === "TEXTAREA" || t.tagName === "INPUT" || e.metaKey || e.ctrlKey || e.altKey) return;
  const at = S.selected ? S.rows.indexOf(S.selected) : -1;
  if (e.key === " " && t.tagName !== "BUTTON") { e.preventDefault(); player.toggle(); }
  else if (e.key === "ArrowDown" && S.rows[at + 1]) { e.preventDefault(); select(S.rows[at + 1]); }
  else if (e.key === "ArrowUp" && at > 0) { e.preventDefault(); select(S.rows[at - 1]); }
  else if (e.key === "Enter" && t.tagName !== "BUTTON" && S.selected) { e.preventDefault(); playLine(S.selected, player.mode); }
});
document.addEventListener("mousedown", (e) => { if (!el.pop.hidden && !el.pop.contains(e.target)) closePop(); });
el.lines.addEventListener("scroll", closePop, { passive: true });
window.addEventListener("pagehide", () => { flushSaves(true); });
document.addEventListener("visibilitychange", () => { if (document.hidden) flushSaves(true); });

// ---------------------------------------------------------------------------------------------
// the job panel

const JOB_TITLES = { apply: "Застосовую зміни: озвучення і збирання", proxy: "Готую копію відео для перегляду" };
const JOB_STATES = { running: "виконується", done: "готово", failed: "не вдалося", cancelled: "скасовано", idle: "" };

async function startJob(kind) {
  try {
    await flushSaves();
    await api.startJob(kind);
  } catch (e) {
    el.status.textContent = explain(e);
    el.status.className = "bad";
    if (!(e instanceof ApiError && e.message === "busy")) return;
  }
  watchJob(true);
}

function watchJob(open) {
  if (open) el.job.hidden = false;
  if (S.job.timer) return;
  S.job.seq = -1;
  S.job.running = true;
  renderStatus();
  const poll = async () => {
    S.job.timer = 0;
    let j;
    try {
      j = await api.job(S.job.next);
    } catch (e) {
      el.jobState.textContent = explain(e);
      el.jobState.className = "bad";
      S.job.running = false;
      renderStatus();
      return;
    }
    if (j.seq !== S.job.seq) {  // a job this page has not seen: read its log from the start
      S.job.seq = j.seq;
      el.jobLog.textContent = "";
      if (S.job.next !== 0) { S.job.next = 0; S.job.timer = setTimeout(poll, 0); return; }
    }
    S.job.next = j.next;
    S.job.kind = j.kind;
    if (j.lines.length) {
      const stick = el.jobLog.scrollTop + el.jobLog.clientHeight >= el.jobLog.scrollHeight - 8;
      el.jobLog.append(j.lines.join("\n") + "\n");
      if (stick) el.jobLog.scrollTop = el.jobLog.scrollHeight;
    }
    el.jobTitle.textContent = JOB_TITLES[j.kind] || "";
    el.jobProgress.textContent = j.progress;
    el.jobState.textContent = `${JOB_STATES[j.state] || j.state} · ${Math.round(j.seconds)} с`;
    el.jobState.className = j.state === "failed" ? "bad" : j.state === "done" ? "ok" : "";
    el.jobCancel.hidden = j.state !== "running";
    if (j.state === "running") { S.job.timer = setTimeout(poll, 600); return; }
    S.job.running = false;
    S.job.next = 0;
    await jobEnded(j);
  };
  poll();
}

async function jobEnded(j) {
  try {
    await loadProject();
    if (j.kind === "apply") await openPart(S.partN, { keep: true });
    else if (S.part) player.setPart({ start: S.part.start, end: S.part.end }, S.part.dub);
  } catch (e) { /* the status line already says what is wrong */ }
  if (j.state === "done") setTimeout(() => { if (!S.job.running) el.job.hidden = true; }, 2500);
  else el.job.hidden = false;
}

el.apply.addEventListener("click", () => startJob("apply"));
el.jobCancel.addEventListener("click", () => api.cancelJob().catch(() => {}));
el.jobClose.addEventListener("click", () => { el.job.hidden = true; });

// ---------------------------------------------------------------------------------------------

async function boot() {
  try {
    const p = await loadProject();
    const first = p.parts.find((x) => x.translated) || p.parts[0];
    if (first) await openPart(first.n);
    if (p.job.state === "running") watchJob(true);
  } catch (e) {
    put(el.lines, h("div", { class: "banner" }, explain(e)));
  }
}

boot();
