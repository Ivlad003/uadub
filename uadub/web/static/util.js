// Small helpers: DOM building, time, and the stress notation of review.md («зам+ок»).

export const VOWELS = "аеєиіїоуюя";
const ACUTE = "\u0301";
const WORD = /[А-Яа-яЄєІіЇїҐґ'’ʼ\u0301+]+/g;

/** h("button", {class: "x", onclick: fn, title: "…"}, "text", child…) — texts are inserted as text. */
export function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k === "dataset") Object.assign(el.dataset, v);
    else if (k in el && k !== "list") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

/** Replace the children of `el`; false, null and undefined are skipped, as in h(). */
export function put(el, ...kids) {
  el.replaceChildren(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false));
}

export const $ = (sel, root = document) => root.querySelector(sel);

/** 83.26 → "01:23.3"; an hour and more → "1:02:03.4". */
export function clock(t) {
  t = Math.max(0, t || 0);
  const tenths = Math.floor(t * 10 + 1e-6);
  const s = Math.floor(tenths / 10), d = tenths % 10;
  const hh = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60), ss = s % 60;
  const two = (n) => String(n).padStart(2, "0");
  return (hh ? `${hh}:` : "") + `${two(mm)}:${two(ss)}.${d}`;
}

const isVowel = (ch) => VOWELS.includes(ch.toLowerCase());

/** «зам+ок» or «замо́к» → {plain: "замок", mark: 1}; mark is the number of the stressed vowel or null. */
export function parseWord(text) {
  let plain = "", mark = null, vowels = 0, pending = false;
  for (const ch of text) {
    if (ch === "+") { pending = true; continue; }
    if (ch === ACUTE || ch === "´") { if (vowels && mark === null) mark = vowels - 1; continue; }
    if (isVowel(ch)) { if (pending && mark === null) mark = vowels; vowels += 1; }
    pending = false;
    plain += ch;
  }
  return { plain, mark, vowels };
}

/** "замок", 1 → "зам+ок". */
export function markWord(plain, idx) {
  let v = 0, out = "";
  for (const ch of plain) {
    if (isVowel(ch)) { if (v === idx) out += "+"; v += 1; }
    out += ch;
  }
  return out;
}

/** Text → [{word: false, text} | {word: true, text, plain, mark, vowels}]; joined texts give the text back. */
export function tokens(text) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(WORD)) {
    if (m.index > last) out.push({ word: false, text: text.slice(last, m.index) });
    out.push({ word: true, text: m[0], ...parseWord(m[0]) });
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push({ word: false, text: text.slice(last) });
  return out;
}

const same = (a, b) => a.toLowerCase().replace(/[’ʼ]/g, "'") === b.toLowerCase().replace(/[’ʼ]/g, "'");

/** Which occurrence (from 0) of its word the token number `at` is, among the tokens. */
export function occurrence(toks, at) {
  let n = 0;
  for (let i = 0; i < at; i++) if (toks[i].word && same(toks[i].plain, toks[at].plain)) n += 1;
  return n;
}

/** `text` with the stress of the `nth` occurrence of `plain` set to vowel `idx`; null when it is not there. */
export function setMark(text, plain, nth, idx) {
  const toks = tokens(text);
  let n = 0;
  for (const t of toks) {
    if (!t.word || !same(t.plain, plain)) continue;
    if (n === nth) {
      t.text = markWord(t.plain, idx);
      return toks.map((x) => x.text).join("");
    }
    n += 1;
  }
  return null;
}
