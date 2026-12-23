// The server's JSON API. Every call resolves to the body; a refusal throws an ApiError with it.

export class ApiError extends Error {
  constructor(status, body) {
    super(body && body.error ? body.error : `http ${status}`);
    this.status = status;
    this.body = body || {};
  }
}

async function call(method, url, body, keepalive = false) {
  let response;
  try {
    response = await fetch(url, {
      method, keepalive, credentials: "same-origin",
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (e) {
    throw new ApiError(0, { error: "offline" });
  }
  let data = null;
  try { data = await response.json(); } catch (e) { /* a refusal page of the access check is plain text */ }
  if (!response.ok) throw new ApiError(response.status, data);
  return data;
}

export const api = {
  project: () => call("GET", "/api/project"),
  lines: (n) => call("GET", `/api/parts/${n}/lines`),
  stress: (n) => call("GET", `/api/parts/${n}/stress`),
  save: (n, id, body, keepalive) => call("PUT", `/api/parts/${n}/lines/${id}`, body, keepalive),
  variants: (n, word) => call("GET", `/api/stress/variants?part=${n}&word=${encodeURIComponent(word)}`),
  addStress: (body) => call("PUT", "/api/stress", body),
  job: (since) => call("GET", `/api/job?since=${since}`),
  startJob: (kind) => call("POST", "/api/job", { kind }),
  cancelJob: () => call("DELETE", "/api/job"),
};

const MESSAGES = {
  offline: "Немає зв'язку з uadub: команду uadub --web зупинено? Запустіть її знову.",
  busy: "Уже виконується інше завдання — дочекайтеся його завершення.",
  missing_input: "Файл відео не знайдено, тому озвучити заново не вийде.",
  readonly: "Цю папку створено з --only transcript: редагувати її тут поки не можна.",
  stale: "Переклад щойно змінився — оновіть сторінку.",
  text: "Текст репліки задовгий або порожній.",
  word: "Позначте наголос в одному українському слові.",
};

export function explain(e) {
  if (e instanceof ApiError) {
    if (e.status === 403) return "Сесію не впізнано: відкрийте адресу, яку надрукувала команда uadub --web.";
    return MESSAGES[e.message] || `Помилка сервера (${e.status}: ${e.message}).`;
  }
  return String(e && e.message ? e.message : e);
}
