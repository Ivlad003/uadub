"""OpenRouter client for the opt-in cloud backends (ADR-040): translation, speech recognition and
speech synthesis over HTTPS, standard library only.

NOT offline: every call sends text or audio of the video to openrouter.ai and is billed to the
user's key. Nothing here runs unless the user chose a cloud backend (`--cloud`, `--llm openrouter:…`,
`--asr-backend openrouter`, `--voice openrouter…`). The key is never printed or written anywhere.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://openrouter.ai/api/v1"
KEY_ENV = "OPENROUTER_API_KEY"
RETRY = {408, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}  # worth another try
NO_KEY = ("Для OpenRouter потрібен ключ (https://openrouter.ai/keys). Задайте змінну середовища "
          f"{KEY_ENV} або покладіть ключ одним рядком у файл {{path}}")


class OpenRouterError(RuntimeError):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


def key_file() -> Path:
    """Looked up at call time, so tests can point the home folder elsewhere."""
    return Path.home() / ".config" / "uadub" / "openrouter.key"


def find_key() -> str | None:
    key = os.environ.get(KEY_ENV, "").strip()
    if key:
        return key
    try:
        key = key_file().read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return key or None


def need_key() -> str:
    key = find_key()
    if not key:
        raise OpenRouterError(NO_KEY.format(path=key_file()))
    return key


def _explain(code: int, body: bytes) -> str:
    try:
        err = json.loads(body).get("error")
        detail = str(err.get("message") if isinstance(err, dict) else err or "")
    except Exception:
        detail = body.decode("utf-8", "replace")
    detail = " ".join(detail.split())[:300]
    known = {401: "OpenRouter не прийняв ключ (перевірте, що він чинний)",
             402: "на рахунку OpenRouter бракує коштів або вичерпано ліміт ключа",
             403: "OpenRouter відмовив у доступі до цієї моделі",
             404: "OpenRouter не знає такої моделі чи адреси",
             429: "OpenRouter обмежив частоту запитів"}
    head = known.get(code, f"OpenRouter відповів помилкою {code}")
    return f"{head}: {detail}" if detail else head


def request(path: str, body: dict | None = None, *, key: str | None = None, timeout: float = 300,
            retries: int = 3, opener=None, sleep=time.sleep) -> tuple[bytes, str]:
    """POST `body` as JSON (GET when it is None) → (response bytes, content type).

    Busy and rate-limit answers and network errors are retried with a growing pause; everything
    else raises `OpenRouterError` with a message for the user. `key=""` sends no key (the public
    model catalogue)."""
    opener = opener or urllib.request.urlopen
    headers = {"Content-Type": "application/json"}
    key = need_key() if key is None else key
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None if body is None else json.dumps(body).encode()
    last = "немає відповіді"
    for attempt in range(retries + 1):
        if attempt:
            sleep(min(30.0, 2.0 ** attempt))
        req = urllib.request.Request(API + path, data=data, headers=headers, method="GET" if body is None else "POST")
        try:
            with opener(req, timeout=timeout) as r:
                return r.read(), str(r.headers.get("Content-Type", ""))
        except urllib.error.HTTPError as e:
            message = _explain(e.code, e.read())
            if e.code not in RETRY:
                raise OpenRouterError(message, e.code) from None
            last = message
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = f"OpenRouter недоступний: {getattr(e, 'reason', e)}"
    raise OpenRouterError(last)


def _json(data: bytes) -> dict:
    try:
        out = json.loads(data)
    except Exception:
        raise OpenRouterError("OpenRouter повернув не JSON") from None
    if isinstance(out, dict) and out.get("error") and not out.get("choices") and "text" not in out:
        err = out["error"]
        raise OpenRouterError("OpenRouter: " + str(err.get("message") if isinstance(err, dict) else err)[:300])
    return out


def chat(model: str, system: str, user: str, *, max_tokens: int = 4096, temperature: float = 0.3,
         **kw) -> tuple[str, dict]:
    """One chat completion → (reply text, usage). The usage carries `cost` in USD when the provider reports it."""
    body = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    out = _json(request("/chat/completions", body, **kw)[0])
    try:
        text = out["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise OpenRouterError("OpenRouter повернув відповідь без тексту") from None
    return str(text or ""), dict(out.get("usage") or {})


def speech(model: str, text: str, voice: str | None, *, speed: float | None = None, fmt: str = "mp3",
           **kw) -> bytes:
    """Synthesised speech as an audio file in `fmt`."""
    body: dict = {"model": model, "input": text, "response_format": fmt}
    if voice:
        body["voice"] = voice
    if speed is not None and abs(speed - 1.0) > 1e-6:
        body["speed"] = round(float(speed), 3)
    data, kind = request("/audio/speech", body, **kw)
    if "json" in kind or data[:1] == b"{":
        _json(data)  # raises with the provider's message when it is an error
        raise OpenRouterError("OpenRouter повернув текст замість звуку")
    if not data:
        raise OpenRouterError("OpenRouter повернув порожній звук")
    return data


def transcribe(model: str, audio: bytes, fmt: str, *, language: str | None = None, **kw) -> dict:
    """Recognised speech with word and segment times (`verbose_json`)."""
    body: dict = {"model": model, "response_format": "verbose_json", "timestamp_granularities": ["word", "segment"],
                  "input_audio": {"data": base64.b64encode(audio).decode(), "format": fmt}}
    if language:
        body["language"] = language
    return _json(request("/audio/transcriptions", body, **kw)[0])


def speech_model(model: str, catalogue: list[dict] | None = None, **kw) -> dict:
    """What the public catalogue says about a speech model: {"voices", "formats", "speed": (min, max) | None}.
    Empty lists when the model is not listed or the catalogue cannot be read (the request then decides)."""
    if catalogue is None:
        try:
            catalogue = _json(request("/audio/speech/models", key="", timeout=30, retries=1, **kw)[0]).get("data") or []
        except OpenRouterError:
            catalogue = []
    params: dict = {}
    for m in catalogue:
        if m.get("id") == model:
            for om in m.get("output_modalities") or []:
                params.update(om.get("supported_parameters") or {})
            break
    rng = params.get("speed") or {}
    speed = (float(rng["min"]), float(rng["max"])) if "min" in rng and "max" in rng else None
    return {"voices": list((params.get("voice") or {}).get("values") or []),
            "formats": list((params.get("response_format") or {}).get("values") or []), "speed": speed}
