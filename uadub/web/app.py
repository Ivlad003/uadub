"""The web editor's server: JSON for the page, the media files and one background job."""

from __future__ import annotations

import json
import os
import secrets
import socket
import sys
import threading
import webbrowser
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .. import audio as A
from ..config import Options
from .. import stress
from . import media as M
from .jobs import JobRunner
from .preview import Previewer
from .project import (Conflict, Part, ensure_review, line_records, load_parts, project_info, review_valid,
                      save_line, says_word)

STATIC = Path(__file__).parent / "static"
DEFAULT_PORT = 8717
MAX_BODY = 64 * 1024
CSP = "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"


class Static(StaticFiles):
    """The page's own files, revalidated on every load: an upgraded uadub must not run a cached script."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


class Refused(Exception):
    def __init__(self, status: int, error: str, **extra):
        super().__init__(error)
        self.status, self.body = status, {"error": error, **extra}


def check_access(path: str, host: str, cookie: str | None, query_token: str | None, *, token: str, port: int) -> str:
    """"ok", "login" (a correct token in the address: set the cookie) or "forbidden".

    The Host check stops DNS rebinding; the cookie (SameSite=Strict, set only from the address the
    CLI printed) stops other pages in the browser from reading the video or starting a job."""
    same = lambda a, b: secrets.compare_digest(a.encode(), b.encode())  # noqa: E731
    if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
        return "forbidden"
    if path == "/" and query_token and same(query_token, token):
        return "login"
    if path.startswith("/static/"):
        return "ok"
    return "ok" if cookie and same(cookie, token) else "forbidden"


class Access:
    def __init__(self, app, *, token: str, port: int):
        self.app, self.token, self.port, self.cookie = app, token, port, f"uadub_{port}"

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        verdict = check_access(request.url.path, request.headers.get("host", ""), request.cookies.get(self.cookie),
                               request.query_params.get("t"), token=self.token, port=self.port)
        if verdict == "login":
            response = RedirectResponse("/", status_code=303)
            response.set_cookie(self.cookie, self.token, httponly=True, samesite="strict", path="/")
        elif verdict == "forbidden":
            response = PlainTextResponse("Доступ лише за адресою, яку надрукувала команда uadub --web "
                                         "(відкрийте її ще раз із термінала).", status_code=403)
        else:
            return await self.app(scope, receive, send)
        await response(scope, receive, send)


class Editor:
    """The state behind the routes: one work folder, one job runner, one stress dictionary."""

    def __init__(self, master: Path, apply_cmd: list[str] | None = None, previewer=None):
        self.master = Path(master)
        self.runner = JobRunner()
        self.previewer = previewer or Previewer()
        self.apply_cmd = apply_cmd or [sys.executable, "-m", "uadub.cli", "--rerun", str(self.master)]
        self._probe: tuple[str, dict] | None = None
        self._proxy_tried = False

    def opt(self) -> Options:
        return Options.load(self.master / "options.json")

    def part(self, n: int) -> Part:
        part = next((p for p in load_parts(self.master) if p.n == n), None)
        if part is None:
            raise Refused(404, "part")
        return part

    def applying(self) -> bool:
        return self.runner.running and self.runner.kind == "apply"

    def preview(self, part: Part) -> tuple:
        """(the stress row of a line, whether it is the full StyleTTS2 one) — see `Previewer.for_work`."""
        return self.previewer.for_work(part.work, self.opt())

    def file_preview(self, part: Part):
        """The preview that goes into review.md's НАГОЛОСИ lines: the full one only, as the CLI writes it."""
        fn, full = self.preview(part)
        return fn if full else None

    # ---- media -------------------------------------------------------------
    def _input(self) -> tuple[Path, dict | None]:
        src = Path(self.opt().input)
        if not src.exists():
            return src, None
        key = f"{src}:{M.version(src)}"
        if self._probe is None or self._probe[0] != key:
            self._probe = (key, A.probe(src))
        return src, self._probe[1]

    def input_file(self) -> Path | None:
        """What the player loads: the input itself, or its proxy when a browser cannot play it."""
        src, info = self._input()
        if info is None:
            return None
        if M.browser_playable(info, src.suffix):
            return src
        proxy = M.proxy_path(self.master, video=bool(A.streams(info, "video")))
        return proxy if proxy.exists() else None

    def input_media(self) -> dict:
        src, info = self._input()
        if info is None:
            return {"url": None, "state": "missing", "video": False}
        video = bool(A.streams(info, "video"))
        path = self.input_file()
        if path is not None:
            return {"url": f"/media/input?v={M.version(path)}", "state": "original" if path == src else "proxy",
                    "video": video}
        if not self.runner.running and not self._proxy_tried:
            self.start_proxy()
        making = self.runner.running and self.runner.kind == "proxy"
        return {"url": None, "state": "making" if making else "needed", "video": video}

    def start_proxy(self) -> bool:
        src, info = self._input()
        if info is None:
            return False
        self._proxy_tried = True
        proxy = M.proxy_path(self.master, video=bool(A.streams(info, "video")))
        return self.runner.start("proxy", [sys.executable, "-m", "uadub.web.media", "proxy", str(src), str(proxy)])

    # ---- data --------------------------------------------------------------
    def project(self) -> dict:
        info = project_info(self.master)
        for p, part in zip(info["parts"], load_parts(self.master)):
            dub = M.dub_file(part.work)
            p["dub"] = f"/media/parts/{part.n}/dub?v={M.version(dub)}" if dub else None
        info["media"] = self.input_media()
        info["job"] = self.runner.status(since=1 << 60)
        return info

    def lines(self, n: int) -> dict:
        part = self.part(n)
        opt = self.opt()
        exported = False if self.applying() else ensure_review(part.work, opt, self.file_preview(part))
        return {"lines": line_records(part.work), "exported": exported,
                "editable": review_valid(part.work) and opt.only != "transcript"}

    def stress_rows(self, n: int) -> dict:
        part = self.part(n)
        fn, full = self.preview(part)
        return {"full": full, "lines": {str(r["id"]): fn(r["uk"], r["tts"]) for r in line_records(part.work)}}

    def save(self, n: int, uid: int, body: dict) -> dict:
        part, opt = self.part(n), self.opt()
        if opt.only == "transcript":
            raise Refused(409, "readonly")
        base = body.get("base")
        if base is not None and not (isinstance(base, dict) and all(isinstance(base.get(k), str) for k in ("uk", "tts"))):
            raise Refused(400, "base")
        fn, _ = self.preview(part)
        to_file = self.file_preview(part)
        if not review_valid(part.work) and not self.applying():
            ensure_review(part.work, opt, to_file)
        try:
            record, note = save_line(part.work, uid, body.get("uk"), body.get("tts", ""), base, preview=to_file)
        except Conflict as c:
            raise Refused(409, "conflict", line=c.record) from None
        except KeyError:
            raise Refused(404, "line") from None
        except ValueError:
            raise Refused(400, "text") from None
        except LookupError:
            raise Refused(409, "stale") from None
        record["stress"] = fn(record["uk"], record["tts"])
        return {"line": record, "note": note}

    def add_stress(self, body: dict) -> dict:
        scope, word = body.get("scope"), body.get("word")
        if not isinstance(word, str) or len(word) > 80:
            raise Refused(400, "word")
        if scope == "all":
            paths = [stress.DEFAULT_DICT]  # looked up now: the tests point it at a temp file
        elif scope == "video":
            parts = [p for p in load_parts(self.master) if p.work.is_dir()]
            if len(parts) > 1:  # a long video: an entry re-voices a part, so it goes where the word is said
                parsed = stress.parse_marked(word.strip())
                parts = [p for p in parts if p.n == body.get("part") or (parsed and says_word(p.work, parsed[0]))]
            paths = [p.work / "stress.txt" for p in parts]
        elif scope == "part" and isinstance(body.get("part"), int):
            paths = [self.part(body["part"]).work / "stress.txt"]
        else:
            raise Refused(400, "scope")
        try:
            return {"entry": [stress.set_entry(p, word) for p in paths][0], "files": len(paths)}
        except (ValueError, IndexError):
            raise Refused(400, "word") from None

    def start_job(self, kind) -> dict:
        if kind == "proxy":
            started = self.start_proxy()
        elif kind == "apply":
            opt = self.opt()
            if opt.only == "transcript":
                raise Refused(409, "readonly")
            if not Path(opt.input).exists():
                raise Refused(409, "missing_input")
            started = self.runner.start("apply", self.apply_cmd)
        else:
            raise Refused(400, "kind")
        if not started:
            raise Refused(409, "busy", job=self.runner.status(since=1 << 60))
        return self.runner.status()


async def _json(request: Request) -> dict:
    data = await request.body()
    if len(data) > MAX_BODY:
        raise Refused(413, "large")
    try:
        body = json.loads(data or b"{}")
    except ValueError:
        raise Refused(400, "json") from None
    if not isinstance(body, dict):
        raise Refused(400, "json")
    return body


def _int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def create_app(master: Path, *, token: str, port: int, apply_cmd: list[str] | None = None, previewer=None) -> Starlette:
    ed = Editor(master, apply_cmd, previewer)

    def api(fn):
        async def endpoint(request: Request):
            try:
                body = await _json(request) if request.method in ("PUT", "POST") else {}
                result = await run_in_threadpool(fn, request, body)
            except Refused as r:
                return JSONResponse(r.body, status_code=r.status, headers={"Cache-Control": "no-store"})
            return JSONResponse(result, headers={"Cache-Control": "no-store"})

        return endpoint

    def file(fn):
        async def endpoint(request: Request):
            try:
                path = await run_in_threadpool(fn, request)
            except Refused as r:
                return JSONResponse(r.body, status_code=r.status)
            if path is None:
                return JSONResponse({"error": "file"}, status_code=404)
            return FileResponse(path, media_type=M.MIME.get(path.suffix.lower()))

        return endpoint

    part_n = lambda request: request.path_params["n"]  # noqa: E731

    def stress_variants(request: Request, body: dict) -> dict:
        word = request.query_params.get("word", "")
        if not word or len(word) > 80:
            raise Refused(400, "word")
        parts = load_parts(ed.master)
        n = _int(request.query_params.get("part"), parts[0].n)
        return stress.variants(word, ed.part(n).work)

    async def index(request: Request):
        return FileResponse(STATIC / "index.html", headers={
            "Cache-Control": "no-store", "Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer"})

    routes = [
        Route("/", index),
        Route("/api/project", api(lambda r, b: ed.project())),
        Route("/api/parts/{n:int}/lines", api(lambda r, b: ed.lines(part_n(r)))),
        Route("/api/parts/{n:int}/stress", api(lambda r, b: ed.stress_rows(part_n(r)))),
        Route("/api/parts/{n:int}/lines/{id:int}", api(lambda r, b: ed.save(part_n(r), r.path_params["id"], b)),
              methods=["PUT"]),
        Route("/api/stress/variants", api(stress_variants)),
        Route("/api/stress", api(lambda r, b: ed.add_stress(b)), methods=["PUT"]),
        Route("/api/job", api(lambda r, b: ed.runner.status(_int(r.query_params.get("since")))), methods=["GET"]),
        Route("/api/job", api(lambda r, b: ed.start_job(b.get("kind"))), methods=["POST"]),
        Route("/api/job", api(lambda r, b: {"cancelled": ed.runner.cancel()}), methods=["DELETE"]),
        Route("/media/input", file(lambda r: ed.input_file())),
        Route("/media/parts/{n:int}/dub", file(lambda r: M.dub_file(ed.part(part_n(r)).work))),
        Route("/media/parts/{n:int}/clips/{id:int}", file(lambda r: M.clip_file(ed.part(part_n(r)).work, r.path_params["id"]))),
        Mount("/static", Static(directory=STATIC)),
    ]
    app = Starlette(routes=routes)
    app.state.editor = ed
    app.add_middleware(Access, token=token, port=port)
    return app


def pick_port(preferred: int, tries: int = 20) -> int:
    """The preferred port, the next free one after it, or any free one."""
    for port in [*range(preferred, preferred + tries), 0]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return s.getsockname()[1]
    raise OSError("no free port")


def serve(master: Path, *, apply_cmd: list[str] | None = None, open_browser: bool = True) -> None:
    import uvicorn

    port = pick_port(_int(os.environ.get("UADUB_WEB_PORT"), DEFAULT_PORT))
    token = secrets.token_urlsafe(18)
    app = create_app(master, token=token, port=port, apply_cmd=apply_cmd)
    url = f"http://127.0.0.1:{port}/?t={token}"
    print(f"Вебредактор: {url}\n   Робоча папка: {master}\n   Адреса працює лише на цьому комп'ютері. "
          f"Ctrl+C — зупинити.", flush=True)
    if open_browser and not os.environ.get("UADUB_WEB_NO_OPEN"):
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    finally:
        if app.state.editor.runner.cancel():
            print("Зупинено завдання, яке ще виконувалося. Запустіть «Застосувати» знову, щоб завершити.", flush=True)
