"""One background job of the web editor: the pipeline run behind «Застосувати», or the proxy video.

The job is a child process in its own process group, so cancelling it also ends the stage
subprocesses it spawned (AGENTS.md: orphans keep writing into the work folder).
"""

from __future__ import annotations

import codecs
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque

KEEP_LINES = 500


class LogBuffer:
    """Console output as numbered lines. Text that ended with a carriage return (a progress bar) is
    not a line: it is the `progress` text, replaced by the next one."""

    def __init__(self, keep: int = KEEP_LINES):
        self.lines: deque[str] = deque(maxlen=keep)
        self.total = 0  # lines ever committed; the last `len(lines)` of them are kept
        self.progress = ""
        self._buf = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, data: bytes) -> None:
        for ch in self._decoder.decode(data):
            if ch == "\n":
                text = self._buf or self.progress
                self._buf = self.progress = ""
                if text.strip():
                    self.lines.append(text.rstrip())
                    self.total += 1
            elif ch == "\r":
                if self._buf.strip():
                    self.progress = self._buf.rstrip()
                self._buf = ""
            else:
                self._buf += ch

    def since(self, n: int) -> tuple[list[str], int]:
        """(lines numbered n and later that are still kept, the number of the next line)."""
        first = self.total - len(self.lines)
        return list(self.lines)[max(0, n - first):], self.total

    @property
    def current(self) -> str:
        return self._buf.strip() or self.progress


def popen_group(platform: str = sys.platform) -> dict:
    """Popen arguments that give the child its own process group."""
    if platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def kill_command(pid: int, platform: str = sys.platform) -> list[str] | None:
    """The command that ends a job with all its children; None where a signal to the group does it."""
    return ["taskkill", "/PID", str(pid), "/T", "/F"] if platform == "win32" else None


def job_env(base: dict) -> dict:
    """Unbuffered UTF-8 output; the child must not open a browser or inherit a port of ours."""
    return {**base, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


class JobRunner:
    """At most one job at a time; its state and log stay readable after it ends."""

    def __init__(self):
        self._lock = threading.Lock()
        self.kind: str | None = None
        self.proc: subprocess.Popen | None = None
        self.log = LogBuffer()
        self.state = "idle"  # idle | running | done | failed | cancelled
        self.started = 0.0
        self.ended = 0.0
        self.seq = 0  # a number per job, so the page can tell a new job from the one it was watching

    @property
    def running(self) -> bool:
        return self.state == "running"

    def start(self, kind: str, cmd: list[str], *, cwd: str | None = None) -> bool:
        with self._lock:
            if self.running:
                return False
            self.kind, self.log, self.state = kind, LogBuffer(), "running"
            self.started, self.ended, self.seq = time.time(), 0.0, self.seq + 1
            try:
                self.proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, env=job_env(dict(os.environ)), **popen_group())
            except OSError as e:
                self.log.feed(f"{e}\n".encode())
                self.state, self.ended, self.proc = "failed", time.time(), None
                return True
            threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
            return True

    def _pump(self, proc: subprocess.Popen) -> None:
        while True:
            data = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
            if not data:
                break
            self.log.feed(data)
        code = proc.wait()
        with self._lock:
            if self.proc is proc:
                self.log.feed(b"\n")
                if self.state == "running":
                    self.state = "done" if code == 0 else "failed"
                self.ended = time.time()

    def cancel(self) -> bool:
        with self._lock:
            proc = self.proc
            if not self.running or proc is None:
                return False
            self.state = "cancelled"
        cmd = kill_command(proc.pid)
        try:
            if cmd:
                subprocess.run(cmd, capture_output=True)
            else:
                os.killpg(proc.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
        return True

    def status(self, since: int = 0) -> dict:
        lines, nxt = self.log.since(since)
        return {"kind": self.kind, "state": self.state, "seq": self.seq, "lines": lines, "next": nxt,
                "progress": self.log.current if self.running else "",
                "seconds": round((self.ended or time.time()) - self.started, 1) if self.started else 0.0}
