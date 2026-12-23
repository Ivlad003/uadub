"""The stress row: a line with the stress marks the synthesiser will get, in the `+` notation of review.md."""

from __future__ import annotations

import threading
from pathlib import Path

MAX_CACHE = 20000


class Previewer:
    """One stress dictionary (with its Stanza tagger) for the whole server, loaded on first use.

    It is the one model-like thing the server process holds; `review.export_review` loads the same
    in the CLI's main process. StyleTTS2 and the cloud voice take a stress for every word, so their
    folders get the full row; the other voices, and a machine without the dictionary, get the user's
    own marks and dictionary words (`StressFixer`, no model)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stressify = None
        self._failed = False
        self._fixers: dict[tuple, object] = {}
        self._cache: dict[tuple, str] = {}

    def _load(self) -> bool:
        if self._stressify is None and not self._failed:
            try:
                import logging

                logging.getLogger("stanza").setLevel(logging.ERROR)
                from ukrainian_word_stress import Stressifier, StressSymbol

                self._stressify = Stressifier(stress_symbol=StressSymbol.CombiningAcuteAccent)
            except Exception:
                self._failed = True  # not installed, or its model is not downloaded
        return self._stressify is not None

    def for_work(self, work: Path, opt) -> tuple:
        """(`(uk, tts) -> the line with its stress marks`, full): `full` when every word is stressed
        the way StyleTTS2 will read it, False when only the user's marks and dictionaries are shown."""
        from ..stress import StressFixer, default_dict_paths, dict_fingerprint

        paths = default_dict_paths(opt.stress_dict, work)
        with self._lock:
            full = opt.engine in ("st", "cloud") and self._load()
            key = (str(work), opt.stress, opt.engine, full, dict_fingerprint(paths))
            fixer = self._fixers.get(key)
            if fixer is None:  # the user's dictionaries changed (or a new folder): read them again
                self._fixers = {k: v for k, v in self._fixers.items() if k[0] != str(work)}
                fixer = self._fixers[key] = StressFixer("off" if opt.stress == "off" else "dict", paths, target="acute")
                if opt.engine == "omni":  # the clone voice gets the user's words only, not the built-in list
                    fixer.user = StressFixer("off" if opt.stress == "off" else "dict", paths, target="arpa").user

        def preview(uk: str, tts: str) -> str:
            from ..review import to_plus
            from ..translate import speech_text
            from ..tts import prepare_st_text

            ck = (key, uk, tts)
            with self._lock:
                if ck not in self._cache:
                    if len(self._cache) >= MAX_CACHE:
                        self._cache.clear()
                    marked = fixer.apply(speech_text({"uk": uk, "tts": tts}))
                    self._cache[ck] = to_plus(prepare_st_text(marked, self._stressify) if full else marked)
                return self._cache[ck]

        return preview, full
