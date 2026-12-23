// The player: the input video with its own sound, and the dub of the current part as a second
// audio element that follows the video. Times given to and by the player are seconds in the part.

export class Player {
  /** hooks: time(rel, playing), mode(mode), partEnd() */
  constructor(video, dub, hooks) {
    this.video = video;
    this.dub = dub;
    this.hooks = hooks;
    this.part = { start: 0, end: 0 };
    this.mode = "orig";
    this.hasDub = false;
    this.stopAt = null;   // absolute time where a "play this line" stops
    this._want = null;    // a seek asked for before the video knew its length
    this._raf = 0;
    this._dubUrl = null;
    this._lead = 0.05;    // seconds a jump of the dub is aimed ahead of the video
    this._settling = 0;   // when the last jump was made, until its result has been measured
    video.addEventListener("play", () => { this._startDub(); this._loop(); this._emit(); });
    video.addEventListener("pause", () => { this.dub.pause(); cancelAnimationFrame(this._raf); this._emit(); });
    video.addEventListener("seeked", () => { this._sync(true); this._emit(); });
    video.addEventListener("timeupdate", () => this._check());  // rAF sleeps in a hidden tab; this does not
    video.addEventListener("loadedmetadata", () => {
      if (this._want !== null) { this.video.currentTime = this._want; this._want = null; }
      this._emit();
    });
  }

  get ready() { return !!this.video.currentSrc && this.video.readyState >= 1; }
  get len() { return Math.max(0, this.part.end - this.part.start); }
  get rel() { return Math.min(this.len, Math.max(0, this.video.currentTime - this.part.start)); }
  get playing() { return !this.video.paused && !this.video.ended; }

  setSource(url) {
    if (this.video.dataset.url === (url || "")) return;
    const at = this.video.currentTime;
    this.video.dataset.url = url || "";
    if (url) { this._want = at || this.part.start; this.video.src = url; }
    else { this.video.removeAttribute("src"); this.video.load(); }
  }

  /** part: {start, end} in the input; dubUrl: the part's dub or null. Keeps the position when it is inside. */
  setPart(part, dubUrl) {
    this.stopAt = null;
    this.part = part;
    this.hasDub = !!dubUrl;
    if (dubUrl !== this._dubUrl) {
      this._dubUrl = dubUrl;
      if (dubUrl) this.dub.src = dubUrl;
      else { this.dub.removeAttribute("src"); this.dub.load(); }
    }
    if (!this.hasDub && this.mode === "dub") this.setMode("orig");
    const t = this._want ?? this.video.currentTime;
    if (t < part.start || t >= part.end - 0.05) this._goto(part.start);
    else this._sync(true);
    this._emit();
  }

  setMode(mode) {
    if (mode === "dub" && !this.hasDub) mode = "orig";
    this.mode = mode;
    this.video.muted = mode === "dub";
    if (mode === "dub") { this._sync(true); this._startDub(); }
    else this.dub.pause();
    this.hooks.mode(mode);
  }

  play() {
    if (!this.ready) return;
    if (this.rel >= this.len - 0.05) this._goto(this.part.start);
    this._run();
  }

  pause() { this.video.pause(); }

  toggle() {
    if (this.playing) this.pause();
    else { this.stopAt = null; this.play(); }
  }

  seek(rel) {
    this.stopAt = null;
    this._goto(this.part.start + Math.min(Math.max(0, rel), Math.max(0, this.len - 0.05)));
  }

  /** Play from..to of the part with the original sound ("orig") or the dub ("dub"), then stop. */
  playRange(mode, from, to) {
    if (!this.ready) return;
    this.setMode(mode);
    this._goto(this.part.start + Math.max(0, from));
    this.stopAt = this.part.start + Math.min(to, this.len);
    this._run();
  }

  _goto(t) {
    if (this.video.readyState >= 1) this.video.currentTime = t;
    else this._want = t;
    this._sync(true);
    this._emit();
  }

  _run() {
    const p = this.video.play();
    if (p) p.catch(() => {});
    this._startDub();  // here as well as on "play": some browsers want it inside the click
  }

  _startDub() {
    if (this.mode !== "dub" || !this.hasDub || this.video.paused) return;
    this._sync(true);
    const p = this.dub.play();
    if (p) p.catch(() => {});
  }

  /** Keep the dub on the video's clock. A big gap is closed by a jump, aimed ahead by the time the
   *  last jump took to start sounding; a small one by playing up to 8 % faster or slower. */
  _sync(jump) {
    if (this.mode !== "dub" || !this.hasDub) return;
    const want = Math.max(0, (this._want ?? this.video.currentTime) - this.part.start);
    const drift = this.dub.currentTime - want;
    const now = performance.now();
    if (this._settling && !jump) {
      if (now - this._settling < 400 || this.dub.paused || this.dub.seeking) return;
      this._lead = Math.min(0.5, Math.max(0, this._lead - drift));  // where the jump landed → aim better next time
      this._settling = 0;
    }
    if (jump || Math.abs(drift) > 0.15) {
      const moving = !this.video.paused;
      if (moving || Math.abs(drift) > 0.02) {
        try { this.dub.currentTime = want + (moving ? this._lead : 0); } catch (e) { /* not loaded yet */ }
      }
      this.dub.playbackRate = 1;
      this._settling = moving ? now : 0;
    } else {
      this.dub.playbackRate = Math.abs(drift) < 0.015 ? 1 : 1 - Math.max(-0.1, Math.min(0.1, drift)) * 0.8;
    }
  }

  _check() {
    if (this.video.paused) return false;
    const t = this.video.currentTime;
    if (this.stopAt !== null) {
      // a line of the dub ends when the dub has played it: the dub may start a moment after the video
      const heard = this.mode === "dub" && this.hasDub && !this.dub.paused ? this.part.start + this.dub.currentTime : t;
      if (heard >= this.stopAt || t >= this.stopAt + 0.4) {
        this.stopAt = null;
        this.pause();
        return false;
      }
    }
    if (this.len && t >= this.part.end - 0.02) {
      this.pause();
      this.hooks.partEnd();
      return false;
    }
    this._sync(false);
    this._emit();
    return true;
  }

  _loop() {
    cancelAnimationFrame(this._raf);
    const step = () => { if (this._check()) this._raf = requestAnimationFrame(step); };
    this._raf = requestAnimationFrame(step);
  }

  _emit() { this.hooks.time(this.rel, this.playing); }
}
