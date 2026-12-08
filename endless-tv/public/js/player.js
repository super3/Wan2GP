// Plays a channel live: the clip that is on now, from where it is now, then the next ones without a gap. Two stacked
// <video> elements take turns: while one plays, the other loads the next clip, and they swap when it ends. The clock is
// the server's (skew), so every viewer sees the same moment of the loop.
/* global Live */
(function () {
  // TV browsers (Samsung Tizen, LG webOS) decode one video at a time, so there one <video> plays the clips in turn, with a
  // short load between clips, instead of two taking turns.
  const ONE_VIDEO = /SMART-TV|SmartTV|Tizen|Web0S|webOS|NetCast|HbbTV/i.test(navigator.userAgent);
  const SOUND_KEY = 'sitback.sound';
  const VOLUME_KEY = 'sitback.volume';
  const SEEK_WAIT_MS = 3000;

  class LivePlayer {
    // onRefused(kind): the browser refused to start a clip. 'sound': it plays on muted, so the page offers sound again.
    // 'play': nothing plays (an in-app browser that autoplays nothing) until a tap calls unlock().
    // onFirstFrame({ ms, loadMs, background }): the page's first frame is on screen, ms after the page began loading and
    // loadMs after this player started loading its clip; background: the tab was hidden at some point before (the wait
    // then includes time nobody was looking). onNoFrame({ ms }): the viewer left or hid the tab before any frame showed.
    constructor(container, { muted = true, skew = 0, onClip = () => {}, onRefused = () => {}, onFirstFrame = () => {}, onNoFrame = () => {} } = {}) {
      this.container = container;
      this.onFirstFrame = onFirstFrame;
      this.framed = false;
      this.loadStarted = null;
      this.wasHidden = document.hidden;  // opened in a background tab: the wait includes time nobody was looking
      const left = () => {
        if (!this.framed && this.loadStarted !== null && !this.wasHidden) {
          this.framed = true;  // once
          onNoFrame({ ms: Math.round(performance.now()) });
        }
      };
      window.addEventListener('pagehide', left);
      document.addEventListener('visibilitychange', () => {
        if (document.hidden) {
          left();
          this.wasHidden = true;
        }
      });
      this.skew = skew;
      this.muted = muted;
      this.volume = LivePlayer.rememberedVolume();
      this.onClip = onClip;
      this.onRefused = onRefused;
      this.stopped = false;
      this.channel = null;
      this.generation = 0;
      this.videos = ONE_VIDEO ? [this.makeVideo()] : [this.makeVideo(), this.makeVideo()];
      this.active = 0;
      this.poster = document.createElement('img');
      this.poster.alt = '';
      this.poster.decoding = 'async';
      this.poster.hidden = true;
      container.append(this.poster, ...this.videos);
      document.addEventListener('visibilitychange', () => {
        if (!document.hidden && this.channel) this.sync();
      });
    }

    // The viewer's sound choice, kept for the visit (the tab's sessionStorage). The guide and the watch page are separate
    // pages that each started muted, so clicking the guide's video turned off the sound just turned on. A page now starts
    // with the remembered choice; a browser that allows sound only after a tap on the page itself (iPhones) refuses it,
    // and the page offers its sound button again (onRefused 'sound').
    static rememberedSound() {
      try {
        return sessionStorage.getItem(SOUND_KEY) === 'on';
      } catch (error) {  // storage blocked (some private windows): start muted
        return false;
      }
    }

    static rememberSound(on) {
      try {
        sessionStorage.setItem(SOUND_KEY, on ? 'on' : 'off');
      } catch (error) {}  // storage blocked: the choice lasts this page
    }

    // The viewer's volume (0.05 to 1), kept across visits (localStorage). Silence is the mute button's job, so a volume of 0
    // is never kept: dragging the bar to 0 mutes, and turning the sound on again comes back at the level it had.
    static rememberedVolume() {
      try {
        const kept = parseFloat(localStorage.getItem(VOLUME_KEY));
        return kept >= 0.05 && kept <= 1 ? kept : 1;
      } catch (error) {
        return 1;
      }
    }

    static rememberVolume(volume) {
      try {
        localStorage.setItem(VOLUME_KEY, String(volume));
      } catch (error) {}
    }

    // Whether the page can set a video's volume. iPhones and iPads cannot (the hardware buttons set it, and video.volume
    // always reads 1), so the pages show no volume bar there.
    static volumeWorks() {
      const video = document.createElement('video');
      video.volume = 0.5;
      return video.volume === 0.5;
    }

    // Whether a clip is playing now (not paused, loading or between clips): what watch time counts.
    get playing() {
      const video = this.videos[this.active];
      return Boolean(this.channel) && !video.paused && video.readyState >= 2;
    }

    makeVideo() {
      const video = document.createElement('video');
      video.muted = true;
      video.volume = LivePlayer.rememberedVolume();
      video.playsInline = true;
      video.preload = 'auto';
      video.setAttribute('playsinline', '');
      video.addEventListener('ended', () => {
        if (video === this.videos[this.active]) this.advance();
      });
      return video;
    }

    now() {
      return Date.now() + this.skew;
    }

    // A channel's new data (the pages reload it every minute). The clip playing plays on when it is still the one on now,
    // as when clips are added to a channel on air live: only the list it continues into changes.
    setChannel(channel) {
      const before = this.channel;
      this.channel = channel;
      if (this.position && before && channel && before.id === channel.id && before.loopStart === channel.loopStart) {
        if (before.clips.map((c) => c.id).join() === channel.clips.map((c) => c.id).join()) return;
        const expected = Live.livePosition(channel.clips, this.now(), channel.loopStart);
        if (expected && expected.clip.id === this.position.clip.id) {
          this.position = Object.assign({}, this.position, { index: expected.index, clips: expected.clips });
          this.preloadNext();
          return;
        }
      }
      this.sync();  // another channel, another loop, or the clock has moved on (nothing was on, or a clip went)
    }

    setMuted(muted) {
      this.muted = muted;
      this.videos[this.active].muted = muted;
    }

    setVolume(volume) {
      this.volume = volume;
      this.videos.forEach((video) => { video.volume = volume; });
    }

    // Call from inside a tap (a sound or channel button), synchronously. Phones let video start with sound only from a
    // tap, and an iPhone only the <video> that a tap started: the next clip's <video>, started by the player on its own
    // when the clip before ends, was refused and the picture stopped. So every <video> is started here: the one on
    // screen keeps playing, or, stopped, picks up the live moment again; the others are paused again at once, and may
    // then start with sound when their turn comes. They are started muted: an iPhone plays one video with sound at a
    // time, and starting another with sound, even for a moment, paused the one on screen (Turn on sound stopped the
    // picture). A start inside a tap lets a video play with sound later all the same.
    unlock() {
      const stopped = this.stopped;
      this.stopped = false;
      this.videos.forEach((video, i) => {
        if (!video.getAttribute('src')) return;
        const onScreen = i === this.active && video.classList.contains('on') && !stopped;
        video.muted = onScreen ? this.muted : true;
        const result = video.play();
        if (result && typeof result.catch === 'function') result.catch(() => {});
        if (!onScreen) video.pause();
      });
      if (stopped) this.sync();
    }

    // Plays `video`, and when the browser refuses (above), plays it muted instead or tells the page that a tap is needed.
    play(video) {
      const result = video.play();
      if (!result || typeof result.catch !== 'function') return;  // older browsers: no promise
      result.catch((error) => {
        // an AbortError is a pause or a new clip on purpose; only a refusal (NotAllowedError) of the clip on screen counts
        if (!error || error.name !== 'NotAllowedError' || video !== this.videos[this.active]) return;
        if (!video.muted) {
          this.setMuted(true);
          this.onRefused('sound');
          this.play(video);
        } else {
          this.stopped = true;
          this.onRefused('play');
        }
      });
    }

    // Starts the clip that is on now, from where it is now.
    sync() {
      const generation = ++this.generation;
      let position = this.channel && Live.livePosition(this.channel.clips, this.now(), this.channel.loopStart);
      if (position && position.clip.duration - position.offset < 1) position = this.following(position);  // about to end: start the next one
      for (const video of this.videos) {
        video.pause();
        video.classList.remove('on');
      }
      if (!position) {
        this.showPoster();
        const wait = this.channel && this.channel.loopStart - this.now();
        if (wait > 0) {  // a channel going on air live: start at its loop start
          setTimeout(() => {
            if (generation === this.generation) this.sync();
          }, Math.min(wait + 50, 3600000));
        }
        return;
      }
      this.showLoadingPoster();  // the channel's still until the first frame is there: on a slow connection, not black
      if (this.loadStarted === null) this.loadStarted = performance.now();
      this.position = position;
      for (const other of this.videos) {  // shown while a clip loads, instead of black
        if (this.channel.poster) other.poster = this.channel.poster;
        else other.removeAttribute('poster');
      }
      const video = this.videos[this.active];
      const startedAt = this.now();
      this.load(video, position.clip.url, () => {
        if (generation !== this.generation) return;
        // the loop kept going while the clip loaded
        const at = Math.min(position.offset + (this.now() - startedAt) / 1000, Math.max(0, position.clip.duration - 0.05));
        this.seek(video, at, () => {
          if (generation === this.generation) this.show(video);
        });
      });
      this.preloadNext();
      this.onClip(position);
    }

    load(video, url, ready) {
      if (video.dataset.url === url && video.readyState >= 1) {
        ready();
        return;
      }
      video.dataset.url = url;
      video.src = url;
      video.addEventListener('loadedmetadata', ready, { once: true });
      video.load();
    }

    // Moves `video` to `time`, then calls done() once that frame is there to show. A video put on screen sooner (it used to
    // be, at loadedmetadata) shows what it had before the frame: the channel's poster, a still from another clip, or the
    // last frame of the channel playing before, so picking a show in the guide flashed another show first. A seek that
    // never reports back (an old TV browser) still ends in done() after SEEK_WAIT_MS.
    seek(video, time, done) {
      let finished = false;
      let timer = null;
      const finish = () => {
        if (finished) return;
        finished = true;
        clearTimeout(timer);
        video.removeEventListener('seeked', finish);
        done();
      };
      video.addEventListener('seeked', finish);
      timer = setTimeout(finish, SEEK_WAIT_MS);
      video.currentTime = time;
    }

    show(video) {
      video.muted = this.muted;
      video.volume = this.volume;
      this.play(video);
      video.classList.add('on');
      for (const other of this.videos) if (other !== video) other.classList.remove('on');
      this.poster.hidden = true;
      if (!this.framed) {
        this.framed = true;
        const now = performance.now();
        this.onFirstFrame({ ms: Math.round(now), loadMs: Math.round(now - this.loadStarted), background: this.wasHidden });
      }
    }

    // The videos stay see-through (opacity 0) until a clip's frame is ready, which on a slow connection takes seconds:
    // the channel's poster shows under them meanwhile. show() hides it again.
    showLoadingPoster() {
      const src = this.channel && this.channel.poster;
      if (!src) {
        this.poster.hidden = true;
      } else if (this.poster.getAttribute('src') === src && this.poster.complete) {
        this.poster.hidden = false;
      } else {
        // hidden until this channel's still has loaded, so another channel's still never shows in the meantime
        this.poster.hidden = true;
        this.poster.onload = () => {
          if (this.poster.getAttribute('src') === src && !this.videos.some((video) => video.classList.contains('on'))) {
            this.poster.hidden = false;
          }
        };
        this.poster.src = src;
      }
    }

    preloadNext() {
      if (this.videos.length < 2) return;
      const { clips, index } = this.position;
      const next = clips[(index + 1) % clips.length];
      const other = this.videos[1 - this.active];
      if (other.dataset.url !== next.url) {
        other.dataset.url = next.url;
        other.src = next.url;
        other.load();
      }
    }

    // The clip after `position`, from its start.
    following(position) {
      const { clips, index } = position;
      const nextIndex = (index + 1) % clips.length;
      return { index: nextIndex, clip: clips[nextIndex], offset: 0, clips };
    }

    // The clip ended: the next one plays from its start. The loop clock can be a moment behind the video (still in the
    // clip that ended) or just into the next clip; only when it is well past that (a tab or a TV that slept) does the
    // player jump to the clock. (Re-reading the clock while it lagged picked the ended clip again, and some browsers,
    // TVs among them, then replayed that whole clip from its start.)
    advance() {
      const next = this.following(this.position);
      const expected = Live.livePosition(this.channel.clips, this.now(), this.channel.loopStart);
      const onTime = expected && (expected.clip.id === this.position.clip.id || (expected.clip.id === next.clip.id && expected.offset <= 3));
      if (!onTime) {
        this.sync();
        return;
      }
      if (this.videos.length < 2) {  // one video (TVs): load the next clip into it
        const generation = ++this.generation;
        const video = this.videos[this.active];
        this.position = next;
        this.load(video, next.clip.url, () => {
          if (generation !== this.generation) return;
          video.currentTime = 0;
          this.show(video);
        });
        this.onClip(next);
        return;
      }
      this.active = 1 - this.active;  // two videos: the preloaded one takes over
      const video = this.videos[this.active];
      video.currentTime = 0;
      this.show(video);
      this.videos[1 - this.active].pause();
      this.position = next;
      this.preloadNext();
      this.onClip(next);
    }

    showPoster() {
      this.position = null;
      this.showLoadingPoster();
      this.onClip(null);
    }
  }

  self.LivePlayer = LivePlayer;
})();
