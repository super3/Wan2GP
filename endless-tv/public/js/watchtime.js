// Time watched per channel, for analytics. A page ticks it every few seconds with whether its player is playing (and the
// page is in view) and whether the sound is on; it reports
//   watching    when a channel has been watched 1, 5, 15, 30 and 60 minutes in one go      channel, minutes, page
//   watch-time  what was watched since the last report, when the viewer switches channel,    channel, seconds,
//               leaves or hides the page (at least MIN_REPORT_S), and while they watch:      withSound, page
//               after REPORT_AT_S seconds on a channel, then every REPORT_EVERY_S. A phone's in-app browser, closed
//               by its app, can leave the page no moment to report on leaving.
// Summing watch-time's seconds per channel gives the time watched; dividing by viewers, the average. Runs in the browser
// and, for the tests, in Node.
(function (root, factory) {
  const watchtime = factory();
  /* istanbul ignore else -- the browser path, tested by running this file in a sandbox (watchtime.test.js) */
  if (typeof module === 'object' && module.exports) module.exports = watchtime;
  else root.Watchtime = watchtime;
})(this, function () {
  const MILESTONES = [1, 5, 15, 30, 60];
  const MIN_REPORT_S = 5;
  const REPORT_AT_S = [15, 30, 60];
  const REPORT_EVERY_S = 300;

  // When the n-th report while watching is due, in seconds watched on the channel.
  function reportDue(n) {
    const last = REPORT_AT_S.length - 1;
    return n <= last ? REPORT_AT_S[n] : REPORT_AT_S[last] + REPORT_EVERY_S * (n - last);
  }

  class WatchTimer {
    constructor(page, track) {
      this.page = page;
      this.track = track;
      this.channel = null;
      this.reset();
    }

    reset() {
      this.seconds = 0;
      this.soundSeconds = 0;
      this.reported = 0;
      this.reportedSound = 0;
      this.passed = [];
      this.reports = 0;
    }

    // The channel now on (null: nothing playing). Switching reports the one before.
    setChannel(id) {
      const next = id || null;
      if (next === this.channel) return;
      this.flush();
      this.channel = next;
      this.reset();
    }

    tick(seconds, playing, sound) {
      if (!this.channel || !playing) return;
      this.seconds += seconds;
      if (sound) this.soundSeconds += seconds;
      for (const minutes of MILESTONES) {
        if (this.seconds >= minutes * 60 && this.passed.indexOf(minutes) < 0) {
          this.passed.push(minutes);
          this.track('watching', { channel: this.channel, minutes, page: this.page });
        }
      }
      if (this.seconds >= reportDue(this.reports)) {
        while (this.seconds >= reportDue(this.reports)) this.reports += 1;
        this.flush();
      }
    }

    // Reports what was watched since the last report, if it's worth one.
    flush() {
      const seconds = Math.round(this.seconds - this.reported);
      if (!this.channel || seconds < MIN_REPORT_S) return;
      const withSound = Math.round(this.soundSeconds - this.reportedSound);
      this.reported = this.seconds;
      this.reportedSound = this.soundSeconds;
      this.track('watch-time', { channel: this.channel, seconds, withSound, page: this.page });
    }
  }

  // Ticks `timer` every `everyS` seconds from the page's own state, and reports when the page is hidden or left.
  function attach(timer, win, state, everyS) {
    const doc = win.document;
    win.setInterval(() => timer.tick(everyS, !doc.hidden && state.playing(), state.sound()), everyS * 1000);
    doc.addEventListener('visibilitychange', () => { if (doc.hidden) timer.flush(); });
    win.addEventListener('pagehide', () => timer.flush());
  }

  return { WatchTimer, attach, MILESTONES, MIN_REPORT_S, REPORT_AT_S, REPORT_EVERY_S };
});
