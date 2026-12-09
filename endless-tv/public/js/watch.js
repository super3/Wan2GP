// The watch page: one channel full screen, live, with channel up/down. The channel is ?ch=<id> (or /watch/<id>).
/* global Analytics, Api, Live, LivePlayer, Watchtime */
(function () {
  const $ = (id) => document.getElementById(id);
  const SOUND_ON = 'M4 9h4l5-4v14l-5-4H4zM16.5 8.5a5 5 0 010 7M19 6a8.5 8.5 0 010 12';
  const SOUND_LOW = 'M4 9h4l5-4v14l-5-4H4zM16.5 8.5a5 5 0 010 7';  // the speaker shows the level: one wave below half
  const SOUND_OFF = 'M4 9h4l5-4v14l-5-4H4zM17 9l5 6M22 9l-5 6';
  const state = { channels: [], index: 0, skew: 0, shift: 0, muted: !LivePlayer.rememberedSound() };  // sound on if turned on earlier this visit
  const now = () => Date.now() + state.skew + state.shift;  // shift: a link to one episode starts it from the top (Api.STARTS)
  let player;

  function channel() {
    return state.channels[state.index];
  }

  function renderInfo(position) {
    const current = channel();
    if (!current) return;
    const airing = Live.onNow(current, now());
    $('title').textContent = airing.program.title;
    // a pre-generated channel says what is playing, a live one its program's episode
    const nowPlaying = position && !current.live ? `Now playing: ${Live.clipName(position.clip)}` : airing.program.episode;
    $('episode').textContent = [current.name, nowPlaying].filter(Boolean).join(' · ');
    if (current.logo) {
      $('logo').src = current.logo;
      $('logo').alt = current.name;
    }
    $('logo').hidden = !current.logo;
    $('chNum').textContent = String(current.number);
    $('livePill').hidden = !position || !current.live;  // only a channel that runs live says so
    $('clipInfo').textContent = position ? '' : 'No clips yet';
    document.title = `${current.name} · SitBack`;
  }

  // keep: leave the address as it is (the link the viewer came in on, which may be an alias or carry ?ref=)
  function tune(index, keep) {
    if (!state.channels.length) return;
    state.index = (index + state.channels.length) % state.channels.length;
    timer.setChannel(channel().id);
    if (!keep) history.replaceState(null, '', Api.watchUrl(channel().id));
    player.setChannel(channel());
    renderInfo(player.position);
  }

  // channel up / down by the viewer (a button or an arrow key): a tap, so the player may start the new channel with sound
  function change(step, how) {
    const from = channel() && channel().id;
    player.unlock();
    state.shift = 0;  // other channels are live as usual
    player.skew = state.skew;
    tune(state.index + step);
    Analytics.track('channel-change', { from, to: channel() && channel().id, how });
  }

  // Time watched on the channel tuned in, counted while a clip plays and the page is in view (watchtime.js).
  const timer = new Watchtime.WatchTimer('watch', (name, data) => Analytics.track(name, data));
  Watchtime.attach(timer, window, { playing: () => Boolean(player && player.playing), sound: () => !state.muted }, 5);

  function trackSound() {
    Analytics.track('sound', { page: 'watch', channel: channel() && channel().id, on: !state.muted });
  }

  // From a tap: turning the sound on starts the player inside the tap (player.unlock), which phones require.
  function setMuted(muted) {
    state.muted = muted;
    LivePlayer.rememberSound(!muted);
    player.setMuted(muted);
    if (!muted) player.unlock();
    renderSound();
  }

  // The volume bar: dragging it sets the level, to 0 mutes, and up from 0 turns the sound on (inside the drag, a tap).
  function setVolume(percent) {
    if (percent <= 0) {
      if (!state.muted) setMuted(true);
      renderSound();
      return;
    }
    const volume = percent / 100;
    LivePlayer.rememberVolume(volume);
    player.setVolume(volume);
    if (state.muted) setMuted(false);
    else renderSound();
  }

  function renderSound() {
    const level = state.muted ? 0 : Math.round((player ? player.volume : LivePlayer.rememberedVolume()) * 100);
    $('volume').value = String(level);
    $('volume').style.setProperty('--fill', `${level}%`);
    $('volume').setAttribute('aria-valuetext', state.muted ? 'Muted' : `${level}%`);
    $('muteIcon').setAttribute('d', state.muted ? SOUND_OFF : level < 50 ? SOUND_LOW : SOUND_ON);
    $('mute').setAttribute('aria-label', state.muted ? 'Turn on sound' : 'Turn off sound');
    $('unmute').hidden = !state.muted;
  }

  // The browser refused to start the clip with sound (it plays muted now) or at all: the big button offers it again.
  function refused(kind) {
    state.muted = true;
    renderSound();
    Analytics.track('playback-refused', { page: 'watch', channel: channel() && channel().id, kind });
  }

  async function load() {
    const data = await Api.channels(location.hostname, fetch.bind(window));
    state.skew = data.now - Date.now();
    state.channels = data.channels;
    player.skew = state.skew + state.shift;
  }

  async function start() {
    player = new LivePlayer($('player'), {
      muted: state.muted, onClip: renderInfo, onRefused: refused,
      // time to first frame, for every visit (slow connections wait seconds on the channel's still)
      onFirstFrame: ({ ms, loadMs, background }) => Analytics.track('first-frame', { page: 'watch', channel: channel() && channel().id, ms, loadMs, background, net: Analytics.net() }),
      onNoFrame: ({ ms }) => Analytics.track('no-first-frame', { page: 'watch', channel: channel() && channel().id, ms, net: Analytics.net() }),
    });
    renderSound();
    await load();
    const wanted = Api.watchedId(location.search, location.pathname);
    const index = state.channels.findIndex((c) => c.id === wanted);
    const episode = index >= 0 && Api.startOf(location.search, location.pathname);
    if (episode) {
      const target = state.channels[index];
      state.shift = Live.shiftTo(target.clips, episode.clip, Date.now() + state.skew, target.loopStart);
      player.skew = state.skew + state.shift;
    }
    tune(index < 0 ? 0 : index, index >= 0);
    setInterval(async () => {  // new clips
      const id = channel() && channel().id;
      try {
        await load();
      } catch (error) {  // (a bare `catch {` needs Chromium 66)
        return;
      }
      const index = state.channels.findIndex((c) => c.id === id);
      state.index = index < 0 ? 0 : index;
      if (channel()) player.setChannel(channel());
    }, 60000);
    setInterval(() => renderInfo(player.position), 15000);
  }

  $('unmute').addEventListener('click', () => {
    setMuted(false);
    trackSound();
  });
  $('mute').addEventListener('click', () => {
    setMuted(!state.muted);
    trackSound();
  });
  $('volume').hidden = !LivePlayer.volumeWorks();
  $('volume').addEventListener('input', () => setVolume(Number($('volume').value)));
  $('volume').addEventListener('change', () => {
    Analytics.track('volume', { page: 'watch', channel: channel() && channel().id, level: state.muted ? 0 : Number($('volume').value) });
  });
  $('chUp').addEventListener('click', () => change(1, 'button'));
  $('chDown').addEventListener('click', () => change(-1, 'button'));
  $('back').addEventListener('click', () => Analytics.track('back-to-guide', { channel: channel() && channel().id }));
  $('fullscreen').addEventListener('click', () => {  // older browsers have only the webkit-prefixed calls, without promises
    const box = $('watch');
    if (document.fullscreenElement || document.webkitFullscreenElement) {
      (document.exitFullscreen || document.webkitExitFullscreen).call(document);
      return;
    }
    Analytics.track('fullscreen', { page: 'watch', channel: channel() && channel().id });
    const request = box.requestFullscreen || box.webkitRequestFullscreen;
    const result = request && request.call(box);
    if (result && result.catch) result.catch(() => {});
  });
  document.addEventListener('keydown', (event) => {
    if (event.target === $('volume') && /^Arrow/.test(event.key)) return;  // the arrows move the focused volume bar
    if (event.key === 'ArrowUp') change(1, 'key');
    else if (event.key === 'ArrowDown') change(-1, 'key');
    else if (event.key === 'm') {
      setMuted(!state.muted);
      trackSound();
    }
    else if (event.key === 'f') $('fullscreen').click();
  });

  // the controls fade when the mouse rests
  let idle;
  const wake = () => {
    $('watch').classList.remove('idle');
    clearTimeout(idle);
    idle = setTimeout(() => $('watch').classList.add('idle'), 3000);
  };
  ['mousemove', 'touchstart', 'keydown'].forEach((name) => document.addEventListener(name, wake));
  wake();

  start();
})();
