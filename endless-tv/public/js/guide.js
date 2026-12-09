// The guide: the selected program on top (playing live when it is on now), and a two-hour grid of every channel.
/* global Analytics, Api, Live, LivePlayer, Watchtime */
(function () {
  const WINDOW_MIN = 120;
  const $ = (id) => document.getElementById(id);
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const fmt = (ms) => new Date(ms).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  // A node's children replaced (Element.replaceChildren needs Chromium 86, newer than most TV browsers).
  const fill = (node, children) => {
    while (node.firstChild) node.removeChild(node.firstChild);
    for (const child of children) node.appendChild(child);
  };

  const state = { channels: [], skew: 0, filter: 'All', selected: null, player: null, muted: !LivePlayer.rememberedSound(), volumeWorks: LivePlayer.volumeWorks(), pick: Api.guidePick(location.search, location.pathname), ref: Api.linkRef(location.search) };
  const now = () => Date.now() + state.skew;

  async function load() {
    const data = await Api.channels(location.hostname, fetch.bind(window));
    state.skew = data.now - Date.now();
    state.channels = data.channels;
    if (state.player) state.player.skew = state.skew;
    const discord = data.site && data.site.discord;  // set by DISCORD_URL on the server
    if (discord) $('discord').href = discord;
    $('discord').hidden = !discord;
  }

  function genres() {
    const seen = [];
    for (const channel of state.channels) if (channel.genre && !seen.includes(channel.genre)) seen.push(channel.genre);
    return ['All', ...seen];
  }

  // The selected airing: what the viewer picked, or what is on now on the first channel.
  function selection() {
    const t = now();
    if (state.selected) {
      const channel = state.channels.find((c) => c.id === state.selected.channelId);
      const airing = channel && Live.airings(channel, state.selected.start, state.selected.start + 1)[0];
      if (airing && airing.end > t) return { channel, airing };
    }
    const channel = state.channels[0];
    return channel ? { channel, airing: Live.onNow(channel, t) } : null;
  }

  // The guide's link says what the viewer picked (Api.guideUrl), so it can be shared. Only a pick goes in it: the first
  // channel, shown when nothing is picked, doesn't.
  function updateUrl() {
    const sel = state.selected && selection();
    const pick = { genre: state.filter, ref: state.ref };
    if (sel) {
      pick.channel = sel.channel.id;
      if (sel.airing.start > now()) pick.at = sel.airing.start;
    }
    const url = Api.guideUrl(pick);
    if (url !== location.pathname + location.search) history.replaceState(null, '', url);
  }

  // A shared link's pick: its genre filter, and its channel's airing at `at` or, when that has ended (or there is no `at`),
  // what's on the channel now.
  function applyPick(pick) {
    if (pick.genre && genres().indexOf(pick.genre) >= 0) state.filter = pick.genre;
    const channel = state.channels.find((c) => c.id === pick.channel);
    if (!channel) return;
    const t = now();
    const airing = (pick.at && pick.at > t && Live.airings(channel, pick.at, pick.at + 1)[0]) || Live.onNow(channel, t);
    state.selected = { channelId: channel.id, start: airing.start };
  }

  function renderFilters() {
    const box = $('filters');
    fill(box, genres().map((label) => {
      const chip = el('button', 'chip', label);
      chip.type = 'button';
      chip.setAttribute('aria-pressed', String(state.filter === label));
      chip.addEventListener('click', () => {
        Analytics.track('genre-filter', { genre: label });
        state.filter = label;
        renderFilters();
        renderGrid();
        updateUrl();
      });
      return chip;
    }));
  }

  function renderGrid() {
    const t = now();
    const base = Live.halfHourStart(t);
    const end = base + WINDOW_MIN * 60000;
    const sel = selection();
    const timeline = $('timeline');
    timeline.querySelectorAll('.tick').forEach((tick) => tick.remove());
    for (const minutes of [0, 30, 60, 90]) {
      const tick = el('span', 'tick', fmt(base + minutes * 60000));
      tick.style.left = `${(100 * minutes) / WINDOW_MIN}%`;
      timeline.prepend(tick);
    }
    const rows = state.channels.filter((c) => state.filter === 'All' || c.genre === state.filter).map((channel) => {
      const row = el('div', 'row');
      const name = el('a', 'chan');
      name.href = Api.watchUrl(channel.id);
      name.setAttribute('aria-label', `Watch ${channel.name}`);
      name.addEventListener('click', () => Analytics.track('guide-channel', { channel: channel.id }));
      const logo = el('span', 'chan-logo');
      if (channel.logo) {
        const img = el('img');
        img.src = channel.logo;
        img.alt = channel.name;
        logo.append(img);
      } else {
        logo.append(el('span', '', channel.name));
      }
      name.append(logo, el('span', 'num', String(channel.number)));
      const lane = el('div', 'lane');
      for (const airing of Live.airings(channel, base, end)) {
        const from = Math.max(airing.start, base);
        const to = Math.min(airing.end, end);
        const isNow = airing.start <= t && t < airing.end;
        const isSelected = sel && sel.channel.id === channel.id && sel.airing.start === airing.start;
        const cell = el('button', `cell${isNow ? ' now' : ''}${isSelected ? ' selected' : ''}${airing.end <= t ? ' past' : ''}`);
        cell.type = 'button';
        cell.setAttribute('aria-pressed', String(Boolean(isSelected)));
        cell.style.left = `${(100 * (from - base)) / (end - base)}%`;
        cell.style.width = `calc(${(100 * (to - from)) / (end - base)}% - 4px)`;
        const title = el('span', 'cell-title');
        if (airing.start < base) title.append(svgArrow());
        title.append(document.createTextNode(airing.program.title));
        const sub = el('span', 'cell-sub');
        if (airing.program.isNew) sub.append(el('span', 'tag-new', 'NEW'));
        sub.append(document.createTextNode(`${fmt(airing.start)} – ${fmt(airing.end)}`));
        cell.append(title, sub);
        cell.addEventListener('click', () => {
          const when = isNow ? 'now' : airing.end <= now() ? 'earlier' : 'later';
          Analytics.track('guide-show', { channel: channel.id, show: airing.program.title, when });
          state.selected = { channelId: channel.id, start: airing.start };
          state.player.unlock();  // a tap: the player may start the show picked, with sound if it's on
          renderHero();
          renderGrid();
          updateUrl();
        });
        lane.append(cell);
      }
      row.append(name, lane);
      return row;
    });
    fill($('rows'), rows);
    renderClock();
  }

  function svgArrow() {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('width', '10');
    svg.setAttribute('height', '10');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('fill', '#ADADB8');
    svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS(ns, 'path');
    path.setAttribute('d', 'M16 4L6 12l10 8z');
    svg.append(path);
    return svg;
  }

  function renderClock() {
    const t = now();
    const base = Live.halfHourStart(t);
    const frac = (t - base) / (WINDOW_MIN * 60000);
    $('nowLabel').textContent = fmt(t);
    $('nowLabel').style.left = `${100 * frac}%`;
    $('nowLine').style.left = `calc(200px + (100% - 200px) * ${frac})`;
  }

  // The hero plays muted (browsers only autoplay muted video). A big "Turn on sound" button sits on it until the viewer
  // turns the sound on (visitors who had it on watched 39 s on average, those who didn't 7 s), and the small one beside
  // full screen turns it on and off. Turning it on starts the player inside the tap (player.unlock), which phones require.
  const SOUND_ON = 'M4 9h4l5-4v14l-5-4H4zM16.5 8.5a5 5 0 010 7M19 6a8.5 8.5 0 010 12';
  const SOUND_LOW = 'M4 9h4l5-4v14l-5-4H4zM16.5 8.5a5 5 0 010 7';  // the speaker shows the level: one wave below half
  const SOUND_OFF = 'M4 9h4l5-4v14l-5-4H4zM17 9l5 6M22 9l-5 6';
  function setMuted(muted) {
    state.muted = muted;
    LivePlayer.rememberSound(!muted);
    state.player.setMuted(muted);
    if (!muted) state.player.unlock();
    renderSound();
  }

  // The volume bar beside it: dragging sets the level, to 0 mutes (as the viewer's own mute), up from 0 turns the sound on.
  function setVolume(percent) {
    if (percent <= 0) {
      state.mutedByViewer = true;
      if (!state.muted) setMuted(true);
      renderSound();
      return;
    }
    const volume = percent / 100;
    LivePlayer.rememberVolume(volume);
    state.player.setVolume(volume);
    if (state.muted) setMuted(false);
    else renderSound();
  }

  function renderSound() {
    const level = state.muted ? 0 : Math.round((state.player ? state.player.volume : LivePlayer.rememberedVolume()) * 100);
    $('volume').value = String(level);
    $('volume').style.setProperty('--fill', `${level}%`);
    $('volume').setAttribute('aria-valuetext', state.muted ? 'Muted' : `${level}%`);
    $('muteIcon').setAttribute('d', state.muted ? SOUND_OFF : level < 50 ? SOUND_LOW : SOUND_ON);
    $('mute').setAttribute('aria-label', state.muted ? 'Turn on sound' : 'Turn off sound');
    // the big button: while the hero plays a channel muted, unless the viewer muted it themselves
    $('unmute').hidden = !(state.heroPlays && state.muted && !state.mutedByViewer);
  }

  // The browser refused to start the clip with sound (it plays muted now) or at all: the big button offers it again.
  function refused(kind) {
    state.muted = true;
    state.mutedByViewer = false;
    renderSound();
    Analytics.track('playback-refused', { page: 'guide', channel: state.hero && state.hero.channel, kind });
  }

  // Full screen for the video (the button beside mute). Older browsers have only the webkit-prefixed calls, without promises.
  const FS_ENTER = 'M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5';
  const FS_EXIT = 'M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5';
  const fullscreenElement = () => document.fullscreenElement || document.webkitFullscreenElement;
  const canFullscreen = () => Boolean($('screenBox').requestFullscreen || $('screenBox').webkitRequestFullscreen);
  function toggleFullscreen() {
    if (fullscreenElement()) {
      (document.exitFullscreen || document.webkitExitFullscreen).call(document);
      return;
    }
    const box = $('screenBox');
    const result = (box.requestFullscreen || box.webkitRequestFullscreen).call(box);
    if (result && result.catch) result.catch(() => {});
  }
  function renderFullscreen() {
    const on = Boolean(fullscreenElement());
    $('fsIcon').setAttribute('d', on ? FS_EXIT : FS_ENTER);
    $('fs').setAttribute('aria-label', on ? 'Exit full screen' : 'Full screen');
  }

  // On a pre-generated channel (its clips loop), the line under the title says what is playing, while the selected
  // program is on now; live channels (Riverside News) keep their program's line.
  function renderNowPlaying() {
    const sel = selection();
    if (!sel) return;
    const { channel, airing } = sel;
    const t = now();
    const clips = channel.clips.filter((clip) => clip.duration > 0);
    const playerOnIt = state.player.channel && state.player.channel.id === channel.id && state.player.position;
    const playing = playerOnIt ? state.player.position : Live.livePosition(clips, t, channel.loopStart);
    const showNow = Boolean(playing) && !channel.live && airing.start <= t && t < airing.end;
    $('selEpisode').textContent = showNow ? `Now playing: ${Live.clipName(playing.clip)}` : (airing.program.episode || '');
  }

  function renderHero() {
    const sel = selection();
    if (!sel) return;
    const { channel, airing } = sel;
    state.hero = { channel: channel.id, show: airing.program.title };  // what the Watch button and the video open
    const t = now();
    const live = airing.start <= t && t < airing.end;
    const program = airing.program;
    if (channel.logo) $('selLogo').src = channel.logo;
    $('selLogo').alt = channel.name;
    $('selLogo').hidden = !channel.logo;
    $('selChannel').textContent = `Channel ${channel.number}`;
    $('selTitle').textContent = program.title;
    $('selEpisode').textContent = program.episode || '';
    const meta = $('selMeta');
    fill(meta, [el('span', '', `${fmt(airing.start)} – ${fmt(airing.end)}`)].concat((program.badges || []).map((b) => el('span', 'rating', b))));
    $('selBlurb').textContent = program.blurb || channel.blurb || '';
    const watch = Api.watchUrl(channel.id);
    $('screen').href = watch;
    $('watchBtn').href = watch;
    $('watchLabel').textContent = live ? 'Watch now' : `Watch ${channel.name} now`;
    $('screen').setAttribute('aria-label', `Watch ${channel.name}`);
    const clips = channel.clips.length;

    const cover = $('cover');
    const note = $('screenNote');
    $('sound').hidden = !(live && clips);
    $('volume').hidden = !(live && clips) || !state.volumeWorks;
    state.heroPlays = Boolean(live && clips);
    renderSound();
    $('fs').hidden = !(live && clips) || !canFullscreen();
    if (live && clips) {
      cover.hidden = true;
      note.hidden = true;
      $('liveBadge').hidden = !channel.live;  // only a channel that runs live says so
      state.player.setChannel(channel);
      state.timer.setChannel(channel.id);
    } else {
      state.player.setChannel(null);
      state.timer.setChannel(null);
      if (channel.poster) cover.src = channel.poster;
      cover.hidden = !channel.poster;
      $('liveBadge').hidden = true;
      note.hidden = false;
      note.textContent = live ? 'Clips are on their way' : `Starts at ${fmt(airing.start)}`;
    }
    renderNowPlaying();
    renderClock();
  }

  async function refresh() {
    try {
      await load();
    } catch (error) {  // (a bare `catch {` needs Chromium 66)
      return;  // keep showing what we have
    }
    const empty = state.channels.length === 0;
    $('empty').hidden = !empty;
    $('hero').hidden = empty;
    $('guide').hidden = empty;
    if (empty) return;
    if (state.pick) {  // a shared link, once the channels are known; an ended airing or unknown channel is dropped from it
      applyPick(state.pick);
      state.pick = null;
      updateUrl();
    }
    renderFilters();
    renderGrid();
    renderHero();
  }

  state.player = new LivePlayer($('player'), {
    muted: state.muted, onClip: renderNowPlaying, onRefused: refused,
    // time to first frame, for every visit (slow connections wait seconds on the channel's still)
    onFirstFrame: ({ ms, loadMs, background }) => Analytics.track('first-frame', { page: 'guide', channel: state.hero && state.hero.channel, ms, loadMs, background, net: Analytics.net() }),
    onNoFrame: ({ ms }) => Analytics.track('no-first-frame', { page: 'guide', channel: state.hero && state.hero.channel, ms, net: Analytics.net() }),
  });
  // time watched in the guide's own player, while a channel plays there and the page is in view (watchtime.js)
  state.timer = new Watchtime.WatchTimer('guide', (name, data) => Analytics.track(name, data));
  Watchtime.attach(state.timer, window, { playing: () => state.player.playing, sound: () => !state.muted }, 5);
  $('volume').addEventListener('input', () => setVolume(Number($('volume').value)));
  $('volume').addEventListener('change', () => {
    Analytics.track('volume', { page: 'guide', channel: state.hero && state.hero.channel, level: state.muted ? 0 : Number($('volume').value) });
  });
  $('mute').addEventListener('click', () => {
    state.mutedByViewer = !state.muted;  // muting it themselves: the big button stays away
    setMuted(!state.muted);
    Analytics.track('sound', { page: 'guide', channel: state.hero && state.hero.channel, on: !state.muted, from: 'icon' });
  });
  $('unmute').addEventListener('click', () => {
    setMuted(false);
    Analytics.track('sound', { page: 'guide', channel: state.hero && state.hero.channel, on: true, from: 'button' });
  });
  $('fs').addEventListener('click', () => {
    if (!fullscreenElement()) Analytics.track('fullscreen', { page: 'guide', channel: state.hero && state.hero.channel });
    toggleFullscreen();
  });
  // Watch now (the button or the video) opens the watch page with the sound on, as opening a video does elsewhere. Browsers
  // that allow sound only after a tap on the page itself (iPhones) play it muted there, with the Turn on sound button.
  const watchNow = (from) => () => {
    LivePlayer.rememberSound(true);
    if (state.hero) Analytics.track('watch-now', { channel: state.hero.channel, show: state.hero.show, from });
  };
  $('watchBtn').addEventListener('click', watchNow('button'));
  $('screen').addEventListener('click', watchNow('video'));
  $('discord').addEventListener('click', () => Analytics.track('discord', { page: 'guide' }));
  document.addEventListener('fullscreenchange', renderFullscreen);
  document.addEventListener('webkitfullscreenchange', renderFullscreen);
  refresh();
  setInterval(renderClock, 1000);
  setInterval(() => {
    renderGrid();
    renderHero();
  }, 30000);
  setInterval(refresh, 60000);  // new clips and channels
})();
