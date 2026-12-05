const fs = require('fs');
const path = require('path');
const vm = require('vm');
const Watchtime = require('../public/js/watchtime');

test('in a browser (no module), it defines the Watchtime global', () => {
  const sandbox = {};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'public', 'js', 'watchtime.js'), 'utf8'), sandbox);
  expect(Object.keys(sandbox.Watchtime)).toEqual(Object.keys(Watchtime));
});

function timer(page = 'watch') {
  const events = [];
  return { events, timer: new Watchtime.WatchTimer(page, (name, data) => events.push([name, data])) };
}

test('counts only while a channel plays', () => {
  const { events, timer: t } = timer();
  t.tick(5, true, true);  // no channel yet
  t.setChannel('drift');
  t.tick(5, false, true);  // paused, loading or hidden
  t.flush();
  expect(events).toEqual([]);
  t.tick(5, true, false);
  t.flush();
  expect(events).toEqual([['watch-time', { channel: 'drift', seconds: 5, withSound: 0, page: 'watch' }]]);
});

test('passes each minute milestone once, in one go on a channel', () => {
  const { events, timer: t } = timer('guide');
  t.setChannel('doodle');
  for (let i = 0; i < 12 * 5; i++) t.tick(5, true, true);  // 5 minutes
  t.tick(5, true, true);
  expect(events.filter(([name]) => name === 'watching')).toEqual([
    ['watching', { channel: 'doodle', minutes: 1, page: 'guide' }],
    ['watching', { channel: 'doodle', minutes: 5, page: 'guide' }],
  ]);
});

test('reports what was watched since the last report, with how much of it had sound', () => {
  const { events, timer: t } = timer();
  t.setChannel('riverside-news');
  for (let i = 0; i < 5; i++) t.tick(5, true, i >= 3);  // 25 s, the last 10 with sound: one report at 15 s, while watching
  t.flush();  // the 10 s since
  t.flush();  // nothing new
  t.tick(2, true, true);
  t.flush();  // 2 s: too little to report
  t.tick(3, true, true);  // 30 s on the channel: the next report while watching
  expect(events).toEqual([
    ['watch-time', { channel: 'riverside-news', seconds: 15, withSound: 0, page: 'watch' }],
    ['watch-time', { channel: 'riverside-news', seconds: 10, withSound: 10, page: 'watch' }],
    ['watch-time', { channel: 'riverside-news', seconds: 5, withSound: 5, page: 'watch' }],
  ]);
});

test('reports while watching too: after 15, 30 and 60 s on a channel, then every 5 minutes', () => {
  const { events, timer: t } = timer('guide');
  t.setChannel('laugh-track');
  for (let i = 0; i < 6 * 12; i++) t.tick(5, true, true);  // 6 minutes
  expect(events.filter(([name]) => name === 'watch-time').map(([, d]) => d.seconds)).toEqual([15, 15, 30, 300]);
  t.setChannel('doodle');  // the 5 minutes after the last report... none: it was just sent
  expect(events.filter(([name]) => name === 'watch-time')).toHaveLength(4);
  t.tick(65, true, false);  // one long tick passes three report times: one report
  expect(events.filter(([name]) => name === 'watch-time').slice(4)).toEqual([['watch-time', { channel: 'doodle', seconds: 65, withSound: 0, page: 'guide' }]]);
  expect(Watchtime.REPORT_AT_S).toEqual([15, 30, 60]);
  expect(Watchtime.REPORT_EVERY_S).toBe(300);
});

test('less than MIN_REPORT_S waits for more', () => {
  const { events, timer: t } = timer();
  t.setChannel('laugh-track');
  t.tick(Watchtime.MIN_REPORT_S - 1, true, false);
  t.flush();
  expect(events).toEqual([]);
  t.tick(1, true, false);
  t.flush();
  expect(events).toEqual([['watch-time', { channel: 'laugh-track', seconds: Watchtime.MIN_REPORT_S, withSound: 0, page: 'watch' }]]);
});

test('switching channel reports the one before and starts over; the same channel again changes nothing', () => {
  const { events, timer: t } = timer();
  t.setChannel('drift');
  t.tick(65, true, false);
  t.setChannel('drift');
  t.setChannel('doodle');
  t.tick(30, true, false);
  t.setChannel(null);
  t.tick(30, true, false);
  t.setChannel(undefined);
  expect(events).toEqual([
    ['watching', { channel: 'drift', minutes: 1, page: 'watch' }],
    ['watch-time', { channel: 'drift', seconds: 65, withSound: 0, page: 'watch' }],
    ['watch-time', { channel: 'doodle', seconds: 30, withSound: 0, page: 'watch' }],
  ]);
});

test('attach() ticks from the page\'s state, and reports when the page is hidden or left', () => {
  const listeners = {};
  let interval;
  const doc = { hidden: false, addEventListener: (name, fn) => { listeners[name] = fn; } };
  const win = {
    document: doc,
    setInterval: (fn, ms) => { interval = { fn, ms }; },
    addEventListener: (name, fn) => { listeners[name] = fn; },
  };
  const t = { tick: jest.fn(), flush: jest.fn() };
  let playing = true;
  Watchtime.attach(t, win, { playing: () => playing, sound: () => true }, 5);
  expect(interval.ms).toBe(5000);
  interval.fn();
  expect(t.tick).toHaveBeenLastCalledWith(5, true, true);
  doc.hidden = true;
  interval.fn();
  expect(t.tick).toHaveBeenLastCalledWith(5, false, true);
  doc.hidden = false;
  playing = false;
  interval.fn();
  expect(t.tick).toHaveBeenLastCalledWith(5, false, true);
  listeners.visibilitychange();
  expect(t.flush).not.toHaveBeenCalled();  // shown again: nothing to report
  doc.hidden = true;
  listeners.visibilitychange();
  listeners.pagehide();
  expect(t.flush).toHaveBeenCalledTimes(2);
});
