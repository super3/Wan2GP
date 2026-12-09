const fs = require('fs');
const path = require('path');
const vm = require('vm');
const Api = require('../public/js/api');

test('in a browser (no module), it defines the Api global', () => {
  const sandbox = {};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'public', 'js', 'api.js'), 'utf8'), sandbox);
  expect(Object.keys(sandbox.Api)).toEqual(Object.keys(Api));
});

test('on sitback.tv (GitHub Pages) the API is the Railway app; anywhere else it is the page\'s own host', () => {
  expect(Api.base('sitback.tv')).toBe(Api.RAILWAY);
  expect(Api.base('www.sitback.tv')).toBe(Api.RAILWAY);
  for (const host of ['wan2gp-production.up.railway.app', 'localhost', '127.0.0.1', 'notsitback.tv', 'sitback.tv.example', '', undefined]) {
    expect(Api.base(host)).toBe('');
  }
});

const listing = () => ({
  now: 1,
  channels: [
    { id: 'a', logo: '/media/a/logo.png', poster: null, clips: [{ url: '/media/a/1.mp4' }, { url: 'https://cdn.example/2.mp4' }] },
    { id: 'b', logo: null, poster: '/media/b/poster.svg' },
  ],
});

test('media URLs are made absolute against the API origin, and left alone on the same host', () => {
  const data = Api.resolve(listing(), 'https://api.example');
  expect(data.channels[0]).toMatchObject({ logo: 'https://api.example/media/a/logo.png', poster: null });
  expect(data.channels[0].clips.map((c) => c.url)).toEqual(['https://api.example/media/a/1.mp4', 'https://cdn.example/2.mp4']);
  expect(data.channels[1]).toMatchObject({ logo: null, poster: 'https://api.example/media/b/poster.svg' });
  expect(Api.resolve(listing(), '')).toEqual(listing());
  expect(Api.resolve({ now: 1 }, 'https://api.example')).toEqual({ now: 1 });
});

test('channels() reads the list from the right host', async () => {
  const fetcher = jest.fn(async () => ({ ok: true, json: async () => listing() }));
  const remote = await Api.channels('sitback.tv', fetcher);
  expect(fetcher).toHaveBeenLastCalledWith(`${Api.RAILWAY}/api/channels`, { cache: 'no-store' });
  expect(remote.channels[0].clips[0].url).toBe(`${Api.RAILWAY}/media/a/1.mp4`);
  const local = await Api.channels('localhost', fetcher);
  expect(fetcher).toHaveBeenLastCalledWith('/api/channels', { cache: 'no-store' });
  expect(local.channels[0].clips[0].url).toBe('/media/a/1.mp4');
  await expect(Api.channels('localhost', async () => ({ ok: false, status: 503 }))).rejects.toThrow('HTTP 503');
});

test('a watch link names its channel in the query, and the watch page reads it back (or an older /watch/<id> path)', () => {
  expect(Api.watchUrl('riverside-news')).toBe('/riverside-news');
  expect(Api.watchUrl('watch')).toBe('/watch?ch=watch');  // a name that can't have its own link
  expect(Api.watchUrl('a b&c')).toBe('/watch?ch=a%20b%26c');
  expect(Api.watchedId('', '/riverside-news')).toBe('riverside-news');
  expect(Api.watchedId('?ref=sd', '/drift/')).toBe('drift');
  expect(Api.watchedId('', '/riverside-news2')).toBe('riverside-news');  // an alias
  expect(Api.watchedId('?ch=riverside-news', '/watch')).toBe('riverside-news');
  expect(Api.watchedId('?x=1&ch=a%20b%26c', '/watch')).toBe('a b&c');
  expect(Api.watchedId('?ch=a+b', '/watch')).toBe('a b');
  expect(Api.watchedId('', '/watch/drift')).toBe('drift');
  expect(Api.watchedId('?x=1', '/watch/drift')).toBe('drift');
  expect(Api.watchedId('', '/watch')).toBe('');
  expect(Api.watchedId('', '/watch.html')).toBe('');
  expect(Api.watchedId(undefined, undefined)).toBe('');
});

test('a guide link names the channel picked, a later airing\'s start (to the minute, UTC) and the genre filter', () => {
  expect(Api.guideUrl({})).toBe('/');
  expect(Api.guideUrl({ genre: 'All' })).toBe('/');
  expect(Api.guideUrl({ channel: 'doodle' })).toBe('/?ch=doodle');  // /doodle is its watch page
  expect(Api.guideUrl({ channel: 'laugh-track', at: Date.UTC(2026, 11, 1, 21, 0, 30), genre: 'Slow TV' }))
    .toBe('/?ch=laugh-track&at=2026-12-01T21:00Z&genre=Slow%20TV');
  expect(Api.guideUrl({ genre: 'Comedy' })).toBe('/?genre=Comedy');
  expect(Api.guideUrl({ channel: 'watch', genre: 'News' })).toBe('/?ch=watch&genre=News');
  expect(Api.guideUrl({ channel: 'Big News' })).toBe('/?ch=Big%20News');
  // the tag of the link the viewer came in on stays, last
  expect(Api.guideUrl({ channel: 'laugh-track', genre: 'Comedy', ref: 'aivideo' })).toBe('/?ch=laugh-track&genre=Comedy&ref=aivideo');
  expect(Api.guideUrl({ ref: 'aivideo' })).toBe('/?ref=aivideo');
  expect(Api.guideUrl({ channel: 'doodle', ref: '' })).toBe('/?ch=doodle');
});

test("a link's tag is its ref", () => {
  expect(Api.linkRef('?ch=laugh-track&ref=aivideo')).toBe('aivideo');
  expect(Api.linkRef('?ref=r%2Faivideo')).toBe('r/aivideo');
  expect(Api.linkRef('?ch=doodle')).toBe('');
  expect(Api.linkRef(undefined)).toBe('');
});

test("a channel's own link is /<id>, except for names the site uses", () => {
  expect(Api.channelPath('riverside-news')).toBe('/riverside-news');
  for (const id of ['watch', 'my-channels', 'img', 'js', 'css', 'api', 'media', 'index', 'health', '404', 'Bad_Id', '-x', '', undefined]) {
    expect(Api.channelPath(id)).toBe('');
  }
});

test('a guide link reads back as the same pick', () => {
  expect(Api.guidePick('?ch=laugh-track&at=2026-12-01T21:00Z&genre=Slow%20TV'))
    .toEqual({ channel: 'laugh-track', at: Date.UTC(2026, 11, 1, 21, 0), genre: 'Slow TV' });
  expect(Api.guidePick('?ch=doodle')).toEqual({ channel: 'doodle', at: null, genre: '' });
  expect(Api.guidePick('?at=not-a-time&genre=Slow+TV')).toEqual({ channel: '', at: null, genre: 'Slow TV' });
  expect(Api.guidePick('')).toEqual({ channel: '', at: null, genre: '' });
  expect(Api.guidePick(undefined)).toEqual({ channel: '', at: null, genre: '' });
});

test('a channel link (/<id>) reads back as that channel, ch winning', () => {
  expect(Api.guidePick('?at=2026-12-01T21:00Z', '/laugh-track')).toEqual({ channel: 'laugh-track', at: Date.UTC(2026, 11, 1, 21, 0), genre: '' });
  expect(Api.guidePick('', '/drift/')).toEqual({ channel: 'drift', at: null, genre: '' });
  expect(Api.guidePick('?ch=doodle', '/drift')).toEqual({ channel: 'doodle', at: null, genre: '' });
  for (const pathname of ['/', '/watch', '/my-channels', '/index.html', '/a/b', '']) {
    expect(Api.guidePick('', pathname).channel).toBe('');
  }
});

test('an episode link plays its channel and names the clip it starts with; other links start nothing', () => {
  expect(Api.watchedId('', '/littlest-crossing')).toBe('doodle');
  expect(Api.startOf('', '/littlest-crossing')).toMatchObject({ clip: 'cmwwi23pta09d0f91', name: 'The Littlest Crossing' });
  expect(Api.startOf('?ref=x', '/littlest-crossing/')).toMatchObject({ clip: 'cmwwi23pta09d0f91' });
  expect(Api.startOf('?ch=doodle', '/littlest-crossing')).toBeNull();
  for (const pathname of ['/doodle', '/riverside-news2', '/watch', '', undefined]) expect(Api.startOf('', pathname)).toBeNull();
  for (const [alias, start] of Object.entries(Api.STARTS)) {
    expect(Api.ALIASES[alias]).toBeTruthy();
    expect(Api.channelPath(alias)).toBe(`/${alias}`);
    expect(start.clip && start.name && start.blurb).toBeTruthy();
  }
});
