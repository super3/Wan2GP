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
  expect(Api.watchUrl('riverside-news')).toBe('/watch?ch=riverside-news');
  expect(Api.watchUrl('a b&c')).toBe('/watch?ch=a%20b%26c');
  expect(Api.watchedId('?ch=riverside-news', '/watch')).toBe('riverside-news');
  expect(Api.watchedId('?x=1&ch=a%20b%26c', '/watch')).toBe('a b&c');
  expect(Api.watchedId('?ch=a+b', '/watch')).toBe('a b');
  expect(Api.watchedId('', '/watch/drift')).toBe('drift');
  expect(Api.watchedId('?x=1', '/watch/drift')).toBe('drift');
  expect(Api.watchedId('', '/watch')).toBe('');
  expect(Api.watchedId('', '/watch.html')).toBe('');
  expect(Api.watchedId(undefined, undefined)).toBe('');
});
