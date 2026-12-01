// Where the pages find the API and the media. sitback.tv is GitHub Pages: it serves only these pages, so the channel list
// and every clip, logo and poster come from the Railway app. Anywhere else (the Railway app itself, a local server) they
// are on the same host. Runs in the browser and, for the tests, in Node.
(function (root, factory) {
  const api = factory();
  /* istanbul ignore else -- the browser path, tested by running this file in a sandbox (api.test.js) */
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.Api = api;
})(this, function () {
  const RAILWAY = 'https://wan2gp-production.up.railway.app';

  // The API origin for a page on `hostname`: '' means the page's own host.
  function base(hostname) {
    return /(^|\.)sitback\.tv$/.test(hostname || '') ? RAILWAY : '';
  }

  // The channel list with its media URLs (root-relative from the server) made absolute against `origin`.
  function resolve(data, origin) {
    if (!origin) return data;
    const absolute = (url) => (typeof url === 'string' && url.charAt(0) === '/' ? origin + url : url);
    (data.channels || []).forEach((channel) => {
      channel.logo = absolute(channel.logo);
      channel.poster = absolute(channel.poster);
      (channel.clips || []).forEach((clip) => { clip.url = absolute(clip.url); });
    });
    return data;
  }

  // The channels and the server clock, as GET /api/channels returns them, with media URLs the page can load.
  async function channels(hostname, fetcher) {
    const origin = base(hostname);
    const response = await fetcher(`${origin}/api/channels`, { cache: 'no-store' });
    if (!response.ok) throw new Error(`channels: HTTP ${response.status}`);
    return resolve(await response.json(), origin);
  }

  // A channel's watch page. A query, not a path, so it works on GitHub Pages, which has no routes.
  function watchUrl(id) {
    return `/watch?ch=${encodeURIComponent(id)}`;
  }

  // The channel a watch page is for: `?ch=` or, from an older link, the last part of the path (/watch/<id>).
  function watchedId(search, pathname) {
    const match = /[?&]ch=([^&#]*)/.exec(search || '');
    if (match) return decodeURIComponent(match[1].replace(/\+/g, ' '));
    const last = (pathname || '').split('/').pop();
    return last && last !== 'watch' && last !== 'watch.html' ? decodeURIComponent(last) : '';
  }

  function param(search, name) {
    const match = new RegExp(`[?&]${name}=([^&#]*)`).exec(search || '');
    return match ? decodeURIComponent(match[1].replace(/\+/g, ' ')) : '';
  }

  // A link to the guide as the viewer left it: the channel picked (ch), the airing if it's a later one (at: its start, to
  // the minute in UTC), and the genre filter unless it's All.
  function guideUrl(pick) {
    const parts = [];
    if (pick.channel) parts.push(`ch=${encodeURIComponent(pick.channel)}`);
    if (pick.at) parts.push(`at=${new Date(pick.at).toISOString().slice(0, 16)}Z`);
    if (pick.genre && pick.genre !== 'All') parts.push(`genre=${encodeURIComponent(pick.genre)}`);
    return parts.length ? `/?${parts.join('&')}` : '/';
  }

  // What a guide link picked: { channel, at (ms, or null), genre }.
  function guidePick(search) {
    const at = Date.parse(param(search, 'at'));
    return { channel: param(search, 'ch'), at: Number.isFinite(at) ? at : null, genre: param(search, 'genre') };
  }

  return { RAILWAY, base, resolve, channels, watchUrl, watchedId, guideUrl, guidePick };
});
