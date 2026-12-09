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

  // A channel's watch page: its own link, /<id> (on sitback.tv, public/<id>.html is the watch page with the channel's link
  // preview; a channel without one yet goes through 404.html), else /watch?ch=<id>.
  function watchUrl(id) {
    return channelPath(id) || `/watch?ch=${encodeURIComponent(id)}`;
  }

  // Extra links to a channel's watch page, so the visits from one post count apart (sitback.tv/riverside-news2 is the
  // link in the second Reddit post about Riverside News). tools/share-pages.js writes a page for each.
  const ALIASES = { 'riverside-news2': 'riverside-news', 'littlest-crossing': 'doodle' };

  // Aliases that start one episode from the top, then the channel carries on: the clip's id, and the title and blurb of
  // the link's preview (its picture is public/img/share/<alias>.jpg).
  const STARTS = {
    'littlest-crossing': {
      clip: 'cmwwi23pta09d0f91',
      name: 'The Littlest Crossing',
      blurb: 'A 2-minute cartoon: the proudest crossing guard in town can\'t see past his own chest, so he escorts everyone and everything except the tiny tortoise who needs him.',
    },
  };

  // The episode a watch page's link starts with (STARTS), or null. `?ch=` links are plain channel links.
  function startOf(search, pathname) {
    if (/[?&]ch=/.test(search || '')) return null;
    const last = decodeURIComponent((pathname || '').replace(/\/+$/, '').split('/').pop() || '');
    return Object.prototype.hasOwnProperty.call(STARTS, last) ? STARTS[last] : null;
  }

  // The channel a watch page is for: `?ch=`, else the last part of the path (/<id>, an alias, or /watch/<id> from an
  // older link).
  function watchedId(search, pathname) {
    const match = /[?&]ch=([^&#]*)/.exec(search || '');
    if (match) return decodeURIComponent(match[1].replace(/\+/g, ' '));
    const last = (pathname || '').replace(/\/+$/, '').split('/').pop();
    const id = last && last !== 'watch' && last !== 'watch.html' ? decodeURIComponent(last) : '';
    return Object.prototype.hasOwnProperty.call(ALIASES, id) ? ALIASES[id] : id;
  }

  function param(search, name) {
    const match = new RegExp(`[?&]${name}=([^&#]*)`).exec(search || '');
    return match ? decodeURIComponent(match[1].replace(/\+/g, ' ')) : '';
  }

  // Top-level names that are the site's own pages and folders, so never a channel's link.
  const RESERVED = ['404', 'api', 'css', 'health', 'img', 'index', 'js', 'media', 'my-channels', 'watch'];

  // A channel's own link, /<id>: its watch page. On sitback.tv the page there (public/<id>.html) also gives link previews
  // the channel's name, blurb and picture. '' for an id that can't have one.
  function channelPath(id) {
    return /^[a-z0-9][a-z0-9-]{0,39}$/.test(id || '') && RESERVED.indexOf(id) < 0 ? `/${id}` : '';
  }

  // A link to the guide as the viewer left it: the channel picked (ch; its own link, /<id>, is its watch page), the airing
  // if it's a later one (at: its start, to the minute in UTC), the genre filter unless it's All, and the tag of the link
  // they came in on (ref).
  function guideUrl(pick) {
    const parts = [];
    const path = '/';
    if (pick.channel) parts.push(`ch=${encodeURIComponent(pick.channel)}`);
    if (pick.at) parts.push(`at=${new Date(pick.at).toISOString().slice(0, 16)}Z`);
    if (pick.genre && pick.genre !== 'All') parts.push(`genre=${encodeURIComponent(pick.genre)}`);
    if (pick.ref) parts.push(`ref=${encodeURIComponent(pick.ref)}`);
    return parts.length ? `${path}?${parts.join('&')}` : path;
  }

  // A link's tag, ?ref= (ref=aivideo on the link in a Reddit post), so analytics can count the visits each link brought. The
  // guide keeps it in its address (guideUrl) while the viewer picks shows: it rewrites the address as soon as it loads, and
  // the page view that analytics records can come after that.
  function linkRef(search) {
    return param(search, 'ref');
  }

  // What a guide link picked: { channel (from ch, or the path /<id>), at (ms, or null), genre }.
  function guidePick(search, pathname) {
    const at = Date.parse(param(search, 'at'));
    const segment = (/^\/([^/]+)\/?$/.exec(pathname || '') || [])[1];
    const channel = param(search, 'ch') || (channelPath(segment) ? segment : '');
    return { channel, at: Number.isFinite(at) ? at : null, genre: param(search, 'genre') };
  }

  return { RAILWAY, ALIASES, STARTS, startOf, base, resolve, channels, watchUrl, watchedId, channelPath, guideUrl, guidePick, linkRef };
});
