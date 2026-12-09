// A channel's own page for sitback.tv/<id> (public/<id>.html, which GitHub Pages serves at /<id> with no redirect; written
// by tools/share-pages.js): the watch page (public/watch.html), playing that channel, with the channel's title, blurb and
// picture for link previews (Reddit, iMessage, Slack, Discord), which run no scripts. The Railway app answers /<id>
// itself (app.js).
const fs = require('fs');
const path = require('path');

const SITE = 'https://sitback.tv';
const WATCH = path.join(__dirname, '..', 'public', 'watch.html');

const attr = (text) => String(text).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

function setMeta(html, key, value) {
  const re = new RegExp(`(<meta (?:property|name)="${key.replace(/[.:]/g, '\\$&')}" content=")[^"]*(">)`);
  if (!re.test(html)) throw new Error(`watch.html has no ${key} meta tag`);
  return html.replace(re, (_, open, close) => `${open}${value}${close}`);
}

// channel: { id, name, blurb }; image: the picture's path on the site, e.g. /img/share/drift.jpg?v=1a2b3c4d (1200x630);
// watch: the watch page's HTML (default: public/watch.html).
function sharePage(channel, image, watch = fs.readFileSync(WATCH, 'utf8')) {
  const url = `${SITE}/${channel.id}`;
  const title = attr(`${channel.name} · SitBack`);
  const description = attr(`${channel.blurb ? `${channel.blurb} ` : ''}Free and on 24/7: just sit back and watch.`);
  let html = watch.replace(/<title>[^<]*<\/title>/, () => `<title>${title}</title>`);
  html = setMeta(html, 'description', description);
  html = setMeta(html, 'og:title', title);
  html = setMeta(html, 'og:description', description);
  html = setMeta(html, 'og:url', url);
  html = setMeta(html, 'og:image', `${SITE}${attr(image)}`);
  html = setMeta(html, 'og:image:alt', attr(`${channel.name} on SitBack`));
  html = html.replace(/<link rel="canonical"[^>]*>\n?/, '');
  return html.replace('<link rel="icon"', () => `<link rel="canonical" href="${url}">\n<link rel="icon"`);
}

module.exports = { SITE, sharePage };
