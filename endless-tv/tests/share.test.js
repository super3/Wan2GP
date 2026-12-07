const fs = require('fs');
const path = require('path');
const vm = require('vm');
const { SITE, sharePage } = require('../server/share');
const Api = require('../public/js/api.js');

const PUBLIC = path.join(__dirname, '..', 'public');
const meta = (html, key) => (new RegExp(`<meta (?:property|name)="${key}" content="([^"]*)">`).exec(html) || [])[1];

// Runs a page's script as a browser at `href` would, and says where it sent the browser.
function redirectOf(html, href) {
  const url = new URL(href);
  let to = null;
  const location = { pathname: url.pathname, search: url.search, hash: url.hash, replace: (target) => { to = target; } };
  vm.runInNewContext(/<script>([\s\S]*?)<\/script>/.exec(html)[1], { location });
  return to;
}

test("a channel's page carries its own title, blurb and picture, escaped", () => {
  const html = sharePage({ id: 'laugh-track', name: 'Laugh "Track"', blurb: 'Stand-up <live> & loud.' }, '/img/share/laugh-track.jpg?v=1&x=2');
  expect(meta(html, 'og:title')).toBe('Laugh &quot;Track&quot; · SitBack');
  expect(meta(html, 'og:description')).toBe('Stand-up &lt;live&gt; &amp; loud. Free and on 24/7: just sit back and watch.');
  expect(meta(html, 'og:image')).toBe(`${SITE}/img/share/laugh-track.jpg?v=1&amp;x=2`);
  expect(meta(html, 'og:url')).toBe(`${SITE}/laugh-track`);
  expect(meta(html, 'twitter:card')).toBe('summary_large_image');
  expect(meta(sharePage({ id: 'x', name: 'X' }, '/i.jpg'), 'og:description')).toBe('Free and on 24/7: just sit back and watch.');
});

test("a channel's page is the watch page, playing that channel", () => {
  const html = sharePage({ id: 'drift', name: 'Drift', blurb: '' }, '/img/share/drift.jpg');
  expect(html).toContain('id="watch"');
  expect(html).toContain('<script src="/js/watch.js');
  expect(html).not.toMatch(/<script>/);  // no inline script: the Railway app's CSP blocks those
  expect(html).toContain('<link rel="canonical" href="https://sitback.tv/drift">');
  expect(Api.watchedId('', '/drift')).toBe('drift');
});

test('the 404 page sends a channel link without its own page, and old watch links, to the watch page', () => {
  const html = fs.readFileSync(path.join(PUBLIC, '404.html'), 'utf8');
  expect(redirectOf(html, 'https://sitback.tv/new-channel?ref=x')).toBe('/watch?ch=new-channel&ref=x');
  expect(redirectOf(html, 'https://sitback.tv/watch/drift')).toBe('/watch?ch=drift');
  expect(redirectOf(html, 'https://sitback.tv/a/b/c')).toBe('/');
});

test('every committed channel page links its own picture and plays its channel, aliases included', () => {
  const pages = fs.readdirSync(PUBLIC).map((name) => (/^(.+)\.html$/.exec(name) || [])[1]).filter(Api.channelPath);
  expect(pages).toEqual(expect.arrayContaining(['riverside-news', 'riverside-news2']));
  const watch = fs.readFileSync(path.join(PUBLIC, 'watch.html'), 'utf8');
  for (const id of pages) {
    const html = fs.readFileSync(path.join(PUBLIC, `${id}.html`), 'utf8');
    expect(meta(html, 'og:url')).toBe(`${SITE}/${id}`);
    const image = new URL(meta(html, 'og:image').replace(/&amp;/g, '&'));
    expect(fs.existsSync(path.join(PUBLIC, image.pathname))).toBe(true);
    // the same page and scripts as watch.html (run tools/share-pages.js after changing it)
    expect(html.match(/<script src="[^"]+"><\/script>/g)).toEqual(watch.match(/<script src="[^"]+"><\/script>/g));
    expect(html.slice(html.indexOf('<body>'))).toBe(watch.slice(watch.indexOf('<body>')));
  }
});

test("a channel's page refuses a watch page without the tags it fills in", () => {
  expect(() => sharePage({ id: 'drift', name: 'Drift' }, '/i.jpg', '<html><head><title>x</title></head></html>'))
    .toThrow('watch.html has no description meta tag');
});
