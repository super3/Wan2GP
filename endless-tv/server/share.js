// A channel's own page for sitback.tv/<id> (public/<id>.html, which GitHub Pages serves at /<id> with no redirect; written
// by tools/share-pages.js). Link previews (Reddit, iMessage, Slack, Discord) run no scripts, so they read this page's
// title, blurb and picture: the channel's, not the site's. A browser goes straight on to the guide with the channel picked (/?ch=<id>, keeping any ?at=
// and ?genre=). The Railway app answers /<id> itself (app.js).
const SITE = 'https://sitback.tv';

const attr = (text) => String(text).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

// channel: { id, name, blurb }; image: the picture's path on the site, e.g. /img/share/drift.jpg?v=1a2b3c4d (1200x630).
function sharePage(channel, image) {
  const url = `${SITE}/${channel.id}`;
  const title = attr(`${channel.name} · SitBack`);
  const description = attr(`${channel.blurb ? `${channel.blurb} ` : ''}Free and on 24/7: just sit back and watch.`);
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<meta name="description" content="${description}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="SitBack">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:url" content="${url}">
<meta property="og:image" content="${SITE}${attr(image)}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${attr(`${channel.name} on SitBack`)}">
<meta name="twitter:card" content="summary_large_image">
<link rel="canonical" href="${url}">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<script>
  (function () {
    var rest = location.search.replace(/^\\?/, '');
    location.replace(${JSON.stringify(`/?ch=${channel.id}`)} + (rest ? '&' + rest : '') + location.hash);
  })();
</script>
</head>
<body style="background:#0E0E10;color:#FFFFFF;font-family:sans-serif">
<p><a href="/?ch=${channel.id}" style="color:#FFFFFF">${attr(channel.name)} on SitBack</a></p>
</body>
</html>
`;
}

module.exports = { SITE, sharePage };
