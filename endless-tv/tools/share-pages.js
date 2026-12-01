#!/usr/bin/env node
// Writes each channel's own page, public/<id>/index.html (server/share.js), for the channels on the server that have a
// picture at public/img/share/<id>.jpg (1200x630, e.g. a frame of the channel). The picture's link carries a hash of the
// file, so a changed picture is fetched again. Run it after adding a channel or changing its name, blurb or picture, then
// commit public/: GitHub Pages serves what is committed.
//     node tools/share-pages.js [https://<app>.up.railway.app]
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const Api = require('../public/js/api.js');
const { sharePage } = require('../server/share');

const PUBLIC = path.join(__dirname, '..', 'public');

async function main() {
  const server = (process.argv[2] || Api.RAILWAY).replace(/\/$/, '');
  const response = await fetch(`${server}/api/channels`);
  if (!response.ok) throw new Error(`${server}/api/channels: HTTP ${response.status}`);
  for (const channel of (await response.json()).channels) {
    const picture = path.join(PUBLIC, 'img', 'share', `${channel.id}.jpg`);
    if (!Api.channelPath(channel.id) || !fs.existsSync(picture)) {
      console.log(`${channel.id}: skipped (${Api.channelPath(channel.id) ? 'no public/img/share picture' : 'reserved name'})`);
      continue;
    }
    const version = crypto.createHash('sha1').update(fs.readFileSync(picture)).digest('hex').slice(0, 8);
    fs.mkdirSync(path.join(PUBLIC, channel.id), { recursive: true });
    fs.writeFileSync(path.join(PUBLIC, channel.id, 'index.html'), sharePage(channel, `/img/share/${channel.id}.jpg?v=${version}`));
    console.log(`${channel.id}: public/${channel.id}/index.html`);
  }
}

main().catch((error) => {
  console.error(error.message);
  process.exit(1);
});
