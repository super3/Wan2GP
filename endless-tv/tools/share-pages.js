#!/usr/bin/env node
// Writes each channel's own page, public/<id>.html (server/share.js), and one for each of its aliases (Api.ALIASES), for the channels on the server that have a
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
    const image = `/img/share/${channel.id}.jpg?v=${version}`;
    fs.writeFileSync(path.join(PUBLIC, `${channel.id}.html`), sharePage(channel, image));
    console.log(`${channel.id}: public/${channel.id}.html`);
    for (const [alias, id] of Object.entries(Api.ALIASES)) {
      if (id !== channel.id) continue;
      // a link to one episode (Api.STARTS) previews that episode, with its own picture
      const episode = Api.STARTS[alias];
      const own = episode && path.join(PUBLIC, 'img', 'share', `${alias}.jpg`);
      if (episode && !fs.existsSync(own)) throw new Error(`${alias}: no public/img/share/${alias}.jpg`);
      const page = episode
        ? sharePage({ ...channel, id: alias, name: `${episode.name} · ${channel.name}`, blurb: episode.blurb },
          `/img/share/${alias}.jpg?v=${crypto.createHash('sha1').update(fs.readFileSync(own)).digest('hex').slice(0, 8)}`)
        : sharePage({ ...channel, id: alias }, image);
      fs.writeFileSync(path.join(PUBLIC, `${alias}.html`), page);
      console.log(`${channel.id}: public/${alias}.html (alias)`);
    }
  }
}

main().catch((error) => {
  console.error(error.message);
  process.exit(1);
});
