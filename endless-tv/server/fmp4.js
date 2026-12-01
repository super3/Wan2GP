// An uploaded MP4 in the pieces that Media Source Extensions join without a gap (public/js/player.js): an initialization
// segment (the tracks, without their sample tables) and fragments of about two seconds that each start on a keyframe (a
// `moof` with the samples' timing, then an `mdat` with their bytes). They are cut from the stored file when asked for,
// so nothing more is stored: the file's sample tables (in `moov`) say where every sample is and when it plays.
//
// Edit lists are applied here rather than left to the browser (browsers differ on them): every track's presentation
// times are moved by the same amount, `start` seconds, chosen so that no sample shows before it is decoded. Clip time 0
// is then at `start` in every track; the player places it with the SourceBuffer's timestampOffset and cuts what comes
// before it (the audio encoder's priming) with its append window, so the sound stays on the picture.
const fs = require('fs/promises');
const { boxes, readAt } = require('./mp4');

const MIN_FRAGMENT_S = 1.9;  // a fragment starts on the first keyframe at least this long after the last one started
const SYNC = 0x02000000;  // sample flags: depends on no other sample
const NOT_SYNC = 0x01010000;  // depends on others, and is not a sync sample

// --- boxes in a buffer ---------------------------------------------------------------------------------------------
// The boxes between `start` and `end` of `buf`: [{ type, start (of the header), body, end }].
function children(buf, start, end) {
  const found = [];
  let position = start;
  while (position + 8 <= end) {
    let size = buf.readUInt32BE(position);
    let header = 8;
    if (size === 1) {
      size = Number(buf.readBigUInt64BE(position + 8));
      header = 16;
    } else if (size === 0) {
      size = end - position;
    }
    if (size < header || position + size > end) break;
    found.push({ type: buf.toString('latin1', position + 4, position + 8), start: position, body: position + header, end: position + size });
    position += size;
  }
  return found;
}

const find = (buf, parent, type) => children(buf, parent.body, parent.end).find((b) => b.type === type);
const hex = (byte) => byte.toString(16).padStart(2, '0');

// An MPEG-4 descriptor at `at`: { tag, body } (its size, which takes 1 to 4 bytes of 7 bits each, is skipped).
function descriptor(buf, at) {
  let position = at + 1;
  for (let i = 0; i < 4 && buf[position++] & 0x80; i++);
  return { tag: buf[at], body: position };
}

// The codec string MSE asks for ("avc1.64001f", "mp4a.40.2"), or null for a codec the players aren't offered this way.
function codecOf(buf, stsd) {
  const entry = children(buf, stsd.body + 8, stsd.end)[0];
  if (!entry) return null;
  if (entry.type === 'avc1' || entry.type === 'avc3') {
    const avcC = children(buf, entry.body + 78, entry.end).find((b) => b.type === 'avcC');
    return avcC ? `${entry.type}.${hex(buf[avcC.body + 1])}${hex(buf[avcC.body + 2])}${hex(buf[avcC.body + 3])}` : null;
  }
  if (entry.type !== 'mp4a' || buf.readUInt16BE(entry.body + 8) !== 0) return null;  // only version 0 sound entries
  const esds = children(buf, entry.body + 28, entry.end).find((b) => b.type === 'esds');
  if (!esds) return null;
  const es = descriptor(buf, esds.body + 4);
  if (es.tag !== 3 || buf[es.body + 2] & 0xe0) return null;  // an ES descriptor without optional fields, as encoders write
  const config = descriptor(buf, es.body + 3);
  if (config.tag !== 4 || buf[config.body] !== 0x40) return null;  // AAC
  const specific = descriptor(buf, config.body + 13);
  const objectType = buf[specific.body] >> 3;
  return specific.tag === 5 && objectType && objectType !== 31 ? `mp4a.40.${objectType}` : null;
}

// --- a track's samples ---------------------------------------------------------------------------------------------
function parseTrack(buf, trak, movieTimescale) {
  const tkhd = find(buf, trak, 'tkhd');
  const mdia = find(buf, trak, 'mdia');
  const mdhd = mdia && find(buf, mdia, 'mdhd');
  const hdlr = mdia && find(buf, mdia, 'hdlr');
  const minf = mdia && find(buf, mdia, 'minf');
  const stbl = minf && find(buf, minf, 'stbl');
  if (!tkhd || !mdhd || !hdlr || !stbl) return null;
  const kind = buf.toString('latin1', hdlr.body + 8, hdlr.body + 12);
  if (kind !== 'vide' && kind !== 'soun') return null;  // timecode, text and other tracks are left out
  const table = (type) => find(buf, stbl, type);
  const stsd = table('stsd');
  const stts = table('stts');
  const stsz = table('stsz');
  const stsc = table('stsc');
  const stco = table('stco') || table('co64');
  const timescale = buf.readUInt32BE(mdhd.body + (buf[mdhd.body] === 1 ? 20 : 12));
  if (!stsd || !stts || !stsz || !stsc || !stco || !timescale) return null;

  const count = buf.readUInt32BE(stsz.body + 8);
  const fixed = buf.readUInt32BE(stsz.body + 4);
  const sizes = new Uint32Array(count);
  for (let i = 0; i < count; i++) sizes[i] = fixed || buf.readUInt32BE(stsz.body + 12 + 4 * i);

  const dts = new Float64Array(count + 1);  // decode times; dts[count] is when the last sample ends
  let n = 0;
  let time = 0;
  for (let e = 0, entries = buf.readUInt32BE(stts.body + 4); e < entries; e++) {
    const samples = buf.readUInt32BE(stts.body + 8 + 8 * e);
    const delta = buf.readUInt32BE(stts.body + 12 + 8 * e);
    for (let k = 0; k < samples && n < count; k++, n++) {
      dts[n] = time;
      time += delta;
    }
  }
  if (n < count) return null;
  dts[count] = time;

  const cts = new Float64Array(count);  // composition offsets (B-frames)
  const ctts = table('ctts');
  if (ctts) {
    const signed = buf[ctts.body] === 1;
    for (let e = 0, i = 0, entries = buf.readUInt32BE(ctts.body + 4); e < entries; e++) {
      const samples = buf.readUInt32BE(ctts.body + 8 + 8 * e);
      const offset = signed ? buf.readInt32BE(ctts.body + 12 + 8 * e) : buf.readUInt32BE(ctts.body + 12 + 8 * e);
      for (let k = 0; k < samples && i < count; k++) cts[i++] = offset;
    }
  }

  let sync = null;  // null: every sample is a sync sample (all audio, and video without an stss)
  const stss = table('stss');
  if (stss) {
    sync = new Uint8Array(count);
    for (let e = 0, entries = buf.readUInt32BE(stss.body + 4); e < entries; e++) sync[buf.readUInt32BE(stss.body + 8 + 4 * e) - 1] = 1;
  }

  const offsets = new Float64Array(count);  // where each sample's bytes are in the file
  const wide = stco.type === 'co64';
  const chunks = buf.readUInt32BE(stco.body + 4);
  let s = 0;
  for (let e = 0, entries = buf.readUInt32BE(stsc.body + 4); e < entries; e++) {
    const first = buf.readUInt32BE(stsc.body + 8 + 12 * e) - 1;
    const perChunk = buf.readUInt32BE(stsc.body + 12 + 12 * e);
    const next = e + 1 < entries ? buf.readUInt32BE(stsc.body + 8 + 12 * (e + 1)) - 1 : chunks;
    for (let c = first; c < next && s < count; c++) {
      let at = wide ? Number(buf.readBigUInt64BE(stco.body + 8 + 8 * c)) : buf.readUInt32BE(stco.body + 8 + 4 * c);
      for (let k = 0; k < perChunk && s < count; k++, s++) {
        offsets[s] = at;
        at += sizes[s];
      }
    }
  }
  if (s < count) return null;

  // The edit list: an empty edit first delays the track; the edit after it says where in the media the track starts.
  let shift = 0;  // in the track's timescale, taken off every presentation time
  const edts = find(buf, trak, 'edts');
  const elst = edts && find(buf, edts, 'elst');
  if (elst) {
    const wideEdit = buf[elst.body] === 1;
    let empty = 0;
    for (let e = 0, entries = buf.readUInt32BE(elst.body + 4); e < entries; e++) {
      const at = elst.body + 8 + e * (wideEdit ? 20 : 12);
      const segment = wideEdit ? Number(buf.readBigUInt64BE(at)) : buf.readUInt32BE(at);
      const mediaTime = wideEdit ? Number(buf.readBigInt64BE(at + 8)) : buf.readInt32BE(at + 4);
      if (mediaTime === -1) {
        empty += segment;
        continue;
      }
      shift = mediaTime - Math.round((empty * timescale) / movieTimescale);
      break;
    }
  }

  return {
    id: buf.readUInt32BE(tkhd.body + (buf[tkhd.body] === 1 ? 20 : 12)),
    kind, timescale, count, sizes, dts, cts, sync, offsets, shift,
    codec: codecOf(buf, stsd),
    boxes: { tkhd, mdhd, hdlr, minf, stsd },
  };
}

// --- writing boxes -------------------------------------------------------------------------------------------------
const u32 = (value) => {
  const b = Buffer.alloc(4);
  b.writeUInt32BE(value);
  return b;
};

function box(type, ...parts) {
  const body = Buffer.concat(parts);
  const head = Buffer.alloc(8);
  head.writeUInt32BE(8 + body.length);
  head.write(type, 4, 'latin1');
  return Buffer.concat([head, body]);
}

const full = (type, version, flags, ...parts) => box(type, u32(((version << 24) | flags) >>> 0), ...parts);

// A copy of the box `b` with its duration set to 0 (a fragmented file's length is unknown up front). The duration is `v0`
// bytes into the body in a version 0 box, `v1` in a version 1 one.
function withoutDuration(buf, b, v0, v1) {
  const copy = Buffer.from(buf.subarray(b.start, b.end));
  const wide = buf[b.body] === 1;
  const at = b.body - b.start + (wide ? v1 : v0);
  if (wide) copy.writeBigUInt64BE(0n, at);
  else copy.writeUInt32BE(0, at);
  return copy;
}

function initSegment(buf, mvhd, tracks) {
  const raw = (b) => buf.subarray(b.start, b.end);
  const trak = (t) => {
    const stbl = box('stbl', raw(t.boxes.stsd), full('stts', 0, 0, u32(0)), full('stsc', 0, 0, u32(0)),
      full('stsz', 0, 0, u32(0), u32(0)), full('stco', 0, 0, u32(0)));
    const minf = box('minf', ...children(buf, t.boxes.minf.body, t.boxes.minf.end).filter((b) => b.type !== 'stbl').map(raw), stbl);
    const mdia = box('mdia', withoutDuration(buf, t.boxes.mdhd, 16, 24), raw(t.boxes.hdlr), minf);
    return box('trak', withoutDuration(buf, t.boxes.tkhd, 20, 28), mdia);
  };
  const mvex = box('mvex', ...tracks.map((t) => full('trex', 0, 0, u32(t.id), u32(1), u32(0), u32(0), u32(0))));
  return Buffer.concat([
    box('ftyp', Buffer.from('iso5', 'latin1'), u32(512), Buffer.from('iso5iso6mp41', 'latin1')),
    box('moov', withoutDuration(buf, mvhd, 16, 24), ...tracks.map(trak), mvex),
  ]);
}

// --- the movie -----------------------------------------------------------------------------------------------------
// The movie in `moov` (a buffer of the box's body), cut into fragments: { tracks, times (when each fragment starts, in
// seconds), init, codecs }. null when it can't be read or has no audio or video.
function parseMovie(buf) {
  try {
    const top = children(buf, 0, buf.length);
    const mvhd = top.find((b) => b.type === 'mvhd');
    const movieTimescale = buf.readUInt32BE(mvhd.body + (buf[mvhd.body] === 1 ? 20 : 12));
    const tracks = top.filter((b) => b.type === 'trak').map((trak) => parseTrack(buf, trak, movieTimescale)).filter(Boolean);
    if (!tracks.length) return null;

    // Fragments start on the video's keyframes (the first track's samples when there is no video).
    const ref = tracks.find((t) => t.kind === 'vide') || tracks[0];
    const starts = [];
    let last = -Infinity;
    for (let i = 0; i < ref.count; i++) {
      const at = ref.dts[i] / ref.timescale;
      if ((!ref.sync || ref.sync[i]) && at - last >= MIN_FRAGMENT_S) {
        starts.push(i);
        last = at;
      }
    }
    if (ref.count && starts[0] !== 0) starts.unshift(0);
    const bounds = starts.map((i) => ref.dts[i] / ref.timescale);
    for (const t of tracks) {
      t.first = new Uint32Array(starts.length + 1);  // the first sample of each fragment; the last entry is the end
      let i = 0;
      bounds.forEach((bound, f) => {
        if (f === 0) return;
        while (i < t.count && t.dts[i] / t.timescale < bound) i++;
        t.first[f] = i;
      });
      t.first[starts.length] = t.count;
    }
    const times = starts.map((i) => Math.max(0, Math.round(((ref.dts[i] + ref.cts[i] - ref.shift) / ref.timescale) * 1000) / 1000));
    // the latest any track starts (its edit list skipping the first samples), so every composition offset stays >= 0
    const start = Math.max(0, ...tracks.map((t) => t.shift / t.timescale));
    for (const t of tracks) t.lead = Math.round(start * t.timescale) - t.shift;
    const codecs = tracks.every((t) => t.codec) ? tracks.map((t) => t.codec).join(',') : null;
    return { tracks, times, start, codecs, init: initSegment(buf, mvhd, tracks) };
  } catch (error) {
    return null;  // a broken moov: the players play the file itself
  }
}

async function readMovie(file) {
  const handle = await fs.open(file, 'r');
  try {
    const { size } = await handle.stat();
    const moov = (await boxes(handle, 0, size)).find((b) => b.type === 'moov');
    return moov ? parseMovie(await readAt(handle, moov.start, moov.end - moov.start)) : null;
  } finally {
    await handle.close();
  }
}

// Fragment `n` of `movie` (read from `file`): a moof, then an mdat with the samples' bytes.
async function fragment(file, movie, n) {
  const parts = movie.tracks.map((t) => ({ t, a: t.first[n], b: t.first[n + 1] })).filter((p) => p.b > p.a);
  const moofSize = 8 + 16 + parts.reduce((sum, p) => sum + 64 + 16 * (p.b - p.a), 0);
  let dataAt = moofSize + 8;  // from the start of the moof, where the next sample's bytes are
  const trafs = parts.map(({ t, a, b }) => {
    const run = Buffer.alloc(8 + 16 * (b - a));
    run.writeUInt32BE(b - a, 0);
    run.writeInt32BE(dataAt, 4);
    for (let i = a; i < b; i++) {
      const at = 8 + 16 * (i - a);
      run.writeUInt32BE(t.dts[i + 1] - t.dts[i], at);
      run.writeUInt32BE(t.sizes[i], at + 4);
      run.writeUInt32BE(!t.sync || t.sync[i] ? SYNC : NOT_SYNC, at + 8);
      run.writeInt32BE(t.cts[i] + t.lead, at + 12);
      dataAt += t.sizes[i];
    }
    const decodeTime = Buffer.alloc(8);
    decodeTime.writeBigUInt64BE(BigInt(t.dts[a]));
    // tfhd: default-base-is-moof; trun (version 1, signed offsets): data offset, and each sample's duration, size,
    // flags and composition offset
    return box('traf', full('tfhd', 0, 0x020000, u32(t.id)), full('tfdt', 1, 0, decodeTime), full('trun', 1, 0x000f01, run));
  });
  const moof = box('moof', full('mfhd', 0, 0, u32(n + 1)), ...trafs);

  const handle = await fs.open(file, 'r');
  let data;
  try {
    const reads = [];
    for (const { t, a, b } of parts) {  // adjacent samples are read together
      for (let i = a; i < b;) {
        let end = t.offsets[i] + t.sizes[i];
        let j = i + 1;
        for (; j < b && t.offsets[j] === end; j++) end += t.sizes[j];
        reads.push(readAt(handle, t.offsets[i], end - t.offsets[i]));
        i = j;
      }
    }
    data = Buffer.concat(await Promise.all(reads));
  } finally {
    await handle.close();
  }
  if (data.length !== dataAt - moofSize - 8) throw new Error('the file is shorter than its sample tables say');
  const mdat = Buffer.alloc(8);
  mdat.writeUInt32BE(8 + data.length);
  mdat.write('mdat', 4, 'latin1');
  return Buffer.concat([moof, mdat, data]);
}

// The movies last asked for, read once: stored files never change (each upload gets a new name).
class Fragmenter {
  constructor(limit = 32) {
    this.limit = limit;
    this.movies = new Map();
  }

  movie(file) {
    let pending = this.movies.get(file);
    if (pending) {
      this.movies.delete(file);  // the most recent last
    } else {
      pending = readMovie(file);
      pending.catch(() => this.movies.delete(file));  // a file that couldn't be read is tried again next time
    }
    this.movies.set(file, pending);
    if (this.movies.size > this.limit) this.movies.delete(this.movies.keys().next().value);
    return pending;
  }

  // What the players need before asking for pieces: the codecs, where clip time 0 is in the fragments' times, and when
  // (in clip time) each fragment starts.
  async index(file) {
    const movie = await this.movie(file);
    return movie && { codecs: movie.codecs, start: movie.start, fragments: movie.times };
  }

  async init(file) {
    const movie = await this.movie(file);
    return movie && movie.init;
  }

  async fragment(file, n) {
    const movie = await this.movie(file);
    return movie && Number.isInteger(n) && n >= 0 && n < movie.times.length ? fragment(file, movie, n) : null;
  }
}

module.exports = { Fragmenter, parseMovie, MIN_FRAGMENT_S };
