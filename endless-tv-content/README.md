# Endless TV content sources

The sources behind the Endless TV channels' clips: scripts, prompts, the code that draws the cartoons, and the exact key frames the GPU boxes rendered from. The rendered videos live on the Endless TV app (Railway volume), not here.

## news/

### Riverside Today, every day

- `riverside_news_YYYY-MM-DD_script.md`: the day's script, with its sources.
- `YYYY-MM-DD/news_lines.json`: the script as the GPU box reads it. Each line is one clip of about 5 seconds: the Today opening, the body, then the Today sign-off. `tones` gives every line a tone, in the same order.
- `live/news_render_box.py`: renders a day's lines on a rented GPU and checks every clip (background, and speech against the line). Clips that fail are rendered again.

**The anchor's face follows the story (issue #21).** Every line is tagged when the script is written. The render script refuses a lines file without tones.

| Tone | For | Her face |
|---|---|---|
| `serious` | deaths, injuries, disasters, war, attacks, executions, serious crime | serious and composed, never smiling |
| `neutral` | politics, business, courts, most news | calm and neutral, not smiling |
| `light` | the welcome, light or happy stories, the sign-off | a warm smile |

Tag a whole story the same way, including its line in the opening's rundown. When in doubt, choose `neutral` over `light`.

There are two anchor stills:

- `live/news_anchor_832x480.png` has a closed smile. Clips start and end on it only where both clips meeting there are light.
- `live/news_anchor_neutral_832x480.png` has her lips closed and no smile. It is used everywhere else, so a serious story never starts or ends on a smile.

Before a segment goes on air, watch its serious stories for her expression, not just the speech.

**After the render, every day:**

1. Join the chosen clips in airing order into `riverside_today_YYYY-MM-DD.mp4`.
2. Steady the background: `python tools/steady_bg.py riverside_today_YYYY-MM-DD.mp4 riverside_today_YYYY-MM-DD_steady.mp4 --save-assets DIR`. The studio, skyline and desk outside a soft mask around the anchor come from one clean plate (the median of the segment itself), so they stop flickering between clips. It takes about 15 ms a frame on a CPU. Look at `DIR/mask.png`: it should cover her, her hands and the papers, and nothing else.
3. Watch the steady version, then put it on air once it is approved.

### The first script

`riverside_news_2026-11-25_script.md` is a 10-minute Riverside News script on five of the day's top stories. It airs as Riverside Today (7 am to 7 pm Eastern) or Riverside Tonight: only the opening and the sign-off differ. It's a draft for review, not yet rendered. It is split into 40 clips of 15 seconds, each read by the anchor on the channel's first frame, and has sources and review notes at the end.

`live/` is that script as it renders live, in real time, with the H3 Live plugin (MiniMax H3 FL2VA Pruned pi-H3 DWD 2-Step, 832x480, 124-frame clips of 5.17 seconds that start and end on the anchor still):

- `split_lines.py` splits the script into lines of at most 13 words, one per clip; `news_lines.json` is its output, with a few breaks fixed by hand (133 clips an airing, about 11.5 minutes, plus the Tonight opening and sign-off).
- `news_anchor_832x480.png` is the anchor still every clip starts and ends on.
- `news_live_box.py` is the GPU box script: it encodes every line's prompt before the session, then renders them all in one live session and publishes each clip as soon as it is ready.

## laugh-track/

`comic_sets.py` holds the stand-up sets: each comic's look and eight 15-second bits. Each bit is rendered as one clip that starts and ends on the comic's still, and `tools/make_set.py` joins a comic's eight clips into a 2-minute set.

## doodle/

Five original 2-minute cartoon shorts, one per 90s-TV-inspired style. The characters, stories, settings and music are all original.

| Folder | Short | Status |
|---|---|---|
| `retro_exaggerated` | Bertram Bigsby in *The Littlest Crossing* | Rendered, on Doodle |
| `bold_shapes` | *Squeaky Doyle: One Little Smudge* | Rendering |
| `desert_chase` | Pip the Armadillo in *Clean Sweep* | Rendering |
| `geometric_lab` | Mr. Hoist in *One Small Passenger* | Key frames ready, not rendered yet |
| `wobble_suburb` | *Wendell in: One Lousy Dandelion* | Key frames ready, not rendered yet |

Each folder has:

- **`script.md`**: the script (logline, beats, dialogue).
- **`shots.json`**: the shot list: each shot's H3 prompt, length in frames, and its start and end key frames.
- **`keys/`**: the key frames, exactly as the GPU boxes received them (1280x704, JPEG quality 93, 4:4:4).
- **`code/`**:
  - The drawing code that makes the key frames, plus the title and end cards and the synthesised music bed.
  - `assemble.py RENDERS_DIR OUT.mp4`, which joins the rendered shots (named `s01.mp4`, `s02.mp4`, …) with the cards and the music.
- **`style/`**: the style study: notes, the H3 prompt and the key art.

Left out because of size, and regenerated by the code: the music beds (WAV), the title and end cards, and the animatics.

## tools/

| File | What it does |
|---|---|
| `pack_all.py` | Packs every short's key frames into runs on the Endless TV app, plus one render command per GPU box. Run ids must be lowercase, and the boxes see only the latest 50 runs, so everything for every box has to fit in one batch. |
| `shorts_box.py` | The GPU box script. It renders each shot from its start key frame to its end key frame on MiniMax H3 FL2VA 33B, using the Larry v4 4-step profile with Audio Refinement, at 1280x704. |
| `post_short.py` | The older one-short-at-a-time version of `pack_all.py`. |
| `make_set.py` | Joins clips that start and end on the same still into one set, dropping the duplicate frame at each join. |
| `steady_bg.py` | Steadies the background of a locked-off anchor shot: a still plate outside a soft mask around the anchor. Run on every Riverside Today segment after the join. |

The scripts use the paths of the session that made them (a scratchpad folder and `outputs/shorts/<slug>`). Adjust those before reusing them.
