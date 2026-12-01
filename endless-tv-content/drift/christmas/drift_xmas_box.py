#!/usr/bin/env python3
"""Drift for December: the Thanksgiving fireplace still (endless-tv-content/drift/christmas/thanksgiving_room_1920x1088.png, the
channel's current start image) edited into Christmas looks with MiniMax H3-Image 33B (edit mode "KI": the still is <Picture 1> and
sets the proportions; its own 6-step schedule, no guidance, BF16, sdpa). Each look at two seeds, generated near 16 MP (5472x3072),
centre-cropped to 1920:1088 and downscaled to exactly 1920x1088 (Lanczos), the clips' size: /root/report/x_<look>_<seed>.png.
Prints RESULT lines; writes /root/report/results.json and a contact sheet, xmas.jpg.

    python drift_xmas_box.py --attention sdpa --profile 2 --verbose 1"""
import json
import os
import sys
import time
import traceback

ROOT, REPORT = "/root/Wan2GP", "/root/report"
CLI = sys.argv[1:]
SOURCE = os.path.join(ROOT, "endless-tv-content", "drift", "christmas", "thanksgiving_room_1920x1088.png")
SEEDS = [7, 21]
OVERRIDES = "attention_mode='sdpa', transformer_quantization='bf16', text_encoder_quantization='bf16'"
BASE = {"model_type": "minimax_h3_image", "image_mode": 1, "resolution": "5472x3072", "num_inference_steps": 6, "guidance_phases": 1,
        "guidance_scale": 1.0, "sample_solver": "euler", "batch_size": 1, "prompt_enhancer": "", "activated_loras": [],
        "loras_multipliers": "", "skip_steps_cache_type": "", "overrides": OVERRIDES, "video_prompt_type": "KI"}

KEEP = ("The fieldstone fireplace with its wood fire, brick firebox, stone hearth and wooden mantel in <Picture 1> is <Subject 1>. "
        "The armchair with the cream knitted blanket and the plaid throw in <Picture 1> is <Subject 2>. The two wall lamps above the "
        "mantel and the table lamp in <Picture 1> are <Subject 3>. The room in <Picture 1>, its dark walls, wooden floor, woven rug, "
        "the tall window frame on the right and the exact camera position and framing, is <Subject 4>. "
        "The target image shows the same room decorated for Christmas. <Subject 1> is partially preserved; the stones, the lively "
        "fire, the firebox, the hearth and the mantel remain exactly as they are, while every autumn decoration is removed: the "
        "maple leaf garland, the pumpkins, the gourds, the wheat and the corn. <Subject 2> is fully preserved. <Subject 3> is fully "
        "preserved. <Subject 4> is partially preserved; the walls, floor, rug, window frame and the camera framing stay identical, "
        "while the view through the window and the small side table's bowl of apples change. ")
END = (" The fire stays the brightest light in the room, the image keeps the same warm, cozy, photographic look as <Picture 1>, "
       "and the room is empty: no people, no pets, no text, no logos.")
LOOKS = {
    "classic": KEEP + ("A thick evergreen garland woven with warm white fairy lights and red velvet bows runs along the mantel where the "
                       "leaves were, with a few pinecones tucked into it. Three red and white knitted stockings hang from the mantel. "
                       "On the hearth, wrapped presents in red, green and gold paper with ribbons sit where the pumpkins were. On the "
                       "side table a plate of gingerbread cookies replaces the apples. Through the window, snow falls softly in the "
                       "blue evening over snow-covered pine trees.") + END,
    "eve": KEEP + ("A tall decorated Christmas tree now stands between the armchair and the window, hung with warm white lights, red and "
                   "gold glass baubles and a small gold star, with wrapped presents under it. Evergreen boughs and three lit pillar "
                   "candles line the mantel, and two knitted stockings hang below it. On the side table a mug of hot cocoa with "
                   "marshmallows replaces the apples. Through the window, it is a deep blue snowy night with large snowflakes "
                   "drifting past the glass.") + END,
    "woodland": KEEP + ("Rustic pine and cedar boughs with natural pinecones, dried orange slices and a red and green plaid ribbon "
                        "run along the mantel where the leaves were. Two small wooden reindeer figures stand on the mantel. On the "
                        "hearth, a basket of split birch logs and two black iron lanterns with lit candles sit where the pumpkins "
                        "were. On the side table a small bowl of red berries and pinecones replaces the apples. Through the window, "
                        "a snowy pine forest at dusk, with snow resting on the branches.") + END,
    "poinsettia": KEEP + ("Red poinsettias in small brass pots stand along the mantel among evergreen sprigs and brass candlesticks "
                          "with lit white tapers, where the leaves were. A round evergreen wreath with a red bow hangs on the stones "
                          "above the firebox. On the hearth, two large red poinsettias in woven baskets sit where the pumpkins were. "
                          "On the side table a small potted poinsettia replaces the apples. Through the window, gentle snow falls "
                          "in the evening light.") + END,
    "morning": KEEP + ("It is Christmas morning: soft pale daylight from the window mixes with the warm firelight. An evergreen "
                       "garland with small red bows and white lights runs along the mantel where the leaves were, and three red "
                       "stockings filled with small gifts hang from it. On the hearth, a few opened presents with loose ribbons and "
                       "folded wrapping paper sit where the pumpkins were. On the side table two mugs of cocoa replace the apples. "
                       "Through the window, fresh white snow covers the pine trees under a bright overcast sky.") + END,
}
RESULTS = {"source": SOURCE, "seeds": SEEDS, "images": {}}


def say(tag, payload):
    print("RESULT " + tag + " " + json.dumps(payload)[:3000], flush=True)


def save():
    json.dump(RESULTS, open(os.path.join(REPORT, "results.json"), "w"), indent=1)


def main():
    from PIL import Image, ImageDraw
    os.makedirs(REPORT, exist_ok=True)
    os.chdir(ROOT)
    sys.path[:0] = [ROOT]
    from shared.api import init

    session = init(root=ROOT, output_dir=os.path.join(ROOT, "outputs", "drift_xmas"), cli_args=CLI, console_output=False)
    say("plan", {"looks": list(LOOKS), "seeds": SEEDS, "source": os.path.exists(SOURCE)})
    made = []
    for seed in SEEDS:  # every look once first, so a slow box still has one of each
        for look, prompt in LOOKS.items():
            name = f"x_{look}_{seed}"
            record = RESULTS["images"][name] = {"look": look, "seed": seed}
            t0 = time.monotonic()
            try:
                result = session.submit_task({**BASE, "prompt": prompt, "seed": seed, "image_refs": [SOURCE]}).result()
                record.update(ok=result.success, wall_s=round(time.monotonic() - t0, 1), errors=[str(e)[:300] for e in result.errors][:2])
                if result.success:
                    big = Image.open(result.generated_files[-1]).convert("RGB")
                    record["generated_size"] = list(big.size)
                    width = round(big.height * 1920 / 1088)
                    left = (big.width - width) // 2
                    small = big.crop((left, 0, left + width, big.height)).resize((1920, 1088), Image.LANCZOS)
                    small.save(os.path.join(REPORT, name + ".tmp.png"))
                    os.replace(os.path.join(REPORT, name + ".tmp.png"), os.path.join(REPORT, name + ".png"))
                    made.append(name)
            except Exception as error:  # noqa: BLE001 - one image failing leaves the others
                traceback.print_exc()
                record["error"] = repr(error)[:400]
            say("image", {"name": name, **{k: v for k, v in record.items() if k not in ("look", "seed")}})
            save()
    if made:
        tiles = [Image.open(os.path.join(REPORT, n + ".png")).resize((640, 363)) for n in made]
        sheet = Image.new("RGB", (640 * 2, 383 * ((len(tiles) + 1) // 2)), (0, 0, 0))
        for i, (n, t) in enumerate(zip(made, tiles)):
            sheet.paste(t, ((i % 2) * 640, (i // 2) * 383 + 20))
            ImageDraw.Draw(sheet).text(((i % 2) * 640 + 6, (i // 2) * 383 + 4), n, fill=(255, 255, 0))
        sheet.save(os.path.join(REPORT, "xmas.jpg"), quality=85)
    say("DONE", {"made": len(made)})


if __name__ == "__main__":
    main()
