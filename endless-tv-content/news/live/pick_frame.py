#!/usr/bin/env python3
"""Finds a resting frame of the anchor in a reviewed clip: a frame clips can start and end on, like the stills. Used to choose
news_anchor_rest_{b,c,d}_832x480.png, the frames ROTATE cycles through (issue #23), and the neutral still.

The frame comes from the middle of the clip (MIDDLE) and must show the anchor at rest: lips closed and relaxed (not pursed
mid-word), eyes open, not smiling, her head near where it is in the first still and the same size, and the background as in
one of the stills. MediaPipe's face mesh measures the face; among the frames that pass, the one nearest the clip's middle
wins. Prints one line of JSON: the frame and its measures, or {"frame": null, "why": ...} when no frame passes. Look at the
frame before using it.

Runs in its own environment (MediaPipe needs numpy < 2, WanGP's has numpy 2):

    pick_frame.py CLIP.mp4 OUT.png STILL.png [STILL.png ...]    (the first still is the reference for her head)"""
import json
import subprocess
import sys

import cv2
import mediapipe as mp
import numpy as np

W, H, B = 832, 480, 16
MIDDLE = (0.2, 0.8)  # the part of the clip a frame may come from
OPEN_MAX = 0.012  # inner-lip gap / eye distance: lips closed (mid-word frames are 0.04-0.2)
LIFT_MAX = 0.02  # mouth corners above the lip centre / eye distance: the warm still's closed smile is 0.05
WIDTH_MIN, WIDTH_MAX = 0.53, 0.66  # mouth width / eye distance: pursed lips are under 0.5, the warm still's smile 0.69
EYE_MIN = 0.30  # eye opening / eye width: below is a blink or a squint
POSE_MAX = 16.0  # pixels between the nose tip and the still's (eyes are 52 px apart): some variety, and no drift from the still
SCALE_TOL = 0.04  # face size against the still's
BACKGROUND_MAX = 6.5  # mean change of the background blocks from the nearest still (clips sit at 3-5 from their own still)
MASK = np.ones((H // B, W // B), bool)
MASK[64 // B:(420 + B - 1) // B, 240 // B:(600 + B - 1) // B] = False  # the anchor's box, as in news_render_box.py

mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)


def face(rgb):
    found = mesh.process(rgb)
    if not found.multi_face_landmarks:
        return None
    p = np.array([(m.x * W, m.y * H) for m in found.multi_face_landmarks[0].landmark])
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
    eyes = d(33, 263)
    centre_y = (p[13][1] + p[14][1]) / 2
    return {"open": d(13, 14) / eyes, "width": d(61, 291) / eyes, "lift": (centre_y - (p[61][1] + p[291][1]) / 2) / eyes,
            "eye": (d(159, 145) / d(33, 133) + d(386, 374) / d(362, 263)) / 2, "nose": p[1], "eyes": eyes}


def background(gray, still_gray):
    change = np.abs(gray.astype(np.float32) - still_gray.astype(np.float32)).reshape(H // B, B, W // B, B).mean(axis=(1, 3))
    return float(change[MASK].mean())


def main():
    clip, out, still_paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    stills = [cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB) for path in still_paths]
    ref = face(stills[0])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    n = len(frames)
    middle = (n - 1) / 2
    still_grays = [cv2.cvtColor(still, cv2.COLOR_RGB2GRAY) for still in stills]
    tried = 0
    for index in sorted(range(int(n * MIDDLE[0]), int(n * MIDDLE[1]) + 1), key=lambda i: abs(i - middle)):
        rgb = np.ascontiguousarray(frames[index])
        m = face(rgb)
        tried += 1
        if m is None:
            continue
        pose = float(np.linalg.norm(m["nose"] - ref["nose"]))
        scale = m["eyes"] / ref["eyes"]
        if (m["open"] > OPEN_MAX or m["lift"] > LIFT_MAX or not WIDTH_MIN <= m["width"] <= WIDTH_MAX or m["eye"] < EYE_MIN or pose > POSE_MAX
                or abs(scale - 1) > SCALE_TOL):
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        bg = min(background(gray, still_gray) for still_gray in still_grays)
        if bg > BACKGROUND_MAX:
            continue
        cv2.imwrite(out, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        print(json.dumps({"frame": index, "of": n, "open": round(m["open"], 4), "lift": round(m["lift"], 4), "width": round(m["width"], 3),
                          "eye": round(m["eye"], 3), "pose": round(pose, 1), "scale": round(scale, 3), "background": round(bg, 2)}))
        return
    print(json.dumps({"frame": None, "of": n, "tried": tried, "why": "no frame in the middle of the clip with the anchor at rest"}))


if __name__ == "__main__":
    main()
