"""Live face recognition on the OpenMV N6, several faces at once.

BlazeFace finds the faces, my own network (INT8, on the NPU) turns each face
into a 128-value embedding, and the camera compares it with a small gallery.

Every face gets its own track: a box that is followed from frame to frame.
Each track collects embeddings for WINDOW_MS and then decides on their mean.
A name is only shown if the best match is above THR and clearly better
(by DELTA) than the second best. Otherwise the face is "unknown".

Enrollment: press the SW button on the board, or set ENROLL = True to start
it automatically 5 s after the script starts. Only one face may be in the
picture while enrolling. To add another person, change NAME and enroll again.

Before running: put the INT8 model into the ROMFS with the OpenMV IDE and
check its name with os.listdir("/rom").
"""
import csi, ml, time, math, image, os, json
from ml.postprocessing.mediapipe import BlazeFace
from machine import Pin

MODEL = "/rom/facenet_slim_gap_beta0_npu.onnx"
GALLERY = "/flash/gallery_beta0.json"     # stays on the camera
NAME = "Person"                           # name for the next enrollment
ENROLL = True                             # True: enroll NAME 5 s after start
N_ENROLL = 150                            # frames averaged for one gallery entry
THR = 0.8                                 # best match must be above this
DELTA = 0.05                              # ... and beat the second best by this much
MARGIN = 0.05                             # small border around the face box, less background
WINDOW_MS = 1000                          # each track decides on the mean of this time
MAX_FACES = 3                             # each face costs ~10 ms on the NPU
LOST_MS = 500                             # a track is dropped after this time without its face

csi0 = csi.CSI()
csi0.reset()
csi0.pixformat(csi.RGB565)
csi0.framesize(csi.VGA)
csi0.window((400, 400))

det = ml.Model("/rom/blazeface_front_128.tflite", postprocess=BlazeFace(threshold=0.5))
emb = ml.Model(MODEL)
button = Pin("SW", Pin.IN)                # user button, 0 = pressed
print("models loaded:", emb)


# ---------------------------------------------------------------- helpers

def find_boxes(dets):
    """BlazeFace returns nested lists (boxes, scores, keypoints).
    This collects every (x, y, w, h), so the shape of the list does not matter."""
    out = []
    def walk(o):
        if isinstance(o, (list, tuple)):
            if len(o) == 4 and all(isinstance(a, (int, float)) for a in o):
                out.append(tuple(int(a) for a in o))
                return
            for e in o:
                walk(e)
    walk(dets)
    out.sort(key=lambda b: -b[2] * b[3])  # largest faces first
    return out[:MAX_FACES]


def crop_face(img, r, margin=MARGIN, size=112):
    """Square crop around the face box, scaled to 112x112 like in training."""
    x, y, w, h = r
    s = min(int(max(w, h) * (1 + 2 * margin)), img.width(), img.height())
    cx, cy = x + w // 2, y + h // 2
    x0 = max(0, min(img.width() - s, cx - s // 2))     # keep the crop inside the image
    y0 = max(0, min(img.height() - s, cy - s // 2))
    return img.copy(roi=(x0, y0, s, s), x_scale=(size + 0.5) / s,
                    y_scale=(size + 0.5) / s, hint=image.AREA)


def normalize(v):
    n = math.sqrt(sum(a * a for a in v))
    return [a / n for a in v]


def embed(face):                          # 128 values, length 1
    return normalize([float(a) for a in emb.predict([face])[0].flatten()])


def mean(vs):
    return [sum(c) / len(vs) for c in zip(*vs)]


def dot(a, b):                            # cosine similarity, because both have length 1
    return sum(x * y for x, y in zip(a, b))


def decide(m):
    """Best and second best match, then the THR and DELTA rule."""
    scores = sorted(((dot(m, g), k) for k, g in gallery.items()), reverse=True)
    s1, who = scores[0]
    s2 = scores[1][0] if len(scores) > 1 else -1.0
    known = s1 > THR and s1 - s2 > DELTA
    label = "%s %.2f" % (who, s1) if known else "unknown %.2f" % s1
    print(label, "| 2nd %.2f | gap %.2f" % (s2, s1 - s2))
    return label


def center(b):
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def match(tracks, boxes):
    """Give every box the closest track from the last frames.
    A face moves only a little between two frames, so the closest one is the same person."""
    pairs = []
    for i, b in enumerate(boxes):
        bx, by = center(b)
        for j, t in enumerate(tracks):
            tx, ty = center(t["box"])
            d = math.sqrt((bx - tx) ** 2 + (by - ty) ** 2)
            if d < 0.6 * max(b[2], b[3]):            # further away: a different face
                pairs.append((d, i, j))
    pairs.sort()
    box_to_track, used = {}, set()
    for d, i, j in pairs:
        if i not in box_to_track and j not in used:
            box_to_track[i] = j
            used.add(j)
    return box_to_track


# ---------------------------------------------------------------- gallery

gallery = {}
try:
    with open(GALLERY) as f:
        gallery = json.load(f)
    print("gallery loaded:", ", ".join(gallery))
except OSError:
    print("no gallery yet - press SW (or set ENROLL = True) to enroll", NAME)

# ---------------------------------------------------------------- main loop

tracks = []                               # one dict per face: box, win, t_start, label, seen
enrolling, buf = False, []
enroll_at = time.ticks_add(time.ticks_ms(), 5000) if ENROLL else None
clock = time.clock()

while True:
    clock.tick()
    now = time.ticks_ms()
    img = csi0.snapshot()
    boxes = find_boxes(det.predict([img]))

    # start enrollment with the button or the timer
    start_now = enroll_at is not None and time.ticks_diff(now, enroll_at) >= 0
    if (button.value() == 0 or start_now) and not enrolling:
        enrolling, buf, enroll_at = True, [], None
        print("enrolling", NAME)

    # enrollment: only with exactly one face in the picture
    if enrolling:
        if len(boxes) == 1:
            r = boxes[0]
            buf.append(embed(crop_face(img, r)))
            img.draw_rectangle(r, color=(0, 200, 255), thickness=2)
            img.draw_string((r[0], max(0, r[1] - 18)), "enrolling %d/%d" % (len(buf), N_ENROLL),
                            color=(0, 200, 255), scale=2)
            if len(buf) == N_ENROLL:
                gallery[NAME] = normalize(mean(buf))
                with open(GALLERY, "w") as f:
                    json.dump(gallery, f)
                os.sync()                 # make sure the file is really written
                print("saved:", NAME)
                enrolling, buf, tracks = False, [], []
        elif boxes:
            img.draw_string((10, 10), "only one face while enrolling", color=(255, 0, 0), scale=2)
        continue

    # recognition: follow every face and let each one decide on its own window
    box_to_track = match(tracks, boxes)
    for i, r in enumerate(boxes):
        if i in box_to_track:
            t = tracks[box_to_track[i]]
            t["box"] = r
        else:                             # new face: new track with an empty window
            t = {"box": r, "win": [], "t_start": now, "label": "..."}
            tracks.append(t)
        t["seen"] = now

        if not gallery:
            t["label"] = "unknown"
        else:
            t["win"].append(embed(crop_face(img, r)))
            if time.ticks_diff(now, t["t_start"]) >= WINDOW_MS:
                t["label"] = decide(normalize(mean(t["win"])))
                t["win"], t["t_start"] = [], now

        img.draw_rectangle(r, color=(255, 128, 0), thickness=2)
        img.draw_string((r[0], max(0, r[1] - 18)), t["label"], color=(255, 128, 0), scale=2)

    # drop tracks whose face is gone, so a new person never gets an old label
    tracks = [t for t in tracks if time.ticks_diff(now, t["seen"]) < LOST_MS]
    img.draw_string((10, img.height() - 20), "%.1f fps" % clock.fps(), color=(255, 255, 255))
