"""Live face recognition on the OpenMV N6.

BlazeFace finds the face, my own network (INT8, on the NPU) turns it into a
128-value embedding, and the camera compares it with a small gallery.

First run: the person in front of the camera is enrolled under NAME
(mean of N_ENROLL frames, move your head a bit). After that the camera
averages the embeddings over WINDOW_MS and shows the closest name, or "unknown".
To add another person, change NAME and run the script again.

Before running: put the INT8 model into the ROMFS with the OpenMV IDE and
check its name with os.listdir("/rom").
"""
import csi, ml, time, math, image, os, json
from ml.postprocessing.mediapipe import BlazeFace

MODEL = "/rom/facenet_slim_gap_beta0_npu.onnx"
GALLERY = "/flash/gallery_beta0.json"     # stays on the camera
NAME = "person"                           # name for the next enrollment
N_ENROLL = 200                            # frames averaged for one gallery entry
THR = 0.75                                # threshold, found in live tests on the camera
MARGIN = 0.1                              # extra border around the face box
WINDOW_MS = 1000                          # embeddings are averaged over this time

csi0 = csi.CSI()
csi0.reset()
csi0.pixformat(csi.RGB565)
csi0.framesize(csi.VGA)
csi0.window((400, 400))

det = ml.Model("/rom/blazeface_front_128.tflite", postprocess=BlazeFace(threshold=0.5))
emb = ml.Model(MODEL)
print("models loaded:", emb)


def crop_face(img, r, margin=MARGIN, size=112):
    """Square crop around the face box, scaled to 112x112 like in training."""
    x, y, w, h = r
    s = int(max(w, h) * (1 + 2 * margin))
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


gallery = {}
try:
    with open(GALLERY) as f:
        gallery = json.load(f)
    print("gallery loaded:", ", ".join(gallery))
except OSError:
    print("no gallery yet, enrolling", NAME, "- look into the camera")

buf = []                                  # embeddings for the enrollment
win = []                                  # embeddings in the current window
t_start = time.ticks_ms()
label = "..."                             # last decision, shown until the next one
clock = time.clock()

while True:
    clock.tick()
    img = csi0.snapshot()
    dets = det.predict([img])
    if not dets:                          # face gone: start a new window, so a new
        win = []                          # person never gets the old label
        t_start = time.ticks_ms()
        continue

    r = tuple(dets[0][0])                 # first face only
    v = embed(crop_face(img, r))

    if NAME not in gallery:               # enrollment
        buf.append(v)
        label = "enrolling %d/%d" % (len(buf), N_ENROLL)
        if len(buf) == N_ENROLL:
            gallery[NAME] = normalize(mean(buf))
            with open(GALLERY, "w") as f:
                json.dump(gallery, f)
            os.sync()                     # make sure the file is really written
            print("saved:", NAME)
            buf = []
            t_start = time.ticks_ms()
    else:                                 # recognition, one decision per window
        win.append(v)
        if time.ticks_diff(time.ticks_ms(), t_start) >= WINDOW_MS:
            m = normalize(mean(win))
            s, who = max((dot(m, g), k) for k, g in gallery.items())
            label = "%s %.2f" % (who, s) if s > THR else "unknown %.2f" % s
            print(label, "| %d frames averaged | %.1f fps" % (len(win), clock.fps()))
            win = []
            t_start = time.ticks_ms()

    img.draw_rectangle(r, color=(255, 128, 0), thickness=2)
    img.draw_string((r[0], max(0, r[1] - 18)), label, color=(255, 128, 0), scale=2)
