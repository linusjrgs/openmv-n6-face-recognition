"""Face recognition on the PC webcam with the same INT8 model that runs on the camera.

I used this to test the model and the threshold before going to the OpenMV N6.
Faces are found with OpenCV's Haar cascade instead of BlazeFace.

    python face_recognition.py Anna

Keys: e = enroll the face under the given name, c = clear the gallery,
p = print the scores, + / - = change the threshold, q = quit.
The gallery is saved next to this script and stays on your PC.
"""
import os, sys, time
import cv2, numpy as np, onnxruntime as ort

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # paths below are relative to this script

ONNX = "../models/facenet_slim_gap_beta0_int8.onnx"    # same INT8 model as on the camera
GALLERY = "gallery_slim_gap_beta0.npz"                 # embeddings from another model would not fit
NAME = sys.argv[1] if len(sys.argv) > 1 else "person"  # name used when you press 'e'
THR = 0.53                                             # best threshold from the notebook, change with +/-
DELTA = 0.05                                           # best match must beat the second best by this much
MARGIN = 0.1                                           # extra border around the face box

sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def crop(img, box, margin):
    x, y, w, h = box
    m = int(margin * max(w, h))
    x0, y0 = max(x - m, 0), max(y - m, 0)
    x1, y1 = min(x + w + m, img.shape[1]), min(y + h + m, img.shape[0])
    return img[y0:y1, x0:x1]


def embed(face_bgr):                                   # same as in training: RGB, 112x112, [-1, 1]
    x = cv2.cvtColor(cv2.resize(face_bgr, (112, 112)), cv2.COLOR_BGR2RGB).astype(np.float32)
    x = ((x - 127.5) / 127.5)[None]                    # NHWC (1, 112, 112, 3), the model expects channels last
    e = sess.run(None, {inp: x})[0][0]
    return e / np.linalg.norm(e)


gallery = {}
if os.path.exists(GALLERY):
    d = np.load(GALLERY)
    gallery = {k: d[k] for k in d.files}

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)               # CAP_DSHOW opens the webcam faster on Windows
buf, enroll_left, frame_i, last, ms = [], 0, 0, [], 0.0
while True:
    ok, img = cap.read()
    if not ok:
        break
    frame_i += 1
    boxes = det.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(100, 100))
    if len(boxes):
        b = max(boxes, key=lambda b: b[2] * b[3])        # largest face only
        t0 = time.perf_counter()
        e = embed(crop(img, b, MARGIN))
        ms = (time.perf_counter() - t0) * 1000
        x, y, w, h = b
        if enroll_left > 0 and frame_i % 4 == 0:         # every 4th frame, so the pictures differ a bit
            buf.append(e); enroll_left -= 1
            if enroll_left == 0:
                m = np.mean(buf, 0); gallery[NAME] = m / np.linalg.norm(m)
                np.savez(GALLERY, **gallery); buf = []
                print("saved:", NAME)
        scores = sorted(((float(v @ e), n) for n, v in gallery.items()), reverse=True)
        last = scores
        if scores:
            s1, n1 = scores[0]
            s2 = scores[1][0] if len(scores) > 1 else -1.0
            known = s1 > THR and (s1 - s2) > DELTA and not n1.startswith("_")   # names starting with _ are never shown
            label = f"{n1} {s1:.2f}" if known else f"unknown ({n1} {s1:.2f})"
        else:
            label = "empty gallery: press e"
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 165, 255), 2)
        cv2.putText(img, label, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    status = f"THR {THR:.2f} | {ms:.1f} ms | e=enroll ({NAME}) c=clear p=scores +/-=threshold q=quit"
    if enroll_left > 0:
        status = f"enrolling... {enroll_left} left"
    cv2.putText(img, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.imshow("face_recognition", img)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"): break
    elif k == ord("e"): enroll_left, buf = 8, []
    elif k == ord("c"): gallery.clear(); print("gallery cleared")
    elif k == ord("p"): print([(n, round(s, 2)) for s, n in last])
    elif k in (ord("+"), ord("=")): THR = min(THR + 0.05, 1.0)
    elif k == ord("-"): THR = max(THR - 0.05, -1.0)
cap.release(); cv2.destroyAllWindows()