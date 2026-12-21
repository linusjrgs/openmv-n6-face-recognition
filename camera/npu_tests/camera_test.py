import ml, os
from ulab import numpy as np

RES = "/flash/npu_results.txt"
SKIP = ("blazeface",)


def done():
    try:
        with open(RES) as f:
            return [l.split()[1] for l in f if l.strip()]
    except OSError:
        return []


def log(s):
    print(s)
    with open(RES, "a") as f:
        f.write(s + "\n")
    os.sync()


seen = done()
x = np.zeros((1, 112, 112, 3), dtype=np.int8)
for name in sorted(os.listdir("/rom")):
    if name in seen or any(s in name for s in SKIP):
        continue
    log("START " + name)                     # steht START ohne OK da, ist hier abgestuerzt
    m = ml.Model("/rom/" + name)
    m.predict([x])
    log("OK " + name)
    del m
print("fertig. Ergebnis in", RES)
with open(RES) as f:
    print(f.read())
