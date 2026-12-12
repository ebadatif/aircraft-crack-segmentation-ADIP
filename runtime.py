import glob, time
import numpy as np
from aircraft_evaluation import load_pair, METHODS, IMG_DIR

names = ["frangi", "canny", "union", "blackhat", "union+s3", "union+s3x"]
imgs = sorted(glob.glob(IMG_DIR + "/*"))
print("method        mean ms   median ms")
for n in names:
    ts = []
    for ip in imgs:
        gray, gt = load_pair(ip)
        if gt is None:
            continue
        t = time.perf_counter()
        METHODS[n](gray)
        ts.append((time.perf_counter() - t) * 1000)
    print(f"{n:13} {np.mean(ts):8.1f} {np.median(ts):10.1f}")