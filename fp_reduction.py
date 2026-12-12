import glob, os
import numpy as np, cv2
from aircraft_evaluation import load_pair, METHODS, IMG_DIR, TOLERANCE

k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOLERANCE + 1, 2 * TOLERANCE + 1))
fpu = 0
fps = 0
per = []
for ip in sorted(glob.glob(IMG_DIR + "/*")):
    gray, gt = load_pair(ip)
    if gt is None:
        continue
    gd = cv2.dilate((gt > 127).astype(np.uint8), k) > 0
    u = METHODS["union"](gray) > 0
    s = METHODS["union+s3"](gray) > 0
    a = int((u & ~gd).sum())
    b = int((s & ~gd).sum())
    fpu += a
    fps += b
    if a > 0:
        per.append((a - b) / a)
    print(os.path.basename(ip), a, b)

print("\ntotal FP pixels union    :", fpu)
print("total FP pixels union+s3 :", fps)
print("global FP reduction %    :", round(100 * (fpu - fps) / fpu, 1))
print("mean per-image FP red %  :", round(100 * np.mean(per), 1))