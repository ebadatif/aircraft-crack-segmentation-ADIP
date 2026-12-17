import glob, os, shutil
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # shared metrics.py lives in classical/
import metrics
from aircraft_evaluation import load_pair, METHODS, IMG_DIR, TOLERANCE

out = "zero_review"
os.makedirs(out, exist_ok=True)
paths = sorted(glob.glob(IMG_DIR + "/*"))
n = 0
for ip in paths:
    gray, gt = load_pair(ip)
    if gt is None:
        continue
    d = metrics.evaluate(METHODS["union"](gray), gt, TOLERANCE)["dice_strict"]
    if d < 0.05:
        shutil.copy(ip, out + "/" + os.path.basename(ip))
        n += 1
        print(os.path.basename(ip), round(d, 3))
print("copied", n, "images to", out)