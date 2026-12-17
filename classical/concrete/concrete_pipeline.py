import glob, os
import cv2, numpy as np
import matplotlib.pyplot as plt
from skimage.filters import frangi, threshold_otsu, apply_hysteresis_threshold
from skimage.morphology import remove_small_objects, closing, disk, dilation
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # shared metrics.py lives in classical/
import metrics                       # use the tolerant metrics.py

img_dir = "/home/ebad-atif/Ebad/Sem5/ADIP/project/concrete-dataset/train_img"
lab_dir = "/home/ebad-atif/Ebad/Sem5/ADIP/project/concrete-dataset/train_lab"


def anisotropic_diffusion(img, niter=15, kappa=30, gamma=0.15):
    out = img.astype(np.float32)
    for _ in range(niter):
        dN = np.roll(out, -1, 0) - out; dS = np.roll(out, 1, 0) - out
        dE = np.roll(out, -1, 1) - out; dW = np.roll(out, 1, 1) - out
        cN = 1/(1+(dN/kappa)**2); cS = 1/(1+(dS/kappa)**2)
        cE = 1/(1+(dE/kappa)**2); cW = 1/(1+(dW/kappa)**2)
        out += gamma*(cN*dN + cS*dS + cE*dE + cW*dW)
    return np.clip(out, 0, 255).astype(np.uint8)


# --- load one image + its mask ---
img_path = sorted(glob.glob(img_dir + "/*"))[0]
stem = os.path.splitext(os.path.basename(img_path))[0]
gt   = cv2.imread(glob.glob(f"{lab_dir}/{stem}.*")[0], cv2.IMREAD_GRAYSCALE)
gray = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2GRAY)

stages = [("1. original", gray)]

# ===== THE ITERATIONS WE TRIED =====

# -- preprocessing iterations --
den_bil = cv2.bilateralFilter(gray, 7, 50, 7)
clahe_on = cv2.createCLAHE(2.0, (8, 8)).apply(den_bil)
stages.append(("2. CLAHE on  (rejected:\namplifies texture)", clahe_on))
stages.append(("3. CLAHE off / bilateral", den_bil))

den = anisotropic_diffusion(gray)
stages.append(("4. anisotropic diffusion\n(chosen)", den))

# -- Frangi path (ridge method) --
ridges = frangi(den / 255.0, sigmas=range(1, 4), black_ridges=True)
stages.append(("5. Frangi heatmap", ridges))

t = threshold_otsu(ridges)
fmask = apply_hysteresis_threshold(ridges, 0.3 * t, 0.7 * t)
fmask = remove_small_objects(closing(fmask, disk(2)), 50)
fmask = dilation(fmask, disk(1))
stages.append(("6. Frangi mask", fmask.astype(np.uint8) * 255))

# -- Canny path (gradient method) --
edges = cv2.Canny(den, 50, 150)
stages.append(("7. Canny edges", edges))

adap = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                             cv2.THRESH_BINARY_INV, 15, 8)
stages.append(("8. adaptive threshold", adap))

cmask = (adap > 0) & dilation(edges > 0, disk(3))
cmask = remove_small_objects(closing(cmask, disk(2)), 200)
cmask = dilation(cmask, disk(1))
stages.append(("9. Canny mask", cmask.astype(np.uint8) * 255))

# -- union ensemble = final --
pred = (fmask | cmask)
pred_u8 = pred.astype(np.uint8) * 255
stages.append(("10. UNION ensemble\n(FINAL)", pred_u8))

# --- scores (strict + tolerant) ---
print("STRICT  :", {k: round(v, 3) for k, v in metrics.evaluate(pred_u8, gt, tolerance=0).items()})
print("TOLERANT:", {k: round(v, 3) for k, v in metrics.evaluate(pred_u8, gt, tolerance=2).items()})

# --- show every iteration (same append pattern) ---
fig, ax = plt.subplots(1, len(stages), figsize=(3.6 * len(stages), 4))
for a, (title, im) in zip(np.atleast_1d(ax), stages):
    a.imshow(im, cmap="gray", vmin=0, vmax=np.percentile(im, 99) or 1)
    a.set_title(title, fontsize=9); a.axis("off")
plt.tight_layout()
plt.show()