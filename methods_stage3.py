"""Current pipeline (methods_all) + Stage 3. Use:  python -W ignore box_eval.py --module methods_stage3 ...
   frangi / canny / union          unchanged base pipelines
   <base>+s3                       + fastener AND seam suppression (the full Stage 3)
   union+fast / union+seam         ablation: fasteners only / seams only
"""
import numpy as np
import methods_all as _m
import stage3 as _s3

CACHE_FILES = [_m.__file__, _s3.__file__]       # box_eval hashes these too, so editing them invalidates the prediction cache


def _wrap(fn, **kw):
    return lambda g: (_s3.stage3(fn(g) > 0, g, **kw).astype(np.uint8) * 255)


def _wrapx(fn, **kw):      # v2: double seam pass + straight-band rule + group filter
    return lambda g: (_s3.stage3x(fn(g) > 0, g, **kw).astype(np.uint8) * 255)


_U = lambda g: _m.segment_ensemble(g, "union")
METHODS = {
    "frangi": _m.segment, "canny": _m.segment_canny, "union": _U,
    "frangi+s3": _wrap(_m.segment), "canny+s3": _wrap(_m.segment_canny), "union+s3": _wrap(_U),
    "union+fast": _wrap(_U, seams=False), "union+seam": _wrap(_U, fasteners=False),
    # ---- v2 (names start with the base method so box_eval's ABLATION table pairs them) ----
    "frangi+s3x": _wrapx(_m.segment), "canny+s3x": _wrapx(_m.segment_canny), "union+s3x": _wrapx(_U),
    "union+band": _wrapx(_U, filt=False),          # v2 without the group filter
    "union+gfilt": _wrapx(_U, bands=False, seams=False, fasteners=False),   # group filter alone
}
DEFAULT_METHODS = ["frangi", "canny", "union", "frangi+s3", "canny+s3", "union+s3", "union+fast", "union+seam",
                   "frangi+s3x", "canny+s3x", "union+s3x", "union+band", "union+gfilt"]
