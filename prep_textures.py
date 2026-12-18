"""Builds the satellite-style Earth texture (NASA Blue Marble + shaded-relief detail) as mip levels.
Source: PyPI package `basemap-data` (bmng.jpg 5400x2700, shadedrelief.jpg 10800x5400).
Processed in strips so it fits in 4 GB RAM. Output: tex/L0.npy (30 px/deg) ... L5.npy"""
import os, numpy as np, cv2, glob, sys
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
# Find the basemap_data folder WITHOUT scanning the whole disk (a recursive glob over /usr and /home
# never finishes on a GitHub runner).
import importlib.util, site
cands = []
try:
    spec = importlib.util.find_spec("mpl_toolkits.basemap_data")
    if spec and spec.submodule_search_locations:
        cands += list(spec.submodule_search_locations)
except Exception:
    pass
dirs = list(site.getsitepackages()) + [site.getusersitepackages()]
cands += [p + "/mpl_toolkits/basemap_data" for p in dirs if os.path.isdir(p + "/mpl_toolkits/basemap_data")]
cands = [c for c in cands if os.path.exists(c + "/bmng.jpg")]
if not cands:
    sys.exit("basemap_data not found - check that `pip install basemap-data` worked")
print("basemap_data at", cands[0])
d = cands[0] + "/"
bm = np.array(Image.open(d + "bmng.jpg").convert("RGB"))
sr = np.array(Image.open(d + "shadedrelief.jpg").convert("RGB"))
H, W = sr.shape[:2]
L0 = np.zeros((H, W, 3), np.uint8)
band, pad = 450, 24
for y0 in range(0, H, band):
    a, b = max(0, y0 - pad), min(H, y0 + band + pad)
    by0, by1 = a // 2, (b + 1) // 2
    seg = cv2.resize(bm[by0:by1], (W, (by1 - by0) * 2), interpolation=cv2.INTER_CUBIC)[(a - by0 * 2):(a - by0 * 2) + (b - a)].astype(np.float32)
    L = cv2.cvtColor(sr[a:b], cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = L - cv2.GaussianBlur(L, (0, 0), 5)
    out = seg * (1 + np.clip(hp * 0.035, -0.45, 0.45))[..., None]
    out = np.clip(out + 0.6 * (out - cv2.GaussianBlur(out, (0, 0), 2.0)), 0, 255)
    out = np.clip((out / 255.0) ** 0.93 * 255 * 1.04, 0, 255).astype(np.uint8)
    L0[y0:min(H, y0 + band)] = out[(y0 - a):(y0 - a) + min(band, H - y0)]
os.makedirs(HERE + "/tex", exist_ok=True)
np.save(HERE + "/tex/L0.npy", L0)
cur = L0
for k in range(1, 6):
    cur = cv2.resize(cur, (cur.shape[1] // 2, cur.shape[0] // 2), interpolation=cv2.INTER_AREA)
    np.save(HERE + f"/tex/L{k}.npy", cur)
print("textures ok", L0.shape)
