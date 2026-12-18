"""Static map layers: island shapes, date line, ice bridge. Nothing travels; layers only fade in."""
import json, math, os, re
import numpy as np, cv2
from .engine import Renderer, C, smooth, ym, ROOT
from . import engine, timing

def _anchored_align(sentences, audio):
    """Word start times measured from the voiceover with a speech model (words.json)."""
    st = json.load(open(os.path.join(ROOT, "words.json"))); dur = timing.duration(audio)
    words, sents, n = [], [], 0
    for si, s in enumerate(sentences):
        first = n
        for w in s.split():
            end = st[n + 1] if n + 1 < len(st) else min(dur, st[n] + 0.6)
            words.append(dict(text=w, key=timing._key(w), s=st[n], e=end, sent=si)); n += 1
        sents.append(dict(s=words[first]["s"], e=words[-1]["e"], first=first, last=n - 1))
    assert n == len(st), "SCRIPT changed: words.json no longer matches"
    return words, sents, dur, True

engine.timing.align = _anchored_align

class MapRenderer(Renderer):
    def __init__(self, proj):
        super().__init__(proj)
        self.isles = [np.array(r, float) for r in json.load(open(os.path.join(ROOT, "diomede.json")))]
        self.isles.sort(key=lambda r: r[:, 0].mean())          # 0 = Big (west), 1 = Little (east)
        self.layers = [self._resolve(e) for e in getattr(proj, "LAYERS", [])]
        rng = np.random.default_rng(3)
        self.noise = cv2.GaussianBlur(rng.normal(0, 1, (1024, 1024)).astype(np.float32), (0, 0), 2)
        self.noise /= self.noise.std()
        self._t = 0.0

    def cam(self, t):
        cx, cy, s, th, ph = super().cam(t)
        for a, b in zip(self.ck, self.ck[1:]):
            if a[0] <= t <= b[0] and abs(math.log(b[3] / a[3])) > 1.5:     # big zoom: keep the target framed
                w = min(max((1 / s - 1 / a[3]) / (1 / b[3] - 1 / a[3]), 0), 1)
                return a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w, s, th, ph
        return cx, cy, s, th, ph

    def render(self, t):
        self._t = t
        return super().render(t)

    def _poly(self, pts, cam):
        g = np.stack([pts[:, 0], ym(pts[:, 1])], 1)
        return self.fwd(g, cam)

    def base(self, cam):
        img = super().base(cam); s = cam[2] / self.k; t = self._t
        near = smooth((math.log(s) - math.log(120)) / math.log(6))
        if near > 0:                                           # textured sea for close views
            gx, gy, _, _ = self.inv_maps(cam)
            def tile(f):
                return cv2.remap(self.noise, ((gx + 169) * f).astype(np.float32), ((gy - 90) * f).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            n = tile(2500) * 0.6 + tile(9000) * 0.4
            sea = np.array(C(16, 52, 78), np.float32) + n[..., None] * np.array([7, 6, 4], np.float32)
            img = (img * (1 - near) + np.clip(sea, 0, 255) * near).astype(np.uint8)
        if s > 120:
            for i, ring in enumerate(self.isles):
                p = self._poly(ring, cam); q = np.round(p * 16).astype(np.int32)
                if p[:, 0].max() < -400 or p[:, 0].min() > self.W + 400: continue
                cv2.fillPoly(img, [q + np.array([0, int(s * 0.004 * self.k) * 16], np.int32)], C(6, 20, 32), cv2.LINE_AA, 4)
                m = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(m, [q], 255, cv2.LINE_AA, 4)
                gx, gy, _, _ = self.inv_maps(cam)
                n = cv2.remap(self.noise, ((gx + 169) * 6000).astype(np.float32), ((gy - 90) * 6000).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
                rock = np.clip(np.array(C(132, 122, 100), np.float32) + n[..., None] * 16, 0, 255)
                a = (m / 255.0)[..., None]; img = (img * (1 - a) + rock * a).astype(np.uint8)
                cv2.polylines(img, [q], True, C(232, 236, 238), max(2, int(3 * self.k)), cv2.LINE_AA, 4)
        for e in self.layers:
            if not (e["t0"] <= t < e["t1"]): continue
            a = smooth((t - e["t0"]) / 0.4) * e.get("alpha", 1.0); ov = img.copy()
            if e["type"] == "tint":
                cv2.fillPoly(ov, [np.round(self._poly(self.isles[e["isle"]], cam)).astype(np.int32)], C(*e["color"]), cv2.LINE_AA)
            elif e["type"] == "dateline":                      # static dashed line, fully drawn at once
                lat = np.linspace(58, 74, 6000); lon = np.full_like(lat, -168.975)
                p = self._poly(np.stack([lon, lat], 1), cam)
                vis = p[(p[:, 1] > -60) & (p[:, 1] < self.H + 60)]
                if len(vis) > 1:
                    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(vis, axis=0).T))])
                    y = np.arange(0, d[-1], 46 * self.k)
                    for y0 in y:
                        u = np.linspace(y0, min(y0 + 26 * self.k, d[-1]), 4)
                        seg = np.stack([np.interp(u, d, vis[:, 0]), np.interp(u, d, vis[:, 1])], 1).astype(np.int32)
                        cv2.polylines(ov, [seg], False, C(*e.get("color", (255, 255, 255))), int(e.get("width", 7) * self.k), cv2.LINE_AA)
            elif e["type"] == "ice":
                q = np.array([[-169.02, 65.778], [-168.945, 65.766], [-168.94, 65.748], [-169.015, 65.762]])
                cv2.fillPoly(ov, [np.round(self._poly(q, cam)).astype(np.int32)], C(214, 236, 248), cv2.LINE_AA)
            cv2.addWeighted(ov, a, img, 1 - a, 0, img)
        return img
