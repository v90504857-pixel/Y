"""mapshort engine: satellite-style map explainer renderer (tilting/rotating camera, route line,
badges, hex icons, tags, bubbles, arrows, counters, captions, motion blur).
All project-specific content lives in a project file (see project_template.py). Nothing here is topic-specific."""
import math, os, re, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from . import timing

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEXDIR = os.environ.get("MAPSHORT_TEX", os.path.join(ROOT, "tex"))
FONTP = os.environ.get("MAPSHORT_FONT", os.path.join(ROOT, "fonts", "Montserrat.ttf"))

def C(r, g, b): return (b, g, r)          # RGB -> OpenCV BGR
def smooth(u):
    u = min(max(u, 0.0), 1.0); return u * u * (3 - 2 * u)
def ym(lat):                                # latitude -> Mercator y (degrees)
    lat = np.clip(lat, -85, 85); return np.degrees(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))
def yinv(y): return np.degrees(2 * np.arctan(np.exp(np.radians(y))) - np.pi / 2)
def near_lon(lon, ref):                     # shift lon by 360*n so it is closest to ref (continuous longitudes)
    return lon + 360.0 * round((ref - lon) / 360.0)

class Renderer:
    def __init__(self, proj):
        g = lambda n, d: getattr(proj, n, d)
        self.p = proj
        self.W, self.H, self.FPS = g("W", 720), g("H", 1280), g("FPS", 30)
        self.k = self.W / 720.0
        self.F = self.D = 1400.0 * self.k
        self.audio = proj.AUDIO
        self.words, self.sents, self.dur, self.per_sentence = timing.align(proj.SCRIPT, self.audio)
        self.nframes = int(math.ceil(self.dur * self.FPS))
        self.tex = [cv2.cvtColor(np.load(f"{TEXDIR}/L{i}.npy"), cv2.COLOR_RGB2BGR) for i in range(6)]
        self.XS = np.tile(np.arange(self.W, dtype=np.float32) - self.W / 2, (self.H, 1))
        self.YS = np.tile((self.H / 2 - np.arange(self.H, dtype=np.float32))[:, None], (1, self.W))
        self.hl = set(x.lower() for x in g("HIGHLIGHT", []))
        self._fc = {}
        self._build_route(g("WAYPOINTS", []))
        self.prog = [(self.tt(t), f) for t, f in g("ROUTE_PROGRESS", [])]
        self._build_camera(g("CAMERA", []))
        self.events = [self._resolve(e) for e in g("EVENTS", [])]
        self.blur = [(self.tt(a), self.tt(b), n, sh) for a, b, n, sh in g("MOTION_BLUR", [])]
        self.cap_y = g("CAPTION_Y", 0.83)           # fraction of height
        self.cap_size = g("CAPTION_SIZE", 42)
        self.cap_on = g("CAPTIONS", True)
        self._chunks = self._caption_chunks()
        self.imgs = {}

    # ------------------------------------------------------------ timing helpers
    def tt(self, spec):
        """Resolve a time: number | 'w:word[:n]' | 's:N' | 'se:N' with optional +/-offset, e.g. 'w:rule+0.3'."""
        if isinstance(spec, (int, float)): return float(spec)
        m = re.match(r"^(.*?)([+-]\d+(\.\d+)?)?$", spec.strip()); base, off = m.group(1), float(m.group(2) or 0)
        parts = base.split(":")
        if parts[0] == "w":
            key = parts[1].lower(); n = int(parts[2]) if len(parts) > 2 else 0
            hits = [w for w in self.words if w["key"] == key]
            if len(hits) <= n: raise ValueError(f"word '{key}' (#{n}) not found in SCRIPT")
            return hits[n]["s"] + off
        if parts[0] == "s": return self.sents[int(parts[1])]["s"] + off
        if parts[0] == "se": return self.sents[int(parts[1])]["e"] + off
        raise ValueError(f"bad time spec {spec}")

    def _resolve(self, e):
        e = dict(e)
        for k in ("t0", "t1"):
            if k in e: e[k] = self.tt(e[k])
        return e

    # ------------------------------------------------------------ route
    def _build_route(self, wps):
        self.route = None
        if len(wps) < 2: return
        lon = np.degrees(np.unwrap(np.radians([w[0] for w in wps])))   # continuous longitudes
        P = np.stack([lon, [w[1] for w in wps]], 1)
        out, n = [], len(P)
        for i in range(n - 1):
            p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, n - 1)]
            for t in np.linspace(0, 1, 24, endpoint=False):
                out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
        out.append(P[-1]); R = np.array(out)
        G = np.stack([R[:, 0], ym(R[:, 1])], 1)
        cum = np.concatenate([[0], np.cumsum(np.hypot(np.diff(G[:, 0]), np.diff(G[:, 1])))])
        self.route, self.rcum, self.rlon0 = G, cum / cum[-1], P[0][0]

    def route_upto(self, f):
        f = min(max(f, 0), 1); i = int(np.searchsorted(self.rcum, f))
        if i <= 0: return self.route[:1]
        a, b = self.rcum[i - 1], self.rcum[i]; u = 0 if b == a else (f - a) / (b - a)
        return np.vstack([self.route[:i], self.route[i - 1] + (self.route[i] - self.route[i - 1]) * u])

    def progress(self, t):
        if not self.prog: return 0.0
        if t <= self.prog[0][0]: return self.prog[0][1]
        for (a, fa), (b, fb) in zip(self.prog, self.prog[1:]):
            if a <= t <= b: return fa + (fb - fa) * smooth((t - a) / max(b - a, 1e-6))
        return self.prog[-1][1]

    # ------------------------------------------------------------ camera
    def _build_camera(self, keys):
        ks, ref = [], (self.rlon0 if self.route is not None else None)
        for key in keys:
            t, lon, lat, s, br, pi = key[:6]; ease = key[6] if len(key) > 6 else "smooth"
            ref = lon if ref is None else ref
            lon = near_lon(lon, ref); ref = lon
            ks.append((self.tt(t), lon, float(ym(lat)), s * self.k, math.radians(br), math.radians(pi), ease))
        self.ck = ks

    def cam(self, t):
        ks = self.ck
        if t <= ks[0][0]: k = ks[0]; return k[1:6]
        for a, b in zip(ks, ks[1:]):
            if a[0] <= t <= b[0]:
                u = min(max((t - a[0]) / (b[0] - a[0]), 0), 1)
                u = 1 - (1 - u) ** 3 if a[6] == "out" else (u ** 3 if a[6] == "in" else smooth(u))
                L = lambda x, y: x + (y - x) * u
                return (L(a[1], b[1]), L(a[2], b[2]), math.exp(math.log(a[3]) + (math.log(b[3]) - math.log(a[3])) * u), L(a[4], b[4]), L(a[5], b[5]))
        return ks[-1][1:6]

    def fwd(self, g, cam):
        cx, cy, s, th, ph = cam; g = np.asarray(g, dtype=np.float64)
        u0, v0 = (g[..., 0] - cx) * s, (g[..., 1] - cy) * s
        u = u0 * math.cos(th) + v0 * math.sin(th); v = -u0 * math.sin(th) + v0 * math.cos(th)
        Z = self.D + v * math.sin(ph)
        return np.stack([self.W / 2 + self.F * u / Z, self.H / 2 - self.F * v * math.cos(ph) / Z], -1)

    def scr(self, lon, lat, cam, t):
        lon = near_lon(lon, cam[0]); return self.fwd(np.array([lon, float(ym(lat))]), cam)

    def inv_maps(self, cam):
        cx, cy, s, th, ph = cam; sp, cp = math.sin(ph), math.cos(ph)
        den = self.F * cp - self.YS * sp; valid = den > 1e-3; den = np.where(valid, den, 1e-3)
        v = self.YS * self.D / den; Z = self.D + v * sp; u = self.XS * Z / self.F
        u0 = u * math.cos(th) - v * math.sin(th); v0 = u * math.sin(th) + v * math.cos(th)
        return (cx + u0 / s).astype(np.float32), (cy + v0 / s).astype(np.float32), Z.astype(np.float32), valid

    def sample(self, gx, gy, s):
        lat = np.clip(yinv(gy.astype(np.float64)), -89.9, 89.9).astype(np.float32)
        col = ((gx + 180.0) / 360.0 * 10800.0) % 10800.0; row = (90.0 - lat) / 180.0 * 5400.0
        kf = float(np.clip(math.log2(30.0 / (s / self.k * 0.8)), 0, 5)); k0 = int(math.floor(kf)); w = kf - k0
        lev = lambda k: cv2.remap(self.tex[k], (col / 2 ** k).astype(np.float32), (row / 2 ** k).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        a = lev(k0)
        if w > 0.02 and k0 < 5: a = cv2.addWeighted(a, 1 - w, lev(k0 + 1), w, 0)
        return a

    def base(self, cam):
        gx, gy, Z, valid = self.inv_maps(cam)
        img = self.sample(gx, gy, cam[2])
        haze = np.clip((Z - self.D) / (self.D * 1.6), 0, 0.30)[..., None]
        img = (img.astype(np.float32) * (1 - haze) + np.array(C(70, 110, 140), np.float32) * haze).astype(np.uint8)
        # poles fade into a dark ocean tone. NEVER draw a flat coloured canvas/grid around the map.
        y82, y88 = float(ym(82.0)), float(ym(88.0))
        pf = np.maximum(np.clip((gy - y82) / (y88 - y82), 0, 1), np.clip((-y82 - gy) / (y88 - y82), 0, 1))
        pf = (pf * pf * (3 - 2 * pf))[..., None]; dark = np.array(C(7, 20, 38), np.float32)
        img = (img.astype(np.float32) * (1 - pf) + dark * pf).astype(np.uint8)
        return np.where(valid[..., None], img, dark.astype(np.uint8))

    # ------------------------------------------------------------ fonts / text
    def font(self, size, weight="Bold"):
        key = (int(size * self.k), weight)
        if key not in self._fc:
            try:
                f = ImageFont.truetype(FONTP, key[0]); f.set_variation_by_name(weight)
            except Exception:
                f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", key[0])
            self._fc[key] = f
        return self._fc[key]

    @staticmethod
    def tw(d, s, f): return d.textlength(s, font=f)

    def stroke(self, d, xy, s, f, fill, sw=5, sc=(6, 12, 24)):
        d.text(xy, s, font=f, fill=fill, stroke_width=max(1, int(sw * self.k)), stroke_fill=sc)

    # ------------------------------------------------------------ vector bits (cv2)
    def head(self, img, x, y, r):
        cv2.circle(img, (int(x), int(y + .05 * r)), int(.58 * r), C(238, 196, 156), -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(x), int(y - .02 * r)), (int(.6 * r), int(.55 * r)), 0, 180, 360, C(170, 40, 40), -1, cv2.LINE_AA)
        cv2.rectangle(img, (int(x + .1 * r), int(y - .12 * r)), (int(x + .78 * r), int(y - .02 * r)), C(170, 40, 40), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x + .25 * r), int(y + .1 * r)), max(2, int(.07 * r)), C(20, 20, 24), -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(x + .2 * r), int(y + .3 * r)), (int(.16 * r), int(.1 * r)), 0, 10, 170, C(120, 50, 40), max(1, int(.04 * r)), cv2.LINE_AA)

    def badge(self, img, x, y, r, shape="hex", alpha=1.0, rot=0.0, image=None):
        ov = img.copy()
        cv2.ellipse(ov, (int(x), int(y + r + 4)), (int(r * .8), int(r * .22)), 0, 0, 360, C(8, 14, 20), -1, cv2.LINE_AA)
        if shape == "hex":
            a = np.radians(np.arange(6) * 60 + 30 + rot); pts = np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1).astype(np.int32)
            cv2.fillPoly(ov, [pts], C(26, 38, 70), cv2.LINE_AA); cv2.polylines(ov, [pts], True, C(255, 255, 255), max(4, int(r * .05)), cv2.LINE_AA); mr = r * .8
        else:
            cv2.circle(ov, (int(x), int(y)), int(r), C(26, 38, 70), -1, cv2.LINE_AA); cv2.circle(ov, (int(x), int(y)), int(r), C(255, 255, 255), max(4, int(r * .05)), cv2.LINE_AA); mr = r * .9
        if image is not None:       # user-supplied picture (rights-cleared), circle-cropped
            d = max(4, int(mr * 1.5)); im = cv2.resize(image, (d, d)); yy, xx = np.ogrid[:d, :d]; m = ((yy - d / 2) ** 2 + (xx - d / 2) ** 2) <= (d / 2) ** 2
            x0, y0 = int(x - d / 2), int(y - d / 2)
            if x0 >= 0 and y0 >= 0 and x0 + d <= self.W and y0 + d <= self.H:
                roi = ov[y0:y0 + d, x0:x0 + d]; roi[m] = im[m]
        else:
            self.head(ov, x, y + .08 * r, mr)
        cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)

    def icon(self, img, kind, cx, cy, k, col):
        S = lambda a: (np.array(a, dtype=np.float64) * k + [cx, cy]).astype(np.int32)
        if kind == "car":
            cv2.fillPoly(img, [S([[-52, 12], [-52, -6], [-34, -10], [-20, -34], [22, -34], [38, -10], [54, -4], [54, 12]])], col, cv2.LINE_AA)
            for dx in (-30, 30):
                cv2.circle(img, (int(cx + dx * k), int(cy + 14 * k)), max(3, int(11 * k)), C(150, 24, 30), -1, cv2.LINE_AA)
                cv2.circle(img, (int(cx + dx * k), int(cy + 14 * k)), max(3, int(11 * k)), col, max(1, int(3 * k)), cv2.LINE_AA)
        elif kind == "plane":
            wing = np.array([[-6, -6], [-26, -54], [-10, -54], [22, -6]]); tail = np.array([[-46, -6], [-62, -28], [-50, -28], [-30, -6]])
            for q in ([[-60, 0], [-40, -8], [40, -8], [62, 0], [40, 8], [-40, 8]], wing, wing * [1, -1], tail, tail * [1, -1]): cv2.fillPoly(img, [S(q)], col, cv2.LINE_AA)
        elif kind == "ship":
            for q in ([[-58, 4], [58, 4], [40, 30], [-40, 30]], [[-30, 4], [-30, -16], [26, -16], [26, 4]], [[-8, -16], [-8, -34], [14, -34], [14, -16]]): cv2.fillPoly(img, [S(q)], col, cv2.LINE_AA)
            cv2.rectangle(img, (int(cx - 3 * k), int(cy - 52 * k)), (int(cx + 3 * k), int(cy - 34 * k)), col, -1, cv2.LINE_AA)
        elif kind == "warning":
            cv2.fillPoly(img, [S([[0, -50], [52, 40], [-52, 40]])], col, cv2.LINE_AA)
            cv2.rectangle(img, (int(cx - 5 * k), int(cy - 18 * k)), (int(cx + 5 * k), int(cy + 14 * k)), C(150, 24, 30), -1)
            cv2.circle(img, (int(cx), int(cy + 28 * k)), max(2, int(6 * k)), C(150, 24, 30), -1, cv2.LINE_AA)
        elif kind == "pin":
            cv2.circle(img, (int(cx), int(cy - 14 * k)), int(28 * k), col, -1, cv2.LINE_AA)
            cv2.fillPoly(img, [S([[-22, -2], [22, -2], [0, 42]])], col, cv2.LINE_AA)
            cv2.circle(img, (int(cx), int(cy - 14 * k)), int(11 * k), C(150, 24, 30), -1, cv2.LINE_AA)

    def hexicon(self, img, kind, x, y, r, slash=0.0, red=1.0):
        a = np.radians(np.arange(6) * 60 + 30); pts = np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1).astype(np.int32)
        mix = lambda b, c_: tuple(int(p * (1 - red) + q * red) for p, q in zip(b, c_))
        fill, glowc = mix(C(40, 150, 240), C(210, 36, 46)), mix(C(60, 170, 255), C(255, 60, 60))
        glow = np.zeros_like(img); cv2.fillPoly(glow, [pts], glowc, cv2.LINE_AA); glow = cv2.GaussianBlur(glow, (0, 0), 14 * self.k)
        ov = np.clip(img.astype(np.int16) + glow.astype(np.int16) * 0.7, 0, 255).astype(np.uint8)
        cv2.fillPoly(ov, [pts], fill, cv2.LINE_AA); cv2.polylines(ov, [pts], True, C(255, 245, 245), max(3, int(5 * self.k)), cv2.LINE_AA)
        self.icon(ov, kind, x, y, r / 100.0, C(255, 255, 255))
        if slash > 0:
            d = r * .78 * slash
            cv2.line(ov, (int(x - d), int(y + d)), (int(x + d), int(y - d)), C(255, 255, 255), max(4, int(9 * self.k)), cv2.LINE_AA)
            cv2.line(ov, (int(x - d), int(y + d)), (int(x + d), int(y - d)), C(30, 30, 40), max(2, int(3 * self.k)), cv2.LINE_AA)
        img[:] = ov

    def character(self, img, x, y, kk, ph=0.0):
        k = kk * self.k; bob = -abs(math.sin(ph)) * 4 * k; y = y + bob; sw = math.sin(ph)
        P = lambda dx, dy: (int(round((x + dx * k) * 16)), int(round((y + dy * k) * 16)))
        cv2.ellipse(img, (int(x), int(y - bob)), (int(34 * k), int(8 * k)), 0, 0, 360, C(4, 10, 20), -1, cv2.LINE_AA)
        for sg, col in ((1, C(120, 132, 176)), (-1, C(92, 104, 148))): cv2.line(img, P(0, -40), P(sg * 16 * sw, 0), col, max(1, int(10 * k)), cv2.LINE_AA)
        cv2.ellipse(img, (int(x - 32 * k), int(y - 92 * k)), (int(20 * k), int(34 * k)), 0, 0, 360, C(66, 110, 70), -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(x), int(y - 82 * k)), (int(30 * k), int(46 * k)), 0, 0, 360, C(222, 104, 42), -1, cv2.LINE_AA)
        cv2.line(img, P(2, -105), P(2 + 22 * math.sin(ph + math.pi), -72), C(200, 90, 36), max(1, int(9 * k)), cv2.LINE_AA)
        self.head(img, x + 3 * k, y - 148 * k, 58 * k)

    # ------------------------------------------------------------ captions
    def _caption_chunks(self):
        out = []
        for si, s in enumerate(self.sents):
            idx = list(range(s["first"], s["last"] + 1)); groups, cur = [], []
            for i in idx:
                w = self.words[i]["text"]
                if cur and (len(" ".join(self.words[j]["text"] for j in cur + [i])) > 22 or len(cur) >= 4): groups.append(cur); cur = []
                cur.append(i)
            if cur: groups.append(cur)
            for gi, g in enumerate(groups):
                a = self.words[g[0]]["s"]; b = self.words[groups[gi + 1][0]]["s"] if gi + 1 < len(groups) else s["e"] + 0.12
                out.append((a, b, g))
        return out

    # ------------------------------------------------------------ frame
    def render(self, t):
        W, H, k = self.W, self.H, self.k
        cam = self.cam(t); img = self.base(cam)
        P = lambda ev, key="at": self.scr(ev[key][0], ev[key][1], cam, t)
        # route
        f = self.progress(t)
        if self.route is not None and f > 0:
            part = self.route_upto(f); shift = 360.0 * round((cam[0] - part[-1, 0]) / 360.0)
            sp = self.fwd(np.stack([part[:, 0] + shift, part[:, 1]], 1), cam)
            w = float(np.clip((cam[2] / k) * .7 + 3, 5, 16)) * k
            p = np.round(sp * 16).astype(np.int32)
            cv2.polylines(img, [p + np.array([0, int(2 * 16 * k)], np.int32)], False, C(10, 20, 20), int(w + 4 * k), cv2.LINE_AA, 4)
            cv2.polylines(img, [p], False, C(196, 150, 0), int(w + 3 * k), cv2.LINE_AA, 4)
            cv2.polylines(img, [p], False, C(255, 232, 20), int(w), cv2.LINE_AA, 4)
        for e in self.events:
            ty, t0, t1 = e["type"], e.get("t0", 0), e.get("t1", 1e9)
            if not (t0 <= t < t1): continue
            u = smooth((t - t0) / 0.3); fade = 1 - smooth((t - (t1 - e.get("fade", 0.4))) / e.get("fade", 0.4)) if t1 < 1e8 else 1.0
            if ty == "badge":
                p = P(e); s_ = cam[2] / k
                r = e.get("base_r", 52) * (s_ / e.get("ref_scale", 14)) ** e.get("zoom_exp", 1.15) if e.get("scale_with_zoom", True) else e.get("base_r", 52)
                r = min(r, e.get("max_r", 270)) * k
                kk = min(max((t - t0 - .12) / .4, 0), 1); r *= smooth((t - t0 - .12) / .28) * (1 + .14 * math.sin(math.pi * kk))
                if r > 3:
                    im = None
                    if e.get("image"):
                        if e["image"] not in self.imgs: self.imgs[e["image"]] = cv2.imread(e["image"])
                        im = self.imgs[e["image"]]
                    self.badge(img, p[0], p[1], r, e.get("shape", "hex"), fade, e.get("spin", 0) * (1 - smooth((t - t0) / 1.4)), im)
            elif ty == "pin":
                p = P(e); a = 1 - ((t * 1.3) % 1); ov = img.copy()
                cv2.circle(ov, (int(p[0]), int(p[1])), int((14 + 22 * ((t * 1.3) % 1)) * k), C(255, 80, 80), max(2, int(3 * k)), cv2.LINE_AA); cv2.addWeighted(ov, a * .9, img, 1 - a * .9, 0, img)
                cv2.circle(img, (int(p[0]), int(p[1])), int(11 * k), C(230, 50, 60), -1, cv2.LINE_AA); cv2.circle(img, (int(p[0]), int(p[1])), int(11 * k), C(255, 255, 255), max(2, int(2 * k)), cv2.LINE_AA)
            elif ty == "character":
                p = P(e); kk = e.get("scale", 1.4) * (smooth((t - t0) / .35))
                if kk > .05: self.character(img, p[0], p[1], kk, (t * 8) if e.get("walk") else 0.0)
            elif ty == "hexicons":
                ov = img.copy()
                for i, it in enumerate(e["items"]):
                    ta = t0 + i * e.get("stagger", .22)
                    if t < ta: continue
                    uu = smooth((t - ta) / .28); pop = 1 + .25 * math.sin(min(max((t - ta) / .4, 0), 1) * math.pi); p = self.scr(it["at"][0], it["at"][1], cam, t)
                    r = float(np.clip(e.get("base_r", 70) * ((cam[2] / k) / e.get("ref_scale", 4.3)) ** .9, 46, 140)) * k * uu * pop
                    if r > 4:
                        cd = e.get("cross_delay", .9); sl = smooth((t - (ta + cd)) / .22) if e.get("cross", True) else 0
                        red = smooth((t - (ta + cd - .2)) / .25) if e.get("cross", True) else 1.0
                        self.hexicon(ov, it["kind"], p[0], p[1] - 30 * k + math.sin(t * 3 + i) * 5 * k, r, sl, red)
                cv2.addWeighted(ov, fade, img, 1 - fade, 0, img)
            elif ty == "arrow":
                a = self.scr(e["from"][0], e["from"][1], cam, t); b = self.scr(e["to"][0], e["to"][1], cam, t)
                prog = smooth((t - t0 - .15) / e.get("grow", 1.1)); v = b - a; L = float(np.hypot(*v))
                if L > 5 and prog > 0:
                    n = v / L; a2 = a + n * 70 * k + np.array([0, -62 * k]); d = b - a2; dl = max(float(np.hypot(*d)), 1); dv = d / dl; end = a2 + d * prog; tot = dl * prog; pos = 0.0
                    while pos < tot:
                        q0 = a2 + dv * pos; q1 = a2 + dv * min(pos + 20 * k, tot)
                        cv2.line(img, tuple(np.round(q0).astype(int)), tuple(np.round(q1).astype(int)), C(255, 255, 255), max(2, int(5 * k)), cv2.LINE_AA); pos += 32 * k
                    pr = np.array([-dv[1], dv[0]])
                    if prog > .15: cv2.fillPoly(img, [np.array([end + dv * 6 * k, end - dv * 30 * k + pr * 17 * k, end - dv * 30 * k - pr * 17 * k]).astype(np.int32)], C(255, 255, 255), cv2.LINE_AA)
                    e["_end"] = (end, prog)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA"); d = ImageDraw.Draw(pil)
        for e in self.events:
            ty, t0, t1 = e["type"], e.get("t0", 0), e.get("t1", 1e9)
            if not (t0 <= t < t1): continue
            fd = e.get("fade", .4); fade = 1 - smooth((t - (t1 - fd)) / fd) if t1 < 1e8 else 1.0; u = smooth((t - t0) / .25)
            if ty == "tag":
                p = P(e); off = e.get("offset", (-60, -190)); f1, f2 = self.font(60, "ExtraBold"), self.font(54, "ExtraBold")
                lay = Image.new("RGBA", (int(460 * k), int(170 * k)), (0, 0, 0, 0)); d2 = ImageDraw.Draw(lay); w1 = self.tw(d2, e["text"], f1)
                d2.rectangle((10 * k, 10 * k, 10 * k + w1 + 34 * k, 92 * k), fill=(214, 36, 46, 255)); d2.text((27 * k, 14 * k), e["text"], font=f1, fill=(255, 255, 255, 255))
                if e.get("sub"): d2.text((120 * k, 98 * k), e["sub"], font=f2, fill=(255, 255, 255, 255), stroke_width=max(1, int(4 * k)), stroke_fill=(6, 12, 24, 255))
                lay = lay.rotate(8, expand=True, resample=Image.BICUBIC); lay.putalpha(lay.split()[3].point(lambda v: int(v * u * fade)))
                pil.alpha_composite(lay, (int(p[0] + off[0] * k), int(p[1] + off[1] * k)))
            elif ty == "bigtext":
                pop = 1 + .22 * math.sin(min(max((t - t0) / .35, 0), 1) * math.pi); f = self.font(e.get("size", 120) * pop, "Black"); col = (255, 214, 64, 255) if e.get("color") == "yellow" else (255, 255, 255, 255)
                lay = Image.new("RGBA", (W, int(260 * k)), (0, 0, 0, 0)); d2 = ImageDraw.Draw(lay); w = self.tw(d2, e["text"], f); pos = e.get("pos", (0.05, 0.07))
                x = (W - w) / 2 if pos == "center" else pos[0] * W
                self.stroke(d2, (x, 10 * k), e["text"], f, col, 6); lay.putalpha(lay.split()[3].point(lambda v: int(v * smooth((t - t0) / .35) * fade)))
                pil.alpha_composite(lay, (0, int((.5 - .13 if pos == "center" else pos[1]) * H)))
            elif ty == "label":
                p = P(e); f = self.font(e.get("size", 26)); w = self.tw(d, e["text"], f); off = e.get("offset", (0, 22))
                lay = Image.new("RGBA", (int(w + 30 * k), int(60 * k)), (0, 0, 0, 0)); d2 = ImageDraw.Draw(lay); self.stroke(d2, (15 * k, 8 * k), e["text"], f, (255, 255, 255, 255), 4)
                lay.putalpha(lay.split()[3].point(lambda v: int(v * u * fade))); pil.alpha_composite(lay, (int(p[0] - lay.width / 2 + off[0] * k), int(p[1] + off[1] * k)))
            elif ty == "counter":
                val = e["to"] * smooth((t - t0) / e.get("count_time", 1.2)); txt = f"{e.get('prefix', '')}{int(round(val)):,}{e.get('suffix', '')}"; f = self.font(e.get("size", 64), "Black")
                w = self.tw(d, txt, f); y = e.get("y", 0.1) * H
                d.rounded_rectangle(((W - w) / 2 - 24 * k, y - 8 * k, (W + w) / 2 + 24 * k, y + 84 * k), 10 * k, fill=(30, 60, 160, int(235 * fade)))
                d.text(((W - w) / 2, y), txt, font=f, fill=(255, 214, 64, int(255 * fade)))
                if e.get("label"):
                    f2 = self.font(34, "ExtraBold"); w2 = self.tw(d, e["label"], f2); d.text(((W - w2) / 2, y + 96 * k), e["label"], font=f2, fill=(255, 255, 255, int(255 * fade)), stroke_width=max(1, int(4 * k)), stroke_fill=(6, 12, 24, int(255 * fade)))
            elif ty == "bubble":
                p = P(e); lines = e["text"].split("|"); bw, bh = int(e.get("w", 330) * k), int((60 + 58 * (len(lines) - 1) + 30) * k)
                off = e.get("offset", (-70, -230)); bx = int(max(14, min(W - bw - 14, p[0] + off[0] * k))); by = int(max(30, p[1] + off[1] * k - bh))
                lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d2 = ImageDraw.Draw(lay); d2.rounded_rectangle((bx, by, bx + bw, by + bh), 34 * k, fill=(255, 255, 255, 255))
                tx = int(min(max(p[0], bx + 40 * k), bx + bw - 40 * k)); d2.polygon([(tx - 18 * k, by + bh - 4), (tx + 22 * k, by + bh - 4), (tx - 6 * k, by + bh + 34 * k)], fill=(255, 255, 255, 255))
                f = self.font(40, "ExtraBold"); total = sum(len(x) for x in lines); rem = int(total * smooth((t - t0 - .15) / e.get("type_time", 1.3))) if e.get("typewriter", True) else total
                for li, line in enumerate(lines):
                    shown = line[:max(0, rem)]; rem -= len(line)
                    if shown: d2.text((bx + (bw - self.tw(d2, line, f)) / 2, by + 24 * k + li * 58 * k), shown, font=f, fill=(18, 24, 40, 255))
                lay.putalpha(lay.split()[3].point(lambda v: int(v * smooth((t - t0) / .2) * fade))); pil.alpha_composite(lay)
            elif ty == "arrow" and e.get("label") and e.get("_end") and e["_end"][1] > .7:
                end = e["_end"][0]; f = self.font(34, "ExtraBold"); w = self.tw(d, e["label"], f)
                self.stroke(d, (int(min(max(end[0] - w / 2, 12), W - w - 12)), int(end[1] - 70 * k)), e["label"], f, (255, 255, 255), 5)
        if self.cap_on:
            for a, b, g in self._chunks:
                if a <= t < b:
                    f = self.font(self.cap_size, "ExtraBold"); sp = self.tw(d, " ", f); ws = [self.words[i]["text"] for i in g]; wd = [self.tw(d, w, f) for w in ws]
                    x = (W - (sum(wd) + sp * (len(ws) - 1))) / 2
                    for i, w, ww in zip(g, ws, wd):
                        col = (255, 214, 64) if self.words[i]["key"] in self.hl else (255, 255, 255)
                        d.text((x, self.cap_y * H), w, font=f, fill=col, stroke_width=max(1, int(5 * k)), stroke_fill=(6, 12, 24)); x += ww + sp
                    break
        return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)

    def render_mb(self, t):
        for a, b, n, sh in self.blur:
            if a <= t < b:
                offs = np.linspace(-sh, sh, n); acc = None
                for o in offs:
                    fr = self.render(max(0.0, t + float(o))).astype(np.float32); acc = fr if acc is None else acc + fr
                return (acc / n).astype(np.uint8)
        return self.render(t)
