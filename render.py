"""CLI.  python render.py project.py <command> [args]
  info                     -> duration, frame count, number of parts, per-sentence timing
  sheet [step_s]           -> sheet.png with a frame every step_s seconds (default 1.0) for quick visual QA
  preview t1 t2 ...        -> preview.png with frames at the given times
  part N [frames_per_part] -> renders part N (default 240 frames) to parts/part_NNN.mp4   (one call per part: 300 s limit)
  mux                      -> joins parts + voiceover into OUT (default out.mp4)"""
import sys, os, glob, math, subprocess, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from mapshort.extras import MapRenderer as Renderer

def load(path):
    spec = importlib.util.spec_from_file_location("project", os.path.abspath(path)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def grid(frames, cols):
    h, w = frames[0].shape[:2]; rows = (len(frames) + cols - 1) // cols
    canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, f in enumerate(frames): canvas[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w] = f
    return canvas

def main():
    proj_path, cmd, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    proj = load(proj_path); R = Renderer(proj); out = getattr(proj, "OUT", "out.mp4"); here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(here + "/parts", exist_ok=True)
    if cmd == "info":
        n = int(args[0]) if args else 240
        print(f"duration {R.dur:.2f}s  frames {R.nframes}  parts of {n}: {math.ceil(R.nframes / n)}  sentence-anchored timing: {R.per_sentence}")
        for i, s in enumerate(R.sents): print(f"  s{i}: {s['s']:.2f}-{s['e']:.2f}  {' '.join(w['text'] for w in R.words[s['first']:s['last'] + 1])[:70]}")
    elif cmd in ("sheet", "preview"):
        ts = [float(x) for x in args] if cmd == "preview" else list(np.arange(0, R.dur, float(args[0]) if args else 1.0))
        fr = [cv2.resize(R.render(t), (R.W // 4, R.H // 4)) for t in ts]
        cv2.imwrite(here + "/" + ("preview.png" if cmd == "preview" else "sheet.png"), grid(fr, min(len(fr), 8 if cmd == "sheet" else 6)))
        print("saved", len(fr), "frames")
    elif cmd == "part":
        n = int(args[0]); per = int(args[1]) if len(args) > 1 else 240; a, b = n * per, min((n + 1) * per, R.nframes)
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{R.W}x{R.H}", "-r", str(R.FPS), "-i", "-",
                              "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", f"{here}/parts/part_{n:03d}.mp4"], stdin=subprocess.PIPE)
        for i in range(a, b): p.stdin.write(R.render_mb(i / R.FPS).tobytes())
        p.stdin.close(); p.wait(); print("part", n, "frames", a, "-", b)
    elif cmd == "mux":
        parts = sorted(glob.glob(here + "/parts/part_*.mp4")); lst = here + "/parts/list.txt"
        open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
        subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-i", R.audio, "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-t", f"{R.dur:.3f}", out])
        print("wrote", out)

if __name__ == "__main__":
    main()
