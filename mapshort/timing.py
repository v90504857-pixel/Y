"""Voiceover timing without speech recognition (no model downloads needed).
Uses ffmpeg silencedetect to find pauses, then spreads the script's words over the speech time."""
import re, subprocess

def duration(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path]).decode().strip())

def speech_intervals(path, noise_db=-35, min_sil=0.20):
    dur = duration(path)
    err = subprocess.run(["ffmpeg", "-v", "info", "-i", path, "-af", f"silencedetect=noise={noise_db}dB:d={min_sil}", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    st = [max(0.0, float(x)) for x in re.findall(r"silence_start: (-?[\d.]+)", err)]
    en = [float(x) for x in re.findall(r"silence_end: (-?[\d.]+)", err)]
    sil = [(s, en[i] if i < len(en) else dur) for i, s in enumerate(st)]
    speech, cur = [], 0.0
    for s, e in sil:
        if s > cur + 0.05: speech.append((cur, s))
        cur = e
    if cur < dur - 0.05: speech.append((cur, dur))
    return speech, dur

def _key(w):
    return re.sub(r"[^\w']", "", w.lower()).strip("'")

def _weight(w):
    return len(w) + 1 + (3 if w[-1] in ",.;:?!" else 0)

def _spread(words, intervals):
    """words: list of str. Returns list of (start,end) mapped on the speech-time axis made of `intervals`."""
    tot = sum(b - a for a, b in intervals)
    ws = [_weight(w) for w in words]
    W = float(sum(ws)); acc = 0.0; starts = []
    def real(x):
        for a, b in intervals:
            if x <= b - a + 1e-9: return a + x
            x -= (b - a)
        return intervals[-1][1]
    for w in ws:
        starts.append(real(tot * acc / W)); acc += w
    ends = starts[1:] + [intervals[-1][1]]
    return list(zip(starts, ends))

def align(sentences, audio):
    """sentences: list[str]. Returns (words, sents) with absolute times in seconds."""
    speech, dur = speech_intervals(audio)
    chunks = []
    for a, b in speech:
        if chunks and a - chunks[-1][1] < 0.35: chunks[-1] = (chunks[-1][0], b)
        else: chunks.append((a, b))
    words, sents = [], []
    per_sentence = len(chunks) == len(sentences)
    allw = [w for s in sentences for w in s.split()]
    gtimes = None if per_sentence else _spread(allw, speech)
    gi = 0
    for si, sent in enumerate(sentences):
        ws = sent.split()
        if per_sentence:
            a, b = chunks[si]
            iv = [(max(x, a), min(y, b)) for x, y in speech if y > a and x < b] or [(a, b)]
            ts = _spread(ws, iv)
        else:
            ts = gtimes[gi:gi + len(ws)]
        gi += len(ws)
        first = len(words)
        for w, (s, e) in zip(ws, ts):
            words.append(dict(text=w, key=_key(w), s=s, e=e, sent=si))
        sents.append(dict(s=ts[0][0], e=ts[-1][1], first=first, last=len(words) - 1))
    return words, sents, dur, per_sentence
