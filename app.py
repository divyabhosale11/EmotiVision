import os, re, io, json, sqlite3, hashlib, textwrap, threading, subprocess, urllib.request
from flask import Flask, request, jsonify, send_file, send_from_directory
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs"); os.makedirs(OUT, exist_ok=True)
DB = os.path.join(BASE, "emotivision.db")
app = Flask(__name__)
EMOTIONS = ["neutral", "happiness", "sadness", "anger", "fear", "surprise", "disgust"]  # used by the old LLM/keyword path

# trained NLP model (train_emotion.py -> emotion_model.keras). Optional: app still runs without it.
try:
    import emotion_model
except Exception as _e:
    emotion_model = None
    print("[app] emotion_model not available:", _e)

# 16 trained emotions -> the 7 basic faces/colours our renderer can draw
VISUAL = {
    "neutral": "neutral", "joy": "happiness", "sadness": "sadness", "anger": "anger", "fear": "fear",
    "surprise": "surprise", "disgust": "disgust", "love": "happiness", "gratitude": "happiness",
    "admiration": "happiness", "amusement": "happiness", "curiosity": "surprise", "annoyance": "anger",
    "disappointment": "sadness", "excitement": "happiness", "confusion": "surprise", "happiness": "happiness",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS User(user_id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE, password_hash TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS Project(project_id INTEGER PRIMARY KEY, user_id INTEGER DEFAULT 1, title TEXT, script_text TEXT, status TEXT DEFAULT 'analyzed', progress INTEGER DEFAULT 0, message TEXT DEFAULT '', created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS Scene(scene_id INTEGER PRIMARY KEY, project_id INTEGER, scene_number INTEGER, description TEXT, emotion TEXT, visual_prompt TEXT);
CREATE TABLE IF NOT EXISTS Character(character_id INTEGER PRIMARY KEY, project_id INTEGER, name TEXT, role TEXT, description TEXT);
CREATE TABLE IF NOT EXISTS SceneCharacter(scenecar_id INTEGER PRIMARY KEY, scene_id INTEGER, character_id INTEGER, emotion TEXT);
CREATE TABLE IF NOT EXISTS Analysis(analysis_id INTEGER PRIMARY KEY, project_id INTEGER, story TEXT, plan_json TEXT);
CREATE TABLE IF NOT EXISTS Memory(memory_id INTEGER PRIMARY KEY, project_id INTEGER, character_id INTEGER, emotions_history TEXT);
CREATE TABLE IF NOT EXISTS GeneratedContent(content_id INTEGER PRIMARY KEY, project_id INTEGER, scene_id INTEGER, image_url TEXT, audio_url TEXT, emotion TEXT);
CREATE TABLE IF NOT EXISTS Video(video_id INTEGER PRIMARY KEY, project_id INTEGER, file_url TEXT, status TEXT);
INSERT OR IGNORE INTO User(user_id, name, email) VALUES(1, 'Guest', 'guest@local');
"""

def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; return c

with db() as _c: _c.executescript(SCHEMA)

# ---------------------------------------------------------------- 1. input
def read_upload(f):
    name, data = f.filename.lower(), f.read()
    if name.endswith(".txt"): return data.decode("utf-8", "ignore")
    if name.endswith(".docx"):
        import docx; return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
    if name.endswith(".pdf"):
        import pypdf; return "\n".join(p.extract_text() or "" for p in pypdf.PdfReader(io.BytesIO(data)).pages)
    raise ValueError("Unsupported file type. Upload a TXT, DOCX or PDF file.")

# ---------------------------------------------------------------- 2. analysis (rules + optional LLM)
STEMS = {
 "happiness": ["happ", "joy", "joyful", "smil", "laugh", "glad", "delight", "excit", "cheer", "celebrat", "love", "relie", "proud"],
 "sadness": ["sad", "sadness", "sadly", "cry", "cried", "tears", "lonel", "griev", "sorrow", "hurt", "weep", "miss", "heartbr"],
 "anger": ["angry", "anger", "furious", "shout", "yell", "rage", "annoy", "hate", "slam", "argu"],
 "fear": ["afraid", "fear", "scared", "terrif", "panic", "nervous", "tremb", "threat", "worri", "fright"],
 "surprise": ["surpris", "unexpected", "sudden", "shock", "gasp", "stunn", "amaz", "astonish"],
 "disgust": ["disgust", "gross", "revolt", "nasty", "vomit", "sick", "stink", "rotten"],
}
STOP = set("the a an he she they it i we you his her their its my our and but then suddenly when while after before as if in on at scene int ext later soon now there this that what why how where who monday tuesday wednesday thursday friday saturday sunday hello hi yes no okay thanks one"
           .split())
ROLES = ["friend", "mother", "father", "brother", "sister", "teacher", "boy", "girl", "man", "woman", "stranger", "doctor", "boss"]

_clf = None
def emotion_of(text):
    """Old keyword fallback (used only when the trained model is not available)."""
    global _clf
    if os.environ.get("USE_HF") and _clf is not False:  # ML emotion classifier (set USE_HF=1)
        try:
            if _clf is None:
                from transformers import pipeline
                _clf = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")
            lab = _clf(text[:512])[0]["label"]
            return {"joy": "happiness"}.get(lab, lab)
        except Exception: _clf = False  # fall back to keywords
    words, best, score = re.findall(r"[a-z]+", text.lower()), "neutral", 0
    for emo, stems in STEMS.items():
        n = sum(1 for w in words for k in stems if w == k or (len(k) >= 4 and w.startswith(k)))
        if n > score: best, score = emo, n
    return best

def split_scenes(text):
    blocks = [b.strip() for b in re.split(r"\n\s*\n|^\s*(?:scene\s*\d+|int\.|ext\.).*$", text, flags=re.M | re.I) if b and b.strip()]
    if len(blocks) == 1: blocks = [s.strip() for s in re.split(r"(?<=[.!?])\s+", blocks[0]) if s.strip()]
    if len(blocks) > 10:
        k = -(-len(blocks) // 10); blocks = [" ".join(blocks[i:i + k]) for i in range(0, len(blocks), k)]
    return blocks

def find_characters(text):
    mid, start, order = {}, {}, []
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        for i, w in enumerate(re.findall(r"[A-Za-z']+", sent)):
            if not w[0].isupper() or w.lower() in STOP or len(w) < 3: continue
            nm = w.title(); d = start if i == 0 else mid
            d[nm] = d.get(nm, 0) + 1
            if nm not in order: order.append(nm)
    for m in re.finditer(r"^\s*([A-Za-z]{2,15})\s*:", text, flags=re.M):
        nm = m.group(1).title(); mid[nm] = mid.get(nm, 0) + 2
        if nm not in order: order.append(nm)
    names = [n for n in order if mid.get(n, 0) > 0 or start.get(n, 0) >= 2]
    names += [r.title() for r in ROLES if re.search(rf"\b{r}\b", text, re.I) and r.title() not in names]
    count = lambda n: len(re.findall(rf"\b{re.escape(n)}\b", text, re.I))
    return sorted(names, key=count, reverse=True)[:6]

def rule_analyze(text):
    names, scenes = find_characters(text) or ["Narrator"], []
    for b in split_scenes(text):
        inn = [n for n in names if re.search(rf"\b{re.escape(n)}\b", b, re.I)] or names[:1]
        scenes.append({"description": b if len(b) <= 140 else b[:137] + "...", "text": b,
                       "emotion": emotion_of(b), "characters": inn})
    chars = [{"name": n, "role": "Main Character" if i == 0 else "Supporting Character"} for i, n in enumerate(names)]
    story = f"{len(scenes)} scene(s) with {len(chars)} character(s). Main character: {names[0]}. Story starts with: \"{scenes[0]['description']}\""
    return {"story": story, "characters": chars, "scenes": scenes}

def llm_analyze(text):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key: return None
    prompt = ('Return ONLY JSON: {"story":str,"characters":[{"name":str,"role":"Main Character|Supporting Character"}],'
              '"scenes":[{"description":str,"emotion":"neutral|happiness|sadness|anger|fear|surprise|disgust","characters":[str]}]} '
              'for this script:\n' + text[:6000])
    body = json.dumps({"model": os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"), "max_tokens": 2000,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    hdr = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    for _ in range(2):  # validate against schema, retry once
        try:
            out = json.load(urllib.request.urlopen(urllib.request.Request("https://api.anthropic.com/v1/messages", body, hdr), timeout=60))["content"][0]["text"]
            d = json.loads(out[out.index("{"):out.rindex("}") + 1])
            if d["scenes"] and d["characters"] and all(s["emotion"] in EMOTIONS for s in d["scenes"]): return d
        except Exception: pass
    return None

def apply_emotions(plan):
    """Replace the emotion of every scene with the prediction of OUR trained softmax model.
    Adds: emotion (16 classes), confidence, top3, visual_emotion (for the renderer)."""
    texts = [s.get("text") or s["description"] for s in plan["scenes"]]
    preds = emotion_model.predict_many(texts, top=3) if emotion_model else None
    for i, s in enumerate(plan["scenes"]):
        if preds:
            top = preds[i]
            s["emotion"], s["confidence"] = top[0][0], round(top[0][1], 3)
            s["top3"] = [{"emotion": e, "p": round(p, 3)} for e, p in top]
        else:  # trained model missing -> keep the keyword result, no confidence
            s["confidence"], s["top3"] = None, []
        s["visual_emotion"] = VISUAL.get(s["emotion"], "neutral")
    plan["model"] = "BiLSTM + softmax (16 emotions)" if preds else "keyword fallback (7 emotions)"
    return plan

SKIN = [(255, 224, 189), (241, 194, 125), (198, 134, 66), (141, 85, 36)]
def make_look(name):  # fixed appearance, reused in every scene (character consistency)
    h = hashlib.md5(name.encode()).digest(); shirt = [40 + h[1] % 160, 40 + h[2] % 160, 40 + h[3] % 160]
    return {"skin": list(SKIN[h[0] % 4]), "shirt": shirt, "text": f"skin tone {h[0] % 4 + 1}, shirt rgb{tuple(shirt)}"}

def finalize(p):  # shared JSON scene plan
    for c in p["characters"]: c["look"] = make_look(c["name"])
    looks = {c["name"]: c["look"]["text"] for c in p["characters"]}
    for i, s in enumerate(p["scenes"], 1):
        s["n"] = i; s["characters"] = [x for x in s.get("characters", []) if x in looks] or [p["characters"][0]["name"]]
        s["visual_prompt"] = f'{s["description"]} | {s["emotion"]} expression | ' + "; ".join(f"{x}: {looks[x]}" for x in s["characters"])
    p["progression"] = []
    for s in p["scenes"]:
        if not p["progression"] or p["progression"][-1] != s["emotion"]: p["progression"].append(s["emotion"])
    return p

def save_plan(text, plan):
    c = db(); pid = c.execute("INSERT INTO Project(title, script_text) VALUES(?,?)", (text[:40], text)).lastrowid
    ids = {}
    for ch in plan["characters"]:
        ids[ch["name"]] = cid = c.execute("INSERT INTO Character(project_id,name,role,description) VALUES(?,?,?,?)", (pid, ch["name"], ch["role"], json.dumps(ch["look"]))).lastrowid
        hist = [{"scene": s["n"], "emotion": s["emotion"]} for s in plan["scenes"] if ch["name"] in s["characters"]]
        c.execute("INSERT INTO Memory(project_id,character_id,emotions_history) VALUES(?,?,?)", (pid, cid, json.dumps(hist)))
    for s in plan["scenes"]:
        sid = c.execute("INSERT INTO Scene(project_id,scene_number,description,emotion,visual_prompt) VALUES(?,?,?,?,?)", (pid, s["n"], s["description"], s["emotion"], s["visual_prompt"])).lastrowid
        s["scene_id"] = sid
        for n in s["characters"]: c.execute("INSERT INTO SceneCharacter(scene_id,character_id,emotion) VALUES(?,?,?)", (sid, ids[n], s["emotion"]))
    c.execute("INSERT INTO Analysis(project_id,story,plan_json) VALUES(?,?,?)", (pid, plan["story"], json.dumps(plan)))
    c.commit(); c.close(); return pid

def get_plan(pid):
    c = db(); r = c.execute("SELECT plan_json FROM Analysis WHERE project_id=?", (pid,)).fetchone(); c.close()
    return json.loads(r["plan_json"]) if r else None

# ---------------------------------------------------------------- 3. generation (frames + voice + FFmpeg)
COL = {"neutral": (96, 110, 140), "happiness": (244, 162, 60), "sadness": (70, 100, 170), "anger": (200, 60, 60),
       "fear": (110, 70, 150), "surprise": (230, 120, 180), "disgust": (90, 150, 90)}

def font(sz):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try: return ImageFont.truetype(f, sz)
        except OSError: pass
    return ImageFont.load_default(sz)

def face(d, cx, cy, r, emo, skin):
    k = (30, 30, 30); d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=skin, outline=k, width=4)
    ex, ey = r * .38, cy - r * .2; er = r * .09 * (1.8 if emo in ("surprise", "fear") else 1)
    for sx in (-ex, ex): d.ellipse((cx + sx - er, ey - er, cx + sx + er, ey + er), fill=k)
    if emo == "anger":
        d.line((cx - ex - r * .15, ey - r * .25, cx - ex + r * .15, ey - r * .1), fill=k, width=6)
        d.line((cx + ex + r * .15, ey - r * .25, cx + ex - r * .15, ey - r * .1), fill=k, width=6)
    my, w = cy + r * .4, r * .4
    if emo == "happiness": d.arc((cx - w, my - w * .8, cx + w, my + w * .6), 20, 160, fill=k, width=6)
    elif emo in ("sadness", "anger", "disgust"): d.arc((cx - w, my, cx + w, my + w), 200, 340, fill=k, width=6)
    elif emo in ("surprise", "fear"): d.ellipse((cx - w * .35, my - w * .2, cx + w * .35, my + w * .6), fill=(60, 20, 20))
    else: d.line((cx - w * .6, my + w * .2, cx + w * .6, my + w * .2), fill=k, width=6)

def render_frame(s, chars, folder):
    emo = s.get("visual_emotion") or VISUAL.get(s["emotion"], "neutral")   # face/colour from the 7 basic looks
    label = s["emotion"].title()                                             # real detected emotion is shown as text
    c = COL.get(emo, COL["neutral"]); img = Image.new("RGB", (1280, 720), c); d = ImageDraw.Draw(img)
    for y in range(720): d.line((0, y, 1280, y), fill=tuple(int(v * (1 - .45 * y / 720)) for v in c))
    d.text((640, 50), f"Scene {s['n']}  -  {label}", font=font(44), fill="white", anchor="mm")
    for i, line in enumerate(textwrap.wrap(s["description"], 60)[:3]): d.text((640, 110 + i * 36), line, font=font(28), fill="white", anchor="mm")
    names = s["characters"][:3]
    for j, nm in enumerate(names):
        cx = int(1280 * (j + 1) / (len(names) + 1)); look = chars[nm]["look"]
        d.rounded_rectangle((cx - 110, 480, cx + 110, 650), 30, fill=tuple(look["shirt"]))
        face(d, cx, 360, 110, emo, tuple(look["skin"]))
        d.text((cx, 685), nm, font=font(30), fill="white", anchor="mm")
    p = os.path.join(folder, f"s{s['n']}.png"); img.save(p); return p

def make_voice(text, folder, n):
    if os.environ.get("NO_TTS"): return None
    try:
        from gtts import gTTS
        p = os.path.join(folder, f"s{n}.mp3"); gTTS(text, lang="en").save(p); return p
    except Exception: return None

def ffmpeg():
    try:
        import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception: return "ffmpeg"

def run(cmd, cwd=None):
    r = subprocess.run(cmd, capture_output=True, cwd=cwd)
    if r.returncode: raise RuntimeError(r.stderr.decode(errors="ignore")[-300:])

def make_clip(png, mp3, folder, n):
    out = os.path.join(folder, f"c{n}.mp4")
    cmd = [ffmpeg(), "-y", "-loop", "1", "-i", png] + (["-i", mp3] if mp3 else ["-f", "lavfi", "-t", "3", "-i", "anullsrc=r=24000:cl=mono"])
    cmd += ["-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-r", "24", "-c:a", "aac", "-ar", "24000", "-ac", "1", "-shortest", out]
    for attempt in range(2):  # retry once, then fail the scene
        try: run(cmd); return out
        except RuntimeError:
            if attempt: raise

def set_prog(pid, p, msg, status="generating"):
    c = db(); c.execute("UPDATE Project SET progress=?, message=?, status=?, updated_at=CURRENT_TIMESTAMP WHERE project_id=?", (p, msg, status, pid)); c.commit(); c.close()

def job(pid):
    try:
        plan = get_plan(pid); folder = os.path.join(OUT, str(pid)); os.makedirs(folder, exist_ok=True)
        chars = {c["name"]: c for c in plan["characters"]}; n = len(plan["scenes"]); clips = []
        set_prog(pid, 5, "Preparing characters...")
        for s in plan["scenes"]:
            set_prog(pid, 10 + int(80 * (s["n"] - 1) / n), f"Rendering scene {s['n']} of {n}...")
            png = render_frame(s, chars, folder); mp3 = make_voice(s["description"], folder, s["n"])
            clips.append(make_clip(png, mp3, folder, s["n"]))
            c = db(); c.execute("INSERT INTO GeneratedContent(project_id,scene_id,image_url,audio_url,emotion) VALUES(?,?,?,?,?)", (pid, s["scene_id"], png, mp3, s["emotion"])); c.commit(); c.close()
        set_prog(pid, 92, "Assembling final video...")
        with open(os.path.join(folder, "list.txt"), "w") as f: f.write("\n".join(f"file '{os.path.basename(x)}'" for x in clips))
        run([ffmpeg(), "-y", "-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", "final.mp4"], cwd=folder)
        c = db(); c.execute("INSERT INTO Video(project_id,file_url,status) VALUES(?,?,'done')", (pid, os.path.join(folder, "final.mp4"))); c.commit(); c.close()
        set_prog(pid, 100, "Done", "done")
    except Exception as e:
        set_prog(pid, 0, f"Scene failed: {e}", "failed")

# ---------------------------------------------------------------- API
@app.get("/")
def home(): return send_from_directory(BASE, "index.html")

@app.post("/analyze")
def analyze():
    try:
        f = request.files.get("file")
        text = read_upload(f) if f and f.filename else request.form.get("script", "")
    except Exception as e: return jsonify(error=str(e)), 400
    text = text.strip()
    if len(text) < 10: return jsonify(error="Script is empty or too short. Enter a story or upload a file."), 400
    plan = finalize(apply_emotions(llm_analyze(text) or rule_analyze(text)))
    pid = save_plan(text, plan)
    return jsonify(project_id=pid, **plan)

@app.post("/predict")
def predict():
    """Live demo of the NLP model: one sentence -> softmax probability of all 16 emotions."""
    text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
    if not text: return jsonify(error="Type a sentence first."), 400
    res = emotion_model.predict_many([text], top=16) if emotion_model else None
    if not res: return jsonify(error="Emotion model not loaded. Run train_emotion.py first and keep emotion_model.keras next to app.py."), 503
    return jsonify(all=[{"emotion": e, "p": round(p, 4)} for e, p in res[0]])

@app.get("/scenes/<int:pid>")
def scenes(pid):
    p = get_plan(pid); return (jsonify(project_id=pid, **p) if p else (jsonify(error="Project not found"), 404))

@app.post("/generate/<int:pid>")
def generate(pid):
    if not get_plan(pid): return jsonify(error="Project not found"), 404
    set_prog(pid, 0, "Starting...")
    threading.Thread(target=job, args=(pid,), daemon=True).start(); return jsonify(ok=True)

@app.get("/status/<int:pid>")
def status(pid):
    c = db(); r = c.execute("SELECT status, progress, message FROM Project WHERE project_id=?", (pid,)).fetchone(); c.close()
    return jsonify(dict(r)) if r else (jsonify(error="Project not found"), 404)

@app.get("/video/<int:pid>")
def video(pid):
    p = os.path.join(OUT, str(pid), "final.mp4")
    if not os.path.exists(p): return jsonify(error="Video not ready"), 404
    return send_file(p, mimetype="video/mp4", as_attachment=request.args.get("download") == "1", download_name="emotivision.mp4")

if __name__ == "__main__":
    if emotion_model:  # load the TensorFlow model in the background so the first request is fast
        threading.Thread(target=emotion_model.is_ready, daemon=True).start()
    app.run(port=5000, debug=False)