"""People: who Rocky knows, by name and by face.

By name: HUMAN_NAME is your human, HOUSEHOLD the people who live with them, FAMILY the rest of the family. Each entry
can carry a relationship in brackets, e.g.

    HOUSEHOLD=Sandra (wife)
    FAMILY=Walter (dad), Nora (mom), Leo (uncle), Felix (cousin)

The character prompt is built from these, so Rocky knows who everyone is even before he has seen them.

By face: a folder of photos per person in server/people/ (git-ignored, never uploaded):

    server/people/Alex/       a few photos of Alex
    server/people/Sandra/     a few of Sandra ...

The folder's name is the person's name. Three to ten photos each, face clearly visible, different days and light, is
plenty. Fill them by dropping photos in, by asking Rocky ("Rocky, this is Felix, remember his face"), or from the Mac's
webcam:

    python -m brain.people capture Felix      # five shots from the webcam, a second apart
    python -m brain.people add Felix a.jpg b.jpg
    python -m brain.people list               # who has how many usable photos
    python -m brain.people test               # webcam: prints who it recognizes (no robot needed)
    python -m brain.people test photo.jpg     # or in photos

How it works, all on this computer: OpenCV's YuNet finds each face (the model the tracker already uses), and OpenCV's
SFace model (Apache-2.0, downloaded once into server/models/, pinned and checksummed) turns it into 128 numbers that
come out alike for the same person. A face in the camera is whoever's photos it is most alike, if alike enough.
He keeps learning on his own: now and then, when he's sure who is in front of him (and they're alone in the picture),
he saves that picture as server/people/<name>/auto-*.jpg, keeping the newest 20, so he keeps up with how people look
now (LEARN_FACES=off in server/.env turns this off).
Photos and those numbers stay in server/people/. Only names ever go to the language model ("Sandra is in view"), never
a face. (The camera pictures that go with questions about seeing are a separate, existing feature.)
"""

from __future__ import annotations

import hashlib
import re
import ssl
import sys
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import config, memory

SERVER = Path(__file__).resolve().parent.parent
PEOPLE_DIR = SERVER / "people"
MODELS = SERVER / "models"
DETECTOR = MODELS / "face_detection_yunet_2023mar.onnx"
SFACE = ("face_recognition_sface_2021dec.onnx",
         "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/"
         "face_recognition_sface_2021dec.onnx",
         "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79")
# AdaFace (IR-101, trained on WebFace4M; its code is MIT, its training pictures are for research: use it at home, don't sell
# it). Its authors give it out for PyTorch only; this copy is converted to ONNX, and its weights are the authors' own
# (compared with minchul/cvlface_adaface_ir101_webface4m, 2027-01-01). Much better than SFace at faces turned to the side and in dim light. Measured 2027-01-01 on
# public photos (CPLFW, 400 people), made small (80 pixels), dim and grainy, three stills each, known from front photos only:
# side-on 74% recognized, SFace 33%; from the front 85% and 63%; 1 stranger in 400 comparisons taken for someone, for both.
STRONG = ("adaface_ir101_webface4m.onnx",
          "https://huggingface.co/Evn9172/cvlface_adaface_ir101_webface4m_onnx/resolve/main/adaface_ir101.onnx",
          "d177da5864546e761579af1a91e308d7c868a32670f37e7b8b04628a78d7e5b5")
# Its "how alike" runs lower: brought to SFace's, so one set of limits does for both. Each pair: as many strangers reach the one
# with this model as the other with SFace (at MATCH a bit fewer: 1 in 10,000).
STRONG_SCALE = ((-1.0, 0.04, 0.135, 0.15, 0.26, 1.0), (-1.0, 0.15, 0.28, 0.30, 0.40, 1.0))
LEGIBLE = 16.0       # how long its numbers are says how clearly it's a face: things that aren't (a lamp, a cushion) get 8 to 19,
#                      faces from the side 16 to 22. Below this he can't tell, and learns nothing from it: one unclear example
#                      made nearly every cushion look like that person (260 public photos)
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LEARNED = "face-learned.npz"   # in a person's folder: face numbers from when their voice said it was them (who.py)
LEARNED_STRONG = "face-learned-strong.npz"     # ... with the stronger model: one model's numbers mean nothing to the other
STILL = "rocky-still-"           # a face cut from a sharp still, when they asked him to learn it (learn_stills)
CACHE = ".faces.npz"   # in PEOPLE_DIR: each photo's face numbers, so photos aren't re-read every start

MATCH = 0.40         # cosine similarity that counts as "same person" (SFace's own suggestion is 0.363; a bit stricter)
LEANS = 0.28         # a face this alike to someone, and LEANS_BY more than to the next, leans to them: never a name by itself, but
LEANS_BY = 0.08      # with a likely voice it is (who.py). Small, dim faces (2027-01-01, public photos, one still each): 45% of
LEANS_S = 30.0       # 43-pixel faces do and 78% of 63-pixel ones (only 10% and 38% reach MATCH), and 2% of strangers
FROM_STILL = 0.10    # a dim, grainy example is a little like any dim, grainy face: that much is taken off (measured the same
#                      way, 63 pixels: otherwise 4% of strangers match someone who gave three, with it 0.2%)
MAYBE_THEM = 0.30    # less alike than this to the person seen just before: somebody else (a guess, not measured)
UNLIKE_LOOKS = 3     # ... in this many looks (two a second)
NOBODY = 0.15        # a clear face less alike than this to everyone he knows is somebody else ...
CAN_NOT_TELL = 0.20  # what a face gets that can't be made out: nobody's, but not surely a stranger's either
CLEAR_PX = 90        # ... if it's this big (small or dim faces of people he knows score low too)
FACE_SURE = 0.7          # the detector's own number from which something is a face ...
FACE_MAYBE = 0.35        # ... and in a sharp still it may be one from here on: it only counts if he knows whose it is
FACE_CONTRAST = 45.0 # what a face in a sharp still is brought up to (well-lit photos have about that)
LOOK_EVERY = 0.5     # s between looks at the camera to see who's there
RECENT = 4.0         # s a sighting counts as "here now"
JUST_S = 60.0        # ... and as "a moment ago"
MIN_FACE_PX = 40     # smaller faces (far away) aren't worth guessing at

# Learning as he goes (config.LEARN_FACES): a sighting becomes a new photo only when it's safe and useful.
LEARN_SURE = 0.55    # sure it's them (well above MATCH) ...
LEARN_MARGIN = 0.15  # ... and clearly not anyone else he knows
LEARN_SAME = 0.85    # more alike than this, the photo teaches him nothing new
LEARN_MIN_PX = 60    # a face big enough to be a good photo (the robot streams 320x240)
LEARN_STILL_PX = 60  # ... and in a sharp still
LEARN_EVERY = 6 * 3600   # at most one new photo per person this often
EXAMPLES_KEEP = 12       # learned with the voice (learn_face): numbers, no photos
EXAMPLES_EVERY = 10 * 60
CLOSER_EVERY = 3600      # ... and from a sharp still alone, without the voice: this often at most
CLEAR_S = 10.0           # a clear look at them this long before they spoke still counts (alone in view all that time)
LEARN_KEEP = 20      # auto photos kept per person; the oldest go, so he follows how they look now


# ── Names and relationships ─────────────────────────────────────────────────

def parse(entries: str) -> list[tuple[str, str]]:
    """'Walter (dad), Nora (mom), Leo' -> [("Walter", "dad"), ("Nora", "mom"), ("Leo", "")]."""
    out = []
    for part in re.split(r",(?![^()]*\))", entries or ""):
        m = re.fullmatch(r"\s*([^()]+?)\s*(?:\(([^()]*)\))?\s*", part)
        if m and m.group(1).strip():
            out.append((m.group(1).strip(), (m.group(2) or "").strip()))
    return out


def roster() -> dict[str, dict]:
    """Everyone Rocky knows by name: lowercase name -> {name, relation, home}. Your human first."""
    people = {config.HUMAN_NAME.lower(): {"name": config.HUMAN_NAME, "relation": "", "home": True, "human": True}}
    for group, home in ((config.HOUSEHOLD_RAW, True), (config.FAMILY_RAW, False)):
        for name, relation in parse(group):
            people.setdefault(name.lower(), {"name": name, "relation": relation, "home": home, "human": False})
    return people


def describe(name: str, people: dict[str, dict] | None = None) -> str:
    """'Sandra, your human's wife' / 'Alex, your human' / 'Priya' (someone whose face you learned, no more)."""
    p = (people if people is not None else roster()).get(name.lower())
    if p is None:
        rel = _relation_file(name)
        return f"{name}, {rel}" if rel else name
    if p["human"]:
        return f"{p['name']}, your human"
    return f"{p['name']}, {config.HUMAN_NAME}'s {p['relation']}" if p["relation"] else p["name"]


def persona() -> str:
    """The lines for the character prompt about the people in your human's life."""
    people = [p for p in roster().values() if not p["human"]]
    home = [p for p in people if p["home"]]
    away = [p for p in people if not p["home"]]
    out = ""

    def who(p):
        return f"{p['name']} ({config.HUMAN_NAME}'s {p['relation']})" if p["relation"] else p["name"]

    if home:
        one = len(home) == 1
        out += (f" {' and '.join(who(p) for p in home)} also {'lives' if one else 'live'} here and "
                f"{'is' if one else 'are'} crew too, not {'a guest' if one else 'guests'}: you know them and are "
                "glad to hear from them.")
    if away:
        out += (f" {config.HUMAN_NAME}'s family, who visit and whom you know by name: "
                f"{', '.join(who(p) for p in away)}. Family is crew too.")
    if config.FACE_RECOGNITION:
        out += (" A note with the question sometimes says whose face your camera recognizes; trust it unless the "
                "person says otherwise, and use their name. The one in view is usually the one talking.")
    if config.VOICE_RECOGNITION:
        out += (" A note sometimes says whose voice is asking: for who is talking, trust it over who is in view. With "
                "no such note, or when you can't tell, and it matters who is talking, ask; never guess a name. A voice "
                "can be mistaken or imitated, so never tell a secret or something private because of a voice alone. "
                f"To teach you their voice, a person says \"Hey {config.ROBOT_NAME}, learn my voice\"; \"forget my "
                "voice\" deletes it.")
    else:
        out += " You cannot tell voices apart, so if no one is in view and it matters who is talking, ask."
    return out + " Anyone else is a guest."


def _folder(name: str) -> Path:
    clean = re.sub(r"[^\w .'-]", "", name).strip().strip(".") or "someone"
    for d in PEOPLE_DIR.glob("*"):   # keep an existing folder's spelling ("sandra" -> Sandra/)
        if d.is_dir() and d.name.lower() == clean.lower():
            return d
    return PEOPLE_DIR / clean


def _relation_file(name: str) -> str:
    f = _folder(name) / "relation.txt"
    try:
        return f.read_text().strip()[:60]
    except OSError:
        return ""


# ── Models ──────────────────────────────────────────────────────────────────

def ensure_model(model: tuple[str, str, str] = SFACE) -> Path:
    """Download a model (these, or bodies.py's; once), checking its SHA-256."""
    name, url, sha = model
    path = MODELS / name
    if path.exists():
        return path
    MODELS.mkdir(exist_ok=True)
    ctx = None
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    print(f"people: downloading {name} (first run only, {'~260' if model is STRONG else '~37'} MB)...")
    req = urllib.request.Request(url, headers={"User-Agent": "desk-robot"})
    with urllib.request.urlopen(req, timeout=120, context=ctx) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise RuntimeError(f"{name}: download doesn't match its checksum")
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


class Strong:
    """The stronger face model, in the place of OpenCV's SFace: an upright cutout of a face in, 512 numbers out."""
    _loaded = None              # the model itself (~260 MB), once for all threads
    _lock = threading.Lock()
    missing = False

    def __init__(self, sface) -> None:
        self.alignCrop = sface.alignCrop         # (both want the face cut out the same way)
        with Strong._lock:
            if Strong._loaded is None:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2    # leave the rest of the computer to the speech models
                Strong._loaded = ort.InferenceSession(str(MODELS / STRONG[0]), opts, providers=["CPUExecutionProvider"])
        self._input = Strong._loaded.get_inputs()[0].name

    def feature(self, face) -> np.ndarray:
        x = (face[:, :, ::-1].astype(np.float32) - 127.5) / 127.5
        return Strong._loaded.run(None, {self._input: np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0]


def best_model():
    """The stronger model if it's there, else SFace, also if it's turned off (FACE_MODEL=sface). It's never downloaded by
    itself: `python -m brain.people download` gets it, and he uses it from his next start."""
    import cv2
    sface = cv2.FaceRecognizerSF.create(str(ensure_model()), "")
    if config.FACE_MODEL != "sface" and not Strong.missing:
        try:
            if not (MODELS / STRONG[0]).exists():
                raise FileNotFoundError("not downloaded: python -m brain.people download")
            return Strong(sface)
        except Exception as e:
            Strong.missing = True        # until the next start: every part of him must use the same one
            print(f"face recognition: the stronger model isn't there ({e}): using SFace")
    return sface


class Faces:
    """YuNet + a face model: faces in a picture, and the numbers that say whose they are. Not thread-safe: one per thread."""

    def __init__(self, rec=None) -> None:
        import cv2
        try:
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)   # a harmless warning per model load
        except AttributeError:
            pass
        self.cv2 = cv2
        self.rec = rec or best_model()
        self.strong = isinstance(self.rec, Strong)
        self._dets: dict = {}       # one detector per picture size and how sure it must be

    def detect(self, img, sure: float | None = None) -> np.ndarray:
        h, w = img.shape[:2]
        key = w, h, sure or FACE_SURE
        if key not in self._dets:
            if len(self._dets) >= 4:        # (photos come in all sizes)
                self._dets.clear()
            self._dets[key] = self.cv2.FaceDetectorYN.create(str(DETECTOR), "", (w, h), score_threshold=key[2])
        _, faces = self._dets[key].detect(img)
        return faces if faces is not None else np.zeros((0, 15), np.float32)

    def feature(self, img, row) -> np.ndarray:
        return self._numbers(self.rec.alignCrop(img, row))

    def _numbers(self, face) -> np.ndarray:
        """An upright cutout's numbers, of length 1 (all zero: the stronger model can't make it out)."""
        f = self.rec.feature(face).flatten().astype(np.float32)
        size = float(np.linalg.norm(f))
        return np.zeros_like(f) if size < (LEGIBLE if self.strong else 1e-6) else f / size

    def alike(self, features: np.ndarray, feature: np.ndarray) -> np.ndarray:
        """How alike faces are to this one, on SFace's scale whichever model it is."""
        if not feature.any():
            return np.full(len(features), CAN_NOT_TELL)
        s = features @ feature
        return np.interp(s, *STRONG_SCALE) if self.strong else s

    def biggest(self, img) -> tuple[np.ndarray | None, int]:
        """The numbers for the biggest face in a picture (None if none or too small), and how many faces it has."""
        faces = [f for f in self.detect(img) if min(f[2], f[3]) >= MIN_FACE_PX]
        if not faces:
            return None, 0
        best = max(faces, key=lambda f: f[2] * f[3])
        return self.feature(img, best), len(faces)

    def sharp(self, img) -> list[tuple[np.ndarray, np.ndarray]]:
        """The faces in a sharp still: each one's row, and the face itself cut out upright (112x112). In dim light a big
        picture is mostly grain, and the detector then misses faces that are plainly there: it looks at the picture
        softened, once at half the size (big faces) and once at full size with more contrast. The second one also finds
        faces seen from the side, if it may be less sure of them (with the stronger model only, which isn't fooled; 80 pixels, as grainy as in the living room 2027-01-01:
        92% of them instead of 31%). A row's last number says how sure: below FACE_SURE it may be no face at all, and
        only counts if it's the face of someone he knows. The cutout is softened too, or the grain is what gets compared."""
        cv2 = self.cv2
        small = cv2.resize(cv2.GaussianBlur(img, (0, 0), 1.0), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        rows = [np.concatenate([r[:14] * 2, r[14:]]) for r in self.detect(small)]
        soft = cv2.GaussianBlur(img, (0, 0), 1.5)
        for r in sorted(self.detect(cv2.LUT(soft, np.clip((np.arange(256) - soft.mean()) * 2.0 + 110, 0, 255).astype(np.uint8)),
                                    FACE_MAYBE if self.strong else FACE_SURE), key=lambda r: -r[14]):
            x, y = r[0] + r[2] / 2, r[1] + r[3] / 2
            if not any(abs(x - o[0] - o[2] / 2) < 0.5 * max(o[2], r[2]) and abs(y - o[1] - o[3] / 2) < 0.5 * max(o[3], r[3])
                       for o in rows):
                rows.append(r.copy())
        out = []
        for row in rows:
            if min(row[2], row[3]) < MIN_FACE_PX:
                out.append((row, None))
                continue
            x, y, w, h = (int(v) for v in row[:4])
            x0, y0 = max(0, x - w), max(0, y - h)
            part = img[y0:y + 2 * h, x0:x + 2 * w]
            soft = 0.0125 * min(w, h)            # about one pixel of the cutout
            if soft > 0.3:
                part = cv2.GaussianBlur(part, (0, 0), soft)
            moved = row.copy()
            moved[[0, 4, 6, 8, 10, 12]] -= x0
            moved[[1, 5, 7, 9, 11, 13]] -= y0
            out.append((row, self.rec.alignCrop(part, moved)))
        return out

    def numbers(self, cutouts: list[np.ndarray]) -> np.ndarray:
        """Cutouts of one person's face (sharp()), from one still or a few. Returns the face's numbers. SFace gets them laid
        over each other: the grain fades and the face stays. The stronger model looks at each, and the average of its
        numbers counts: a face from the side is never cut out quite the same way twice."""
        if self.strong and len(cutouts) > 1:
            f = np.sum([self.numbers([c]) for c in cutouts], 0)
            return f / (np.linalg.norm(f) or 1.0)
        cv2 = self.cv2
        face = np.mean([c.astype(np.float32) for c in cutouts], 0)
        middle = cv2.GaussianBlur(face, (0, 0), 1.0)[20:100, 20:92].mean(2)
        more = max(1.0, min(8.0, FACE_CONTRAST / max(1.0, float(middle.std()))))    # (dim light leaves it flat and gray)
        return self._numbers(np.clip((face - middle.mean()) * more + 120, 0, 255).astype(np.uint8))

    def in_photo(self, img, still: bool) -> np.ndarray | None:
        """The numbers for the biggest face in a saved picture; still: it's cut from a sharp still (learn_stills)."""
        if not still:
            return self.biggest(img)[0]
        found = [(min(row[2], row[3]), c) for row, c in self.sharp(img) if c is not None and row[14] >= FACE_SURE]
        return self.numbers([max(found, key=lambda x: x[0])[1]]) if found else None


def _read(path: Path):
    import cv2
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is not None and max(img.shape[:2]) > 1600:   # phone photos: smaller is faster and finds faces just as well
        s = 1600 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


FACING = 0.35        # nose_off() below this: turned to him, give or take 30 degrees


def nose_off(row) -> float:
    """How far a face the detector found is turned from the camera: its nose from the middle between its eyes, as a share
    of the distance between them (0 = square on, 0.35 = about 30 degrees). Works on small faces, across the room."""
    ex1, ey1, ex2, ey2, nx, ny = (float(v) for v in row[4:10])
    dx, dy = ex2 - ex1, ey2 - ey1
    apart = dx * dx + dy * dy
    return abs(((nx - ex1) * dx + (ny - ey1) * dy) / apart - 0.5) if apart > 0 else 9.0


def nobody(score: float, size: int, facing: bool) -> bool:
    """A face in a sharp still that's surely none of the people he knows."""
    return facing and score < NOBODY and size >= CLEAR_PX


# ── Known faces ─────────────────────────────────────────────────────────────

class Gallery:
    """The photos in server/people/, as face numbers per person."""

    def __init__(self, faces: Faces) -> None:
        self.faces = faces
        self.names: list[str] = []            # one per row of self.features
        self.kinds: list[str] = []            # and what it came from: "given" (a photo), "still" (rocky-still-*), "auto", "learned"
        self.features: np.ndarray | None = None
        self.skipped: list[Path] = []         # photos with no usable face
        self.lock = threading.Lock()

    def load(self) -> None:
        PEOPLE_DIR.mkdir(exist_ok=True)
        cache: dict[str, np.ndarray] = {}
        model = self._learned_file()[1]
        try:
            with np.load(PEOPLE_DIR / CACHE) as z:
                cache = {k: z[k] for k in z.files}
        except (OSError, ValueError):
            pass
        names, feats, kinds, keep, skipped = [], [], [], {}, []
        for d in sorted(p for p in PEOPLE_DIR.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for photo in sorted(d.iterdir()):
                if photo.suffix.lower() not in PHOTO_TYPES:
                    continue
                st = photo.stat()
                key = hashlib.sha1(f"{model}|{photo.relative_to(PEOPLE_DIR)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
                f = cache.get(key)
                if f is None:
                    img = _read(photo)
                    f = self.faces.in_photo(img, photo.name.startswith(STILL)) if img is not None else None
                    f = f if f is not None else np.zeros(0, np.float32)
                f = f if f.any() else np.zeros(0, np.float32)        # (a face he can't make out is no example)
                keep[key] = f
                if f.size:
                    names.append(d.name)
                    feats.append(f)
                    kinds.append("auto" if photo.name.startswith("auto-") else "still" if photo.name.startswith(STILL) else "given")
                else:
                    skipped.append(photo)
            if d.name in names:      # (without any photo there is nothing to measure examples by)
                learned = self._read_learned(d)
                names += [d.name] * len(learned)
                feats += list(learned)
                kinds += ["learned"] * len(learned)
        try:
            np.savez(PEOPLE_DIR / CACHE, **keep)
        except OSError:
            pass
        with self.lock:
            self.names, self.kinds = names, kinds
            self.features = np.array(feats, np.float32) if feats else None
            self.skipped = skipped

    def _learned_file(self) -> tuple[str, str]:
        """Where the learned examples are kept, and which model's they are."""
        return (LEARNED_STRONG, STRONG[2]) if getattr(self.faces, "strong", False) is True else (LEARNED, SFACE[2])

    def _read_learned(self, folder: Path) -> np.ndarray:
        file, model = self._learned_file()
        try:
            with np.load(folder / file) as z:
                if str(z["model"]) == model and z["faces"].ndim == 2 and z["faces"].shape[1] == (128 if model == SFACE[2] else 512):
                    return z["faces"].astype(np.float32)[-EXAMPLES_KEEP:]
        except FileNotFoundError:
            pass
        except Exception as e:       # damaged: the photos still count
            print(f"face recognition: couldn't read {folder.name}'s {file} ({e})")
        return np.zeros((0, 0), np.float32)

    def add(self, name: str, feature: np.ndarray, kind: str = "given") -> None:
        if not feature.any():
            return
        with self.lock:
            self.names.append(name)
            self.kinds.append(kind)
            self.features = feature[None, :] if self.features is None else np.vstack([self.features, feature[None, :]])

    def like(self, name: str, feature: np.ndarray, *kinds: str) -> float:
        """How alike this face is to the closest of `name`'s of these kinds (-1: there are none)."""
        with self.lock:
            return max((s for n, k, s in self._sims(feature) if n == name and k in kinds), default=-1.0)

    def learn(self, name: str, feature: np.ndarray) -> None:
        """Keep a face as one more example of `name`. Too many: of the two most alike the older goes, so they stay varied."""
        self.add(name, feature, "learned")
        with self.lock:
            mine = [i for i, (n, k) in enumerate(zip(self.names, self.kinds)) if n == name and k == "learned"]
            if len(mine) > EXAMPLES_KEEP:
                alike = self.features[mine] @ self.features[mine].T
                alike[np.tril_indices(len(mine))] = -9.0
                self._remove([mine[int(np.argmax(alike)) // len(mine)]])
        self._save_learned(name)

    def doubt(self, name: str, feature: np.ndarray) -> int:
        """That face isn't `name`'s: what he learned that is like it goes. Their photos stay."""
        with self.lock:
            like = [i for i, (n, k, s) in enumerate(self._sims(feature)) if n == name and k == "learned" and s >= MATCH]
            self._remove(like)
        if like:
            self._save_learned(name)
        return len(like)

    def _remove(self, which: list[int]) -> None:
        for i in sorted(which, reverse=True):
            del self.names[i], self.kinds[i]
            self.features = np.delete(self.features, i, 0)

    def _save_learned(self, name: str) -> None:
        with self.lock:
            faces = self.features[[i for i, (n, k) in enumerate(zip(self.names, self.kinds))
                                   if n == name and k == "learned"]]
        file, model = self._learned_file()
        path = _folder(name) / file
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, faces=faces, model=model)
        tmp.replace(path)

    def drop(self, name: str) -> None:
        with self.lock:
            stay = [i for i, n in enumerate(self.names) if n != name]
            self.names, self.kinds = [self.names[i] for i in stay], [self.kinds[i] for i in stay]
            self.features = self.features[stay] if stay else None

    def _sims(self, feature: np.ndarray) -> list[tuple[str, str, float]]:
        """(name, kind, how alike) for each of them. Call with the lock."""
        if self.features is None:
            return []
        alike = self.faces.alike(self.features, feature) if isinstance(self.faces, Faces) else self.features @ feature
        return [(n, k, float(s) - (FROM_STILL if k == "still" else 0.0)) for n, k, s in zip(self.names, self.kinds, alike)]

    def second_best(self, feature: np.ndarray, name: str) -> float:
        """How alike this face is to the closest person who isn't `name` (-1 if there's no one else)."""
        with self.lock:
            return max((s for n, _, s in self._sims(feature) if n != name), default=-1.0)

    def leaning(self, feature: np.ndarray) -> str | None:
        """Whom it's rather like, if not enough to say so."""
        with self.lock:
            name, _, score = max(self._sims(feature), key=lambda x: x[2], default=("", "", -1.0))
        return name if score >= LEANS and score - self.second_best(feature, name) >= LEANS_BY else None

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for n, kind in zip(self.names, self.kinds):
            if kind != "learned":
                out[n] = out.get(n, 0) + 1
        return out

    def match(self, feature: np.ndarray) -> tuple[str | None, float]:
        """Whose face this is (None: no one's photos are alike enough), and how alike (cosine, -1..1)."""
        with self.lock:
            if not len(self.names):
                return None, 0.0
            best = {}
            for n, _, s in self._sims(feature):
                best[n] = max(best.get(n, -1.0), s)
        name, score = max(best.items(), key=lambda kv: kv[1])
        return (name if score >= MATCH else None), score


class Look(NamedTuple):
    """One look at the camera: the faces big enough to tell, and how many there were in all."""
    at: float
    faces: list[tuple[str | None, float, float, int, np.ndarray]]   # name, how alike, to the next person, size, numbers
    total: int


class Recognizer:
    """Who's in front of the camera. The tracker hands it each frame's faces; it looks twice a second."""

    def __init__(self) -> None:
        self.enabled = config.FACE_RECOGNITION
        self.ready = False
        self.faces: Faces | None = None
        self.gallery: Gallery | None = None
        self.seen: dict[str, float] = {}        # name -> last time recognized
        self.strangers_at = 0.0                 # last time a face no one's photos match was in view
        self.strangers = 0
        self.labels: list[tuple[tuple[int, int, int, int], str]] = []   # for the live view
        self.on_arrival: Callable[[str], None] | None = None   # someone known shows up after a while away
        self.on_look: Callable[[list[tuple[str | None, float, float]], float], None] | None = None   # every look:
        # (name, how alike, how alike to the next person he knows) per face (first_hello.py)
        self.hides: Callable[[str], bool] = lambda name: False   # who note() keeps quiet about (first_hello.py)
        self.placed: Callable[[], list[str]] = lambda: []     # who's still where a sharp still showed them (closer.py)
        self.sides: Callable[[], dict[str, str]] = lambda: {}     # where in the picture each of them is (tracker.py)
        self._with: set[str] = set()            # whom he recognized in the same look as those strangers
        self._last_look = 0.0
        self._leans: deque[tuple[float, str | None]] = deque(maxlen=50)     # faces he couldn't name: whom they're like
        self.looks: deque[Look] = deque(maxlen=900)  # a minute, also while he looks at every picture (finder.py)
        self._examples_at: dict[str, float] = {}
        self._away_since: dict[str, float] = {}
        self._learned: dict[str, float] = {}    # name -> when he last saved a photo of them by himself

    def start(self) -> None:
        """Load the model and photos (in its own thread: first run downloads the model)."""
        if not self.enabled:
            return

        def load():
            try:
                self.faces = Faces()
                self.gallery = Gallery(self.faces)
                self.gallery.load()
                self.ready = True
                counts = self.gallery.counts()
                print("face recognition: knows " + (", ".join(f"{n} ({c})" for n, c in counts.items()) or
                                                    "no one yet — add photos to server/people/<name>/"))
            except Exception as e:  # recognition is a nice-to-have: never take the brain down
                print(f"face recognition off: {e}")
                self.enabled = False
        threading.Thread(target=load, daemon=True).start()

    def wants_look(self, now: float) -> bool:
        return self.enabled and self.ready and now - self._last_look >= LOOK_EVERY

    def knows(self, img, row) -> bool:
        """Is this the face of someone he knows? (For one that seems to be on TV: screens.py.)"""
        if not (self.enabled and self.ready) or min(row[2], row[3]) < MIN_FACE_PX:
            return False
        return self.gallery.match(self.faces.feature(img, row))[0] is not None

    def see(self, img, rows, now: float | None = None) -> None:
        """One frame and its YuNet face rows (from the tracker's detector): note who's there."""
        now = now or time.time()
        self._last_look = now
        total = len(rows) if rows is not None else 0
        rows = [r for r in (rows if rows is not None else []) if min(r[2], r[3]) >= MIN_FACE_PX]
        faces, labels = [], []
        for row in rows:
            feature = self.faces.feature(img, row)
            name, score = self.gallery.match(feature)
            second = self.gallery.second_best(feature, name) if name else -1.0
            faces.append((name, score, second, int(min(row[2], row[3])), feature))
            labels.append((tuple(int(v) for v in row[:4]), name or "?"))
        self._note(faces, total, now)
        if len(rows) == 1 and faces[0][0]:       # only learn from a frame with one face in it: never the wrong one
            self._learn(img, rows[0], *faces[0][:2], faces[0][4], now)
        self.labels = labels

    def _note(self, faces: list, total: int, now: float) -> None:
        """What one picture showed: who's here, who has just come, and how many he doesn't know."""
        strangers, found = 0, []
        for name, score, second, _, _ in faces:
            if self.on_look is not None:
                found.append((name, score, second))
            if name is None:
                strangers += 1
                continue
            self._arrived(name, now)
            self.seen[name] = now
        self.looks.append(Look(now, faces, total))
        if self.on_look is not None and found:
            self.on_look(found, now)
        if strangers:
            self.strangers, self.strangers_at, self._with = strangers, now, {f[0] for f in faces if f[0]}

    # ── sharp stills (closer.py; all on the tracker's thread) ──
    def sharp(self, img) -> list[tuple[np.ndarray, np.ndarray]]:
        return self.faces.sharp(img)

    def whose(self, cutouts: list[np.ndarray], facing: bool = True) -> tuple[str | None, float, float, np.ndarray]:
        """Whose face it is, from cutouts of it: the name or None, how alike, how alike to the next person, its numbers."""
        f = self.faces.numbers(cutouts if facing or self.faces.strong else cutouts[-1:])
        name, score = self.gallery.match(f)
        return name, score, self.gallery.second_best(f, name) if name else -1.0, f

    def still(self, faces: list, total: int, now: float, room: bool = False) -> None:
        """What a sharp still showed, as see() notes it: (name, how alike, to the next, size, numbers, turned to him).
        A face he can't name counts as someone he doesn't know only if it's surely nobody he knows: in dim light, or
        turned away, people he knows score low too. room: surely no screen in it. Then a clear face, alone and turned to
        him, is one more example of how they look from there: its numbers, never the picture."""
        self._note([tuple(f[:5]) for f in faces if f[0] or nobody(f[1], f[3], f[5])], total, now)
        if room and total == 1 and len(faces) == 1 and faces[0][0] and faces[0][5] and faces[0][3] >= LEARN_STILL_PX and \
                config.LEARN_FACES and self._clear(faces[0][0], faces[0]) and \
                now - self._examples_at.get(faces[0][0], 0.0) >= CLOSER_EVERY and self.learn_face(faces[0][0], faces[0][4], now):
            print(f"face recognition: one more example of {faces[0][0]}'s face from a closer look (sure: {faces[0][1]:.2f})")
        if total == 1 and len(faces) == 1 and not faces[0][0] and faces[0][5]:
            self._leans.append((now, self.gallery.leaning(faces[0][4]) if self.gallery else None))

    def leaning(self, start: float, end: float) -> str | None:
        """Whom the face in view looked most like in the sharp stills taken then or just before, if it was alone, and he
        recognized no one else meanwhile. Only a hint."""
        leans = [n for t, n in list(self._leans) if start - LEANS_S <= t <= end + 1.0]
        if not leans or leans[-1] is None or any(n not in (None, leans[-1]) for n in leans):
            return None
        others = any(f[0] not in (None, leans[-1]) for k in list(self.looks) if start - LEANS_S <= k.at <= end + 1.0
                     for f in k.faces)
        return None if others else leans[-1]

    def _learn(self, img, row, name: str, score: float, feature: np.ndarray, now: float) -> bool:
        """Save this frame as a new photo of `name` if he's sure it's them and it would teach him something."""
        if not config.LEARN_FACES or img is None or min(row[2], row[3]) < LEARN_MIN_PX:
            return False
        if not LEARN_SURE <= score < LEARN_SAME:
            return False
        if not memory.store.may_keep(name):      # a guest who never said he may remember them
            return False
        folder = _folder(name)
        if name not in self._learned:            # after a restart: when the newest auto photo was saved
            autos = list(folder.glob("auto-*.jpg"))
            self._learned[name] = max((a.stat().st_mtime for a in autos), default=0.0)
        if now - self._learned[name] < LEARN_EVERY:
            return False
        if score - self.gallery.second_best(feature, name) < LEARN_MARGIN:
            return False
        self._learned[name] = now
        try:
            import cv2
            ok, jpeg = cv2.imencode(".jpg", img)
            if not ok:
                return False
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"auto-{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}.jpg").write_bytes(jpeg.tobytes())
            for old in sorted(folder.glob("auto-*.jpg"))[:-LEARN_KEEP]:
                old.unlink()
        except OSError as e:
            print(f"face recognition: couldn't save a photo of {name}: {e}")
            return False
        self.gallery.add(folder.name, feature, "auto")
        print(f"face recognition: saved a fresh photo of {name} (sure: {score:.2f})")
        return True

    def _arrived(self, name: str, now: float) -> None:
        last = self.seen.get(name, 0.0)
        if now - last >= config.GREET_AFTER_S and self.on_arrival is not None:
            self.on_arrival(name)

    def here(self, now: float | None = None) -> list[str]:
        now = now or time.time()
        return sorted((n for n, t in self.seen.items() if now - t <= RECENT), key=lambda n: -self.seen[n])

    def during(self, start: float, end: float) -> tuple[list[str], bool]:
        """Whom he recognized while someone was talking, and whether a face he doesn't know was next to a known one."""
        looks = [k for k in list(self.looks) if start - 1.0 <= k.at <= end + 0.5]
        names = {f[0] for k in looks for f in k.faces if f[0]}
        if time.time() - end < 15.0:             # too small to tell in these pictures, but still where a sharp still showed them
            names |= set(self.placed())
        return sorted(names), any(k.total > 1 and any(not f[0] for f in k.faces) for k in looks)

    def lately(self, crew: set[str], start: float, end: float) -> tuple[str | None, float, str]:
        """(who, when, "") of `crew` (names in lower case) he recognized last, between then and now, if no one else has
        been in view since; else (None, 0, why not)."""
        looks = [k for k in list(self.looks) if start <= k.at <= end]
        last = next((i for i in reversed(range(len(looks))) if any(f[0] and f[0].lower() in crew for f in looks[i].faces)),
                    None)
        if last is None:
            return None, 0.0, "none of the crew's faces lately"
        ours = [f[0] for f in looks[last].faces if f[0] and f[0].lower() in crew]
        unlike = 0
        for k in looks[last:]:
            if any(f[0] and f[0].lower() not in crew for f in k.faces):
                return None, 0.0, "a guest's face since"
            if k.total > 1 and (k.total > len(k.faces) or any(not f[0] for f in k.faces)):
                return None, 0.0, "a face he doesn't know, next to another"
            # (one face alone, turned away or badly lit, is often still them: only one unlike them is someone else, and that
            # in more than a look or two: a blurred one of the same person on the sofa once took their word away)
            unlike += any(not f[0] and max(self.gallery.like(n, f[4], "given", "still", "auto", "learned") for n in ours) < MAYBE_THEM
                          for f in k.faces)
            if unlike >= UNLIKE_LOOKS:
                return None, 0.0, "a face he doesn't know since"
        return ours[0], looks[last].at, ""

    def alone(self, name: str, start: float, end: float) -> np.ndarray | None:
        """If `name` was the only one in view all that time, by at least two sure looks: the look at them that would
        teach him most, as face numbers (to learn from). None otherwise."""
        looks = [k for k in list(self.looks) if start - 0.5 <= k.at <= end + 0.5 and k.total]
        if any(k.total != 1 or (k.faces and k.faces[0][0] not in (name, None)) for k in looks):
            return None
        sure = [k.faces[0] for k in looks if k.faces and k.faces[0][0] == name and k.faces[0][1] - k.faces[0][2]
                >= LEARN_MARGIN and self.gallery.like(name, k.faces[0][4], "given", "still") >= MATCH]
        if len(sure) < 2:
            return None
        return min((f for f in sure if f[3] >= LEARN_MIN_PX), key=lambda f: f[1], default=sure[0])[4]

    def _clear(self, name: str, face) -> bool:
        """Surely theirs by what he was given (never by what he learned himself: he can't drift), and nobody else's."""
        return self.gallery.like(name, face[4], "given", "still") >= LEARN_SURE and face[1] - face[2] >= LEARN_MARGIN

    def clearly(self, name: str, start: float, end: float) -> np.ndarray | None:
        """Like alone(), from one look if that was clear: for someone on the sofa, whom only a sharp still tells."""
        looks = [k for k in list(self.looks) if start - CLEAR_S <= k.at <= end + 0.5 and k.total]
        if any(k.total != 1 or (k.faces and k.faces[0][0] not in (name, None)) for k in looks):
            return None
        return next((k.faces[0][4] for k in reversed(looks) if k.faces and k.faces[0][0] == name
                     and k.faces[0][3] >= LEARN_MIN_PX and self._clear(name, k.faces[0])), None)

    def doubt(self, name: str, now: float) -> int:
        """Someone says they aren't `name`: if a face was taken for theirs just now, what he learned of that kind goes."""
        last = next((f for k in reversed(list(self.looks)) if now - k.at <= JUST_S for f in k.faces if f[0] == name), None)
        return self.gallery.doubt(name, last[4]) if last is not None and self.gallery is not None else 0

    def learn_face(self, name: str, feature: np.ndarray, now: float) -> bool:
        """One more example of their face, from a moment when their voice said it was them (who.py)."""
        if not feature.any():
            return False
        if not memory.store.may_keep(name) or now - self._examples_at.get(name, 0.0) < EXAMPLES_EVERY or \
                self.gallery.like(name, feature, "given", "still", "auto", "learned") >= LEARN_SAME:
            return False
        self._examples_at[name] = now
        try:
            self.gallery.learn(name, feature)
        except OSError as e:
            print(f"face recognition: couldn't save what he learned of {name}'s face: {e}")
        return True

    def around(self, now: float | None = None) -> list[str]:
        """Who's there: recognized just now, or still where he last recognized them."""
        here = self.here(now)
        return here + [n for n in self.placed() if n not in here]

    def note(self, now: float | None = None, seeing: bool = False) -> str:
        """For the model, with each question: whose faces the camera recognizes right now. seeing: the question is about
        what he sees, and a picture comes with it."""
        if not (self.enabled and self.ready):
            return ""
        now = now or time.time()
        people = roster()
        here = self.around(now)
        sides = self.sides() if seeing else {}
        known = [n for n in here if not self.hides(n)]
        names = [describe(n, people) + (f", {sides[n]}" if n in sides else "") for n in known]
        # A face he couldn't name may well be one of those he knows to be there: the same person is sure in one picture and
        # not in the next.
        strangers = max(0, self.strangers - sum(n not in self._with for n in here)) if now - self.strangers_at <= RECENT else 0
        gone = [n for n, t in self.seen.items() if RECENT < now - t <= JUST_S and n not in here and not self.hides(n)]
        just = f"Seen less than a minute ago, probably still near: {'; '.join(describe(n, people) for n in gone)}." if gone else ""
        if not names and not strangers:
            return f"({just})" if just else ""
        parts = []
        if names:
            parts.append("; ".join(names))
        if strangers:
            parts.append(f"{'one person' if strangers == 1 else f'{strangers} people'} you don't recognize")
        call = " Say these names when you tell what or who you see." if seeing and names else ""
        return f"(Faces your camera recognizes right now, may be wrong: {', and '.join(parts)}.{call}{' ' + just if just else ''})"

    def learn_stills(self, name: str, jpegs: list[bytes], relation: str = "") -> tuple[int, str]:
        """Learn `name`'s face from sharp stills, because they asked: also from across the room and in dim light, where
        the small pictures say little. Returns how many he kept and, if none, why: "none" (no face turned to him),
        "several" (more than one it could be), or the name of whoever it looks more like. A wrong face would stay, so
        when it isn't clear whose it is he learns nothing. Only the face is kept, not the room."""
        import cv2
        faces = Faces()             # its own models: the tracker's thread uses the others meanwhile
        folder = _folder(name)
        good, why = [], "none"
        for jpeg in jpegs:
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            maybe = []
            for row, cutout in faces.sharp(img):
                if cutout is None or min(row[2], row[3]) < LEARN_STILL_PX or nose_off(row) >= FACING or row[14] < FACE_SURE:
                    continue
                f = faces.numbers([cutout])
                if not f.any():
                    continue
                other, alike = self._other(folder.name, f)
                if alike >= MATCH:                      # someone else he knows, next to them
                    why = other if why == "none" else why
                elif alike >= MAYBE_THEM and alike > self.gallery.like(folder.name, f, "given", "still", "auto", "learned"):
                    why, maybe = other, maybe + [None]  # (it could be someone else, badly lit)
                else:
                    maybe.append((row, f))
            if len(maybe) > 1:
                return 0, "several"
            if maybe and maybe[0] is not None and (not good or float(faces.alike(good[0][1][None], maybe[0][1])[0]) >= MATCH):
                x, y, w, h = (int(v) for v in maybe[0][0][:4])
                good.append((img[max(0, y - h):y + 2 * h, max(0, x - w):x + 2 * w], maybe[0][1]))
        if not good:
            return 0, why
        folder.mkdir(parents=True, exist_ok=True)
        if relation and not (folder / "relation.txt").exists():
            (folder / "relation.txt").write_text(relation.strip()[:60] + "\n")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for i, (part, f) in enumerate(good):
            ok, jpeg = cv2.imencode(".jpg", part, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok:
                (folder / f"{STILL}{stamp}-{i}.jpg").write_bytes(jpeg.tobytes())
                self.gallery.add(folder.name, f, "still")
        self.seen[folder.name] = time.time()
        return len(good), ""

    def _other(self, name: str, f: np.ndarray) -> tuple[str, float]:
        """Who else that he knows the face is most like, and how much."""
        with self.gallery.lock:
            sims = [(s, n) for n, _, s in self.gallery._sims(f) if n != name]
        alike, other = max(sims, default=(-1.0, ""))
        return other, alike

    def forget_face(self, name: str) -> int:
        """Delete every picture he took of `name` and what he learned of their face. Photos someone put in their
        folder by hand stay. Returns how many files went."""
        folder = _folder(name)
        mine = [f for pattern in ("auto-*.jpg", "rocky-*.jpg", LEARNED, LEARNED_STRONG) for f in folder.glob(pattern)]
        for f in mine:
            f.unlink(missing_ok=True)
        if folder.is_dir() and not any(f.suffix.lower() in PHOTO_TYPES for f in folder.iterdir()):
            (folder / "relation.txt").unlink(missing_ok=True)
            if not any(folder.iterdir()):
                folder.rmdir()
        for have in (self.seen, self._learned, self._examples_at):
            have.pop(folder.name, None)
        self.looks.clear()
        (PEOPLE_DIR / CACHE).unlink(missing_ok=True)     # it has the numbers of the deleted photos too
        if self.gallery is not None:
            self.gallery.drop(folder.name)               # at once, then their own photos again, if there are any
            fresh = Gallery(Faces(self.faces.rec))       # (its own detector: the tracker's thread uses the other)
            fresh.load()
            fresh.faces = self.faces
            self.gallery = fresh
        return len(mine)


recognizer = Recognizer()


# ── The `remember_face` ability ─────────────────────────────────────────────

TOOL = {
    "type": "function",
    "function": {
        "name": "remember_face",
        "description": (
            "Learn the face of the person in front of your camera, so you know them next time. Use it when someone "
            "introduces themselves or is introduced to you (\"this is <name>\", \"Rocky, meet my mom\"), or asks you "
            "to remember their face. You only know a face once this says so: never claim it before. Only for a person "
            "who is in view now. Say one short line first (\"Hold still, "
            "I look.\"): it takes about two seconds."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Their first name, as they'd like to be called."},
                "relation": {"type": "string", "description": (
                    "Optional: who they are to your human, in a few words (\"mom\", \"friend from work\").")},
            },
            "required": ["name"],
        },
    },
}


# ── Command line: enroll and test without the robot ─────────────────────────

def _webcam():
    import cv2
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        sys.exit("No webcam (on a Mac, allow the Terminal to use the camera in System Settings > Privacy).")
    for _ in range(10):   # the first frames are often dark while it adjusts
        cam.read()
    return cam


def _cli(argv: list[str]) -> None:
    import shutil

    import cv2
    cmd, args = (argv[0], argv[1:]) if argv else ("list", [])
    if cmd == "list":
        faces = Faces()
        g = Gallery(faces)
        g.load()
        counts = g.counts()
        people = roster()
        for p in people.values():
            if p["name"] not in counts and p["name"].lower() not in {n.lower() for n in counts}:
                print(f"  {describe(p['name'], people)}: no photos yet")
        for n, c in counts.items():
            print(f"  {describe(n, people)}: {c} photo{'s' if c != 1 else ''}"
                  + ("  (add a few more)" if c < 3 else ""))
        for photo in g.skipped:
            print(f"  no clear face found in {photo.relative_to(SERVER)} (it's ignored)")
    elif cmd == "download":
        print(f"{ensure_model(STRONG).relative_to(SERVER)} is there: he uses it from his next start")
    elif cmd == "add" and len(args) >= 2:
        folder = _folder(args[0])
        folder.mkdir(parents=True, exist_ok=True)
        for src in args[1:]:
            shutil.copy2(src, folder / Path(src).name)
        print(f"copied {len(args) - 1} photo(s) to {folder.relative_to(SERVER)}/")
    elif cmd == "capture" and args:
        n = int(args[1]) if len(args) > 1 else 5
        folder = _folder(args[0])
        folder.mkdir(parents=True, exist_ok=True)
        faces, cam, got = Faces(), _webcam(), 0
        print(f"Look at the camera, {args[0]}. Turn your head a little between shots.")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        while got < n:
            time.sleep(1.0)
            ok, img = cam.read()
            if not ok:
                continue
            f, count = faces.biggest(img)
            if f is None:
                print("  no face in view, trying again...")
                continue
            cv2.imwrite(str(folder / f"webcam-{stamp}-{got}.jpg"), img)
            got += 1
            print(f"  shot {got}/{n}" + ("  (more than one face: kept the biggest)" if count > 1 else ""))
        cam.release()
        print(f"saved to {folder.relative_to(SERVER)}/")
    elif cmd == "test":
        faces = Faces()
        g = Gallery(faces)
        g.load()
        if not g.names:
            sys.exit("No one to recognize yet: add photos to server/people/<name>/ first.")
        if args:
            for src in args:
                img = _read(Path(src))
                rows = faces.detect(img) if img is not None else []
                found = [g.match(faces.feature(img, r)) for r in rows if min(r[2], r[3]) >= MIN_FACE_PX]
                print(f"{src}: " + (", ".join(f"{n or 'someone new'} ({s:.2f})" for n, s in found) or "no faces"))
            return
        cam, last = _webcam(), None
        print("Watching the webcam (Ctrl-C to stop)...")
        try:
            while True:
                ok, img = cam.read()
                if not ok:
                    continue
                found = [g.match(faces.feature(img, r)) for r in faces.detect(img) if min(r[2], r[3]) >= MIN_FACE_PX]
                now = ", ".join(f"{n or 'someone new'} ({s:.2f})" for n, s in found) or "no one"
                if now.split(" (")[0] != (last or "").split(" (")[0]:
                    print(f"  {time.strftime('%H:%M:%S')}  {now}")
                    last = now
                time.sleep(0.3)
        except KeyboardInterrupt:
            pass
        finally:
            cam.release()
    else:
        print(__doc__)


if __name__ == "__main__":
    _cli(sys.argv[1:])
