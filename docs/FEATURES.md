# Feature versions, mirroring and the dominant hand

This extends **section 6 of the data collector's README** (the landmark contract). Everything in 6.1–6.6
still holds. This file says what the trainer stores per frame, how the model input of each feature
version is built from it, and how the browser app handles left-handed users.

Every exported model has a `preprocess.json`. Its `feature_version` and `handedness` fields say which
of the steps below the browser app must use. `tests/test_features.py` runs the JavaScript at the end of
this file and checks that it gives the same numbers as the trainer.

---

## 1. The stored frame: 136 values ("rich")

| Index | Content |
|---|---|
| 0 – 127 | The 128-value frame of README 6.2 / 6.3, unchanged |
| 128 – 130 | **Left wrist, raw**: landmark 0 as `(x · W/H, y, z · W/H)` (the 6.3 aspect correction, **before** the wrist is subtracted) |
| 131 – 133 | **Right wrist, raw** (same) |
| 134 | **Left hand size**: the 3D distance landmark 0 → landmark 9 in the same coordinates (the divisor of 6.3) |
| 135 | **Right hand size** |

- A missing hand: its wrist and size are 0, like its 63 values and its flag.
- The hand in each slot is the same one 6.2 chose (by label; a shared label goes to the higher score).
- **Sign window (6.4)** is unchanged.
- **Resampling to 32 frames (6.5)** treats a hand's 4 extra values like its 63 values: they are
  interpolated when that hand is present in both neighbouring frames, otherwise copied from the
  nearest frame.

Samples are stored **as recorded**. A left-handed signer's sample is not flipped when stored (README 6.1).

## 2. Model input per feature version

### v1: 128 values per frame
Values 0–127 of the stored frame. This is exactly README section 6.

### v2: 137 values per frame
v1, plus 9 values that say **where the hands move**. They are computed on the 32 resampled frames of
one sign window:

| Index | Content |
|---|---|
| 0 – 127 | v1 |
| 128 – 130 | **Left hand movement**: `(wrist_t − wrist_first) / size`, in every frame `t` where the Left hand is present. `wrist_first` is the Left wrist in the **first frame of the window where the Left hand is present**. `size` is the **median** Left hand size over the frames where it is present (an even count averages the two middle values). If `size ≤ 1e-6`, don't divide. Frames without the Left hand: 0. |
| 131 – 133 | **Right hand movement**: the same for the Right hand |
| 134 – 136 | **Hands apart**: `(Right wrist − Left wrist) / ((size_L + size_R) / 2)` in frames where **both** hands are present; 0 otherwise |

Because every movement value is divided by the hand's own size, it doesn't depend on how far the signer
stands from the camera. Because it is relative to the first wrist position, it doesn't depend on where in
the picture the signer stands.

## 3. Mirroring (a left-handed version of a sample)

On any of the three layouts (128, 136 or 137 values per frame):

1. Negate every **x**: the 21 x values of each hand (indices `0, 3, …, 60` and `64, 67, …, 124`), and
   the x of the raw wrists / movements (128 and 131).
2. **Swap the Left and Right parts**: values 0–63 ↔ 64–127 (the flags move with their hand), 128–130 ↔
   131–133, and in the 136 layout 134 ↔ 135.
3. In the 137 layout, the hands-apart vector becomes `(x, −y, −z)` of the old one: the swap turns
   `R − L` into `L − R`, and step 1 negated its x.

Mirroring twice gives back the original. The raw wrist positions are only ever used as differences, so
negating x is the mirror image.

## 4. The dominant hand (canonical form)

The models are trained on **right-dominant** signing. A left-handed person signs the mirror image, so
before the model sees a sign:

```
if the user's hand is "left": frames = mirror(frames)        // on the 32 x 136 window, before building v1/v2
```

The hand comes from the app's **Hand** setting: Right, Left or **Auto**. Auto decides per sign window
(the 32 resampled 136-value frames):

1. No hand in any frame → right.
2. If more than half of the frames that have a hand have **exactly one** hand, the dominant hand is the
   one seen alone more often: labelled Left → left, otherwise right.
3. Otherwise (mostly two hands), the hand whose wrist **travels further** is dominant. Path length =
   sum of the distances between consecutive present raw wrist positions, divided by that hand's median
   size. Left travels further → left; a tie → right.

`preprocess.json` → `"handedness": {"canonical": true}` means the model expects this step.
`"canonical": false` means the frames go in as recorded.

## 5. Order of the steps in the browser app

```
per video frame:  MediaPipe (6.1)  →  136-value frame (section 1)
per sign window:  6.6 window  →  6.4 trim  →  resample to 32 (section 1 rule)
                  →  if canonical: hand = setting or autoHand(window); if hand is left: mirror
                  →  v1: first 128 values  |  v2: toV2(window)
                  →  model
```

<!-- js-reference -->
## 6. JavaScript reference

```js
// Landmarks may be MediaPipe objects {x, y, z} or arrays [x, y, z].
const XYZ = q => Array.isArray(q) ? q : [q.x, q.y, q.z];

function normalizeHand(lm, W, H) {                 // README 6.3
  const a = W / H;
  const p = lm.map(q => { const [x, y, z] = XYZ(q); return [x * a, y, z * a]; });
  const [wx, wy, wz] = p[0];
  for (const q of p) { q[0] -= wx; q[1] -= wy; q[2] -= wz; }
  const s = Math.hypot(p[9][0], p[9][1], p[9][2]);
  const out = p.flat();
  return s > 1e-6 ? out.map(v => v / s) : out;
}

// hands = [{label: "Left"|"Right", score, landmarks: 21 points}] as MediaPipe returns them (unmirrored frame).
function frameVectorRich(hands, W, H) {
  const best = {};
  for (const h of hands) {
    if (h.label !== "Left" && h.label !== "Right") continue;
    if (!best[h.label] || h.score > best[h.label].score) best[h.label] = h;
  }
  const v = new Array(136).fill(0);
  const a = W / H;
  [["Left", 0, 63, 128, 134], ["Right", 64, 127, 131, 135]].forEach(([label, off, flag, wr, sc]) => {
    const h = best[label];
    if (!h) return;
    normalizeHand(h.landmarks, W, H).forEach((x, i) => { v[off + i] = x; });
    v[flag] = 1;
    const p0 = XYZ(h.landmarks[0]), p9 = XYZ(h.landmarks[9]);
    v[wr] = p0[0] * a; v[wr + 1] = p0[1]; v[wr + 2] = p0[2] * a;
    v[sc] = Math.hypot((p9[0] - p0[0]) * a, p9[1] - p0[1], (p9[2] - p0[2]) * a);
  });
  return v;
}

const range = (a, b) => Array.from({length: b - a}, (_, i) => a + i);
function slots(width) {                           // [value indices, flags that must be present, flag to copy]
  const left = range(0, 63), right = range(64, 127);
  if (width === 136) { left.push(128, 129, 130, 134); right.push(131, 132, 133, 135); }
  if (width === 137) { left.push(128, 129, 130); right.push(131, 132, 133); }
  const s = [[left, [63], 63], [right, [127], 127]];
  if (width === 137) s.push([[134, 135, 136], [63, 127], null]);
  return s;
}

function resampleRich(frames, n = 32) {           // README 6.5, with each hand's extra values
  const T = frames.length, D = frames[0].length, S = slots(D);
  const out = [];
  for (let j = 0; j < n; j++) {
    const t = n > 1 ? j * (T - 1) / (n - 1) : 0;
    const i0 = Math.floor(t), i1 = Math.min(i0 + 1, T - 1), w = t - i0;
    const near = w < 0.5 ? i0 : i1;
    const o = new Array(D).fill(0);
    for (const [idx, flags, flag] of S) {
      const both = flags.every(f => frames[i0][f] > 0.5 && frames[i1][f] > 0.5);
      for (const k of idx) o[k] = both ? (1 - w) * frames[i0][k] + w * frames[i1][k] : frames[near][k];
      if (flag !== null) o[flag] = frames[near][flag];
    }
    out.push(o);
  }
  return out;
}

const median = xs => { const s = [...xs].sort((a, b) => a - b), m = s.length >> 1;
                       return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

function toV2(win) {                              // win = 32 frames of 136 values -> 32 frames of 137 values
  const out = win.map(f => f.slice(0, 128).concat(new Array(9).fill(0)));
  const sizes = {};
  [["L", 63, 128, 134, 128], ["R", 127, 131, 135, 131]].forEach(([k, flag, wr, sc, dst]) => {
    const pres = win.map(f => f[flag] > 0.5);
    const first = pres.indexOf(true);
    if (first < 0) return;
    let s = median(win.filter((f, i) => pres[i]).map(f => f[sc]));
    s = s > 1e-6 ? s : 1;
    sizes[k] = s;
    win.forEach((f, i) => { if (pres[i]) for (let a = 0; a < 3; a++) out[i][dst + a] = (f[wr + a] - win[first][wr + a]) / s; });
  });
  if (sizes.L !== undefined && sizes.R !== undefined) {
    const s = (sizes.L + sizes.R) / 2;
    win.forEach((f, i) => {
      if (f[63] > 0.5 && f[127] > 0.5) for (let a = 0; a < 3; a++) out[i][134 + a] = (f[131 + a] - f[128 + a]) / s;
    });
  }
  return out;
}

function mirrorFeatures(frames) {                 // works on 128, 136 or 137 values per frame
  return frames.map(f => {
    const D = f.length, x = f.slice();
    for (let i = 0; i < 63; i += 3) { x[i] = -x[i]; x[64 + i] = -x[64 + i]; }
    if (D >= 136) { x[128] = -x[128]; x[131] = -x[131]; }
    if (D === 137) { x[135] = -x[135]; x[136] = -x[136]; }
    const o = x.slice(64, 128).concat(x.slice(0, 64));
    if (D >= 136) o.push(...x.slice(131, 134), ...x.slice(128, 131));
    if (D === 136) o.push(x[135], x[134]);
    if (D === 137) o.push(x[134], x[135], x[136]);
    return o;
  });
}

function autoHand(win) {                          // win = 32 frames of 136 values -> "right" | "left"
  const lp = win.map(f => f[63] > 0.5), rp = win.map(f => f[127] > 0.5);
  const anyH = lp.filter((l, i) => l || rp[i]).length;
  if (anyH === 0) return "right";
  const onlyL = lp.filter((l, i) => l && !rp[i]).length, onlyR = rp.filter((r, i) => r && !lp[i]).length;
  if ((onlyL + onlyR) * 2 > anyH) return onlyL > onlyR ? "left" : "right";
  const path = (pres, wr, sc) => {
    const pts = win.filter((f, i) => pres[i]);
    if (pts.length < 2) return 0;
    let d = 0;
    for (let i = 1; i < pts.length; i++)
      d += Math.hypot(pts[i][wr] - pts[i - 1][wr], pts[i][wr + 1] - pts[i - 1][wr + 1], pts[i][wr + 2] - pts[i - 1][wr + 2]);
    const s = median(pts.map(f => f[sc]));
    return d / (s > 1e-6 ? s : 1);
  };
  return path(lp, 128, 134) > path(rp, 131, 135) ? "left" : "right";
}
```
