# HUDYAT Trainer v2: plan

Status: **approved decisions recorded** (Phase 0 done).

Checked against the data on 2026-10-16 (`HUDYAT - HAND TRACKER\dataset\metadata.csv`):

| | |
|---|---|
| Kept clips | S1 420, S2 420, S3 420 (greetings 150, numbers 150, colors 90, alphabet_dynamic J/Z 30 per signer). S4–S7: none yet. |
| Handedness | All 1,260 kept clips have `signing_hand = right` (`signers.csv` column `hand`: S1–S7 all `right`). |
| `none` clips | **0.** (`signs.csv` still lists a `none` category; it is ignored, see finding 1 and decision 5.) |
| `PUB` (FSL-105) | 1,218 rows, all ignored. |
| `mirror_ok` | 0 for all 111 signs. |
| `expert_status` column | not present. |

---

## 1. What the app does today

**Sidebar.** "Dataset" switcher (recordings or an uploaded dataset), a "Working on" category picker that
sets the category on every page, 8 numbered steps with ✓ / ready / locked, "Next: …", Settings.

**1. Dataset.** Lists your datasets and lets you switch. Adds a dataset from a .zip or a folder
(recorder copy, `category\sign\S#\` videos, or one folder per sign with photos). The upload is
imported straight away, without a preview first. Can combine datasets (e.g. A–Y photos + J/Z videos). Shows kept /
re-record / rejected counts, recording progress per category, and clips per sign × signer.

**2. Preprocess.** Extracts the 32 × 128 landmark sample of each kept clip (new only, or re-extract),
in parallel helper processes. Lets you adjust detection and trim settings (stored per sample as a
`preprocess` id). Shows a table of categories, a trim summary, low-detection clips, and a viewer that plays
a clip next to its animated skeleton.

**3. Validation (optional).** Watch a clip, then Approve or Reject it with a reason and a reviewer name.
Decisions go to `work/validation.csv`; rejected clips are left out of the next split.

**4. Split.** Fixed by signer: train S1–S4, validation S5, test S6–S7 (uploads: a fixed 70/15/15 split).
Adds `none` to every category. **With today's data (S1–S3 only) this gives no validation and
no test set, so nothing can be trained.**

**5. Train.** One Conv1D-BiLSTM model per category with on-the-fly augmentation, early stopping,
class balancing and a live loss/accuracy chart.

**6. Evaluate.** Runs once on S6+S7 (behind a "tuning is finished" tick box): per-signer and average
metrics, per-sign recall, confusion matrix, inference time, PASS/FAIL, `reports/summary.csv`.

**7. Export.** Writes TF.js (layers format), written with numpy and checked against Keras, plus
`labels.json` and `preprocess.json`.

**8. Live Test.** Opens an OpenCV window with the camera and a white side panel. Free mode shows the top 3
guesses; Test mode scores a target sign and appends rows to `work/live_tests/<category>.csv`.
The page shows live accuracy, response times, and a typed-in SENYAS value.

**Settings.** Dataset, camera and backend, detection and confidence thresholds, model checksum, whether
`hudyat_common.py` was imported.

Underneath: one-job-at-a-time lock, background jobs that survive a page refresh, a CLI for
every step, 75 tests (unit, end-to-end on real clips, Playwright click-through).

---

## 2. Findings from reading the code

1. **Empty `none` class.** `split.labels_for` adds `none` whenever `signs.csv` has a `none` row, so
   every model gets an output class with 0 training clips. v2 (decision 5): **the `none` class is
   removed.** A model outputs exactly the N signs of its category. A `none` category in a dataset is
   ignored everywhere (labels, splits, extraction, training, evaluation, figures, Data warnings).
   "Not a sign" is handled by the live window: an 85 % confidence threshold and predictions only for
   completed sign windows (§7).
2. **The old split cannot work with 3 signers.** S5/S6/S7 don't exist yet, so Train and Evaluate are
   blocked. Tests 1 and 2 replace it.
3. **README §6.1: "Left-handed signers are never flipped."** I propose keeping that rule for stored
   samples: samples stay **as recorded**, and the canonical mirror is applied **when samples are loaded**
   for training, testing or live use. Then the handedness strategy is a per-run setting (no re-extraction
   to switch it), and the stored data still matches the collector's contract.
4. **The signer's hand** is read from `metadata.csv` `signing_hand` per clip, falling back to
   `signers.csv` `hand` (the column is named `hand` there, not `signing_hand`).
5. **The live window** reads the trim settings from `config.json` but assumes 128 inputs. v2 makes it read
   `preprocess.json` (feature version, handedness), as the browser app must.

---

## 3. New page structure

Sidebar: **HUDYAT Trainer** · dataset switcher · 6 steps with ✓ / ready / locked · "Next: …" · ⚙ Settings.

| # | Page | Main action | Replaces / keeps |
|---|---|---|---|
| 1 | **Data** | Import (when adding) | Old Dataset + **Validation** (the clip viewer with Reject / Restore). Combine moves under "More". |
| 2 | **Preprocess** | Extract landmarks | Old Preprocess, plus left/right-hand detection per signer and a dominant-hand mismatch warning. |
| 3 | **Test the model** | Run Test 1 or Test 2 | Old **Split**, **Train** (for experiments) and **Evaluate**. Adds Compare runs. |
| 4 | **Final model** | Train final model → Export to TF.js | Old Train (final model) + **Export**. |
| 5 | **Live test** | Start | Old Live Test, with the window rebuilt in the recorder's style. |
| 6 | **Results for the paper** | Generate figures | New. |
| ⚙ | **Settings** | Save | Data folder, camera, thresholds, default hand. |

### Removed or merged (with the reason)

| Removed | Why |
|---|---|
| Validation page | Merged into Data's clip viewer. Decisions stay in `work/validation.csv` (same format). **Approve** is dropped: it never changed anything, only Reject does. Restore = "un-reject". |
| Split page and `split.json` | Replaced by the splits that Tests 1 and 2 make (saved inside each run's `config.json`). |
| Fixed S1–S4 / S5 / S6–S7 split (`SPLIT_SIGNERS`) | Can't run with 3 signers. LOSO grows from 3 to 7 rounds by itself. |
| Evaluate page, "tuning is finished" tick box, `reports/summary.csv` | Replaced by Test 1 and Test 2 results and Compare runs. |
| Separate Train step | Training happens inside each test round and in Final model. |
| Sidebar "Working on" category picker | Hidden state that changed every page ("Category: X · chosen at the top of the sidebar"). Each page gets one category picker instead, remembered across pages in the session. |
| `none` class (and the combine "add none from" picker, the "No `none` clips" warning) | Finding 1, decision 5: models have only the signs. |
| SENYAS value typed into Settings | Becomes an editable constant with its source, used on the paper page. |
| CLI `split.py`, `evaluate.py` | Replaced by `experiment.py --test random|loso`. `train.py` trains the final model. `extract.py`, `export_tfjs.py` and `live_test.py` stay. `paper.py` is new. |

**Kept:** the job lock, background jobs that survive a refresh with Stop, the tested landmark code,
the recorder-parity tests, the TF.js writer and its Keras check, uploads (recorder copy, signer folders,
photo class folders such as the Kaggle FSL alphabet), and the `alphabet_static_test` handling. Photo
datasets offer **Test 1 only** ("Photos have no signer IDs, so leave-one-signer-out is impossible").

### Page details (beyond the brief)

- **Data.** For uploads: **Scan** first shows what was found (layout, signers, signs, clips, problems),
  then **Import**. Summary cards: signers (with hand), signs, kept clips, missing targets. Clips per sign × signer
  table (S1–S7 columns; missing signers shown as "not recorded yet"). Plain-language warnings. Clip
  viewer: video + skeleton, **Reject** (reason required) / **Restore**.
- **Preprocess.** One button. Under "More": Re-extract all. Under "Advanced": detection threshold, trim
  margin, MediaPipe confidences. (The feature version is chosen per run on the Test page, see §5.) Progress with ETA
  (clips/s measured so far).
- **Test the model.** Category picker (or "all"), feature version, handedness strategy, epochs/seed
  under "Settings for this run". Two cards: Test 1 and Test 2, each with its question, purpose and
  limitation, and its own Run button. The rounds list shows ✓ done / running / waiting, with Stop / Resume. Results as
  specified. Compare runs table at the bottom.
- **Final model.** Pick an experiment run → "Train final model with these settings" → "Export to
  TF.js". Shows the verify check and the files under "Details".

---

## 4. Handedness (plain language)

**The problem.** All our signers are right-handed. A left-handed learner signs the mirror image: the
dominant hand is on the other side and is labelled "Left". The model has never seen that, so it fails.

**What v2 does (all saved with every run):**

1. **Canonical dominant hand (on by default).** Before the model sees a sample, a left-handed sample is
   turned into its right-handed mirror image: every x becomes −x, then the Left and Right blocks swap
   (including the present flags and, in v2, the wrist features). The model only ever learns right-dominant
   signing. In the training data, a clip is left-handed when its signer's `signing_hand` is `left`. In use, the
   user's hand comes from the **Hand: Right / Left / Auto** setting. **Auto** decides per sign window:
   - if in most frames only one hand is present, it is the dominant hand: labelled Left → left-handed;
   - with two hands, the hand whose wrist moves more (total path length of the raw wrist position) is
     dominant;
   - ties or no hands → right (the majority).
2. **Mirror augmentation (off by default, option).** During training, mirror a share (default 50 %) of
   the *training* samples. Because `mirror_ok` is 0 for every sign, this is one global switch, with the
   warning: *"FSL experts must confirm that mirrored signs are still correct signs. Signs they mark
   `mirror_ok = 0` later will be excluded."* Once any sign has `mirror_ok = 1`, the per-sign rule applies.
3. **Left-hand check in every test.** Each test set is scored 4 ways: {as recorded, mirrored (simulated
   left-handed)} × {without, with the canonical mirror (hand from Auto)}. The report also says how
   often Auto picked the right hand.

   Note: with a *perfect* hand setting, "mirrored + canonical" equals "as recorded" by construction. So
   the meaningful number is the one using **Auto**, which is what a learner set to Auto gets.
4. **Live test.** Every attempt row records `tester_hand`. The README will say plainly that mirrored clips
   only *simulate* left-handed users and that real left-handed testers are still needed.

---

## 5. Feature version 2 (plain language)

**Today (v1, 128 values per frame).** Each hand is moved so its wrist is at 0,0,0 and scaled by its own size.
The model sees the *shape* of the hand but not *where it moves*.

**v2 (137 values per frame)** = v1 + 9 values describing movement:

| Index | Content |
|---|---|
| 0–127 | v1, unchanged |
| 128–130 | Left wrist position − Left wrist in the first frame where Left is present (in this sign window), ÷ the Left hand's median wrist–MCP9 distance over the window |
| 131–133 | the same for the Right hand |
| 134–136 | Right wrist − Left wrist ÷ scale, in frames where both hands are present; zeros otherwise |

Positions use the same aspect-corrected coordinates as §6.3 (x·W/H, y, z·W/H) **before** the wrist is
subtracted. Absent hand → zeros. Mirroring v2 negates x of 128, 131 and 134, swaps 128–130 with
131–133, and gives the new R − L = (x, −y, −z) of the old one (pinned by a test).

**How it's computed (proposal, so the browser can copy it exactly):** extraction stores, per frame, the
128 values plus each hand's raw wrist (x, y, z) and size, 136 values in all. Windowing and resampling follow
§6.4–6.5 unchanged (the extra values follow their hand's presence rule). The 9 movement values are then computed
on the 32 resampled frames. `docs/FEATURES.md` gets the exact definition plus a JavaScript reference function,
and a test runs the JS (Node) and the Python on the same input.

**Proposed change to the brief:** extract **once** into this richer form, so **v1 and v2 both come from the
same samples**. The feature version is then chosen per run (Test page → "Settings for this run"),
not in Preprocess. Reasons: v1 vs v2 compares exactly the same clips and sign windows; switching doesn't
need a 1,260-clip re-extraction; and the two versions still can't mix inside a model (the version is saved
with every run and export). The existing samples need **one** re-extraction to gain the raw wrist values.
If you prefer the brief's way (separate stored samples per version, chosen in Preprocess), I'll do that
instead.

**Augmentation with v2.** Rotation also rotates the movement values (x, y) by the same angle. The size
scaling does not change them (they're already relative to hand size). Noise is added only to present
values. Time warp and frame drop go through the same resampling.

**v1 vs v2.** Test 2 runs both on the same category and seed. Compare runs shows them side by side;
nothing is picked automatically.

---

## 6. Tests 1 and 2 (rules that will be pinned by tests)

- **Test 1:** per sign, stratified, seeded 70/15/15 over all kept clips of all signers; every clip is in
  exactly one set. Takes of one sign by one signer can land in different sets, and the page says so.
- **Test 2 (LOSO):** one round per signer present (3 now). Round k: test = signer k only;
  train/validation = all other signers, with validation a stratified, seeded 15 % used only for early stopping.
  Finished rounds are saved, so Resume skips them.
- **No leakage:** augmentation and mirrored copies only inside the training set; validation and test are
  never augmented. The mirrored left-hand check is made from the test set only and is never trained on.
- **Results:** per round acc / macro P / R / F1; mean ± SD (sample SD, n−1) across rounds;
  per-sign recall per round and pooled; confusion matrices (raw + row-normalized) per round and summed; curves
  per round + mean ± SD band; the handedness check; PASS/FAIL on Test 2's mean (≥ 85 % acc and macro P/R/F1, every
  sign ≥ 70 %), with Test 1 shown alongside.
- **Saved** in `work/experiments/<test>/<category>/<run_id>/`: `config.json` (seed, settings, versions,
  signers, clip counts per set per round), `results.json`, per-round folders with history, predictions
  and confusion CSVs.
- **One honest caveat for the paper.** If settings are chosen by looking at Test 2 results (e.g. v1 vs v2), Test 2
  has been used for tuning, and with 3 signers there's nobody left over for an untouched check. I'll put
  this in the README and the paper captions. When S4–S7 are recorded, their LOSO rounds become the cleaner number.

**CPU time (rough guess, to be measured):** one model on ~450 clips takes a few minutes on this
laptop, so Test 2 on one category ≈ 3 × that, and v1 + v2 ≈ 6 ×. ETAs on screen come from measured
epoch times.

---

## 7. Live test window (recorder style)

Port `hudyat_ui.py` (sprites, Poppins via PIL, translucent pills and cards, key badges, its colors) into
`trainer/live_ui.py`. It's a copy, not an import, because the collector folder is read-only and its UI may change. The file credits the
source. Layout and keys as in the brief: top-left back/category/mode/Hand pills, Test target + trial
progress + running accuracy; top-right clickable sign list; bottom status caption with the 3-second bar;
bottom-right result card (top 3, green / amber / red, response time in ms); a strip of the last 10 attempts; an end-of-run
summary screen. Space / N / H / M / Q plus clickable buttons. `--video` still works and gains
`--hand auto|right|left` and `--screenshot DIR` (hidden) for tests.

**When a prediction is made (decision 5).** Only for a completed sign window: hands appear, then
disappear (0.2 s without a hand) or 3 s pass. Never while the hands are idle: no window without hands,
a window with under 0.2 s of hands is dropped as a detection blip, and after a 3-second window the
hands must go down before the next window can start (caption "Lower your hands, then sign again").
Below the confidence threshold (default **85 %**, Settings) the card says "Not sure, try again". In
Test mode an attempt is correct only if prediction == target **and** confidence ≥ threshold.

Live CSV columns: `time, tester, tester_hand, target, prediction, confidence, correct, response_time_ms,
model_run_id, feature_version`. Old files keep their rows; missing columns are read as blank.

---

## 8. Results for the paper

`trainer/paper.py` + page: figures 1–7 and tables as listed in the brief, written to `work/paper/` as
300-dpi PNG + PDF in one style (white, one accent + greys, Poppins, no titles), `captions.md`,
`results_summary.md` (every number with its run ID), tables as CSV + Markdown, and a ZIP of everything.
Figures whose data is missing are listed under "Not made yet: needs …". SENYAS (Oropesa, Felicen &
de Guzman, 2024: 92 % testing, 86 % live) is a constant in `paper.py`, with the source noted.

---

## 9. Test plan

**Unit (pytest, written before the code):**
- random split: stratified per sign, seeded (same seed → same split), no clip in two sets, all clips used;
- LOSO: one round per signer, held-out signer never in train or validation, validation is 15 % stratified,
  resume skips finished rounds, 3 → 7 signers just works;
- mean ± SD (known values), PASS/FAIL rule;
- mirror: flip + swap on v1 and v2, mirror(mirror(x)) == x, absent hand stays zero, v2 R−L rule;
- canonical: a left-handed sample becomes the expected right-handed one; Auto on synthetic windows (one
  Left hand, one Right hand, two hands with the left or the right moving, no hands);
- feature v2: hand-computed values on synthetic frames, absent hands, both-hands vector, and parity with
  the JS reference in `docs/FEATURES.md` (run with Node);
- no leakage: augmented and mirrored samples come only from training indices;
- figures: each file exists, 300 dpi, expected pixel size, PDF present; missing data → listed, not crashed;
- live CSV columns and reading old files; `preprocess.json` contents; upload scan of each layout
  (recorder copy, signer folders, photo class folders) without importing.

**End-to-end (slow):** a temporary dataset of real collector clips copied into a temp folder (never
written in the collector), relabelled S1–S3, with one signer marked left-handed and its videos
mirrored with OpenCV. Then Preprocess → Test 1 → Test 2 (v1 and v2) → Final model → Export (TF.js vs Keras, plus
real tfjs in Node) → Generate figures, through the functions the buttons call, with few epochs. Every
output gets checked. The handedness check should show the left-handed signer scoring better with
canonical ON than OFF.

**UI:** Playwright click-through of every page on that temp dataset, at 1366×768 and 1920×1080,
saving screenshots to `docs/screenshots/v2/`. I'll look at them and fix clutter.

**Live window:** `--video` on a clip and on its mirrored copy with Hand = Auto, saving screenshots of the
free, test and summary screens.

**Fresh setup:** SETUP.bat → START.bat in a fresh copy of the project in a temp folder (so your
`venv` and `work` are untouched).

---

## 10. Phases and commits

| Phase | Content |
|---|---|
| 1 | Core logic, test-first: mirror/canonical/Auto, feature v2 + FEATURES.md + JS parity, rich extraction, splits (Test 1, LOSO), metrics, `none` fix |
| 2 | Experiments runner (rounds, resume, handedness check, results, Compare runs) + Final model + export with `preprocess.json` v2 |
| 3 | UI: 6 pages, Data (scan → import, viewer with Reject/Restore), Preprocess, Test, Final |
| 4 | Live window rebuild + Live test page |
| 5 | Results for the paper |
| 6 | End-to-end, Playwright screenshots, live screenshots, fresh setup, README, final report |

One commit per phase. **Branch:** I suggest working on a `v2` branch and merging into `main` at the end,
so `main` keeps the working v1 until v2 is done. Pushing to GitHub happens only when you say so.

## 11. Decisions (answered 2026-10-16)

1. Feature version: chosen **per run**, from one rich extraction.
2. Sidebar "Working on" picker: **removed**; one remembered picker per page.
3. Mirror augmentation: **off** by default until the FSL experts confirm.
4. Work happens on a **`v2` branch**; merged into `main` at the end.
5. **No `none` class** (2026-10-16; the dataset has no `none` clips). Models output only the
   category's N signs; a `none` category in a dataset is ignored. Live test threshold raised to
   **85 %** (configurable in Settings); predictions only for completed sign windows; a Test-mode
   attempt is correct only when prediction == target and confidence ≥ threshold.
