# HUDYAT Trainer

Turns the FSL clips recorded with the data-collection tool (**HUDYAT - HAND TRACKER**) into sign
models: landmarks → two honest tests → a final model → TensorFlow.js for the browser app → a live
webcam test → figures and tables for the paper. One model per category.

The data-collection folder is **only read**. Everything the trainer makes goes into this folder's
`work\` folder.

---

## 1. Setup (once per laptop)

1. Install **Python 3.12 (64-bit)** from python.org if it isn't installed yet (the same one the
   recorder uses).
2. Put this folder somewhere short, e.g. `C:\HUDYAT - TRAINER` or `Documents\HUDYAT - TRAINER`.
   (Very deep folders break the install: Windows' long-path limit.)
3. Double-click **`SETUP (run once).bat`**. It creates the Python environment (`venv\`), installs
   the packages from `requirements.txt`, and checks the MediaPipe hand model. The first run takes
   5–15 minutes.
4. Double-click **`START HUDYAT TRAINER.bat`**. A black window opens (keep it open while you work)
   and the app opens in the browser at http://localhost:8517. Close the black window to stop the app.

The app finds `Documents\HUDYAT - HAND TRACKER` by itself and uses its recordings.

**Desktop shortcut:** right-click `START HUDYAT TRAINER.bat` → *Show more options* → *Send to* →
*Desktop (create shortcut)*. If the app is already running, the shortcut just opens the browser again.

---

## 2. The six steps

The sidebar shows the dataset in use, the six steps and **⚙ Settings**. Each step shows
**✓ done**, **○ ready** or **🔒 locked** (an earlier step is needed first), and "Next:" says what to
do. Buttons that can't run yet are greyed out with the reason written under them. Each page has its
own **Category** picker; the choice is remembered when you move between pages.

| Step | Page | What you do there |
|---|---|---|
| 1 | **Data** | See what was recorded: signers (with their signing hand), signs, kept clips, clips per sign × signer (S1–S7, "—" = not recorded yet) and plain warnings (missing signers, re-record marks, low hand detection, no `none` clips). **Look at a clip**: the video next to its landmark skeleton; **Reject** it with a reason (it is then left out of every test and model) or **Restore** it. **Change or add a dataset**: switch, or add a .zip / folder (see 2.1). |
| 2 | **Preprocess** | **Extract landmarks**: MediaPipe on every new kept clip (in parallel). Shows hands per signer (left/right detected vs. the recorded signing hand), the trim summary and low-detection clips. *More*: re-extract everything. *Advanced*: detection threshold, trim margin, MediaPipe confidences. |
| 3 | **Test the model** | **Test 1** (random split) and **Test 2** (leave-one-signer-out), see section 4. *Settings for this run*: features v1 / v2 / both, canonical hand, mirror augmentation, epochs, augmentation, batch, seed. Results: PASS/FAIL, per round, recall per sign, confusion matrix, training curves, the left-hand check, and **Compare runs**. A stopped run can be **Resumed** (finished rounds are kept). |
| 4 | **Final model** | Choose the test run whose settings to use → **Train final model** (all signers, 15 % kept back only to know when to stop) → **Export to TF.js** (checked against the trained model). |
| 5 | **Live test** | Opens a camera window in the recorder's style. **Free** mode shows the top 3 guesses; **Test** mode scores a tester on target signs and saves every attempt. Set the tester's signing hand and the Hand setting (Auto / same as the tester). |
| 6 | **Results for the paper** | **Generate figures**: 300-dpi PNG + PDF figures, tables, captions and a results summary with run IDs, plus a ZIP of everything. Figures whose data is missing are listed as "Not made yet". |

Only one long job (extract, test, final model, export, live test, figures) runs at a time. A job
keeps running if you refresh the page or close the tab; reopen the page to see its progress.
**Stop** ends it (finished parts are kept). Errors appear in plain language with what to do; the
*Full log* box under the message has the details for the developers.

### 2.1 Other datasets

**Data → Change or add a dataset** switches between your HAND TRACKER recordings and uploaded
datasets. Each dataset keeps its own samples, tests and models (uploads: `work\imports\<name>\work`).
To add one, upload a **.zip** or pick a **folder**. The app first shows what it found (layout,
signers, signs, clips, problems); nothing is copied until you press **Import**. Accepted:

- **a copy of a HUDYAT - HAND TRACKER folder** (signs.csv + dataset). A real HAND TRACKER folder
  is used where it is, read only.
- **videos per signer**: `category\sign\S1…S7\file.mp4`, like the recorder's `dataset\raw`.
- **photos, one folder per sign** (e.g. the Kaggle FSL alphabet `A\*.jpg`, `B\*.jpg` …). A photo
  becomes a held-still 32-frame sample. Photos have no signer IDs, so **only Test 1** is possible.

*More: combine datasets* on the Data page joins datasets into one model (e.g. A–Y photos + J and Z
videos).

---

## 3. Which clips are used

- Only our signers **S1–S7**; the imported public `PUB` clips are ignored.
- Only `status = kept`, not `expert_status = rejected` (if that column exists), not rejected on the
  Data page.
- Hand detection inside the sign window **≥ 80 %** (Settings), except `none` clips.
- `alphabet_static_test` is not trained here (it is the test set of the static A–Y photo model).
- The `none` ("not a sign") class is only added to a model when there are usable `none` clips.

---

## 4. Test 1 and Test 2

| | Test 1: random split | Test 2: leave-one-signer-out (LOSO) |
|---|---|---|
| Question | Did the model learn the signs at all? | Will it work for someone it has never seen? |
| How | Per sign, seeded 70 / 15 / 15 % of all clips of all signers. | One round per signer: test = that signer only; train / validation (15 %, for early stopping only) = everyone else. 3 rounds now, 7 when S1–S7 are recorded. |
| Limitation | Test clips come from the same people the model trained on, so it does not show how HUDYAT works for new people. | With few signers the spread between rounds is large. |

**Test 2 is the headline number.** PASS = mean accuracy and macro precision / recall / F1 ≥ 85 %
across the rounds **and** every sign's recall ≥ 70 %. Results are mean ± SD (sample SD) over the rounds.

**No leakage:** augmentation and mirrored copies are made only from the training clips; validation
and test clips are never augmented.

**An honest caveat for the paper.** If settings are chosen by looking at Test 2 (e.g. v1 vs v2),
Test 2 has been used for tuning, and with 3 signers nobody is left over for an untouched check.
Say so in the paper. When S4–S7 are recorded, their rounds are the cleaner number.

Runs are saved in `work\experiments\<test>\<category>\<run_id>\` (`config.json` with every setting
and the clips per set per round, `results.json`, one folder per round).

---

## 5. Left-handed users

All our signers are right-handed. A left-handed learner signs the mirror image, which the model
has never seen.

- **Canonical hand (on by default).** Before the model sees a sample, a left-handed sample is turned
  into its right-handed mirror image (x → −x, Left and Right swapped). The model only learns
  right-dominant signing. Training clips use the recorder's `signing_hand`. In use, the **Hand**
  setting is Right / Left / **Auto**; Auto decides per sign: one hand → that hand is dominant; two
  hands → the one whose wrist moves more; otherwise right.
- **Mirror augmentation (off by default).** Mirrors a share of the training clips. FSL experts must
  confirm that mirrored signs are still correct signs first; signs marked `mirror_ok = 0` are
  excluded once any sign has `mirror_ok = 1`.
- **Left-hand check in every test.** The test clips are scored as recorded and mirrored, each
  without and with the canonical mirror (Auto), and the page says how often Auto picked the right hand.
  Mirrored clips only *simulate* left-handed users; **real left-handed testers are still needed.**
- Every live-test attempt records the tester's signing hand.

Stored samples stay exactly as recorded (recorder README 6.1); the mirror is applied when samples are
loaded, so switching it needs no re-extraction.

---

## 6. How it works

### 6.1 Preprocessing (identical to the browser app)

Recorder README section 6: MediaPipe HandLandmarker (VIDEO mode, 2 hands, the same
`hand_landmarker.task`) on the **unmirrored** frames → per-hand normalization (aspect correction,
wrist at the origin, divided by the wrist–MCP9 distance) → sign window → 32 frames. The trim rule,
the handedness rule and the MediaPipe settings are imported from the recorder's own
`hudyat_common.py` (Settings shows this); if it cannot be imported, the trainer's copies are used,
and a test checks they give identical results.

Each sample stores 136 values per frame (the 128 of the recorder format + each hand's raw wrist
and size), so both feature versions come from the same samples:

- **v1, 128 values per frame:** the hand shapes (Left 63 + present flag, Right 63 + flag).
- **v2, 137 values per frame:** v1 + 9 movement values (each wrist relative to where it started,
  and the right wrist relative to the left), so the model also sees *where* the hands move.

The exact definition and a JavaScript reference function for the browser app are in
[`docs/FEATURES.md`](docs/FEATURES.md). The feature version is chosen per run on the Test page and
saved with every run and export.

### 6.2 Training

Augmentation on the training set only, in memory, fixed seed: noise, scale ±10 %, rotation ±15°
about the wrist (also rotating the v2 movement values), time warp, frame dropout; no shift; an absent
hand stays zero. Model: Conv1D 64 → BN → MaxPool → Dropout → Conv1D 128 → BN → Dropout → BiLSTM 128
→ Dropout → BiLSTM 64 → Dropout → Dense 64 → softmax. Adam 1e-3, rare signs weighted more, early
stopping on validation loss (best weights restored), learning-rate reduction on plateau.

### 6.3 Export

`work\models\<category>\tfjs\`: `model.json` + weights (TF.js layers format), `labels.json` (order of
the outputs) and **`preprocess.json`** (feature version, hand rule, trim and MediaPipe values: how the
browser app must build the input). `verify.json` records the check against the trained model.

### 6.4 Live test

The camera window finds each sign itself (README 6.6): it starts when a hand appears (with the 0.1 s
before it) and ends when no hand has been seen for 0.2 s or after 3 s. The preview is mirrored like a
selfie; MediaPipe runs on the unmirrored frames. Below 70 % confidence it shows "Not sure, try again".
In Test mode an attempt is correct when the guess is the target with ≥ 70 % confidence. Response time
= end of the sign window → prediction shown (target: under 1 second). Keys: **Space** pause / start,
**N** next sign, **H** hand, **M** mode, **Q** quit (the buttons on screen do the same).

---

## 7. Where the outputs go

```
work\
├── landmarks\<category>\<sign_id>\<signer>\<file>.npy   samples (32 frames × 136 values)
├── landmarks_index.csv                                  one row per sample (trim, detection rates, status)
├── validation.csv                                       Reject / Restore decisions (last one counts)
├── experiments\<random|loso>\<category>\<run_id>\       Test 1 / Test 2 runs
├── models\<category>\                                   final model: model.keras, labels.json, config.json,
│   └── tfjs\                                            history.csv; the TF.js export
├── live_tests\<category>.csv                            every Test-mode attempt (with tester_hand)
├── paper\                                               figures\, tables\, captions.md, results_summary.md, paper.zip
├── imports\<name>\                                      uploaded datasets, each with its own work\
├── preview_cache\                                       browser-playable copies of clips (safe to delete)
└── jobs\                                                logs and status of the background jobs
```

`trainer_settings.json` (this folder) holds the dataset in use, camera, thresholds and default hand.

**Upgrading from v1:** samples made by v1 have 128 values per frame. The first **Extract landmarks**
re-extracts them all once (about 1,260 clips).

---

## 8. Without the app (command line)

Every button runs one of these scripts (`venv\Scripts\activate` first):

```
python extract.py [--all] [--category greetings ...]
python experiment.py --test random|loso --category colors|all [--feature-version 1 2] [--no-canonical]
                     [--mirror-aug] [--epochs 150 --batch 32 --aug 5 --seed 42] [--resume RUN_ID]
python train.py --category colors [--from-run RUN_ID]          final model
python export_tfjs.py --category colors|all
python live_test.py --category colors [--mode test --tester NAME --tester-hand left --hand auto --target red]
python paper.py --category colors
```

---

## 9. Tests (for the developers)

```
venv\Scripts\python -m pytest -m "not slow"     unit tests (about 5 minutes)
venv\Scripts\python -m pytest                   + end-to-end and UI tests (about 30 minutes)
```

- **Unit tests:** landmark format pinned to README section 6, parity with `hudyat_common.py`,
  feature v2 (including the JavaScript reference run in Node), mirror / canonical / Auto, Test 1 and
  LOSO splits (no clip in two sets, held-out signer never trained on, resume), no leakage, metrics and
  PASS/FAIL, figures, `preprocess.json`, upload scans, the job lock and the live sign window.
- **End-to-end** (`tests/test_end_to_end.py`): a temporary dataset of real S1–S3 clips, with S3
  marked left-handed and its videos mirrored, run through Preprocess → Test 1 → Test 2 (v1, v2) →
  Final → Export (TF.js vs Keras) → live `--video` with Hand = Auto → Paper. Its numbers are only a
  pipeline check.
- **UI** (`tests/test_ui.py`, `tests/test_ui_upload.py`): starts the app headless and clicks through
  every page with Playwright, including uploading a photo .zip (Scan → Import → Test 1 → Final →
  Export). Screenshots: `docs/screenshots/v2/`.

---

## 10. Troubleshooting

| Problem | What to do |
|---|---|
| Setup: "Installing the packages failed" with *long path* | Move the folder closer to `C:\`, delete `venv\` inside it, run SETUP again. |
| "No dataset chosen" | On that page: **Use the HAND TRACKER recordings**, add a folder, or upload a .zip. |
| Test 2 is greyed out | It needs clips of at least two signers (photo datasets: Test 1 only). |
| Live test: "Could not open camera" | Close Zoom/Teams/the Camera app (and the recorder). Try another camera number or backend in Settings. |
| The live window opens behind the browser | Click it in the taskbar ("HUDYAT Trainer - Live test"). |
| A job says it "stopped unexpectedly" | The black window was closed or the laptop slept. Start it again (tests: **Resume**); finished parts are kept. |
| The app doesn't open | Run `SETUP (run once).bat` again, then `START HUDYAT TRAINER.bat`. |
| Many clips with low hand detection | Watch them on the Data page; usually the hands left the frame or the light was poor. Re-record them. |
