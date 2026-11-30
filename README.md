# The memory of views

**Second release, 30 November 2026: the report's final edition, adding a limited check in a home kitchen; the code
is unchanged since the first public release of 26 November 2026.** The configuration this repository runs by default
was frozen and then read once on three held-out sets; what it scored, including where it failed, is below. The full
account -- the measurement, the related work, the system, its development and held-out results, its limits and the
home check -- is the report that goes with this repository, [docs/report.md](docs/report.md).

Built to work from one ordinary camera's video, with no depth sensor, odometry or other input, the memory of views
remembers the things it saw and answers two questions about a thing shown to it: *where did I last see it*, and *is it still at the place I remember, hidden
there, or gone from it*. This repository is its reference implementation and the instrument that scores it. It
contains no data, no rows, no labels, no frames and no model weights.

## How it works

- **The store** keeps the regions it saw in a video's kept frames (2.5 a second), each with a descriptor, and never
  tracks. Its writer is SAM 3's detector, 50 boxes a kept frame; the descriptor is DINOv2 ViT-B/14 pooled in each
  region (`percept/views/proposer.py`, `descriptor.py`, `store.py`).
- **The comparison** puts the remembered view and the current view into one two-view reconstruction (MapAnything)
  and judges, at the remembered place, whether the thing is still there, hidden there, or gone
  (`twoview.py`, `rule.py`, `system.py`).
- **The watch** follows the thing from its last sighting with SAM 2.1's video tracker while the video continues
  (`watch.py`). The combined rule G(2) gives a question asked within 2 kept frames (about 0.8 s) of the sighting to
  the comparison and every later one to the watch.
- **The instrument** (`percept/views/score.py`, numpy alone, importing nothing else of the package) scores answers:
  see [docs/scoring.md](docs/scoring.md).

Each part sits behind a small interface (`proposer`, `descriptor`, `store`, `twoview`, `rule`), so a part can be
swapped: a two-view model is anything that returns a `twoview.Reconstruction` for two frames.

## What it scored

The score is the **gone-score J**: the share of things that really left their place that are called gone, less the
share of things that are only covered that are wrongly called gone, each weighted so that a caller reading only how
the questions were built (time since the sighting, the thing's size) scores about 0. It runs from -1 to 1: 1 is
perfect, 0 is no skill. Every interval below is a 95% interval over recording sessions or rooms.

The default configuration (the real-time setting, below) was frozen, with every bar, and then read once on each of
three held-out sets in November 2026, each given its own verdict. A bar passes when its point is on the right side
and its interval reaches no more than 0.05 past it, fails when the interval lies wholly on the wrong side, and is
otherwise inconclusive; a set passes only if every bar does. In every case the system is told the thing's last
sighting (below).

| Held-out set | What it tests | Verdict | Gone-score J | Covered things wrongly called gone |
|---|---|---|---|---|
| Aria Digital Twin, 26 new sessions: 3,809 questions, 933 gone and 2,876 covered | continuous video, in the places it was developed in | **pass** | **0.648** (0.587 to 0.704); floor 0.580 | 4.3% (3.2 to 6.1); ceiling 11.6% |
| MultiScan, 202 reader-confirmed cases in 54 rooms (handheld tablet) | a second dataset and camera, across a break between two visits | **inconclusive** | 0.347 (0.151 to 0.571) on the 91 cases the outline audit kept; 0.338 (0.223 to 0.454) on all 202; floor 0.355 | 16.7% (5.5 to 28.6) on the 91; ceiling 21.9% |
| 3RScan, 325 reader-confirmed cases, on rooms scanned again later | a third dataset, across a break | **fail** | 0.338 (0.214 to 0.464) on the 143 cases the audit kept; 0.319 (0.235 to 0.406) on all 325; floor 0.355 | 2.3% (0.0 to 6.0) on the 143; ceiling 21.9% |

- **Aria Digital Twin: confirmed on continuous video.** Gone things were called gone on 69.2%. One bar passes only
  by the 0.05 allowance: the loss against a reference given the dataset's camera positions (0.098, 0.063 to 0.140,
  against at most 0.115). The gain of two views over one view's depth was measured with every question sent to the
  comparison, on the same views and positions: +0.132 (+0.088 to +0.183), which passes its own rule (an estimate of
  at least 0.10 with an interval above 0) while leaving a true gain a little under 0.10 possible. Inside the
  combined system, where the watch answers most questions, one view's depth in the comparison scores within
  +0.013 (-0.002 to +0.032) of two views. 3,759 of the 3,809 questions are in one apartment and 50 in an office, so
  the pass rests in effect on the apartment. On the development sessions it had scored 0.688 (0.628 to 0.751).
- **MultiScan: not judged.** An audit of the outlines, which are projected through the tablet's own position
  estimates, flagged or could not measure 111 of the 202 cases, leaving fewer than the minimum fixed beforehand (55
  gone and 80 covered cases in 28 rooms), so every bar is inconclusive. The system shows skill (its interval lies
  above 0), but a reference given the tablet's positions reads 0.705 on all 202. The cases were confirmed by two
  blind readers, under six recorded departures from the reader protocol fixed for them.
- **3RScan: fails.** It loses 0.272 (0.135 to 0.412) to the reference given the dataset's positions, where 0.115 is
  allowed, and its gain over one view's depth (-0.039, -0.114 to +0.033) excludes the 0.10 required. On 133 of the
  325 cases the remembered place fell outside the later frame, against 20 for the reference. (The loss fails under
  the per-dataset depth scales fixed before the reading; at a single scale it would be inconclusive. The depth gain
  fails either way.) Its two blind readers were language models, checked on seeded known answers; their agreement
  measures repeatability, not truth.
- **So answering across a break, the design's distinct claim, is not confirmed.** Both break sets show skill but
  fall far below a reference given the dataset's camera positions. That is consistent with the system's own
  estimate of where the camera stands after a break, the limit measured during development, though these
  comparisons do not isolate that cause. On both, the system is given the thing's last sighting with its outline
  projected into the earlier visit through the dataset's camera positions, and whether the labelled place lines up
  with the later frame at the question was not verified on any case. Each held-out set was read once and nothing
  held out remains on any of them to confirm a fix.
- **Against a tracker alone** on Aria Digital Twin's held-out sessions: given the same frames (every second kept
  frame), the system leads SAM 2.1's tracker by 0.076 (+0.049 to +0.111); a tracker given every kept frame is level
  with it (-0.019, -0.063 to +0.029). The whole lead is on questions asked within about a second of the sighting,
  which the two-view comparison answers; later, the watch is the tracker. The every-frame setting reads 0.741 (0.688
  to 0.792) but is too slow for real time on the card it was timed on.

**Real time.** On one 32 GB RTX 5090, this package's real-time configuration answered 231 timed questions from 30
development recordings with 95% of them within 1.31 s (1.06 to 1.56) of being asked, against a 2.0 s bar, while
writing the store as the video played (the store's lag 0.31 s at the 99th percentile); it was timed only on that
32 GB card and not tried on a 24 GB one. Run live on two other recordings, it gave the same call as the configuration's development reading on 185 of
186 questions. The video was fed at its own speed through a timing harness that is not in this repository, which gives
questions priority over writing; the package's commands themselves run a recorded sequence. The watch keeps one
shared copy of SAM 2.1's positional encodings, so each kept frame held for the replay costs about 10.5 MB and the
full replay window of 344 kept frames (about 140 s of video) needs about 19 GB, as measured on an RTX 5090
running the same code. About 4% of calls differ between graphics-card families (an RTX 4090 against an RTX A5000),
from small differences in what SAM 3 writes; the held-out readings ran on RTX 4090s.

**What is reproducible from here.** The numbers above need the same development and held-out recordings and the
thresholds fitted on the development rows, none of which Aria Digital Twin's licence lets us distribute. This
repository reproduces the pipeline and the instrument: the tests run both on hand-built scenes, and the rebuild route
below takes your own licensed copy from Meta's download listing to scored answers (it was run end to end from empty
folders on four development recordings, where it rebuilt the same 77 questions by content and, under the project's
thresholds, gave the project's calls on 76 of them).

## What it is given, and what it does not do

The configuration is **given the thing's last sighting** -- the frame and the thing's outline there -- as a declared
input: finding its own sighting was tried twice and missed its bar (the best chooser picked the right sighting on
62.8% of questions where about 80% was needed). Every answer record carries a manifest naming each input it was
given; the real-time configuration uses no camera pose from the dataset.

**Asking about a thing.** Instead of supplying an outline, tap the thing (or drag a box round it) in any earlier
frame: SAM 3 turns the tap into its outline, and on 1,052 development rows a tapped outline overlapped the dataset's
by a median of 0.62 (a box 0.73; small things only 0.34) while the system's J was unchanged within its uncertainty
(0.734 against 0.740, difference -0.006, 95% interval -0.077 to +0.063). Prefer a box for small things, and tap the
thing where it is visible, not covered. (The overlap is intersection over union: 1 is the same outline, 0 shares no
pixel; small things are the smallest third, under about 13 x 13 pixels of a 512 x 512 frame.) That check tapped the
centre of the dataset's outline and answered with the dataset's camera positions; how much a person's off-centre tap
costs, and the cost in the real-time configuration, are not measured. In code,
`percept.views.ask.ask_from(frame, Sam3Prompt(), tap=(x, y))` has SAM 3 outline the thing and crops the photo round
the outline, and `ask(system, store, asked, current_frame, camera, calibration)` puts the question;
`python -m percept.views.ask outline FRAME.jpg --tap X Y` shows the outline and the crop for one picture. A tap on a
thing that is covered in that frame outlines whatever covers it.

Stated limits, plainly:

- **Across a break in the video** (the camera switched off, a return to a room) the system's own estimate of the
  camera's position between visits loses the remembered place on about 30% of found views during development (2.2%
  on continuous video), and the answer is then judged at the wrong place. Two fixes were tried and missed, and the
  held-out break sets above did not confirm it.
- **It does not say "I have never seen this"**: the lookup always returns its best match. An abstention was tried
  and missed its bar (50.7% of things never seen were taken as known, against at most 33.2%).
- **It does not tell similar things apart well**: a point-by-point identity check missed its bar.
- **"Moved, and where to"** is an experimental extension that missed its target, and is not part of this
  configuration.
- **The two-view gain rests on one reconstruction model** (MapAnything).

Two options are kept in the code, switched off and in no configuration: several stored views in the comparison's
pass across a break (`MemoryOfViews(bridge=k)`), and MASt3R's pose across a break (`MemoryOfViews(break_pose=...)`).
Both were measured and not adopted. MASt3R's code is imported only when its option is turned on, and its licence is
non-commercial (`NOTICE`).

## See it work, with no data

`python -m percept.views.smoke` renders a small room (a red box on a table) with a few lines of numpy, runs the whole
system on six short videos with stand-in models -- no dataset, no graphics card, no weights -- and prints each
answer and the score, in about 5 s on a CPU. In each video the box is still there, hidden behind a board, or taken
away by the time it is asked about, once soon after its last sighting (answered by the comparison) and once later
(answered by the watch). The stand-ins are flat-colour regions for SAM 3, mean colour for DINOv2, the renderer's own
exact depth for MapAnything, and a colour follower for SAM 2.1; everything else is the system's own code. The
system answers *gone* or *not gone*; the example also says what each answer rested on, which is where hidden and
still there differ. `--out DIR` writes the answer records and a picture of each question. `percept/views/smoke.py`
shows where a real model goes in place of each stand-in. `python -m percept.views.ask demo` shows, the same way, a
question made from a tap on the thing, with a stand-in for SAM 3's outline.

## Install

Python 3.12. `uv venv --python 3.12 .venv`, then `uv pip install -r requirements.txt` (`pyproject.toml` holds the
same pins: `uv pip install -e ".[test]"` works too). The models run on a CUDA card; the tests run on a CPU. On
Linux, torch from PyPI is the CUDA build, about 7 GB installed. Model weights are downloaded by you from their
owners; none is shipped. Where each is found:

- **SAM 3 and SAM 2.1**: in the folder `$PERCEPT_WEIGHTS` names (else `weights/` here), as `sam3.pt` and
  `sam2.1_hiera_large.pt`. The store's writers check each file's SHA-256 against the pinned one and refuse another;
  the watch loads SAM 2.1 from the same file without that check. SAM 3's code is imported as installed, or from the
  checkout `$PERCEPT_SAM3_SRC` names.
- **DINOv2** is fetched by torch.hub into its own cache on first use; its file's SHA-256 is recorded in every answer's
  manifest, not checked against a pin.
- **MapAnything and Depth Anything V2** are fetched by Hugging Face into its cache at the revisions pinned in
  `percept/views/twoview.py` (`MA_REVISION`, `DA2_REVISION`). The answer command reads Depth Anything from the cache
  only, so fetch it once first:
  `hf download depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf --revision d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f`.

| Part | Model | Licence of the weights |
|---|---|---|
| Store writer | SAM 3, `facebook/sam3` `sam3.pt` (gated: accept Meta's terms on Hugging Face) | SAM License |
| Watch; older writer | SAM 2.1 hiera-L, `sam2.1_hiera_large.pt` | Apache-2.0 |
| Descriptor | DINOv2 ViT-B/14 with registers (torch.hub) | Apache-2.0 |
| Comparison | MapAnything, the Apache checkpoint | Apache-2.0 |
| One-view depth (the comparator, and the place lifted from one view) | Depth Anything V2 Metric-Indoor-Large | **CC BY-NC 4.0: non-commercial** |
| Optional, off: pose across a break | MASt3R | CC BY-NC-SA 4.0 |

The models' own code is installed from their repositories at the commits pinned in `requirements.txt` (SAM 2, SAM 3,
MapAnything, and MASt3R if used). MapAnything must be an editable install of a checkout at its pinned commit, since
the two-view model reads the checkout's commit and refuses any other:

    git clone https://github.com/facebookresearch/map-anything
    git -C map-anything checkout 3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9
    uv pip install -e map-anything

MASt3R, if its option is used, is a checkout at its pinned commit named by `$MAST3R_SRC`, checked the same way.

## Check the install

`pytest` runs the acceptance tests on a CPU in one to two minutes (175 tests; 166 pass and
9 skip without the dataset or a card). They hold the instrument to a known-perfect, an empty and a
deliberately broken input, run the whole answer path on hand-built scenes, and hold each function ported from the
studies to recorded outputs (`tests/views_golden.npz`, hand-built inputs only). Tests that need a card, the models
or the dataset's rows skip.

## Run the real-time setting

The default configuration, `realtime` (`percept/views/config.py`), is the one the held-out sets read: the two-view
model's own camera positions (no pose from the dataset), the store's lookup walking at most 4 kept frames, the watch
replaying every second kept frame, a replay limit of 342 kept frames past which the comparison answers, G(2), and
SAM 3's writer at 50 boxes. It needs a CUDA card with about 32 GB (it was timed on an RTX 5090), the weights above,
rows and frames rebuilt from your own copy of the dataset, and two calibration records (the comparison's operating
point and the watch's threshold). Those records are fitted on the development rows and are not shipped: you fit
them from your own rows (steps 4 and 5 below), and the commands refuse to answer without them, naming the command
that fits them. With them in place:

    python -m percept.views write SEQ STORES                                   # the store, SAM 3 at 50 boxes
    python -m percept.views watch answer SEQ --stores STORES --out ANSWERS.jsonl   # G(2), live models
    python -m percept.views score ANSWERS.jsonl --subset                       # one sequence's answers

`--configuration every-frame` runs the slower setting (every kept frame replayed, the walk capped at 8), and
`--cals FILE --watch-cals FILE` name calibration records other than the configuration's own. Each setting can be
overridden one at a time (`--walk-cap`, `--stride`, `--replay-limit`, `--k`); an answer's manifest records what ran.

## Rebuild and run from an empty folder, on your own copy of Aria Digital Twin

1. Obtain Aria Digital Twin from Meta under its licence; Meta's download page gives you a listing of signed
   download addresses. Install as above and fetch the weights.
2. Rebuild the rows, the frames and the records from your copy: [docs/rebuilding-rows.md](docs/rebuilding-rows.md),
   steps 1 to 7 (the split, the download list, two extractions, the rows and the photos). Point
   `PERCEPT_ADT_RECORDS` at the folder of records and `PERCEPT_ADT_UNITS` at the extracted frames. The development
   extraction is about 900 GB of downloads.
3. Write each sequence's store: `python -m percept.views write SEQ STORES`.
4. Collect each sequence's evidence on a card: `python -m percept.views evidence SEQ STORES --out EVIDENCE/SEQ.jsonl`
   (no calibration read: every row's comparison at the rule's 9 margins and, with a sighting, the watch at its 7
   thresholds).
5. Fit the two calibration records from the evidence of every row:
   `python -m percept.views calibrate --configuration realtime --evidence EVIDENCE/*.jsonl` (in PowerShell, which
   does not expand the pattern, give the files as `(Get-ChildItem EVIDENCE/*.jsonl).FullName`).
6. Call the rows from their evidence, `python -m percept.views call --evidence EVIDENCE/*.jsonl --out ANSWERS.jsonl`,
   or answer them live with the records in place (the section above).
7. Score: `python -m percept.views score ANSWERS.jsonl`, with `--subset` for some sequences' answers (the instrument
   refuses a partial reading otherwise).

Steps 4 to 7 are in [docs/rebuilding-rows.md](docs/rebuilding-rows.md) (steps 8 to 10 there), with the one depth
scale the row builders need, which you fit too. Your rows may be numbered differently from the project's (the guide
says why), and your numbers will match the project's only on the same development recordings. The two extractions
were run by the project through machine drivers that are not shipped; run here directly, they have not been re-run
from a clean copy of this repository. `--configuration earlier` runs the earlier configuration, given the dataset's
camera positions (help c, below). MultiScan's rows are rebuilt from your own copy as the guide's last section says;
the 3RScan set's builders are not in this release.

## Names in the code

The code's comments name the studies and development stages each part came from (study J, study W, S3, S5's
arm 6, route 10) and point to design documents in `docs/` that are not part of this release. They are provenance
labels: nothing here needs them. For this release a few comments and messages were edited to drop internal paths and
names. The code is as it ran but for three things: one depth scale fitted on the project's copy of the dataset, which
you fit yourself ([docs/rebuilding-rows.md](docs/rebuilding-rows.md)); one folder on the project's own machines,
dropped as the last place the weights are looked for; and, where they named internal files or folders, the wording
of a few refusal messages and one help text, two lists of files a script checks, and the status line of the
development manifest the rows chain writes. The rows chain's mode for the held-out share relies on project tooling
that is not shipped, so a reader rebuilds the development share or a subset of it, as the rebuild guide does. The
terms a reader does need:
the **development** share is the half of ADT's session units the work was developed on, and **reading** names the
held-out half, read once at a frozen design;
a **kept frame** is one of the 2.5 frames a second the store keeps; the **sighting** is the frame where the thing
was last seen, with its outline; **help** is what a run is given that video alone would not give -- (a) a window of
video to search, (b) the sighting, (c) the camera's poses -- and every answer's manifest names the help it used;
**G(k)** is the rule that sends a question with fewer than k kept frames since the sighting to the comparison and
the rest to the watch.

## Licences and terms

The project's own code is under the Apache License 2.0 (`LICENSE`); the copyright line and third-party terms are in
`NOTICE`. The default configuration downloads two weights that are not Apache: SAM 3 under Meta's SAM License, and
the one-view depth, Depth Anything V2 Metric-Indoor-Large, under CC BY-NC 4.0, which is non-commercial, so the
system as configured cannot be run commercially. Aria Digital Twin is used under Meta's licence, which does not
allow its rows, labels, frames or anything derived from it to be distributed without Meta's written permission;
this repository carries code only. MultiScan (CC BY-NC 4.0) and 3RScan (CC BY-NC-SA 4.0) are read only from your
own copy.
