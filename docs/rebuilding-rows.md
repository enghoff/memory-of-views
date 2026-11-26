# Rebuilding the rows from your own copy of Aria Digital Twin

Aria Digital Twin (ADT) is Meta's dataset. Its licence allows research use in named fields and does not allow its
rows, labels, frames or anything derived from it to be distributed without Meta's written permission. So this
repository carries the code that built the rows, and you run it on your own copy. Obtain the dataset from Meta, with
your own download addresses (a JSON file of URLs, as Meta's download page issues it: the *listing* below).

**Status.** The commands below take you from the listing to the records and frames the package reads. The scripts
are the ones that built the rows the results were read on. Their comments were edited for this release to drop the
project's internal paths, machine drivers and planning notes; their code is as it ran but for the same names where
code held them (two refusal messages, and two drivers dropped from the list of files `support_real.py read` checks)
and one depth scale the project fitted on its own copy of ADT, which is not shipped and which you fit yourself
(below). What has been checked: from the project's own extraction of the development share, steps 4 and 6 below
rebuilt the four records its results were read on, identical byte for byte, and step 2 gave the same download lists
its machines were given. The two extractions (steps 3 and 5) ran on rented machines through drivers that are not
shipped; here you run the same scripts directly, and they have not been re-run end to end from a clean copy of this
repository. Steps 8 to 10 (the last section) go on from the stores: the evidence of every row, the calibrations fitted from it and the calls and score. These steps were run end to end on one rented card for four development sequences (77 rows), from empty folders to a score with no record of the project's: the rows came out the same as the project's by content (some numbered differently, as "Your rows may differ slightly" below explains), and under the project's calibrations the calls equalled the project's own on 76 of the 77 rows.

## What the package reads

`percept/views/adt.py` reads four records from the folder `$PERCEPT_ADT_RECORDS` names, and the extracted frames
from the folder `$PERCEPT_ADT_UNITS` names (one folder a sequence). Missing either, it stops and says which.

| Record | What it holds | Keys read |
|---|---|---|
| `adt_census_split.json` | each sequence's session unit and its share: `development`, or `reading` for the held-out share | `sequences: {seq: {unit, share}}` |
| `study_j_rows.json` | the deciding questions, by sequence | `sequences: {seq: {unit, rows: [{row, uid, L, t, label, event, box}]}}`: the thing (`uid`), the sighting frame `L`, the question frame `t`, `removed` or `covered` |
| `study_j_photos.json` | the photo of each thing, taken in another session unit | `photos: [{uid, unit, seq, frame, vis, box}]` |
| `cue_balance_weights.json` | each row's cue-balance weight and its two cues | `key: [[seq, row, L, t]]`, `label`, `w`, `gap_s`, `area_px` |

Each unit folder holds `kept.npz` (the kept frames: every 12th of the 30-a-second stream, rectified to a 512-pixel
pinhole of focal 256, as JPEG, with the camera's pose and ADT's instance map), `frames.npz` (each question's
frames L and t, with the thing's mask at L) and `j.json` (the record and each row's window). Their layout is in the
docstring of `experiments/study_j_extract.py`.

## The route, step by step

Run from the repository's root, with Python 3.12 and `requirements.txt` installed. The two extractions also need
`projectaria-tools==2.4.0`; they are run with `python -I` and take the folder of the code they import
(`experiments`) as their first argument. Below, `LISTING.json` is Meta's listing, `SPLIT.json` the split step 1
writes, `RECORDS` the folder the records go to, and `R8` and `JX` two working folders with room for the
extractions' outputs and their temporary files.

1. **The split** of sequences into session units and shares, from the sequence names alone:

       python experiments/adt_census_split.py LISTING.json SPLIT.json

2. **The download list** for route 8's extraction: one record a file, every development sequence's ground truth,
   online calibration, rendered depth, segmentation and raw recording (about 900 GB for the 115 development
   sequences):

       python experiments/adt_listing.py LISTING.json SPLIT.json urls_r8.json --groups extract

   Add `--sequences SEQ,SEQ` to try a few sequences first. The list carries your signed addresses: keep it private.
   Each extraction deletes the list it was given when it finishes, so write a fresh one for every run.
3. **Route 8's extraction**: which frames each question reads, their labels from ADT's rendered twin, and the
   frames rectified to a pinhole camera. Each sequence's files are fetched, unpacked under `$ADT_TMP` (default
   `R8/tmp`) and deleted once read:

       python -I experiments/support_real_extract.py experiments R8 urls_r8.json SPLIT.json WORKERS

   It writes `R8/out/units/<sequence>/` (`units.json`, `frames.npz`) and `R8/out/<sequence>.json`, each sequence's
   record or its error. The project's run of the whole share took 41 minutes on a 32-core machine with 256 GB of
   memory, 12 workers and `$ADT_TMP` in memory.
4. **The rows**: the eligible rows (a thing resting on a support, a mask of at least 25 pixels at the sighting L,
   at least half its old box inside the frame at the question t), the removed and covered rows among them, and the
   cue-balance weights fitted on them, with the split copied beside them:

       python experiments/adt_rows.py rows R8/out/units RECORDS --split SPLIT.json

   Without `--sequences` every development sequence must have its units; with `--sequences SEQ,SEQ` it builds those
   sequences only (below).
5. **Study J's extraction**: the kept frames, each question's frames and each thing's photo candidates, for the
   sequences with a deciding row:

       python experiments/adt_listing.py LISTING.json SPLIT.json urls_j.json --groups extract --with-rows RECORDS/study_j_rows.json
       python -I experiments/study_j_extract.py experiments JX urls_j.json SPLIT.json RECORDS/study_j_rows.json WORKERS

   It writes `JX/out/units/<sequence>/` (`kept.npz`, `frames.npz`, `j.json`) and records in `j.json` a SHA-256 hash
   of each question's frame and mask, and of each kept frame route 8 also made, so they can be compared with route
   8's; nothing in the route makes that comparison for you.
6. **The photos**: each sequence's `j.json` gathered as `RECORDS/j_records/<sequence>.j.json`, then one photo per
   thing and session unit, from a kept frame of another session unit:

       python experiments/adt_rows.py photos JX/out/units RECORDS --split SPLIT.json

7. **Point the package at them**: set `PERCEPT_ADT_RECORDS=RECORDS` and `PERCEPT_ADT_UNITS=JX/out/units`, then write
   each sequence's store with `python -m percept.views write SEQ STORES` (a graphics card; the README's "Run it on
   your own copy").

`python experiments/adt_rows.py check RECORDS OTHER` compares two records folders by content, each record's status
line aside, and exits non-zero if they differ: for a rebuild against an earlier one, or a colleague's.

**A subset of sequences.** Steps 2 to 6 take a few development sequences to try the route before fetching the
share: `--sequences` in steps 2 and 4, and step 5's list follows the rows. Each sequence's rows are the same as in the
whole share's records, but the cue-balance weights are fitted on the subset's rows alone and the photos drawn among
its sequences alone (a thing seen in only one of its session units has no photo), and every record's status line
says it is a subset. Pick sequences from at least two session units (two numbers `seqNNN`), and enough rows that
removed and covered rows overlap on the two cues, or step 4 refuses the weights' fit. Answers on a subset are scored
with `python -m percept.views score FILE ... --subset`, which says the score is not a reading.

**One setting you fit yourself.** `revisit_geometry.py`'s G0rec arm multiplies Depth Anything V2's metric depth by
one scale for the whole development share. The project's value was fitted on its copy of ADT and is not shipped.
After step 3, fit yours with `python experiments/support_real.py scale FRAMES_ROOT DEPTH_ROOT --out scale.json` (the
median, over the development share's lifting masks, of each mask's median ratio of ADT's rendered depth to the
model's) and set `PERCEPT_G0_SCALE` to the `scale` it writes. `revisit_geometry.py features` refuses without it; no
other arm and no other script reads it.

**Your rows may differ slightly from the project's.** The project's own route 8 units were extracted before a
correction to the label test and relabelled afterwards (188 of 5,884 candidate rows changed label); the extraction
here applies the corrected test as it runs, so across the whole share some rows may be numbered differently. A fresh
extraction of two sequences gave the project's frames and masks byte for byte, study J's units identical in every
array, and the same 56 deciding rows.

The census of every thing's stays and sightings (`experiments/adt_census_run.py`, from a list written with
`--groups census`) counts the events of each share; the rows do not need it.

The scripts call the held-out share `reading` (it is read once, at a frozen design, by each study's `read` step).
`adt_listing.py` lists it only with `--frozen COMMIT`, a commit whose extraction and rows code equals your working
tree's, both extractions refuse it unless a frozen commit is given, and `adt_rows.py` builds the development share
only. Work on the development share unless you are making such a reading.

## From the stores to a score: evidence, calibrations, calls

Answering reads two records fitted on the development rows: the comparison's operating point (which of the rule's
9 margins, and the free share at or above which a thing is called gone) and the watch's logit threshold, each fitted
on one half of the session units and read on the other. No copy of the package carries them. You fit them from your
own rows in three more steps, in the measured real-time configuration (`--configuration realtime`, the default):

8. **The evidence**, on a graphics card (the real-time configuration holds about 31 GB of card memory), for each
   sequence:

       python -m percept.views evidence SEQ STORES --out EVIDENCE/SEQ.jsonl

   It runs the answer path with no fitted point and reads no calibration. For every row it records the comparison's
   free share at each of the 9 margins and whether the remembered place had a footprint in the current view, and,
   where the thing has a last sighting, the watch's call at each of its 7 logit thresholds (a different threshold
   can pick a different latest sighting). The depth scale is the two-view model's own (1.0; `--depth-scale` gives a
   constant of your own). It runs both parts on every row, so its time is not the answer's latency.
9. **The calibrations**, fitted from the evidence of every row of your records folder:

       python -m percept.views calibrate --configuration realtime --evidence EVIDENCE/*.jsonl

   (In PowerShell, which does not expand the pattern, give the files as `(Get-ChildItem EVIDENCE/*.jsonl).FullName`,
   here and in step 10.) It writes `views_calibration_realtime.json` and `views_watch6p_s2_calibration.json` into the records folder (or
   `--out-dir DIR`): each half's point, the first best under the cue-balance weights on that half's rows. It refuses
   evidence missing a row, a margin or a threshold, evidence made under other settings, a half with no weight on
   removed or covered rows, and a record already there that holds another fit (`--force` replaces it).
10. **The calls and the score**, without a card:

        python -m percept.views call --evidence EVIDENCE/*.jsonl --out ANSWERS.jsonl
        python -m percept.views score ANSWERS.jsonl

    Each row is routed as the system routes it (the watch when at least two kept frames lie between the sighting
    and the question, up to 342) and read at the point or threshold its own half did not fit. On a subset, score
    with `--subset`: a sample this small is not a reading. With the records in place,
    `python -m percept.views watch answer SEQ --stores STORES --out FILE` answers the same rows live.

The tests and the smoke example (`python -m percept.views.smoke`) run without the dataset;
`tests/test_views_refit.py` checks these three steps on built rows, among them that the calls made from the
evidence equal the system's own answers at any calibration.

## MultiScan

`experiments/fresh_rows/` builds questions from MultiScan's rooms scanned twice (CC BY-NC 4.0, read from Hugging
Face with your own token: set `HF_TOKEN` or log in with `hf auth login`, after accepting the dataset's terms).
Its rows are geometry only; the scans, annotations and rows are not distributed.
