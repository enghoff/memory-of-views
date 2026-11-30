# Is it still there, hidden, or gone? A measurement and a reference system for one ordinary camera

The report that accompanies this repository, in its final edition of 30 November 2026 (the first edition was of 25 November). It describes the measurement, the system that is its reference implementation, what the system scored on development data and on three held-out sets, the help it still takes, its limits, and a limited check in a home kitchen that is not held-out material (section 8). Every number comes from the project's own readings. The per-question records behind them are derived from datasets whose terms do not allow them to be distributed, so they are not in this repository; section 9 says what can be reproduced from here.

## Summary

This report describes a measurement and a system for one question. From one ordinary moving camera's video, the system is asked about a thing it saw earlier: is it still at its place, at its place but hidden behind something, or gone from its place? The measurement scores two kinds of call together. One is how often things that really left their place are called gone. The other is how often things that are only covered are wrongly called gone. The gone-score J is the first share less the second. It runs from -1 to 1: 1 is perfect, and 0 is no skill, which is what a caller that always says gone, or never does, scores. A search of the published work found the rule and the parts already in print, but no published measurement of this pair of calls on real video from one ordinary camera. We are about 70% confident of that, as of 22 November 2026 (section 2).

The system, the memory of views, is a reference implementation built from released models, with nothing trained. It keeps a store of the regions it saw. It watches a thing with a tracker while the video continues, and it compares the remembered view with the current one in a two-view reconstruction. The configuration it delivers runs in real time: on Aria Digital Twin's development data it scores 0.688 and wrongly calls 5.1% of covered things gone, and 95% of its answers come within 1.34 s on one 32 GB RTX 5090. Those rows were read many times while the system was shaped, so development figures are optimistic; the held-out figures below are the ones to quote.

**That configuration was frozen with every bar and then read once on each of three held-out sets, on 24 and 25 November 2026. It passed on one, was inconclusive on one, and failed on one.** In every case the system is told when and where the thing was last seen.

| Held-out set | What it tests | Verdict | Gone-score J (95% interval) and its floor | Covered things wrongly called gone and its ceiling |
|---|---|---|---|---|
| Aria Digital Twin: 26 new sessions, 3,809 questions | continuous video, in the places the system was developed in | **pass** | 0.648 (0.587 to 0.704); floor 0.580 | 4.3% (3.2 to 6.1); ceiling 11.6% |
| MultiScan: 202 reader-confirmed cases in 54 rooms | a second dataset and camera, across a break between two visits | **inconclusive** | 0.347 (0.151 to 0.571) on the 91 cases an outline audit left; 0.338 (0.223 to 0.454) on all 202; floor 0.355 | 16.7% (5.5 to 28.6) on the 91; 14.4% (7.8 to 21.4) on all 202; ceiling 21.9% |
| 3RScan: 325 reader-confirmed cases | a third dataset, across a break | **fail** | 0.338 (0.214 to 0.464) on the 143 cases the audit left; 0.319 (0.235 to 0.406) on all 325; floor 0.355 | 2.3% (0.0 to 6.0) on the 143; 3.5% (1.1 to 6.3) on all 325; ceiling 21.9% |

On Aria Digital Twin the real-time system passes every bar bound for it, two of them only by the rule's stated allowance (section 6.1). So the configuration is confirmed on continuous video in the development's places, which on this share means in effect one apartment: 3,759 of the 3,809 questions are there. Across a break the result differs. On MultiScan the verdict is inconclusive, because an audit of the outlines flagged 111 of the 202 cases, too many for the rest to decide. On 3RScan the system fails: it scores 0.272 below a reference given the dataset's camera positions, where 0.115 is allowed, and the required gain of two views over one view's depth is excluded. The system verdict fails under the per-dataset depth scales frozen before the reading; at the single scales fitted on Aria Digital Twin it would be inconclusive, while the geometry and set verdicts fail either way. On both break sets the system shows skill, its interval lying above 0, but it loses the remembered place far more often than the reference does. That is consistent with its own estimate of where the camera stands after a break, the limit measured during development, though the comparison does not isolate that cause. **Answering across a break, the design's distinct claim, is not confirmed.** On both break sets the system is given the thing's last sighting with its outline projected through the dataset's camera positions, and whether the labelled place lines up with the later frame was verified on no case.

Against a tracker alone the gain is narrow and has one source. Given the same frames, the system led a tracker by 0.076 on the held-out sessions (0.079 on development), but a tracker given twice the real-time system's frames is level with it. Every differing call is on a question asked within about a second of the sighting, which the two-view comparison answers; later, the system's watch is the tracker. What the design adds beyond a tracker is those early answers, an answer across a break where no tracker can run (not confirmed, above), and a store a question can be put to after the fact; the measurement itself adds a stated rate for wrongly calling covered things gone. Two settings read beside the headline lead it on the held-out sessions by about 0.09: the slower every-frame setting, and a fusion that calls gone when either the tracker or the comparison does, which wrongly calls 13.1% of covered things gone against the system's 4.3%.

**The system is incomplete: it is told when and where the thing was last seen**, because finding that sighting itself missed twice (section 7.1). In use the sighting is a tap or a box on an earlier frame. Its other limits are measured: it cannot say "not seen"; its answer saying where a moved thing went is experimental; it does not tell similar things apart well; a second capability could not be tested; and the gain of two views over one view's depth is shown with one reconstruction model only and, inside the full system, shrinks to +0.013.

**A limited check in a home kitchen** (section 8). Open trial sessions recorded with a headset's camera, a sense check and not held-out material, show that the whole chain runs on video from a real home. On the first trial's four cases beside its two controls (one gone, one covered, and two unchanged things in plain view, which the gone-score does not count) the system as released was wrong every time, every question being answered by the two-view comparison after a long gap. A diagnosis puts the wrong calls in the system: the comparison tends to call a thing still in plain view gone, which the gone-score does not measure, and across the gap the system lost the remembered place, the limit the held-out break sets showed.

## 1. The question and the measurement

**The question.** Someone films a room with one ordinary camera: no depth sensor, no lidar, no motion sensors. Later the system is shown a photo of a thing it saw and asked about the thing's place. The thing may still be there and in view. It may still be there but covered, with something now in front of it. Or it may be gone from its place: taken away, or moved elsewhere and perhaps still in view. The answer must come from the video alone.

**What the labels mean.** A *covered* question is about a thing still at its place with something in front of it. A *gone* question (called "removed" in the code) is about a thing that moved more than 10 cm with its old place now seen empty. Gone does not mean out of sight. On Aria Digital Twin's gone questions the thing is still visible in the question's frame on 68%, a median 0.86 m from its old place; on MultiScan's, on 29%. So the class is called "gone from its place", and readings report how the call splits by whether the thing is still in view. A thing removed and its old place then covered cannot be decided from two views by anyone, and is not in the scored questions.

**The score.** The gone-score J is the weighted share of gone things called gone, less the weighted share of covered things wrongly called gone. It runs from -1 to 1. A caller that ignores its input scores 0, whether it always says gone (100% less 100%) or never does; perfect is 1. Rows are weighted so that the thing's size and the time since it was last at rest tell a caller nothing about the label: one logistic regression of the label on the log of the time since the sighting and the log of the thing's outline area gives each row an overlap weight, so that both cues have equal weighted means between the labels and a caller linear in them reads about 0 (`overlap_weights` in `percept/views/score.py`; "w1" in the code). On Aria Digital Twin the regression uses both cues; across a break, where the time between visits is no cue the system has, it uses the outline's area alone. On each held-out set the weights are fitted on that set's own rows, from labels and cues only, never from any system's calls. Without the weights a caller could score by noticing, for example, that long gaps are more often gone. The weighting balances those means and nothing more, and it does not describe the mix of questions a household would meet. Every headline also gives J counting every row once, and no gain is claimed that fails under either. How to score any caller's answers is in [scoring.md](scoring.md).

**Why covered beside gone is the measurement.** Calling a thing gone is easy whenever it cannot be seen. A system that does so finds every removal, and wrongly announces "gone" for every thing that is merely behind something. The useful and difficult part is to call gone only when the evidence shows the place empty, and to hold back when the place is hidden. A score that counts removals alone rewards the eager caller; a score that sets covered things aside never sees its error. J puts both on one scale, so that a false "gone" on a covered thing costs as much as a missed removal.

## 2. Related work, and what is new

**The parts are published.** The system is not new as an architecture.
- A store of regions that never tracks: RELOCATE (Khosla et al., CVPR 2025, arXiv 2412.01826) builds SAM's regions with pooled DINO features before any question; SegVLAD (Garg et al., ECCV 2024, arXiv 2409.18049) keeps a flat index of SAM segments with DINOv2 descriptors.
- The free-space rule, "if the camera now sees past where the thing was, it is gone; a nearer surface means it may still be there": Eden and Cooper (2008, for line segments), Khronos (Schmid et al., RSS 2024, arXiv 2402.13817, with a depth sensor), "Detecting Invisible People" (Khurana, Dave and Ramanan, ICCV 2021, arXiv 2012.08419, one camera's depth, for people), SceneDiff (Wu et al., arXiv 2512.16908, ordinary video, the nearer case left "ambiguous"), the visibility test of Dinya et al. (arXiv 2511.16282) and SceneVGGT, GOLDILOCS (Friedlander, Shamir and Fried, ICLR 2026) and STILL (Xie, Li and Meng, arXiv 2611.18734). Argos (Xu et al., arXiv 2610.10181) states the principle in words.
- One reconstruction serving several uses is the stated selling point of MapAnything (Keetha et al., 3DV 2026, arXiv 2509.13414) and its kind.
- Paired rates of removals found and unchanged things kept, on real video from a moving vehicle: traffic signs (Hazelhoff, Creusen and de With, VISAPP 2014; Zhanabatyrova et al., arXiv 2109.12131, and a 2025 follow-up) and crosswalks. **The closest published measurement** is Bu, Mertz and Dolan, "Toward Map Updates with Crosswalk Change Detection Using a Monocular Bus Camera" (IEEE Intelligent Vehicles Symposium 2023), which drops crosswalks that could not be seen rather than labelling and scoring them. With depth cameras or lidar, robot maps have scored the same pair (PBD-AG, HiPer, Chamelion, among others).
- Labelled sets of hidden-but-present things exist for other questions: "can you see it?" (BEYOND3D, arXiv 2609.34630) and "where is it?" (OSNOM). A forecasting line (the persistence filter, FreMEn, Perpetua, PreSIST, Motion Belief Action, arXiv 2611.12113) scores "is it still in place?" for things not seen, without looking at the place. LT-Mem (2026) scores moved against unmoved things on real monocular indoor video, as one event score with no hidden label.

**What remains open is narrow:** the gone-or-not call scored on a labelled set of hidden-but-present things, beside things that left their place with the old place seen empty, on real video from one ordinary moving camera. A thing covered while its place is in view has no near neighbour. A reviewer would most likely cite OSNOM as the precedent. So the contribution is an incremental evaluation in a setting where the field has methods and partial measurements: labelled cases of both kinds, a score that sets one against the other, and an analysis of what the decision needs from geometry. It is not a new idea, architecture or kind of score. Review by people in the field is the real test.

**How sure, and what was read only in summary.** Our confidence that no such measurement was published by 22 November 2026 is about 70%, a judgement after three rounds of search, each followed by an adversarial review that looked for the paper that would contradict it, not a statistic. Four or more groups published close work in the two months before the check, so the claim always carries its date. The readings were made by language-model readers from the papers' own PDFs, each told to quote the table or sentence behind any "scored"; where two read the same paper they agreed. About 57 works were read in full as extracted text, about 35 in part, and 16 could not be obtained. Figures were viewed in only three papers; elsewhere anything shown only in a figure was read from its caption. Three works that could matter were read only at abstract level: Cuevas et al. (IEEE TIP 2017), "Object Covisibility Graph" (SII 2025) and Pollard and Mundy (CVPR 2007), all with fixed or depth cameras or known camera positions by their abstracts. Paywalled vehicle-venue papers were not read in full; retail, warehouse, inspection and assistive work were searched mostly through search summaries, patents and vendor pages; and robotics proceedings off arXiv are thinly covered.

## 3. The system as delivered

The memory of views has three working parts and a rule that routes each question between them. Nothing in it is trained: it runs released models as they are, and fits a few thresholds and scales on labelled development rows.

```
 one camera's video (30 frames a second; every 12th frame kept, 2.5 a second)
   |
   v
 THE STORE  -- on every kept frame: the regions seen (SAM 3's detector, 50 boxes),
   |            each with an appearance vector (DINOv2); it never tracks
   |
 a question: a photo of the thing, the current frame, and the thing's
   |          last sighting (its frame and outline), declared (7.1)
   |
   +-- under 2 kept frames (about 0.8 s) since the sighting --------+
   |                                                                |
   |   THE COMPARISON: find a stored view of the thing at its place,|
   |   reconstruct it with the current frame (MapAnything, two      |
   |   views, no camera positions), carry the remembered region     |
   |   into the current frame, and ask whether the camera now sees  |
   |   past where the thing was (gone) or a nearer surface (hidden) |
   |                                                                +--> gone / not gone
   +-- 2 or more kept frames since the sighting -------------------+
   |                                                                |
   |   THE WATCH: a tracker (SAM 2.1) started on the thing at its   |
   |   sighting follows it over the stored frames to the question   |
   |   (every second one in real time; past 342 kept frames the     |
   |   comparison answers instead); its latest sighting is judged   |
   |   against the remembered place                                 |
   |                                                                |
 across a break in the video (nothing joins the two visits): the store and the comparison only
```

**The store** keeps, for every kept frame, the regions SAM 3's detector proposes, a DINOv2 vector for each and the frame itself, about 315 to 440 KB per second of video.

**The comparison** walks the stored frames, starting with the 40 s before the sighting, for a view of the thing at its remembered place; the walk stops after 8 kept frames, or 4 in the real-time setting. MapAnything reconstructs that view and the current frame together. It is given the camera's intrinsics but no positions, and places the current camera relative to the stored one itself. The remembered region, carried into the current frame, is the footprint. Where the current view sees past the thing's old surface on more of the footprint than a fitted threshold, the call is gone; a nearer surface means hidden, not gone.

**The watch** follows the thing from its sighting to the question, and one two-view pass judges its latest sighting against the remembered place, so it too uses no dataset positions. It joined the system after a tracker given the same sighting beat the comparison alone on development, 0.678 against 0.572 on the gone-score.

**The route.** The code calls the routing rule G(2): a question asked under 2 kept frames after the sighting goes to the comparison, every later one to the watch. The two fail in different places. Under 1 s the tracker has almost nothing to see and reads 0.278 against the comparison's 0.662; over 10 s the remembered view is old, and the tracker reads 0.715 against 0.39. Across a break in the video, such as a return to a room days later, no tracker can run, and the store and the comparison answer alone.

**The models**, fetched from their owners, none shipped:

| Part | Model | Licence of the weights |
|---|---|---|
| The store's writer | SAM 3's detector | Meta's SAM License (gated; each user accepts it) |
| The store's appearance vector | DINOv2 ViT-B/14 with registers | Apache-2.0 |
| The comparison | MapAnything, Apache checkpoint | Apache-2.0 |
| The watch | SAM 2.1 large | Apache-2.0 |
| One view's depth, for the comparator the system is measured against | Depth Anything V2 Metric-Indoor-Large | CC BY-NC 4.0 (non-commercial) |

**The real-time setting** is the configuration the held-out sets read and this package's default (`realtime` in `percept/views/config.py`). It is G(2) with:
- the store written by SAM 3's detector at 50 boxes a kept frame;
- the system's own camera positions, the two-view model's relative poses, never the dataset's;
- the walk capped at 4 kept frames;
- the watch replaying every second kept frame;
- a replay limit of 342 kept frames (about 137 s) between the sighting and the question, past which the comparison answers. It is where a question's own replay and judging pass would reach the 2.0 s latency bar on the RTX 5090, and it cuts no development question, whose longest gap is 321;
- the thing's last sighting, its frame and outline, given as a declared input (section 7.1).

Across a break the same configuration answers with the store and the comparison alone, the walk capped at 4 there too. It runs on one 32 GB RTX 5090. The every-frame setting (`every-frame`), the watch on every kept frame and the walk capped at 8, is more accurate and too slow, and is read beside it on every set.

## 4. Development data and the bars fixed before the held-out readings

**Development data.** Aria Digital Twin's development rows: 3,754 questions (1,031 gone, 2,723 covered) from 108 recordings in 26 sessions, filmed in one apartment and one office, with the removals staged and filmed being made. The labels come from the dataset's digital twin. A row is a thing resting on a support, with an outline of at least 25 pixels at its sighting and at least half its old box in the question's frame. Intervals on development are 95%, from resampling the 26 sessions. Thresholds are cross-fitted, each half of the sessions scored at the point fitted on the other, unless a figure is said to be in-sample (fitted on all rows), which describes development and tests nothing. The rows were read about ten times while the system was shaped. The dataset's other half, 26 further sessions of the same two places, was kept out of all development and read once (section 6). The code's comments name the development stages S0 to S7; the held-out confirmation is S6.

**The bars**, frozen on 23 November 2026, before the stages they judge were read. They were set from a reference: the same program run on stores it wrote itself, but given the dataset's sighting and camera positions, which reads 0.743 (0.696 to 0.788) on the gone-score and wrongly calls 6.6% of covered things gone. For G(2) on continuous video:
- a gone-score of at least 0.580;
- at most 11.6% of covered things wrongly called gone;
- the store's chosen view showing the thing at its place on at least 56.9% of questions;
- a total loss of at most 0.115 in gone-score against that reference, paired on the same questions;
- the comparison at least 0.10 above one view's depth on the same views, its interval's lower end above 0.

For the store and the comparison alone, which answer across a break, the bars are a gone-score of at least 0.355 and at most 21.9% of covered things wrongly called gone, with the same loss and gain bars. The floors stop the system falling too far below its reference; they do not show it beats simpler alternatives. G(2)'s floor sits below a tracker alone given the same help (0.678), so the floors cannot show that the system adds anything over a tracker; section 5.3 measures what it adds.

**How a held-out verdict is read.** The rules were written before any held-out set was read, and every later change to them was also made before any read, with no bar, floor, threshold or band changed. A bar of the form "at least X" passes when the point is at least X and the interval's lower end is no more than 0.05 below X, fails when the interval's upper end is below X, and is inconclusive otherwise; "at most" is the same with the signs turned. The 0.05 is the smallest difference in J the work treats as meaningful, and 5 points for a share. So a pass is an acceptance screen: the point is on the right side of the bar and the interval reaches no more than 0.05 past it, which does not show that the true value meets the bar. The two-view gain uses its own rule: pass when the point is at least 0.10 and the lower end above 0, fail when the upper end is below 0.10, inconclusive otherwise; its pass leaves gains below 0.10 compatible. The two paired bars are also read counting every row once, and one that passes under the weighting and fails counting every row is inconclusive. The absolute bars also have every-row values fixed with them (on Aria Digital Twin a gone-score of at least 0.606, at most 13.8% of covered things wrongly called gone and at least 48.6% at its place; across a break a gone-score of at least 0.350); these are reported beside, a miss is named with the verdict, and they decide nothing. A set's system verdict passes when every system bar passes and fails when any fails; its geometry verdict is the two-view gain's class; the set passes only if both do. Intervals come from 10,000 resamples of the set's sessions or rooms, with the weighting refitted in each. The sets are never pooled, one set's pass does not rescue another's fail, thresholds are never refitted on held-out labels, and every eligible question counts, a question the system cannot answer taking the fixed call "not gone". Skill is reported separately: the gone-score's lower end above 0. Read beside, deciding nothing: the every-frame setting; a tracker alone at every kept frame and at every second kept frame, always both; the tracker-or-comparison fusion; and, across a break, the reference given the dataset's positions.

**What each held-out set can show.** Aria Digital Twin's share can show that the system carries to new sessions of the same places on continuous video, with intervals of about 0.06 either way; a system 0.05 above its floor would pass that floor about nine times in ten. It cannot show new places or things, real time, or a change nobody filmed. The two break sets are a second and a third dataset across a real break, but their gone-score is known only to about 0.12 to 0.19 either way, so they can show skill more readily than a pass, and:
- *Their outlines may sit sideways off the thing*, since they are projected through the dataset's own position estimates. A blind marker (a language model, checked on seeded known answers) boxed each thing as it is seen, and a case is flagged when the outline sits off by more than a quarter of the thing's size, or cannot be measured, at the sighting, the query photo's frame or near the place at the question's frame. On MultiScan's 34 development cases the outlines sat a median 9 pixels off at 480 by 360 (10% of the thing's size), and 15 of 34 (44%) were flagged. When over a quarter of a set is flagged, its verdicts are read on the unflagged cases only, with all cases beside at equal prominence; if too few remain (the usable minimum is 55 gone and 80 covered cases, each class in 28 rooms), every verdict is inconclusive whatever the score. "Not flagged" never means correct: the labelled place at the question's frame could be verified on no case.
- *The headline measures the whole chain*: the store, the walk to a stored view, the system's own pose between the two visits and the comparison, given the declared sighting projected through the dataset's positions.
- *The covered share is flattered*, because cases that lose the remembered place take the fixed answer "not gone", which is right for covered things.
- *Their provenance.* The cases were proposed by geometry and confirmed by blind readers, both language models. MultiScan's set failed its own reader protocol at the adjudication stage and at a third reader, and is delivered on its two blind readers under six recorded departures from that protocol; its two readers agreed on 96% of gone and 89% of covered candidates (Cohen's kappa 0.88 and 0.69, where 1 is perfect agreement and 0 is chance). On 3RScan's returns to rooms scanned again later, two blind readers confirmed 325 of 589 drawn candidates, agreeing on about 90% of verdicts (kappa 0.80 for gone and 0.79 for covered), each right on 97% of its seeded known answers. Readers' agreement measures repeatability, not truth.
- *Depth scales.* On the break sets the reference's and one view's depth scales were fitted on each set's own open development cases before the held-out reading, because at the single scale fitted on Aria Digital Twin one view's depth read about half the true depth there. The system itself reads no fitted scale. The reading at the single scales is given beside.

**The card.** The system's answers depend slightly on the graphics card's family. Run on three development recordings as though they were held out, with every card stage on an RTX 4090, the card type development's stores were written on, the system's calls equalled development's on 339 of 341 shared questions (99.4%, against a bar of 97%); on an RTX A5000, on 326 of 341 (95.6%, under the bar), the first difference in the store SAM 3 writes. So about 4% of calls shift between card families: every held-out card stage ran on an RTX 4090, and parity was read again at the frozen code, 339 of 341 again.

## 5. Development results

All figures in this section are on the development rows of section 4, from a system told the thing's last sighting; shares are of weighted rows.

### 5.1 The two settings

| G(2), the last sighting supplied | Gone-score (95% interval) | Counting every row once | Covered things wrongly called gone | Gone things called gone | 95th percentile of answer time, RTX 5090 |
|---|---|---|---|---|---|
| **Real time**: walk capped at 4, watch on every second kept frame | **0.688** (0.628 to 0.751) | 0.752 | 5.1% (3.3 to 7.8) | 73.9% | **1.34 s** (1.01 to 1.61); bar 2.0 s, passes |
| Every frame: walk capped at 8, watch on every kept frame | **0.763** (0.709 to 0.819) | 0.797 | 4.0% (2.3 to 6.0) | 80.3% | 2.47 s (1.89 to 3.00); fails |

Both settings hold every frozen floor. In the real-time setting the store's view shows the thing at its place on 62.8% (floor 56.9%), and the comparison beats one view's depth on the same views by 0.20 (0.16 to 0.25; bar 0.10). Watching every second frame costs 0.074 (0.035 to 0.118) against every frame, nearly all of it gone things missed. Against the frozen reference the losses of every stage add to 0.055 of the 0.115 budget; with the thresholds refitted in each resample that figure's interval reaches 0.128, past the budget. Whether a gone thing is still in view barely changes the call: with the reference's help G(2) calls gone 81.4% of gone things still seen in the question's frame and 82.1% of those showing under 38 pixels, against 6.6% of covered things. The held-out reading code, run on these rows in-sample, gives the real-time setting 0.688 (0.627 to 0.750), a loss of 0.069 (0.025 to 0.112) against the reference and a two-view gain of 0.195 (0.150 to 0.247): a rehearsal on rows the system was shaped on, not evidence that it would pass.

### 5.2 What each development stage removed

| Stage | What it removed or showed | Result on development rows |
|---|---|---|
| One program | The study scripts become one program, video frames in, answers out | Reproduces the studies within 0.01 in all six configurations |
| No search window | No longer told which stretch of video to search | No detectable cost: +0.006 (-0.050 to +0.066) |
| The store's writer | SAM 3's detector replaces SAM 2.1's automatic masks | The thing stored during its stay on 94.5% of rows against 75.9%; with the reference's help, G(2) 0.762 against 0.743 |
| Own camera positions | The dataset's positions removed from the lookup, the comparison and the watch | G(2) 0.763, every floor held; a gain of 0.020 (-0.008 to +0.051) on the frozen reference |
| Own sighting | An attempt to stop supplying the last sighting | **Missed twice**: the sighting stays supplied (section 7.1) |
| Real time | The whole pipeline live on one rented card | Missed at every frame (2.47 s); reached with the walk at 4 and the watch on every second frame (1.34 s), for 0.074 of accuracy |
| Matched comparison | Simpler and published alternatives on the same questions | None better on the gone-score; the lead over a tracker alone is narrow (5.3) |
| A second capability | Placing the camera on a return to a changed room, from the same store | Not testable on the data available (section 7.6) |

Help still in use: the last sighting, its frame and outline; the camera's intrinsics, from its calibration as for any calibrated camera; and thresholds fitted on development rows read many times.

### 5.3 Against simpler and published methods

Each alternative was read once on the same 3,754 questions, with the same sighting, from the store's own chosen views; the system here is the every-frame setting, 0.763. The difference, the system less the alternative, is classed by a rule fixed before the reading: "ahead by the margin" when its interval lies above 0 and the point is at least 0.10; "ahead" when its interval lies above 0; "equivalent" when the whole interval lies within 0.10 of 0; "not separated" otherwise.

| Alternative, read alone | Gone-score (95% interval) | Counting every row once | The system less it (95% interval) | Class |
|---|---|---|---|---|
| The comparison alone | 0.538 (0.435 to 0.616) | 0.632 | +0.225 (+0.150 to +0.308) | system ahead by the margin |
| One view's depth in the same rule (dataset positions) | 0.326 (0.249 to 0.410) | 0.379 | +0.437 | system ahead by the margin |
| The tracker alone, every kept frame | 0.685 (0.624 to 0.737) | 0.788 | +0.078 (+0.047 to +0.108) | system ahead, under the margin; level counting every row (+0.009, -0.005 to +0.024) |
| **Gone if the tracker or the comparison says so** ("6F" in the code) | 0.735 (0.606 to 0.800) | **0.831** | +0.028 (-0.015 to +0.128) | **not separated; ahead of the system counting every row, by 0.035 (0.007 to 0.062)** |
| SceneDiff's rule on the system's reconstruction | 0.496 | 0.618 | +0.267 | system ahead by the margin |
| The visibility test of Dinya et al. and SceneVGGT, same reconstruction | 0.560 | 0.655 | +0.203 | system ahead by the margin |
| Khurana et al.'s depth-ratio test (dataset positions) | 0.399 | 0.486 | +0.364 | system ahead by the margin (no shuffled check) |
| Several stored views in one reconstruction | 0.513 | 0.516 | +0.250 | system ahead by the margin |
| MASt3R in the system's rule | 0.373 (0.281 to 0.436) | 0.495 | +0.390 | system ahead by the margin |
| Khronos's ray test | 0.047 | 0.232 | -- | description only: failed its control |
| An open vision-language model (Qwen3.5-9B) | 0.128 | 0.124 | -- | description only: failed its control |
| Appearance alone at the place | -0.003 | 0.003 | +0.766 | no skill |

- **No alternative is ahead of the system on the gone-score**, and against a tracker alone the lead is the narrow one below. The tracker-or-comparison fusion is level with it. It finds more gone things (90.0% against 80.3%) but wrongly calls 16.5% of covered things gone against 4.0%, past the 11.6% ceiling on exactly the error the measurement is about, so it was not adopted; it was read beside on the held-out sessions.
- **Inside the system, several simpler or published rules are equivalent to its own.** In the comparison's place inside G(2), the visibility test, SceneDiff's rule, Khurana et al.'s test, one view's depth and the several-views arm all class as equivalent, because there the comparison decides only a quarter of the questions, mostly easy ones. The visibility test, simpler and published, is equivalent at pair level too; it was not adopted because it gains nothing.
- **The control.** The current frame of every eighth question is replaced with another's; a method whose score barely falls draws its skill from somewhere other than the frame. Khronos's ray test and the vision-language model fail it, so their numbers are description only.
- **Not run:** π³, a second two-view model whose starting weights were trained on this dataset; one view's depth made consistent across views; SceneDiff's released code and whole method; STILL's reader.

**Against a tracker alone, at both frame budgets.** The tracker alone is SAM 2.1 followed from the declared sighting and judged by the watch's two-view pass, with no positions and no replay limit. Every operating point is fitted on all 3,754 rows: in-sample, describing development, deciding nothing.

| Frames each is given | System | Tracker alone | System less tracker (95% interval) | The same, counting every question once |
|---|---|---|---|---|
| Every second kept frame (the real-time setting) | 0.688 | 0.609 | **+0.079** (+0.051 to +0.109) | +0.012 (-0.002 to +0.027) |
| Every kept frame (the every-frame setting) | 0.763 | 0.685 | **+0.078** (+0.051 to +0.108) | +0.009 (-0.005 to +0.024) |
| The real-time system; the tracker at every kept frame | 0.688 | 0.685 | +0.003 (-0.046 to +0.050) | -0.035 (-0.062 to -0.009) |

At the same frames the system's watch is the tracker alone, so the calls differ only on the 938 questions asked fewer than two kept frames after the sighting, which the comparison answers (107 differ at every second frame, 115 at every frame). Counting every question once the lead shrinks to about 0.01, because the cue-balanced weighting counts those short-gap questions for more than their share. By the rule above the system is "ahead" at both equal budgets, short of the 0.10 margin, and "equivalent" to a tracker given twice its frames, which leads it by 0.035 counting every question once. This report therefore does not say that the system beats a tracker. What the design adds beyond one:
- **answers before a tracker has frames to follow**: under 1 s after the sighting a tracker reads 0.278 against the comparison's 0.662, and the whole lead lies there;
- **an answer across a break in the video**, where no tracker can run, from the store and the comparison alone, limited by the system's own pose between visits (section 7.5) and not confirmed on the held-out break sets;
- **a store a question can be put to after the fact**, by a photo or by a tap or a box on an earlier frame (section 7.1);
- **a measured rate for the error the measurement is about**: 5.1% of covered things wrongly called gone. A tracker judged by the same pass errs about as rarely (4.4% at every second frame, 3.3% at every frame), so what is new is the measurement, not a lower error.

### 5.4 What it costs in time

The real-time run played 30 development recordings at their own speed, 2,846 s of video with 231 questions arriving about one every 12 s, and answered every one with no error. Latency runs from the capture of the question's frame to its answer. The bar, 95% of answers within 2.0 s, is a chosen condition for an interactive service, not closed-loop control.

| Setting, card | 95th percentile of latency (95% interval) | Verdict |
|---|---|---|
| Real time (walk 4, every second frame), RTX 5090, 32 GB | 1.34 s (1.01 to 1.61) | passes |
| Real time, this package as shipped, RTX 5090 | 1.31 s (1.06 to 1.56) | passes |
| Every frame (walk 8), RTX 5090 | 2.47 s (1.89 to 3.00) | fails, the interval spanning the bar |
| Every frame, L40S, 48 GB | 3.39 s (2.04 to 3.82) | fails |
| Every frame, H100 PCIe, 80 GB | 4.06 s (2.99 to 5.95) | fails |
| Every frame, RTX 4090, 24 GB | does not fit: the pipeline allocated 30.6 GB at peak where it ran | -- |

The store keeps up: its per-frame work takes 0.21 s of every 0.40 s between kept frames, and its lag is 0.35 s at the 99th percentile against a bar of 3.0 s. The slow tail is the watch replaying a minute or more of video at the question, with later questions queued behind it; a larger card did not help, and the H100 was the slowest. The class of machine is one 32 GB RTX 5090, a single consumer card, not the top of what can be rented. The real-time setting allocates 30.6 GB at its peak, more than a 24 GB card holds, so it is expected not to fit one; the every-frame setting ran out of memory on a 24 GB RTX 4090, and the real-time one was not tried on one. The video was fed at its own speed through a timing harness that is not in this repository. Not tested: the real-time setting on other cards, cold starts, and streams longer than about two minutes; at an hour the store as written would not keep up, and the watch's kept features would reach about 150 GB. Writing the store with SAM 3 takes 0.39 s of an RTX 4090 per second of video. On an 8 GB card (an RTX 3070) the system answers offline only: an answer on the comparison's path takes about 1.26 s, and the watch's replay a median 1.25 s and a mean 6.5 s a question. On a 24 GB card (an RTX A5000) an answer across a break takes a median 0.83 s.

## 6. The held-out results

The one frozen configuration, the real-time setting of section 3, was read once on each held-out set on 24 and 25 November 2026, with every card stage on an RTX 4090. Each set has its own verdict.

| | Aria Digital Twin's held-out share | MultiScan's reader-confirmed set | 3RScan's reader-confirmed set |
|---|---|---|---|
| What it holds | 121 recordings, 192 minutes, 26 new sessions in the same apartment and office | 202 cases from a handheld tablet: 81 gone in 35 rooms, 121 covered in 39 rooms, 54 rooms | 325 cases, 155 gone in 94 rooms and 170 covered in 73, on returns to rooms scanned again later |
| What it reads | G(2) on continuous video | the store and the comparison across a break between visits | as MultiScan |

### 6.1 Aria Digital Twin's held-out share: pass on system, geometry and set

There are 3,809 questions (933 gone, 2,876 covered) in 26 held-out sessions, read by the real-time system with the last sighting supplied:

| Bar | Its value | Held-out (95% interval) | Verdict | Counting every question once |
|---|---|---|---|---|
| Gone-score | at least 0.580 | **0.648** (0.587 to 0.704) | pass | 0.718 (0.677 to 0.759); its every-row bar 0.606, met |
| Covered things wrongly called gone | at most 11.6% | 4.3% (3.2 to 6.1) | pass | 4.0%; its every-row bar 13.8%, met |
| The store's view showing the thing at its place | at least 56.9% | 67.6% (63.3 to 71.7) | pass | 60.4% (56.3 to 64.7); its every-row bar 48.6%, met |
| Loss against the reference, paired | at most 0.115 | 0.098 (0.063 to 0.140) | **pass, within the 0.05 allowance** | 0.025 (0.004 to 0.051) |
| Two views over one view's depth, same views and positions, every question to the comparison | at least 0.10, interval above 0 | +0.132 (+0.088 to +0.183) | **pass by the gain's own rule** | +0.170 (+0.126 to +0.215) |

Gone things were called gone on 69.2%. Three bars pass with their whole interval on the right side. Two pass only by their rules and are claimed so. The loss could reach 0.140, past the 0.115 budget by less than the 0.05 allowance; the reference reads 0.746 (0.695 to 0.796). The two-view gain's interval excludes zero but leaves gains between 0.088 and 0.10 compatible. The system shows skill, its interval lying above 0. Against development's reading (0.688, 0.628 to 0.751) the gone-score fell by 0.04, inside that interval, and the covered share went from 5.1% to 4.3%. The watch answered 2,758 questions and the comparison 1,051; no question lay past the replay limit.

**It rests in effect on one place.** Of the 3,809 questions, 3,759 are in the apartment and 50, all gone and none covered, in the office, so this verdict rests in effect on the apartment; no separate verdict by place was computed.

**Beside it, deciding nothing.** Each arm was read once on the same 3,809 questions, from the same sighting:

| Arm, held-out share | Gone-score (95% interval) | Covered wrongly called gone | The system less it (95% interval), class | Counting every row once |
|---|---|---|---|---|
| **The every-frame setting** | 0.741 (0.688 to 0.792) | 3.9% | -0.093 (-0.130 to -0.061), the arm ahead | -0.045, equivalent |
| **Gone if the tracker or the comparison says so (6F)** | 0.737 (0.671 to 0.790) | 13.1% | -0.089 (-0.136 to -0.047), the arm ahead | -0.106, the arm ahead |
| The tracker alone, every kept frame | 0.667 (0.613 to 0.715) | 2.8% | -0.019 (-0.063 to +0.029), equivalent | -0.028, equivalent |
| The tracker alone, every second kept frame | 0.573 (0.509 to 0.626) | 3.4% | +0.076 (+0.049 to +0.111), system ahead | +0.023, system ahead |
| The comparison alone | 0.573 (0.496 to 0.642) | 10.4% | +0.076 (+0.001 to +0.143), system ahead | +0.087, system ahead |
| G(2) with one view's depth in its comparison | 0.635 (0.576 to 0.688) | 4.5% | +0.013 (-0.002 to +0.032), equivalent | +0.017, system ahead |
| One view's depth in the same rule, same positions | 0.441 (0.371 to 0.501) | 13.5% | +0.132, the two-view gain above | +0.170 |
| Rendered depth in the same rule (the most any depth could give) | 0.696 (0.604 to 0.765) | 3.4% | -- | -- |

Two settings lead the headline system by about 0.09. The every-frame setting leads by 0.093, as it did on development (0.075), and is too slow for real time; counting every question once it leads by 0.045 and is classed equivalent. The tracker-or-comparison fusion leads by 0.089, where on development, in-sample, it was level with the real-time system (-0.028); it does so while wrongly calling 13.1% of covered things gone, three times the system's 4.3% and past the 11.6% ceiling. The system's lead over the comparison alone, 0.159 on development in-sample, is 0.076 here. These are point contrasts against development, described, with no test of the change.

At equal frames the system's lead over a tracker lies wholly in questions asked within a second of the sighting, as on development. Counting every question once, the system reads 0.386 there and the tracker at every second frame 0.006; from 1 to 10 s both read 0.745, and past 10 s both 0.731. A tracker given every kept frame leads the real-time system between 1 and 10 s (0.827), which is the cost of the stride, and is level with it overall. The trackers wrongly call 3.4% (every second frame) and 2.8% (every frame) of covered things gone, against the system's 4.3%.

The checks all held: the card parity of section 4; 200 of 200 questions answered the same from a store cut at the question as from the whole store; every answer kept to its permitted inputs; and no lookup reached a frame at or after its question. Four readings are unavailable on this share: the split by whether the thing is still in view, the split by whether it left on the frames between, a control that swaps the question's photo, and the own-sighting choosers of section 7.1. None decides anything; what the two splits would show is unassessed. Offline card time on the RTX 4090 was 4.97 s an answer for the system and 13.5 s for the reference, shared over the questions (not latency).

### 6.2 MultiScan's reader-confirmed set: inconclusive on system, geometry and set

The outline audit flagged or could not measure 111 of the 202 cases (55%), so the verdicts are read on the cases it did not flag: 37 gone in 22 rooms and 54 covered in 28. That is under the usable minimum of 55 gone and 80 covered, each in 28 rooms, so every bar is unavailable and every verdict inconclusive, as forecast before the reading. The figures below decide nothing and are given at equal prominence:

| | Bar | 91 unflagged cases | All 202 cases |
|---|---|---|---|
| Gone-score | at least 0.355 | 0.347 (0.151 to 0.571) | 0.338 (0.223 to 0.454) |
| Covered things wrongly called gone | at most 21.9% | 16.7% (5.5 to 28.6) | 14.4% (7.8 to 21.4) |
| Loss against the reference given the tablet's positions | at most 0.115 | 0.329 (0.093 to 0.565) | the reference reads 0.705 (0.582 to 0.820) |
| Two views over one view's depth | at least 0.10 | -0.019 (-0.157 to +0.129) | one view's depth reads 0.314 (0.178 to 0.453) |

The system shows skill on a second dataset and camera across a break: the gone-score's interval lies above 0 on the unflagged cases and on all 202. The required two-view gain was not established; its interval still admits 0.10. Of the 202, the comparison answered 147. The rest took the fixed "not gone": 31 because the remembered place fell outside the later frame, 22 because no stored view was found, and 2 for other reasons. The reference, given the tablet's positions, lost the place on 12. Counting the 14 cases gone with their place hidden as well (216 in all), at least 111 and at most 117 of the 191 answers with a view (58 to 61%) were read at the right place, and 72 to 73% of the 155 the comparison gave. The fixed "not gone" calls flatter the covered share. Counting every case once, the gone-score is 0.347 (0.153 to 0.560) on the unflagged cases, just under its every-row bar of 0.350, and 0.362 (0.246 to 0.482) on all 202. The every-frame arm, with the walk capped at 8, made the same calls. None of the 14 cases gone with their place hidden was called gone. Gone things were called gone on 57.9% when still sighted in the question's frame, 52.4% when partly in view, 40.6% under 25 pixels and 55.6% with no counterpart in the later scan, against 13.2% of covered things.

The audit flagged or could not measure 111 of 202 held-out cases (55%) and 15 of 34 development cases (44%); registration of the labelled place at t remains unverified on every case. The set failed its reader protocol as fixed, at the adjudicator and the third reader, and is delivered on its two blind readers under six recorded departures. The result measures the whole chain across the break, given the declared sighting: the frame with its outline projected through the tablet's positions. The splits by label quality that the protocol asked for (by reader, by room source, by the sensor's flags) were not computed; with every verdict inconclusive none could change one, but the skill finding's robustness to them was not assessed.

### 6.3 3RScan's reader-confirmed set: fail on system, geometry and set

The audit flagged 182 of 325 cases (56%). The 143 it did not flag (63 gone in 53 rooms, 80 covered in 45) meet the usable minimum and decide, with all 325 beside:

| Bar | Its value | 143 unflagged cases (95% interval) | Verdict | All 325 cases |
|---|---|---|---|---|
| Gone-score | at least 0.355 | 0.338 (0.214 to 0.464) | inconclusive | 0.319 (0.235 to 0.406) |
| Covered things wrongly called gone | at most 21.9% | 2.3% (0.0 to 6.0) | pass | 3.5% (1.1 to 6.3) |
| Loss against the reference given the dataset's positions | at most 0.115 | 0.272 (0.135 to 0.412) | **fail** | the reference reads 0.656 (0.577 to 0.737) |
| Two views over one view's depth | at least 0.10 | -0.039 (-0.114 to +0.033) | **fail** | one view's depth reads 0.357 (0.267 to 0.448) |

The system shows skill, its interval lying above 0. But it loses 0.272 to the reference, which reads the same declared outline with the dataset's refined positions (0.611 on these cases), and the required gain of 0.10 over one view's depth (0.378) was excluded. Of the 325 cases, 133 took the fixed "not gone" because the remembered place fell outside the later frame, against 20 for the reference. The system loses the footprint much more often than the assisted reference. That is consistent with the camera-position problem measured on development (section 7.5), but this comparison does not isolate its contribution, since the reference also differs in its lookup, its reconstruction given the positions, its scales and its operating point. The fixed calls also flatter the covered share.

**The system verdict's fail depends on how the reference's depth scale was set.** At the single depth scales fitted on Aria Digital Twin, read beside, the reference reads 0.530 and the loss 0.192 (0.059 to 0.329), inconclusive rather than failed. The geometry verdict, and so the set's, fails under either scale rule. The every-frame arm made the same calls on the deciding cases. Counting every case once, J is 0.340 (0.217 to 0.467) on the unflagged cases, below its every-row bar of 0.350, and 0.320 (0.235 to 0.408) on all 325.

**Known limit: placeholder camera intrinsics.** Found after the reading, from open material only: 6 of the 94 open scans (3 of the 47 open rooms, both scans of each) carry a placeholder colour camera in their recorded intrinsics (focal length 877.5 pixels at 960 pixels wide, against about 760 pixels fitted for that camera), and the pipeline hands the system the recorded values, so on such scans it was told a focal length about 15% too long. None of the 44 open development cases comes from those rooms. The held-out set's share was not checked, since that would open it. At the open rate (6.4% of rooms, upper 95% bound 15.7%), and even if every affected case became right, the gone-score could rise by at most 0.04 (0.10 at the bound): the loss (-0.272 against a budget of -0.115) and the gain (-0.039 against +0.10) would stay below their bars at their estimates, so the placeholder cannot account for the fail.

Every claim on this set is given the thing's last sighting in the earlier visit, its frame and its outline drawn through the dataset's refined positions. The audit flagged or could not measure 182 of 325 held-out cases (56%) and 19 of 44 development cases (43%); registration of the labelled place at t remains unverified on every case. The split by whether the thing is in view and the share read at the right place have no measure on this set.

### 6.4 What the held-out results permit

On continuous video in the development's places the system is confirmed. That means every acceptance screen bound for it passed within its stated tolerance on held-out sessions, not that each true value is shown to meet its bar, and on this share the places are in effect one apartment.

Across a break on MultiScan it is not judged: too few unflagged cases and rooms remained. Skill on that second dataset is claimed, since its interval lies above 0. On 3RScan, across a break with another camera, the store and the comparison miss the named bars, so the system's distinct claim, answering where no video joins, is not confirmed, and reach beyond the development's places is not shown. The two break sets agree in direction and are reported side by side, never pooled. On both the system kept skill but fell 0.37 (MultiScan) and 0.34 (3RScan) below the reference given the dataset's positions on all cases.

The geometry pass on Aria Digital Twin says that the comparison read alone gains on one view's depth by an estimate of at least 0.10, with an interval excluding zero. Inside G(2), one view's depth in the comparison is equivalent (+0.013, -0.002 to +0.032), and the gain rests on one model. Nothing held out remains on any of the three sets to confirm a repair. Every claim is about a system told the thing's last sighting.

## 7. The help it still takes, and its limits

### 7.1 It is told the last sighting

**The system is incomplete:** it is told the frame and outline at which the thing was last seen at its place. Every figure in sections 5 and 6 rests on that, and the held-out pass shows that the system answers well once told the sighting, not that it finds it.

Finding its own sighting was tried twice. The first choosers, the latest good match in view and a vote over places, missed their screen of 0.45: 0.413 and 0.444. Inside the whole system they read 0.370 and 0.402 against the 0.580 floor. Told only the sighting's frame number, the choice reached the screen (0.512), but the whole system still read 0.449. The second attempt measured a ceiling first: if the true latest stored region of the thing at its place is chosen for it, the system reads 0.713 (0.655 to 0.767) and holds every floor. So the store and the pipeline could carry an own sighting; the loss is in choosing. The best chooser, a learned scorer using how long each candidate stayed at rest and whether it still looks the same in the current view, picked the thing at its place on 62.8% of rows on six selection sessions, against 55.9% for the plain best match and roughly 80% looked needed by a rough planning estimate. What it rules out: choosing among stored regions by appearance, with or without evidence over time, on these stores. Most wrong choices on gone rows are the thing itself elsewhere, often in a hand; on covered rows, another thing. It does not rule out following each object as the store is written, or a learned re-identifier. So the question the system answers is "given when and where the thing was last seen, is it still there, hidden or gone?"

**How a user gives the sighting: point to ask** (`percept/views/ask.py`). The user scrolls back to an earlier frame where the thing is seen and taps it, or drags a box round it; SAM 3's interactive prompt turns that into an outline, and the frame and outline are the declared sighting. On 1,052 development rows from six selection sessions (441 sightings), a tap's outline overlaps the dataset's by a median 0.62 in intersection over union (1 is the same outline, 0 shares no pixel), a box's by 0.73. Small things, under 175 pixels of the 512 by 512 frame, are the weakness: a tap's median there is 0.34, often outlining a neighbour or the surface beneath, a box's 0.62, so a box is the gesture for them. The gone-score from the tapped outline is 0.734 against 0.740 from the dataset's, a difference of -0.006 (-0.077 to +0.063): no cost this check could see, though one under about 0.07 is not ruled out. That was read with the dataset's camera positions, not in the real-time setting, and with taps at the thing's centre; real, off-centre taps and taps on covered things are not measured.

### 7.2 It cannot yet say "not seen"

The store always returns its best match, so a thing it never saw is judged against the nearest-looking region and may be called gone from a place it never had. A third answer, "not seen", was designed and read. On twenty development sessions a stored thing's photo outscores a stranger's on 86% of pairs and a same-kind stranger's on 80%, where 50% would be no separation: far better than chance, not enough. A match threshold that keeps 95% of stored things answered still accepts 50.7% of strangers (46.9 to 54.9) against a bar of 33.2%, and its abstentions cost 0.064 on the gone-score (0.023 to 0.110) against an allowance of 0.033. No threshold met all three bars. What it rules out: a threshold on the appearance match as the way to say "not seen". The system as delivered answers every question.

### 7.3 It does not tell one thing from another well

Identity is the common cause behind 7.1 and 7.2. Matching the photo to stored views point by point was tried as the named fix: SuperPoint or DISK with LightGlue, and RoMa, each joined with the appearance match. On six selection sessions they rank a stored thing above a stranger on 87.3 to 87.5% of pairs and above a same-kind stranger on 84.6 to 85.2%, against a bar of 93% and 90%; the appearance match alone gives 87.9% and 85.2%, and DINOv3 does worse. The stored views are a median 54 pixels on their longer side and the photos 76; on the right thing the sparse matchers keep a median of only 12 consistent matches. The small views fit the miss but do not isolate it, and RoMa at the design's stricter gate was not read. What it rules out: these matchers, as configured, on views of this size.

### 7.4 "Moved, and where to" is experimental

Where the system calls a thing gone, it can look through what it stored afterwards and answer "moved, it is now where frame f showed it". The moved score is the weighted share of findable gone rows answered "moved" with the place within 0.30 m, less the weighted share of covered rows wrongly answered "moved"; it runs from -1 to 1, and always answering "taken away" scores 0. The chosen rule scores 0.285 (0.228 to 0.328) against a target of 0.4025, halfway from the plainest rule (0.190) to the ceiling (0.615). 45% of its "moved" answers are within 0.30 m, it wrongly answers "moved" on 4.39% of covered things (bar 4.444%), and it changes no gone-or-hidden call. The misses split three ways: another region (23%), the right thing with its place lifted more than 0.30 m off (19%), and an older view of the thing (11%). A perfect identity verdict alone would reach only 0.400. "Taken away" cannot be scored on this dataset, where only 3% of gone rows are never seen again. The answer is not in the released configuration.

### 7.5 After a break in the video, its pose is the limit

On continuous video the remembered region falls outside the current frame on 2.2% of rows with a view. Across a real break it is otherwise. On MultiScan's 34 open development cases, 10 gone and 24 covered in 14 rooms, each a return to a room on another day with the two frames typically 50 to 60 degrees and over a metre apart, the walk found the right stored view, yet the remembered place fell outside the later frame on about 30% of cases with a view (10 of 32; 9 of 31 in a re-run). Only 12 or 13 answers of 31 or 32, about 40%, were read at the right place. The cause is the translation in MapAnything's pose between visits: a median 15 degrees off in direction, and its length outside 0.8 to 1.25 times the true one on 19 of 32 cases.

Two fixes were bound to at most 15% lost and no covered thing newly called gone, and both missed. More stored views in the reconstruction lost 12 of 32 (37.5%); MASt3R's pose lost 9 of 31 (29%), right on the typical pair but failing outright on others. Each newly called one covered thing gone, and three cases are lost even under the true pose. Both are in the code, switched off and in no configuration (`MemoryOfViews(bridge=k)`, `MemoryOfViews(break_pose=...)`). The gone-score on these cases, counting each once, is 0.40, known only to about 0.3 either way. Those runs capped the walk at 8 kept frames; the released configuration caps it at 4, which on these 34 cases turns one right "gone", found at the walk's seventh frame, into the fixed "not gone", for an expected gone-score of about 0.30. On the held-out break sets the same symptom appeared (sections 6.2 and 6.3), though those comparisons do not isolate its cause. **Answering across a break is not confirmed.**

### 7.6 A second capability could not be tested

The same store and reconstruction were to show reach by placing the camera on a return to a changed room, against a specialist (MASt3R) on the same views. 3RScan's poses could not carry the test: across reasonable variants of the truth, the system-less-MASt3R difference moved 16 to 18 points against an allowance of 0.3 to 0.5, and even a reliable truth would need about 643 rooms for a 3-point margin. Described only, on 533 queries in 39 rooms, the system places 30.5% of query frames within 10 cm and 10 degrees against MASt3R's 38.1%, and 59.9% against 58.7% within 20 cm and 20 degrees.

### 7.7 The two-view gain rests on one model, and is small inside the system

The comparison beats one view's depth by 0.15 to 0.21 across the development readings, and by +0.132 on the held-out sessions, passing by its own rule with gains between 0.088 and 0.10 still compatible. That gain is the comparison's read alone. Inside the full system, where the watch answers most questions, putting one view's depth in the comparison's place costs only +0.013 (-0.002 to +0.032) on the held-out sessions, classed equivalent. And it is shown only with MapAnything: MASt3R in the same rule read 0.373 against one view's depth at 0.326, a difference of +0.046 (-0.054 to +0.125), not ahead on the gone-score, though ahead counting every row once (+0.115). This shows that this MASt3R pipeline did not establish the gain, not that the model lacks it; π³ was not run. On both break sets the gain was not shown (sections 6.2 and 6.3).

### 7.8 Other limits

Development covers two places with staged removals filmed being made, which favours the watch, and the held-out pass rests in effect on one of them. The weights balance two cues, so neither weighting is the mix of questions a household would meet. A memory of an hour or more was not run. About 4% of calls differ between graphics-card families (section 4), so every result names its card. The gone-score counts covered and gone things only, so how the system answers about a thing still at its place and in plain view is not measured: when the comparison answers alone it tends to call such a thing gone, as seen once on Aria Digital Twin and in the home check of section 8.

## 8. A limited check in a home kitchen

**What this is, and what it is not.** After the held-out readings, open trial sessions were recorded in a home kitchen with the colour camera of a Meta Quest 3 headset, whose app gave each instruction, as rehearsals for held-out sessions of the same kind. Those held-out sessions were not recorded, so this is the only check in a real home. In each of two trial sessions of 12 cases, things were put in named places on camera; then, with the camera off, some were hidden behind a cupboard door or a cover, some taken away and some left; then each place was looked at on a return, and each door opened and each cover lifted on camera to prove what was there. The cases are open development material, read without blinding by the language-model agents that diagnosed and fixed the faults they showed, and no gone-score is computed from them. What they can show is whether the whole chain runs on video from a real home and a camera other than the datasets', and where it breaks. Nothing here changes the held-out results of section 6.

**Recording worked after one round of fixes** to the headset app. The first trial lost half its cases to faults such as a mark counted twice and the wrong cupboard opened. In the second every mark landed on its thing (11 of 11), the camera delivered its frames at the rate set, and 10 of its 12 cases would have entered a held-out set (83%); the headset's own tracking held to within about 4 cm through a break with the headset taken off.

**The system run on the first trial.** The real-time configuration was run on the first trial's recording through a live server that is not in this repository, as a held-out reading would run: each case remembered at its put-down, from a tap at the mark made then, and asked at the return. It answered as released (one camera's video) and, beside it, given the headset's tracked position, as the reference of section 6 is given a dataset's positions. The adapter from the headset's records to the server is outside the system, and on this trial it supplied camera intrinsics fitted from two marks, since none were logged. All 10 cases that could be asked were answered by the two-view comparison: the return came 417 to 1,512 kept frames after the sighting, beyond the frames the watch replays, so the watch, which answers most questions on Aria Digital Twin, was not exercised, and the comparison, its depth scale and thresholds fitted on Aria Digital Twin's camera, ran on this camera for the first time.

**What it answered, and why.** Each case's comparison was then made again and taken apart against the headset's own record of where the thing and the camera were. Of the 6 cases that would have entered a held-out set, two are controls that are not scored at the return (a thing taken away and a cover then put on its place; a thing taken out of a cupboard shut again): from the return's view each looks exactly like a hidden thing, so a system reading the view must say "not gone", and both did. The other four are one gone thing, one covered thing and two unchanged things in plain view. The system as released was wrong on all four; given the headset's position it called the gone thing gone and was wrong on the other three. Both called the covered thing gone by small margins, and both called both unchanged things gone. Every wrong call lies in the system, not in the adapter or the recording, for two reasons:
- **A thing still at its place and in plain view tends to be called gone when the comparison answers alone.** The comparison calls gone when enough of the thing's remembered outline, carried into the return's view, has depth beyond the remembered place; the threshold, 0.35 of the outline (0.25 given the headset's position), has no margin behind the place, and the place is the middle of the thing's visible surface, so whatever of a thing still there lies behind that middle counts as free. On a test scene with exact depth and cameras a ball still in place reads 0.34 to 0.50. The threshold was fitted and confirmed on covered and gone questions only, since the gone-score does not score things still in view (section 1); the same had been seen once on Aria Digital Twin. Of the four things in view at the return (two unchanged, and two left in view by a cupboard opened in error), the system given the headset's position called all four gone, and as released three.
- **As released, the system lost the remembered place across the gap**, the limit of section 7.5. Its two-view pass put the thing a median 13% nearer than the headset measured and the return's camera 2 to 17 degrees off the headset's direction of travel, so the outline fell 7 to 42 pixels from where it belonged and missed the thing on three cases; that is why it missed the gone thing and called the covered one gone. Given the headset's position the outline fell within about 10 pixels on the things in view, and the covered thing was called gone because the pass put its depth 24% near. Two points stay open: one unchanged thing still reads about half free even with a margin behind its place, which is not fully explained, and the covered call given the headset's position sits on the threshold (0.26 on the server, 0.23 when the comparison was made again, against 0.25).

The adapter had one fault, fixed, that changed no answer. The intrinsics fitted from two marks and the headset's own positions are bounded, not ruled out: the headset drifts 2 to 4 cm across a break, as much as most of the system's direction errors. All ten questions were answered as after a break, the path the held-out readings did not confirm, and the covered case called gone is the very error the gone-score counts, on one case.

**A headset demonstration**, one live session at a dining table replayed through the same server, showed two things about this camera. One view's depth (Depth Anything V2) read the headset's frames about 1.6 times too far, so a place lifted from it needs a scale for each camera; one was fitted from the session without labels. And the tracker seldom finds a thing again once it has been out of the picture for more than a couple of seconds, on Aria Digital Twin (found on 30% of frames after such an absence, against 96% before one) as on the headset, so in live use a thing looked away from is usually answered "not seen, not gone" even in plain view. One session is an observation, not an error rate.

**What it cannot show.** How well the system does in a home. There are six usable cases and one demonstration session, in one home, all open and read without blinding by the language-model agents that fixed what they found; the camera is a headset's colour camera at head height, sending 2.5 frames a second at 512 pixels, with each place seen from a narrow range of angles. It is a sense check of the chain, not an accuracy: it shows that these failures happen in a home, not how often.

## 9. Reproducing it

**The code.** This repository, public since 26 November 2026 under Apache-2.0, holds the memory of views (`percept/views/`), its scoring code, which needs nothing else of the system (`percept/views/score.py`, [scoring.md](scoring.md)), the scripts that rebuild rows from a reader's own copy of Aria Digital Twin and of MultiScan (not 3RScan's), and the tests ([README](../README.md)). Its 175 tests run on a processor in one to two minutes with no data, 166 passing and 9 skipping for want of the dataset or a card, and a small synthetic example (`python -m percept.views.smoke`) runs the whole system on six rendered scenes with stand-in models in about 5 s.

**The package runs the system that was read.** Its default configuration is the real-time setting, the every-frame one selectable. The package's code is the code the held-out readings ran; the released copy differs only in comments and messages and in where it looks for weights, and one depth scale the row builders used, fitted on the project's copy of Aria Digital Twin, is left for the reader to fit. With no card, from development's saved evidence, the package gave the reading's call on all 3,754 development questions and its gone-score exactly, 0.68789 (every-frame 0.76298). Run live as shipped on one RTX 5090, it gave the reading's call on 185 of 186 questions from two development recordings, the one difference a two-view free share of 0.351 against 0.346 at a 0.35 threshold, and answered all 231 timed questions, 95% within 1.31 s. A route from a reader's own copy of Aria Digital Twin to scored answers ships with it ([rebuilding-rows.md](rebuilding-rows.md)): the split, the download list, two extractions, the rows and photos, the stores, then each row's evidence, the calibrations fitted from that evidence alone, the calls and the score. Run from empty folders on one rented RTX 5090 for four development recordings, it rebuilt their 77 questions the same by content as development's, and under the project's calibrations gave the project's calls on 76 of the 77 (98.7%, against a bar of 95%). The two extractions ran there through machine drivers that are not shipped; run directly from a clean copy of this repository they have not been tried.

**The dataset rule.** Aria Digital Twin's licence allows releasing code that rebuilds the rows from a reader's own licensed copy, and forbids distributing the rows, labels, frames, stores, outlines, weights or anything else derived from the dataset without Meta's written permission. So nothing derived from it ships: not the rows, not the per-question records behind this report's numbers, and not the thresholds fitted on the development rows, which a reader fits from their own rows. MultiScan (CC BY-NC 4.0) and 3RScan (CC BY-NC-SA 4.0) are likewise read only from a reader's own copy. The released code reproduces the instrument and the pipeline; it reproduces the headline numbers only with the same development recordings and the same cross-fitted thresholds, and the held-out numbers cannot be re-read as a test, since each held-out set has now been read.

## 10. What would come next

**The released system stays fixed as the reference against which other designs are measured.** None of the options below is planned for it, though a revision of the comparison's rule for things still in view (section 8) is being explored separately on open development material. Three were taken a step further in recent studies on open development material only, and none changed the system:
- **Across a break, two more routes to the camera's place.** Placing the later frame against several stored views at once put the remembered place right on 43 of 68 open break cases against 38 for the two-view MASt3R pose, short of its target with an interval reaching zero; given the stored views' true poses the same method reached 53, so it falls short in the stored views' own geometry. Keeping the earlier visit as a map instead failed: neither MASt3R-SLAM nor MASt3R's global alignment kept a usable map of most of 3RScan's kept frames, and the map kept the remembered place on fewer cases than the several-view pose solve. Both are tests of these implementations, not of the routes.
- **Re-finding a thing at its place** once the tracker has lost it, which would let the system say "seen now" about a thing in plain view after the camera looked away: on 892 development questions it said "seen" on 47.6% against 45.3% for the tracker alone, where 65.3% was needed, though a perfect appearance match at the same place would have reached 77.4%. It never touches the gone call, and stays off.
- **One record per object across visits** missed its bars three times; what it lacks is evidence that tells an object from the one touching it, the identity weakness of sections 7.1 to 7.3.

**The options named:**
- **Things still in view:** the comparison's rule given development questions that include things still at their place and in view, and a design for them (a margin behind the place tied to the thing's own depth, or a check that the thing is seen now before the comparison answers), judged on fresh data.
- **Across a break:** the camera's place after a break comes first. On both break sets the system kept skill but fell 0.34 to 0.37 below the reference given the dataset's positions, and nothing held out remains on either to confirm a fix, so one will need new held-out cases. Options still open: better geometry for the stored views, a mapper that keeps several maps through a break, or choosing between two poses by their agreement.
- **A faster watch, or a fusion held under the ceiling:** a tracker given every kept frame is level with the real-time system, and the every-frame setting and the tracker-or-comparison fusion lead it by about 0.09 on the held-out sessions, so a watch that reads every frame within real time, or a fusion that keeps covered things under the ceiling, is worth more than development suggested.
- **Finding the sighting itself:** follow each object as the store is written and take its latest view at rest, or learn a re-identifier.
- **Telling things apart:** keep larger, sharper stored views (the camera records 1,408 pixels a side against the stores' 512), train a re-identifier, or read the point-by-point check with RoMa at the stricter gate. These would serve "not seen", the sighting and "moved" together.
- **"Not seen" where the place is out of view:** check that the declared place projects into the current view.
- **"Moved":** a per-region identity verdict, plus a better place for the chosen view from several views' depth or from where the thing was seen to rest.
- **A second two-view model,** π³ or another, with its training exposure stated, and SceneDiff's whole method and STILL as comparators.
- **Longer memories:** a store that grows by doubling and a replay horizon for the watch, before any run of an hour.
- **A second capability** on a dataset with validated poses and far more rooms.
- **A depth-assisted variant** using a recording's own depth, reported beside the one-camera system, never in its place.
- **Review by people in the field,** the real test of the novelty claim.

## References

Methods and measurements cited (reading depth as in section 2; venues as the papers or their pages state them):
- Bu, Mertz, Dolan. Toward Map Updates with Crosswalk Change Detection Using a Monocular Bus Camera. IEEE Intelligent Vehicles Symposium, 2023.
- Hazelhoff, Creusen, de With. Mutation Detection System for Actualizing Traffic Sign Inventories. VISAPP, 2014.
- Zhanabatyrova, Souza Leite, Xiao. Automatic Map Update Using Dashcam Videos. arXiv 2109.12131.
- Eden, Cooper. ECCV 2008 (occluded beside changed line segments).
- Khurana, Dave, Ramanan. Detecting Invisible People. ICCV 2021, arXiv 2012.08419.
- Schmid, Abate, Chang, Carlone. Khronos. RSS 2024, arXiv 2402.13817.
- Wu et al. SceneDiff. arXiv 2512.16908 (v2).
- Dinya et al. arXiv 2511.16282. SceneVGGT (2026).
- Xu, Yoon, Zhou, Kim, Carlone. Argos. arXiv 2610.10181.
- Friedlander, Shamir, Fried. GOLDILOCS. ICLR 2026.
- Xie, Li, Meng. STILL: Is It Still There? arXiv 2611.18734.
- Khosla et al. RELOCATE. CVPR 2025, arXiv 2412.01826.
- Garg et al. SegVLAD (Revisit Anything). ECCV 2024, arXiv 2409.18049.
- BEYOND3D (Long Time No See). arXiv 2609.34630.
- OSNOM, arXiv 2404.05072. Lee, Ju, Kim. LT-Mem (LT-VQA), arXiv 2608.19059. Nguyen Canh, Zhang, Chong. HiPer ("Which Objects Stay?"), arXiv 2611.07662. Bao et al. PBD-AG, arXiv 2608.10449. Chamelion, arXiv 2602.08189.
- Motion Belief Action, arXiv 2611.12113; the persistence filter; FreMEn; Perpetua; PreSIST.
- Not obtained, read at abstract level: Cuevas et al., IEEE TIP 2017; Wang, Mikawa, Fujisawa, "Object Covisibility Graph", SII 2025; Pollard, Mundy, CVPR 2007.

Models: SAM 3 and SAM 2.1 (Meta); DINOv2 ViT-B/14 with registers (Meta); MapAnything (Keetha et al., 3DV 2026, arXiv 2509.13414); Depth Anything V2 Metric-Indoor-Large; MASt3R; SuperPoint, DISK and LightGlue; RoMa; DINOv3; Qwen3.5-9B.

Datasets: Aria Digital Twin (Meta, under its licence); MultiScan (CC BY-NC 4.0); 3RScan (CC BY-NC-SA 4.0).
