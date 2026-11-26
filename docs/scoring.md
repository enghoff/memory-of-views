# Scoring hidden-or-gone answers

The instrument is `percept/views/score.py`. It imports numpy alone and nothing else of this repository, so it can
score any method's answers, not only this system's.

## The question and the score

Each question is about one thing at one moment, labelled **removed** (the thing was taken away; label 0) or
**covered** (it is still at its place and something hides it; label 1). A caller answers *gone* or *not gone*.

**Hidden-or-gone J** is the share of removed things called gone less the share of covered things called gone.
1 is perfect; 0 is a caller that ignores its input (always gone, never gone, or a coin); -1 is exactly backwards.
The second number always reported beside it is the **share of covered things wrongly called gone**, the error that
matters most to a user (a thing declared gone that is still there).

## Cue balance

Questions built from a dataset's own events carry cues that give the label away without looking at the scene. On
Aria Digital Twin these are the time from the sighting to the question (covered questions come soon after) and the
thing's size (only small things are hidden whole). `overlap_weights(X, label)` fits the probability e of *removed*
from such cues by one logistic regression and weights a removed question by 1 - e and a covered one by e. At the
fit, both labels have the same weighted mean of every cue, so a caller that reads only those cues scores about 0.
Weighted J is J with these weights. `weight_ok` says whether a weighting is usable.

## Scoring your own answers

```python
from percept.views import score as SC
answers = [("q1", True), ("q2", False)]                 # (question id, called gone)
truth = {"q1": {"label": 0, "unit": 0, "weight": 1.0},   # label 0 removed, 1 covered; unit: an index of the
         "q2": {"label": 1, "unit": 1, "weight": 1.0}}   # recording session the question comes from
print(SC.score_answers(answers, truth))
```

Every question in `truth` must be answered exactly once, and no other: a missing, repeated or unknown id is
refused, so a caller cannot drop the questions it finds hard. The result holds J and the share of each label called
gone; given session resamples, `score_answers(answers, truth, W=SC.boot_weights(U))` with U the number of sessions,
it adds J's 95% interval from resampling the sessions (`unit`) with replacement.

`python -m percept.views score FILE` scores this system's answer records (one JSON object a line, as
`python -m percept.views answer` and `watch answer` write them) against the rows it was asked.

## A caller with a threshold

A caller with an operating point to tune is read by `Arm`, cross-fitted: the sessions are in two fixed halves, the
point that maximises weighted J on one half is read on the other, and the two test halves are pooled. Intervals are
given with the points fixed and again with them refitted inside each resample. `outcome` is the three-way rule used
for a paired difference between two callers.

## The tests

`tests/test_views_score.py` holds the instrument to a known-perfect caller (J 1), an empty one (J 0) and one with a
single property broken, before any method is read with it.
