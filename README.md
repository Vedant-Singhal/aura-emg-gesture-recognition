# Calibration-free hand gesture recognition from a wrist EMG band

My solution to Kaggle's [Aura: Calibration-Free EMG Challenge](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg):
recognise six hand gestures (`rest`, `fist`, `open`, `point`, `pinch`, `thumb-up`) from 1.4 seconds of 8-channel wrist EMG,
with no calibration for the person wearing it.

| Stage | Macro-F1 | Place |
|---|---|---|
| Kaggle private leaderboard | **0.785** | **14th of 458 teams** |
| My best submission, which I did not select | 0.820 | about 5th |
| Live test on the wristband, 2 new users, 330 trials | 0.175 | 12th of 14 models |

The live result was barely above chance (0.167). The winning model reached 0.273. [What went wrong](#what-went-wrong-live)
is the most useful part of this project. The organisers' results are
[here](https://github.com/pieeg-club/Aura/tree/main/Kaggle_Challenge).

## Offline model

![Offline pipeline](docs/img/pipeline.png)

1. **Windows.** The middle 1.4 s of each guided gesture, cut the same way as the test set.
2. **Features.** About 190 handcrafted EMG and motion features, plus 8×8 channel covariances in five frequency bands.
3. **Removing the person.** Features are z-scored within each session. Covariances are re-centred on the session's own
   average and mapped to the Riemannian tangent space, which took LightGBM from about 0.69 to 0.75 in CV.
4. **Similar sessions only.** [TabICL](https://github.com/soda-inria/tabicl), a pretrained tabular model, gets only the
   training sessions most similar to the target session as context.
5. **Self-training.** Confident predictions from a stronger blend are added as labels for the target session's own windows.
6. **Decoding.** The recording protocol has six repetitions of each gesture, so labels are assigned per session to match
   those counts.

| Model (leave-one-session-out CV) | Macro-F1 |
|---|---|
| LightGBM | 0.736 |
| TabPFN, 6 nearest sessions | 0.769 |
| TabICL, 10 nearest sessions | 0.809 |
| + self-training on the blend's labels | 0.836 |
| **Final blend of two TabICL models** | **0.851** |
| Final blend without step 6 (plain arg-max) | 0.814 |

Steps 3, 5 and 6 use the whole test session at once, and step 6 also relies on knowing the protocol. That suited the
Kaggle test set but is impossible in real-time use, so the live model could not use any of them.

The illustrated write-up covers what did not work and how I picked the wrong submission. Read it
[on Kaggle](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg/writeups/14th-place-solution-tabicl-on-similar-sessions-a)
or in [docs/solution.md](docs/solution.md).

## Live model

[`live/aura_live`](live/aura_live) classifies one window at a time, using EMG only. It has no memory between windows and
no pretrained parts: five LightGBM models on tangent-space covariance features and gain-invariant EMG features. It takes
about 20 ms per window on a laptop CPU.

```bash
pip install -r live/aura_live/requirements.txt
```

```python
import sys; sys.path.insert(0, "live/aura_live")
from predict import predict

predict(window)  # numpy array (n_samples, 8) at ~220 Hz, or a DataFrame with columns ch1..ch8
```

## What went wrong live

This model scored 0.637 in leave-one-session-out CV and 0.175 on the real device. I found the likely reason only
after the results came out:

![Per-session F1 against distance to the most similar training session](docs/img/session_distance.png)

- **CV was not testing new people.** Many training sessions have a near-twin: another session with almost the same signal
  signature, probably the same person or armband position. Holding out one session leaves its twin in training.
- **Sessions without a twin were already failing.** The 19 sessions with a close match average 0.74. The other 9 average 0.31.
  A new user is like those 9, so 0.31 was the more realistic expectation.
- **That still doesn't explain everything.** 0.175 is well below 0.31. The live trials came from different people and
  recording days, and only two testers took part. I can't separate those causes from the published results.
- **It mostly recognised rest.** Live recall was 62% for `rest`, but 24% for `open`, 18% for `point`, 11% for `thumb-up`,
  9% for `fist` and 2% for `pinch`.

- **It also had a bug, but a small one.** `log_mean` in `live/livefeat.py` clips negative values before a matrix exponential, so
  the covariance reference came out as the identity instead of the training average. Fixing it moves CV from 0.637 to 0.650, and
  sessions without a twin from 0.31 to 0.36. I left the code and model as submitted.

The data has no person IDs, so the twin explanation is inferred, and I chose the split after seeing the plot. Next time I would
cluster sessions by similarity first and hold out whole clusters.

Per-session numbers: [results/live_cv_by_session.csv](results/live_cv_by_session.csv).

## Repository

| Path | Contents |
|---|---|
| `src/` | data conversion and window features |
| `training/pipeline.py` | features, session normalisation, LightGBM baseline, CV |
| `training/tabular_main.py` | TabICL, TabPFN and self-training experiments |
| `training/build_kernels.py` | builds one Kaggle script per experiment |
| `training/final_blend.py` | builds the teacher labels and the final submission |
| `live/` | live model, its training code, CV and the session-distance analysis |
| `docs/` | visual write-up and the script that draws its figures |
| `results/` | CV reports and leaderboard scores of every submission |

### Reproducing it

The competition data is not included; download it from Kaggle after accepting the rules. TabICL runs need a GPU.

1. `python training/build_kernels.py --user <kaggle-username>`, then run `build/tabicl` and `build/tabicl_tx` on Kaggle.
2. Save their outputs to `runs/tabicl` and `runs/tabicl_tx`, then run
   `python training/final_blend.py teacher --out runs/teacher`.
3. Upload `runs/teacher` as a private Kaggle dataset named `aura-emg-teacher`, run `build/tabicl_tx2`, and save its output to
   `runs/tabicl_tx2`.
4. `python training/final_blend.py final --out runs/final`

From my saved kernel outputs, step 4 gives CV 0.8510 and exactly the file that scored 0.820. A fresh GPU run may differ slightly.

For the live model, unpack the data into `data/`, then run `python src/convert.py` and `python live/train_final.py`.
`pytest` checks the packaged model on synthetic input.

## Notes

- Part of `test_3` repeats a training recording. My first two submissions used those known labels. The host later removed those
  windows from scoring, and the final model does not use the labels, only the split between the repeated and new parts.
- I did not use recording artefacts such as mains hum to group sessions.
- Code is under the MIT licence. The competition data belongs to its organisers.
