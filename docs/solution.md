# 14th Place Solution: TabICL on similar sessions, and why it failed live

Reading a hand gesture from someone's wrist, with no calibration, is hard. My models scored well on Kaggle and then fell to near chance on two new people. This post covers both halves.

![The host's live test, showing all 14 models answering one trial](https://raw.githubusercontent.com/pieeg-club/Aura/main/Kaggle_Challenge/images/video_thumbnail.png)
*The live test. In this trial the prompt was "point", and mine was one of two models to get it right. Image: [PiEEG](https://github.com/pieeg-club/Aura/tree/main/Kaggle_Challenge); [watch the video](https://youtu.be/AemgOgaBZrA).*

| Stage | Macro-F1 | Place |
|---|---|---|
| Private leaderboard | 0.785 | 14th of 458 |
| Best submission, not selected | 0.820 | about 5th |
| Live test, 2 new people | 0.175 | 12th of 14 |

Code and live model: [repo README](../README.md)

## The signal

Each sample is 1.4 seconds from 8 EMG channels around the wrist. The differences between gestures are subtle, and they shift with the person and the band's position.

![Eight EMG channels for one window of each gesture](img/emg_windows.png)

I cut training windows from the middle of each guided gesture to match the test set, and added crops shifted by ±0.4 s.

## The approach

![Six-step offline pipeline](img/pipeline.png)

**1. Features.** About 190 handcrafted EMG and motion features, plus the 8×8 channel covariance in five frequency bands.

**2. Normalise each session.** I z-scored the handcrafted features within each session. I also re-centred each covariance on its session's average before mapping it to the Riemannian tangent space. That took LightGBM from about 0.69 to 0.75 in CV.

![Windows from three sessions before and after re-centring](img/recentring.png)
*Sessions 1 and 18 overlap after re-centring. Session 5 splits into separate groups, so one average can't fix it.*

**3. Learn from similar sessions only.** TabICL is a pretrained tabular model that takes labelled examples as context. It did best with only the 10 training sessions most similar to the target.

**4. Let the session label itself.** I took the most confident half of a stronger blend's predictions and added them to the context, in 5 folds so no window saw its own label. TabICL's own labels gave little; the blend's labels took it from 0.809 to 0.836.

**5. Decode with the protocol.** Each session has six of each gesture and the rest is `rest`, so I assigned labels to match those counts. Without this, the final blend scores 0.814 instead of 0.851.

![CV score of each main model](img/cv_steps.png)

## How I picked the wrong submission

![CV against public and private scores for seven submissions](img/cv_vs_leaderboard.png)

Among my later submissions, a better CV mostly meant a worse public score but a better private one. About 20 changed predictions could move public by ±0.04. I knew that, and still kept v5 as a "safe" pick. My best-CV file would have placed about 5th.

## Then came the live test

![The live test protocol: 1.4 s window taken 0.8 to 2.2 s after GO](https://raw.githubusercontent.com/pieeg-club/Aura/main/Kaggle_Challenge/images/protocol_trial.png)
*One live trial. Image: [PiEEG](https://github.com/pieeg-club/Aura/tree/main/Kaggle_Challenge).*

Live models see one window at a time, so session normalisation, self-training and protocol counts were all off the table. I submitted a simpler LightGBM model that scored 0.637 in CV. Live, it scored 0.175, where chance is 0.167.

![Live recognition per gesture, my model against the winner](img/live_recall.png)

It was level with the winner on `rest` and `point`, close on `open`, and lost most ground on `thumb-up`.

### My CV wasn't testing new people

![Per-session score against distance to the most similar other session](img/session_distance.png)

Many training sessions have a near-twin, probably the same person or band position. Leaving out one session keeps its twin in training. With a close match the live model averaged 0.74; without one, 0.31. A new user looks like the second group.

The data has no person IDs, so this is inferred, and I chose the split after seeing the plot. It also doesn't explain the whole drop from 0.31 to 0.175.

### I also shipped a bug

While making the figures for this post, I found that the live model's covariance reference was wrong. A helper clipped negative values before a matrix exponential, so what should have been the training average came out as the identity matrix. The step did nothing.

Fixing it raises CV only from 0.637 to 0.650, and from 0.31 to 0.36 on sessions without a close match. So it cost a little, but it doesn't explain the live result.

## What I'd do differently

- **Hold out groups of similar sessions,** not single sessions.
- **Trust CV over a small public leaderboard,** once the CV matches the real test.
- **Build the live model first** if the final ranking is live. Most of my offline gains came from steps that can't run live.
- **Plot intermediate steps.** One picture exposed a bug that the scores never showed.

## What didn't work

- More than about 10 similar sessions, other similarity measures, bagging and feature selection
- CNNs: 0.735 at best, and no help in the final blend
- Large blends: the final two-model blend beat everything bigger

I didn't use recording artefacts such as mains hum to group sessions. My first two submissions did use known labels for the part of `test_3` that repeats a training recording; the final model doesn't.

Thanks to the PiEEG team for running a real live test. Questions welcome!
