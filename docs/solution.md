# 14th Place Solution: TabICL on similar sessions + teacher pseudo-labels

Thanks to the hosts for running this one. Cross-user EMG without calibration turned out to be a lot harder than I expected, and I learned a fair bit along the way. Here's roughly what I did, in the order I figured things out.

## How I validated

There are 28 training sessions and 5 test sessions. Since the whole point is generalising to new users, I used leave-one-session-out CV from day one and scored it with exactly the same decoding I used for submissions. It was painful to watch (my first models were around 0.66), but it ended up being a much better guide than the public leaderboard. It also turned out to be too optimistic about truly new users; see the update at the end.

For the windows: the test actions look like the middle 1.4 s of each guided segment, mean-centred per channel. You can confirm this because part of test_3 overlaps train_23. So I cut training windows the same way, and added crops shifted by ±0.4 s as extra training data.

## Features

I started with the usual handcrafted EMG features on the 20–100 Hz band (50 Hz notch): log RMS, MAV, waveform length, Hjorth parameters, zero crossings, a few relative band powers, mean frequency, channel correlations, plus some basic IMU stats. About 190 features per window.

On their own these barely transfer between people, because gain and electrode placement change from session to session. Z-scoring every feature within its own session fixed a lot of that and was the first real jump.

The second jump came from covariance features. For each window I computed the 8×8 channel covariance in five frequency bands. Then, per session, I took the mean covariance R and "re-centred" every window as R^-1/2 C R^-1/2 before projecting to the tangent space (matrix log, upper triangle). The idea is that every user's average state becomes the identity, so what's left describes how a gesture differs from *that person's* baseline. This is a known trick from the BCI transfer-learning literature and it worked really well here: my LightGBM went from 0.69 to 0.75 in CV.

## TabICL, trained only on similar people

This is where most of my score came from. I tried TabICL (the open-weights tabular in-context learner, `pip install tabicl`) on the session-z and tangent features, mostly expecting it to match LightGBM. It did better, and it got better still when I stopped giving it all the training sessions.

What I ended up doing: describe each session with a small signature (per-session medians of RMS, correlations and mean frequency), find the K training sessions closest to the target session, and use only those as TabICL's context. The intuition is that someone with a similar arm and electrode placement is a better reference than an average over everyone.

| Model | LOSO macro-F1 |
|---|---|
| LightGBM | ~0.73 |
| TabPFN 2, 6 nearest sessions | 0.769 |
| TabICL, 6 nearest sessions | 0.790 |
| TabICL, 10 nearest sessions, 32 estimators | 0.809 |

Going past ~10 sessions made it worse again. So did adding the augmented crops or un-normalised features to the context.

## Letting each test session label itself

The test sessions have no labels, but every window in a session comes from the same person. That is exactly the calibration data you're not allowed to collect, so I tried to get it from the predictions themselves.

For each session, I took the predictions of my best blend, kept the half of each class it was most confident about, and added those windows (with their predicted labels) to TabICL's context next to the 10 similar sessions. I did this in 5 folds so a window never sees its own pseudo-label.

Using the model's own predictions as labels barely helped. Using labels from the stronger blend helped a lot: 0.809 to 0.836 on its own. One thing that surprised me: for sessions with no close neighbour in training, keeping *fewer* pseudo-labels worked better than keeping more. I'd guessed it would be the other way round.

The same trick also improved LightGBM (0.736 to 0.789) and my CNN (0.699 to 0.735) individually, but adding them to the blend made it worse. My final blend ended up very simple: the self-trained TabICL and a 4-session TabICL, 50/50. CV 0.851.

## Decoding

Every session follows the same guided protocol: 6 of each gesture, and the rest of the windows are rest. So instead of taking the argmax per window, I solved an assignment problem per session (Hungarian algorithm, cost = −log p) that respects those counts. This gave a few points at every stage. To be fair, it relies on knowing the protocol, so it wouldn't work in a truly live setting, and as far as I know the host never ruled on it either way.

I also tried an iterative refinement inside each session (re-assigning windows to their nearest class centroid in tangent space). It helped some of my middle blends, but slightly hurt the final one, so I dropped it.

## Things that didn't work

- More than ~10 neighbour sessions, other ways of measuring session similarity, bagging over seeds and K, feature selection
- CNNs in general. My best was 0.699 with the tangent features fed in as a side input. Useful in early blends, gone by the end.
- Big greedy blends. They plateaued around 0.79 before TabICL came along, and later the two-model blend beat everything bigger.

I also chose not to use recording artefacts like mains-hum level or noise-floor patterns to group sessions. They might have helped on the leaderboard, but they have nothing to do with the hand, and the final ranking was supposed to be checked live with new users anyway.

## The part where I picked the wrong submissions

This is probably the most useful part of the post:

| Submission | CV | Public | Private |
|---|---|---|---|
| v5: LightGBM + LDA + CNN | 0.780 | 0.864 | 0.785 |
| v10: TabICL/TabPFN blend | 0.825 | 0.877 | 0.775 |
| v11: self-trained TabICL | 0.841 | 0.808 | 0.807 |
| v14n: teacher self-trained TabICL | 0.851 | 0.777 | 0.820 |

Private followed CV much better than public did, though not perfectly (v10 is out of order). Public went the opposite way for my better models. The public split was small enough that about 20 changed predictions moved the score by ±0.04, and I knew that, but in the last days I still went with the file that looked good on public as my "safe" pick.

That pick is the reason this post is titled 14th and not 5th. v14n, my best-CV submission, scored 0.820 on private, which would have placed 5th. I just didn't select it.

So, the lesson I'm taking with me: if your CV simulates the test setting, trust it over a small public leaderboard, even when it hurts to watch.

Stack: numpy/scipy, scikit-learn, LightGBM, TabICL, TabPFN 2.0.9, PyTorch. The heavy runs were on Kaggle GPU notebooks, and I blended locally from the out-of-fold predictions.

## Update: the live test

The hosts then ran the submitted live models on two new people. Mine was a separate LightGBM model that sees one window at a time, because session normalisation, self-training and protocol counts can't be used live. It scored 0.175 (12th of 14) after 0.637 in CV.

Looking back, my CV was not really testing new users. Many training sessions have a near-twin session that stays in training when the other is held out. On the 9 sessions without a close match, the live model averaged only 0.31. The [README](../README.md#what-went-wrong-live) has the plot.
