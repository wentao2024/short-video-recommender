# Short-Video Recommender

A three-stage recommender (recall → rough ranking → fine ranking) for short videos, with an
evaluation designed to separate real personalisation from duration bias.

Built on [KuaiSAR](https://kuaisar.github.io/), a public log of recommendation impressions from
Kuaishou, a short-video app comparable to YouTube Shorts. No YouTube data is used.

## Pipeline

```
4.2M videos ──► Recall: 100 ──► Rough rank: 50 ──► Fine rank: 10
                ItemCF           logistic           LightGBM,
                + two-tower      regression         all features
```

**Two-tower recall** (PyTorch). The video tower encodes caption words, author and two category
levels. The user tower combines user attributes with the average vector of the last 20 enjoyed
videos. Training uses in-batch negatives with logQ correction, and retrieval is an exact search
over the full catalogue. Results are interleaved with ItemCF.

**Label.** A view is effective if at least 80% of the video was played, or the user liked,
followed or forwarded.

**Features.** User attributes, video duration and category, smoothed effective-view rates
(per video, author, user, user × category, user × author), an ItemCF similarity score and a
two-tower similarity score.

## Design decisions

**Duration bias.** The label depends on completion rate, and short videos are easier to finish.
A model can reach a good AUC by ranking short videos first. So the evaluation includes a
duration-only baseline and a ranker trained without duration.

**GAUC, not only AUC.** Global AUC also rewards telling active users from inactive ones, which
does not help order one user's feed. GAUC computes AUC per user and averages by impressions.

**No label leakage.** Data is split by time: 60% history, 20% ranker training, 20% test.
Features for the ranker training rows come only from the history period. Before testing, they are
recomputed on the first 80%. Splits never separate videos that share a timestamp, because
KuaiSAR stamps every video in a request with the same time.

**Two ranking tasks, two training sets.** Ordering videos that were shown and ordering videos that
were recalled are different problems. The first table below uses rankers trained on impressions.
The pipeline's own rankers train on recalled videos, labelled by whether the user effectively
viewed them in the following period.

**No video ID in the video tower.** 62% of videos appear only once in the log, so ID embeddings
would have little to learn from. Content lets the model place videos nobody has been shown yet.
Duration is left out because it is only known for videos in the recommendation log. For a new
video, having a duration at all would reveal that it gets shown later.

## Results

KuaiSAR-small, all users: 7.2M impressions, 25,877 users, 2.1M videos, 22 to 31 May 2023.
The last 20% of impressions by time (1.44M) are the test set.

**Ranking the videos users were shown**

| Model | AUC | GAUC | NDCG@10 |
|---|---|---|---|
| Popularity | 0.570 | 0.544 | 0.495 |
| Duration only (shorter first) | 0.654 | 0.685 | 0.591 |
| LightGBM: user + duration | 0.668 | 0.685 | 0.589 |
| LightGBM: + video / author statistics | 0.723 | 0.718 | 0.647 |
| **LightGBM: + user history (all features)** | **0.763** | **0.723** | **0.654** |
| LightGBM: all features except duration | 0.746 | 0.689 | 0.626 |
| Logistic regression, 6 features | 0.741 | 0.708 | 0.643 |
| LightGBM: all features + two-tower score | 0.764 | 0.724 | 0.655 |

- With only user attributes and duration, LightGBM is no better than sorting by duration.
- Video and author statistics give most of the within-user gain. User history adds a lot of AUC
  (+0.040) but little GAUC (+0.005), so much of it separates users rather than ordering a feed.

**Recall stage** (7,612 test users with earlier history; 51% of the videos they went on to enjoy
had never appeared in the log before)

| Method | Recall@50 | Recall@100 | Recall@100, new videos |
|---|---|---|---|
| Popularity | 0.0082 | 0.0131 | 0 |
| ItemCF | 0.0100 | 0.0163 | 0 |
| Two-tower | 0.0107 | 0.0171 | **0.0042** |
| **ItemCF + two-tower** | **0.0118** | **0.0186** | 0.0028 |

ItemCF and popularity choose from videos already in the log. The two-tower searches all 4.2M.

**Full pipeline, top 10**

| Recall | Rankers trained on | HitRate@10 | Shown in test | Effective if shown |
|---|---|---|---|---|
| ItemCF | impressions | 0.061 | 1.0% | 74% |
| ItemCF | recalled videos | 0.081 | 1.6% | 64% |
| **ItemCF + two-tower** | recalled videos | **0.119** | 2.8% | 57% |

- **ItemCF needed fixing first.** With plain cosine it lost to popularity, because videos with a
  handful of views got high similarity from chance co-views. A minimum of 20 positives per video
  and co-occurrence shrinkage raised Recall@100 from 0.008 to 0.025 on the validation period.
- **Sample selection bias.** Rankers trained on impressions had only seen videos Kuaishou chose to
  show, and made the ItemCF order worse (HitRate@10 from 0.076 to 0.061). Training on recalled
  videos raised it by 0.020 (95% bootstrap interval 0.014 to 0.026).
- **Two-tower** raised merged Recall@100 by 0.002 (0.001 to 0.003) and HitRate@10 by 0.038
  (0.032 to 0.045).
- **logQ correction matters.** After one epoch, validation Recall@100 was 0.020 with it and 0.004
  without it.

Where the two-tower gain comes from:

| Two-tower candidates | Two-tower score as a feature | HitRate@10 |
|---|---|---|
| no | no | 0.081 |
| yes | no | 0.082 |
| no | yes | 0.093 |
| yes | yes | **0.119** |

New candidates only help once the rankers have a signal to rank them by: new videos have no
view statistics. In the full version, new videos fill 8% of the top 10 and give 18% of the hits.

**How far to trust this.** The share of recommendations that were shown rises with HitRate@10,
while the share of those that were enjoyed falls. Part of the gain is therefore predicting what
Kuaishou would show, not what users like. Separating the two needs randomised exposure or an
online test.

Settings were chosen on the ranker training period, not on the test period. Models were trained
with a single random seed, and the intervals cover variation between users only.

## Run

Python 3.11. If LightGBM fails to import on macOS, run `brew install libomp`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download KuaiSAR-small (`KuaiSAR.zip`, 488 MB) from [Zenodo](https://zenodo.org/records/8181109)
and put `rec_inter.csv`, `user_features.csv` and `item_features.csv` in `data/`. The dataset is
for non-commercial use.

```bash
.venv/bin/python run_contrast.py --sample-users 5000   # about 20 seconds
.venv/bin/python run_contrast.py                       # all users, about 1 minute
.venv/bin/python run_contrast.py --two-tower           # adds two-tower recall, about 13 minutes on an Apple GPU
.venv/bin/python -m pytest                             # tests, no download needed
```

## Limitations

- Offline logs only contain videos that Kuaishou chose to show. A good recommendation that was
  never shown counts as a miss, so full-catalogue recall is a pessimistic estimate.
- Recalled videos that were never shown are treated as negatives. They are weak negatives, since
  the user might have liked them.
- User and video statistics are frozen at the start of the test period. A live system would
  update them continuously.
- The two-tower averages a user's recent videos and ignores their order. A sequence model is a
  natural next step.

## Layout

```
run_contrast.py               training, evaluation and ablations
src/data_loader.py            loading, label, time split
src/features.py               point-in-time feature snapshot
src/two_tower.py              two-tower recall
src/recommender_pipeline.py   ItemCF, rough ranker, fine ranker, full funnel
src/baseline.py               popularity and duration-only baselines
src/metrics.py                GAUC, NDCG, Recall, HitRate
tests/                        unit tests on synthetic data
```
