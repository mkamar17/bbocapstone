# Datasheet: Bayesian Black-Box Optimisation Capstone

**Creator/Maintainer:** Maryam Kamar  
**Course:** Imperial College Business School / Emeritus – Professional Certificate in Machine Learning and Artificial Intelligence  
**Status:** Updated through Round 10 of 13  
**Last updated:** 16.12.26

---

## 1. Motivation

This dataset records my progress in optimising **eight unknown black-box functions** with 2–8 input dimensions. The goal is to maximise each function using a limited number of queries.

The course supplied the initial observations and black-box environment. I created the remaining query history as part of my individual capstone work. No separate funding was received.

The dataset supports:

- Gaussian Process (GP) surrogate modelling.
- Comparing candidate queries using predictions and uncertainty.
- Exploration and local refinement of promising regions.
- Comparing predicted and actual results.
- Reproducing and evaluating my optimisation decisions.

---

## 2. Composition

Each observation contains an input vector **X** (values between 0 and 1) and the corresponding numerical output **y** returned by the black box.

| Function | Dimensions | Initial | My queries | Total |
|---|---:|---:|---:|---:|
| F1 | 2 | 10 | 10 | 20 |
| F2 | 2 | 10 | 10 | 20 |
| F3 | 3 | 15 | 10 | 25 |
| F4 | 4 | 30 | 10 | 40 |
| F5 | 4 | 20 | 10 | 30 |
| F6 | 5 | 20 | 10 | 30 |
| F7 | 6 | 30 | 10 | 40 |
| F8 | 8 | 40 | 10 | 50 |
| **Total** | — | **165** | **80** | **245** |

This is the complete query history available to me through Round 10, but only a **sparse sample of the underlying functions**.

There are no manual labels, personal information or human subjects. Outputs are the observed target values.

### Gaps and biases

Sampling is not uniform. Later queries increasingly concentrate around previously successful regions, leaving other areas relatively unexplored. This is particularly important for higher-dimensional functions such as F7 and F8.

F5 demonstrated this limitation clearly: after concentrating around one boundary, exploring the opposite corner in Round 10 produced a substantially better result.

No fixed train/test split is used because the dataset grows sequentially. I use approaches such as leave-one-out validation when comparing GP configurations.

---

## 3. Collection Process

Initial observations were provided by the course. I then selected **one query per function per round**, submitted it to the black-box system and recorded the returned output.

Queries were selected using a mixture of:

- GP predictions and uncertainty.
- Kernel and length-scale validation.
- Acquisition functions including UCB, EI and PI.
- Local refinement around strong observations.
- Deliberate exploration of uncertain or unexplored regions.

The strategy evolved as more results became available. Earlier rounds involved greater exploration, while later rounds increasingly used local refinement. GP predictions were not followed automatically; when a model proved unreliable for a function, I placed more weight on actual observations and directional trends.

The dataset has been collected throughout the capstone in **2026** and currently covers Round 10 of 13.

No human participants are involved, so consent, withdrawal and ethical-review requirements are not applicable.

---

## 4. Preprocessing and Cleaning

Inputs were already bounded between **0 and 1**, so no additional input scaling was required.

Raw input/output observations are preserved. Poor or unexpected results are not removed because they provide useful information about the search space and model accuracy.

Output normalisation may be applied during GP modelling, but this does not alter the stored raw observations.

There are no manually assigned labels or known missing observations.

---

## 5. Uses

### Intended uses

The dataset is intended for:

- Bayesian optimisation and surrogate modelling.
- Reproducing my capstone decisions.
- Comparing predictions with actual outcomes.
- Studying exploration versus exploitation.

### Limitations and inappropriate uses

The dataset should not be treated as a complete representation of the eight functions or used to assume that the best observed points are their true global maxima.

The queries were selected for **optimisation rather than representative sampling**, creating a bias towards regions that previously performed well. GP reliability also varies between functions, so predictions should not be treated as ground truth.

---

## 6. Distribution

The dataset, query history and analysis notebooks are available in this GitHub repository. The notebooks use comments and Markdown to document how my decisions developed across rounds.

The original function descriptions and course materials provide additional context but are **not part of this dataset** and remain subject to the course provider's intellectual property terms.

The repository is shared for educational purposes and no fee is charged for access.

---

## 7. Maintenance

I maintain the dataset using **Git and GitHub**. New queries, outputs and analysis are added after each round, with Git history providing version control.

The dataset will continue to be updated through **Round 13**. After the capstone ends, the final version will remain in the repository as a record of the complete optimisation process.

Any corrections to recorded data will be documented rather than silently replacing or removing previous observations.