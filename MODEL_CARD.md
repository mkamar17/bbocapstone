# Model Card: BBO Capstone Gaussian Process Models

## 1. Model overview

| | |
|---|---|
| **Model name** | BBO Gaussian Process Surrogate Models |
| **Version** | Round 10 |
| **Developer(s)** | Maryam Kamar |
| **Contact information** | See GitHub repository |
| **Licence** | Educational use / see repository licence |

The models are Gaussian Process (GP) regressors developed for my Bayesian Black-Box Optimisation capstone. A separate GP is fitted to each of the eight functions to estimate outputs and uncertainty and support future query selection.

---

## 2. Intended use

| | |
|---|---|
| **Primary task** | Predict function outputs and support Bayesian optimisation. |
| **Target users** | Myself for the BBO capstone and educational review of the project. |
| **Recommended use cases** | Comparing candidate queries, identifying promising regions, estimating uncertainty and balancing exploration with exploitation. |
| **Not recommended for** | Treating predictions as exact outputs, reconstructing the complete functions or applying the models directly to unrelated optimisation problems. |

---

## 3. Training data

| | |
|---|---|
| **Data sources** | Initial observations supplied by the course plus my own black-box queries from Rounds 1–10. |
| **Size of data set** | 245 observations across eight functions; individual models use 20–50 observations. |
| **Languages or modalities** | Numerical input vectors and continuous numerical outputs. |
| **Preprocessing steps** | Inputs are already bounded between 0 and 1. GP output normalisation is used during modelling, and kernels/length scales are compared using LOOCV. Raw observations are retained unchanged. |

---

## 4. Evaluation metrics

| | |
|---|---|
| **Metrics used** | LOOCV Mean Absolute Error (MAE), predictive mean and standard deviation, and predicted-versus-actual results. |
| **Performance results** | Performance varies by function. Predictions have been accurate for some functions, such as F4 and F8, but less reliable for others, particularly F6. |
| **Fairness or bias checks** | Demographic fairness is not applicable. Sampling bias is monitored because queries increasingly concentrate around previously successful regions. |

---

## 5. Ethical considerations

| | |
|---|---|
| **Potential biases or risks** | Sparse and non-uniform sampling may cause the GP to overestimate promising regions, underestimate unexplored regions or focus on local optima. |
| **Mitigation strategies** | Compare predictions with actual results each round, monitor uncertainty, validate GP configurations and include deliberate exploration when appropriate. |
| **Privacy concerns** | None. The data contains numerical black-box observations and no personal or sensitive information. |

---

## 6. Model life cycle

| | |
|---|---|
| **Date of last update** | 16 December 2026 – Round 10 |
| **Version control or repository** | Git and GitHub; query history, models and analysis notebooks are version-controlled. |
| **Monitoring plan** | Predictions are compared with new observations after each round. The new data is added, models are refitted and performance is reviewed before selecting the next queries. This continues through Round 13. |