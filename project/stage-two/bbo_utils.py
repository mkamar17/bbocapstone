import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import norm

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic
from sklearn.model_selection import LeaveOneOut, cross_val_score, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import QuantileTransformer

from sklearn.exceptions import ConvergenceWarning
import warnings

from llm.inference import generate_response


def generate_llm_query(
    model,
    tokenizer,
    X,
    y,
    prompt_type="structured",
    temperature=0.7,
    top_k=20,
    top_p=0.9,
    max_new_tokens=512,
    extra_context=""
):
    X = np.asarray(X)
    y = np.asarray(y).flatten()

    dimensions = X.shape[1]

    observations = "\n".join(
        f"{x.tolist()} -> {value}"
        for x, value in zip(X, y)
    )

    best_idx = np.argmax(y)

    task = f"""
    Suggest a new query point to maximise an unknown
    {dimensions}-dimensional function.

    Each input must be between 0 and 1.
    Return each input to six decimal places.
    """

    if prompt_type == "zero-shot":
        prompt = task

    elif prompt_type == "few-shot":
        prompt = f"""
        {task}

        Previous observations:
        {observations}

        Suggest a new query based on these observations.
        """

    elif prompt_type == "structured":
        prompt = f"""
        Objective:
        {task}

        Previous observations:
        {observations}

        Best observed input:
        {X[best_idx].tolist()}

        Best observed output:
        {y[best_idx]}

        Additional context:
        {extra_context}

        Instructions:
        - Use only the observations provided above. Do not invent data or results.
        - Check that your proposed query has NOT already been evaluated.
        - Before returning your answer, compare it against every previous input listed above.
        - Check that your reasoning is numerically consistent with the values you reference.
        - If you are uncertain about a claim, do not make it.
        - Balance exploration and exploitation.
        - Return exactly {dimensions} input values between 0 and 1.
        - Return only the requested JSON object.

        Output format:
        A JSON object containing "query" and "reasoning".
        """

    else:
        raise ValueError("Invalid prompt type")

    result = generate_response(
        model,
        tokenizer,
        prompt,
        system_prompt="You specialise in black-box optimisation.",
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_new_tokens=max_new_tokens
    )

    result["prompt_type"] = prompt_type
    result["prompt"] = prompt

    return result

# making query data more reusable by assigning them to X, y 

def get_query_data(function_id):
    from query_history import query_history

    history = query_history[function_id]

    X = np.array([x for x, y in history])
    y = np.array([y for x, y in history])

    return X, y

# to ensure outputs from the LLM are validated

def validate_llm_query(query, X):
    query = np.asarray(query, dtype=float)

    correct_dimensions = len(query) == X.shape[1]
    within_bounds = np.all((query >= 0) & (query <= 1))
    not_repeated = not np.any(
        np.all(np.isclose(X, query, atol=1e-6), axis=1)
    )

    return {
        "correct_dimensions": correct_dimensions,
        "within_bounds": within_bounds,
        "not_repeated": not_repeated,
        "valid": correct_dimensions and within_bounds and not_repeated
    }

from query_history import query_history

def load_functions():
    functions = {}

    for i in range(1, 9):
        X = np.load(f"../initial_data/function_{i}/initial_inputs.npy")
        y = np.load(f"../initial_data/function_{i}/initial_outputs.npy")

        for query_X, query_y in query_history[i]:
            X = np.vstack([X, query_X])
            y = np.append(y, query_y)

        functions[i] = {
            "X": X,
            "y": y
        }

    return functions

def check_result(i, functions):
    X = functions[i]["X"]
    y = functions[i]["y"]

    best = np.argmax(y)

    print(f"Function {i}")
    print(f"Latest: X={X[-1]}, y={y[-1]}")
    print(f"Best:   X={X[best]}, y={y[best]}")


def plot_scores(i, functions):
    y = functions[i]["y"]

    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(y) + 1), y, marker="o")
    plt.xlabel("Observation")
    plt.ylabel("Output")
    plt.title(f"Function {i}: observed outputs")
    plt.grid(alpha=0.3)
    plt.show()

# ============================================================
# VISUALISATION
# ============================================================

def plot_2d(i, functions, y=None):
    X = functions[i]["X"]
    y = functions[i]["y"] if y is None else y

    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis", s=80)
    plt.colorbar(label="Output")

    # Last round's query
    plt.scatter(
        X[-1, 0], X[-1, 1],
        marker="*", s=250,
        edgecolors="red",
        facecolors="none",
        linewidths=2,
        label="Last query"
    )

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(f"Function {i}")
    plt.legend()
    plt.show()

def scale_scores(y):
    qt = QuantileTransformer(
        n_quantiles=len(y),
        output_distribution="uniform"
    )

    return qt.fit_transform(y.reshape(-1, 1)).ravel()

def plot_3d(i, functions, y=None):
    X = functions[i]["X"]
    y = functions[i]["y"] if y is None else y

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    scatter = ax.scatter(
        X[:, 0],
        X[:, 1],
        X[:, 2],
        c=y,
        cmap="viridis",
        s=80
    )

    fig.colorbar(scatter, ax=ax, label="Output", shrink=0.7)

    # Last round's query
    ax.scatter(
        X[-1, 0],
        X[-1, 1],
        X[-1, 2],
        marker="*",
        s=300,
        edgecolors="red",
        facecolors="none",
        linewidths=2,
        label="Last query"
    )

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("x3")
    ax.set_title(f"Function {i}")
    ax.legend()

    plt.show()

# ============================================================
# GP KERNEL VALIDATION
# ============================================================
def validate_kernels(i, functions):
    X = functions[i]["X"]
    y = functions[i]["y"]

    length_scales = [0.05, 0.1, 0.2, 0.5]
    results = {}

    for ls in length_scales:
        kernels = {
            "RBF": RBF(ls),
            "Matern": Matern(ls, nu=2.5),
            "RQ": RationalQuadratic(
                length_scale=ls,
                alpha=1.0
            )
        }

        for name, kernel in kernels.items():
            gp = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                optimizer=None
            )

            mae = -cross_val_score(
                gp,
                X,
                y,
                cv=LeaveOneOut(),
                scoring="neg_mean_absolute_error"
            ).mean()

            results[(name, ls)] = mae

    return sorted(results.items(), key=lambda x: x[1])


# ============================================================
# GP FITTING
# ============================================================

def fit_gp(i, functions, kernel):
    X = functions[i]["X"]
    y = functions[i]["y"]

    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        optimizer=None
    )

    gp.fit(X, y)

    return gp

def check_uncertainty(gp, suggestions):
    for name, point in suggestions.items():
        mean, std = gp.predict(point.reshape(1, -1), return_std=True)

        print(
            f"{name}: mean={mean[0]:.4f}, "
            f"uncertainty={std[0]:.4f}"
        )

def plot_input_sensitivity(gp, best_x, n_points=100):
    values = np.linspace(0, 1, n_points)

    for j in range(len(best_x)):
        X_test = np.tile(best_x, (n_points, 1))
        X_test[:, j] = values

        mean, std = gp.predict(X_test, return_std=True)

        plt.figure(figsize=(7, 4))
        plt.plot(values, mean)
        plt.fill_between(
            values,
            mean - std,
            mean + std,
            alpha=0.2
        )

        plt.axvline(best_x[j], linestyle="--")
        plt.xlabel(f"x{j + 1}")
        plt.ylabel("GP predicted output")
        plt.title(f"Input sensitivity to x{j + 1}")
        plt.show()

# ============================================================
# ACQUISITION FUNCTIONS
# ============================================================

def acquisitions(gp, X_candidates, best_y, beta=1.96):
    mean, std = gp.predict(X_candidates, return_std=True)

    # Upper Confidence Bound
    ucb = mean + beta * std

    # Expected Improvement
    improvement = mean - best_y
    z = improvement / (std + 1e-9)

    ei = (
        improvement * norm.cdf(z)
        + std * norm.pdf(z)
    )

    # Probability of Improvement
    pi = norm.cdf(z)

    return {
        "UCB": X_candidates[np.argmax(ucb)],
        "EI": X_candidates[np.argmax(ei)],
        "PI": X_candidates[np.argmax(pi)]
    }


# ============================================================
# QUERY PREDICTION
# ============================================================

def check_prediction(gp, point):
    point = np.asarray(point).reshape(1, -1)

    mean, std = gp.predict(point, return_std=True)

    print(f"Predicted mean: {mean[0]:.6f}")
    print(f"Uncertainty:    {std[0]:.6f}")

    return mean[0], std[0]


# ============================================================
# 2D GP VISUALISATION
# ============================================================

def plot_gp_2d(i, gp, functions, suggestions=None):
    X = functions[i]["X"]

    grid = np.linspace(0, 1, 100)
    x1, x2 = np.meshgrid(grid, grid)

    X_grid = np.c_[x1.ravel(), x2.ravel()]

    mean = gp.predict(X_grid)

    plt.figure(figsize=(7, 5))

    plt.contourf(
        x1,
        x2,
        mean.reshape(x1.shape),
        levels=30
    )

    plt.colorbar(label="Predicted output")

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c="white",
        edgecolors="black"
    )

    if suggestions:
        for name, point in suggestions.items():
            plt.scatter(
                *point,
                marker="X",
                s=120,
                label=name
            )

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(f"Function {i}: GP predicted mean")

    if suggestions:
        plt.legend()

    plt.show()


def plot_gp_uncertainty_2d(i, gp, functions):
    X = functions[i]["X"]

    grid = np.linspace(0, 1, 100)
    x1, x2 = np.meshgrid(grid, grid)

    X_grid = np.c_[x1.ravel(), x2.ravel()]

    _, std = gp.predict(
        X_grid,
        return_std=True
    )

    plt.figure(figsize=(7, 5))

    plt.contourf(
        x1,
        x2,
        std.reshape(x1.shape),
        levels=30
    )

    plt.colorbar(label="Predictive uncertainty (std)")

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c="white",
        edgecolors="black"
    )

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(f"Function {i}: GP uncertainty")

    plt.show()


# ============================================================
# QUERY FORMATTING
# ============================================================

def format_query(point):
    return "-".join(f"{x:.6f}" for x in point)