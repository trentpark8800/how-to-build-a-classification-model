import marimo

__generated_with = "0.19.11"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    return (
        accuracy_score,
        confusion_matrix,
        f1_score,
        go,
        mo,
        np,
        precision_score,
        recall_score,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Interactive Demo: Accuracy, Precision, Recall, and F1

    Move the controls to see how a **single threshold** can make metrics look good or bad.
    The goal is to build intuition for why F1 is often a safer summary metric on imbalanced data.
    """)
    return


@app.cell
def _(mo):
    threshold = mo.ui.slider(
        start=0.0,
        stop=1.0,
        step=0.01,
        value=0.50,
        label="Classification threshold",
    )
    positive_rate = mo.ui.slider(
        start=0.0,
        stop=1.0,
        step=0.05,
        value=0.50,
        label="Positive class share in dataset",
    )
    n_samples = mo.ui.slider(
        start=10,
        stop=100,
        step=10,
        value=20,
        label="Number of samples",
    )

    controls = mo.vstack(
        [
            mo.md("## Controls"),
            threshold,
            positive_rate,
            n_samples,
        ],
        gap=0.5,
    )
    controls
    return n_samples, positive_rate, threshold


@app.cell
def _(n_samples, np, positive_rate, threshold):
    rng = np.random.default_rng(42)

    n = int(n_samples.value)
    pos_n = int(round(n * positive_rate.value))
    neg_n = n - pos_n

    # Two overlapping score distributions in [0, 1]
    # Negative class tends lower, positive class tends higher.
    neg_scores = rng.beta(3.0, 5.0, size=neg_n)
    pos_scores = rng.beta(5.0, 3.0, size=pos_n)

    y_true = np.concatenate([np.zeros(neg_n, dtype=int), np.ones(pos_n, dtype=int)])
    y_score = np.concatenate([neg_scores, pos_scores])

    order = rng.permutation(n)
    y_true = y_true[order]
    y_score = y_score[order]

    y_pred = (y_score >= threshold.value).astype(int)
    return y_pred, y_score, y_true


@app.cell
def _(confusion_matrix, y_pred, y_true):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = cm[0, 0], cm[0, 1]
    fn, tp = cm[1, 0], cm[1, 1]
    return cm, fn, fp, tn, tp


@app.cell
def _(
    accuracy_score,
    f1_score,
    np,
    precision_score,
    recall_score,
    y_pred,
    y_true,
):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    arithmetic_mean = (precision + recall) / 2.0
    f1_minus_arithmetic = f1 - arithmetic_mean

    # Hacking baselines on the same dataset.
    always_negative = np.zeros_like(y_true)
    always_positive = np.ones_like(y_true)
    return accuracy, f1, precision, recall


@app.cell
def _(go, mo, np, threshold, y_pred, y_score, y_true):
    jitter_rng = np.random.default_rng(7)
    y_jitter = y_true + jitter_rng.normal(0.0, 0.06, size=len(y_true))

    correct = y_pred == y_true
    color_by_truth = np.where(y_true == 1, "#d62728", "#1f77b4")  # red / blue
    symbols = np.where(correct, "circle", "x")

    fig = go.Figure()
    fig.add_vrect(
        x0=0.0,
        x1=float(threshold.value),
        fillcolor="#1f77b4",
        opacity=0.10,
        line_width=0,
        annotation_text="Predicted 0",
        annotation_position="top left",
    )
    fig.add_vrect(
        x0=float(threshold.value),
        x1=1.0,
        fillcolor="#d62728",
        opacity=0.10,
        line_width=0,
        annotation_text="Predicted 1",
        annotation_position="top right",
    )
    fig.add_trace(
        go.Scatter(
            x=y_score,
            y=y_jitter,
            mode="markers",
            marker=dict(
                color=color_by_truth, symbol=symbols, size=8, line=dict(width=0.5, color="#222")
            ),
            customdata=np.column_stack([y_true, y_pred, correct]),
            hovertemplate=(
                "score=%{x:.3f}<br>"
                "true=%{customdata[0]}<br>"
                "pred=%{customdata[1]}<br>"
                "correct=%{customdata[2]}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.add_vline(
        x=float(threshold.value),
        line_width=3,
        line_dash="dash",
        line_color="#111111",
    )
    fig.update_layout(
        title="Plot of Whether Someone Has a Disease vs. Standardised Body Temperature",
        xaxis_title="Standardised Body Temperature",
        yaxis_title="True class",
        yaxis=dict(
            tickmode="array", tickvals=[0, 1], ticktext=["True 0 (negative)", "True 1 (positive)"]
        ),
        template="plotly_white",
        height=430,
    )
    fig.update_xaxes(range=[0, 1])

    ui_classification_fig = mo.ui.plotly(fig)
    return (ui_classification_fig,)


@app.cell
def _(cm, go, mo):
    # Fix the colours of the matrix
    z_colour = [
        [-2, -1],
        [1, 2],
    ]

    cm_fig = go.Figure(
        data=go.Heatmap(
            z=z_colour,
            x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 17},
            colorscale=[
                [0.00, "#08519c"],  # dark blue
                [0.25, "#c6dbef"],  # light blue
                [0.50, "#ffffff"],  # center
                [0.75, "#fcbba1"],  # light red
                [1.00, "#cb181d"],  # dark red
            ],
            showscale=False,
        )
    )
    cm_fig.update_layout(
        title="Confusion matrix",
        template="plotly_white",
        height=430,
        margin=dict(l=30, r=30, t=60, b=40),
    )
    # Plotly plots it in a different order to sklearn so this is a 'correction'
    cm_fig.update_xaxes(autorange="reversed")

    ui_cm_fig = mo.ui.plotly(cm_fig)
    return (ui_cm_fig,)


@app.cell
def _(mo, ui_classification_fig, ui_cm_fig):
    mo.hstack([ui_classification_fig, ui_cm_fig], widths=[2, 1], gap=0.5)
    return


@app.cell
def _(accuracy, f1, fn, fp, mo, precision, recall, tn, tp):
    acc_den = tp + tn + fp + fn
    prec_den = tp + fp
    rec_den = tp + fn
    f1_den = precision + recall

    mo.accordion(
        {
            "## Accuracy": mo.md(rf"""
    $$
    \Large
    \text{{Accuracy}}=\frac{{TP+TN}}{{TP+TN+FP+FN}}
    =\frac{{{tp}+{tn}}}{{{tp}+{tn}+{fp}+{fn}}}
    ={accuracy:.3f}
    $$
    """),
            "## Precision": mo.md(rf"""
    $$
    \Large
    \text{{Precision}}=\frac{{TP}}{{TP+FP}}
    =\frac{{{tp}}}{{{tp}+{fp}}}
    ={precision:.3f}
    $$
    """),
            "## Recall": mo.md(rf"""
    $$
    \Large
    \text{{Recall}}=\frac{{TP}}{{TP+FN}}
    =\frac{{{tp}}}{{{tp}+{fn}}}
    ={recall:.3f}
    $$
    """),
            "## F1 Score": mo.md(rf"""
    $$
    \Large
    F_1=\frac{{2 \cdot \text{{Precision}} \cdot \text{{Recall}}}}{{\text{{Precision}}+\text{{Recall}}}}
    =\frac{{2 \cdot {precision:.3f} \cdot {recall:.3f}}}{{{precision:.3f}+{recall:.3f}}}
    ={f1:.3f}
    $$
    """),
            "## Summary": mo.md(
                "\n".join(
                    [
                        f"- Accuracy: `{accuracy:.3f}`",
                        f"- Precision: `{precision:.3f}`",
                        f"- Recall: `{recall:.3f}`",
                        f"- F1: `{f1:.3f}`",
                    ]
                )
            ),
        }
    )
    return


@app.cell
def _(go, mo, np, precision, recall):
    # Precision-recall mesh
    grid = np.linspace(0.01, 1.0, 45)
    p_mesh, r_mesh = np.meshgrid(grid, grid)
    arithmetic_mesh = (p_mesh + r_mesh) / 2.0
    harmonic_mesh = (2.0 * p_mesh * r_mesh) / (p_mesh + r_mesh)

    fig_3d = go.Figure()
    fig_3d.add_trace(
        go.Surface(
            x=p_mesh,
            y=r_mesh,
            z=arithmetic_mesh,
            colorscale=[[0.0, "#fcbba1"], [1.0, "#cb181d"]],
            opacity=0.65,
            showscale=False,
            name="Arithmetic mean",
        )
    )
    fig_3d.add_trace(
        go.Surface(
            x=p_mesh,
            y=r_mesh,
            z=harmonic_mesh,
            colorscale=[[0.0, "#c6dbef"], [1.0, "#08519c"]],
            opacity=0.80,
            showscale=False,
            name="Harmonic mean (F1)",
        )
    )

    current_arithmetic = (precision + recall) / 2.0
    current_harmonic = 0.0 if (precision + recall) == 0 else (2 * precision * recall) / (precision + recall)

    fig_3d.add_trace(
        go.Scatter3d(
            x=[precision],
            y=[recall],
            z=[current_arithmetic],
            mode="markers",
            marker=dict(size=7, color="#cb181d"),
            name="Current point (AM)",
        )
    )
    fig_3d.add_trace(
        go.Scatter3d(
            x=[precision],
            y=[recall],
            z=[current_harmonic],
            mode="markers",
            marker=dict(size=7, color="#08519c"),
            name="Current point (F1)",
        )
    )

    fig_3d.update_layout(
        title="Arithmetic mean vs Harmonic mean (F1) over Precision/Recall space",
        template="plotly_white",
        height=910,
        scene=dict(
            xaxis_title="Precision",
            yaxis_title="Recall",
            zaxis_title="Score",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            zaxis=dict(range=[0, 1]),
        ),
        legend=dict(orientation="h", y=1.02, x=0.0),
    )
    ui_hmean_fig = mo.ui.plotly(fig_3d)
    return (ui_hmean_fig,)


@app.cell
def _(mo, ui_hmean_fig):
    mo.accordion({"## Why the Harmonic Mean?": ui_hmean_fig})
    return


@app.cell
def _(mo):
    mo.accordion({"## Key Takeaways": """
            - High precision and lower recall means the model is conservative for that class.
            - High recall and lower precision means the model is aggressive for that class.
            - F1 highlights where one of those is being "hacked" by threshold behavior.
            """})
    return


if __name__ == "__main__":
    app.run()
