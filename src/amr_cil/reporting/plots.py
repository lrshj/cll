from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_accuracy_curve(frame: pd.DataFrame, output: str | Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 4))
    sns.lineplot(data=frame, x="task_id", y="seen_accuracy", hue="method", ax=axis)
    axis.set_xlabel("Task")
    axis.set_ylabel("Seen-class accuracy")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)


def plot_accuracy_matrix(frame: pd.DataFrame, output: str | Path) -> None:
    figure, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(frame, annot=True, fmt=".3f", vmin=0, vmax=1, ax=axis)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)


def plot_task_metric(
    frame: pd.DataFrame,
    metric: str,
    output: str | Path,
    ylabel: str,
) -> None:
    figure, axis = plt.subplots(figsize=(6, 4))
    sns.lineplot(data=frame, x="task_id", y=metric, hue="method", marker="o", ax=axis)
    axis.set_xlabel("Task")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)


def plot_snr_accuracy(frame: pd.DataFrame, output: str | Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4))
    sns.lineplot(data=frame, x="snr", y="accuracy", hue="method", marker="o", ax=axis)
    axis.set_xlabel("SNR (dB)")
    axis.set_ylabel("Accuracy")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)
