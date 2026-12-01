import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_confusion_matrix(cm, title="Confusion Matrix", show=True):
    """Render an annotated confusion matrix heatmap."""
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    if show:
        plt.show()
    else:
        plt.close()


def plot_feature_importance(model, feature_names, top_n=10, show=True):
    """Plot top feature importances for tree-based models such as XGBoost."""
    if not hasattr(model, "feature_importances_"):
        return

    importances = pd.Series(model.feature_importances_, index=feature_names)
    top_features = importances.sort_values(ascending=True).tail(top_n)

    plt.figure(figsize=(8, 5))
    top_features.plot(kind="barh", color="steelblue")
    plt.title(f"Top {min(top_n, len(feature_names))} Feature Importances (XGBoost)")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    if show:
        plt.show()
    else:
        plt.close()
