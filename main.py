import argparse

from src.data_loader import load_data
from src.model import train_and_evaluate
from src.preprocessing import preprocess
from src.visualize import plot_confusion_matrix, plot_feature_importance


def main(show_plots=True):
    """Run the customer churn training and evaluation pipeline."""
    data = load_data("data/Churn_Modelling.csv")
    X, y = preprocess(data)
    results, best_model_name = train_and_evaluate(X, y)

    for name, metrics in results.items():
        print(f"=== {name} ===")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"ROC-AUC:  {metrics['roc_auc']:.4f}")
        print("Classification Report:\n", metrics["classification_report"])
        print("Confusion Matrix:\n", metrics["confusion_matrix"], "\n")

    best_metrics = results[best_model_name]
    print(f"Best Model (by ROC-AUC): {best_model_name}")

    plot_confusion_matrix(
        best_metrics["confusion_matrix"],
        title=f"Confusion Matrix - {best_model_name}",
        show=show_plots,
    )
    if "XGBoost" in results:
        plot_feature_importance(
            results["XGBoost"]["model"], X.columns, show=show_plots
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Churn Predictor")
    parser.add_argument(
        "--no-plot", action="store_true", help="Run evaluation without opening plot windows"
    )
    args = parser.parse_args()
    main(show_plots=not args.no_plot)
