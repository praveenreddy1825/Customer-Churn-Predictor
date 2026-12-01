import pandas as pd


def preprocess(data):
    """Clean and encode banking churn features without leaking test statistics."""
    df = data.copy()
    X = df.drop(["RowNumber", "CustomerId", "Surname", "Exited"], axis=1)
    y = df["Exited"]

    X = pd.get_dummies(X, columns=["Geography", "Gender"], drop_first=True, dtype=int)
    return X, y
