"""Data loading and stratified train/test splitting."""
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def load_data(dataset_name: str = "credit-g", test_size: float = 0.2, seed: int = 42):
    """Load a public tabular classification dataset from OpenML and split it."""
    data = fetch_openml(name=dataset_name, version=1, as_frame=True, parser="auto")
    X = data.data.select_dtypes(include="number")
    y = (data.target == data.target.unique()[0]).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    return X_train, X_test, y_train, y_test
