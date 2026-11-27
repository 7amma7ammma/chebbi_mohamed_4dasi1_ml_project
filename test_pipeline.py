
import pandas as pd

from model_pipeline import split_data


def test_split_data():
    """Test the stratified train/test split."""

    data = pd.DataFrame({
        "feature_1": range(100),
        "feature_2": range(100, 200),
        "readmitted_30": [0] * 90 + [1] * 10,
    })

    X_train, X_test, y_train, y_test = split_data(data)

    # Check the shapes
    assert len(X_train) == 80
    assert len(X_test) == 20

    # Check that target values are binary
    assert set(y_train.unique()).issubset({0, 1})
    assert set(y_test.unique()).issubset({0, 1})

    # Check that the split preserves both classes
    assert y_train.nunique() == 2
    assert y_test.nunique() == 2

    # Check that the feature columns are correct
    assert list(X_train.columns) == ["feature_1", "feature_2"]

