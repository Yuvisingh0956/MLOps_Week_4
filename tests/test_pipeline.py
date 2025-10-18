import pandas as pd
import joblib
import os
import pytest

# Paths relative to project root (assuming DVC pull happens)
DATA_PATH = "data/iris.csv"
MODEL_PATH = "models/model.pkl"

@pytest.fixture(scope="session")
def loaded_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data not found at {DATA_PATH}. Run 'dvc pull'.")
    return pd.read_csv(DATA_PATH)

@pytest.fixture(scope="session")
def loaded_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run 'dvc pull'.")
    return joblib.load(MODEL_PATH)

# --- Data Validation Unit Tests ---
def test_data_columns(loaded_data):
    """Test if required columns are present."""
    expected_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'target']
    assert all(col in loaded_data.columns for col in expected_cols)

def test_data_non_nulls(loaded_data):
    """Test if there are no missing values."""
    assert loaded_data.isnull().sum().sum() == 0

def test_data_size(loaded_data):
    """Test if the dataset has the expected number of rows (150 for Iris)."""
    assert loaded_data.shape[0] == 150

# --- Model Evaluation Unit Tests ---
def test_model_loaded(loaded_model):
    """Test if the model object is correctly loaded."""
    from sklearn.linear_model import LogisticRegression
    assert isinstance(loaded_model, LogisticRegression)

def test_model_performance(loaded_model, loaded_data):
    """Test if the model achieves an acceptable minimum performance threshold."""
    X = loaded_data[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
    y = loaded_data['target']
    
    # Note: We use the entire dataset for a quick performance check post-DVC pull
    # A real test would use a separate holdout set.
    score = loaded_model.score(X, y)
    
    # Require accuracy > 0.90 for a basic sanity check
    REQUIRED_ACCURACY = 0.90
    print(f"Model accuracy: {score:.4f}")
    assert score > REQUIRED_ACCURACY, f"Model performance ({score:.4f}) is below threshold ({REQUIRED_ACCURACY})"
