import pytest
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/data.csv")
EXPECTED_COLUMNS = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']

@pytest.fixture
def data():
    """Fixture to load the dataset."""
    if not DATA_PATH.exists():
        pytest.skip("Data file not found. Run 'dvc pull'.")
    return pd.read_csv(DATA_PATH)

def test_data_file_exists():
    """Test if the data file exists."""
    assert DATA_PATH.exists(), "data/iris.csv not found. Run 'dvc pull' first."

def test_data_no_nulls(data):
    """Test for any null (missing) values in the dataset."""
    assert data.isnull().sum().sum() == 0, "Found null values in data."