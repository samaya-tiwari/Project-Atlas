import numpy as np
import pandas as pd
import pytest
from atlas.models.model_trainer import ModelTrainer


def test_model_trainer_initialization():
    df = pd.DataFrame({
        "feature_1": [1, 2, 3, 4, 5, 6],
        "feature_2": [10, 20, 30, 40, 50, 60],
        "target": [0, 1, 0, 1, 0, 1]
    })
    trainer = ModelTrainer(df, target="target")
    assert trainer.target == "target"
    assert trainer.dataset.shape == (6, 3)


def test_model_trainer_prepare_feature_target():
    df = pd.DataFrame({
        "feature_1": [1, 2, 3, 4, 5, 6],
        "feature_2": [10, 20, 30, 40, 50, 60],
        "target": [0, 1, 0, 1, 0, 1]
    })
    trainer = ModelTrainer(df, target="target")
    X, y = trainer.prepare_feature_target()
    assert list(X.columns) == ["feature_1", "feature_2"]
    assert len(y) == 6


def test_split_data_auto_detect_problem_type_classification():
    """Verifies that split_data properly detects problem type on line 229."""
    n = 60
    df = pd.DataFrame({
        "feature_1": np.random.randn(n),
        "feature_2": np.random.randn(n),
        "target": [0, 1] * (n // 2)
    })
    trainer = ModelTrainer(df, target="target")
    split_info = trainer.split_data(test_size=0.25, random_state=42)
    assert split_info["task_type"] == "classification"
    assert split_info["stratified"] is True
    assert split_info["test_size"] == 0.25
    assert len(trainer.X_train) == 45
    assert len(trainer.X_test) == 15


def test_split_data_auto_detect_problem_type_regression():
    """Verifies split_data on regression dataset."""
    n = 60
    df = pd.DataFrame({
        "feature_1": np.random.randn(n),
        "feature_2": np.random.randn(n),
        "target": np.linspace(10.0, 100.0, n)
    })
    trainer = ModelTrainer(df, target="target")
    split_info = trainer.split_data(test_size=0.20, random_state=42, stratify=False)
    assert split_info["task_type"] == "regression"
    assert split_info["stratified"] is False
    assert len(trainer.X_train) == 48
    assert len(trainer.X_test) == 12


def test_train_model_execution():
    """Verifies train_model works end-to-end after split_data."""
    n = 60
    df = pd.DataFrame({
        "feature_1": np.random.randn(n),
        "feature_2": np.random.randn(n),
        "target": [0, 1] * (n // 2)
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data(test_size=0.20, random_state=42)
    model = trainer.train_model("logistic_regression")
    assert "logistic_regression" in trainer.trained_models
    assert "logistic_regression" in trainer.model_metadata
    assert trainer.model_metadata["logistic_regression"]["training_rows"] == 48


def test_edge_case_invalid_test_size():
    df = pd.DataFrame({
        "feature_1": [1, 2, 3, 4],
        "target": [0, 1, 0, 1]
    })
    trainer = ModelTrainer(df, target="target")
    with pytest.raises(ValueError, match="test_size must be .*between 0 and 1"):
        trainer.split_data(test_size=1.5)


def test_edge_case_missing_data_preparation():
    df = pd.DataFrame({
        "feature_1": [1, 2, 3, 4],
        "target": [0, 1, 0, 1]
    })
    trainer = ModelTrainer(df)  # no target provided
    with pytest.raises(ValueError, match="(Training data has not been prepared|No target column has been selected)"):
        trainer.split_data()
