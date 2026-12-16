import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR

from atlas.evaluation.evalutation_engine import EvaluationEngine
from atlas.models import (
    ModelRecommender,
    ModelTrainer,
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
)


# =====================================================================
# Scenario 1: Binary Classification
# Detects binary subtype, recommends classification models, fits
# LogisticRegression & SVC without error.
# =====================================================================
def test_scenario_01_binary_classification():
    np.random.seed(42)
    n = 60
    df = pd.DataFrame({
        "feature_1": np.random.randn(n),
        "feature_2": np.random.randn(n),
        "target": [0, 1] * (n // 2),
    })

    recommender = ModelRecommender(df, target="target")
    prob_info = recommender.detect_problem_type()
    assert prob_info["task_type"] == "classification"
    assert prob_info["subtype"] == "binary"
    assert prob_info["num_classes"] == 2

    rec_res = recommender.recommend_models()
    rec_model_names = [m["model"] for m in rec_res["recommended_models"]]
    assert "logistic_regression" in rec_model_names
    assert "svc" in rec_model_names

    trainer = ModelTrainer(df, target="target")
    split_info = trainer.split_data(test_size=0.25, random_state=42)
    assert split_info["task_type"] == "classification"

    summary = trainer.train_models(["logistic_regression", "svc"])
    assert "logistic_regression" in trainer.trained_models
    assert "svc" in trainer.trained_models
    assert isinstance(trainer.trained_models["logistic_regression"], Pipeline)
    assert isinstance(trainer.trained_models["logistic_regression"].named_steps["model"], LogisticRegression)
    assert isinstance(trainer.trained_models["svc"], Pipeline)
    assert isinstance(trainer.trained_models["svc"].named_steps["model"], SVC)

    assert "logistic_regression" in summary["trained_models"]
    assert "svc" in summary["trained_models"]
    assert summary["task_type"] == "classification"


# =====================================================================
# Scenario 2: Multiclass Classification
# Target with 3+ categories splits with stratification and trains
# RandomForestClassifier & KNN.
# =====================================================================
def test_scenario_02_multiclass_classification():
    np.random.seed(42)
    classes = ["class_A", "class_B", "class_C"]
    n = 60
    df = pd.DataFrame({
        "f1": np.random.randn(n),
        "f2": np.random.randn(n),
        "target": classes * (n // 3),
    })

    recommender = ModelRecommender(df, target="target")
    prob_info = recommender.detect_problem_type()
    assert prob_info["task_type"] == "classification"
    assert prob_info["subtype"] == "multiclass"
    assert prob_info["num_classes"] == 3

    trainer = ModelTrainer(df, target="target")
    split_info = trainer.split_data(test_size=0.20, random_state=42, stratify=True)
    assert split_info["stratified"] is True

    summary = trainer.train_models(["random_forest", "knn"])
    assert "random_forest" in trainer.trained_models
    assert "knn" in trainer.trained_models
    assert isinstance(trainer.trained_models["random_forest"], Pipeline)
    assert isinstance(trainer.trained_models["random_forest"].named_steps["model"], RandomForestClassifier)
    assert isinstance(trainer.trained_models["knn"], Pipeline)
    assert isinstance(trainer.trained_models["knn"].named_steps["model"], KNeighborsClassifier)
    assert summary["features"] == 2


# =====================================================================
# Scenario 3: Continuous Regression
# Detects regression task, trains LinearRegression,
# DecisionTreeRegressor, SVR without stratification.
# =====================================================================
def test_scenario_03_continuous_regression():
    np.random.seed(42)
    n = 50
    df = pd.DataFrame({
        "feature_1": np.random.randn(n),
        "feature_2": np.random.randn(n),
        "price": np.linspace(10.5, 99.9, n),
    })

    recommender = ModelRecommender(df, target="price")
    prob_info = recommender.detect_problem_type()
    assert prob_info["task_type"] == "regression"
    assert prob_info["subtype"] is None

    trainer = ModelTrainer(df, target="price")
    split_info = trainer.split_data(test_size=0.20, random_state=42, stratify=True)
    assert split_info["stratified"] is False
    assert split_info["task_type"] == "regression"

    trainer.train_models(["linear_regression", "decision_tree_regressor", "svr"])
    assert isinstance(trainer.trained_models["linear_regression"].named_steps["model"], LinearRegression)
    assert isinstance(trainer.trained_models["decision_tree_regressor"].named_steps["model"], DecisionTreeRegressor)
    assert isinstance(trainer.trained_models["svr"].named_steps["model"], SVR)


# =====================================================================
# Scenario 4: Manual Problem Override
# Overrides discrete integer target to regression; asserts non-numeric
# target raises ValueError on regression override.
# =====================================================================
def test_scenario_04_manual_problem_override():
    # Discrete integer ratings (1 to 5) would automatically be multiclass
    df_ratings = pd.DataFrame({
        "feature_1": np.random.randn(50),
        "rating": [1, 2, 3, 4, 5] * 10,
    })

    recommender = ModelRecommender(df_ratings, target="rating")
    auto_detected = recommender.detect_problem_type()
    assert auto_detected["task_type"] == "classification"
    assert auto_detected["subtype"] == "multiclass"

    # Override to regression
    recommender.set_problem_type("regression")
    assert recommender.problem_type_override == "regression"
    overridden = recommender.detect_problem_type()
    assert overridden["task_type"] == "regression"
    assert overridden["subtype"] is None

    # Overriding via detect_problem_type(task_type='regression')
    direct_override = recommender.detect_problem_type(task_type="regression")
    assert direct_override["task_type"] == "regression"

    # Invalid task_type raises ValueError
    with pytest.raises(ValueError, match="Invalid task_type"):
        recommender.set_problem_type("clustering")

    with pytest.raises(ValueError, match="Invalid task_type"):
        recommender.detect_problem_type(task_type="clustering")

    # Non-numeric target cannot be overridden to regression
    df_strings = pd.DataFrame({
        "feature_1": [1.0, 2.0, 3.0, 4.0],
        "category": ["cat", "dog", "cat", "dog"],
    })
    rec_str = ModelRecommender(df_strings, target="category")
    with pytest.raises(ValueError, match="Cannot override non-numeric target"):
        rec_str.set_problem_type("regression")

    with pytest.raises(ValueError, match="Cannot override non-numeric target"):
        rec_str.detect_problem_type(task_type="regression")

    # Reset problem type override when target changes
    recommender.set_problem_type("regression")
    df_ratings["new_col"] = [10, 20] * 25
    recommender.dataset = df_ratings
    recommender.set_target("new_col")
    assert recommender.problem_type_override is None


# =====================================================================
# Scenario 5: Invalid Target Column
# Nonexistent target column or target with <=1 unique value raises
# explicit ValueError.
# =====================================================================
def test_scenario_05_invalid_target_column():
    df = pd.DataFrame({
        "feature": [1, 2, 3, 4],
        "constant_target": [5, 5, 5, 5],
        "valid_target": [0, 1, 0, 1],
    })

    trainer = ModelTrainer(df)

    # Nonexistent column raises ValueError
    with pytest.raises(ValueError, match="does not exist in the dataset"):
        trainer.set_target("missing_col")

    # Target with <= 1 unique value raises ValueError
    with pytest.raises(ValueError, match="must contain at least two unique values"):
        trainer.set_target("constant_target")

    # Type error if non-string
    with pytest.raises(TypeError):
        trainer.set_target(123)

    # Recommender behaves identically
    recommender = ModelRecommender(df)
    with pytest.raises(ValueError, match="does not exist"):
        recommender.set_target("ghost_col")

    with pytest.raises(ValueError, match="at least two unique values"):
        recommender.set_target("constant_target")


# =====================================================================
# Scenario 6: Missing Target & Features
# Drops rows with missing target values; asserts unencoded string
# features or infinite values raise ValueError.
# =====================================================================
def test_scenario_06_missing_target_and_features():
    df_missing_target = pd.DataFrame({
        "feature_1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "target": [1, np.nan, 2, 1, np.nan],
    })

    trainer = ModelTrainer(df_missing_target, target="target")
    X, y = trainer.prepare_feature_target()
    assert len(X) == 3
    assert len(y) == 3
    assert not y.isna().any()

    # Mixed categorical string features are handled automatically by the Pipeline preprocessor
    df_strings = pd.DataFrame({
        "feature_str": ["low", "medium", "high", "low", "medium", "high"],
        "target": [0, 1, 0, 1, 0, 1],
    })
    trainer_str = ModelTrainer(df_strings, target="target")
    trainer_str.split_data(test_size=0.33, random_state=42)
    summary_str = trainer_str.train_models(["logistic_regression"])
    assert "logistic_regression" in summary_str["trained_models"]

    # Genuinely unsupported feature dtypes (e.g. datetime64) raise ValueError
    df_datetime = pd.DataFrame({
        "dt": pd.date_range("2026-01-01", periods=6),
        "target": [0, 1, 0, 1, 0, 1],
    })
    trainer_dt = ModelTrainer(df_datetime, target="target")
    trainer_dt.split_data(test_size=0.33, random_state=42)
    with pytest.raises(ValueError, match="Unsupported feature types"):
        trainer_dt.train_models(["logistic_regression"])

    # Infinite values raise ValueError
    df_inf = pd.DataFrame({
        "feature_inf": [1.0, np.inf, 3.0, 4.0],
        "target": [0, 1, 0, 1],
    })
    trainer_inf = ModelTrainer(df_inf, target="target")
    with pytest.raises(ValueError, match="Input features contain infinite values"):
        trainer_inf.prepare_feature_target()


# =====================================================================
# Scenario 7: Unsupported / Mismatched Model
# Unknown model string or requesting linear_regression on
# classification task raises clear ValueError.
# =====================================================================
def test_scenario_07_unsupported_or_mismatched_model():
    df = pd.DataFrame({
        "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "target": [0, 1, 0, 1, 0, 1],
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data()

    # Unknown model string raises ValueError
    with pytest.raises(ValueError, match="Unsupported model 'xgboost_unknown'"):
        trainer.initialize_model("xgboost_unknown")

    # Requesting linear_regression on classification task raises ValueError
    with pytest.raises(ValueError, match="Model 'linear_regression' belongs to .* and cannot be used for classification"):
        trainer.initialize_model("linear_regression")

    # Conversely, requesting logistic_regression on regression task raises ValueError
    df_reg = pd.DataFrame({
        "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "target": [10.2, 15.5, 20.1, 25.8, 30.2, 35.7],
    })
    trainer_reg = ModelTrainer(df_reg, target="target")
    trainer_reg.split_data()
    with pytest.raises(ValueError, match="Model 'logistic_regression' belongs to .* and cannot be used for regression"):
        trainer_reg.initialize_model("logistic_regression")


# =====================================================================
# Scenario 8: Invalid Model Parameters
# Passing illegal hyperparameter keys (via inspect) or illegal values
# (e.g. C=-1) raises ValueError eagerly.
# =====================================================================
def test_scenario_08_invalid_model_parameters():
    df = pd.DataFrame({
        "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "target": [0, 1, 0, 1, 0, 1],
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data()

    # Illegal parameter key (via signature inspect) raises ValueError
    with pytest.raises(ValueError, match=r"Invalid parameter\(s\) for 'random_forest'"):
        trainer.initialize_model("random_forest", model_params={"completely_bogus_param": 100})

    # Illegal parameter value (e.g. negative C in SVC) raises ValueError eagerly
    with pytest.raises(ValueError):
        trainer.initialize_model("svc", model_params={"C": -1.0})

    # Illegal parameter value in DecisionTreeClassifier
    with pytest.raises(ValueError):
        trainer.initialize_model("decision_tree", model_params={"max_depth": -5})


# =====================================================================
# Scenario 9: Single & Multiple Model Training
# Verifies train_model('rf') and train_models(['rf', 'dt']) populate
# self.trained_models and metadata.
# =====================================================================
def test_scenario_09_single_and_multiple_model_training():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "f2": np.random.randn(50),
        "target": [0, 1] * 25,
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data(random_state=42)

    # Single model training with shorthand 'rf' and full name
    trainer.train_model("rf")
    assert "rf" in trainer.trained_models or "random_forest" in trainer.trained_models
    assert "rf" in trainer.model_metadata or "random_forest" in trainer.model_metadata

    # Check metadata structure
    meta = trainer.model_metadata.get("rf") or trainer.model_metadata.get("random_forest")
    assert meta["target"] == "target"
    assert meta["task_type"] == "classification"
    assert meta["num_features"] == 2
    assert "parameters" in meta

    # Multiple model training
    trainer.train_models(["rf", "dt"])
    assert ("rf" in trainer.trained_models or "random_forest" in trainer.trained_models)
    assert ("dt" in trainer.trained_models or "decision_tree" in trainer.trained_models)

    # Canonical names work as well
    trainer.train_models(["logistic_regression", "random_forest"])
    assert "logistic_regression" in trainer.trained_models
    assert "random_forest" in trainer.trained_models


# =====================================================================
# Scenario 10: Splitting & Reproducibility
# Different test_size yields exact split sizes; random_state=42
# produces bitwise identical splits across repeated runs.
# =====================================================================
def test_scenario_10_splitting_and_reproducibility():
    n = 100
    df = pd.DataFrame({
        "f1": np.arange(n, dtype=float),
        "f2": np.arange(n, dtype=float) * 2,
        "target": [0, 1] * (n // 2),
    })

    trainer1 = ModelTrainer(df, target="target")
    split_info_20 = trainer1.split_data(test_size=0.20, random_state=42)
    assert split_info_20["testing_rows"] == 20
    assert split_info_20["training_rows"] == 80

    split_info_30 = trainer1.split_data(test_size=0.30, random_state=42)
    assert split_info_30["testing_rows"] == 30
    assert split_info_30["training_rows"] == 70

    # Test boolean / invalid test_size validation
    with pytest.raises(ValueError, match="test_size must be a float strictly between 0 and 1"):
        trainer1.split_data(test_size=True)

    with pytest.raises(ValueError, match="test_size must be a float strictly between 0 and 1"):
        trainer1.split_data(test_size=1.5)

    with pytest.raises(ValueError, match="test_size must be a float strictly between 0 and 1"):
        trainer1.split_data(test_size=-0.1)

    # Test random_state validation
    with pytest.raises(ValueError, match="random_state must be an integer or None"):
        trainer1.split_data(random_state=True)

    with pytest.raises(ValueError, match="random_state must be an integer or None"):
        trainer1.split_data(random_state="seed42")

    # Reproducibility check: random_state=42 produces bitwise identical splits
    trainer_run_a = ModelTrainer(df, target="target")
    trainer_run_a.split_data(test_size=0.25, random_state=42)

    trainer_run_b = ModelTrainer(df, target="target")
    trainer_run_b.split_data(test_size=0.25, random_state=42)

    pd.testing.assert_frame_equal(trainer_run_a.X_train, trainer_run_b.X_train)
    pd.testing.assert_series_equal(trainer_run_a.y_train, trainer_run_b.y_train)
    pd.testing.assert_frame_equal(trainer_run_a.X_test, trainer_run_b.X_test)
    pd.testing.assert_series_equal(trainer_run_a.y_test, trainer_run_b.y_test)


# =====================================================================
# Scenario 11: Classification Stratification
# Class proportions in y_train match y_test; gracefully falls back to
# unstratified when a class has only 1 row.
# =====================================================================
def test_scenario_11_classification_stratification():
    # 80 items class 0, 20 items class 1 (80/20 imbalanced)
    y_vals = [0] * 80 + [1] * 20
    df = pd.DataFrame({
        "f1": np.random.randn(100),
        "target": y_vals,
    })

    trainer = ModelTrainer(df, target="target")
    info = trainer.split_data(test_size=0.20, random_state=42, stratify=True)
    assert info["stratified"] is True

    train_prop = (trainer.y_train == 1).mean()
    test_prop = (trainer.y_test == 1).mean()
    assert abs(train_prop - test_prop) < 0.05

    # Graceful fallback when a class has only 1 sample
    # Classes: A has 40, B has 40, C has only 1 row
    df_rare = pd.DataFrame({
        "f1": np.random.randn(81),
        "target": ["A"] * 40 + ["B"] * 40 + ["C"] * 1,
    })

    trainer_rare = ModelTrainer(df_rare, target="target")
    # Sklearn's stratify=y would crash here; Atlas must gracefully fall back
    info_rare = trainer_rare.split_data(test_size=0.20, random_state=42, stratify=True)
    assert info_rare["stratified"] is False
    assert len(trainer_rare.X_train) + len(trainer_rare.X_test) == 81


# =====================================================================
# Scenario 12: Complete End-to-End Pipeline
# trainer.train(config) executes target detection, splitting,
# recommendation, and fitting in one unified call.
# =====================================================================
def test_scenario_12_complete_end_to_end_pipeline():
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "age": np.random.randint(18, 70, size=n).astype(float),
        "balance": np.random.uniform(100.0, 50000.0, size=n),
        "churn": [0, 1] * (n // 2),
    })

    config = {
        "target": "churn",
        "task_type": "classification",
        "split": {
            "test_size": 0.20,
            "random_state": 42,
            "stratify": True,
        },
        "recommend_models": True,
        "models": ["logistic_regression", "random_forest"],
        "model_params": {
            "random_forest": {"n_estimators": 50, "max_depth": 5}
        },
    }

    trainer = ModelTrainer(df)
    summary = trainer.train(config)

    # Standardized summary schema assertions
    assert summary["task_type"] == "classification"
    assert summary["target"] == "churn"
    assert summary["training_rows"] == 80
    assert summary["testing_rows"] == 20
    assert summary["features"] == 2
    assert "logistic_regression" in summary["trained_models"]
    assert "random_forest" in summary["trained_models"]
    assert "recommendations" in summary
    assert len(summary["recommendations"]) > 0

    # Ensure models are actually fitted pipelines with configured estimator params
    lr_pipeline = trainer.trained_models["logistic_regression"]
    rf_pipeline = trainer.trained_models["random_forest"]
    assert isinstance(lr_pipeline, Pipeline)
    assert isinstance(rf_pipeline, Pipeline)
    assert hasattr(lr_pipeline.named_steps["model"], "classes_")
    assert hasattr(rf_pipeline.named_steps["model"], "estimators_")
    assert rf_pipeline.named_steps["model"].n_estimators == 50
    assert rf_pipeline.named_steps["model"].max_depth == 5

    # Check auto-target and auto-model selection when omitted
    auto_config = {
        "split": {"test_size": 0.25, "random_state": 42},
    }
    trainer_auto = ModelTrainer(df)
    auto_summary = trainer_auto.train(auto_config)
    assert auto_summary["target"] == "churn"
    assert len(auto_summary["trained_models"]) >= 1
    assert auto_summary["testing_rows"] == 25


# =====================================================================
# Additional Robustness & Edge Case Tests
# =====================================================================
def test_fail_fast_validation_prevents_partial_training():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "target": [0, 1] * 25,
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data()

    # Pass 3 models: 1st valid, 2nd valid, 3rd invalid parameter
    # Fail-fast must reject BEFORE fitting any model (trained_models must remain empty)
    with pytest.raises(ValueError, match="Invalid parameter"):
        trainer.train_models(
            ["logistic_regression", "random_forest", "svc"],
            model_params={"svc": {"bogus_param": 123}}
        )

    assert len(trainer.trained_models) == 0


def test_train_before_split_raises_value_error():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "target": [0, 1] * 25,
    })
    trainer = ModelTrainer(df, target="target")
    # Calling train_models without split_data raises ValueError
    with pytest.raises(ValueError, match="Data has not been split"):
        trainer.train_models(["logistic_regression"])


def test_empty_models_list_raises_value_error():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "target": [0, 1] * 25,
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data()
    with pytest.raises(ValueError, match="At least one model must be provided"):
        trainer.train_models([])


def test_logistic_regression_default_max_iter():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "target": [0, 1] * 25,
    })
    trainer = ModelTrainer(df, target="target")
    lr = trainer.initialize_model("logistic_regression")
    assert lr.max_iter == 1000  # Default safe baseline from spec


def test_stochastic_estimators_seed_propagation():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "target": [0, 1] * 25,
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data(random_state=99)
    rf = trainer.initialize_model("random_forest")
    assert rf.random_state == 99

    # User override of seed takes precedence
    rf_custom = trainer.initialize_model("random_forest", model_params={"random_state": 7})
    assert rf_custom.random_state == 7


def test_invalid_task_type_in_initialize_model():
    df = pd.DataFrame({
        "f1": np.random.randn(20),
        "target": [0, 1] * 10,
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data()

    # Reject unsupported task types like clustering or ranking
    with pytest.raises(ValueError, match="Invalid task_type 'clustering'"):
        trainer.initialize_model("linear_regression", task_type="clustering")

    with pytest.raises(ValueError, match="Invalid task_type 'clustering'"):
        trainer.split_data(task_type="clustering")


def test_summary_no_duplicate_model_keys_for_aliases():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "f2": np.random.randn(50),
        "target": [0, 1] * 25,
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data(random_state=42)

    # Train two models using aliases
    summary = trainer.train_models(["rf", "dt"])

    # Summary trained_models MUST NOT contain duplicates
    assert len(summary["trained_models"]) == 2
    assert summary["trained_models"] == ["random_forest", "decision_tree"]

    # Both alias and canonical names must resolve seamlessly on trainer.trained_models
    assert "rf" in trainer.trained_models
    assert "random_forest" in trainer.trained_models
    assert "dt" in trainer.trained_models
    assert "decision_tree" in trainer.trained_models
    assert trainer.trained_models["rf"] is trainer.trained_models["random_forest"]
    assert trainer.trained_models.get("dt") is trainer.trained_models["decision_tree"]
    assert len(trainer.trained_models) == 2


def test_model_recommender_edge_cases():
    # Recommender initialized with None
    rec_none = ModelRecommender(None)
    assert rec_none.detect_problem_type() == {}
    assert rec_none.recommend_target() == {}
    assert rec_none.recommend_models()["recommended_models"] == []

    # Recommender with all-NaN target column
    df_all_nan = pd.DataFrame({
        "f1": [1.0, 2.0, 3.0],
        "target": [np.nan, np.nan, np.nan]
    })
    rec_nan = ModelRecommender(df_all_nan)
    with pytest.raises(ValueError, match="contains no usable values"):
        rec_nan.set_target("target")

    # Reject boolean target override to regression
    df_bool = pd.DataFrame({
        "f1": [1.0, 2.0, 3.0, 4.0],
        "flag": [True, False, True, False]
    })
    rec_bool = ModelRecommender(df_bool, target="flag")
    with pytest.raises(ValueError, match="Cannot override non-numeric target"):
        rec_bool.set_problem_type("regression")


def test_trainer_config_edge_cases():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "churn": [0, 1] * 25,
    })
    trainer = ModelTrainer(df)

    # Non-dict config raises TypeError
    with pytest.raises(TypeError, match="config must be a dictionary"):
        trainer.train("not_a_config_dict")

    # config with split: None safely falls back to defaults
    config_none_split = {
        "target": "churn",
        "split": None,
        "models": ["logistic_regression"]
    }
    summary = trainer.train(config_none_split)
    assert summary["training_rows"] == 40
    assert summary["testing_rows"] == 10

    # invalid top_n raises ValueError
    with pytest.raises(ValueError, match="top_n must be a positive integer"):
        trainer.train({"target": "churn", "top_n": -2})


def test_case_insensitive_model_names_and_flat_params():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "target": [0, 1] * 25,
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data()

    # Uppercase model name is accepted and normalized
    model = trainer.initialize_model("  RF  ")
    assert isinstance(model, RandomForestClassifier)

    # Single model training with flat hyperparameter dict
    trainer.train_models(["random_forest"], model_params={"n_estimators": 35})
    assert trainer.trained_models["random_forest"].named_steps["model"].n_estimators == 35


def test_non_iterable_models_argument():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "target": [0, 1] * 25,
    })
    trainer = ModelTrainer(df, target="target")
    trainer.split_data()

    # Passing integer or invalid type as models raises TypeError
    with pytest.raises(TypeError, match="models must be a model name string or an iterable"):
        trainer.train_models(123)

    # Passing non-string elements in models list raises TypeError
    with pytest.raises(TypeError, match="Model name must be a string"):
        trainer.train_models([123])


def test_backward_compatibility_init_and_task_type():
    df = pd.DataFrame({
        "f1": np.random.randn(50),
        "rating": [1, 2, 3, 4, 5] * 10,
    })
    # Passing task_type in __init__
    trainer = ModelTrainer(df, target="rating", task_type="regression")
    assert trainer.problem_type_override == "regression"
    assert trainer.task_type == "regression"

    # set_task_type alias works
    trainer.set_task_type("classification")
    assert trainer.task_type == "classification"


def test_mixed_data_preprocessing_and_evaluation_engine_integration():
    np.random.seed(42)
    n = 60
    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:04d}" for i in range(n)],
        "numeric_str": [str(round(10 + i * 0.5, 2)) for i in range(n)],
        "segment": ["retail", "enterprise", "smb"] * (n // 3),
        "tenure": [float(i % 12) if i % 7 != 0 else np.nan for i in range(n)],
        "churn": [0, 1] * (n // 2),
    })

    trainer = ModelTrainer(df)
    summary = trainer.train({
        "target": "churn",
        "split": {"test_size": 0.25, "random_state": 42, "stratify": True},
        "models": ["lr", "rf"],
    })

    assert "customer_id" in trainer.excluded_features
    assert "numeric_str" in trainer.converted_numeric_features
    assert summary["trained_models"] == ["logistic_regression", "random_forest"]

    evaluator = EvaluationEngine(trainer.X_test, trainer.y_test, trainer.task_type)
    eval_report = evaluator.evaluate_models(trainer.trained_models)
    assert eval_report["task_type"] == "classification"
    assert len(eval_report["models"]) == 2
    assert set(CLASSIFICATION_MODELS.keys()) == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "knn",
        "svc",
    }
    assert set(REGRESSION_MODELS.keys()) == {
        "linear_regression",
        "decision_tree_regressor",
        "random_forest_regressor",
        "knn_regressor",
        "svr",
    }



