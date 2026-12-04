import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

class ModelTrainer:
    """Prepares datasets and trains ML models"""

    CLASSIFICATION_MODELS = {
        "logistic_regression": LogisticRegression,
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
        "knn": KNeighborsClassifier,
        "svc": SVC
    }

    REGRESSION_MODELS = {
        "linear_regression": LinearRegression,
        "decision_tree_regressor": DecisionTreeRegressor,
        "random_forest_regressor": RandomForestRegressor,
        "knn_regressor": KNeighborsRegressor,
        "svr": SVR
    }

    SCALE_SENSITIVE_MODELS = {
        "logistic_regression",
        "knn",
        "svc",
        "knn_regressor",
        "svr"
    }

    DEFAULT_MODEL_PARAMETERS = {
        "logistic_regression": {
            "max_iter": 1000
        }
    }

    def __init__(self, dataset, target=None, task_type=None):
        if not isinstance(dataset, pd.DataFrame):
            raise TypeError("Dataset must be a pandas DataFrame.")

        if dataset.empty:
            raise ValueError("Dataset cannot be empty.")

        self.dataset = dataset.copy()
        self.target = None
        self.task_type = None

        self.X = None
        self.y = None

        self.feature_names = []
        self.target_info = {}

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None

        self.trained_models = {}
        self.model_metadata = {}

        if task_type is not None:
            self.set_task_type(task_type)

        if target is not None:
            self.set_target(target)

    def set_target(self, target):
        """Validates and sets the target column."""

        if not isinstance(target, str):
            raise TypeError("The target must be a column name as a string.")

        if target not in self.dataset.columns:
            raise ValueError(f"Target column '{target}' does not exist in the dataset.")

        target_data = self.dataset[target]
        non_missing_target = target_data.dropna()

        if non_missing_target.empty:
            raise ValueError(f"Target column '{target}' contains no usable values.")

        unique_count = non_missing_target.nunique()

        if unique_count <= 1:
            raise ValueError(f"Target column '{target}' must contain at least two unique values.")

        missing_count = target_data.isna().sum()

        missing_percentage = (missing_count/len(self.dataset)) * 100

        self.target = target

        self.target_info = {
            "target": target,
            "unique_count": unique_count,
            "missing_count": int(missing_count),
            "missing_percentage": float(round(missing_percentage, 2))
        }

        # Reset previously prepared data if target changes
        self.X = None
        self.y = None
        self.feature_names = []

        return self.target_info

    def prepare_feature_target(self):
        """Separates the database into model features X and target y."""

        if self.target is None:
            raise ValueError("No target column has been selected. "
                             "Call set_target() before preparing training data.")

        # Do not invent missing target values
        # Rows without a known target cannot be used for supervised training
        
        training_data = self.dataset.dropna(
            subset=[self.target]
        ).copy()

        if training_data.empty:
            raise ValueError("No usable rows remain after removing missing target values.")

        # Separate features and target
        X = training_data.drop(
            columns=[self.target]
        ).copy()

        y = training_data[self.target].copy()

        if X.empty or X.shape[1] == 0:
            raise ValueError("No input features remain after removing the target column.")

        # Extra safety check layer
        if self.target in X.columns:
            raise RuntimeError(
                "Target column was not properly removed from the training features."
            )

        # Target should not contain any missing values now
        if y.isna().any():
            raise RuntimeError(
                "Target still contains some missing values after preparation."
            )

        # Detect infinity values because many sklearn models reject them
        numeric_data = X.select_dtypes(
            include=["number"]
        )

        if not numeric_data.empty:
            has_infinte_values = np.isinf(numeric_data.to_numpy()).any()

            if has_infinte_values:
                raise ValueError(
                    "Input features contain infinite values. Clean them before model training."
                )

        self.X = X
        self.y = y
        self.feature_names = X.columns.tolist()

        return self.X, self.y

    def split_data(self, test_size = 0.20, random_state=42, stratify=None):
        """Splits the prepared features and target into training and testing sets."""

        if self.X is None or self.y is None:
            raise ValueError(
                "Training data has not been prepared. "
                "Call perpare_features_target() first."
            )

        if not 0 < test_size < 1:
            raise ValueError(
                "test_size must be between 0 and 1."
            )

        if self.task_type is None:
            raise ValueError(
                "Task type has not been selected."
            )

        # Automatic Stratification
        if stratify is None:
            use_stratification = (
                self.task_type == "classification"
            )
        else:
            use_stratification = stratify

        stratify_data = None

        if use_stratification:

            if self.task_type != "classification":
                raise ValueError(
                    "Stratification should only be used for classification tasks."
                )

            class_counts = self.y.value_counts()

            if class_counts.min() < 2:
                raise ValueError(
                    "Each class must contain at least tow samples for stratified splitting."
                )

            stratify_data = self.y

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        ) = train_test_split(
            self.X,
            self.y,
            test_size=test_size,
            random_state= random_state,
            stratify=stratify_data
        )

        return {
            "training_rows": len(self.X_train),
            "testing_rows": len(self.X_test),
            "test_size": test_size,
            "random_state": random_state,
            "stratified": use_stratification
        }

    def build_preprocessor(self, model_name):
        """Builds preprocessing for numeric and categorical features."""

        if self.X_train is None:
            raise ValueError(
                "Training data has not been split yet. Call split_data() before building the preprocessor."
            )

        numeric_features = self.X_train.select_dtypes(include=["number"]).columns.tolist()

        categorical_features = self.X_train.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()

        handled_features = (numeric_features + categorical_features)

        unsupported_features = [
            column
            for column in self.X_train.columns
            if column not in handled_features
        ]

        if unsupported_features:
            raise ValueError(
                "Unsupported feature types found in columns: "
                f"{unsupported_features}"
            )

        # numeric preprocessing
        numeric_steps = [
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]

        if model_name in self.SCALE_SENSITIVE_MODELS:
            numeric_steps.append(
                (
                    "scaler",
                    StandardScaler()
                )
            )

        numeric_pipeline = Pipeline(steps=numeric_steps)

        # categorical preprocessing
        categorical_pipeline = Pipeline(
            steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
            ]
        )

        transformers = []

        if numeric_features:
            transformers.append(
                (
                    "numeric",
                    numeric_pipeline,
                    numeric_features
                )
            )

        if categorical_features:
            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    categorical_features
                )
            )

        if not transformers:
            raise ValueError(
                "No supported features are available for preprocessing."
            )

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

    def set_task_type(self, task_type):
        """Validates and stores the ML task type."""

        valid_task_types = {
            "classification",
            "regression"
        }

        if task_type not in valid_task_types:
            raise ValueError(
                "task_type must be either 'classification' or 'regression'."
            )

        self.task_type = task_type
        return self.task_type

    def initialize_model(self, model_name, parameters=None):
        """Initializes a supported model using optional parameters."""

        if not isinstance(model_name, str):
            raise TypeError(
                "model_name must be a string"
            )

        if parameters is None:
            parameters = {}

        if not isinstance(parameters, dict):
            raise TypeError(
                "parameters must be provided as a dictionary."
            )

        if self.task_type is None:
            raise ValueError(
                "Task type has not been selected."
            )

        if self.task_type == "classification":
            model_locked = self.CLASSIFICATION_MODELS

        elif self.task_type == "regression":
            model_locked = self.REGRESSION_MODELS

        else:
            raise ValueError(
                f"Unsupported task type '{self.task_type}'."
            )

        if model_name not in model_locked:
            raise ValueError(
                f"Model '{model_name}' is not supported for {self.task_type}'."
            )

        model_class = model_locked[model_name]

        model_parameters = self.DEFAULT_MODEL_PARAMETERS.get(model_name, {}).copy()

        # Caller parameters override Atlas defaults
        model_parameters.update(parameters)

        try:
            model = model_class(
                **model_parameters
            )
        except TypeError as error:
            raise ValueError(
                f"Invalid parameters for model '{model_name}': {error}"
            ) from error

        return model

    def build_model_pipeline(self, model_name, parameters=None):
        """Builds the complete preprocessing and model pipeline."""

        preprocessor = self.build_preprocessor(model_name)

        model = self.initialize_model(
            model_name,
            parameters=parameters
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

        return pipeline

    def train_model(self, model_name, parameters=None):
        """Initialized, trains, and stores one ML model."""

        if self.X_train is None or self.y_train is None:
            raise ValueError(
                "Training data has not been split yet. Call split_data() before training model."
            )

        # Create the model using the registry (model_locked)
        model = self.build_model_pipeline(model_name, parameters=parameters)

        try:
            model.fit(self.X_train, self.y_train)

        except Exception as error:
            raise RuntimeError(
                f"Training failed for model '{model_name}': {error}"
            ) from error

        # Store trained model
        self.trained_models[model_name] = model

        # Store useful metadata
        self.model_metadata[model_name] = {
            "model_name": model_name,
            "task_type": self.task_type,
            "target": self.target,
            "features": self.feature_names.copy(),
            "parameters": model.get_params(),
            "training_rows": len(self.X_train)
        }

        return model

    def train_models(self, model_names, parameters=None):
        """
        Trains multiple ML models.

        - Parameters:
        
        model_names : list
            Names of supported models to train

        parameters : dict, optional
            Per-model parameter dictionaries.

            Example:
            {
                "logistic_regression": {
                "max_iter": 2000
                },
                "random_forest": {
                "n_estimators": 200,
                "random_state": 42
                }
            }

        - Return:

        dict
            dictionary that contains the trained models
        """

        if self.X_train is None or self.y_train is None:
            raise ValueError(
                "Training has not been done yet. Call split_data() before calling trained models."
            )

        if not isinstance(model_names, list):
            raise TypeError(
                "model_names must be provided as a list."
            )

        if not model_names:
            raise ValueError(
                "model_names cannot be empty."
            )

        for model_name in model_names:
            if not isinstance(model_name, str):
                raise TypeError(
                    "Every model name must be a string."
                )

        if len(model_names) != len(set(model_names)):
            raise ValueError(
                "model_names cannot be duplicates."
            )

        if parameters is None:
            parameters = {}

        if not isinstance(parameters, dict):
            raise TypeError(
                "parameters must be provided as a dictionary."
            )

        trained_models = {}

        for model_name in model_names:
            model_parameters = parameters.get(
                model_name, {}
            )

            if not isinstance(model_parameters, dict):
                raise TypeError(
                    f"Parameters for '{model_name}' must be provided as a dictionary."
                )

            model = self.train_model(model_name, parameters=model_parameters)

            trained_models[model_name] = model

        return trained_models