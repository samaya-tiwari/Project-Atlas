import inspect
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

from atlas.models.model_recommender import ModelRecommender


class _AliasDict(dict):
    """Dictionary resolving model aliases at lookup time while storing only canonical keys."""

    def __init__(self, aliases, *args, **kwargs):
        super().__init__()
        self._aliases = aliases
        if args or kwargs:
            self.update(*args, **kwargs)

    def _resolve_key(self, key):
        if isinstance(key, str):
            normalized = key.strip().lower()
            return self._aliases.get(normalized, normalized)
        return key

    def __contains__(self, key):
        return super().__contains__(self._resolve_key(key))

    def __getitem__(self, key):
        return super().__getitem__(self._resolve_key(key))

    def __setitem__(self, key, value):
        super().__setitem__(self._resolve_key(key), value)

    def __delitem__(self, key):
        super().__delitem__(self._resolve_key(key))

    def get(self, key, default=None):
        return super().get(self._resolve_key(key), default)

    def pop(self, key, *args):
        return super().pop(self._resolve_key(key), *args)

    def setdefault(self, key, default=None):
        return super().setdefault(self._resolve_key(key), default)

    def update(self, *args, **kwargs):
        for k, v in dict(*args, **kwargs).items():
            self[k] = v

    def copy(self):
        return _AliasDict(self._aliases, self)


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

    MODEL_ALIASES = {
        "rf": "random_forest",
        "dt": "decision_tree",
        "lr": "logistic_regression",
        "dtr": "decision_tree_regressor",
        "rfr": "random_forest_regressor"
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
        self.problem_type_override = None

        self.X = None
        self.y = None

        self.feature_names = []
        self.target_info = {}

        self.excluded_features = []
        self.converted_numeric_features = []
        self.feature_preparation_info = {}

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.random_state = None
        self.split_info = {}

        self.trained_models = _AliasDict(self.MODEL_ALIASES)
        self.model_metadata = _AliasDict(self.MODEL_ALIASES)

        if target is not None:
            self.set_target(target)

        if task_type is not None:
            self.set_task_type(task_type)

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

        previous_target = self.target
        self.target = target

        self.target_info = {
            "target": target,
            "unique_count": unique_count,
            "missing_count": int(missing_count),
            "missing_percentage": float(round(missing_percentage, 2))
        }

        if previous_target is not None and target != previous_target:
            self.problem_type_override = None
            self.task_type = None

        # Reset previously prepared data and splits when target changes
        self.X = None
        self.y = None
        self.feature_names = []

        self.excluded_features = []
        self.converted_numeric_features = []
        self.feature_preparation_info = {}

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.split_info = {}
        self.trained_models = _AliasDict(self.MODEL_ALIASES)
        self.model_metadata = _AliasDict(self.MODEL_ALIASES)

        return self.target_info

    def detect_identifier_features(self, X):
        """
        Detects columns that strongly resemble identifiers;
        
        A features is considered identifier-like when:
            - its name strongly suggests an ID, and
            - at least 95% of its non-missing values are unique.
        """

        identifier_features = []

        for column in X.columns:

            column_name = str(column).strip()
            lower_name = column_name.lower()

            # Normalize common separators so names such as:
            # customerID, customer_id, customer-id, customer idcan all be recognized.
            normalized_name = (
                lower_name
                .replace("_", "")
                .replace("-", "")
                .replace(" ", "")
            )

            name_looks_like_id = (
                normalized_name == "id"
                or normalized_name.endswith("id")
                or "uuid" in normalized_name
                or "guid" in normalized_name
            )

            if not name_looks_like_id:
                continue

            column_data = X[column]

            # Ignore actual missing values when checking uniqueness
            usable_data = column_data.dropna()

            # Also ignore blank strings
            if (
                pd.api.types.is_object_dtype(usable_data)
                or pd.api.types.is_string_dtype(usable_data)
            ):
                usable_data = (
                    usable_data
                    .astype("string")
                    .str.strip()
                )

                usable_data = usable_data[
                    usable_data != ""
                ]

            if usable_data.empty:
                continue

            unique_count = int(
                usable_data.nunique()
            )

            usable_count = len(
                usable_data
            )

            unique_ratio = (
                unique_count / usable_count
            )

            if unique_ratio >= 0.95:
                identifier_features.append(column)

        return identifier_features

    def convert_numeric_like_features(self, X, numeric_threshold=0.95):
        """
        Converts text columns to numeric when nearly all non-missing values can be interpreted as numbers.

        Blank and whitespace-only strings are treated as missing values.
        """

        converted_features = []
        text_features = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

        for column in text_features:
            original_data = X[column]

            cleaned_data = (original_data.astype(str).str.strip())

            # Blank strings should behave like missing values
            cleaned_data = cleaned_data.mask(cleaned_data.eq(""), pd.NA)

            non_missing_data = (cleaned_data.dropna())

            if non_missing_data.empty:
                X[column] = original_data.mask(cleaned_data.isna(), np.nan)
                continue

            numeric_data = pd.to_numeric(non_missing_data, errors="coerce")
            numeric_ratio = (numeric_data.notna().mean())

            if numeric_ratio >= numeric_threshold:
                X[column] = pd.to_numeric(cleaned_data, errors="coerce")

                converted_features.append(column)
            else:
                # Keep true categorical data categorical, but normalize blank strings to NaN so the categorical imputer can handle them.
                X[column] = original_data.mask(cleaned_data.isna(), np.nan)

        return X, converted_features
    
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

        # Detect and remove identifier-like features
        identifier_features = (self.detect_identifier_features(X))

        if identifier_features:
            X = X.drop(columns=identifier_features)

        # Detect text columns that actually contain numbers 
        (X , converted_numeric_features) = self.convert_numeric_like_features(X)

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

        self.excluded_features = (identifier_features.copy())
        self.converted_numeric_features = (converted_numeric_features.copy())
        self.feature_preparation_info = {
            "excluded_identifier_features": self.excluded_features.copy(),

            "converted_numeric_feautres": self.converted_numeric_features.copy(),

            "final_feature_count": len(self.feature_names)
        }

        return self.X, self.y

    def detect_problem_type(self, task_type=None):
        """Detects or overrides problem type using ModelRecommender."""

        if self.target is None:
            raise ValueError("No target column has been selected. Call set_target() first.")

        recommender = ModelRecommender(
            self.dataset,
            target=self.target,
            problem_type_override=self.problem_type_override,
        )
        prob_info = recommender.detect_problem_type(task_type=task_type)
        self.task_type = prob_info.get("task_type")
        return prob_info

    def split_data(self, target=None, test_size=0.20, random_state=42, stratify=True, task_type=None):
        """Splits the prepared features and target into training and testing sets."""

        if target is not None:
            self.set_target(target)

        if self.X is None or self.y is None:
            self.prepare_feature_target()

        if not (isinstance(test_size, (int, float)) and not isinstance(test_size, bool) and 0 < test_size < 1):
            raise ValueError("test_size must be a float strictly between 0 and 1.")

        if random_state is not None and (isinstance(random_state, bool) or not isinstance(random_state, int)):
            raise ValueError("random_state must be an integer or None.")

        if task_type is not None or self.task_type is None:
            self.detect_problem_type(task_type=task_type)

        if stratify is None:
            want_stratify = self.task_type == "classification"
        elif isinstance(stratify, bool):
            want_stratify = stratify
        else:
            raise TypeError("stratify must be a boolean or None.")

        stratify_data = None
        is_stratified = False

        if self.task_type == "classification" and want_stratify:
            class_counts = self.y.value_counts()
            test_rows = int(round(len(self.y) * test_size))
            train_rows = len(self.y) - test_rows

            # Stratification requires at least 2 samples per class and enough rows in each split
            if (class_counts.min() >= 2) and (test_rows >= len(class_counts)) and (train_rows >= len(class_counts)):
                stratify_data = self.y
                is_stratified = True

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        ) = train_test_split(
            self.X,
            self.y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_data
        )

        self.random_state = random_state
        self.trained_models = _AliasDict(self.MODEL_ALIASES)
        self.model_metadata = _AliasDict(self.MODEL_ALIASES)
        self.split_info = {
            "target": self.target,
            "task_type": self.task_type,
            "test_size": float(test_size),
            "random_state": random_state,
            "stratified": is_stratified,
            "training_rows": len(self.X_train),
            "testing_rows": len(self.X_test),
            "features": len(self.feature_names)
        }

        return self.split_info

    def _resolve_model_name(self, model_name):
        """Normalizes model identifiers and resolves shorthand aliases."""
        if not isinstance(model_name, str):
            raise TypeError("model_name must be a string")
        normalized = model_name.strip().lower()
        return self.MODEL_ALIASES.get(normalized, normalized)

    def build_preprocessor(self, model_name):
        """Builds preprocessing for numeric and categorical features."""

        if self.X_train is None:
            raise ValueError(
                "Training data has not been split yet. Call split_data() before building the preprocessor."
            )

        canonical_name = self._resolve_model_name(model_name)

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

        if canonical_name in self.SCALE_SENSITIVE_MODELS:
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

        self.problem_type_override = task_type
        if self.target is not None:
            self.detect_problem_type(task_type=task_type)
        else:
            self.task_type = task_type
        return self.task_type

    def initialize_model(self, model_name, model_params=None, task_type=None, parameters=None):
        """Initializes a supported model using optional parameters."""

        canonical_name = self._resolve_model_name(model_name)

        effective_params = model_params if model_params is not None else parameters
        if effective_params is None:
            effective_params = {}

        if not isinstance(effective_params, dict):
            raise TypeError(
                "model_params must be provided as a dictionary."
            )

        active_task = task_type if task_type is not None else self.task_type
        if active_task is None and self.target is not None:
            active_task = self.detect_problem_type().get("task_type")

        if active_task is None:
            raise ValueError(
                "Task type has not been selected."
            )

        if active_task == "classification":
            model_locked = self.CLASSIFICATION_MODELS
            opposing_models = self.REGRESSION_MODELS

        elif active_task == "regression":
            model_locked = self.REGRESSION_MODELS
            opposing_models = self.CLASSIFICATION_MODELS

        else:
            raise ValueError(
                f"Invalid task_type '{active_task}'. Must be 'classification' or 'regression'."
            )

        if canonical_name in opposing_models:
            raise ValueError(
                f"Model '{canonical_name}' belongs to {list(opposing_models.keys())} and cannot be used for {active_task}."
            )

        if canonical_name not in model_locked:
            raise ValueError(
                f"Unsupported model '{canonical_name}'. Supported: {list(model_locked.keys())}"
            )

        model_class = model_locked[canonical_name]
        valid_params = set(inspect.signature(model_class).parameters.keys())
        invalid_keys = sorted(set(effective_params.keys()) - valid_params)
        if invalid_keys:
            raise ValueError(
                f"Invalid parameter(s) for '{canonical_name}': {invalid_keys}"
            )

        model_parameters = self.DEFAULT_MODEL_PARAMETERS.get(canonical_name, {}).copy()
        if "random_state" in valid_params and self.random_state is not None:
            model_parameters["random_state"] = self.random_state

        # Caller parameters override Atlas defaults and propagated seed
        model_parameters.update(effective_params)

        try:
            model = model_class(
                **model_parameters
            )
        except TypeError as error:
            raise ValueError(
                f"Invalid parameters for model '{canonical_name}': {error}"
            ) from error

        if hasattr(model, "_validate_params"):
            model._validate_params()

        return model

    def build_model_pipeline(self, model_name, parameters=None, model_params=None, task_type=None):
        """Builds the complete preprocessing and model pipeline."""

        canonical_name = self._resolve_model_name(model_name)
        preprocessor = self.build_preprocessor(canonical_name)

        model = self.initialize_model(
            canonical_name,
            model_params=model_params,
            task_type=task_type,
            parameters=parameters,
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

        return pipeline

    def _build_model_metadata(self, canonical_name, raw_name, fitted_model):
        """Constructs standardized provenance metadata for a fitted model or pipeline."""
        estimator = fitted_model.named_steps["model"] if isinstance(fitted_model, Pipeline) else fitted_model
        return {
            "model_name": canonical_name,
            "model_alias": raw_name if raw_name != canonical_name else None,
            "model_class": estimator.__class__.__name__,
            "task_type": self.task_type,
            "target": self.target,
            "feature_names": list(self.feature_names),
            "features": self.feature_names.copy(),
            "num_features": len(self.feature_names),
            "excluded_features": self.excluded_features.copy(),
            "converted_numeric_features": self.converted_numeric_features.copy(),
            "training_rows": len(self.X_train),
            "testing_rows": len(self.X_test),
            "parameters": estimator.get_params(),
            "pipeline_parameters": fitted_model.get_params(),
        }

    def train_model(self, model_name, parameters=None, model_params=None):
        """Initializes, trains, and stores one ML model pipeline."""

        if self.X_train is None or self.y_train is None:
            raise ValueError(
                "Training data has not been split yet. Call split_data() before training model."
            )

        canonical_name = self._resolve_model_name(model_name)
        raw_name = model_name.strip().lower()
        pipeline = self.build_model_pipeline(
            canonical_name,
            parameters=parameters,
            model_params=model_params,
        )

        try:
            pipeline.fit(self.X_train, self.y_train)

        except Exception as error:
            raise RuntimeError(
                f"Training failed for model '{canonical_name}': {error}"
            ) from error

        self.trained_models[canonical_name] = pipeline
        self.model_metadata[canonical_name] = self._build_model_metadata(
            canonical_name, raw_name, pipeline
        )

        return pipeline

    def get_training_summary(self):
        """Returns a clean, serializable summary of the training state."""

        return {
            "task_type": self.task_type,
            "target": self.target,
            "training_rows": len(self.X_train) if self.X_train is not None else 0,
            "testing_rows": len(self.X_test) if self.X_test is not None else 0,
            "features": len(self.feature_names),
            "trained_models": list(self.trained_models.keys()),
        }

    def train_models(self, models, model_params=None, parameters=None):
        """Validates, fits, and tracks one or more ML models with fail-fast checks."""

        if self.X_train is None or self.y_train is None:
            raise ValueError(
                "Data has not been split. Call split_data() before training."
            )

        if isinstance(models, str):
            model_list = [models]
        elif isinstance(models, (bytes, bytearray, dict)):
            raise TypeError(
                "models must be a model name string or an iterable of strings."
            )
        else:
            try:
                model_list = list(models)
            except TypeError as error:
                raise TypeError(
                    "models must be a model name string or an iterable of strings."
                ) from error

        if not model_list:
            raise ValueError("At least one model must be provided for training.")

        raw_params = model_params if model_params is not None else parameters
        if raw_params is None:
            raw_params = {}

        if not isinstance(raw_params, dict):
            raise TypeError(
                f"model_params must be a dictionary, but got {type(raw_params)}"
            )

        canonical_entries = []
        seen = set()
        for raw_name in model_list:
            if not isinstance(raw_name, str):
                raise TypeError(
                    f"Model name must be a string, but got {type(raw_name)}"
                )
            normalized = raw_name.strip().lower()
            canonical = self.MODEL_ALIASES.get(normalized, normalized)
            if canonical not in seen:
                seen.add(canonical)
                canonical_entries.append((canonical, normalized))

        canonical_names = [entry[0] for entry in canonical_entries]

        per_model_params = {}
        if raw_params:
            has_nested_params = any(isinstance(val, dict) for val in raw_params.values())
            is_flat_single = False
            if len(canonical_names) == 1 and not has_nested_params:
                resolved_outer = {
                    self.MODEL_ALIASES.get(k.strip().lower(), k.strip().lower())
                    for k in raw_params.keys()
                    if isinstance(k, str)
                }
                is_flat_single = canonical_names[0] not in resolved_outer

            if is_flat_single:
                per_model_params = {canonical_names[0]: raw_params}
            else:
                for key, val in raw_params.items():
                    if not isinstance(key, str):
                        raise ValueError(
                            f"Unknown outer key '{key}' in model_params. Expected model names from {canonical_names}."
                        )
                    resolved_key = self._resolve_model_name(key)
                    if resolved_key not in canonical_names:
                        raise ValueError(
                            f"Unknown outer key '{key}' in model_params. Expected model names from {canonical_names}."
                        )
                    if not isinstance(val, dict):
                        raise TypeError(
                            f"Parameters for '{resolved_key}' must be provided as a dictionary."
                        )
                    per_model_params[resolved_key] = val

        # 1. Fail-fast: validate and build all pipelines before fitting any model
        pipelines = {}
        for canonical_name, raw_name in canonical_entries:
            params = per_model_params.get(canonical_name, {})
            pipelines[canonical_name] = (
                raw_name,
                self.build_model_pipeline(canonical_name, model_params=params),
            )

        # 2. Fit pipelines and store models + metadata
        for canonical_name, (raw_name, pipeline) in pipelines.items():
            try:
                pipeline.fit(self.X_train, self.y_train)
            except Exception as error:
                raise RuntimeError(
                    f"Training failed for model '{canonical_name}': {error}"
                ) from error

            self.trained_models[canonical_name] = pipeline
            self.model_metadata[canonical_name] = self._build_model_metadata(
                canonical_name, raw_name, pipeline
            )

        return self.get_training_summary()

    def train(self, config=None):
        """Executes the end-to-end training workflow from a configuration dictionary."""

        if config is None:
            config = {}

        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")

        top_n = config.get("top_n", 3)
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
            raise ValueError("top_n must be a positive integer.")

        split_cfg = config.get("split")
        if split_cfg is None:
            split_cfg = {}
        if not isinstance(split_cfg, dict):
            raise TypeError("split must be a dictionary or None.")

        target = config.get("target")
        if target is not None:
            self.set_target(target)
        elif self.target is None:
            target_rec = ModelRecommender(self.dataset).recommend_target()
            recommended_target = target_rec.get("recommended_target")
            if not recommended_target:
                raise ValueError("Could not automatically determine a valid target column.")
            self.set_target(recommended_target)

        task_type = config.get("task_type")
        if task_type is not None:
            self.set_task_type(task_type)

        self.split_data(
            test_size=split_cfg.get("test_size", 0.20),
            random_state=split_cfg.get("random_state", 42),
            stratify=split_cfg.get("stratify", True),
            task_type=task_type,
        )

        user_models = config.get("models")
        recommendations = None
        if config.get("recommend_models") or user_models is None:
            recommender = ModelRecommender(
                self.dataset,
                target=self.target,
                problem_type_override=self.problem_type_override,
            )
            rec_result = recommender.recommend_models(task_type=self.task_type)
            recommendations = rec_result.get("recommended_models", [])

        if user_models is not None:
            selected_models = user_models
        else:
            selected_models = [item["model"] for item in (recommendations or [])[:top_n]]
            if not selected_models:
                raise ValueError("No recommended models available for training.")

        summary = self.train_models(
            selected_models,
            model_params=config.get("model_params"),
        )
        if recommendations is not None:
            summary["recommendations"] = recommendations

        return summary


CLASSIFICATION_MODELS = ModelTrainer.CLASSIFICATION_MODELS
REGRESSION_MODELS = ModelTrainer.REGRESSION_MODELS