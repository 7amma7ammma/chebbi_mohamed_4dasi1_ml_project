import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def load_data(data_path):
    """
    Load the diabetic patient dataset.

    Parameters:
        data_path (str): Path to diabetic_data.csv.

    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    data = pd.read_csv(data_path)

    print(f"Dataset loaded successfully: {data.shape[0]} rows, {data.shape[1]} columns")

    return data


def prepare_data(data_path):
    """
    Load and preprocess the diabetic dataset for 30-day readmission prediction.

    Parameters:
        data_path (str): Path to diabetic_data.csv.

    Returns:
        pd.DataFrame: Preprocessed and one-hot encoded dataset.
    """

    df = pd.read_csv(
        data_path, na_values=["?"], keep_default_na=False, low_memory=False
    )

    data = df.drop(columns=["weight", "payer_code"]).copy()

    # Handle missing values
    data["medical_specialty"] = data["medical_specialty"].fillna("Missing")
    data["race"] = data["race"].fillna("Unknown")

    data = data[data["diag_1"].notnull()]
    data = data[data["gender"] != "Unknown/Invalid"]

    # Identify informative medication variables
    med_cols = [
        "metformin",
        "repaglinide",
        "nateglinide",
        "chlorpropamide",
        "glimepiride",
        "acetohexamide",
        "glipizide",
        "glyburide",
        "tolbutamide",
        "pioglitazone",
        "rosiglitazone",
        "acarbose",
        "miglitol",
        "troglitazone",
        "tolazamide",
        "examide",
        "citoglipton",
        "insulin",
        "glyburide-metformin",
        "glipizide-metformin",
        "glimepiride-pioglitazone",
        "metformin-rosiglitazone",
        "metformin-pioglitazone",
    ]

    dominant = data[med_cols].apply(lambda s: s.value_counts(normalize=True).iloc[0])

    informative = dominant[dominant <= 0.99].index.tolist()

    data = data.drop(columns=dominant[dominant > 0.99].index.tolist())

    # Remove death and hospice discharges
    data = data[~data["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]

    # Keep the first encounter for each patient
    data = data.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")

    # Binary target
    data["readmitted_30"] = (data["readmitted"] == "<30").astype(int)

    # Group diagnosis codes
    def group_diag(code):
        code = str(code)

        if code[0] in "VE":
            return "Other"

        try:
            value = float(code)
        except ValueError:
            return "Other"

        if 390 <= value <= 459 or value == 785:
            return "Circulatory"
        if 460 <= value <= 519 or value == 786:
            return "Respiratory"
        if 520 <= value <= 579 or value == 787:
            return "Digestive"
        if 250 <= value < 251:
            return "Diabetes"
        if 800 <= value <= 999:
            return "Injury"
        if 710 <= value <= 739:
            return "Musculoskeletal"
        if 580 <= value <= 629 or value == 788:
            return "Genitourinary"
        if 140 <= value <= 239:
            return "Neoplasms"

        return "Other"

    data["diag_1_group"] = data["diag_1"].apply(group_diag)

    # Prior healthcare utilization
    data["service_utilization"] = data[
        ["number_outpatient", "number_emergency", "number_inpatient"]
    ].sum(axis=1)

    # Convert age categories into numerical midpoints
    data["age_numeric"] = data["age"].map(
        {f"[{i*10}-{i*10+10})": i * 10 + 5 for i in range(10)}
    )

    # Group discharge, admission source and admission type
    data["discharge_group"] = data["discharge_disposition_id"].apply(
        lambda c: (
            "Home"
            if c in [1, 6, 8]
            else (
                "Transferred"
                if c in [2, 3, 4, 5, 9, 10, 12, 15, 16, 17, 22, 23, 24, 27, 28, 29, 30]
                else "Other/Unknown"
            )
        )
    )

    data["admission_source_group"] = data["admission_source_id"].apply(
        lambda c: (
            "Referral"
            if c in [1, 2, 3]
            else (
                "Transfer"
                if c in [4, 5, 6, 10, 18, 19, 22, 25, 26]
                else "Emergency" if c == 7 else "Other/Unknown"
            )
        )
    )

    data["admission_type_group"] = data["admission_type_id"].apply(
        lambda c: (
            "Emergency/Urgent"
            if c in [1, 2, 7]
            else "Elective" if c == 3 else "Other/Unknown"
        )
    )

    # Group medical specialties
    top = data["medical_specialty"].value_counts().nlargest(8).index.tolist()

    data["medical_specialty_group"] = data["medical_specialty"].apply(
        lambda x: x if x in top else "Missing" if x == "Missing" else "Other"
    )

    # Log transformation of skewed variables
    skewed_columns = [
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "service_utilization",
    ]

    for col in skewed_columns:
        data[col + "_log"] = np.log1p(data[col])

    # One-hot encoding
    nominal = [
        "race",
        "gender",
        "diag_1_group",
        "discharge_group",
        "admission_source_group",
        "admission_type_group",
        "medical_specialty_group",
        "max_glu_serum",
        "A1Cresult",
        "change",
        "diabetesMed",
    ] + informative

    redundant = [
        "encounter_id",
        "patient_nbr",
        "readmitted",
        "age",
        "diag_1",
        "diag_2",
        "diag_3",
        "discharge_disposition_id",
        "admission_source_id",
        "admission_type_id",
        "medical_specialty",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "service_utilization",
    ]

    data_encoded = pd.get_dummies(data, columns=nominal, drop_first=True)

    data_encoded = data_encoded.drop(columns=redundant)

    print("Preprocessing completed successfully.")
    print("Prepared dataset shape:", data_encoded.shape)
    print("\nTarget distribution:")
    print(data_encoded["readmitted_30"].value_counts(normalize=True))

    return data_encoded


def split_data(data, test_size=0.2, random_state=42):
    """
    Separate features and target, then split the dataset.

    Parameters:
        data (pd.DataFrame): Preprocessed dataset.
        test_size (float): Proportion reserved for testing.
        random_state (int): Random seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test
    """
    if "readmitted_30" not in data.columns:
        raise ValueError("Target column 'readmitted_30' is missing.")

    X = data.drop(columns=["readmitted_30"]).astype(float)
    y = data["readmitted_30"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print("Data splitting completed successfully.")
    print(f"Training set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")

    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """
    Train the baseline and four classification models.

    Hyperparameters are optimized using RandomizedSearchCV
    with average precision (PR-AUC) as the scoring metric.

    Returns:
        dict: Trained models and their tuning information.
    """
    import time

    from sklearn.model_selection import (
        RandomizedSearchCV,
        StratifiedKFold,
        train_test_split,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    RANDOM_STATE = 42

    N_ITER_DT = 12
    N_ITER_RF = 6
    N_ITER_KNN = 4
    N_ITER_SVM = 4

    CV_FOLDS = 3
    SVM_TRAIN_SIZE = 15000

    numeric_features = [
        "time_in_hospital",
        "num_lab_procedures",
        "num_procedures",
        "num_medications",
        "number_diagnoses",
        "age_numeric",
        "number_outpatient_log",
        "number_emergency_log",
        "number_inpatient_log",
        "service_utilization_log",
    ]

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def scaled(estimator):
        """Scale continuous features while preserving dummy variables."""
        preprocessor = ColumnTransformer(
            [("num", StandardScaler(), numeric_features)], remainder="passthrough"
        )

        return Pipeline([("prep", preprocessor), ("model", estimator)])

    def tune(name, pipeline, param_dist, n_iter):
        """Optimize model hyperparameters using PR-AUC."""
        start_time = time.time()

        search = RandomizedSearchCV(
            pipeline,
            param_dist,
            n_iter=n_iter,
            scoring="average_precision",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
        )

        search.fit(X_train, y_train)

        tuning_time = time.time() - start_time

        print(
            f"{name}: tuning completed in {tuning_time:.0f}s"
            f" | Best CV PR-AUC = {search.best_score_:.4f}"
        )
        print("Best parameters:", search.best_params_)

        return {
            "model": search.best_estimator_,
            "tuning_time": tuning_time,
            "best_params": search.best_params_,
            "cv_pr_auc": search.best_score_,
        }

    results = {}

    # 1. Dummy Classifier baseline
    print("\nTraining Dummy Classifier...")

    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)

    results['Baseline (always "no")'] = {
        "model": dummy,
        "tuning_time": None,
        "best_params": None,
        "cv_pr_auc": None,
    }

    # 2. Decision Tree
    print("\nTraining Decision Tree...")

    results["Decision Tree"] = tune(
        "Decision Tree",
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {
            "max_depth": [3, 4, 5, 6, 8, 10, 15],
            "min_samples_leaf": [20, 50, 100, 200, 400],
            "criterion": ["gini", "entropy"],
        },
        N_ITER_DT,
    )

    # 3. Random Forest
    print("\nTraining Random Forest...")

    results["Random Forest"] = tune(
        "Random Forest",
        RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE),
        {
            "max_depth": [8, 12, 16, None],
            "min_samples_leaf": [5, 10, 20, 50],
            "max_features": ["sqrt", 0.3],
            "class_weight": ["balanced", "balanced_subsample"],
        },
        N_ITER_RF,
    )

    # 4. K-Nearest Neighbors
    print("\nTraining KNN...")

    results["KNN"] = tune(
        "KNN",
        scaled(KNeighborsClassifier(n_jobs=-1)),
        {
            "model__n_neighbors": [15, 31, 51, 101],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        },
        N_ITER_KNN,
    )

    # 5. Support Vector Machine
    print("\nPreparing SVM training subsample...")

    X_svm, _, y_svm, _ = train_test_split(
        X_train,
        y_train,
        train_size=SVM_TRAIN_SIZE,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )

    print(
        f"SVM training subsample: {len(X_svm):,} rows "
        f"({y_svm.mean() * 100:.2f}% positive)"
    )

    print("\nTraining SVM...")

    results["SVM"] = tune(
        "SVM",
        scaled(SVC(kernel="rbf", class_weight="balanced", cache_size=1000)),
        {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.003]},
        N_ITER_SVM,
    )

    # Keep the SVM training subset for subsequent evaluation.
    results["SVM"]["X_train"] = X_svm
    results["SVM"]["y_train"] = y_svm

    print("\nAll models trained successfully.")

    return results


def train_random_forest(X_train, y_train):
    """
    Train and tune a Random Forest classifier.

    Uses stratified cross-validation and Average Precision
    to select the best hyperparameters.

    Returns:
        dict: Trained model and tuning information.
    """
    import time

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

    random_state = 42
    cv_folds = 3

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    model = RandomForestClassifier(
        n_estimators=200, n_jobs=-1, random_state=random_state
    )

    param_dist = {
        "max_depth": [8, 12, 16, None],
        "min_samples_leaf": [5, 10, 20, 50],
        "max_features": ["sqrt", 0.3],
        "class_weight": ["balanced", "balanced_subsample"],
    }

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=6,
        scoring="average_precision",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )

    start_time = time.time()

    search.fit(X_train, y_train)

    tuning_time = time.time() - start_time

    print("Random Forest training completed.")
    print("Best CV PR-AUC:", search.best_score_)
    print("Best parameters:", search.best_params_)
    print(f"Tuning time: {tuning_time:.2f} seconds")

    return {
        "model": search.best_estimator_,
        "tuning_time": tuning_time,
        "best_params": search.best_params_,
        "cv_pr_auc": search.best_score_,
    }


def evaluate_model(model, X_train, y_train, X_test, y_test):
    """
    Evaluate a trained model using PR-AUC and classification metrics.

    Selects a decision threshold using out-of-fold predictions
    from the training data, then evaluates on the test data.
    """
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import (
        average_precision_score,
        roc_auc_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        f1_score,
        accuracy_score,
        confusion_matrix,
    )

    cv_oof = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Generate out-of-fold probabilities using training data only
    oof_scores = cross_val_predict(
        model, X_train, y_train, cv=cv_oof, method="predict_proba", n_jobs=-1
    )[:, 1]

    # Find the threshold that maximizes F1 on training OOF predictions
    precision, recall, thresholds = precision_recall_curve(y_train, oof_scores)

    f1_values = (
        2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_values)
    best_threshold = thresholds[best_index]

    # Evaluate on the untouched test set
    test_scores = model.predict_proba(X_test)[:, 1]

    default_predictions = (test_scores >= 0.5).astype(int)
    tuned_predictions = (test_scores >= best_threshold).astype(int)

    results = {
        "pr_auc": average_precision_score(y_test, test_scores),
        "roc_auc": roc_auc_score(y_test, test_scores),
        "threshold": float(best_threshold),
        "accuracy_default": accuracy_score(y_test, default_predictions),
        "precision_tuned": precision_score(y_test, tuned_predictions, zero_division=0),
        "recall_tuned": recall_score(y_test, tuned_predictions, zero_division=0),
        "f1_tuned": f1_score(y_test, tuned_predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, tuned_predictions).tolist(),
    }

    print("\nRandom Forest Evaluation")
    print("------------------------")
    for name, value in results.items():
        print(f"{name}: {value}")

    return results


def save_model(model, model_path):
    """
    Save a trained model using joblib.
    """
    import joblib
    import os

    directory = os.path.dirname(model_path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    joblib.dump(model, model_path)
    print(f"Model saved successfully: {model_path}")


def load_model(model_path):
    """
    Load a previously saved model using joblib.
    """
    import joblib
    import os

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = joblib.load(model_path)
    print(f"Model loaded successfully: {model_path}")

    return model
