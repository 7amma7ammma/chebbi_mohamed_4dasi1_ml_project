import argparse
import subprocess
import sys

from prefect import flow, task

# Import the existing modular functions through main.py.
from main import (
    prepare_data,
    split_data,
    train_random_forest,
    evaluate_model,
    save_model,
    load_model,
)

DATA_PATH = "diabetic_data.csv"
MODEL_PATH = "models/random_forest.joblib"


# --------------------------------------------------
# TASK 1: INSTALL DEPENDENCIES
# --------------------------------------------------


@task(name="Install dependencies")
def install_dependencies():
    """Install project dependencies from requirements.txt."""

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        check=True,
    )


# --------------------------------------------------
# TASK 2: CODE FORMATTING
# --------------------------------------------------


@task(name="Format code")
def format_code():
    """Format the three main Python files using Black."""

    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
    ]

    subprocess.run(
        [sys.executable, "-m", "black"] + files,
        check=True,
    )


# --------------------------------------------------
# TASK 3: CODE QUALITY
# --------------------------------------------------


@task(name="Check code quality")
def check_code_quality():
    """Check code quality using Flake8 without stopping the workflow."""

    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
    ]

    result = subprocess.run(
        [sys.executable, "-m", "flake8"] + files,
        check=False,
        capture_output=True,
        text=True,
    )

    if result.stdout:
        print("Flake8 report:")
        print(result.stdout)

    if result.stderr:
        print("Flake8 errors:")
        print(result.stderr)

    if result.returncode == 0:
        print("Code quality check passed!")
    else:
        print(
            f"Flake8 found issues (exit code {result.returncode}). "
            "Continuing workflow."
        )


# --------------------------------------------------
# TASK 4: CODE SECURITY
# --------------------------------------------------


@task(name="Check code security")
def check_code_security():
    """Scan Python files using Bandit without stopping the workflow."""

    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
    ]

    result = subprocess.run(
        [sys.executable, "-m", "bandit", "-q"] + files,
        check=False,
        capture_output=True,
        text=True,
    )

    if result.stdout:
        print("Bandit security report:")
        print(result.stdout)

    if result.stderr:
        print("Bandit messages:")
        print(result.stderr)

    if result.returncode == 0:
        print("Security check passed!")
    else:
        print(
            f"Bandit reported security findings "
            f"(exit code {result.returncode}). Continuing workflow."
        )


# --------------------------------------------------
# TASK 5: UNIT TESTS
# --------------------------------------------------


@task(name="Run unit tests")
def run_unit_tests():
    """Execute the project's unit tests using Pytest."""

    subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        check=True,
    )


# --------------------------------------------------
# TASK 6: DATA PREPARATION
# --------------------------------------------------


@task(name="Prepare data")
def prepare_data_task(data_path=DATA_PATH):
    """Prepare the dataset and create training/test sets."""

    data = prepare_data(data_path)

    X_train, X_test, y_train, y_test = split_data(data)

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# TASK 7: MODEL TRAINING
# --------------------------------------------------


@task(name="Train Random Forest")
def train_model_task(X_train, y_train):
    """Train and tune the Random Forest model."""

    result = train_random_forest(X_train, y_train)

    return result["model"]


# --------------------------------------------------
# TASK 8: SAVE MODEL
# --------------------------------------------------


@task(name="Save model")
def save_model_task(model, model_path=MODEL_PATH):
    """Save the trained model."""

    save_model(model, model_path)


# --------------------------------------------------
# TASK 9: LOAD MODEL
# --------------------------------------------------


@task(name="Load model")
def load_model_task(model_path=MODEL_PATH):
    """Load a previously saved model."""

    return load_model(model_path)


# --------------------------------------------------
# TASK 10: MODEL EVALUATION
# --------------------------------------------------


@task(name="Evaluate model")
def evaluate_model_task(model, X_train, y_train, X_test, y_test):
    """Evaluate the model on the test dataset."""

    return evaluate_model(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
    )


# --------------------------------------------------
# TASK 11: PREDICTION
# --------------------------------------------------


@task(name="Make predictions")
def predict_task(model, X_test):
    """Generate predictions for test data."""

    predictions = model.predict(X_test)

    print("\nFirst 10 predictions:")
    print(predictions[:10])

    return predictions


# --------------------------------------------------
# FLOW 1: CODE MONITORING
# --------------------------------------------------


@flow(name="code")
def code_flow():
    """Run formatting, quality, security and unit tests."""

    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()


# --------------------------------------------------
# FLOW 2: TRAINING
# --------------------------------------------------


@flow(name="train")
def train_flow():
    """Prepare data and train the Random Forest model."""

    data = prepare_data_task()

    X_train, X_test, y_train, y_test = data

    model = train_model_task(X_train, y_train)

    return model


# --------------------------------------------------
# FLOW 3: EVALUATION
# --------------------------------------------------


@flow(name="evaluate")
def evaluate_flow():
    """Load the model and evaluate its performance."""

    model = load_model_task()

    data = prepare_data_task()

    X_train, X_test, y_train, y_test = data

    results = evaluate_model_task(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
    )

    predict_task(model, X_test)

    return results


# --------------------------------------------------
# FLOW 4: COMPLETE PIPELINE
# --------------------------------------------------


@flow(name="all")
def all_flow():
    """Run code checks, training, saving and evaluation."""

    install_dependencies()

    code_flow()

    data = prepare_data_task()

    X_train, X_test, y_train, y_test = data

    model = train_model_task(X_train, y_train)

    save_model_task(model)

    loaded_model = load_model_task()

    results = evaluate_model_task(
        loaded_model,
        X_train,
        y_train,
        X_test,
        y_test,
    )

    predict_task(loaded_model, X_test)

    return results


# --------------------------------------------------
# COMMAND-LINE EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Prefect ML Pipeline")

    parser.add_argument(
        "--flow",
        type=str,
        choices=["all", "train", "entrainement", "evaluate", "code"],
        required=True,
        help="Choose the Prefect flow to execute",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow in ["train", "entrainement"]:
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()
