import argparse

from model_pipeline import (
    prepare_data,
    split_data,
    train_random_forest,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(
        description="Diabetic Patient Readmission Prediction Pipeline"
    )

    parser.add_argument(
        "--data", type=str, default="diabetic_data.csv", help="Path to the dataset"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="random_forest",
        choices=["random_forest"],
        help="Model to train",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="models/random_forest.joblib",
        help="Path to save the trained model",
    )

    args = parser.parse_args()

    print("\n1. Preparing data...")
    data = prepare_data(args.data)

    print("\n2. Splitting data...")
    X_train, X_test, y_train, y_test = split_data(data)

    print("\n3. Training Random Forest...")
    training_result = train_random_forest(X_train, y_train)
    model = training_result["model"]

    print("\n4. Evaluating model...")
    evaluation_results = evaluate_model(model, X_train, y_train, X_test, y_test)

    print("\n5. Saving model...")
    save_model(model, args.output)

    print("\n6. Testing model loading...")
    loaded_model = load_model(args.output)

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
