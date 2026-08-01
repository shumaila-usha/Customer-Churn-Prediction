from src.data_preprocessing import load_data, preprocess_data
from src.model_training import train_models


def main():
    """
    Main function to run the Customer Churn Prediction pipeline.
    """

    print("=" * 60)
    print("      CUSTOMER CHURN PREDICTION PROJECT")
    print("=" * 60)

    # Dataset path
    file_path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

    # Load dataset
    print("\nLoading dataset...")
    df = load_data(file_path)
    print("Dataset loaded successfully!")

    # Preprocess data
    print("\nPreprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    print("Data preprocessing completed!")

    # Train models
    train_models(X_train, X_test, y_train, y_test, scaler)

    print("\nProject completed successfully!")


if __name__ == "__main__":
    main()