import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score


def train_models(X_train, X_test, y_train, y_test, scaler):
    """
    Train multiple machine learning models and save the best one.
    """

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    best_model = None
    best_accuracy = 0
    best_model_name = ""

    print("=" * 50)
    print("Training Models...")
    print("=" * 50)

    for name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        print(f"{name}: {accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name

    print("\nBest Model:", best_model_name)
    print("Best Accuracy:", round(best_accuracy * 100, 2), "%")

    # Save model
    joblib.dump(best_model, "model/model.pkl")

    # Save scaler
    joblib.dump(scaler, "model/scaler.pkl")

    print("\nModel saved successfully!")