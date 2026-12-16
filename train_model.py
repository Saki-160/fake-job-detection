
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load cleaned dataset
df = pd.read_csv("dataset/cleaned_fake_jobs.csv")

X = df["combined_text"].fillna("")
y = df["fraudulent"]

# 2. Split dataset BEFORE TF-IDF
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 3. Create two ML pipelines
models = {
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=5000,
            ngram_range=(1, 2)
        )),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000
        ))
    ]),

    "Random Forest": Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=5000,
            ngram_range=(1, 2)
        )),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])
}

# 4. Train and evaluate both models
results = {}

for name, model in models.items():

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nAccuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Genuine", "Fake"],
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ))

    # Save individual models
    filename = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, "model/" + filename)

    # Store fake-class metrics
    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    results[name] = {
        "accuracy": accuracy,
        "fake_precision": report["1"]["precision"],
        "fake_recall": report["1"]["recall"],
        "fake_f1": report["1"]["f1-score"]
    }

# 5. Compare models
print("\n\nFINAL MODEL COMPARISON")
print("=" * 65)

for name, metrics in results.items():
    print("\n", name)
    for metric, value in metrics.items():
        print(metric, ":", round(value * 100, 2), "%")

# Select model with highest fake-class F1
best_model_name = max(
    results,
    key=lambda name: results[name]["fake_f1"]
)

best_model = models[best_model_name]

joblib.dump(best_model, "model/best_model.pkl")

print("\nBest model:", best_model_name)
print("Best model saved successfully!")