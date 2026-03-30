import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Load dataset
df = pd.read_csv("telecom_cc.csv")

# Make sure columns are correct
df.columns = ["text", "category", "priority"]

# Remove empty rows
df = df.dropna(subset=["text", "category", "priority"])

# Clean text
df["text"] = df["text"].apply(clean_text)

# Split data for category prediction
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["category"],
    test_size=0.2,
    random_state=42
)

# Pipeline: TF-IDF + SGD Classifier
model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ("clf", SGDClassifier(loss="modified_huber", random_state=42))
])

# Train model
model.fit(X_train, y_train)

# Test accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Category Accuracy: {accuracy:.2f}")

# Save model
joblib.dump(model, "model.joblib")
print("Model saved as model.joblib")