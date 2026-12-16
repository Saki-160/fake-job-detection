
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_fake_jobs.csv")

# Get combined text
texts = df["combined_text"]

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

# Convert text into numerical features
X = tfidf.fit_transform(texts)

print("TF-IDF conversion successful!")

print("\nOriginal text shape:")
print(len(texts))

print("\nTF-IDF matrix shape:")
print(X.shape)

print("\nTotal vocabulary words:")
print(len(tfidf.get_feature_names_out()))

# Display some words
print("\nSample vocabulary:")
print(tfidf.get_feature_names_out()[:20])