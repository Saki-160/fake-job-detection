import pandas as pd

# Load dataset
df = pd.read_csv("dataset/fake_job_postings.csv")

print("Original dataset:", df.shape)

# Columns containing useful text
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

# Replace missing values with empty strings
for column in text_columns:
    df[column] = df[column].fillna("")

# Combine all text columns
df["combined_text"] = (
    df["title"] + " " +
    df["company_profile"] + " " +
    df["description"] + " " +
    df["requirements"] + " " +
    df["benefits"]
)

# Display example
print("\nExample combined text:")
print(df["combined_text"].iloc[0])

# Check missing values
print("\nMissing values in combined text:")
print(df["combined_text"].isnull().sum())

# Save cleaned dataset
df.to_csv(
    "dataset/cleaned_fake_jobs.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")