
import joblib


def detect_red_flags(job_text):

    red_flags = {
        "Registration Fee Requested": [
            "registration fee",
            "pay registration",
            "processing fee",
            "joining fee"
        ],

        "Payment Required for Job": [
            "pay to confirm",
            "security deposit",
            "training fee",
            "payment required"
        ],

        "Unrealistic Salary Promises": [
            "earn 50000 per week",
            "earn money easily",
            "guaranteed income",
            "no work required"
        ],

        "Urgency-Based Recruitment": [
            "limited seats",
            "apply immediately",
            "urgent hiring",
            "hurry up"
        ],

        "Suspicious Information Requests": [
            "send your otp",
            "bank account details",
            "share your password",
            "personal banking details"
        ]
    }

    detected_flags = []

    text = job_text.lower()

    for category, phrases in red_flags.items():

        for phrase in phrases:

            if phrase in text:
                detected_flags.append(category)
                break

    return detected_flags

# Load trained models
lr_model = joblib.load("model/logistic_regression.pkl")
rf_model = joblib.load("model/random_forest.pkl")

print("=" * 50)
print(" AI FAKE JOB & INTERNSHIP DETECTOR")
print("=" * 50)

# Take input from user
title = input("\nEnter Job/Internship Title: ")
company = input("Enter Company Name: ")
description = input("Enter Job Description: ")

# Combine input text
job_text = title + " " + company + " " + description

# Predict using Logistic Regression
lr_prediction = lr_model.predict([job_text])[0]
lr_probability = lr_model.predict_proba([job_text])[0][1]

# Predict using Random Forest
rf_prediction = rf_model.predict([job_text])[0]
rf_probability = rf_model.predict_proba([job_text])[0][1]

# Display Logistic Regression result
print("\n========== LOGISTIC REGRESSION ==========")

if lr_prediction == 1:
    print("Prediction: LIKELY FAKE")
else:
    print("Prediction: LIKELY GENUINE")

print("Fake-class probability:", round(lr_probability * 100, 2), "%")

# Display Random Forest result
print("\n========== RANDOM FOREST ==========")

if rf_prediction == 1:
    print("Prediction: LIKELY FAKE")
else:
    print("Prediction: LIKELY GENUINE")

print("Fake-class probability:", round(rf_probability * 100, 2), "%")

print("\nAnalysis completed!")


print("\n========== FRAUD RED FLAG ANALYSIS ==========")

flags = detect_red_flags(job_text)

if flags:

    print("\nSuspicious indicators found:")

    for flag in flags:
        print("WARNING:", flag)

else:

    print("\nNo known suspicious phrases detected.")