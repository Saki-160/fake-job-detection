# 🛡️ JobShield AI – Fake Job & Internship Detector

An AI/ML-based web application that detects potentially fraudulent job and internship opportunities using Machine Learning techniques. The system analyzes job details and predicts whether an opportunity is **Likely Genuine** or **Likely Fake**.

## 📌 Project Overview

Online job portals and social media platforms are increasingly used to advertise fake job and internship opportunities. These fraudulent postings can mislead students and job seekers.

**JobShield AI** aims to help users identify suspicious job postings by analyzing job-related information using trained Machine Learning models.

The application also supports document scanning, allowing users to upload job-related files for automated analysis.

## 🎯 Objectives

- Detect fake job and internship postings using Machine Learning.
- Help students and job seekers identify potentially fraudulent opportunities.
- Analyze job descriptions and company-related information.
- Provide a simple and user-friendly interface.
- Support document uploads for job posting analysis.

## 🚀 Features

- **Fake Job Detection:** Predicts whether a job posting is likely fake or genuine.
- **Machine Learning Models:** Uses Logistic Regression and Random Forest.
- **Job Description Analysis:** Analyzes job titles, company names, and descriptions.
- **Document Scanning:** Supports uploading PDF, DOCX, and TXT files.
- **OCR Support:** Extracts text from scanned documents using Tesseract OCR.
- **Simple Results:** Displays either Likely Fake or Likely Genuine.
- **Flask API:** Provides backend endpoints for predictions and file scanning.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Flask | Web API development |
| Pandas | Data preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Logistic Regression | Classification model |
| Random Forest | Classification model |
| HTML, CSS, JavaScript | Frontend |
| Tesseract OCR | Text extraction from images |
| PyMuPDF (fitz) | PDF text extraction |
| python-docx | DOCX file processing |

## 📂 Dataset

The project uses a fake job posting dataset containing **17,880 records and 18 features**.

The dataset includes information such as:

- Job Title
- Company Profile
- Job Description
- Requirements
- Benefits
- Employment Type
- Required Experience
- Required Education
- Industry
- Function
- Fraudulent (Target Variable)

The `fraudulent` column is used as the target variable for classification.

## 🤖 Machine Learning Models

Two classification algorithms were implemented and evaluated:

1. Logistic Regression
2. Random Forest Classifier

### Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 96.98% | 98.13% |
| Fake Job Precision | 0.63 | 0.95 |
| Fake Job Recall | 0.90 | 0.65 |
| Fake Job F1-Score | 0.74 | 0.77 |

**Dataset Splitting:**
- Training Data: 80% (14,304 records)
- Testing Data: 20% (3,576 records)

Random Forest achieved higher overall accuracy, while Logistic Regression achieved higher recall for fake job detection.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Saki-160/fake-job-detection.git
```

### 2. Navigate to Project Folder

```bash
cd fake-job-detector
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Tesseract OCR

Install Tesseract OCR on your system.

For Windows, configure its installation path in your Python code:

```python
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

### 6. Run the Application

```bash
python app.py
```

The application will run locally at:

```text
http://127.0.0.1:5000
```

## 🔌 API Endpoints

### 1. Job Prediction

**Endpoint:**
```http
POST /predict
```

**Request Body:**

```json
{
    "title": "Software Developer Intern",
    "company": "ABC Technologies",
    "description": "Looking for a software development intern..."
}
```

This endpoint analyzes the provided job details and returns the prediction.

### 2. Document Scanning

**Endpoint:**
```http
POST /scan-file
```

**Request Type:** Multipart Form Data

**Parameter:** `file`

Supported file formats:
- PDF
- DOCX
- TXT

Maximum upload size: 10 MB.

The system extracts the document text and analyzes the job information.

## 📊 Project Workflow

1. Collect the fake job posting dataset.
2. Perform data cleaning and preprocessing.
3. Convert textual information into numerical features.
4. Split the dataset into training and testing sets.
5. Train Logistic Regression and Random Forest models.
6. Evaluate model performance.
7. Develop Flask APIs.
8. Integrate job prediction and document scanning.
9. Display prediction results through the application interface.

## 🔮 Future Enhancements

- Integrate real-time job portal verification.
- Improve fake job detection using advanced NLP and Deep Learning.
- Add company authenticity verification.
- Implement user authentication and prediction history.
- Deploy the application on a cloud platform.
- Support additional document formats.

## ⚠️ Disclaimer

JobShield AI is an educational Machine Learning project. Its predictions are based on patterns learned from the training dataset and should not be considered definitive proof that a job posting is genuine or fraudulent.

Users should independently verify companies and job opportunities before sharing personal information or making payments.

