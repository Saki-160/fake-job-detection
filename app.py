import logging
from io import BytesIO
from pathlib import Path

import joblib
import pytesseract
import fitz  # PyMuPDF

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image
from pypdf import PdfReader
from docx import Document


# --------------------------------------------------
# Flask Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "app" / "templates"),
    static_folder=str(BASE_DIR / "app" / "static")
)

CORS(app)

# Maximum upload size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

logging.basicConfig(level=logging.INFO)

# Tesseract OCR path for Windows
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# --------------------------------------------------
# Load Trained Machine Learning Models
# --------------------------------------------------

lr_model = joblib.load(
    BASE_DIR / "model" / "logistic_regression.pkl"
)

rf_model = joblib.load(
    BASE_DIR / "model" / "random_forest.pkl"
)


# --------------------------------------------------
# Fraud Red Flag Detection
# --------------------------------------------------

RED_FLAGS = {
    "Registration Fee Requested": [
        "registration fee", "pay registration", "processing fee",
        "joining fee", "pay a registration fee", "registration charges"
    ],
    "Payment Required for Job": [
        "pay to confirm", "security deposit", "training fee",
        "pay to get the job", "payment to secure the job",
        "refundable deposit", "pay for the interview"
    ],
    "Unrealistic Salary Promises": [
        "earn 50000 per week", "earn money easily", "guaranteed income",
        "earn thousands daily", "no experience high salary",
        "make money instantly"
    ],
    "Urgency-Based Recruitment": [
        "limited seats", "apply immediately", "urgent hiring", "hurry up",
        "offer expires today", "apply within 24 hours",
        "immediate joining only"
    ],
    "Suspicious Information Requests": [
        "send your otp", "bank account details", "share your password",
        "send your aadhaar otp", "share your one time password",
        "send your debit card details"
    ],
    "Vague Employer Identity": [
        "found your profile on job-seeker",
        "our manager will be contacting you",
        "ignore this email", "dear candidate",
        "selected based on your profile", "no company name provided"
    ],
    "Suspicious Package Handling": [
        "forward packages", "reship packages",
        "receive packages on behalf", "receive and forward packages",
        "package reshipping", "reshipping packages",
        "manage mail carries", "shipping information"
    ],
    "Vague Job Conditions": [
        "at any set time", "work from home at any time",
        "good wage rates", "flexible work at any time",
        "no interview required", "work whenever you want"
    ],
    "Off-Platform or Unusual Contact": [
        "contact me on telegram", "message me on whatsapp",
        "interview through telegram", "pay using gift cards",
        "send payment in cryptocurrency"
    ]
}

FLAG_EXPLANATIONS = {
    "Registration Fee Requested":
        "The posting mentions a registration or processing fee.",
    "Payment Required for Job":
        "The posting mentions payment or a deposit to obtain a job.",
    "Unrealistic Salary Promises":
        "The posting contains potentially unrealistic earning promises.",
    "Urgency-Based Recruitment":
        "The posting uses urgency-based recruitment language.",
    "Suspicious Information Requests":
        "The posting mentions requests for sensitive personal information.",
    "Vague Employer Identity":
        "The wording may not clearly identify the employer or explain the recruitment process.",
    "Suspicious Package Handling":
        "The posting mentions receiving, forwarding, or reshipping packages. Verify the employer and duties carefully.",
    "Vague Job Conditions":
        "The posting uses vague claims about pay, flexibility, or hiring conditions.",
    "Off-Platform or Unusual Contact":
        "The posting may direct applicants to unusual contact channels or payment methods. Verify independently."
}


def detect_red_flags(job_text):
    """Find predefined suspicious phrases in a job posting."""
    text = job_text.lower()
    detected_flags = []

    for category, phrases in RED_FLAGS.items():
        matches = [phrase for phrase in phrases if phrase in text]

        if matches:
            detected_flags.append({
                "category": category,
                "matched_phrases": matches,
                "explanation": FLAG_EXPLANATIONS[category]
            })

    return detected_flags


# --------------------------------------------------
# Safety Recommendations
# --------------------------------------------------

def get_recommendations(flags):
    recommendations = [
        "Verify the company and recruiter through official channels.",
        "Never pay fees or deposits to secure a job.",
        "Never share OTPs, passwords, or sensitive banking details."
    ]

    if flags:
        recommendations.append(
            "Review each detected warning sign before proceeding."
        )

        flag_categories = {flag["category"] for flag in flags}

        if "Suspicious Package Handling" in flag_categories:
            recommendations.append(
                "Do not receive, forward, or reship packages for an unverified employer; "
                "this can expose you to fraud or stolen-goods schemes."
            )

        if "Vague Employer Identity" in flag_categories:
            recommendations.append(
                "Look for the employer's official website, verifiable business details, "
                "and a recruiter using an official company email address."
            )

        if "Off-Platform or Unusual Contact" in flag_categories:
            recommendations.append(
                "Do not send money or sensitive information through unverified messaging "
                "accounts or unusual payment methods."
            )
    else:
        recommendations.append(
            "No predefined warning phrases were detected. "
            "This does not guarantee that the job is genuine."
        )

    return recommendations


# --------------------------------------------------
# File Text Extraction
# Supports PNG, JPG, JPEG, PDF, TXT and DOCX
# --------------------------------------------------

ALLOWED_EXTENSIONS = {
    "png", "jpg", "jpeg", "pdf", "txt", "docx"
}


def extract_text_from_file(uploaded_file):
    filename = uploaded_file.filename or ""

    if "." not in filename:
        raise ValueError(
            "The uploaded file has no valid file extension."
        )

    extension = filename.rsplit(".", 1)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Unsupported file. Upload PNG, JPG, PDF, TXT or DOCX."
        )

    file_bytes = uploaded_file.read()

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    stream = BytesIO(file_bytes)

    try:
        # Images: PNG, JPG, JPEG
        if extension in {"png", "jpg", "jpeg"}:
            with Image.open(stream) as image:
                image.verify()

            stream.seek(0)

            with Image.open(stream) as image:
                text = pytesseract.image_to_string(
                    image.convert("RGB"),
                    lang="eng"
                )

        # PDF: selectable text or scanned pages
        elif extension == "pdf":
            pdf = PdfReader(BytesIO(file_bytes))

            if len(pdf.pages) == 0:
                raise ValueError("The PDF contains no pages.")

            text = "\n".join(
                page.extract_text() or ""
                for page in pdf.pages[:20]
            )

            # If no selectable text exists, use OCR.
            if not text.strip():
                extracted_pages = []

                with fitz.open(
                    stream=BytesIO(file_bytes),
                    filetype="pdf"
                ) as document:
                    for page in document[:20]:
                        pix = page.get_pixmap(
                            matrix=fitz.Matrix(2, 2),
                            alpha=False
                        )

                        image_bytes = pix.tobytes("png")

                        with Image.open(BytesIO(image_bytes)) as image:
                            page_text = pytesseract.image_to_string(
                                image.convert("RGB"),
                                lang="eng"
                            )

                        extracted_pages.append(page_text)

                text = "\n".join(extracted_pages)

        # TXT
        elif extension == "txt":
            text = file_bytes.decode(
                "utf-8-sig",
                errors="replace"
            )

        # DOCX
        elif extension == "docx":
            document = Document(stream)
            parts = [paragraph.text for paragraph in document.paragraphs]

            # Also read text inside tables.
            for table in document.tables:
                for row in table.rows:
                    parts.append(
                        " | ".join(cell.text for cell in row.cells)
                    )

            text = "\n".join(parts)

        else:
            raise ValueError("Unsupported file format.")

    except ValueError:
        raise

    except Exception as error:
        app.logger.exception("Text extraction failed")
        raise ValueError(
            "Could not read this file. Check its format, "
            "file integrity and required software."
        ) from error

    if not text.strip():
        raise ValueError(
            "No text could be extracted. Try a clearer image "
            "or a file containing readable job details."
        )

    return text.strip()


# --------------------------------------------------
# Shared Job Analysis
# --------------------------------------------------

def analyze_job(job_text):
    """Analyze job text using both trained ML models."""

    # Normalize whitespace so extracted line breaks do not create
    # avoidable differences in the text passed to the models.
    job_text = " ".join(job_text.split())

    lr_prediction = int(lr_model.predict([job_text])[0])
    rf_prediction = int(rf_model.predict([job_text])[0])

    # These are model scores for the fraudulent class,
    # not verified real-world fraud probabilities.
    lr_score = float(lr_model.predict_proba([job_text])[0][1])
    rf_score = float(rf_model.predict_proba([job_text])[0][1])

    flags = detect_red_flags(job_text)
    fake_votes = lr_prediction + rf_prediction

    # Updated risk logic:
    # - Both models predict fake -> High
    # - Models disagree -> Medium
    # - Both predict genuine -> Low or Medium depending on flags
    # Red flags alone do not automatically make the result High.
    if fake_votes == 2:
        risk_level = "High"
    elif fake_votes == 1:
        risk_level = "Medium"
    elif len(flags) >= 2:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    if fake_votes == 2:
        explanation = (
            "Both models classified the posting as likely fake."
        )
    elif fake_votes == 1:
        explanation = (
            "The models disagree. Review the warning signs carefully."
        )
    else:
        explanation = (
            "Both models classified the posting as likely genuine. "
            "This does not guarantee that it is legitimate."
        )

    return {
        "logistic_regression": {
            "prediction": (
                "Likely Fake" if lr_prediction == 1 else "Likely Genuine"
            ),
            "fake_score": round(lr_score * 100, 2)
        },
        "random_forest": {
            "prediction": (
                "Likely Fake" if rf_prediction == 1 else "Likely Genuine"
            ),
            "fake_score": round(rf_score * 100, 2)
        },
        "risk_assessment": {
            "level": risk_level
        },
        "model_agreement": (
            "Both models predict likely fake"
            if fake_votes == 2
            else "Both models predict likely genuine"
            if fake_votes == 0
            else "Models disagree"
        ),
        "red_flags": [flag["category"] for flag in flags],
        "flag_details": flags,
        "recommendations": get_recommendations(flags),
        "explanation": explanation,
        "disclaimer": (
            "This is a screening aid, not proof of fraud. "
            "Fake scores are model outputs, not verified probabilities."
        )
    }


# --------------------------------------------------
# Home Page
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# --------------------------------------------------
# Text-Based Prediction API
# POST /predict
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Send valid JSON data."}), 400

    title = data.get("title", "")
    company = data.get("company", "")
    description = data.get("description", "")

    if not all(
        isinstance(value, str)
        for value in [title, company, description]
    ):
        return jsonify({
            "error": "Title, company and description must be text."
        }), 400

    if not any(value.strip() for value in [title, company, description]):
        return jsonify({
            "error": "Enter job details before scanning."
        }), 400

    job_text = f"{title} {company} {description}"
    result = analyze_job(job_text)
    result["message"] = "Analysis completed successfully"

    return jsonify(result), 200


# --------------------------------------------------
# File Upload and Scanning API
# POST /scan-file
# Multipart form field: file
# --------------------------------------------------

@app.route("/scan-file", methods=["POST"])
def scan_file():
    if "file" not in request.files:
        return jsonify({
            "error": "Upload a file using the form field named 'file'."
        }), 400

    uploaded_file = request.files["file"]

    if not uploaded_file.filename:
        return jsonify({"error": "Please select a file."}), 400

    try:
        job_text = extract_text_from_file(uploaded_file)

        # Temporary diagnostic logging: check the Flask terminal
        # to see what text and warning flags the file produced.
        app.logger.info(
            "Scanning uploaded file: %s", uploaded_file.filename
        )
        app.logger.info(
            "Extracted text (first 4000 characters):\n%s",
            job_text[:4000]
        )
        app.logger.info(
            "Detected red flags: %s",
            detect_red_flags(job_text)
        )

        result = analyze_job(job_text)

        result.update({
            "message": "File scanned successfully",
            "filename": uploaded_file.filename,
            "extracted_text": job_text[:12000]
        })

        return jsonify(result), 200

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except Exception:
        app.logger.exception("File scanning failed")
        return jsonify({
            "error": (
                "An unexpected error occurred while scanning "
                "the file. Check the Flask terminal for details."
            )
        }), 500


# --------------------------------------------------
# File Too Large Error
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "File is too large. Maximum upload size is 10 MB."
    }), 413


# --------------------------------------------------
# Run Application
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
