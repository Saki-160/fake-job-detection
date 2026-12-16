import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

print("Tesseract version:", pytesseract.get_tesseract_version())

image = Image.open("test.jpg")
text = pytesseract.image_to_string(image)

print("Extracted text:")
print(text)