# Author: Ahmed S. Farahat
import sys
print("Test script started")
try:
    from docx import Document
    print("Imported Document")
    doc = Document()
    doc.add_paragraph("Test")
    print("Added paragraph")
    doc.save("test.docx")
    print("Saved test.docx")
except Exception as e:
    print(f"Error: {e}")
