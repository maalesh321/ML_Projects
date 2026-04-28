# # app.py
# import streamlit as st
# import PyPDF2
# from docx import Document
# from io import StringIO
# from src.predict import predict_category
# from src.preprocess import clean_text

# # Helper: Extract text from PDF
# def extract_pdf_text(file):
#     pdf_reader = PyPDF2.PdfReader(file)
#     text = ""
#     for page in pdf_reader.pages:
#         text += page.extract_text() or ""
#     return text

# # Helper: Extract text from DOCX
# def extract_docx_text(file):
#     doc = Document(file)
#     return "\n".join([para.text for para in doc.paragraphs])

# st.set_page_config(page_title=".Resume Classifier", page_icon="📄")
# st.title("📄 AI Resume Classifier")
# st.markdown("Upload your resume (PDF, DOCX, or TXT) to predict your job category!")

# uploaded_file = st.file_uploader("Choose a resume file", type=["pdf", "docx", "txt"])

# if uploaded_file:
#     file_type = uploaded_file.name.split('.')[-1].lower()
#     text = ""
    
#     try:
#         if file_type == "pdf":
#             text = extract_pdf_text(uploaded_file)
#         elif file_type == "docx":
#             text = extract_docx_text(uploaded_file)
#         elif file_type == "txt":
#             text = StringIO(uploaded_file.getvalue().decode("utf-8")).read()
#         else:
#             st.error("Unsupported file type!")
        
#         if text.strip():
#             with st.spinner("Analyzing your resume..."):
#                 category = predict_category(text)
#             st.success(f"🎯 Predicted Job Category: **{category}**")
#             st.text_area("Extracted Text (Preview)", text[:1000] + "...", height=200)
#         else:
#             st.warning("No text found in the uploaded file.")
            
#     except Exception as e:
#         st.error(f"Error processing file: {str(e)}")

# st.markdown("---")
# st.caption("Powered by NLP & Machine Learning • Accuracy: ~90%")


from flask import Flask, render_template, request
import os
from io import StringIO
import PyPDF2
from docx import Document
from src.predict import predict_category

app = Flask(__name__)

# --- Helper functions ---
def extract_pdf_text(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() or ""
    return text

def extract_docx_text(file):
    doc = Document(file)
    return "\n".join([para.text for para in doc.paragraphs])

# --- Routes ---
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    extracted_text = None
    error = None

    if request.method == "POST":
        file = request.files.get("resume")

        if file:
            filename = file.filename.lower()
            try:
                if filename.endswith(".pdf"):
                    extracted_text = extract_pdf_text(file)
                elif filename.endswith(".docx"):
                    extracted_text = extract_docx_text(file)
                elif filename.endswith(".txt"):
                    extracted_text = file.read().decode("utf-8")
                else:
                    error = "Unsupported file type. Please upload PDF, DOCX, or TXT."

                if extracted_text and not error:
                    prediction = predict_category(extracted_text)
                elif not extracted_text:
                    error = "No readable text found in the uploaded file."

            except Exception as e:
                error = f"Error processing file: {str(e)}"
        else:
            error = "Please upload a resume file."

    return render_template("index.html", prediction=prediction, extracted_text=extracted_text, error=error)


if __name__ == "__main__":
    app.run(debug=True)
