import torch
import cv2
import numpy as np
import io
import base64
from PIL import Image
from flask import Flask, request, render_template, send_file
from fpdf import FPDF
import pandas as pd

# Initialize Flask App
app = Flask(__name__)

# --- Global Model and Config ---
MODEL_NAME = 'yolov5s'
MODEL = None

# A temporary variable to hold the last generated PDF and image buffer.
# NOTE: In a production app, this should be stored per session or in a database!
LAST_PDF_BUFFER = None 
LAST_IMAGE_BUFFER = None 

try:
    # Load YOLOv5 model once when the application starts
    print(f"Loading YOLOv5 model: {MODEL_NAME}...")
    # Add .to('cpu') if you don't have a CUDA GPU or are running out of memory.
    MODEL = torch.hub.load('ultralytics/yolov5', MODEL_NAME, pretrained=True) 
    print("YOLOv5 model loaded successfully.")
except Exception as e:
    print(f"FATAL: Error loading YOLOv5 model. Check dependencies (torch, git clone): {e}")

# ----------------------------------------------------------------------
# Helper Function for PDF Generation (Uses In-Memory Image)
# ----------------------------------------------------------------------
def generate_pdf_report(detections_df, image_buffer):
    """
    Generates a PDF report summarizing the detections and embeds the annotated image 
    from the provided in-memory buffer.
    """
    import tempfile

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Object Detection Report", 0, 1, "C")
    
    # Add Image
    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 10, "Annotated Image:", 0, 1, "L")
    
    # ✅ Save image_buffer as a temporary JPG file
    image_buffer.seek(0)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        tmp_file.write(image_buffer.read())
        tmp_path = tmp_file.name

    pdf.image(tmp_path, x=10, y=30, w=100)
    pdf.ln(80)  # Move cursor down past the image area

    # Add Detections Table
    pdf.set_font("Arial", "B", 12)
    pdf.cell(30, 10, "Object Name", 1, 0, "C")
    pdf.cell(30, 10, "Confidence", 1, 0, "C")
    pdf.cell(30, 10, "X_Min", 1, 0, "C")
    pdf.cell(30, 10, "Y_Min", 1, 1, "C")

    pdf.set_font("Arial", "", 10)
    for _, row in detections_df.iterrows():
        pdf.cell(30, 8, str(row['name']), 1, 0, "L")
        pdf.cell(30, 8, f"{row['confidence'] * 100:.2f}%", 1, 0, "R")
        pdf.cell(30, 8, f"{row['xmin']:.0f}", 1, 0, "R")
        pdf.cell(30, 8, f"{row['ymin']:.0f}", 1, 1, "R")

    # Output PDF to an in-memory buffer
    pdf_output = pdf.output(dest='S').encode('latin-1')
    return io.BytesIO(pdf_output)


# ----------------------------------------------------------------------
# Flask Routes
# ----------------------------------------------------------------------

@app.route('/', methods=['GET'])
def index():
    """Serves the main upload form page."""
    return render_template('index.html', image_data=None)

@app.route('/detect', methods=['POST'])
def detect():
    """Handles image upload, detection, and PDF generation."""
    global LAST_PDF_BUFFER, LAST_IMAGE_BUFFER
    
    if MODEL is None:
        return {"error": "Model not loaded. Check server startup logs."}, 500

    uploaded_file = request.files.get('file')
    if not uploaded_file or uploaded_file.filename == '':
        return {"error": "No file selected."}, 400

    # 1. Process Uploaded Image (PIL)
    img_bytes = uploaded_file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    # 2. Run Inference
    results = MODEL(img, size=640)
    detections_df = results.pandas().xyxy[0] 
    
    # 3. Generate Annotated Image (OpenCV/NumPy)
    results.render() 
    annotated_img_np = results.ims[0]
    # Convert BGR (YOLO output/OpenCV default) to RGB 
    annotated_img_rgb = cv2.cvtColor(annotated_img_np, cv2.COLOR_BGR2RGB) 
    
    # Encode the image directly to JPEG bytes (in memory)
    is_success, buffer = cv2.imencode(".jpg", annotated_img_rgb)
    
    # Store the image buffer for use in the PDF function
    image_buffer_for_pdf = io.BytesIO(buffer.tobytes())
    LAST_IMAGE_BUFFER = image_buffer_for_pdf # Save the buffer globally 
    
    # Encode for direct HTML embed (Base64)
    img_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')

    # 4. Generate PDF Report
    pdf_df = detections_df[['name', 'confidence', 'xmin', 'ymin']]
    LAST_PDF_BUFFER = generate_pdf_report(pdf_df, image_buffer_for_pdf)
    
    # 5. Return JSON response
    return {
        'image_data': img_base64,
        'detections': detections_df.to_dict('records'),
        'pdf_url': '/download_report'
    }

@app.route('/download_report', methods=['GET'])
def download_report():
    """Serves the most recently generated PDF report."""
    global LAST_PDF_BUFFER
    
    if LAST_PDF_BUFFER is None:
        return "No report available. Please run detection first.", 404

    # Rewind the buffer to the start before sending
    LAST_PDF_BUFFER.seek(0)
    return send_file(
        LAST_PDF_BUFFER, 
        mimetype='application/pdf',
        as_attachment=True,
        download_name='object_detection_report.pdf'
    )

if __name__ == '__main__':
    print("Starting Flask web service...")
    app.run(debug=True)