import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"

import re
import cv2
import logging
import numpy as np
import streamlit as st
from PIL import Image
from paddleocr import PaddleOCR
from streamlit_paste_button import paste_image_button

logging.getLogger("ppocr").setLevel(logging.ERROR)

st.set_page_config(page_title="Odometer OCR Reader", layout="centered")

@st.cache_resource
def load_ocr_model():
    return PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang='en',
        enable_mkldnn=False
    )

ocr = load_ocr_model()

def preprocess_odometer(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    kernel = np.ones((2, 2), np.uint8)
    if np.mean(enhanced) < 127:
        enhanced = cv2.dilate(enhanced, kernel, iterations=1)
    else:
        enhanced = cv2.erode(enhanced, kernel, iterations=1)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

def clean_token_to_digits(token):
    replacements = {
        'O': '0', 'o': '0', 'D': '0', 'Q': '0',
        'I': '1', 'l': '1', '|': '1',
        'Z': '2', 'z': '2',
        'S': '5', 's': '5',
        'B': '8'
    }
    cleaned = token
    for char, digit in replacements.items():
        cleaned = cleaned.replace(char, digit)
    return re.sub(r'[^0-9]', '', cleaned)

def extract_target_odometer(results):
    detections = []
    odo_label_box = None

    for res in results:
        texts = res.get('rec_texts', [])
        scores = res.get('rec_scores', [])
        polys = res.get('rec_polys', [])

        for text, score, poly in zip(texts, scores, polys):
            raw_upper = text.strip().upper()
            pts = np.array(poly)
            cx = np.mean(pts[:, 0])
            cy = np.mean(pts[:, 1])
            height = np.max(pts[:, 1]) - np.min(pts[:, 1])

            if re.fullmatch(r'([O0D]{2,3}|KM|MPH|MI)', raw_upper):
                if re.fullmatch(r'[O0D]{2,3}', raw_upper):
                    odo_label_box = (cx, cy, height)
                continue

            stripped_prefix = re.sub(r'^[O0D]{2,3}[\s:\-\.]*', '', raw_upper)
            stripped_suffix = re.sub(r'[\s:\-\.]*(KM|MPH|MI)$', '', stripped_prefix)
            tokens = stripped_suffix.split()
            target_token = tokens[-1] if tokens else ""

            digits = clean_token_to_digits(target_token)
            if digits:
                detections.append({
                    'digits': digits,
                    'raw': text,
                    'score': float(score),
                    'cx': cx,
                    'cy': cy
                })

    valid_length_candidates = [d for d in detections if 5 <= len(d['digits']) <= 7]
    if valid_length_candidates:
        best = max(valid_length_candidates, key=lambda d: d['score'])
        return best['digits']

    if odo_label_box and detections:
        odo_cx, odo_cy, _ = odo_label_box
        best = min(detections, key=lambda d: np.hypot(d['cx'] - odo_cx, d['cy'] - odo_cy))
        return best['digits']

    return detections[0]['digits'] if detections else "Tidak terbaca"

# Antarmuka Web Streamlit
st.title("Pembaca Angka Odometer Otomatis")
st.write("Pilih salah satu metode input di bawah ini: **Paste dari Clipboard** atau **Upload File**.")

col1, col2 = st.columns(2)
with col1:
    paste_result = paste_image_button(
        label="📋 Paste Gambar (Clipboard)",
        background_color="#FF4B4B",
        hover_background_color="#FF2B2B",
    )
with col2:
    uploaded_file = st.file_uploader("📁 Unggah Foto Odometer", type=["jpg", "jpeg", "png"])

image_pil = None
if paste_result.image_data is not None:
    image_pil = paste_result.image_data
elif uploaded_file is not None:
    image_pil = Image.open(uploaded_file)

if image_pil is not None:
    img_rgb = np.array(image_pil.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    with st.spinner("Membaca angka odometer..."):
        processed_bgr = preprocess_odometer(img_bgr)
        results = ocr.predict(processed_bgr)
        final_number = extract_target_odometer(results)

    st.success(f"### Hasil Odometer: **{final_number}**")
    
    c1, c2 = st.columns(2)
    with c1:
        st.image(img_rgb, caption="Gambar Asli", use_container_width=True)
    with c2:
        st.image(cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB), caption="Hasil Preprocessing", use_container_width=True)
