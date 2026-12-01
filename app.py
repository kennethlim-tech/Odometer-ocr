import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"

import re
import cv2
import logging
import numpy as np
import gradio as gr
from paddleocr import PaddleOCR

logging.getLogger("ppocr").setLevel(logging.ERROR)

ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    lang='en',
    enable_mkldnn=False
)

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

def predict_odometer(image_rgb):
    if image_rgb is None:
        return "Silakan unggah atau paste gambar terlebih dahulu.", "", None

    # Gradio mengirim gambar dalam format RGB, konversi ke BGR untuk OpenCV
    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    processed_bgr = preprocess_odometer(img_bgr)
    results = ocr.predict(processed_bgr)

    raw_list = []
    for res in results:
        for text, score in zip(res.get('rec_texts', []), res.get('rec_scores', [])):
            raw_list.append(f"{text} ({score:.2f})")

    final_number = extract_target_odometer(results)
    processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    
    return final_number, ", ".join(raw_list), processed_rgb

# Membangun antarmuka Web
with gr.Blocks(title="Odometer OCR Reader") as demo:
    gr.Markdown("## Pembaca Angka Odometer Otomatis")
    gr.Markdown("Unggah foto odometer, tarik gambar ke kotak di bawah, atau tekan **Ctrl+V (Paste)** langsung dari clipboard.")

    with gr.Row():
        with gr.Column():
            # sources=["upload", "clipboard", "webcam"] mengaktifkan fitur paste langsung
            input_img = gr.Image(
                label="Input Foto Odometer (Upload / Paste Ctrl+V)",
                sources=["upload", "clipboard", "webcam"],
                type="numpy"
            )
            submit_btn = gr.Button("Baca Odometer", variant="primary")

        with gr.Column():
            output_angka = gr.Textbox(label="Hasil Angka Odometer", interactive=False)
            output_raw = gr.Textbox(label="Deteksi Mentah & Skor Kepercayaan", interactive=False)
            output_img = gr.Image(label="Hasil Preprocessing Kontras")

    submit_btn.click(
        fn=predict_odometer,
        inputs=input_img,
        outputs=[output_angka, output_raw, output_img]
    )

if __name__ == "__main__":
    demo.launch()