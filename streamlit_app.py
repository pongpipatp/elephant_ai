# ------------------------------------------------------------
# 🐘 AI Elephant Identifier (Streamlit Version)
# ใช้จำแนกช้างรายตัวจากภาพนิ่ง / วิดีโอ / กล้อง (ใน Browser)
# ------------------------------------------------------------

import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
from datetime import datetime
from tensorflow.keras.layers import TFSMLayer
import os
import tempfile

# ------------------ [1] โหลดโมเดล ------------------
st.set_page_config(page_title="🐘 AI Elephant Identifier", layout="centered")

st.title("🐘 AI Elephant Identifier")
st.caption("จำแนกช้างรายตัวด้วยโมเดลจาก Teachable Machine")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model.savedmodel")
LABEL_PATH = os.path.join(os.path.dirname(__file__), "labels.txt")

if not os.path.exists(MODEL_DIR) or not os.path.exists(LABEL_PATH):
    st.error("❌ ไม่พบโมเดลหรือ labels.txt กรุณาตรวจสอบไฟล์ในโฟลเดอร์")
    st.stop()

tm_layer = TFSMLayer(MODEL_DIR, call_endpoint="serving_default")
class_names = [line.strip() for line in open(LABEL_PATH)]
CONF_THRESHOLD = 0.6

elephant_names = {
    "Elephant_1": "พลายขาวมณี",
    "Elephant_2": "พังบุญมี",
    "Elephant_3": "พลายไกรทอง",
    "Elephant_4": "พังศรีนวล",
    "Elephant_5": "พลายดำรง",
    "Elephant_6": "พลายแก้ว",
    "Elephant_7": "พังแสงเดือน",
    "Elephant_8": "พลายมิ่งเมือง",
    "Elephant_9": "พังบัวเงิน",
    "Elephant_10": "พลายสุวรรณ"
}

# ------------------ [2] ฟังก์ชันทำนาย ------------------
def predict_elephant_pil(pil_image):
    """ทำนายภาพ PIL และคืนชื่อช้าง + ความมั่นใจ"""
    image = pil_image.convert("RGB")
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    input_array = np.asarray(image).astype(np.float32)
    input_array = (input_array / 127.5) - 1
    input_array = np.expand_dims(input_array, axis=0)

    output_dict = tm_layer(input_array)
    prediction = list(output_dict.values())[0].numpy()
    index = np.argmax(prediction)
    confidence = prediction[0][index]
    class_name = class_names[index]
    elephant_name = elephant_names.get(class_name, class_name)
    return elephant_name, confidence


# ------------------ [3] อินเตอร์เฟซหลัก ------------------
st.subheader("เลือกประเภท Input")

input_type = st.radio(
    "ประเภทการทดสอบ",
    ["อัปโหลดภาพ", "อัปโหลดวิดีโอ", "ใช้กล้องเว็บแคม"],
    horizontal=True
)

# --- ภาพนิ่ง ---
if input_type == "อัปโหลดภาพ":
    uploaded_file = st.file_uploader("📷 เลือกภาพของช้าง", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="ภาพที่อัปโหลด", use_container_width=True)

        if st.button("🔍 ทำนายภาพนี้"):
            with st.spinner("กำลังประมวลผล..."):
                name, conf = predict_elephant_pil(image)
            if conf >= CONF_THRESHOLD:
                st.success(f"✅ พบช้าง: **{name}** (ความมั่นใจ {conf:.2f})")
            else:
                st.warning("❎ ไม่มั่นใจพอ / Unknown")

# --- วิดีโอ ---
elif input_type == "อัปโหลดวิดีโอ":
    uploaded_video = st.file_uploader("🎞️ เลือกไฟล์วิดีโอ", type=["mp4", "mov", "avi"])
    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        st.video(uploaded_video)

        if st.button("🔍 ประมวลผลวิดีโอ"):
            cap = cv2.VideoCapture(tfile.name)
            frame_count = 0
            results = []
            with st.spinner("กำลังวิเคราะห์วิดีโอ..."):
                while True:
                    ret, frame = cap.read()
                    if not ret or frame_count > 20:  # จำกัด 20 เฟรมเพื่อความเร็ว
                        break
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(frame_rgb)
                    name, conf = predict_elephant_pil(image)
                    results.append((name, conf))
                    frame_count += 1
            cap.release()

            # สรุปผล
            if results:
                best = max(results, key=lambda x: x[1])
                if best[1] >= CONF_THRESHOLD:
                    st.success(f"✅ พบช้าง: **{best[0]}** (ความมั่นใจ {best[1]:.2f})")
                else:
                    st.warning("❎ ไม่มั่นใจพอ / Unknown")

# --- กล้องเว็บแคม ---
elif input_type == "ใช้กล้องเว็บแคม":
    st.info("📸 กด Capture ด้านล่างเพื่อถ่ายภาพจากกล้อง")
    picture = st.camera_input("ถ่ายภาพช้าง")

    if picture:
        image = Image.open(picture)
        st.image(image, caption="ภาพจากกล้อง", use_container_width=True)

        if st.button("🔍 ทำนายจากกล้อง"):
            with st.spinner("กำลังประมวลผล..."):
                name, conf = predict_elephant_pil(image)
            if conf >= CONF_THRESHOLD:
                st.success(f"✅ พบช้าง: **{name}** (ความมั่นใจ {conf:.2f})")
            else:
                st.warning("❎ ไม่มั่นใจพอ / Unknown")

st.markdown("---")
st.caption("พัฒนาโดย 🐘 AI Elephant Identifier | รองรับ Keras 3 / Streamlit")

