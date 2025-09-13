# app_eurosat_tf.py
import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# Wide layout so image + predictions can sit side-by-side
st.set_page_config(page_title="EuroSAT Land-Use ",
                   page_icon="🛰️", layout="wide")
st.title("🛰️ EuroSAT Land-Use Classifier ")

# ---- Paths to artifacts (adjust if your folder name is different) ----
ART = Path("artifacts")                      # e.g., "artifacts_eurosat_tf" if that's your folder
MODEL_PATH = ART / "eurosat_effnetv2.keras"  # saved Keras model from Colab
META_PATH  = ART / "class_index.json"        # {"classes": [...]}
IMG_SIZE = 224

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    classes = json.load(open(META_PATH))["classes"]
    return model, classes

model, CLASSES = load_artifacts()

# ---- Sidebar controls ----
st.sidebar.header("Input")
mode = st.sidebar.radio("Output mode", ["Top-1", "Top-3"], horizontal=True)
st.sidebar.write("Upload an RGB patch (≥224×224) or select a demo image.")

demo_dir = ART / "demo_images"
demo_files = sorted(demo_dir.glob("*.jpg"))
choice = st.sidebar.selectbox("Demo image", ["(none)"] + [p.name for p in demo_files])
uploaded = st.sidebar.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

def preprocess(pil_img):
    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.uint8)  # preprocessing is inside the model graph
    return arr[None, ...]                # shape: (1, H, W, 3)

# ---- Main UI ----
img = None
if uploaded:
    img = Image.open(uploaded)
elif choice != "(none)":
    img = Image.open(demo_dir / choice)

if img is None:
    st.info("Select a demo image from the sidebar or upload one to see predictions.")
else:
    col_img, col_pred = st.columns([3, 2])  # left: image, right: predictions

    with col_img:
        st.image(img, caption="Input", use_container_width=True)

    with col_pred:
        st.subheader("Prediction")
        x = preprocess(img)
        probs = model.predict(x, verbose=0)[0]  # softmax vector shape (10,)

        if mode == "Top-1":
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            st.markdown(f"### **{CLASSES[idx]}**")
            st.write(f"Confidence: **{conf:.3f}**")
            st.progress(conf)
        else:
            # Top-3 display
            top3 = np.argsort(-probs)[:3]
            for i in top3:
                st.write(f"**{CLASSES[i]}** — {probs[i]:.3f}")
                st.progress(float(probs[i]))

st.caption(
    "Backbone: EfficientNetV2-B0 (Keras Applications). "
    "Dataset: EuroSAT/RGB (TFDS)."
)
