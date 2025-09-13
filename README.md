# 🛰️ EuroSAT Land-Use Classification (TensorFlow/Keras)

Fine-tune a pretrained **EfficientNetV2-B0** on **EuroSAT (RGB)** satellite imagery to classify scenes into **10 land-use classes** (e.g., `AnnualCrop`, `Forest`, `Residential`, `SeaLake`, …).

This repository includes:
- A **Colab training notebook** for data loading, training, evaluation, and artifact export.
- A **Streamlit web app** for interactive inference using the exported model.

---

## ✨ Highlights

- **Transfer learning** — EfficientNetV2-B0 (ImageNet) fine-tuned on EuroSAT (RGB).
- **End-to-end workflow** — data → training → evaluation → export → Streamlit UI.
- **Fast to reproduce** — minimal dependencies; runs on CPU or GPU.
- **Clean UX** — upload an image or choose demo tiles; view **top-3 predictions** with probabilities.

---


## 🚀 Quick Start

### Option A — Run the Streamlit App Locally

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt


Launch the app
```bash
streamlit run streamlit_app.py
```