import os
import time

import gdown
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow.keras.models import load_model

st.set_page_config(page_title="AI Manufacturing Defect Detection", page_icon="🔍", layout="wide")

MODEL_PATH = "manufacturing_defect_cnn.keras"
FILE_ID = "1zBfYGyszK4dwIbCYDs4y_kYxJoAP_26J"

CLASSES = ["Crazing", "Inclusion", "Patches", "Pitted Surface", "Rolled-in Scale", "Scratches"]
INFO = {
    "Crazing": ("🕸️", "Fine surface cracks."),
    "Inclusion": ("🪨", "Foreign material trapped in steel."),
    "Patches": ("🧩", "Irregular patch-like defects."),
    "Pitted Surface": ("🕳️", "Small pits on the surface."),
    "Rolled-in Scale": ("🔥", "Oxide scale rolled into the surface."),
    "Scratches": ("✂️", "Linear surface scratches."),
}
# Validation-set confusion matrix from the training notebook (rows: actual, columns: predicted)
CONFUSION = np.array([[39, 0, 9, 0, 0, 0], [0, 41, 0, 4, 0, 3], [3, 0, 43, 1, 1, 0],
                      [0, 3, 0, 43, 1, 1], [0, 0, 0, 0, 48, 0], [0, 21, 0, 1, 0, 26]])

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(circle at 12% 8%, rgba(34,211,238,.20), transparent 34%),
    radial-gradient(circle at 92% 22%, rgba(139,92,246,.24), transparent 38%),
    linear-gradient(rgba(148,163,184,.055) 1px, transparent 1px) 0 0/42px 42px,
    linear-gradient(90deg, rgba(148,163,184,.055) 1px, transparent 1px) 0 0/42px 42px,
    #070B18;
}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1180px; padding-top: 3rem;}
.hero {text-align: center; padding: 1.5rem 0 1.8rem;}
.pill {display: inline-block; padding: .3rem .9rem; border-radius: 99px; font-size: .78rem; color: #A5F3FC;
       border: 1px solid rgba(34,211,238,.45); background: rgba(34,211,238,.09);}
.hero h1 {font-size: clamp(2rem, 5vw, 3.5rem); line-height: 1.12; margin: .9rem 0 .6rem; color: #fff;}
.hero h1 span {background: linear-gradient(90deg, #22D3EE, #A78BFA);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #9FB0CC; max-width: 640px; margin: 0 auto; font-size: 1.05rem;}
.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .8rem; margin: .6rem 0 1.4rem;}
.card {background: rgba(17,26,48,.75); border: 1px solid rgba(148,163,184,.18); border-radius: 16px;
       padding: 1.1rem; transition: transform .2s, border-color .2s;}
.card:hover {transform: translateY(-4px); border-color: #22D3EE;}
.card i {font-style: normal; font-size: 1.6rem;}
.card b {display: block; color: #fff; font-size: 1.05rem; margin: .25rem 0;}
.card strong {display: block; font-size: 1.9rem; color: #67E8F9;}
.card span {color: #9FB0CC; font-size: .83rem;}
.result {border-radius: 18px; padding: 1.3rem 1.4rem; border: 1px solid; margin-bottom: .9rem;}
.result h2 {margin: .1rem 0; padding: 0; color: #fff;}
.row {display: flex; justify-content: space-between; font-size: .88rem; margin-top: .65rem;}
.track {height: 9px; border-radius: 9px; background: rgba(148,163,184,.16); overflow: hidden;}
.fill {height: 100%; border-radius: 9px; background: linear-gradient(90deg, #22D3EE, #A78BFA);}
.footer {text-align: center; color: #8494B2; font-size: .85rem; padding: 2rem 0 0;}
.footer a {color: #67E8F9;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the CNN model (first run downloads it)...")
def load_cnn():
    if not os.path.exists(MODEL_PATH):
        gdown.download(id=FILE_ID, output=MODEL_PATH, quiet=False)
    return load_model(MODEL_PATH)


def preprocess(img):
    return np.expand_dims(np.asarray(img.resize((224, 224)), dtype="float32") / 255.0, 0)


def grad_cam(model, batch, index):
    """Heatmap of the image regions that raised the score of class `index`."""
    with tf.GradientTape() as tape:
        x, maps = tf.convert_to_tensor(batch), None
        for layer in model.layers[:-1]:
            x = layer(x, training=False)
            if isinstance(layer, tf.keras.layers.Conv2D):
                maps = x
                tape.watch(maps)
        last = model.layers[-1]  # use the pre-softmax score so gradients do not vanish
        score = (tf.matmul(x, last.kernel) + last.bias)[:, index]
    grads = tape.gradient(score, maps)
    cam = tf.nn.relu(tf.reduce_sum(maps * tf.reduce_mean(grads, axis=(1, 2), keepdims=True), axis=-1))[0].numpy()
    return cam / cam.max() if cam.max() > 0 else None


def overlay(img, cam):
    heat = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)) / 255.0
    colour = np.stack([np.clip(1.5 - np.abs(4 * heat - k), 0, 1) for k in (3, 2, 1)], axis=-1) * 255
    alpha = (0.6 * heat)[..., None]
    return Image.fromarray(np.uint8(np.asarray(img) * (1 - alpha) + colour * alpha))


def cards(items):
    st.markdown(f'<div class="grid">{"".join(f"<div class=card>{i}</div>" for i in items)}</div>',
                unsafe_allow_html=True)


def bars(values):
    html = "".join(
        f'<div class="row"><span>{name}</span><span>{value:.1f}%</span></div>'
        f'<div class="track"><div class="fill" style="width:{value:.1f}%"></div></div>'
        for name, value in values)
    st.markdown(html, unsafe_allow_html=True)


st.markdown("""
<div class="hero">
  <div class="pill">● TensorFlow CNN · NEU-DET steel surfaces</div>
  <h1>Spot steel defects<br><span>with deep learning</span></h1>
  <p>Upload a steel surface image to classify it into one of six defect types
     and see which areas influenced the decision.</p>
</div>
""", unsafe_allow_html=True)

tab_inspect, tab_library, tab_model = st.tabs(["🔬 Inspect", "📚 Defect library", "📊 Model performance"])

with tab_inspect:
    files = st.file_uploader("Drop one or more steel surface images", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
    images = []
    for file in files or []:
        try:
            images.append((file.name, ImageOps.exif_transpose(Image.open(file)).convert("RGB")))
        except (UnidentifiedImageError, OSError):
            st.error(f"{file.name} could not be read as an image.")

    if not images:
        cards(['<i>1️⃣</i><b>Upload</b><span>A close-up JPG or PNG of a steel surface.</span>',
               '<i>2️⃣</i><b>Classify</b><span>The CNN scores all six defect types.</span>',
               '<i>3️⃣</i><b>Explain</b><span>A heatmap shows where the model looked.</span>'])
        st.caption("The model knows only these six defects. It cannot report a surface as defect-free, "
                   "and unrelated photos will still be given one of the six labels.")
    else:
        model = load_cnn()
        report = []
        for number, (name, img) in enumerate(images):
            batch = preprocess(img)
            start = time.time()
            probs = model.predict(batch, verbose=0)[0]
            seconds = time.time() - start
            index = int(np.argmax(probs))
            label, confidence = CLASSES[index], float(probs[index]) * 100
            report.append({"File": name, "Defect": label, "Confidence (%)": round(confidence, 2),
                           "Review needed": "Yes" if confidence < 70 else "No"})

            with st.expander(f"{name}  ·  {label}  ·  {confidence:.1f}%", expanded=number == 0):
                left, right = st.columns([1, 1.1])
                with left:
                    cam = grad_cam(model, batch, index)
                    if cam is None:
                        st.image(img, use_container_width=True)
                        st.caption("No heatmap is available for this image.")
                    else:
                        original, heat = st.columns(2)
                        original.image(img, caption="Original", use_container_width=True)
                        heat.image(overlay(img, cam), caption="Grad-CAM: model attention",
                                   use_container_width=True)
                with right:
                    colour, note = (("#34D399", "High confidence") if confidence >= 90 else
                                    ("#FBBF24", "Moderate confidence") if confidence >= 70 else
                                    ("#FB7185", "Low confidence: check by eye"))
                    st.markdown(
                        f'<div class="result" style="border-color:{colour};background:{colour}14">'
                        f'<span style="color:{colour}">{note}</span><h2>{INFO[label][0]} {label}</h2>'
                        f'<span>{INFO[label][1]} · {seconds:.2f} s</span></div>', unsafe_allow_html=True)
                    bars(sorted(zip(CLASSES, probs * 100), key=lambda item: -item[1]))

        table = pd.DataFrame(report)
        if len(table) > 1:
            st.subheader("Batch summary")
            st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download report (CSV)", table.to_csv(index=False), "inspection_report.csv", "text/csv")

with tab_library:
    cards([f"<i>{icon}</i><b>{name}</b><span>{text}</span>" for name, (icon, text) in INFO.items()])

with tab_model:
    recall = CONFUSION.diagonal() / CONFUSION.sum(axis=1) * 100
    cards([f"<strong>{CONFUSION.diagonal().sum() / CONFUSION.sum():.1%}</strong><span>Validation accuracy</span>",
           f"<strong>{CONFUSION.sum()}</strong><span>Validation images</span>",
           "<strong>6</strong><span>Defect classes</span>",
           "<strong>224²</strong><span>Input resolution</span>"])
    left, right = st.columns(2)
    with left:
        st.subheader("Recall by defect")
        bars(zip(CLASSES, recall))
    with right:
        st.subheader("Where it gets confused")
        st.write(f"**Scratches** is the weakest class: {CONFUSION[5, 1]} of {CONFUSION[5].sum()} "
                 "validation scratches were labelled as **Inclusion**.")
        st.dataframe(pd.DataFrame(CONFUSION, index=CLASSES, columns=CLASSES), use_container_width=True)
        st.caption("Rows are actual classes, columns are predictions.")

st.markdown('<div class="footer">Developed by <b>Ojas Savkar</b> · Mechanical Engineering · AI · Deep Learning<br>'
            '<a href="https://github.com/Ojas4git/AI-Based-Manufacturing-Defect-Detection">Source on GitHub</a></div>',
            unsafe_allow_html=True)
