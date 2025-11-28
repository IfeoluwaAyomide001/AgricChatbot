import streamlit as st
from PIL import Image
import numpy as np
import csv, os, difflib, json
import pandas as pd

# ---------- Config ----------
st.set_page_config(page_title="AgriAid Chatbot — AgriBot", layout="centered")

MODEL_PATH = "model.h5"
CLASS_NAMES_PATH = "class_names.txt"
LABEL_MAP_PATH = "label_map.json"
KB_PATH = "kb.csv"

# ---------- KB Loader ----------
def load_kb(path=KB_PATH):
    if not os.path.exists(path):
        st.error(f"KB file not found: {path}")
        return []

    try:
        df = pd.read_csv(path, skipinitialspace=True)
    except Exception as e:
        st.error(f"Failed reading KB: {e}")
        return []

    # Normalize columns
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Ensure required columns exist
    if "symptom_phrase" not in df.columns:
        df["symptom_phrase"] = ""

    if "diagnosis" not in df.columns:
        df["diagnosis"] = ""

    if "recommendation" not in df.columns:
        df["recommendation"] = ""

    # Normalize content (remove extra spaces in all string cells)
    df = df.apply(lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x))



    # Convert recommendation string → list
    df["recommendation"] = df["recommendation"].apply(
        lambda x: [i.strip() for i in x.replace(";", ",").split(",") if i.strip()]
    )

    return df.to_dict(orient="records")

kb = load_kb(KB_PATH)

# ---------- Text fuzzy matcher ----------
def match_text(symptom_text, kb):
    s = symptom_text.strip().lower()
    if not s:
        return None, 0.0

    best, best_score = None, 0.0
    for row in kb:
        phrase = (row.get("symptom_phrase") or "").strip().lower()
        if not phrase:
            continue

        score = difflib.SequenceMatcher(None, s, phrase).ratio()

        if phrase in s:
            score = max(score, 0.75)

        overlap = sum(1 for w in phrase.split() if w in s)
        if overlap > 0:
            score = max(score, min(0.6 + 0.1 * overlap, 0.95))

        if score > best_score:
            best_score = score
            best = row

    return best, float(best_score)


# ---------- Model Load ----------
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except:
    TF_AVAILABLE = False

model = None
class_names = []

def try_load_model():
    global model, class_names

    if TF_AVAILABLE and os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)

            if os.path.exists(CLASS_NAMES_PATH):
                with open(CLASS_NAMES_PATH, "r") as f:
                    class_names = [ln.strip() for ln in f if ln.strip()]
            else:
                out_dim = model.output_shape[-1]
                class_names = [f"class_{i}" for i in range(out_dim)]

            return True
        except Exception as e:
            st.sidebar.warning(f"Failed to load model: {e}")
            model = None
    return False


# ---------- Optional Label Map ----------
label_map = {}
if os.path.exists(LABEL_MAP_PATH):
    try:
        with open(LABEL_MAP_PATH, "r") as f:
            label_map = json.load(f)
    except:
        label_map = {}

def label_to_diag(label):
    return label_map.get(label, label)


# ---------- Predictor ----------
def preprocess_pil(img, size=(224, 224)):
    img = img.convert("RGB").resize(size)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, 0)

def predict_with_model(img, size=(224, 224)):
    if model is None:
        return None

    x = preprocess_pil(img, size)
    preds = model.predict(x)[0]

    s = np.sum(preds)
    if not (0.9 <= s <= 1.1):
        preds = tf.nn.softmax(preds).numpy()

    pairs = list(zip(class_names, [float(p) for p in preds]))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs

# Heuristic fallback
def heuristic_image_predict(img, size=(224,224)):
    arr = np.array(img.convert("RGB").resize(size)).astype("int32")
    r, g, b = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
    total = r + g + b + 1e-9
    green_ratio = g / total
    intensity_std = arr.mean(axis=2).std()

    if green_ratio > 0.45 and intensity_std < 15:
        scores = {"healthy": 0.8, "nutrient_deficiency": 0.12, "leaf_blight": 0.08}
    elif green_ratio < 0.34:
        scores = {"nutrient_deficiency": 0.7, "leaf_blight": 0.2, "healthy": 0.1}
    else:
        if intensity_std > 30:
            scores = {"leaf_blight": 0.7, "insect_chewing_pest": 0.15, "healthy": 0.15}
        else:
            scores = {"healthy": 0.5, "leaf_blight": 0.3, "nutrient_deficiency": 0.2}

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ---------- Recommendation Lookup ----------
def find_recommendation(final_diag, kb):
    if not final_diag:
        return None

    fd = final_diag.lower().strip()

    # 1) exact match
    for r in kb:
        if r["diagnosis"].lower().strip() == fd:
            return r["recommendation"]

    # 2) contains
    for r in kb:
        if r["diagnosis"].lower() in fd:
            return r["recommendation"]

    # 3) fuzzy match
    best, best_score = None, 0.0
    for r in kb:
        d = r["diagnosis"].lower()
        score = difflib.SequenceMatcher(None, fd, d).ratio()
        if score > best_score:
            best, best_score = r, score

    if best_score >= 0.55:
        return best["recommendation"]

    return None


# ---------- UI ----------
st.title("🌿 AgriAid Chatbot — AgriBot")
st.write("Type symptoms and/or upload a plant photo to receive diagnosis and recommendations.")

# Sidebar
st.sidebar.header("Model Options")
input_size_choice = st.sidebar.selectbox("Model size", [128, 160, 224, 299], index=2)
input_size = (input_size_choice, input_size_choice)

preview_width = st.sidebar.slider("Image Preview Size", 100, 600, 300)

loaded = try_load_model()
if loaded:
    st.sidebar.success("Model loaded successfully")
# else:
#     st.sidebar.info("No model found — using heuristic mode")

col1, col2 = st.columns(2)
with col1:
    user_symptom = st.text_area("Describe symptoms")

with col2:
    uploaded = st.file_uploader("Upload image", type=["jpg","jpeg","png"])

# ---------- Analyze Button ----------
if st.button("Analyze"):
    # TEXT MATCH
    text_row, text_score = match_text(user_symptom, kb)

    # IMAGE MATCH
    if uploaded:
        img = Image.open(uploaded)
        st.image(img, width=preview_width)

        if model:
            preds = predict_with_model(img, size=input_size)
        else:
            preds = heuristic_image_predict(img, size=input_size)

        top_label, top_prob = preds[0][0], preds[0][1]
        final_image_diag = label_to_diag(top_label)
    else:
        final_image_diag, top_prob = None, 0.0

    # FINAL DIAGNOSIS
    if final_image_diag and top_prob >= 0.4:
        final_diag = final_image_diag
    elif text_row:
        final_diag = text_row["diagnosis"]
    else:
        final_diag = "unknown"

    # RECOMMENDATION
    rec = find_recommendation(final_diag, kb)

    st.markdown("### Result")
    st.write(f"**Diagnosis:** `{final_diag}`")
    st.write(f"**Confidence:** `{max(top_prob, text_score):.2f}`")

    if rec:
        st.subheader("Recommended action")
        st.write(", ".join(rec))
    else:
        st.subheader("Recommended action")
        st.write("No KB entry; consult extension officer.")

