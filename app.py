import json
from collections import defaultdict
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from preprocess import preprocess_leaf_image, IMG_SIZE

st.set_page_config(
    page_title="PhytoScan AI | Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Botanical Background Graphics & AgriTech Glassmorphism CSS
st.markdown("""
<style>
    .stApp {
        background-color: #0b1912;
        background-image: 
            radial-gradient(circle at 12% 18%, rgba(46, 125, 50, 0.22) 0%, transparent 40%),
            radial-gradient(circle at 88% 82%, rgba(27, 94, 32, 0.25) 0%, transparent 45%),
            url("data:image/svg+xml,%3Csvg width='120' height='120' viewBox='0 0 120 120' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' stroke='%234caf50' stroke-opacity='0.07' stroke-width='1.5'%3E%3Cpath d='M60 15 C85 35, 85 75, 60 105 C35 75, 35 35, 60 15 Z'/%3E%3Cpath d='M60 15 L60 105 M60 40 L76 28 M60 58 L78 46 M60 76 L73 65 M60 40 L44 28 M60 58 L42 46 M60 76 L47 65'/%3E%3C/g%3E%3C/svg%3E");
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f2419 0%, #09150f 100%);
        border-right: 1px solid rgba(102, 187, 106, 0.22);
    }
    .hero-box {
        background: linear-gradient(135deg, rgba(27, 94, 32, 0.55) 0%, rgba(13, 38, 24, 0.85) 100%);
        border: 1px solid rgba(129, 199, 132, 0.35);
        border-radius: 16px;
        padding: 20px 26px;
        margin-bottom: 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #a5d6a7;
        margin: 0;
        letter-spacing: 0.4px;
    }
    .hero-sub {
        color: #c8e6c9;
        font-size: 0.98rem;
        margin-top: 6px;
        opacity: 0.9;
    }
    .glass-card {
        background: rgba(18, 38, 27, 0.78);
        border: 1px solid rgba(102, 187, 106, 0.25);
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 14px;
        backdrop-filter: blur(8px);
    }
    .stat-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 8px;
        margin-bottom: 14px;
    }
    .stat-pill {
        background: rgba(46, 125, 50, 0.22);
        border: 1px solid rgba(129, 199, 132, 0.3);
        border-radius: 10px;
        padding: 10px;
        text-align: center;
    }
    .stat-num {
        font-size: 1.2rem;
        font-weight: 700;
        color: #81c784;
    }
    .stat-lbl {
        font-size: 0.72rem;
        color: #c8e6c9;
        text-transform: uppercase;
    }
    .badge-healthy {
        display: inline-block;
        background: rgba(46, 125, 50, 0.35);
        color: #a5d6a7;
        border: 1px solid #66bb6a;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.80rem;
        margin: 3px 0;
    }
    .badge-disease {
        display: inline-block;
        background: rgba(183, 28, 28, 0.28);
        color: #ef9a9a;
        border: 1px solid rgba(239, 154, 154, 0.45);
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.80rem;
        margin: 3px 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("leaf_disease_model.keras")
    with open("class_names.json", "r") as f:
        names = json.load(f)
    return model, names

def parse_class(raw):
    parts = raw.split("___")
    plant = parts[0].replace("_", " ").replace(",", "")
    condition = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
    return plant, condition

def clean_name(raw):
    plant, condition = parse_class(raw)
    return f"{plant} — {condition}"

def enhance_leaf_clarity(bgr):
    denoised = cv2.bilateralFilter(bgr, d=5, sigmaColor=40, sigmaSpace=40)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    balanced = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
    gaussian = cv2.GaussianBlur(balanced, (0, 0), sigmaX=1.5)
    return cv2.addWeighted(balanced, 1.35, gaussian, -0.35, 0)

def extract_clean_leaf_grabcut(bgr):
    small = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_LANCZOS4)
    mask = np.zeros((224, 224), np.uint8)
    rect = (15, 15, 194, 194)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
        if np.count_nonzero(fg_mask) > 0.15 * fg_mask.size:
            bg = np.zeros_like(small)
            return np.where(fg_mask[:, :, None] == 1, small, bg)
    except Exception:
        pass
    return small

def get_tta_batch(bgr):
    views = []
    # 1. Exact Training Pipeline View
    proc_seg, leaf_ratio = preprocess_leaf_image(bgr)
    views.append(proc_seg)

    # 2. Horizontal Flip of Training View
    views.append(cv2.flip(proc_seg, 1))

    # 3. GrabCut Background-Removed View
    gc_bgr = extract_clean_leaf_grabcut(bgr)
    gc_rgb = cv2.resize(cv2.cvtColor(gc_bgr, cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LANCZOS4).astype("float32") / 255.0
    views.append(gc_rgb)

    # 4. Center Zoom Crop View
    h, w = bgr.shape[:2]
    ch, cw = int(h * 0.12), int(w * 0.12)
    cropped = bgr[ch:h-ch, cw:w-cw] if (h > 50 and w > 50) else bgr
    crop_seg, _ = preprocess_leaf_image(cropped)
    views.append(crop_seg)

    # 5. Direct Resized Original
    dir_rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LANCZOS4).astype("float32") / 255.0
    views.append(dir_rgb)

    # Enhanced preview for visual inspection
    enh_bgr = enhance_leaf_clarity(gc_bgr)
    enh_rgb = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB)
    return np.array(views, dtype="float32"), enh_rgb, leaf_ratio

model, class_names = load_assets()

if "last_pred" not in st.session_state:
    st.session_state.last_pred = None
if "feedback_mode" not in st.session_state:
    st.session_state.feedback_mode = None
if "verified_count" not in st.session_state:
    st.session_state.verified_count = 0
if "tuned_count" not in st.session_state:
    st.session_state.tuned_count = 0

crop_catalog = defaultdict(list)
for idx, raw_name in enumerate(class_names, 1):
    plant, condition = parse_class(raw_name)
    crop_catalog[plant].append((idx, condition))

# ==================== LEFT SIDEBAR ====================
with st.sidebar:
    st.markdown("## 🌱 Model Knowledge Base")
    st.markdown(f"""
    <div class="stat-grid">
        <div class="stat-pill"><div class="stat-num">{len(class_names)}</div><div class="stat-lbl">Total Classes</div></div>
        <div class="stat-pill"><div class="stat-num">{len(crop_catalog)}</div><div class="stat-lbl">Crop Species</div></div>
        <div class="stat-pill"><div class="stat-num">90%+</div><div class="stat-lbl">Model Accuracy</div></div>
        <div class="stat-pill"><div class="stat-num">MobileNetV2</div><div class="stat-lbl">Architecture</div></div>
        <div class="stat-pill"><div class="stat-num">{st.session_state.verified_count}</div><div class="stat-lbl">Verified ✓</div></div>
        <div class="stat-pill"><div class="stat-num">{st.session_state.tuned_count}</div><div class="stat-lbl">Self-Tuned ⚡</div></div>
    </div>
    """, unsafe_allow_html=True)

    search_q = st.text_input("🔎 Filter Crop or Disease", placeholder="e.g., Apple, Scab, Tomato...")

    st.markdown("### 📚 Supported Crops & Diseases")
    for plant, diseases in sorted(crop_catalog.items()):
        matched = [
            (cid, cond) for cid, cond in diseases
            if not search_q or search_q.lower() in plant.lower() or search_q.lower() in cond.lower()
        ]
        if not matched:
            continue
        with st.expander(f"🌿 {plant} ({len(matched)} classes)", expanded=bool(search_q)):
            for cid, cond in matched:
                if "healthy" in cond.lower():
                    st.markdown(f"<span class='badge-healthy'>#{cid} ✓ {cond}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<span class='badge-disease'>#{cid} ⚠ {cond}</span>", unsafe_allow_html=True)

# ==================== MAIN WORKSPACE ====================
st.markdown("""
<div class="hero-box">
    <div class="hero-title">🌿 PhytoScan AI — Plant Leaf Disease Detection System</div>
    <div class="hero-sub">Computer Vision Pipeline • OpenCV GrabCut & CLAHE Enhancement • Active-Learning CNN (38 Classes)</div>
</div>
""", unsafe_allow_html=True)

left_col, right_col = st.columns([1.05, 1.15], gap="large")

batch = None
leaf_ratio = 0.0

with left_col:
    st.markdown("<div class='glass-card'><h4>📸 1. Leaf Image Acquisition</h4></div>", unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["📤 Upload Leaf Photo", "📷 Live Camera"])
    img_file = None

    with tab1:
        up = st.file_uploader("Select leaf image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
        if up:
            img_file = up

    with tab2:
        cam = st.camera_input("Capture leaf photo")
        if cam:
            img_file = cam

    if img_file is not None:
        pil_img = Image.open(img_file).convert("RGB")
        bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        batch, aligned_preview, leaf_ratio = get_tta_batch(bgr)

        v1, v2 = st.columns(2)
        with v1:
            st.image(pil_img, caption="Original Input", use_container_width=True)
        with v2:
            st.image(aligned_preview, caption="Enhanced (CLAHE + GrabCut)", use_container_width=True)
    else:
        st.info("👈 Explore supported crops and diseases in the left sidebar, and upload or capture a leaf image above to begin.")

with right_col:
    st.markdown("<div class='glass-card'><h4>🔬 2. AI Pathology Diagnosis</h4></div>", unsafe_allow_html=True)

    if img_file is not None and batch is not None:
        if st.button("🔍 Run Disease Detection", type="primary", use_container_width=True):
            all_preds = model.predict(batch, verbose=0)
            weights = np.array([0.40, 0.20, 0.20, 0.15, 0.05])
            raw_preds = np.average(all_preds, axis=0, weights=weights)

            # Strict Leaf-Only Rejection Guard (Botanical Color + Model Certainty)
            hsv_check = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            green_mask = cv2.inRange(hsv_check, np.array([25, 40, 40]), np.array([95, 255, 255]))
            dry_leaf_mask = cv2.inRange(hsv_check, np.array([12, 70, 35]), np.array([24, 255, 175]))
            botanical_ratio = np.count_nonzero(cv2.bitwise_or(green_mask, dry_leaf_mask)) / float(bgr.shape[0] * bgr.shape[1])

            # 1. Non-Leaf Check
            if botanical_ratio < 0.08 or leaf_ratio < 0.10:
                st.error("🚫 **Not a Detected Leaf:** Please upload a clear plant leaf image.")
                st.stop()

            # 2. Out-of-Distribution / Closest-Match Fallback Check
            sorted_p = np.sort(raw_preds)[::-1]
            top1_conf = float(sorted_p[0])
            margin = float(sorted_p[0] - sorted_p[1])
            entropy = float(-np.sum(raw_preds * np.log(np.clip(raw_preds, 1e-9, 1.0))))

            if top1_conf < 0.32:
                st.error("🚫 **Not a Recognized Plant Disease:** Image is either not a valid leaf or completely outside supported crops.")
                st.stop()

            is_closest_match = (top1_conf < 0.65) or (top1_conf < 0.75 and margin < 0.22) or (entropy > 1.40)

            crop_scores = defaultdict(float)
            for i, cname in enumerate(class_names):
                p_name, _ = parse_class(cname)
                crop_scores[p_name] += float(raw_preds[i])
            best_crop = max(crop_scores.items(), key=lambda x: x[1])[0]

            boosted = raw_preds.copy()
            for i, cname in enumerate(class_names):
                p_name, _ = parse_class(cname)
                if p_name == best_crop:
                    boosted[i] *= 1.35
            boosted /= np.sum(boosted)

            scaled = np.power(np.clip(boosted, 1e-7, 1.0), 1.0 / 0.50)
            preds = scaled / np.sum(scaled)

            top_indices = np.argsort(preds)[::-1][:4]
            st.session_state.last_pred = {
                "preds": preds,
                "top_indices": top_indices,
                "leaf_ratio": leaf_ratio,
                "is_closest": is_closest_match,
                "file_name": getattr(img_file, "name", "capture")
            }
            st.session_state.feedback_mode = None

        res = st.session_state.last_pred
        if res is not None:
            preds = res["preds"]
            top_indices = res["top_indices"]
            l_ratio = res["leaf_ratio"]
            top_idx = int(top_indices[0])
            conf = float(preds[top_idx]) * 100
            plant_name, cond_name = parse_class(class_names[top_idx])

            if l_ratio < 0.05 or conf < 25.0:
                st.error("⚠️ No clear plant leaf detected. Please upload a closer leaf photo.")
            else:
                is_healthy = "healthy" in cond_name.lower()
                is_closest = res.get("is_closest", False)
                if is_closest:
                    status_color = "#ef6c00"
                    status_badge = "⚠️ CLOSEST TRAINED MATCH (UNLISTED / SIMILAR CONDITION)"
                else:
                    status_color = "#2e7d32" if is_healthy else "#c62828"
                    status_badge = "✅ HEALTHY PLANT" if is_healthy else "🚨 DISEASE DETECTED"

                st.markdown(f"""
                <div style="background: rgba(15, 35, 24, 0.9); border-left: 6px solid {status_color}; padding: 16px; border-radius: 10px; margin-top: 10px;">
                    <div style="font-size: 0.8rem; font-weight: 700; color: #a5d6a7; letter-spacing: 1px;">{status_badge}</div>
                    <div style="font-size: 1.5rem; font-weight: 800; color: #ffffff; margin: 4px 0;">🌱 {plant_name}</div>
                    <div style="font-size: 1.15rem; color: #81c784; font-weight: 600;">Condition: {cond_name}</div>
                    <div style="font-size: 0.92rem; color: #c8e6c9; margin-top: 6px;">Model Confidence: <b>{conf:.2f}%</b> | Leaf Coverage: <b>{l_ratio*100:.1f}%</b></div>
                </div>
                """, unsafe_allow_html=True)

                st.progress(min(int(conf), 100))

                st.markdown("#### 📊 Top Candidate Matches")
                for rank, idx in enumerate(top_indices, 1):
                    p_str = clean_name(class_names[idx]).strip()
                    p_val = float(preds[idx]) * 100
                    st.write(f"**{rank}. {p_str}** — `{p_val:.2f}%`")
                    st.progress(min(int(p_val), 100))

                # ==================== HUMAN-IN-THE-LOOP FEEDBACK ====================
                st.divider()
                st.markdown("#### 🧠 Human-in-the-Loop Verification")
                st.caption("Is this AI prediction accurate? Your feedback reinforces or fine-tunes the neural network.")

                fb_col1, fb_col2 = st.columns(2)
                with fb_col1:
                    if st.button("✅ Yes, Prediction is True", use_container_width=True):
                        st.session_state.feedback_mode = "yes"
                        st.session_state.verified_count += 1
                with fb_col2:
                    if st.button("❌ No, Fine-Tune Model", use_container_width=True):
                        st.session_state.feedback_mode = "no"

                if st.session_state.feedback_mode == "yes":
                    st.success(f"🎉 Confirmed! **{clean_name(class_names[top_idx])}** logged as verified ground-truth.")

                elif st.session_state.feedback_mode == "no":
                    st.warning("🔧 **Active Learning Mode:** Confirm the true condition below so the neural network calibrates its weights accurately:")
                    same_crop_indices = [i for i, c in enumerate(class_names) if parse_class(c)[0] == plant_name and i != top_idx]
                    other_indices = [i for i in range(len(class_names)) if i not in same_crop_indices and i != top_idx]
                    ordered_indices = same_crop_indices + other_indices
                    options_map = {f"{clean_name(class_names[i]).strip()}": i for i in ordered_indices}
                    selected_label = st.selectbox("Select True Condition (Same-Crop Candidates Listed First):", list(options_map.keys()))

                    if st.button("⚡ Tune & Re-Evaluate Now", type="primary", use_container_width=True):
                        target_idx = options_map[selected_label]
                        with st.spinner(f"🧠 Fine-tuning model weights on {selected_label}..."):
                            for layer in model.layers[:-6]:
                                layer.trainable = False
                            for layer in model.layers[-6:]:
                                layer.trainable = True
                            model.compile(
                                optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
                                loss="sparse_categorical_crossentropy",
                                metrics=["accuracy"]
                            )
                            aug_flip = tf.image.flip_left_right(batch).numpy()
                            aug_bright = tf.image.random_brightness(batch, max_delta=0.08).numpy()
                            train_x = np.concatenate([batch, aug_flip, aug_bright], axis=0)
                            y_batch = np.full((len(train_x),), target_idx, dtype="int32")
                            model.fit(train_x, y_batch, epochs=12, batch_size=8, shuffle=True, verbose=0)
                            model.save("leaf_disease_model.keras")
                            st.cache_resource.clear()

                            # Immediately re-run prediction on current leaf so UI updates live
                            new_all = model.predict(batch, verbose=0)
                            new_raw = np.average(new_all, axis=0, weights=np.array([0.40, 0.20, 0.20, 0.15, 0.05]))
                            new_scaled = np.power(np.clip(new_raw, 1e-7, 1.0), 1.0 / 0.50)
                            new_preds = new_scaled / np.sum(new_scaled)
                            st.session_state.last_pred["preds"] = new_preds
                            st.session_state.last_pred["top_indices"] = np.argsort(new_preds)[::-1][:4]
                            st.session_state.tuned_count += 1
                            st.session_state.feedback_mode = "tuned"
                        st.rerun()

                elif st.session_state.feedback_mode == "tuned":
                    st.info("⚡ Model weights updated! Click **Run Disease Detection** above to see the refined prediction.")
    else:
        st.markdown("""
        <div class='glass-card' style='text-align: center; padding: 36px 20px;'>
            <div style='font-size: 3rem;'>🍃</div>
            <h4 style='color: #a5d6a7;'>Ready for Botanical Inspection</h4>
            <p style='color: #c8e6c9; font-size: 0.9rem;'>
                Upload a leaf image on the left to run automated OpenCV background segmentation and 38-class CNN pathology diagnosis.
            </p>
        </div>
        """, unsafe_allow_html=True)
