import streamlit as st
import torch

from inference import analyze, load_image, load_model, overlay

st.set_page_config(page_title="BGCA-Fusion", page_icon=":material/biotech:", layout="wide")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.result-card {border: 1px solid rgba(128,128,128,.25); border-radius: 10px; padding: 14px 18px;}
.result-card .label {font-size: .8rem; opacity: .7; margin-bottom: 4px;}
.result-card .value {font-size: 1.6rem; font-weight: 600;}
.split-bar {display: flex; height: 12px; border-radius: 6px; overflow: hidden; margin: 10px 0 6px;}
.split-legend {display: flex; justify-content: space-between; font-size: .85rem; opacity: .8;}
</style>
""", unsafe_allow_html=True)

TEXT_COLOR, IMAGE_COLOR = "#4C78A8", "#F58518"


@st.cache_resource
def get_model():
    return load_model(DEVICE)


def card(label, value, color=None):
    style = f' style="color:{color}"' if color else ""
    st.markdown(f'<div class="result-card"><div class="label">{label}</div>'
                f'<div class="value"{style}>{value}</div></div>', unsafe_allow_html=True)


# ---- sidebar -----------------------------------------------------------------
with st.sidebar:
    st.subheader("Model")
    st.markdown("**Dataset:** Combined  \n**Image:** DenseNet121 + DeiT  \n**Text:** BERT  \n"
                "**Fusion:** Bidirectional gated cross-attention")
    st.markdown(f"**Device:** `{DEVICE}`")
    if DEVICE.type == "cpu":
        st.caption(f"torch {torch.__version__}, CUDA build: {torch.version.cuda}")
    st.divider()
    alpha = st.slider("Heatmap opacity", 0.1, 0.9, 0.45, 0.05)
    st.divider()
    st.caption("Research demo. Not for clinical use.")

# ---- header + inputs ---------------------------------------------------------
st.title("BGCA-Fusion")
st.caption("Multimodal breast cancer classification from a mammogram and its clinical report")

with st.container(border=True):
    col_img, col_txt = st.columns(2, gap="large")
    with col_img:
        file = st.file_uploader("Mammogram", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
    with col_txt:
        report = st.text_area("Clinical report", height=150)
    run = st.button("Analyze", type="primary", icon=":material/play_arrow:",
                    disabled=not (file and report.strip()))

# ---- results -----------------------------------------------------------------
if run:
    image = load_image(file)
    model, tokenizer = get_model()
    with st.spinner("Running BGCA-Fusion..."):
        result = analyze(model, tokenizer, image, report, DEVICE)

    label, probs, t = result["label"], result["probs"], result["text_share"]
    color = "#D62728" if label == "Malignant" else "#2CA02C"

    st.subheader("Result")
    c1, c2, c3 = st.columns(3)
    with c1:
        card("Prediction", label, color)
    with c2:
        card("Confidence", f"{probs[label]:.1%}")
    with c3:
        card("Text / image contribution", f"{t:.0%} / {1 - t:.0%}")

    with st.container(border=True):
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Class probabilities**")
            for name, p in probs.items():
                st.progress(p, text=f"{name}: {p:.1%}")
        with right:
            st.markdown("**Modality contribution to this prediction**")
            st.markdown(
                f'<div class="split-bar"><div style="width:{t:.1%};background:{TEXT_COLOR}"></div>'
                f'<div style="width:{1 - t:.1%};background:{IMAGE_COLOR}"></div></div>'
                f'<div class="split-legend"><span style="color:{TEXT_COLOR}">Report {t:.0%}</span>'
                f'<span style="color:{IMAGE_COLOR}">Mammogram {1 - t:.0%}</span></div>',
                unsafe_allow_html=True)
            st.caption("Fused vector split by modality through the BGCA gates, "
                       "weighted by gradient x input.")

    with st.container(border=True):
        i1, i2 = st.columns(2, gap="large")
        i1.image(image, caption="Input mammogram", width="stretch")
        i2.image(overlay(image, result["gradcam"], alpha), width="stretch",
                 caption="Grad-CAM: image regions supporting malignancy")
