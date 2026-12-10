"""Streamlit web interface for Indian Rosewood leaf health classification."""

from pathlib import Path
import tempfile

import streamlit as st
import torch

from predict import load_checkpoint, predict_image


st.set_page_config(
    page_title="Rosewood Leaf Health Classifier",
    page_icon="🌿",
    layout="centered",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 10% 0%, rgba(187, 220, 166, .24), transparent 34%),
            #f5f7f2;
        color: #20342a;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMain"] > div {
        max-width: 940px;
        padding-top: 2.2rem;
        padding-bottom: 4rem;
    }
    .hero {
        padding: 2.2rem 2.4rem;
        margin: 0 0 1.5rem;
        border: 1px solid rgba(41, 79, 54, .12);
        border-radius: 24px;
        background: linear-gradient(125deg, #e5f1df 0%, #f5f6e8 55%, #e8efe2 100%);
        box-shadow: 0 14px 40px rgba(40, 67, 45, .08);
    }
    .hero-kicker {
        margin: 0 0 .65rem;
        color: #4c7957;
        font-size: .75rem;
        font-weight: 750;
        letter-spacing: .15em;
        text-transform: uppercase;
    }
    .hero h1 {
        margin: 0;
        color: #1d3828;
        font-size: clamp(2rem, 5vw, 3rem);
        line-height: 1.08;
        letter-spacing: -.045em;
    }
    .hero-copy {
        max-width: 590px;
        margin: .85rem 0 0;
        color: #52665a;
        font-size: 1.04rem;
        line-height: 1.65;
    }
    .section-label {
        margin: 1.6rem 0 .35rem;
        color: #294d35;
        font-size: 1.15rem;
        font-weight: 700;
    }
    .section-hint {
        margin: 0 0 1rem;
        color: #6a796f;
        font-size: .92rem;
    }
    [data-testid="stFileUploader"] section {
        border: 1.5px dashed #9bb59d;
        border-radius: 18px;
        background: rgba(255, 255, 255, .72);
        transition: border-color .2s ease, background .2s ease;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #4e8059;
        background: #fff;
    }
    [data-testid="stFileUploader"] button {
        border: 1px solid #6a946f;
        border-radius: 10px;
        color: #315d3b;
        background: #f3f8f0;
    }
    [data-testid="stImage"] img {
        border: 1px solid #e1e9df;
        border-radius: 16px;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #e0e9df;
        border-radius: 20px;
        background: rgba(255, 255, 255, .78);
        box-shadow: 0 10px 30px rgba(37, 64, 42, .06);
    }
    .result-label {
        margin: .2rem 0 .65rem;
        color: #6a796f;
        font-size: .78rem;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .result-badge {
        display: inline-block;
        padding: .55rem .9rem;
        border-radius: 999px;
        font-size: 1.08rem;
        font-weight: 750;
        text-transform: capitalize;
    }
    .result-healthy {
        color: #245c35;
        background: #e3f3e5;
    }
    .result-unhealthy {
        color: #8a4c18;
        background: #fff0dc;
    }
    [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, #68a66b, #9abb67);
        border-radius: 999px;
    }
    [data-testid="stProgressBar"] > div {
        border-radius: 999px;
        background: #e7eee4;
    }
    @media (max-width: 640px) {
        [data-testid="stMain"] > div { padding: 1rem 1rem 3rem; }
        .hero { padding: 1.6rem 1.35rem; border-radius: 19px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_DIR / "artifacts" / "best_model.pt"


@st.cache_resource
def load_model(checkpoint: str):
    return load_checkpoint(Path(checkpoint), torch.device("mps" if torch.backends.mps.is_available() else "cpu"))


st.markdown(
    """
    <div class="hero">
      <p class="hero-kicker">Dalbergia sissoo · Leaf wellness</p>
      <h1>Know your leaf.<br>Care for your tree.</h1>
      <p class="hero-copy">Upload a clear photo of an Indian Rosewood leaf and get an AI-assisted health prediction in seconds.</p>
    </div>
    <p class="section-label">Analyze a leaf</p>
    <p class="section-hint">Choose a JPG, PNG, BMP, or WebP image to begin.</p>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
)

if uploaded_file is not None:
    if not DEFAULT_CHECKPOINT.exists():
        st.error("No trained checkpoint found at artifacts/best_model.pt.")
    else:
        model, class_names, transform = load_model(str(DEFAULT_CHECKPOINT))
        device = next(model.parameters()).device

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_path = Path(temp_file.name)

        try:
            prediction, probabilities = predict_image(
                model,
                temp_path,
                class_names,
                transform,
                device,
            )
        finally:
            temp_path.unlink(missing_ok=True)

        st.markdown('<p class="section-label">Your result</p>', unsafe_allow_html=True)
        with st.container(border=True):
            image_col, result_col = st.columns([1.1, 1], gap="large")
            with image_col:
                st.image(uploaded_file, caption="Uploaded leaf", use_container_width=True)
            with result_col:
                result_class = prediction.lower()
                badge_class = "result-healthy" if result_class == "healthy" else "result-unhealthy"
                st.markdown(
                    f'<p class="result-label">Most likely condition</p>'
                    f'<span class="result-badge {badge_class}">{prediction}</span>',
                    unsafe_allow_html=True,
                )
                st.write("")
                st.markdown('<p class="result-label">Confidence by class</p>', unsafe_allow_html=True)
                for class_name, probability in zip(class_names, probabilities):
                    st.caption(f"{class_name.capitalize()} · {probability:.1%}")
                    st.progress(min(max(probability, 0.0), 1.0))
