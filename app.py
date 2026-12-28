"""Streamlit web application for Handwritten Character Recognition (EMNIST Balanced).

Tabs:
1. Draw on Canvas          — Interactive canvas with Auto / Word (wide) & Single Character modes.
2. Live Camera             — Built-in st.camera_input capture for paper handwriting.
3. Upload Image / Document — PNG/JPG/JPEG images and optional PDF page-1 rendering.
"""

from __future__ import annotations

import html
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from src import DEFAULT_MAPPING_PATH, DEFAULT_MODEL_PATH
from src.predict import load_artifacts, predict_character, predict_word

st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .pred-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        color: #f8fafc;
        margin-bottom: 1rem;
    }
    .pred-char {
        font-size: 4rem;
        font-weight: 800;
        line-height: 1.1;
        color: #38bdf8;
        margin: 0.25rem 0;
    }
    .pred-word {
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        color: #34d399;
        margin: 0.25rem 0;
        word-break: break-word;
    }
    .pred-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading CNN model...")
def get_model_and_mapping():
    return load_artifacts(DEFAULT_MODEL_PATH, DEFAULT_MAPPING_PATH)


def _render_top_k_chart(top_k_items: list[dict[str, Any]]) -> None:
    """Render a clean horizontal bar chart of top-k predicted probabilities."""
    df = pd.DataFrame(
        [
            {"Character": f"'{item['char']}'", "Confidence (%)": item["probability"] * 100.0}
            for item in top_k_items
        ]
    ).set_index("Character")
    st.bar_chart(df, horizontal=True, color="#38bdf8")


def _render_single_card(
    predicted_char: str,
    confidence: float,
    preprocessed_image: np.ndarray,
    top_k_items: list[dict[str, Any]],
) -> None:
    """Render the standard single-character card, 28x28 preview, and top-5 chart."""
    res_col1, res_col2 = st.columns([1, 1.4])
    with res_col1:
        st.markdown("**Preprocessed 28×28 Input**")
        st.image(
            preprocessed_image,
            caption="Normalized EMNIST format",
            clamp=True,
            width=180,
        )
    with res_col2:
        safe_char = html.escape(predicted_char)
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-label">Predicted Character</div>
                <div class="pred-char">{safe_char}</div>
                <div class="pred-label">Confidence: {confidence * 100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if top_k_items:
        st.markdown("**Top-5 Confidence Scores**")
        _render_top_k_chart(top_k_items)


def _render_word_cards(result: dict[str, Any]) -> None:
    """Render combined word banner, bounding-box preview, and segmented 28x28 letters."""
    chars = result["characters"]
    safe_text = html.escape(result["text"])
    st.markdown(
        f"""
        <div class="pred-card">
            <div class="pred-label">Predicted Word / Text</div>
            <div class="pred-word">{safe_text}</div>
            <div class="pred-label">{len(chars)} character(s) detected</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Detected Character Bounding Boxes**")
    st.image(result["annotated_image"], use_column_width=True)

    st.markdown("**Segmented Characters (Left → Right)**")
    per_row = 6
    for start in range(0, len(chars), per_row):
        row_items = chars[start : start + per_row]
        cols = st.columns(len(row_items))
        for col, item in zip(cols, row_items):
            with col:
                st.image(
                    item["preprocessed_image"],
                    clamp=True,
                    width=76,
                )
                st.caption(
                    f"**{item['predicted_char']}** ({item['confidence'] * 100:.1f}%)"
                )


def _render_prediction(
    image_array: Any,
    mode: str,
    model: Any,
    class_mapping: dict[int, str],
) -> None:
    """Shared inference & UI renderer used across Canvas, Camera, and Upload tabs.

    Args:
        image_array: Image path, PIL Image, or NumPy array.
        mode: One of ``"single"``, ``"word"``, or ``"auto"``.
            - ``"single"`` always runs ``predict_character()``.
            - ``"word"`` always runs ``predict_word()``.
            - ``"auto"`` runs ``predict_word()``; if exactly 1 contour is detected,
              displays the full single-character card and top-5 confidence bar chart.
    """
    normalized_mode = mode.lower()

    if normalized_mode == "single":
        result = predict_character(
            image_array,
            model=model,
            class_mapping=class_mapping,
            top_k=5,
            color_order="rgb",
        )
        if result["is_blank"]:
            st.warning("No character detected. Please draw or provide a clearer character.")
            return
        _render_single_card(
            predicted_char=result["predicted_char"],
            confidence=result["confidence"],
            preprocessed_image=result["preprocessed_image"],
            top_k_items=result["top_k"],
        )
        return

    # Auto / Word mode: NEVER squish multiple characters into a single 28x28 tensor.
    result = predict_word(
        image_array,
        model=model,
        class_mapping=class_mapping,
        top_k=5,
        color_order="rgb",
    )
    chars = result["characters"]
    if not chars:
        st.warning(
            "No characters detected. Try thicker strokes, higher contrast, "
            "and slight spacing between letters."
        )
        return

    if normalized_mode == "auto" and len(chars) == 1:
        only_char = chars[0]
        _render_single_card(
            predicted_char=only_char["predicted_char"],
            confidence=only_char["confidence"],
            preprocessed_image=only_char["preprocessed_image"],
            top_k_items=only_char["top_k"],
        )
        return

    _render_word_cards(result)


def _load_uploaded_file(uploaded_file) -> Tuple[Optional[Image.Image], Optional[str]]:
    """Load an uploaded image or optional page-1 PDF render without heavy dependencies."""
    filename = uploaded_file.name.lower()
    if filename.endswith(".pdf"):
        pdf_bytes = uploaded_file.getvalue()

        # Optional renderer 1: pypdfium2
        try:
            import pypdfium2 as pdfium  # type: ignore[import-not-found]

            pdf = pdfium.PdfDocument(pdf_bytes)
            if len(pdf) == 0:
                return None, "The uploaded PDF appears to be empty."
            page = pdf[0]
            pil_image = page.render(scale=2.0).to_pil()
            return pil_image, None
        except ImportError:
            pass
        except Exception as exc:  # noqa: BLE001
            return None, f"Could not render PDF page 1 with pypdfium2: {exc}"

        # Optional renderer 2: pdf2image
        try:
            from pdf2image import convert_from_bytes  # type: ignore[import-not-found]

            pages = convert_from_bytes(pdf_bytes, first_page=1, last_page=1)
            if not pages:
                return None, "No pages could be rendered from the uploaded PDF."
            return pages[0], None
        except ImportError:
            return (
                None,
                "PDF preview support is optional and neither `pypdfium2` nor `pdf2image` "
                "is installed in this environment. Please upload a `.png`, `.jpg`, or "
                "`.jpeg` screenshot of the document page instead.",
            )
        except Exception as exc:  # noqa: BLE001
            return None, f"Could not render PDF page 1 with pdf2image: {exc}"

    try:
        return Image.open(uploaded_file), None
    except Exception as exc:  # noqa: BLE001
        return None, f"Failed to open uploaded image: {exc}"


def _mode_label_to_key(label: str) -> str:
    if label == "Single Character":
        return "single"
    if label == "Auto / Word":
        return "auto"
    return "word"


def main() -> None:
    st.title("✍️ Handwritten Character Recognition")
    st.caption(
        "EMNIST Balanced (47 classes: `0–9`, `A–Z`, `a, b, d, e, f, g, h, n, q, r, t`) "
        "powered by OpenCV preprocessing & a Deep 2D-CNN."
    )

    try:
        model, class_mapping = get_model_and_mapping()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info(
            "To train the model and generate `models/emnist_cnn.keras`, run:\n\n"
            "```bash\npython -m src.train\n```"
        )
        st.stop()

    tab_draw, tab_camera, tab_upload = st.tabs(
        ["Draw on Canvas", "Live Camera", "Upload Image / Document"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Draw on Canvas
    # ------------------------------------------------------------------
    with tab_draw:
        canvas_mode_label = st.radio(
            "Canvas mode",
            options=["Auto / Word", "Single Character"],
            index=0,
            horizontal=True,
            key="canvas_mode_radio",
        )
        is_word_canvas = canvas_mode_label == "Auto / Word"
        canvas_width = 600 if is_word_canvas else 280
        canvas_height = 220 if is_word_canvas else 280
        default_stroke = 12 if is_word_canvas else 18

        st.subheader("Drawing Canvas")
        stroke_width = st.slider(
            "Stroke width",
            min_value=6,
            max_value=32,
            value=default_stroke,
            step=2,
            key=f"stroke_width_{'word' if is_word_canvas else 'single'}",
        )
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0.0)",
            stroke_width=stroke_width,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=canvas_height,
            width=canvas_width,
            drawing_mode="freedraw",
            key=f"drawable_canvas_{'word' if is_word_canvas else 'single'}",
        )
        if is_word_canvas:
            st.caption("Tip: Leave a small gap between adjacent letters for clean segmentation.")

        predict_clicked = st.button(
            "Predict",
            type="primary",
            use_container_width=False,
        )

        st.subheader("Prediction")
        if predict_clicked:
            if canvas_result.image_data is None:
                st.warning("Canvas is empty. Draw a character or word first.")
            else:
                _render_prediction(
                    canvas_result.image_data,
                    mode=_mode_label_to_key(canvas_mode_label),
                    model=model,
                    class_mapping=class_mapping,
                )
        else:
            st.info(
                "Draw a character or word on the canvas above and click **Predict**."
            )

    # ------------------------------------------------------------------
    # Tab 2: Live Camera
    # ------------------------------------------------------------------
    with tab_camera:
        st.info(
            "📷 **Tip:** Hold **dark ink on bright white paper** steadily in good, "
            "even lighting with slight spacing between letters for best accuracy."
        )
        cam_mode_label = st.radio(
            "Recognition mode",
            options=["Single Character", "Word / Multi-Character"],
            index=1,
            horizontal=True,
            key="camera_mode_radio",
        )
        camera_buffer = st.camera_input("Capture handwritten text from your camera")

        if camera_buffer is not None:
            cam_image = Image.open(camera_buffer)
            col_cam, col_out = st.columns([1, 1.3], gap="large")
            with col_cam:
                st.subheader("Captured Image")
                st.image(cam_image, use_column_width=True)
            with col_out:
                st.subheader("Prediction Result")
                _render_prediction(
                    cam_image,
                    mode=_mode_label_to_key(cam_mode_label),
                    model=model,
                    class_mapping=class_mapping,
                )
        else:
            st.caption("Click **Take Photo** above to capture handwritten text.")

    # ------------------------------------------------------------------
    # Tab 3: Upload Image / Document
    # ------------------------------------------------------------------
    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a handwritten character, word image, or PDF document",
            type=["png", "jpg", "jpeg", "pdf"],
        )
        upload_mode_label = st.radio(
            "Recognition mode",
            options=["Single Character", "Word / Multi-Character"],
            index=1,
            horizontal=True,
            key="upload_mode_radio",
        )

        if uploaded is not None:
            pil_image, load_error = _load_uploaded_file(uploaded)
            if load_error:
                st.warning(load_error)
            elif pil_image is not None:
                col_img, col_out = st.columns([1, 1.3], gap="large")
                with col_img:
                    caption = "Rendered PDF Page 1" if uploaded.name.lower().endswith(".pdf") else "Uploaded Image"
                    st.subheader(caption)
                    st.image(pil_image, use_column_width=True)
                with col_out:
                    st.subheader("Prediction Result")
                    _render_prediction(
                        pil_image,
                        mode=_mode_label_to_key(upload_mode_label),
                        model=model,
                        class_mapping=class_mapping,
                    )
        else:
            st.info("Upload a `.png`, `.jpg`, `.jpeg`, or `.pdf` file to run recognition.")


if __name__ == "__main__":
    main()
