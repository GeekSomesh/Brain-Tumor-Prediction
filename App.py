import base64
import io
from html import escape

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from Ensemble_functions import ensemble_output, image_preprocess, load_models

CLASS_NAMES = ["Glioma", "Meningioma", "No Tumour", "Pituitary"]
DISPLAY_NAMES = {
    "Glioma": "Glioma",
    "Meningioma": "Meningioma",
    "No Tumour": "No tumor",
    "Pituitary": "Pituitary tumor",
}
NETWORKS = ["DenseNet169", "VGG19", "Xception", "EfficientNetV2B2"]

HIGH_SHARE = 0.70
SECONDARY_SHARE = 0.15

# Reference text shown under "The four classes"
CLASS_REFERENCE = {
    "Glioma": {
        "description": "Gliomas are a type of tumor that occurs in the brain and spinal cord. They originate from glial cells, which support and protect neurons. Gliomas range from low-grade (slow-growing) to high-grade (fast-growing and malignant).",
        "second_title": "Common symptoms",
        "second": "Headaches, seizures, nausea, memory problems or speech issues, depending on the location of the tumor.",
        "third_title": "Treatment",
        "third": "Options include surgery, radiation therapy and chemotherapy.",
    },
    "Meningioma": {
        "description": "Meningiomas develop in the meninges, the protective layers of tissue covering the brain and spinal cord. Most are benign (non-cancerous), though they can cause significant problems if they grow large enough to press on the brain.",
        "second_title": "Common symptoms",
        "second": "Headaches, vision problems, hearing loss or seizures, depending on the tumor's location.",
        "third_title": "Treatment",
        "third": "Often surgery. In some cases radiation therapy may be used.",
    },
    "Pituitary": {
        "description": "Pituitary tumors form in the pituitary gland, at the base of the brain. They can affect hormone production, leading to various symptoms. Most are benign and can be functioning (hormone-producing) or non-functioning.",
        "second_title": "Common symptoms",
        "second": "Hormonal imbalances, vision problems, fatigue or unexplained weight changes.",
        "third_title": "Treatment",
        "third": "Medication to manage hormone levels, surgery to remove the tumor and sometimes radiation therapy.",
    },
    "No Tumour": {
        "description": "The networks found nothing in the image that matches the three tumor classes. Other conditions are outside what they were trained to recognize.",
        "second_title": "What it means",
        "second": "This result does not rule out a tumor or any other neurological condition.",
        "third_title": "What to do",
        "third": "Seek medical advice to confirm the result.",
    },
}

# Guidance shown once a class has been predicted
GUIDANCE = {
    "Glioma": {
        "facts": [
            ("Urgency", "High, immediate medical attention recommended"),
            ("Type", "Primary brain tumor originating from glial cells"),
            ("Location", "Can occur in the brain or spine"),
            ("Symptoms", "Headaches, particularly in the morning, seizures, progressive neurological deficits, changes in mental status"),
        ],
        "steps": [
            "Consult a neuro-oncologist immediately",
            "Ask about an additional MRI with contrast",
            "Consider biopsy for grading",
            "Discuss treatment options (surgery, radiation, chemotherapy)",
        ],
        "timeline": [
            ("3–6 months", "Potential significant growth and symptom intensification"),
            ("6–12 months", "Risk of increased intracranial pressure"),
            ("Beyond 12 months", "Risk of substantial neurological impact"),
        ],
        "monitoring": [
            "MRI follow-up every 2–3 months initially",
            "Monthly clinical evaluations",
            "Regular neurological assessments",
        ],
    },
    "Meningioma": {
        "facts": [
            ("Urgency", "Moderate, medical evaluation needed"),
            ("Type", "Usually benign tumor in the meninges"),
            ("Growth", "Typically slow"),
            ("Symptoms", "Headaches, vision problems, hearing loss, memory issues"),
        ],
        "steps": [
            "Schedule a consultation with a neurologist",
            "Ask whether regular monitoring is recommended",
            "Discuss treatment options based on size and location",
            "Plan follow-up MRI scans to monitor growth",
        ],
        "timeline": [
            ("6–12 months", "Minimal to moderate growth expected"),
            ("1–2 years", "Potential for noticeable size increase"),
            ("2–5 years", "Variable growth patterns"),
        ],
        "monitoring": [
            "MRI follow-up every 6 months initially",
            "Annual clinical evaluations",
            "Symptom-based assessments",
        ],
    },
    "Pituitary": {
        "facts": [
            ("Urgency", "Moderate, medical evaluation needed"),
            ("Type", "Tumor in the pituitary gland"),
            ("Impact", "May affect hormone production"),
            ("Symptoms", "Hormonal imbalances, vision changes, headaches, fatigue"),
        ],
        "steps": [
            "Consult an endocrinologist",
            "Test hormone levels",
            "Have a visual field examination",
            "Discuss treatment options",
        ],
        "timeline": [
            ("3–6 months", "Hormone level monitoring crucial"),
            ("6–12 months", "Potential impact on surrounding structures"),
            ("1–2 years", "Variable growth patterns"),
        ],
        "monitoring": [
            "Hormone level tests every 3 months",
            "MRI follow-up every 6 months",
            "Regular vision and endocrine assessment",
        ],
    },
    "No Tumour": {
        "facts": [
            ("Status", "No apparent tumor detected"),
            ("Note", "Regular check-ups still recommended"),
        ],
        "steps": [
            "Maintain regular medical check-ups",
            "Monitor any persistent symptoms",
            "Consider follow-up imaging if symptoms persist",
            "Discuss other potential causes of symptoms with a healthcare provider",
        ],
    },
}

CSS = """
<style>
:root {
  --page: #141415; --card: #19191b; --raised: #232325;
  --line: rgba(237, 237, 237, 0.09);
  --text: #ededed; --text-2: #a1a1a6; --muted: #8b8b91;
  --accent: #e6c25c;
  --mono: "Source Code Pro", ui-monospace, Consolas, monospace;
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
}
[data-testid="stMainBlockContainer"] { max-width: 1200px; padding: 40px 32px 64px; }
[data-testid="stHeader"] { background: transparent; }

.bt-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: end; gap: 8px 32px;
  padding-bottom: 24px; margin-bottom: 8px; border-bottom: 1px solid var(--line); }
.bt-head h1 { font-size: 32px; line-height: 40px; font-weight: 500; letter-spacing: 0; margin: 0; padding: 0; color: var(--text); }
.bt-head p { margin: 4px 0 0; font-size: 16px; line-height: 24px; color: var(--text-2); max-width: 62ch; }
.bt-head .bt-note { font-size: 14px; line-height: 20px; color: var(--text-2); }

.bt-h2 { font-size: 20px; line-height: 28px; font-weight: 500; margin: 0; padding: 0; color: var(--text); }
.bt-h3 { font-size: 14px; line-height: 20px; font-weight: 500; margin: 0 0 8px; padding: 0; color: var(--text-2); }
.bt-section { margin-top: 32px; }
.bt-p { font-size: 15px; line-height: 24px; color: var(--text); margin: 0; max-width: 68ch; }
.bt-small { font-size: 14px; line-height: 20px; color: var(--text-2); margin: 0; max-width: 68ch; }

/* Scan viewer */
.bt-film { position: relative; background: #000; border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
  height: 440px; padding: 40px 16px 16px; display: grid; grid-template-columns: minmax(0, 1fr) 88px; grid-template-rows: minmax(0, 1fr); gap: 16px; }
.bt-film .bt-scan { width: 100%; height: 100%; object-fit: contain; display: block; }
.bt-film .bt-tag { position: absolute; top: 12px; font: 400 12px/16px var(--mono); color: #b4b4b9; }
.bt-film .bt-name { left: 16px; max-width: 60%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bt-film .bt-size { right: 16px; }
.bt-film figure { align-self: end; margin: 0; }
.bt-film figure img { display: block; width: 88px; height: 88px; border: 1px solid rgba(237, 237, 237, 0.2); border-radius: 4px; }
.bt-film figcaption { font: 400 12px/16px var(--mono); color: #b4b4b9; padding-top: 8px; }

/* Uploader and button */
[data-testid="stFileUploaderDropzone"] { background: var(--card); border: 1px dashed rgba(237, 237, 237, 0.2); border-radius: 12px;
  transition: border-color 150ms var(--ease), background-color 150ms var(--ease); }
[data-testid="stFileUploaderDropzone"]:hover { border-color: rgba(237, 237, 237, 0.4); }
/* Until a file is chosen the drop zone takes the place of the viewer */
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]) { min-height: 320px; flex-direction: column; align-items: center; justify-content: center; gap: 12px; }
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]) [data-testid="stFileUploaderDropzoneInstructions"] { flex: 0 0 auto; width: auto; justify-content: center; }
[data-testid="stBaseButton-primary"] { min-height: 44px; background: var(--text); color: #141415; border: 1px solid transparent; font-weight: 500;
  transition: background-color 150ms var(--ease), transform 150ms var(--ease); }
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primary"]:focus { background: #fff; color: #141415; border-color: transparent; }
[data-testid="stBaseButton-primary"]:active { transform: scale(0.98); }
[data-testid="stBaseButton-primary"]:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; box-shadow: none; }
[data-testid="stBaseButton-primary"]:disabled { background: var(--raised); color: var(--muted); border-color: var(--line); }

/* Result */
.bt-result .bt-class { font-size: 44px; line-height: 48px; font-weight: 500; letter-spacing: -0.01em; color: var(--text); margin: 0; padding: 0; }
.bt-result .bt-agree { font-size: 16px; line-height: 24px; color: var(--text-2); margin: 8px 0 0; }
.bt-result .bt-caution { margin: 16px 0 0; padding: 12px 16px; background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  font-size: 14px; line-height: 20px; color: var(--text); }

.bt-table { width: 100%; border-collapse: collapse; font-size: 15px; line-height: 20px; margin: 0; }
.bt-table th, .bt-table td { border: 0; border-bottom: 1px solid var(--line); padding: 12px 16px 12px 0; text-align: left; vertical-align: baseline; }
.bt-table thead th { font-size: 13px; font-weight: 400; color: var(--muted); padding: 0 16px 8px 0; }
.bt-table tbody th { font-weight: 400; color: var(--text-2); }
.bt-table td { color: var(--text); }
.bt-table .bt-num { text-align: right; padding-right: 0; padding-left: 8px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.bt-table .bt-mark::before { content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 8px; background: rgba(237, 237, 237, 0.28); }
.bt-table .bt-with .bt-mark::before { background: var(--accent); }
.bt-table .bt-wait { color: var(--muted); }

.bt-bars { display: grid; grid-template-columns: max-content 1fr max-content; gap: 12px 16px; align-items: center; font-size: 15px; line-height: 20px; margin: 0; }
.bt-bars .bt-label { color: var(--text-2); }
.bt-bars .bt-val { text-align: right; font-variant-numeric: tabular-nums; color: var(--text-2); }
.bt-bars .bt-track { height: 8px; border-radius: 4px; background: var(--raised); overflow: hidden; }
.bt-bars .bt-fill { display: block; height: 8px; border-radius: 4px; background: #77777d; }
.bt-bars .bt-lead { color: var(--text); }
.bt-bars .bt-fill.bt-lead { background: var(--accent); }

.bt-facts { display: grid; grid-template-columns: max-content 1fr; gap: 8px 24px; margin: 0; padding: 0 !important; font-size: 15px; line-height: 24px; }
.bt-facts dt { margin: 0; padding: 0; color: var(--text-2); font-weight: 400; }
.bt-facts dd { margin: 0; padding: 0; color: var(--text); font-variant-numeric: tabular-nums; }
.bt-list { margin: 0; padding: 0 0 0 20px !important; font-size: 15px; line-height: 24px; color: var(--text); }
.bt-list li { margin: 0 0 8px; padding-left: 4px; }
.bt-list li::marker { color: var(--muted); }
.bt-cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 24px 48px; }
.bt-foot { margin-top: 40px; padding-top: 24px; border-top: 1px solid var(--line); }

@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 48px 16px 40px; }
  [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]) { min-height: 200px; }
  .bt-film { height: 320px; grid-template-columns: minmax(0, 1fr) 72px; gap: 12px; }
  .bt-film figure img { width: 72px; height: 72px; }
  .bt-result .bt-class { font-size: 36px; line-height: 40px; }
  .bt-table .bt-weight { display: none; }
}
</style>
"""


@st.cache_resource(show_spinner=False)
def get_models():
    """Load the four networks once and reuse them for every prediction."""
    return load_models()


def png_data_uri(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def read_scan(file):
    """Open an upload as a grayscale or RGB image, the two modes the networks accept."""
    image = ImageOps.exif_transpose(Image.open(file))
    return image if image.mode in ("L", "RGB") else image.convert("RGB")


def viewer_html(image, model_input, filename):
    width, height = image.size
    shown = image.copy()
    shown.thumbnail((960, 960))
    seen = Image.fromarray((np.clip(model_input, 0, 1) * 255).astype("uint8"))
    return f"""
    <div class="bt-film">
      <span class="bt-tag bt-name">{escape(filename)}</span>
      <span class="bt-tag bt-size">{width} × {height}</span>
      <img class="bt-scan" src="{png_data_uri(shown)}" alt="Uploaded scan">
      <figure><img src="{png_data_uri(seen)}" alt="The scan resized for the networks"><figcaption>As seen by the networks</figcaption></figure>
    </div>"""


def ballot_html(result=None):
    """One row per network. Without a result the rows are shown as not run."""
    rows = []
    for i, name in enumerate(NETWORKS):
        if result is None:
            rows.append(f'<tr><th scope="row">{name}</th><td class="bt-wait">Not run</td><td class="bt-num bt-wait">–</td><td class="bt-num bt-weight bt-wait">–</td></tr>')
            continue
        scores = result["details"][i]["scores"]
        vote = int(np.argmax(scores))
        agrees = "bt-with" if CLASS_NAMES[vote] == result["label"] else ""
        rows.append(
            f'<tr class="{agrees}"><th scope="row">{name}</th>'
            f'<td><span class="bt-mark">{DISPLAY_NAMES[CLASS_NAMES[vote]]}</span></td>'
            f'<td class="bt-num">{scores[vote] * 100:.1f}%</td>'
            f'<td class="bt-num bt-weight">{result["details"][i]["weight"] * 100:.1f}%</td></tr>'
        )
    return f"""
    <table class="bt-table">
      <thead><tr><th scope="col">Network</th><th scope="col">Vote</th><th scope="col" class="bt-num">Score</th><th scope="col" class="bt-num bt-weight">Weight</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>"""


def bars_html(shares):
    rows = []
    for index in np.argsort(-shares, kind="stable"):
        share = shares[index]
        lead = "bt-lead" if share == shares.max() else ""
        rows.append(
            f'<span class="bt-label {lead}">{DISPLAY_NAMES[CLASS_NAMES[index]]}</span>'
            f'<span class="bt-track" aria-hidden="true"><span class="bt-fill {lead}" style="width:{share * 100:.1f}%"></span></span>'
            f'<span class="bt-val {lead}">{share * 100:.1f}%</span>'
        )
    return f'<div class="bt-bars">{"".join(rows)}</div>'


def facts_html(pairs):
    return '<dl class="bt-facts">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in pairs) + "</dl>"


def list_html(items, ordered=False):
    tag = "ol" if ordered else "ul"
    return f'<{tag} class="bt-list">' + "".join(f"<li>{item}</li>" for item in items) + f"</{tag}>"


def estimate_stage(share, tumor_type):
    """Fixed rules that map vote share to a stage label. The scan is not measured."""
    if tumor_type == "Glioma":
        if share > 0.85:
            return "Potentially advanced (III–IV)", "High"
        if share > 0.70:
            return "Potentially intermediate (II–III)", "Moderate to high"
        return "Potentially early (I–II)", "Moderate"
    if tumor_type == "Meningioma":
        if share > 0.85:
            return "Potentially grade II–III", "Moderate to high"
        if share > 0.70:
            return "Potentially grade I–II", "Moderate"
        return "Potentially grade I", "Low to moderate"
    if share > 0.85:
        return "Potentially macroadenoma", "Moderate to high"
    if share > 0.70:
        return "Potentially microadenoma", "Moderate"
    return "Early stage or small", "Low to moderate"


def show_result(result):
    shares = result["shares"]
    label = result["label"]
    ranked = np.argsort(-shares, kind="stable")
    votes = [CLASS_NAMES[int(np.argmax(d["scores"]))] for d in result["details"]]
    agreeing = votes.count(label)

    caution = ""
    if shares.max() < HIGH_SHARE:
        second = ""
        if shares[ranked[1]] > SECONDARY_SHARE:
            second = f" {DISPLAY_NAMES[CLASS_NAMES[ranked[1]]]} took {shares[ranked[1]] * 100:.1f}% of the vote."
        caution = (
            f'<p class="bt-caution">The networks disagree.{second} Additional imaging '
            "and a second specialist opinion may help.</p>"
        )

    st.html(f"""
    <div class="bt-result" role="status">
      <p class="bt-h3">Predicted class</p>
      <h2 class="bt-class">{DISPLAY_NAMES[label]}</h2>
      <p class="bt-agree">{agreeing} of {len(NETWORKS)} networks voted for this class</p>
      {caution}
      <div class="bt-section">{ballot_html(result)}</div>
      <div class="bt-section"><p class="bt-h3">Share of the weighted vote</p>{bars_html(shares)}</div>
    </div>""")


def show_guidance(label):
    guidance = GUIDANCE[label]
    st.html(f"""
    <div class="bt-section">
      <h2 class="bt-h2">What this result means</h2>
      <div class="bt-cols" style="margin-top:16px">
        <div><p class="bt-h3">Key information</p>{facts_html(guidance["facts"])}</div>
        <div><p class="bt-h3">Recommended next steps</p>{list_html(guidance["steps"], ordered=True)}</div>
      </div>
    </div>""")


def show_estimates(result):
    label = result["label"]
    share = float(result["shares"].max())
    stage, risk = estimate_stage(share, label)
    progression = min(0.95, share * 1.2)
    urgency = "High" if progression > 0.8 else "Moderate" if progression > 0.6 else "Low"
    with st.expander("Rule-based stage and progression estimates"):
        st.html(f"""
        <p class="bt-p">These come from fixed rules applied to the predicted class and the vote share. Nothing in the scan is measured, so they are not a staging of this patient.</p>
        <div class="bt-cols" style="margin-top:24px">
          <div><p class="bt-h3">Estimates</p>{facts_html([
              ("Stage", stage), ("Risk level", risk),
              ("Progression risk", f"{progression * 100:.1f}%"), ("Intervention urgency", urgency)])}</div>
          <div><p class="bt-h3">Typical course without treatment</p>{facts_html(GUIDANCE[label]["timeline"])}</div>
          <div><p class="bt-h3">Recommended monitoring</p>{list_html(GUIDANCE[label]["monitoring"])}</div>
        </div>""")


def show_method(result):
    shares = result["shares"]
    ranked = np.sort(shares)[::-1]
    entropy = abs(float(-np.sum(shares * np.log2(shares + 1e-10))))
    certainty = 1 - entropy / np.log2(len(CLASS_NAMES))
    with st.expander("How the result is calculated"):
        st.html(f"""
        <p class="bt-p">Each network picks one class and gives it its full weight. The class with the largest total wins. Scores and vote shares are not calibrated probabilities.</p>
        <div class="bt-cols" style="margin-top:24px">
          <div><p class="bt-h3">This vote</p>{facts_html([
              ("Lead over second", f"{(ranked[0] - ranked[1]) * 100:.1f}%"),
              ("Entropy", f"{entropy:.2f} bits"), ("Certainty", f"{certainty * 100:.1f}%")])}</div>
          <div><p class="bt-h3">Image processing</p>{facts_html([
              ("Input", "128 × 128 pixels"), ("Channels", "RGB (3)"), ("Values", "Scaled to 0–1")])}</div>
          <div><p class="bt-h3">Network strengths</p>{facts_html([
              ("DenseNet169", "Feature reuse and complex patterns"), ("VGG19", "Hierarchical features"),
              ("Xception", "Spatial and channel-wise separation"), ("EfficientNetV2B2", "Accuracy with efficiency")])}</div>
        </div>""")


def show_reference():
    st.html('<div class="bt-section"><h2 class="bt-h2">The four classes</h2></div>')
    for tab, (name, info) in zip(st.tabs([DISPLAY_NAMES[n] for n in CLASS_REFERENCE]), CLASS_REFERENCE.items()):
        with tab:
            st.html(f"""
            <p class="bt-p">{info["description"]}</p>
            <div class="bt-cols" style="margin-top:24px">
              <div><p class="bt-h3">{info["second_title"]}</p><p class="bt-p">{info["second"]}</p></div>
              <div><p class="bt-h3">{info["third_title"]}</p><p class="bt-p">{info["third"]}</p></div>
            </div>""")


st.set_page_config(page_title="Brain Tumor Predictor", layout="wide")
st.html(CSS)
st.html("""
<header class="bt-head">
  <div>
    <h1>Brain Tumor Predictor</h1>
    <p>Four neural networks vote on whether a brain MRI shows a glioma, a meningioma, a pituitary tumor or no tumor</p>
  </div>
  <span class="bt-note">Screening support, not a diagnosis</span>
</header>""")

scan_column, result_column = st.columns(2, gap="large")

with scan_column:
    viewer = st.container()
    file = st.file_uploader("Brain MRI image", type=["png", "jpg", "jpeg"], label_visibility="collapsed")

    model_input = None
    if file is None:
        st.session_state.pop("result", None)
    else:
        try:
            scan = read_scan(file)
            model_input = image_preprocess(np.array(scan)).numpy()
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("This file could not be read as an image. Export the scan again as PNG or JPG and upload it.")
        else:
            viewer.html(viewer_html(scan, model_input, file.name))

    clicked = st.button("Predict", type="primary", width="stretch", disabled=model_input is None)
    # Progress sits under the button so it is visible on phones, where the result is further down
    progress = st.container()

with result_column:
    if clicked and model_input is not None:
        st.session_state.pop("result", None)
        try:
            with progress, st.spinner("Loading the networks and analyzing the scan. The first run can take a minute."):
                shares, label, details = ensemble_output(model_input, *get_models(), return_details=True)
        except FileNotFoundError:
            progress.error("Model files are missing. Check that all four .keras files are in the weights folder.")
            st.stop()
        except Exception as error:
            progress.error(f"The scan could not be analyzed: {error}")
            st.stop()
        st.session_state["result"] = {"file_id": file.file_id, "shares": shares, "label": label, "details": details}

    result = st.session_state.get("result")
    if result and (file is None or result["file_id"] != file.file_id):
        result = None

    if result:
        show_result(result)
    else:
        hint = "Press Predict to run the four networks on this scan" if model_input is not None else "Upload a scan to see how each network votes"
        st.html(f"""
        <h2 class="bt-h2">No result yet</h2>
        <p class="bt-small" style="margin:4px 0 24px">{hint}</p>
        {ballot_html()}""")

if result:
    show_guidance(result["label"])
    if result["label"] != "No Tumour":
        show_estimates(result)
    show_method(result)

show_reference()

st.html("""
<footer class="bt-foot">
  <p class="bt-small">This analysis is produced by software and is not a final diagnosis. Have every result verified by a qualified medical professional, and seek immediate care for severe symptoms. Regular check-ups are recommended whatever the result.</p>
</footer>""")
