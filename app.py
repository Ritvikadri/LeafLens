import io
import time
import matplotlib
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from common import build_model, eval_tf

st.set_page_config(page_title="LeafLens", page_icon="🌿", layout="wide")

@st.cache_resource
def load():
    ck = torch.load("efficientnet.pt", map_location="cpu")
    m = build_model(ck["arch"], len(ck["classes"]))
    m.load_state_dict(ck["state"])
    return m.eval(), ck["classes"]

def gradcam(model, x):
    acts = model.features(x.requires_grad_())
    acts.retain_grad()
    logits = model.classifier(model.avgpool(acts).flatten(1))
    probs = logits.softmax(1)[0]
    logits[0, probs.argmax()].backward()
    cam = F.relu((acts.grad.mean((2, 3), keepdim=True) * acts).sum(1, keepdim=True))
    cam = F.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)[0, 0]
    return probs.detach(), (cam / (cam.max() + 1e-8)).detach().numpy()

def advice(label):
    s = label.lower()
    if "healthy" in s:
        return "No disease seen. Keep monitoring the plant."
    if "virus" in s or "greening" in s:
        return "No spray cures this. Remove infected plants and control the insects that spread it."
    if "spider" in s:
        return "This is a mite pest. Wash leaf undersides; consider neem oil or a registered miticide."
    if "bacterial" in s:
        return "Remove affected leaves, avoid overhead watering; ask about a copper-based bactericide."
    return "Remove affected leaves, improve airflow; ask about a fungicide registered for this crop."

def pretty(name):
    return name.replace("___", ": ").replace("_", " ")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&display=swap');
h1, h2, h3 {font-family: 'Bricolage Grotesque', sans-serif !important;}
.hero {background:#1F4D2B; color:#F4F8F1; padding:2rem; border-radius:28px 4px; margin-bottom:1.5rem;}
.hero h1 {color:#F4F8F1; margin:0; font-size:3rem;}
.hero p {margin:0; font-size:1.1rem;}
</style>
<div class="hero"><h1>LeafLens</h1><p>Photograph a leaf to see what is wrong and where.</p></div>""",
            unsafe_allow_html=True)

model, classes = load()
with st.sidebar:
    st.header("For a good result")
    st.write("Use one leaf, in daylight, on a plain background, in sharp focus.")
    with st.expander("Plants LeafLens knows"):
        for crop in sorted({c.split("___")[0].replace("_", " ") for c in classes}):
            st.write(crop)

source = st.radio("Photo source", ["Upload", "Camera"], horizontal=True)
if source == "Upload":
    file = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo of one leaf")

if not file:
    st.info("Add a leaf photo to start.")
    st.stop()

img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
start = time.perf_counter()
with st.spinner("Checking the leaf"):
    probs, cam = gradcam(model, eval_tf(img).unsqueeze(0))
ms = (time.perf_counter() - start) * 1000
top = probs.topk(3)
label = classes[top.indices[0]]
conf = float(top.values[0])

base = np.array(img.resize((224, 224))) / 255
heat = matplotlib.colormaps["jet"](cam)[..., :3]
overlay = 0.6 * base + 0.4 * heat

left, right = st.columns([3, 2], gap="large")
with left:
    a, b = st.columns(2)
    a.image(base, caption="Your leaf", use_container_width=True)
    b.image(overlay, caption="Where the model looked", use_container_width=True)
    png = io.BytesIO()
    Image.fromarray((overlay * 255).astype(np.uint8)).save(png, "PNG")
    st.download_button("Save heatmap", png.getvalue(), "leaflens_gradcam.png", "image/png")
with right:
    st.subheader(pretty(label))
    st.progress(conf, text=f"Confidence {conf:.1%}")
    if conf < 0.7:
        st.warning("LeafLens is unsure. Retake the photo on a plain background.")
    elif "healthy" in label.lower():
        st.success(advice(label))
    else:
        st.error(advice(label))
    st.write("**Other possibilities**")
    for v, i in zip(top.values[1:], top.indices[1:]):
        st.write(f"{pretty(classes[i])}: {float(v):.1%}")
    st.caption(f"Analysed in {ms:.0f} ms. Confirm with a local agriculture officer before spraying.")
