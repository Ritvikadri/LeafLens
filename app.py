import base64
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

ART = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 260">\n<defs>\n<linearGradient id="leaf" x2=".8" y2="1"><stop stop-color="#d6f6a3"/><stop offset=".48" stop-color="#78bd63"/><stop offset="1" stop-color="#2d8051"/></linearGradient>\n<radialGradient id="halo"><stop stop-color="#a7dd8b" stop-opacity=".32"/><stop offset="1" stop-color="#a7dd8b" stop-opacity="0"/></radialGradient>\n</defs>\n<circle cx="192" cy="126" r="126" fill="url(#halo)"/>\n<g fill="none" stroke="#bce4aa" opacity=".32"><circle cx="192" cy="126" r="92"/><circle cx="192" cy="126" r="111" stroke-dasharray="3 7"/>\n<path d="M91 67v-16h20 M272 51h20v16 M91 190v16h20 M272 206h20v-16" stroke-width="2"/></g>\n<path d="M118 204 C91 119 139 50 268 31 C278 124 221 206 118 204Z" fill="url(#leaf)" stroke="#b8e799" stroke-width="1.5"/>\n<g fill="none" stroke="#e0f6b9" stroke-linecap="round">\n<path d="M103 226 Q162 141 252 47" stroke-width="3"/>\n<g stroke-width="1.5" opacity=".8">\n<path d="M128 188 Q116 153 126 125 M142 169 Q130 128 146 98 M158 151 Q150 108 167 82 M176 131 Q174 93 191 67 M196 109 Q196 79 218 53 M215 89 Q222 61 242 42"/>\n<path d="M128 188 Q162 190 191 179 M142 169 Q181 173 214 156 M158 151 Q200 153 231 132 M176 131 Q216 132 245 108 M196 109 Q230 108 253 85 M215 89 Q244 87 260 64"/>\n</g></g>\n<g fill="#d9f5b3"><circle cx="79" cy="106" r="3"/><circle cx="296" cy="157" r="3"/><circle cx="245" cy="218" r="2"/></g>\n</svg>'
ART_SRC = "data:image/svg+xml;base64," + base64.b64encode(ART.encode()).decode()


LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" fill="none">
<defs><linearGradient id="g" x2="1" y2="1"><stop stop-color="#d4ff9c"/><stop offset="1" stop-color="#4ae2a1"/></linearGradient></defs>
<style>
.r,.l,.v{stroke-dasharray:1;stroke-dashoffset:1;animation:draw 1s ease forwards}
.l{animation-delay:.25s}.v{animation-delay:.5s}
@keyframes draw{to{stroke-dashoffset:0}}
</style>
<circle class="r" pathLength="1" cx="51" cy="51" r="39" stroke="#b4f4d2" stroke-width="5"/>
<path class="r" pathLength="1" d="M79 80L107 108" stroke="#b4f4d2" stroke-width="8" stroke-linecap="round"/>
<path class="l" pathLength="1" d="M30 69C26 43 48 28 76 27C75 56 57 75 30 69Z" stroke="url(#g)" stroke-width="5" stroke-linejoin="round"/>
<path class="v" pathLength="1" d="M30 69L61 42" stroke="#a9f593" stroke-width="4" stroke-linecap="round"/>
</svg>"""
LOGO_SRC = "data:image/svg+xml;base64," + base64.b64encode(LOGO.encode()).decode()
st.markdown("""<style>
:root {--ink:#e6f3eb; --muted:#a7bdb2; --line:rgba(149,216,180,.20); --accent:#a8f29f;}
.stApp {color:var(--ink); background:#081610;
 background-image:radial-gradient(ellipse at 8% 2%,rgba(24,104,74,.38),transparent 38%),
 radial-gradient(ellipse at 95% 20%,rgba(20,98,105,.30),transparent 38%),
 radial-gradient(ellipse at 55% 90%,rgba(44,76,58,.28),transparent 50%),
 linear-gradient(145deg,#07130e,#0a1e19 52%,#101b23); background-attachment:fixed;}
header[data-testid="stHeader"] {background:transparent; visibility:hidden;}
.block-container {max-width:1160px; padding-top:1.5rem; padding-bottom:3rem;}
h1,h2,h3,p,li,label,[data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] {color:var(--ink) !important;}
[data-testid="stCaptionContainer"] * {color:var(--muted) !important;}
.nav {display:flex; align-items:center; gap:10px; margin:0 0 18px; color:var(--ink); font-weight:750; font-size:21px; letter-spacing:-.7px;}
.nav img {width:36px; height:36px;}
.nav span {margin-left:auto; font-size:11px; letter-spacing:1.2px; text-transform:uppercase; color:#b3d9c1; border:1px solid var(--line); padding:6px 12px; border-radius:24px;}
.hero {position:relative; overflow:hidden; border:1px solid rgba(148,225,172,.25); border-radius:26px; padding:34px 38px;
 background:radial-gradient(ellipse at 90% 42%,rgba(91,175,109,.25),transparent 35%),
 linear-gradient(115deg,#103323,#174832 65%,#184637); box-shadow:0 18px 55px #0003; margin-bottom:18px;}
.hero:before {content:""; position:absolute; inset:0; pointer-events:none; opacity:.16;
 background-image:linear-gradient(#9ed4aa22 1px,transparent 1px),linear-gradient(90deg,#9ed4aa22 1px,transparent 1px); background-size:26px 26px;}
.hero > * {position:relative;}
.hero .eyebrow {display:inline-block; color:#c5efac; border:1px solid #598668; border-radius:30px;
 padding:6px 13px; font-size:11px; letter-spacing:1.5px; font-weight:750;}
.hero h1 {font-size:clamp(38px,6vw,68px); letter-spacing:-3px; line-height:1.08; margin:14px 0 4px; padding:0; color:#f0fff3 !important;}
.hero .tag {color:#b6f29e !important; font-size:clamp(19px,3vw,29px); font-weight:700; margin:0 0 10px;}
.hero .desc {color:#d3e8db !important; max-width:60%; font-size:16px; line-height:1.6; margin:0;}
.hero .leaf-art {position:absolute; right:12px; top:50%; transform:translateY(-50%); width:34%; max-width:360px; pointer-events:none; animation:float 6s ease-in-out infinite;}
@keyframes float {50% {transform:translateY(calc(-50% - 7px));}}
.steps {display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:0 0 22px;}
.step {background:linear-gradient(135deg,rgba(29,57,43,.85),rgba(17,36,29,.9)); border:1px solid var(--line); border-radius:16px; padding:16px; color:var(--ink); transition:transform .2s,border-color .2s,box-shadow .2s;}
.step:hover {transform:translateY(-3px); border-color:#79b98b; box-shadow:0 8px 25px #0003;}
.step b {display:block; margin-bottom:4px;} .step small {color:var(--muted); line-height:1.4;}
.num {display:inline-block; color:var(--accent); font-size:11px; letter-spacing:1px; font-weight:800; margin-bottom:8px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:var(--line) !important; border-radius:20px !important; background:rgba(18,38,29,.82);}
[data-testid="stFileUploaderDropzone"] {background:#17372a !important; border:1px dashed #629875 !important; border-radius:14px;}
[data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploaderDropzone"] button * {color:var(--ink) !important;}
[data-testid="stExpander"] {background:#13291f; border:1px solid var(--line); border-radius:14px;}
.stButton button,.stDownloadButton button,[data-testid="stFileUploaderDropzone"] button {border-radius:12px; border:1px solid #5d9872 !important; color:var(--ink) !important; background:#214a34 !important; transition:background .2s,box-shadow .2s;}
button:hover {box-shadow:0 0 20px #70d48b38;}
[data-testid="stAlert"] {background:#19382b !important; color:var(--ink) !important; border:1px solid var(--line);}
.result {border-radius:16px; padding:18px; margin:8px 0 14px; border:1px solid var(--line);}
.result h2 {margin:0; padding:0; font-size:1.55rem; color:var(--ink);}
.result p {margin:8px 0 0; color:var(--ink); line-height:1.5;}
.ok {background:#204632;} .bad {background:#432b23;} .unsure {background:#40371f;}
.empty {padding:24px 18px; border-radius:16px; background:linear-gradient(135deg,#1a3528,#14291f); border:1px solid var(--line); color:var(--muted); line-height:1.55;}
.empty b {color:var(--ink);}
[data-testid="stImage"] img {border-radius:12px;}
.intro {position:fixed; inset:0; z-index:999999; display:flex; align-items:center; justify-content:center; flex-direction:column;
 background:radial-gradient(ellipse at center,#174632,#081610 55%,#050e0a); pointer-events:none;
 animation:intro-out .55s ease 2.1s forwards;}
.intro img {width:110px; height:110px; filter:drop-shadow(0 0 20px #70e99d66); animation:logo-in .7s ease both;}
.intro strong {font-size:clamp(38px,7vw,68px); letter-spacing:-3px; color:#d7ffcf; animation:word-in .8s ease .45s both;}
@keyframes logo-in {from {opacity:0; transform:scale(.8);} to {opacity:1; transform:scale(1);}}
@keyframes word-in {from {opacity:0; transform:translateY(12px); filter:blur(5px);} to {opacity:1; transform:none; filter:blur(0);}}
@keyframes intro-out {to {opacity:0; visibility:hidden;}}

/* Keep Streamlit's nested upload and alert surfaces consistent with the theme. */
[data-testid="stFileChip"] {background:#214333 !important; color:#e6f3eb !important; border:1px solid #4b755b !important; border-radius:12px !important;}
[data-testid="stFileChip"] * {color:#e6f3eb !important;}
[data-testid="stFileChip"] [data-testid="stBaseButton-minimal"] {background:transparent !important; border:0 !important; color:#c1e7cc !important;}
[data-testid="stAlert"] [data-testid="stAlertContainer"],
[data-testid="stAlert"] [data-testid="stAlertContentInfo"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {background:transparent !important; color:#d5eadd !important;}
[data-testid="stAlert"] p, [data-testid="stAlert"] svg {color:#d5eadd !important;}
.photo-tip {display:flex; gap:12px; align-items:flex-start; padding:15px; border:1px solid #345b45;
 border-radius:14px; background:linear-gradient(120deg,#19382a,#14291f); color:#c4d9ca; font-size:14px; line-height:1.5;}
.photo-tip .tip-icon {color:#b0ed9d; font-weight:800; border:1px solid #558064; border-radius:50%;
 width:22px; height:22px; display:grid; place-items:center; flex:none; font-size:13px;}
.photo-tip b {display:block; color:#e6f3eb; margin-bottom:2px;}
@media(max-width:850px) {[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]) {flex-direction:column !important; gap:1rem !important;} [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {width:100% !important; flex:1 1 100% !important;}}
@media(max-width:650px) {.steps {grid-template-columns:1fr;} .hero {padding:24px;} .hero .leaf-art {position:static; transform:none; display:block; width:65%; max-width:220px; margin:0 auto; animation:none;} .hero .desc {max-width:100%;} .block-container {padding-left:1rem; padding-right:1rem;} .nav span {display:none;}}
@media(prefers-reduced-motion:reduce) {.intro {display:none;} *,*::before,*::after {animation:none !important; transition:none !important;}}
</style>
""", unsafe_allow_html=True)
if not st.session_state.get("intro_seen", False):
    st.markdown(f'<div class="intro" aria-hidden="true"><img src="{LOGO_SRC}" alt=""><strong>LeafLens</strong></div>', unsafe_allow_html=True)
    st.session_state.intro_seen = True
st.markdown(f'<div class="nav"><img src="{LOGO_SRC}" alt="">LeafLens<span>Plant health workspace</span></div>', unsafe_allow_html=True)

st.markdown("""<div class="hero">
<span class="eyebrow">PLANT HEALTH STUDIO</span>
<h1>LeafLens</h1>
<p class="tag">See the signs. Grow with confidence.</p>
<p class="desc">Explore possible plant diseases from a single leaf photo. Get a model prediction, a visual attention map and practical guidance for your next check.</p>
<img class="leaf-art" src="ART_SRC" alt="">
</div>
<div class="steps">
<div class="step"><span class="num">01 | ADD</span><b>Choose a leaf</b><small>Upload a clear photo or use your camera.</small></div>
<div class="step"><span class="num">02 | ANALYSE</span><b>Review the match</b><small>See the model's top prediction and confidence.</small></div>
<div class="step"><span class="num">03 | EXPLORE</span><b>Inspect the map</b><small>Explore the areas that influenced the prediction.</small></div>
</div>""".replace("ART_SRC", ART_SRC), unsafe_allow_html=True)


@st.cache_resource
def load():
    ck = torch.load("efficientnet.pt", map_location="cpu")
    model = build_model(ck["arch"], len(ck["classes"]))
    model.load_state_dict(ck["state"])
    return model.eval(), ck["classes"]


def gradcam(model, x):
    acts = model.features(x.requires_grad_())
    acts.retain_grad()
    logits = model.classifier(model.avgpool(acts).flatten(1))
    probs = logits.softmax(1)[0]
    logits[0, probs.argmax()].backward()
    cam = F.relu((acts.grad.mean((2, 3), keepdim=True) * acts).sum(1, keepdim=True))
    cam = F.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)[0, 0]
    return probs.detach(), (cam / (cam.max() + 1e-8)).detach().numpy()


def pretty(text):
    return text.replace("___", ": ").replace("_", " ").strip()


def advice(label):
    s = label.lower()
    if "healthy" in s:
        return "No disease seen. Keep monitoring the plant."
    if "virus" in s or "greening" in s:
        return "No spray cures this. Remove infected plants and control the insects that spread it."
    if "spider" in s:
        return "This is a mite pest. Wash leaf undersides and ask about neem oil or a registered miticide."
    if "bacterial" in s:
        return "Remove affected leaves, avoid overhead watering and ask about a copper-based bactericide."
    return "Remove affected leaves, improve airflow and ask about a fungicide registered for this crop."


def card(kind, title, body):
    st.markdown(f'<div class="result {kind}"><h2>{title}</h2><p>{body}</p></div>',
                unsafe_allow_html=True)


model, classes = load()
crops = sorted({pretty(c.split("___")[0]) for c in classes})
left, right = st.columns([2, 3], gap="large")

with left:
    with st.container(border=True):
        st.subheader("Add a leaf photo")
        st.caption("Choose how you want to add your image.")
        source = st.radio("Photo source", ["Upload", "Camera"], horizontal=True)
        if source == "Upload":
            file = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
        else:
            file = st.camera_input("Take a photo of one leaf")
        st.markdown('''<div class="photo-tip"><span class="tip-icon">i</span><div><b>Photo tip</b>Use one leaf in daylight against a plain background.</div></div>''', unsafe_allow_html=True)

with right:
    with st.container(border=True):
        st.subheader("Leaf analysis")
        if not file:
            st.markdown('<div class="empty"><b>Ready when you are</b><br>Add a photo to see the predicted condition, confidence and visual attention map here.</div>', unsafe_allow_html=True)
            with st.expander("Supported plants"):
                st.write(", ".join(crops))
            st.caption("Predictions are screening support. Confirm treatment decisions with a local agriculture officer.")
            st.stop()

    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    start = time.perf_counter()
    with st.spinner("Checking the leaf"):
        probs, cam = gradcam(model, eval_tf(img).unsqueeze(0))
    ms = (time.perf_counter() - start) * 1000
    top = probs.topk(3)
    label = classes[top.indices[0]]
    conf = float(top.values[0])

    if conf < 0.7:
        card("unsure", "Not sure", "Retake the photo on a plain background.")
    else:
        kind = "ok" if "healthy" in label.lower() else "bad"
        card(kind, pretty(label), advice(label))
    st.progress(conf, text=f"Model's top match: {pretty(label)} ({conf:.1%})")

    base = np.array(img.resize((224, 224))) / 255
    overlay = 0.6 * base + 0.4 * matplotlib.colormaps["jet"](cam)[..., :3]
    a, b = st.columns(2)
    a.image(base, caption="Your leaf", width="stretch")
    b.image(overlay, caption="Where the model looked", width="stretch")

    png = io.BytesIO()
    Image.fromarray((overlay * 255).astype(np.uint8)).save(png, "PNG")
    st.download_button("Save heatmap", png.getvalue(), "leaflens_heatmap.png", "image/png")
    with st.expander("Other possibilities"):
        for v, i in zip(top.values[1:], top.indices[1:]):
            st.write(f"{pretty(classes[i])}: {float(v):.1%}")
    st.caption(f"Analysed in {ms:.0f} ms. Confirm with a local agriculture officer before spraying.")
