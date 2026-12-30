"""Evaluate a saved model on the test split used by train.py.

    python evaluate.py --data path/to/color --model efficientnet.pt

Writes the classification report, metrics, confusion matrix, most frequent
confusions and Grad-CAM samples into results/. Safe to rerun if interrupted.
"""
import argparse, json, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder

from common import build_model, eval_tf

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="folder containing the 38 class folders")
p.add_argument("--model", default="efficientnet.pt")
p.add_argument("--max-seconds", type=float, default=0, help="stop early and resume next run")
args = p.parse_args()

ck = torch.load(args.model, map_location="cpu")
classes = ck["classes"]
model = build_model(ck["arch"], len(classes))
model.load_state_dict(ck["state"])
model.eval()

ds = ImageFolder(args.data, eval_tf)
assert ds.classes == classes, "dataset folders do not match the model's classes"
y = np.array(ds.targets)
_, rest = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
_, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=42)

out = Path("results")
out.mkdir(exist_ok=True)
cache = out / f"pred_{ck['arch']}.npy"
pred = list(np.load(cache)) if cache.exists() else []
began = time.time()
while len(pred) < len(te):
    x = torch.stack([ds[i][0] for i in te[len(pred):len(pred) + 64]])
    with torch.no_grad():
        pred += model(x).argmax(1).tolist()
    np.save(cache, pred)
    if args.max_seconds and time.time() - began > args.max_seconds:
        break
if len(pred) < len(te):
    raise SystemExit(f"{len(pred)}/{len(te)} done, run again to continue")

true, pred, name = y[te], np.array(pred), ck["arch"]
report = classification_report(true, pred, target_names=classes, digits=4)
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    model(x)
    start = time.perf_counter()
    for _ in range(20):
        model(x)
ms = (time.perf_counter() - start) * 50
(out / f"report_{name}.txt").write_text(f"{report}\nCPU latency: {ms:.1f} ms/image\n")

pr, rc, f1, _ = precision_recall_fscore_support(true, pred, average="macro")
cm = confusion_matrix(true, pred)
pairs = sorted(((int(cm[i, j]), classes[i], classes[j]) for i in range(len(classes))
                for j in range(len(classes)) if i != j and cm[i, j]), reverse=True)[:5]
metrics = dict(test_images=len(te), total_images=len(y),
               accuracy=accuracy_score(true, pred), macro_precision=pr,
               macro_recall=rc, macro_f1=f1, errors=int((true != pred).sum()),
               latency_ms=ms, top_confusions=pairs)
(out / f"metrics_{name}.json").write_text(json.dumps(metrics, indent=2))

fig, ax = plt.subplots(figsize=(18, 18))
ConfusionMatrixDisplay(cm, display_labels=classes).plot(
    ax=ax, xticks_rotation=90, colorbar=False, include_values=True, text_kw={"fontsize": 7})
plt.tight_layout()
plt.savefig(out / f"confusion_{name}.png", dpi=110)
plt.close()

# Grad-CAM samples, one test image from each of four classes
wanted = ["Tomato___Late_blight", "Potato___Early_blight",
          "Apple___Apple_scab", "Corn_(maize)___Common_rust_"]
fig, axes = plt.subplots(len(wanted), 2, figsize=(6, 12))
for row, cls in zip(axes, wanted):
    i = next(i for i in te if classes[y[i]] == cls)
    acts = model.features(ds[i][0].unsqueeze(0).requires_grad_())
    acts.retain_grad()
    probs = model.classifier(model.avgpool(acts).flatten(1)).softmax(1)[0]
    probs.max().backward()
    cam = F.relu((acts.grad.mean((2, 3), keepdim=True) * acts).sum(1, keepdim=True))
    cam = F.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).detach().numpy()
    base = np.array(Image.open(ds.samples[i][0]).convert("RGB").resize((224, 224))) / 255
    row[0].imshow(base)
    row[0].set_title(cls.replace("___", ": ").replace("_", " "), fontsize=9)
    row[1].imshow(0.6 * base + 0.4 * matplotlib.colormaps["jet"](cam)[..., :3])
    row[1].set_title(f"predicted with {probs.max():.1%}", fontsize=9)
    for a in row:
        a.axis("off")
plt.tight_layout()
plt.savefig(out / "gradcam_samples.png", dpi=130)
print(json.dumps(metrics, indent=2))
