import argparse, time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from common import build_model, train_tf, eval_tf

p = argparse.ArgumentParser()
p.add_argument("--data", help="folder containing the 38 class folders")
p.add_argument("--arch", default="efficientnet", choices=["efficientnet", "baseline"])
p.add_argument("--epochs", type=int, default=10)
args = p.parse_args()
torch.manual_seed(42)

data = args.data or str(next(d for d in Path("/kaggle/input").rglob("color") if d.is_dir()))
train_full, eval_full = ImageFolder(data, train_tf), ImageFolder(data, eval_tf)
classes, y = train_full.classes, np.array(train_full.targets)
print(len(y), "images,", len(classes), "classes")

# stratified 70 / 15 / 15
tr, rest = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=42)

def loader(ds, idx, shuffle=False):
    return DataLoader(Subset(ds, idx), batch_size=64, shuffle=shuffle,
                      num_workers=2, pin_memory=True)

train_dl = loader(train_full, tr, True)
val_dl, test_dl = loader(eval_full, va), loader(eval_full, te)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = build_model(args.arch, len(classes), pretrained=True).to(device)
loss_fn = torch.nn.CrossEntropyLoss()
transfer = args.arch == "efficientnet"
warmup = 3 if transfer else 0

@torch.no_grad()
def predict(dl):
    model.eval()
    true, pred = [], []
    for x, t in dl:
        pred += model(x.to(device)).argmax(1).cpu().tolist()
        true += t.tolist()
    return true, pred

best = 0
for epoch in range(args.epochs):
    if epoch == 0 or epoch == warmup:
        frozen = transfer and epoch < warmup
        if transfer:
            model.features.requires_grad_(not frozen)
        opt = torch.optim.AdamW([w for w in model.parameters() if w.requires_grad],
                                lr=1e-3 if frozen or not transfer else 1e-4)
    model.train()
    if frozen:
        model.features.eval()  # keep pretrained batch-norm statistics
    total = 0
    for x, t in train_dl:
        opt.zero_grad()
        loss = loss_fn(model(x.to(device)), t.to(device))
        loss.backward()
        opt.step()
        total += loss.item()
    f1 = f1_score(*predict(val_dl), average="macro")
    print(f"epoch {epoch+1}: loss {total/len(train_dl):.4f}  val F1 {f1:.4f}")
    if f1 > best:
        best = f1
        torch.save({"arch": args.arch, "classes": classes,
                    "state": model.state_dict()}, f"{args.arch}.pt")

model.load_state_dict(torch.load(f"{args.arch}.pt", map_location=device)["state"])
true, pred = predict(test_dl)
report = classification_report(true, pred, target_names=classes, digits=4)
print(report)

model.cpu().eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    model(x)
    start = time.perf_counter()
    for _ in range(20):
        model(x)
ms = (time.perf_counter() - start) / 20 * 1000
Path(f"report_{args.arch}.txt").write_text(f"{report}\nCPU latency: {ms:.1f} ms/image\n")

fig, ax = plt.subplots(figsize=(18, 18))
ConfusionMatrixDisplay(confusion_matrix(true, pred), display_labels=classes).plot(
    ax=ax, xticks_rotation=90, colorbar=False, include_values=False)
plt.tight_layout()
plt.savefig(f"confusion_{args.arch}.png", dpi=120)
