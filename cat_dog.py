"""개/고양이 Few-shot 분류 + 배포 후 데이터 루프.

  python cat_dog.py train                 # 처음 학습 (v1→v2→v3) → 운영 모델 저장

  # 데이터 루프: 배포 → 오답 기록 → 라벨링 → 재학습 → 섀도 테스트 → 승격
  python cat_dog.py predict a.jpg         # 배포: 운영 모델이 판정 (후보 모델이 있으면 몰래 같이 판정 = 섀도)
  python cat_dog.py label a.jpg cat       # 라벨링: 정답 입력 → 오답이면 기록
  python cat_dog.py retrain               # 재학습: 라벨 붙은 사진으로 '후보' 모델 만들기 (운영 모델은 그대로)
  python cat_dog.py promote               # 승격: 섀도 테스트 성적이 기준을 넘으면 후보를 운영 모델로 교체

개선 과정 (train):
  v1 ResNet-18 Linear Probing: 사전학습 모델을 얼리고 마지막 층만 학습
  v2 ResNet-18 Fine-tuning + 데이터 증강: 전체 층 학습, 30장을 뒤집고·자르고·색을 바꿔 사용
  v3 ConvNeXt-Tiny Fine-tuning + 증강: 더 강한 사전학습 모델로 교체   ← 운영 모델
"""

import csv
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms as T

CAT, DOG = 3, 5
N_TRAIN, N_VALIDATION, N_TEST = 30, 10, 100      # 클래스당 장수 (Train < 50)
SIZE = 224                                        # 사전학습 모델의 입력 해상도
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
MODEL_PATH = "results/cat_dog_model.pt"          # 운영(배포) 모델
CANDIDATE_PATH = "results/cat_dog_candidate.pt"  # 재학습한 후보 모델
LOG_PATH = "results/cat_dog_log.csv"             # 판정 기록: photo, prod, prod_conf, cand, label
PHOTO_DIR = "results/photos"                     # 판정한 사진 보관
MIN_SHADOW = 3                                   # 승격 전에 필요한 섀도 테스트 사진 수
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

PLAIN = T.Compose([T.Resize(SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])
AUGMENT = T.Compose([T.RandomResizedCrop(SIZE, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                     T.ColorJitter(0.3, 0.3, 0.3), T.ToTensor(), T.Normalize(MEAN, STD)])


def pick(targets, counts, seed=0):
    """cat/dog 각각에서 겹치지 않게 counts개씩 뽑은 인덱스 묶음들."""
    rng = np.random.default_rng(seed)
    targets = np.array(targets)
    out = [[] for _ in counts]
    for c in (CAT, DOG):
        idx = rng.permutation(np.where(targets == c)[0])
        start = 0
        for k, n in enumerate(counts):
            out[k] += idx[start:start + n].tolist()
            start += n
    return out


def dataset(train, transform, idx):
    ds = datasets.CIFAR10("data/downloaded", train=train, download=True, transform=transform,
                          target_transform=lambda y: int(y == DOG))   # cat=0, dog=1
    return Subset(ds, idx)


def build(freeze=False, backbone="resnet18"):
    """사전학습 모델의 마지막 층을 2클래스(cat/dog)로 교체. freeze=True면 마지막 층만 학습."""
    if backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        head = lambda m: setattr(m, "fc", nn.Linear(512, 2))
    else:
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        head = lambda m: m.classifier.__setitem__(2, nn.Linear(768, 2))
    for prm in model.parameters():
        prm.requires_grad = not freeze
    head(model)
    return model.to(DEVICE)


def accuracy_and_loss(model, loader):
    model.eval()
    correct, loss, n = 0, 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss += nn.functional.cross_entropy(out, y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return correct / n, loss / n


def train(model, train_loader, validation_loader, lr, epochs):
    """Validation loss가 가장 낮았던 에포크의 가중치를 남긴다."""
    opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=1e-4)
    best, best_state = 1e9, None
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            nn.functional.cross_entropy(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            opt.step()
        _, va_loss = accuracy_and_loss(model, validation_loader)
        if va_loss < best:
            best, best_state = va_loss, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def save_errors(model, test_ds, path, n=12):
    """틀린 Test 이미지를 모아 그림으로 저장하고 개수를 돌려준다."""
    model.eval()
    wrong = []
    with torch.no_grad():
        for i in range(len(test_ds)):
            x, y = test_ds[i]
            prob = torch.softmax(model(x[None].to(DEVICE)), 1)[0].cpu()
            if prob.argmax().item() != y:
                wrong.append((x, y, prob.max().item()))
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (x, y, conf) in zip(axes.flat, wrong[:n]):
        ax.imshow((x.permute(1, 2, 0).numpy() * STD + MEAN).clip(0, 1))
        ax.set_title(f"true {'dog' if y else 'cat'}, pred {'cat' if y else 'dog'} ({conf:.2f})", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    return len(wrong)


def main():
    torch.manual_seed(0)
    full = datasets.CIFAR10("data/downloaded", train=True, download=True)
    test_full = datasets.CIFAR10("data/downloaded", train=False, download=True)
    tr_idx, va_idx = pick(full.targets, [N_TRAIN, N_VALIDATION])
    (te_idx,) = pick(test_full.targets, [N_TEST])

    validation = DataLoader(dataset(True, PLAIN, va_idx), batch_size=64)
    test_ds = dataset(False, PLAIN, te_idx)
    test = DataLoader(test_ds, batch_size=64)
    plain_train = DataLoader(dataset(True, PLAIN, tr_idx), batch_size=16, shuffle=True)
    aug_train = DataLoader(dataset(True, AUGMENT, tr_idx), batch_size=16, shuffle=True)
    print(f"Train {len(tr_idx)}장 / Validation {len(va_idx)}장 / Test {len(te_idx)}장, device={DEVICE}")

    steps = {
        "v1 ResNet-18 Linear Probing": (build(freeze=True), plain_train, 1e-3, 15),
        "v2 ResNet-18 Fine-tuning+증강": (build(), aug_train, 1e-4, 30),
        "v3 ConvNeXt-Tiny Fine-tuning+증강": (build(backbone="convnext_tiny"), aug_train, 1e-4, 30),
    }
    results = {}
    for name, (model, loader, lr, epochs) in steps.items():
        train(model, loader, validation, lr, epochs)
        acc, loss = accuracy_and_loss(model, test)
        results[name] = round(acc, 4)
        print(f"{name:<34} Test 정확도 {acc:.1%}  (loss {loss:.3f})")

    os.makedirs("results", exist_ok=True)
    errors = save_errors(model, test_ds, "results/cat_dog_errors.png")   # 마지막(v3) 모델 기준
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"v3 오분류 {errors}건 → results/cat_dog_errors.png, 모델 저장: {MODEL_PATH}")
    with open("results/cat_dog.json", "w", encoding="utf-8") as f:
        json.dump({"test_accuracy": results, "v3_errors": errors}, f, indent=2, ensure_ascii=False)


def to_cifar_size(path):
    """학습 데이터(CIFAR)가 32px이라 사진도 정사각형으로 자른 뒤 32px로 줄인다."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return T.Resize(32)(T.CenterCrop(min(im.size))(im))


def load_model(path=MODEL_PATH):
    model = build(backbone="convnext_tiny")
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.eval()


def judge(model, path):
    """(라벨, 확신도)"""
    with torch.no_grad():
        prob = torch.softmax(model(PLAIN(to_cifar_size(path))[None].to(DEVICE)), 1)[0].cpu()
    return ("dog" if prob[1] > prob[0] else "cat"), float(prob.max())


def read_log():
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_log(rows):
    os.makedirs("results", exist_ok=True)
    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["photo", "prod", "prod_conf", "cand", "label"])
        w.writeheader()
        w.writerows(rows)


def predict(paths):
    """배포: 운영 모델 판정을 보여주고 기록. 후보 모델이 있으면 몰래 판정해서 기록만 한다(섀도)."""
    prod = load_model()
    cand = load_model(CANDIDATE_PATH) if os.path.exists(CANDIDATE_PATH) else None
    rows = read_log()
    os.makedirs(PHOTO_DIR, exist_ok=True)
    for path in paths:
        name = os.path.basename(path)
        if os.path.abspath(path) != os.path.abspath(f"{PHOTO_DIR}/{name}"):
            shutil.copy(path, f"{PHOTO_DIR}/{name}")
        label, conf = judge(prod, path)
        shadow = judge(cand, path)[0] if cand else ""
        rows = [r for r in rows if r["photo"] != name] + [
            {"photo": name, "prod": label, "prod_conf": f"{conf:.2f}", "cand": shadow, "label": ""}]
        print(f"{name}: {label} (확신도 {conf:.0%})")
    write_log(rows)
    print(f"정답을 알려주세요: python cat_dog.py label <사진> cat|dog")


def label(name, answer):
    """라벨링: 정답을 적고, 운영 모델이 틀렸으면 오답으로 표시. 라벨 붙은 사진은 재학습 재료가 된다."""
    assert answer in ("cat", "dog")
    name = os.path.basename(name)
    rows = read_log()
    row = next((r for r in rows if r["photo"] == name), None)
    assert row, f"{name}은 아직 predict하지 않았습니다."
    row["label"] = answer
    write_log(rows)
    os.makedirs(f"feedback/{answer}", exist_ok=True)
    other = "dog" if answer == "cat" else "cat"
    if os.path.exists(f"feedback/{other}/{name}"):
        os.remove(f"feedback/{other}/{name}")
    shutil.copy(f"{PHOTO_DIR}/{name}", f"feedback/{answer}/{name}")
    print(f"{name}: 정답 {answer}, 운영 모델 {row['prod']} → {'맞음' if row['prod'] == answer else '오답 기록'}"
          + (f" | 섀도(후보) {row['cand']} → {'맞음' if row['cand'] == answer else '틀림'}" if row["cand"] else ""))


def retrain(repeat=10, epochs=5):
    """재학습: 운영 모델을 복사해 CIFAR Train + 라벨 붙은 사진으로 추가 학습 → 후보 모델로만 저장."""
    files = [(f"feedback/{c}/{f}", int(c == "dog"))
             for c in ("cat", "dog") if os.path.isdir(f"feedback/{c}") for f in sorted(os.listdir(f"feedback/{c}"))]
    assert files, "라벨 붙은 사진이 없습니다. 먼저 predict → label 하세요."
    items = [(to_cifar_size(f), y) for f, y in files]

    class Labeled(torch.utils.data.Dataset):               # 사진 수가 적어서 증강을 걸어 repeat번 반복
        def __len__(self):
            return len(items) * repeat

        def __getitem__(self, i):
            im, y = items[i % len(items)]
            return AUGMENT(im), y

    full = datasets.CIFAR10("data/downloaded", train=True, download=True)
    test_full = datasets.CIFAR10("data/downloaded", train=False, download=True)
    tr_idx, _ = pick(full.targets, [N_TRAIN, N_VALIDATION])
    (te_idx,) = pick(test_full.targets, [N_TEST])
    train_ds = torch.utils.data.ConcatDataset([dataset(True, AUGMENT, tr_idx), Labeled()])
    test = DataLoader(dataset(False, PLAIN, te_idx), batch_size=64)

    model = load_model()
    opt = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for x, y in DataLoader(train_ds, batch_size=16, shuffle=True):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            opt.step()
    torch.save(model.state_dict(), CANDIDATE_PATH)

    prod_acc = accuracy_and_loss(load_model(), test)[0]
    cand_acc = accuracy_and_loss(model.eval(), test)[0]
    with open("results/candidate.json", "w") as f:
        json.dump({"cifar_prod": prod_acc, "cifar_cand": cand_acc, "trained_on": [f for f, _ in files]}, f, indent=2)
    print(f"후보 모델 저장 (라벨 사진 {len(files)}장 사용) | CIFAR Test: 운영 {prod_acc:.1%} vs 후보 {cand_acc:.1%}")
    print(f"이제 새 사진을 predict → label 하면 후보가 섀도로 평가됩니다 (최소 {MIN_SHADOW}장).")


def promote():
    """승격 심사: 후보를 학습할 때 쓰지 않은 '새' 사진에서 운영 모델 이상이고, CIFAR 성능이 1%p 넘게 떨어지지 않아야 함."""
    assert os.path.exists(CANDIDATE_PATH), "후보 모델이 없습니다. 먼저 retrain 하세요."
    info = json.load(open("results/candidate.json"))
    used = {os.path.basename(f) for f in info["trained_on"]}
    shadow = [r for r in read_log() if r["cand"] and r["label"] and r["photo"] not in used]
    prod_ok = sum(r["prod"] == r["label"] for r in shadow)
    cand_ok = sum(r["cand"] == r["label"] for r in shadow)
    print(f"섀도 테스트 {len(shadow)}장: 운영 {prod_ok}개 맞음, 후보 {cand_ok}개 맞음")
    print(f"CIFAR Test: 운영 {info['cifar_prod']:.1%}, 후보 {info['cifar_cand']:.1%}")

    checks = {
        f"섀도 사진 {MIN_SHADOW}장 이상": len(shadow) >= MIN_SHADOW,
        "섀도에서 후보 ≥ 운영": cand_ok >= prod_ok,
        "CIFAR 하락 1%p 이내": info["cifar_cand"] >= info["cifar_prod"] - 0.01,
    }
    for k, ok in checks.items():
        print(f"  [{'통과' if ok else '미달'}] {k}")
    if all(checks.values()):
        shutil.copy(MODEL_PATH, "results/cat_dog_model_prev.pt")      # 되돌리기용 백업
        shutil.move(CANDIDATE_PATH, MODEL_PATH)
        print("후보를 운영 모델로 승격했습니다. (이전 모델: results/cat_dog_model_prev.pt)")
    else:
        print("승격하지 않습니다. 운영 모델은 그대로입니다.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "predict":
        predict(sys.argv[2:])
    elif cmd == "label":
        label(sys.argv[2], sys.argv[3])
    elif cmd == "retrain":
        retrain()
    elif cmd == "promote":
        promote()
    else:
        main()
