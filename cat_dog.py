"""개/고양이 Few-shot 분류 (CIFAR-10 cat/dog, 클래스당 Train 30장).

  python cat_dog.py train                  # 학습 + 개선 과정 비교 + 최종 모델 저장
  python cat_dog.py predict a.jpg b.png    # 처음 보는 사진(인스타 캡처 등)을 개/고양이로 판정
  python cat_dog.py feedback a.jpg cat     # 틀린 사진에 정답을 붙여 저장하고, 모델을 추가 학습

개선 과정:
  v1 ResNet-18 Linear Probing: 사전학습 모델을 얼리고 마지막 층만 학습
  v2 ResNet-18 Fine-tuning + 데이터 증강: 전체 층 학습, 30장을 뒤집고·자르고·색을 바꿔 사용
  v3 ConvNeXt-Tiny Fine-tuning + 증강: 더 강한 사전학습 모델로 교체   ← 저장
"""

import json
import os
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
MODEL_PATH = "results/cat_dog_model.pt"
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


def load_model():
    model = build(backbone="convnext_tiny")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    return model.eval()


def predict(paths):
    """처음 보는 사진 판정."""
    model = load_model()
    for path in paths:
        x = PLAIN(to_cifar_size(path))[None].to(DEVICE)
        with torch.no_grad():
            prob = torch.softmax(model(x), 1)[0].cpu()
        label = "dog" if prob[1] > prob[0] else "cat"
        print(f"{os.path.basename(path)}: {label} (확신도 {prob.max():.0%})")


def feedback(path, label, repeat=10, epochs=5):
    """정답을 붙인 사진을 feedback/<label>/에 모으고, 저장된 모델을 CIFAR Train + 피드백 사진으로 추가 학습.

    피드백 사진은 1장뿐이라 증강을 걸어 repeat번 반복해 넣는다.
    추가 학습 뒤 CIFAR Test 정확도를 다시 재서, 원래 실력이 떨어지지 않았는지 확인한다.
    주의: 피드백으로 학습한 사진은 더 이상 '처음 보는 데이터'가 아니므로 시험에는 새 사진을 써야 한다.
    """
    import shutil
    assert label in ("cat", "dog")
    os.makedirs(f"feedback/{label}", exist_ok=True)
    shutil.copy(path, f"feedback/{label}/{os.path.basename(path)}")

    files = [(f"feedback/{c}/{f}", int(c == "dog"))
             for c in ("cat", "dog") if os.path.isdir(f"feedback/{c}") for f in sorted(os.listdir(f"feedback/{c}"))]
    fb_items = [(to_cifar_size(f), y) for f, y in files]

    class Feedback(torch.utils.data.Dataset):
        def __len__(self):
            return len(fb_items) * repeat

        def __getitem__(self, i):
            im, y = fb_items[i % len(fb_items)]
            return AUGMENT(im), y

    full = datasets.CIFAR10("data/downloaded", train=True, download=True)
    test_full = datasets.CIFAR10("data/downloaded", train=False, download=True)
    tr_idx, _ = pick(full.targets, [N_TRAIN, N_VALIDATION])
    (te_idx,) = pick(test_full.targets, [N_TEST])
    train_ds = torch.utils.data.ConcatDataset([dataset(True, AUGMENT, tr_idx), Feedback()])
    test = DataLoader(dataset(False, PLAIN, te_idx), batch_size=64)

    model = load_model()
    before, _ = accuracy_and_loss(model, test)
    opt = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for x, y in DataLoader(train_ds, batch_size=16, shuffle=True):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            opt.step()
    after, _ = accuracy_and_loss(model, test)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"피드백 사진 {len(fb_items)}장 반영 (각 {repeat}번 증강) | CIFAR Test 정확도 {before:.1%} → {after:.1%}")
    predict([f for f, _ in files])


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "predict":
        predict(sys.argv[2:])
    elif len(sys.argv) == 4 and sys.argv[1] == "feedback":
        feedback(sys.argv[2], sys.argv[3])
    else:
        main()
