"""구글(GOOGL) 다음 날 종가 예측.

학습은 2026-10-31까지의 데이터만 사용하고, 11월 주가는 모델이 본 적 없는 '진짜 시험'으로 쓴다.

  python stock.py train               # 10월까지로 학습 + 개선 과정 비교 + 모델 저장
  python stock.py predict 2026-11-02  # 그 날 종가 예측 → 실제 종가와 비교 → results/november.csv에 기록

예측 방법 (개선 과정):
  v1 LSTM이 '가격'을 직접 학습  → 학습 때 못 본 가격대가 오면 크게 틀림
  v2 LSTM이 '하루 수익률'을 학습 → 예측가 = 전날 종가 × (1 + 예측 수익률)   ← 최종 모델
"""

import csv
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yfinance as yf

TICKER = "GOOGL"
START, TRAIN_END = "2023-11-01", "2026-10-31"   # 학습에 쓰는 마지막 날
WINDOW = 20                                     # 과거 20거래일을 보고 다음 날 예측
MODEL_PATH = "results/stock_model.pt"
LOG_PATH = "results/november.csv"


def download(end):
    """START ~ end(포함)까지 GOOGL 종가."""
    end_excl = (pd.Timestamp(end) + timedelta(days=1)).strftime("%Y-%m-%d")
    df = yf.download(TICKER, start=START, end=end_excl, auto_adjust=True, progress=False)
    return df["Close"].squeeze().dropna()


def returns(p):
    """r[t] = p[t] / p[t-1] - 1"""
    return p[1:] / p[:-1] - 1


def windows(x, start, end):
    """정답 인덱스 t ∈ [start, end): 입력 x[t-WINDOW:t], 정답 x[t] (정답 날짜 이후 값은 입력에 없음)."""
    ts = range(max(start, WINDOW), end)
    return np.array([x[t - WINDOW:t] for t in ts]), np.array([x[t] for t in ts])


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 32, batch_first=True)
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        h, _ = self.lstm(x.unsqueeze(-1))
        return self.out(h[:, -1]).squeeze(-1)


def fit(X_tr, y_tr, X_va, y_va, epochs=200, patience=20):
    """Validation loss가 가장 낮았던 시점의 모델을 반환 (조기 종료)."""
    torch.manual_seed(0)
    model = LSTM()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    X_tr, y_tr, X_va, y_va = map(t, (X_tr, y_tr, X_va, y_va))
    best, state, wait = 1e9, None, 0
    for _ in range(epochs):
        model.train()
        for i in torch.randperm(len(X_tr)).split(32):
            opt.zero_grad()
            nn.functional.mse_loss(model(X_tr[i]), y_tr[i]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va = nn.functional.mse_loss(model(X_va), y_va).item()
        if va < best:
            best, wait, state = va, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    return model


def run(model, X):
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).numpy()


def train():
    prices = download(TRAIN_END)
    p = prices.values.astype(np.float32)
    n = len(p)
    a, b = int(n * 0.7), int(n * 0.85)          # Train 70% / Validation 15% / 내부 Test 15% (모두 10월 이전)
    print(f"학습 데이터: {prices.index[0]:%Y-%m-%d} ~ {prices.index[-1]:%Y-%m-%d} ({n}거래일)")

    X_te, y_te = windows(p, b, n)
    yesterday = X_te[:, -1]
    mae = lambda pred: float(np.mean(np.abs(y_te - pred)))

    # v1: 가격 자체를 Train 최소~최대로 0~1 정규화해서 학습
    lo, hi = p[:a].min(), p[:a].max()
    s = (p - lo) / (hi - lo)
    v1 = fit(*windows(s, 0, a), *windows(s, a, b))
    v1_pred = run(v1, windows(s, b, n)[0]) * (hi - lo) + lo

    # v2: 수익률을 Train 표준편차로 나눠 학습  (r 배열은 p보다 1칸 짧으므로 인덱스를 1 당김)
    r = returns(p)
    sd = float(r[:a - 1].std())
    z = r / sd
    v2 = fit(*windows(z, 0, a - 1), *windows(z, a - 1, b - 1))
    v2_pred = yesterday * (1 + run(v2, windows(z, b - 1, n - 1)[0]) * sd)

    print(f"\n내부 Test ({len(y_te)}거래일, 10월 이전) MAE")
    print(f"  Naive (전날 종가 그대로)  ${mae(yesterday):.2f}")
    print(f"  v1 LSTM (가격)            ${mae(v1_pred):.2f}")
    print(f"  v2 LSTM (수익률)          ${mae(v2_pred):.2f}   ← 저장")

    os.makedirs("results", exist_ok=True)
    torch.save({"state": v2.state_dict(), "sd": sd}, MODEL_PATH)
    print(f"\n모델 저장: {MODEL_PATH}  (이제 python stock.py predict 2026-11-02)")


def predict(day):
    ckpt = torch.load(MODEL_PATH)
    model = LSTM()
    model.load_state_dict(ckpt["state"])
    model.eval()

    prices = download(day)
    target = pd.Timestamp(day)
    before = prices[prices.index < target]                    # 예측에는 그 날 '이전' 종가만 사용
    z = returns(before.values.astype(np.float32))[-WINDOW:] / ckpt["sd"]
    yesterday = float(before.iloc[-1])
    pred = yesterday * (1 + float(run(model, z[None])[0]) * ckpt["sd"])

    print(f"{day} GOOGL 예측 종가: ${pred:.2f}  (기준: {before.index[-1]:%Y-%m-%d} 종가 ${yesterday:.2f})")
    if target not in prices.index:
        print("이 날의 실제 종가가 아직 없습니다 (휴장일이거나 장 마감 전).")
        return
    actual = float(prices[target])
    err = pred - actual
    hit = np.sign(pred - yesterday) == np.sign(actual - yesterday)
    print(f"실제 종가: ${actual:.2f}  | 오차 ${err:+.2f} ({err / actual:+.2%}) | 방향(상승/하락) {'적중' if hit else '빗나감'}")

    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "predicted", "actual", "error", "error_pct", "direction_hit"])
        w.writerow([day, round(pred, 2), round(actual, 2), round(err, 2), round(err / actual * 100, 3), int(hit)])
    log = pd.read_csv(LOG_PATH).drop_duplicates("date", keep="last")
    print(f"누적 {len(log)}일: 평균 절대오차 ${log.error.abs().mean():.2f} ({log.error_pct.abs().mean():.2f}%), "
          f"방향 적중률 {log.direction_hit.mean():.0%}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "predict":
        predict(pd.Timestamp(sys.argv[2]).strftime("%Y-%m-%d"))   # 20261110, 2026-11-10 모두 가능
    else:
        train()
