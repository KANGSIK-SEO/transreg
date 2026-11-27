"""구글(GOOGL) 상승/하락 맞히기 — 강화학습(REINFORCE).

매일 반복:
  1) 행동: 과거 20일 수익률을 보고 '상승' 또는 '하락'을 고른다
  2) 보상: 실제 종가와 대조해서 맞으면 +1, 틀리면 -1
  3) 학습: 보상을 받은 행동의 확률을 올리고(+1), 벌점을 받은 행동의 확률을 내린다(-1)

  python stock_rl.py train              # 10월까지의 날들로 연습 + 10월 이전 시험 + 정책 저장
  python stock_rl.py day 2026-11-02     # 그 날 방향 예측 → 실제와 대조 → 보상으로 정책 업데이트

비교 기준: '항상 상승'이라고 찍기 (구글은 오른 날이 더 많아서 의외로 강하다)
"""

import csv
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from stock import TRAIN_END, WINDOW, download, returns

POLICY_PATH = "results/rl_policy.pt"
LOG_PATH = "results/rl_log.csv"
LR = 0.01
ENTROPY = 0.05                                  # 너무 확신(0%/100%)하지 않게 하는 보너스 크기


class Policy(nn.Module):
    """상태(과거 20일 수익률) → 상승할 확률."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WINDOW, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, state):
        return torch.sigmoid(self.net(state)).squeeze(-1)


def learn(policy, opt, state, action_up, reward):
    """REINFORCE: loss = -보상 × log π(행동 | 상태) - ENTROPY × (정책의 불확실성)."""
    p_up = policy(state)
    prob = p_up if action_up else 1 - p_up
    entropy = -(p_up * torch.log(p_up + 1e-8) + (1 - p_up) * torch.log(1 - p_up + 1e-8))
    loss = -reward * torch.log(prob + 1e-8) - ENTROPY * entropy
    opt.zero_grad()
    loss.backward()
    opt.step()


def states_and_moves(prices, sd):
    """각 날짜 t에 대해 (t 이전 20일 수익률 / sd, 그날 실제로 올랐는지)."""
    r = returns(prices.astype(np.float32))
    S = np.array([r[t - WINDOW:t] / sd for t in range(WINDOW, len(r))], dtype=np.float32)
    up = r[WINDOW:] > 0
    return torch.tensor(S), up


def train(epochs=5):
    torch.manual_seed(0)
    p = download(TRAIN_END).values
    n_days = len(p) - 1 - WINDOW                                # 행동을 고를 수 있는 날 수
    cut = int(n_days * 0.85)                                    # 앞 85%로 연습, 뒤 15%로 시험
    sd = float(returns(p)[: cut + WINDOW].std())                # 연습 구간 수익률로만 스케일 계산
    S, up = states_and_moves(p, sd)

    policy = Policy()
    opt = torch.optim.SGD(policy.parameters(), lr=LR)
    for _ in range(epochs):
        for t in range(cut):                                    # 하루씩 순서대로: 행동 → 보상 → 학습
            action_up = bool(torch.rand(()) < policy(S[t]).detach())  # 확률대로 골라 탐험
            reward = 1.0 if action_up == up[t] else -1.0
            learn(policy, opt, S[t], action_up, reward)

    with torch.no_grad():
        calls = (policy(S[cut:]) >= 0.5).numpy()
    print(f"10월 이전 시험 {len(calls)}일 방향 적중률: 강화학습 {np.mean(calls == up[cut:]):.1%} "
          f"| 항상 상승 {np.mean(up[cut:]):.1%}")
    os.makedirs("results", exist_ok=True)
    torch.save({"state": policy.state_dict(), "opt": opt.state_dict(), "sd": sd}, POLICY_PATH)
    print(f"정책 저장: {POLICY_PATH}  (이제 python stock_rl.py day 2026-11-02)")


def day(date):
    ckpt = torch.load(POLICY_PATH)
    policy = Policy()
    policy.load_state_dict(ckpt["state"])
    opt = torch.optim.SGD(policy.parameters(), lr=LR)
    opt.load_state_dict(ckpt["opt"])

    prices = download(date)
    target = pd.Timestamp(date)
    before = prices[prices.index < target].values               # 행동은 그 날 '이전' 종가만 보고 정한다
    state = torch.tensor(returns(before.astype(np.float32))[-WINDOW:] / ckpt["sd"])
    with torch.no_grad():
        p_up = float(policy(state))
    action_up = p_up >= 0.5
    print(f"{date} 강화학습 판단: {'상승' if action_up else '하락'} (상승 확률 {p_up:.0%})")

    if target not in prices.index:
        print("실제 종가가 아직 없어 보상을 줄 수 없습니다.")
        return
    log = pd.read_csv(LOG_PATH) if os.path.exists(LOG_PATH) else pd.DataFrame(columns=["date"])
    if len(log) and date <= log.date.max():
        print(f"이미 {log.date.max()}까지 학습했습니다. 같은 날이나 과거 날짜로 다시 학습하지 않습니다.")
        return

    actually_up = float(prices[target]) > float(before[-1])
    reward = 1.0 if action_up == actually_up else -1.0
    learn(policy, opt, state, action_up, reward)
    with torch.no_grad():
        p_after = float(policy(state))
    torch.save({"state": policy.state_dict(), "opt": opt.state_dict(), "sd": ckpt["sd"]}, POLICY_PATH)
    print(f"실제: {'상승' if actually_up else '하락'} → 보상 {reward:+.0f} → 같은 상황의 상승 확률 {p_up:.0%} → {p_after:.0%}")

    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "rl_up", "actual_up", "reward"])
        w.writerow([date, int(action_up), int(actually_up), int(reward)])
    log = pd.read_csv(LOG_PATH)
    print(f"누적 {len(log)}일: 강화학습 적중률 {(log.reward > 0).mean():.0%} | 항상 상승 {log.actual_up.mean():.0%}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "day":
        day(pd.Timestamp(sys.argv[2]).strftime("%Y-%m-%d"))       # 20261110, 2026-11-10 모두 가능
    else:
        train()
