"""누수 방지·Few-shot 규칙 검사 (인터넷 없이 실행)."""
import numpy as np

import cat_dog
import stock


def test_returns():
    assert np.allclose(stock.returns(np.array([100.0, 110.0, 99.0])), [0.1, -0.1])


def test_window_inputs_never_contain_the_answer_day():
    series = np.arange(100.0)
    X, y = stock.windows(series, 30, 40)
    assert (X[:, -1] == y - 1).all()       # 입력의 마지막 = 정답 전날
    assert (X.max(axis=1) < y).all()       # 정답 이후 값은 입력에 없음
    assert y.min() == 30 and y.max() == 39  # 정답은 요청한 구간 안


def test_training_period_ends_before_november():
    assert stock.TRAIN_END < "2026-11-01"


def test_few_shot_split_has_no_overlap():
    targets = [cat_dog.CAT] * 50 + [cat_dog.DOG] * 50 + [0] * 50
    tr, va = cat_dog.pick(targets, [cat_dog.N_TRAIN, cat_dog.N_VALIDATION])
    assert cat_dog.N_TRAIN < 50
    assert len(tr) == 60 and len(va) == 20 and not set(tr) & set(va)


def test_rl_states_use_only_past_returns():
    import stock_rl
    prices = np.array([100.0 * 1.01 ** i for i in range(40)])
    S, up = stock_rl.states_and_moves(prices, sd=1.0)
    r = stock.returns(prices)
    assert len(S) == len(up) == len(r) - stock.WINDOW
    assert np.allclose(S[0].numpy(), r[:stock.WINDOW])   # 첫 행동은 그 이전 20일 수익률만 본다
    assert up.all()
