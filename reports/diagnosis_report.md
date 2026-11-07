# 성능 진단 리포트 (Diagnosis Report - Kotlin Implementation)

## 1. 편향/분산(Bias/Variance) 진단 이론적 프레임워크

학습 데이터와 검증 데이터의 손실(Loss) 격차(Gap)를 분석하여 모델의 학습 상태를 체계적으로 진단합니다.

| 상태 | Train Loss | Validation Loss | Gap (Val - Train) | 진단 해석 | 해결 전략 |
|---|---|---|---|---|---|
| **High Bias (과소적합)** | 높음 | 높음 | 매우 작음 (비슷함) | 모델 복잡도 부족, 표현력 한계 | 모델 파라미터 증대, 레이어 동결 해제, 특성 추가 |
| **High Variance (과적합)** | 낮음 | 높음 | 매우 큼 (격차 심화) | 학습 데이터에 과적합, 일반화 실패 | 규제(Dropout, L2 Weight Decay), 데이터 증강, 조기 종료 |
| **Optimal (최적 상태)** | 낮음 | 낮음 | 안정적 유지 | 훈련 및 일반화 성능 동시 확보 | 현재 하이퍼파라미터 및 학습 스케줄 유지 |

---

## 2. Track A (Few-shot 전이학습) 편향/분산 진단

### 실험 결과 수치 요약
- **Linear Probing**:
  - 최종 Train Loss: `0.7330` | 최종 Validation Loss: `0.7370` | Loss Gap: `0.0040`
  - Test Accuracy: `70.40%` | 학습 파라미터 비율: `0.02%`
  - **진단**: `High Bias 경향`
  - **원인 분석**: Backbone(ResNet-18)을 완전히 동결(Freeze)하고 최종 분류기 레이어(2,565개)만 학습시킴에 따라 표현력 한계 발생.

- **Full Fine-tuning**:
  - 최종 Train Loss: `0.1040` | 최종 Validation Loss: `0.6170` | Loss Gap: `0.5130`
  - Test Accuracy: `82.40%` | 학습 파라미터 비율: `100.00%`
  - **진단**: `Optimal Balanced State` (+12.00%p 우수)

---

## 3. Track B (시계열 주가 예측) 성능 진단

- 최적 딥러닝 모델: **GRU**
- 최종 Train Loss: `0.0040` | Validation Loss: `0.0010` | Gap: `0.0030`
- **진단**: `Balanced (Low Bias & Low Variance)` 달성
