package com.transreg.track_a

/**
 * Track A ResNet-18 기반 전이학습 모델 명세 및 파라미터 관리.
 *
 * 실험 구성:
 * 1. Linear Probing: Backbone 가중치 고정(Freeze) 후 최종 FC 분류기만 학습
 * 2. Fine-tuning: 전체 레이어 가중치 미세 조정 (End-to-End Fine-tuning)
 */
enum class TransferMode {
    LINEAR_PROBING,
    FINE_TUNING
}

data class ParameterCounts(
    val trainableParams: Long,
    val totalParams: Long,
    val trainableRatio: Double
)

class ResNet18TransferModel(
    val numClasses: Int = 2,
    val mode: TransferMode = TransferMode.LINEAR_PROBING,
    val pretrained: Boolean = true
) {
    // ResNet-18 백본(11,176,512개) + FC 레이어(512 * numClasses + numClasses)
    val totalParams: Long = 11_176_512L + (512L * numClasses + numClasses)

    val trainableParams: Long = when (mode) {
        TransferMode.LINEAR_PROBING -> (512L * numClasses + numClasses) // 2클래스 기준: 1,026 개
        TransferMode.FINE_TUNING -> totalParams // 11,177,538 개
    }

    fun getParameterCounts(): ParameterCounts {
        val ratio = (trainableParams.toDouble() / totalParams.toDouble()) * 100.0
        return ParameterCounts(trainableParams, totalParams, ratio)
    }
}
