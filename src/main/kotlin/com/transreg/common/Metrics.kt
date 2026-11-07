package com.transreg.common

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * 공통 평가 지표 모듈 (Common Evaluation Metrics).
 *
 * 모든 지표 계산에서 용어는 Train, Validation, Test를 엄격히 준수합니다.
 */
object Metrics {

    /** Mean Absolute Error (MAE) 계산 */
    fun calculateMae(yTrue: DoubleArray, yPred: DoubleArray): Double {
        require(yTrue.size == yPred.size) { "yTrue와 yPred의 크기가 일치해야 합니다." }
        require(yTrue.isNotEmpty()) { "배열이 비어있을 수 없습니다." }
        var sum = 0.0
        for (i in yTrue.indices) {
            sum += abs(yTrue[i] - yPred[i])
        }
        return sum / yTrue.size
    }

    /** Root Mean Squared Error (RMSE) 계산 */
    fun calculateRmse(yTrue: DoubleArray, yPred: DoubleArray): Double {
        require(yTrue.size == yPred.size) { "yTrue와 yPred의 크기가 일치해야 합니다." }
        require(yTrue.isNotEmpty()) { "배열이 비어있을 수 없습니다." }
        var sumSq = 0.0
        for (i in yTrue.indices) {
            val diff = yTrue[i] - yPred[i]
            sumSq += diff * diff
        }
        return sqrt(sumSq / yTrue.size)
    }

    /** Mean Absolute Percentage Error (MAPE, %) 계산 */
    fun calculateMape(yTrue: DoubleArray, yPred: DoubleArray, epsilon: Double = 1e-8): Double {
        require(yTrue.size == yPred.size) { "yTrue와 yPred의 크기가 일치해야 합니다." }
        require(yTrue.isNotEmpty()) { "배열이 비어있을 수 없습니다." }
        var sum = 0.0
        for (i in yTrue.indices) {
            val denom = if (abs(yTrue[i]) < epsilon) epsilon else abs(yTrue[i])
            sum += abs((yTrue[i] - yPred[i]) / denom)
        }
        return (sum / yTrue.size) * 100.0
    }

    /** 회귀 평가 지표 일괄 계산 (MAE, RMSE, MAPE) */
    fun evaluateRegressionMetrics(yTrue: DoubleArray, yPred: DoubleArray): Map<String, Double> {
        return mapOf(
            "MAE" to calculateMae(yTrue, yPred),
            "RMSE" to calculateRmse(yTrue, yPred),
            "MAPE" to calculateMape(yTrue, yPred)
        )
    }

    /**
     * 베이스라인 대비 성능 개선율(%) 계산 (오차 지표 기준, 낮을수록 우수).
     *
     * Improvement (%) = ((Baseline - Model) / Baseline) * 100
     */
    fun calculateRelativeImprovement(baselineScore: Double, modelScore: Double): Double {
        if (baselineScore == 0.0) return 0.0
        return ((baselineScore - modelScore) / baselineScore) * 100.0
    }
}
