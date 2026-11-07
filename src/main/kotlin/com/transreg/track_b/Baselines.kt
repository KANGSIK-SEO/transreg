package com.transreg.track_b

import org.apache.commons.math3.stat.regression.OLSMultipleLinearRegression

/**
 * Track B 시계열 베이스라인 모델 인터페이스 및 구현체.
 *
 * 공정 비교 원칙:
 * - 모든 모델은 동일한 Test 구간에서 동일한 조건으로 평가됩니다.
 * - 딥러닝 모델 학습 전에 먼저 구현되어 기준 성능(Baseline)을 제공합니다.
 */
interface TimeSeriesBaseline {
    val name: String
    fun predict(X: Array<DoubleArray>): DoubleArray
}

/** Naive Forecast: 바로 직전 시점 값을 그대로 예측. ŷ(t) = y(t-1) */
class NaiveForecastBaseline : TimeSeriesBaseline {
    override val name: String = "Naive Forecast"

    override fun predict(X: Array<DoubleArray>): DoubleArray {
        return DoubleArray(X.size) { i ->
            val row = X[i]
            require(row.isNotEmpty()) { "샘플 윈도우가 비어있을 수 없습니다." }
            row.last()
        }
    }
}

/** 단순 이동평균 (Simple Moving Average, SMA). ŷ(t) = (1/n) * Σ y(t-i) */
class SMABaseline(val window: Int = 20) : TimeSeriesBaseline {
    override val name: String = "SMA($window)"

    override fun predict(X: Array<DoubleArray>): DoubleArray {
        return DoubleArray(X.size) { i ->
            val row = X[i]
            require(row.size >= window) { "윈도우 크기(${row.size})가 SMA window($window)보다 작습니다." }
            var sum = 0.0
            val startIdx = row.size - window
            for (j in startIdx until row.size) {
                sum += row[j]
            }
            sum / window
        }
    }
}

/**
 * 지수 이동평균 (Exponential Moving Average, EMA).
 * ŷ(t) = α * y(t-1) + (1-α) * ŷ(t-1)
 */
class EMABaseline(val alpha: Double = 0.3) : TimeSeriesBaseline {
    init {
        require(alpha > 0.0 && alpha <= 1.0) { "alpha는 (0, 1] 범위여야 합니다." }
    }

    override val name: String = "EMA(alpha=$alpha)"

    override fun predict(X: Array<DoubleArray>): DoubleArray {
        return DoubleArray(X.size) { i ->
            val row = X[i]
            require(row.isNotEmpty()) { "샘플 윈도우가 비어있을 수 없습니다." }
            var ema = row[0]
            for (j in 1 until row.size) {
                ema = alpha * row[j] + (1.0 - alpha) * ema
            }
            ema
        }
    }
}

/** 지연값(Lag Feature) 기반 선형 회귀 베이스라인 (OLS) */
class LinearRegressionBaseline : TimeSeriesBaseline {
    override val name: String = "Linear Regression (Lag)"
    private var beta: DoubleArray? = null // [intercept, beta_1, ..., beta_p]

    fun fit(XTrain: Array<DoubleArray>, yTrain: DoubleArray) {
        require(XTrain.size == yTrain.size) { "XTrain과 yTrain의 크기가 일치해야 합니다." }
        val regression = OLSMultipleLinearRegression()
        regression.newSampleData(yTrain, XTrain)
        this.beta = regression.estimateRegressionParameters()
    }

    override fun predict(X: Array<DoubleArray>): DoubleArray {
        val b = checkNotNull(beta) { "모델이 학습되지 않았습니다. fit()을 먼저 호출하세요." }
        return DoubleArray(X.size) { i ->
            val row = X[i]
            var pred = b[0] // intercept
            for (j in row.indices) {
                pred += b[j + 1] * row[j]
            }
            pred
        }
    }
}
