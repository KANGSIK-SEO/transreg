package com.transreg

import com.transreg.common.Metrics
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import kotlin.math.sqrt

class MetricsTest {

    @Test
    fun testCalculateMae() {
        val yTrue = doubleArrayOf(10.0, 20.0, 30.0)
        val yPred = doubleArrayOf(12.0, 18.0, 33.0)
        // abs diff: 2, 2, 3 -> mean = 7/3 = 2.33333333...
        val mae = Metrics.calculateMae(yTrue, yPred)
        assertEquals(7.0 / 3.0, mae, 1e-4)
    }

    @Test
    fun testCalculateRmse() {
        val yTrue = doubleArrayOf(10.0, 20.0, 30.0)
        val yPred = doubleArrayOf(12.0, 18.0, 33.0)
        // squared diff: 4, 4, 9 -> mean = 17/3 -> sqrt = 2.380476...
        val rmse = Metrics.calculateRmse(yTrue, yPred)
        assertEquals(sqrt(17.0 / 3.0), rmse, 1e-4)
    }

    @Test
    fun testCalculateMape() {
        val yTrue = doubleArrayOf(100.0, 200.0)
        val yPred = doubleArrayOf(110.0, 190.0)
        // percentage diff: 10/100=0.10, 10/200=0.05 -> mean = 0.075 -> 7.5%
        val mape = Metrics.calculateMape(yTrue, yPred)
        assertEquals(7.5, mape, 1e-4)
    }

    @Test
    fun testCalculateRelativeImprovement() {
        // baseline MAE = 10.0, model MAE = 8.0 -> 20% improvement
        val impPositive = Metrics.calculateRelativeImprovement(10.0, 8.0)
        assertEquals(20.0, impPositive, 1e-4)

        // baseline MAE = 10.0, model MAE = 12.0 -> -20% (degraded)
        val impNegative = Metrics.calculateRelativeImprovement(10.0, 12.0)
        assertEquals(-20.0, impNegative, 1e-4)
    }

    @Test
    fun testEvaluateRegressionMetrics() {
        val yTrue = doubleArrayOf(10.0, 20.0)
        val yPred = doubleArrayOf(10.0, 20.0)
        val res = Metrics.evaluateRegressionMetrics(yTrue, yPred)
        assertEquals(0.0, res["MAE"]!!, 1e-6)
        assertEquals(0.0, res["RMSE"]!!, 1e-6)
        assertEquals(0.0, res["MAPE"]!!, 1e-6)
    }
}
