package com.transreg

import com.transreg.track_b.EMABaseline
import com.transreg.track_b.LinearRegressionBaseline
import com.transreg.track_b.NaiveForecastBaseline
import com.transreg.track_b.SMABaseline
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class BaselinesTest {

    @Test
    fun testNaiveForecast() {
        val model = NaiveForecastBaseline()
        val X = arrayOf(
            doubleArrayOf(1.0, 2.0, 3.0, 4.0),
            doubleArrayOf(10.0, 20.0, 30.0, 40.0)
        )
        val preds = model.predict(X)
        assertEquals(4.0, preds[0], 1e-6)
        assertEquals(40.0, preds[1], 1e-6)
    }

    @Test
    fun testSmaBaseline() {
        val model = SMABaseline(window = 3)
        val X = arrayOf(
            doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0)
        )
        // window=3 takes [3, 4, 5] -> mean is 4.0
        val preds = model.predict(X)
        assertEquals(4.0, preds[0], 1e-6)
    }

    @Test
    fun testEmaBaseline() {
        val model = EMABaseline(alpha = 0.5)
        // sequence: 10.0, 20.0
        // step 0: ema = 10.0
        // step 1: ema = 0.5 * 20.0 + 0.5 * 10.0 = 15.0
        val X = arrayOf(
            doubleArrayOf(10.0, 20.0)
        )
        val preds = model.predict(X)
        assertEquals(15.0, preds[0], 1e-6)
    }

    @Test
    fun testLinearRegressionBaseline() {
        val model = LinearRegressionBaseline()
        // Simple linear pattern y = x2 + 1 = 2nd feature + 1
        val XTrain = arrayOf(
            doubleArrayOf(1.0, 2.0),
            doubleArrayOf(2.0, 3.0),
            doubleArrayOf(3.0, 4.0),
            doubleArrayOf(4.0, 5.0)
        )
        val yTrain = doubleArrayOf(3.0, 4.0, 5.0, 6.0)
        model.fit(XTrain, yTrain)

        val XTest = arrayOf(
            doubleArrayOf(5.0, 6.0)
        )
        val preds = model.predict(XTest)
        assertEquals(7.0, preds[0], 1e-3)
    }
}
