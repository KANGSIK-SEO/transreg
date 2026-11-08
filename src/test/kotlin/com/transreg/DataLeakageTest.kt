package com.transreg

import com.transreg.track_b.TimeSeriesDataLoader
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File

class DataLeakageTest {

    private val repoRoot = File("/Users/kangsikseo/transreg")
    private val cacheFile = if (File(repoRoot, "track_b/data/AAPL_3y_daily.csv").exists()) {
        File(repoRoot, "track_b/data/AAPL_3y_daily.csv")
    } else {
        File(repoRoot, "data/cache/AAPL_3y_daily.csv")
    }
    private val dataLoader = TimeSeriesDataLoader(
        cachePath = cacheFile.absolutePath,
        windowSize = 20
    )

    @Test
    fun testChronologicalSplitIntegrity() {
        val rawList = dataLoader.loadRawData()
        val (train, valList, test) = dataLoader.splitDataChronological(rawList)

        // 1. 길이 검증
        assertEquals(rawList.size, train.size + valList.size + test.size)

        // 2. 시간 순서 검증 (Train 최신 날짜 < Validation 가장 오래된 날짜 < Test 가장 오래된 날짜)
        val trainMaxDate = train.maxOf { it.date }
        val valMinDate = valList.minOf { it.date }
        val valMaxDate = valList.maxOf { it.date }
        val testMinDate = test.minOf { it.date }

        assertTrue(trainMaxDate < valMinDate, "Train과 Validation 순서가 뒤섞였습니다.")
        assertTrue(valMaxDate < testMinDate, "Validation과 Test 순서가 뒤섞였습니다.")
    }

    @Test
    fun testScalerFitTrainOnly() {
        val datasets = dataLoader.prepareDatasets()
        val scaler = datasets.scaler
        val trainRaw = datasets.trainRaw
        val testRaw = datasets.testRaw

        // Scaler의 min, max가 오직 trainRaw의 min, max와 일치해야 함
        val expectedMin = trainRaw.minOrNull() ?: 0.0
        val expectedMax = trainRaw.maxOrNull() ?: 1.0

        assertEquals(expectedMin, scaler.dataMin, 1e-5)
        assertEquals(expectedMax, scaler.dataMax, 1e-5)

        // 만약 testRaw에 trainRaw보다 크거나 작은 값이 있어도 scaler min/max에 반영되지 않아야 함
        val fullMin = minOf(expectedMin, testRaw.minOrNull() ?: expectedMin)
        val fullMax = maxOf(expectedMax, testRaw.maxOrNull() ?: expectedMax)

        if (fullMin < expectedMin || fullMax > expectedMax) {
            assertTrue(scaler.dataMin != fullMin || scaler.dataMax != fullMax)
        }
    }

    @Test
    fun testNoLookAheadBiasInWindows() {
        val series = DoubleArray(100) { it.toDouble() }
        val (X, y) = dataLoader.createSlidingWindows(series)

        for (i in X.indices) {
            // 입력 윈도우 X[i]의 마지막 원소 바로 다음 값이 y[i]여야 함
            assertEquals(y[i] - 1.0, X[i].last(), 1e-6)
            // y[i]는 X[i] 안에 절대 포함되어선 안 됨
            assertFalse(X[i].any { it == y[i] }, "미래 시점 y[i]가 과거 윈도우 X[i]에 포함되었습니다.")
        }
    }
}
