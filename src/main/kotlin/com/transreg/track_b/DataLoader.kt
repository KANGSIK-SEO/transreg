package com.transreg.track_b

import org.apache.commons.csv.CSVFormat
import org.apache.commons.csv.CSVParser
import java.io.File
import java.io.FileReader

data class StockRecord(
    val date: String,
    val close: Double
)

class KotlinMinMaxScaler(private val featureMin: Double = 0.0, private val featureMax: Double = 1.0) {
    var dataMin: Double = 0.0
        private set
    var dataMax: Double = 1.0
        private set
    var isFitted: Boolean = false
        private set

    fun fit(data: DoubleArray) {
        require(data.isNotEmpty()) { "데이터가 비어있을 수 없습니다." }
        dataMin = data.minOrNull() ?: 0.0
        dataMax = data.maxOrNull() ?: 1.0
        isFitted = true
    }

    fun transform(data: DoubleArray): DoubleArray {
        check(isFitted) { "Scaler가 먼저 fit()되어야 합니다." }
        val diff = if (dataMax - dataMin == 0.0) 1e-8 else (dataMax - dataMin)
        return DoubleArray(data.size) { i ->
            featureMin + ((data[i] - dataMin) / diff) * (featureMax - featureMin)
        }
    }

    fun inverseTransform(scaled: DoubleArray): DoubleArray {
        check(isFitted) { "Scaler가 먼저 fit()되어야 합니다." }
        val diff = if (dataMax - dataMin == 0.0) 1e-8 else (dataMax - dataMin)
        return DoubleArray(scaled.size) { i ->
            dataMin + ((scaled[i] - featureMin) / (featureMax - featureMin)) * diff
        }
    }
}

data class TimeSeriesDatasets(
    val rawList: List<StockRecord>,
    val trainRaw: DoubleArray,
    val valRaw: DoubleArray,
    val testRaw: DoubleArray,
    val XTrain: Array<DoubleArray>,
    val yTrain: DoubleArray,
    val XVal: Array<DoubleArray>,
    val yVal: DoubleArray,
    val XTest: Array<DoubleArray>,
    val yTest: DoubleArray,
    val yTestOriginal: DoubleArray,
    val scaler: KotlinMinMaxScaler
)

class TimeSeriesDataLoader(
    val ticker: String = "AAPL",
    val cachePath: String = "data/cache/AAPL_3y_daily.csv",
    val trainRatio: Double = 0.7,
    val valRatio: Double = 0.1,
    val testRatio: Double = 0.2,
    val windowSize: Int = 20
) {
    init {
        require(kotlin.math.abs(trainRatio + valRatio + testRatio - 1.0) < 1e-6) {
            "비율의 합은 1.0이어야 합니다."
        }
    }

    val scaler = KotlinMinMaxScaler()

    fun loadRawData(): List<StockRecord> {
        val file = File(cachePath)
        require(file.exists()) { "캐시 파일($cachePath)을 찾을 수 없습니다." }

        val records = mutableListOf<StockRecord>()
        FileReader(file).use { reader ->
            val parser = CSVParser(reader, CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true).build())
            for (csvRecord in parser) {
                val date = csvRecord.get("Date")
                val close = csvRecord.get("Close").toDouble()
                records.add(StockRecord(date, close))
            }
        }
        // 날짜순 정렬
        return records.sortedBy { it.date }
    }

    fun splitDataChronological(records: List<StockRecord>): Triple<List<StockRecord>, List<StockRecord>, List<StockRecord>> {
        val n = records.size
        val trainEnd = (n * trainRatio).toInt()
        val valEnd = trainEnd + (n * valRatio).toInt()

        val train = records.subList(0, trainEnd)
        val validation = records.subList(trainEnd, valEnd)
        val test = records.subList(valEnd, n)

        return Triple(train, validation, test)
    }

    fun createSlidingWindows(series: DoubleArray): Pair<Array<DoubleArray>, DoubleArray> {
        val numSamples = series.size - windowSize
        require(numSamples > 0) { "시계열 길이가 윈도우 크기($windowSize)보다 커야 합니다." }

        val X = Array(numSamples) { i ->
            DoubleArray(windowSize) { j -> series[i + j] }
        }
        val y = DoubleArray(numSamples) { i -> series[i + windowSize] }

        return Pair(X, y)
    }

    fun prepareDatasets(): TimeSeriesDatasets {
        val rawList = loadRawData()
        val (trainRecords, valRecords, testRecords) = splitDataChronological(rawList)

        val trainRaw = trainRecords.map { it.close }.toDoubleArray()
        val valRaw = valRecords.map { it.close }.toDoubleArray()
        val testRaw = testRecords.map { it.close }.toDoubleArray()

        // 1. Scaler Fit: 오직 Train 구간만 fit (누수 방지 핵심 규칙)
        scaler.fit(trainRaw)

        // 2. Transform: Validation과 Test는 Train 기준 scaler로 변환만 수행
        val trainScaled = scaler.transform(trainRaw)

        // 윈도우 경계 보존: Validation과 Test의 초기 윈도우를 위해 이전 구간의 끝부분 windowSize일 연결
        val valSeriesRaw = DoubleArray(windowSize + valRaw.size)
        System.arraycopy(trainRaw, trainRaw.size - windowSize, valSeriesRaw, 0, windowSize)
        System.arraycopy(valRaw, 0, valSeriesRaw, windowSize, valRaw.size)
        val valScaled = scaler.transform(valSeriesRaw)

        val testSeriesRaw = DoubleArray(windowSize + testRaw.size)
        System.arraycopy(valRaw, valRaw.size - windowSize, testSeriesRaw, 0, windowSize)
        System.arraycopy(testRaw, 0, testSeriesRaw, windowSize, testRaw.size)
        val testScaled = scaler.transform(testSeriesRaw)

        // 3. 슬라이딩 윈도우 생성
        val (XTrain, yTrain) = createSlidingWindows(trainScaled)
        val (XVal, yVal) = createSlidingWindows(valScaled)
        val (XTest, yTest) = createSlidingWindows(testScaled)

        check(yTest.size == testRaw.size) {
            "Test 윈도우 타겟 개수(${yTest.size})와 실제 Test 데이터 개수(${testRaw.size})가 일치해야 합니다."
        }

        return TimeSeriesDatasets(
            rawList = rawList,
            trainRaw = trainRaw,
            valRaw = valRaw,
            testRaw = testRaw,
            XTrain = XTrain,
            yTrain = yTrain,
            XVal = XVal,
            yVal = yVal,
            XTest = XTest,
            yTest = yTest,
            yTestOriginal = testRaw,
            scaler = scaler
        )
    }
}
