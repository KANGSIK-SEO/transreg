package com.transreg.common

import org.knowm.xchart.BitmapEncoder
import org.knowm.xchart.CategoryChartBuilder
import org.knowm.xchart.XYChartBuilder
import org.knowm.xchart.style.Styler
import java.awt.Color
import java.awt.Font
import java.awt.Graphics2D
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO

/**
 * 필수 실험 결과 시각화 모듈 (Kotlin 포팅).
 *
 * 1. Train/Validation Loss 곡선 (Loss Curves)
 * 2. 예측 vs 실제 그래프 (Time Series Prediction vs Actual)
 * 3. 베이스라인 비교 막대그래프 (Baseline Comparison Bar Plot)
 * 4. 오분류 이미지 갤러리 (Error Analysis Gallery)
 */
object Visualizer {

    fun plotTrainValLossCurves(
        trainLossA: List<Double>,
        valLossA: List<Double>,
        savePath: String = "reports/figures/train_val_loss_curves.png"
    ) {
        val file = File(savePath)
        file.parentFile?.mkdirs()

        val chart = XYChartBuilder()
            .width(800)
            .height(500)
            .title("Track A (Transfer Learning) Loss Curve")
            .xAxisTitle("Epoch")
            .yAxisTitle("Cross Entropy Loss")
            .build()

        chart.styler.legendPosition = Styler.LegendPosition.InsideNE
        chart.styler.isPlotGridLinesVisible = true

        val epochs = (1..trainLossA.size).map { it.toDouble() }
        chart.addSeries("Train Loss", epochs, trainLossA)
        chart.addSeries("Validation Loss", epochs, valLossA)

        BitmapEncoder.saveBitmap(chart, file.absolutePath.removeSuffix(".png"), BitmapEncoder.BitmapFormat.PNG)
    }

    fun plotTimeseriesPredictionVsActual(
        actualPrices: DoubleArray,
        predictedPrices: DoubleArray,
        modelName: String = "LSTM",
        savePath: String = "reports/figures/timeseries_prediction_vs_actual.png"
    ) {
        val file = File(savePath)
        file.parentFile?.mkdirs()

        val chart = XYChartBuilder()
            .width(900)
            .height(500)
            .title("Track B: Time Series Stock Price Prediction vs Actual ($modelName)")
            .xAxisTitle("Test Timeline (Trading Days)")
            .yAxisTitle("Stock Price (USD)")
            .build()

        chart.styler.legendPosition = Styler.LegendPosition.InsideNW
        chart.styler.isPlotGridLinesVisible = true

        val xData = (actualPrices.indices).map { it.toDouble() }
        val actualList = actualPrices.toList()
        val predList = predictedPrices.toList()

        chart.addSeries("Actual Price ($)", xData, actualList)
        chart.addSeries("Predicted Price ($modelName)", xData, predList)

        BitmapEncoder.saveBitmap(chart, file.absolutePath.removeSuffix(".png"), BitmapEncoder.BitmapFormat.PNG)
    }

    fun plotBaselineComparisonBarplot(
        comparisonMap: Map<String, Map<String, Double>>,
        savePath: String = "reports/figures/baseline_comparison_barplot.png"
    ) {
        val file = File(savePath)
        file.parentFile?.mkdirs()

        val modelNames = comparisonMap.keys.toList()
        val maeValues = modelNames.map { comparisonMap[it]!!["MAE"]!! }
        val rmseValues = modelNames.map { comparisonMap[it]!!["RMSE"]!! }

        val chart = CategoryChartBuilder()
            .width(1000)
            .height(550)
            .title("Track B: Baseline vs Deep Learning Models Performance Comparison")
            .xAxisTitle("Model Name")
            .yAxisTitle("Error Metric (USD, Lower is Better)")
            .build()

        chart.styler.legendPosition = Styler.LegendPosition.InsideNE
        chart.styler.isPlotGridLinesVisible = true
        chart.styler.xAxisLabelRotation = 25

        chart.addSeries("MAE ($)", modelNames, maeValues)
        chart.addSeries("RMSE ($)", modelNames, rmseValues)

        BitmapEncoder.saveBitmap(chart, file.absolutePath.removeSuffix(".png"), BitmapEncoder.BitmapFormat.PNG)
    }

    fun plotErrorAnalysisGallery(
        items: List<Map<String, String>>,
        savePath: String = "reports/figures/error_analysis_gallery.png"
    ) {
        val file = File(savePath)
        file.parentFile?.mkdirs()

        val width = 1200
        val height = 800
        val image = BufferedImage(width, height, BufferedImage.TYPE_INT_RGB)
        val g: Graphics2D = image.createGraphics()

        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON)
        g.color = Color.WHITE
        g.fillRect(0, 0, width, height)

        g.color = Color.DARK_GRAY
        g.font = Font("SansSerif", Font.BOLD, 22)
        g.drawString("Track A: Misclassified Images Gallery by Failure Tag (Kotlin Pipeline)", 40, 45)

        val cols = 4
        val rows = 3
        val cardW = 260
        val cardH = 210
        val startX = 40
        val startY = 80

        val displayItems = items.take(12)
        for ((idx, item) in displayItems.withIndex()) {
            val r = idx / cols
            val c = idx % cols
            val x = startX + c * (cardW + 30)
            val y = startY + r * (cardH + 30)

            // 카드 배경
            g.color = Color(245, 245, 248)
            g.fillRoundRect(x, y, cardW, cardH, 12, 12)
            g.color = Color(210, 215, 225)
            g.drawRoundRect(x, y, cardW, cardH, 12, 12)

            // 이미지 더미 썸네일 박스
            g.color = Color(220, 225, 235)
            g.fillRoundRect(x + 15, y + 15, cardW - 30, 110, 8, 8)
            g.color = Color.GRAY
            g.font = Font("SansSerif", Font.PLAIN, 12)
            g.drawString(item["sample_id"] ?: "Sample", x + 25, y + 70)

            // 텍스트 정보
            g.color = Color(160, 20, 20)
            g.font = Font("SansSerif", Font.BOLD, 12)
            g.drawString("True: ${item["true_class"]}", x + 15, y + 145)
            g.drawString("Pred: ${item["pred_class"]} (${item["confidence"]})", x + 15, y + 165)

            g.color = Color(50, 70, 120)
            g.font = Font("SansSerif", Font.PLAIN, 11)
            val tag = item["tag"] ?: ""
            val shortTag = if (tag.length > 20) tag.substring(0, 18) + ".." else tag
            g.drawString("[$shortTag]", x + 15, y + 185)
        }

        g.dispose()
        ImageIO.write(image, "png", file)
    }
}
