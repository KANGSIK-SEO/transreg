package com.transreg

import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File

class ReadmeSyncTest {

    private val repoRoot = File("/Users/kangsikseo/transreg")
    private val readmeFile = File(repoRoot, "README.md")
    private val trackAJson = File(repoRoot, "reports/track_a_results.json")
    private val trackBJson = File(repoRoot, "reports/track_b_results.json")
    private val reportsDir = File(repoRoot, "reports")
    private val figuresDir = File(repoRoot, "reports/figures")

    @Test
    fun testReadmeTrackAMetricsSync() {
        val readmeContent = readmeFile.readText()
        val gson = Gson()
        val type = object : TypeToken<Map<String, Any>>() {}.type
        val trackAData: Map<String, Any> = gson.fromJson(trackAJson.readText(), type)

        @Suppress("UNCHECKED_CAST")
        val lp = trackAData["linear_probing"] as Map<String, Any>
        @Suppress("UNCHECKED_CAST")
        val ft = trackAData["fine_tuning"] as Map<String, Any>

        val lpAcc = (lp["test_acc"] as Double) * 100
        val ftAcc = (ft["test_acc"] as Double) * 100
        val lpTrainable = (lp["trainable_params"] as Number).toLong()
        val totalParams = (lp["total_params"] as Number).toLong()

        val lpAccStr = String.format("%.2f%%", lpAcc)
        val ftAccStr = String.format("%.2f%%", ftAcc)
        val lpTrainableStr = String.format("%,d", lpTrainable)
        val totalParamsStr = String.format("%,d", totalParams)

        assertTrue(readmeContent.contains(lpAccStr), "README에 Linear Probing 정확도 $lpAccStr 미일치")
        assertTrue(readmeContent.contains(ftAccStr), "README에 Fine-tuning 정확도 $ftAccStr 미일치")
        assertTrue(readmeContent.contains(lpTrainableStr), "README에 학습 가능 파라미터 수 $lpTrainableStr 미일치")
        assertTrue(readmeContent.contains(totalParamsStr), "README에 전체 파라미터 수 $totalParamsStr 미일치")
    }

    @Test
    fun testReadmeTrackBMetricsSync() {
        val readmeContent = readmeFile.readText()
        val gson = Gson()
        val type = object : TypeToken<Map<String, Any>>() {}.type
        val trackBData: Map<String, Any> = gson.fromJson(trackBJson.readText(), type)

        @Suppress("UNCHECKED_CAST")
        val comparison = trackBData["comparison"] as Map<String, Map<String, Double>>

        for ((modelName, metrics) in comparison) {
            val maeStr = String.format("$%.2f", metrics["MAE"]!!)
            val rmseStr = String.format("$%.2f", metrics["RMSE"]!!)
            assertTrue(readmeContent.contains(maeStr), "README에 $modelName 의 MAE ($maeStr) 표기 누락 또는 불일치")
            assertTrue(readmeContent.contains(rmseStr), "README에 $modelName 의 RMSE ($rmseStr) 표기 누락 또는 불일치")
        }
    }

    @Test
    fun testReadmeErrorAnalysisCountSync() {
        val readmeContent = readmeFile.readText()
        val gson = Gson()
        val type = object : TypeToken<Map<String, Any>>() {}.type
        val trackAData: Map<String, Any> = gson.fromJson(trackAJson.readText(), type)

        @Suppress("UNCHECKED_CAST")
        val errorAnalysis = trackAData["error_analysis"] as Map<String, Any>
        val misclassifiedCount = (errorAnalysis["total_misclassified"] as Number).toInt()

        assertTrue(misclassifiedCount >= 30, "과제 요구사항 위반: 최소 30건 이상이어야 하나 $misclassifiedCount 건임")
        val countMatches = readmeContent.contains("${misclassifiedCount}건") || readmeContent.contains("$misclassifiedCount 건")
        assertTrue(countMatches, "README에 오차 분석 건수(${misclassifiedCount}건) 표기 미일치")
    }

    @Test
    fun testRequiredArtifactsAndFiguresExist() {
        val requiredReports = listOf(
            "diagnosis_report.md",
            "error_analysis_table.md",
            "baseline_comparison_report.md",
            "data_leakage_evidence.md"
        )
        for (r in requiredReports) {
            val file = File(reportsDir, r)
            assertTrue(file.exists(), "필수 리포트 파일 누락: $r")
            assertTrue(file.length() > 200, "리포트 내용이 비어있거나 너무 작음: $r")
        }

        val requiredFigures = listOf(
            "train_val_loss_curves.png",
            "timeseries_prediction_vs_actual.png",
            "baseline_comparison_barplot.png",
            "error_analysis_gallery.png"
        )
        for (fig in requiredFigures) {
            val file = File(figuresDir, fig)
            assertTrue(file.exists(), "필수 시각화 그래프 파일 누락: $fig")
            assertTrue(file.length() > 1000, "이미지 파일 크기가 비정상(손상 의심): $fig")
        }
    }
}
