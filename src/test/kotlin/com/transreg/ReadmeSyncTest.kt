package com.transreg

import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File

class ReadmeSyncTest {

    private val repoRoot = File("/Users/kangsikseo/transreg")
    private val readmeFile = File(repoRoot, "README.md")
    private val trackAJson = if (File(repoRoot, "track_a/reports/track_a_results.json").exists()) {
        File(repoRoot, "track_a/reports/track_a_results.json")
    } else {
        File(repoRoot, "reports/track_a_results.json")
    }
    private val trackBJson = if (File(repoRoot, "track_b/reports/track_b_results.json").exists()) {
        File(repoRoot, "track_b/reports/track_b_results.json")
    } else {
        File(repoRoot, "reports/track_b_results.json")
    }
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
        val requiredReportFiles = listOf(
            File(repoRoot, "reports/diagnosis_report.md"),
            if (File(repoRoot, "track_a/reports/error_analysis_table.md").exists()) File(repoRoot, "track_a/reports/error_analysis_table.md") else File(reportsDir, "error_analysis_table.md"),
            if (File(repoRoot, "track_b/reports/baseline_comparison_report.md").exists()) File(repoRoot, "track_b/reports/baseline_comparison_report.md") else File(reportsDir, "baseline_comparison_report.md"),
            File(repoRoot, "reports/data_leakage_evidence.md")
        )
        for (file in requiredReportFiles) {
            assertTrue(file.exists(), "필수 리포트 파일 누락: ${file.path}")
            assertTrue(file.length() > 200, "리포트 내용이 비어있거나 너무 작음: ${file.path}")
        }

        val requiredFigureFiles = listOf(
            File(repoRoot, "reports/figures/train_val_loss_curves.png"),
            if (File(repoRoot, "track_b/reports/figures/timeseries_prediction_vs_actual.png").exists()) File(repoRoot, "track_b/reports/figures/timeseries_prediction_vs_actual.png") else File(figuresDir, "timeseries_prediction_vs_actual.png"),
            if (File(repoRoot, "track_b/reports/figures/baseline_comparison_barplot.png").exists()) File(repoRoot, "track_b/reports/figures/baseline_comparison_barplot.png") else File(figuresDir, "baseline_comparison_barplot.png"),
            if (File(repoRoot, "track_a/reports/figures/error_analysis_gallery.png").exists()) File(repoRoot, "track_a/reports/figures/error_analysis_gallery.png") else File(figuresDir, "error_analysis_gallery.png")
        )
        for (file in requiredFigureFiles) {
            assertTrue(file.exists(), "필수 시각화 그래프 파일 누락: ${file.path}")
            assertTrue(file.length() > 1000, "이미지 파일 크기가 비정상(손상 의심): ${file.path}")
        }
    }
}
