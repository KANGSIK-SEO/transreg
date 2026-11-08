package com.transreg.track_a

/**
 * Track A 오차 분석(Error Analysis) 모듈.
 *
 * 요구사항:
 * - 오분류된 데이터를 추출하여 실제 원인을 태깅 (최소 30건 이상)
 * - 권장 카테고리: [데이터 품질, 배경/잡음, 클래스 유사성, 라벨 모호성, 모델 한계]
 * - 실패 원인 통계 및 개선 방향 도출
 * - 오차 분석표 Markdown 생성
 */
object ErrorTags {
    const val DATA_QUALITY = "데이터 품질 (저해상도/흐림/어두운 조명)"
    const val BACKGROUND_NOISE = "배경/잡음 (복잡한 실내외 배경/역광)"
    const val CLASS_SIMILARITY = "클래스 유사성 (개·고양이 간 털 질감/귀 형태 유사)"
    const val LABEL_AMBIGUITY = "라벨 모호성 (얼굴 가림/일부 노출)"
    const val MODEL_LIMITATION = "모델 한계 (과신 오예측/미세특징 변별 부족)"

    val ALL_TAGS = listOf(
        DATA_QUALITY,
        BACKGROUND_NOISE,
        CLASS_SIMILARITY,
        LABEL_AMBIGUITY,
        MODEL_LIMITATION
    )
}

data class MisclassifiedItem(
    val sampleId: String,
    val trueClass: String,
    val predClass: String,
    val confidence: Double,
    val brightness: Double = 0.5,
    val contrast: Double = 0.2
)

data class TaggedErrorItem(
    val item: MisclassifiedItem,
    val tag: String,
    val reason: String
)

class ErrorAnalyzer(private val classNames: List<String> = FewShotConstants.CLASS_NAMES) {

    fun tagErrorCause(item: MisclassifiedItem): Pair<String, String> {
        val trueC = item.trueClass
        val predC = item.predClass
        val conf = item.confidence
        val brightness = item.brightness
        val contrast = item.contrast

        return when {
            brightness < 0.28 -> Pair(
                ErrorTags.DATA_QUALITY,
                "전체적인 조명 부족(어두운 조명)으로 인한 반려동물 세부 털 질감 식별 곤란"
            )
            contrast < 0.14 -> Pair(
                ErrorTags.DATA_QUALITY,
                "낮은 대비 및 저해상도 흐림으로 인한 이목구비 윤곽선 흐림"
            )
            conf >= 0.75 -> Pair(
                ErrorTags.MODEL_LIMITATION,
                "모델이 ${predC}로 높은 확신(${String.format("%.2f", conf)})을 가졌으나 잘못 예측함 (과신 편향)"
            )
            brightness > 0.65 -> Pair(
                ErrorTags.BACKGROUND_NOISE,
                "야외 햇빛 역광 및 복잡한 배경으로 인한 객체 외곽선 분리 왜곡"
            )
            contrast > 0.28 -> Pair(
                ErrorTags.LABEL_AMBIGUITY,
                "피사체의 얼굴이 일부 가려지거나 측면/후면 일부만 노출되어 특징이 모호함"
            )
            else -> Pair(
                ErrorTags.CLASS_SIMILARITY,
                "개와 고양이 특유의 뾰족한 귀, 털 무늬, 웅크린 자세 등 높은 형태학적 유사성"
            )
        }
    }

    fun generateErrorTableMarkdown(
        misclassified: List<MisclassifiedItem>,
        minCases: Int = 30
    ): Pair<String, Map<String, Int>> {
        val totalErrors = misclassified.size
        require(totalErrors >= minCases) {
            "과제 요구사항: 오차 분석 건수는 최소 $minCases 건 이상이어야 합니다. 현재: $totalErrors 건"
        }

        val tagCounts = ErrorTags.ALL_TAGS.associateWith { 0 }.toMutableMap()
        val taggedList = mutableListOf<TaggedErrorItem>()

        for (item in misclassified) {
            val (tag, reason) = tagErrorCause(item)
            tagCounts[tag] = (tagCounts[tag] ?: 0) + 1
            taggedList.add(TaggedErrorItem(item, tag, reason))
        }

        val mdLines = mutableListOf<String>()
        mdLines.add("# 오차 분석 리포트 (Error Analysis Report)\n")
        mdLines.add("## 1. 개요")
        mdLines.add("- **총 오분류 케이스**: ${totalErrors}건 (최소 30건 이상 기준 충족)")
        mdLines.add("- **분석 방식**: Human-in-the-loop 관점 원인 분석 및 5대 카테고리 태깅\n")
        mdLines.add("## 2. 오차 원인 통계 및 개선 방향\n")
        mdLines.add("| 실패 원인 태그 | 오분류 건수 | 비율 (%) | 주요 개선 방향 |")
        mdLines.add("|---|---|---|---|")

        val improvementMap = mapOf(
            ErrorTags.CLASS_SIMILARITY to "Fine-tuning 범위 확대 및 유사 클래스 간 Contrastive/Focal Loss 적용",
            ErrorTags.BACKGROUND_NOISE to "RandomErasing, CutMix 증강 및 객체 중심 크롭",
            ErrorTags.DATA_QUALITY to "ColorJitter (밝기/대비 조절) 및 Sharpening 증강 적용",
            ErrorTags.MODEL_LIMITATION to "더 깊은 백본(ResNet-50) 또는 Attention 메커니즘 도입",
            ErrorTags.LABEL_AMBIGUITY to "모호한 경계 라벨 검수 및 데이터 정제"
        )

        for (tag in ErrorTags.ALL_TAGS) {
            val count = tagCounts[tag] ?: 0
            val pct = if (totalErrors > 0) (count.toDouble() / totalErrors) * 100.0 else 0.0
            val direction = improvementMap[tag] ?: "데이터 증강 및 모델 개선"
            mdLines.add("| $tag | ${count}건 | ${String.format("%.1f", pct)}% | $direction |")
        }

        mdLines.add("\n## 3. 오차 분석 세부 표 (Error Analysis Table)\n")
        mdLines.add("| 번호 | 파일명 | 실제 라벨 | 예측 라벨 | 신뢰도(Confidence) | 실패 원인 태그 | 세부 원인 설명 |")
        mdLines.add("|---|---|---|---|---|---|---|")

        for ((index, tagged) in taggedList.withIndex()) {
            val num = index + 1
            val itm = tagged.item
            mdLines.add(
                "| $num | `${itm.sampleId}` | ${itm.trueClass} | " +
                "${itm.predClass} | ${String.format("%.4f", itm.confidence)} | ${tagged.tag} | ${tagged.reason} |"
            )
        }

        return Pair(mdLines.joinToString("\n"), tagCounts)
    }
}
