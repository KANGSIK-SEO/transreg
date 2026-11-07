package com.transreg.track_a

/**
 * Track A Few-shot 이미지 데이터셋 명세 및 제약조건.
 *
 * 요구사항:
 * - 데이터가 적은(클래스당 50장 미만) 환경 구성
 * - CIFAR-10 중 5개 클래스 선별: ['airplane', 'automobile', 'bird', 'cat', 'dog']
 * - 각 클래스당 Train 35장 (< 50장), Validation 10장, Test 25장 구성
 * - 문서/코드 용어: Train, Validation, Test 통일
 */
object FewShotConstants {
    val SELECTED_CLASSES = listOf(0, 1, 2, 3, 5)
    val CLASS_NAMES = listOf("airplane", "automobile", "bird", "cat", "dog")
    val CLASS_MAP = mapOf(0 to 0, 1 to 1, 2 to 2, 3 to 3, 5 to 4)
}

class FewShotImageDatasetConfig(
    val dataRoot: String = "data/downloaded",
    val trainPerClass: Int = 35,
    val valPerClass: Int = 10,
    val testPerClass: Int = 25,
    val imgSize: Int = 224
) {
    init {
        require(trainPerClass < 50) { "과제 요구사항: 클래스당 50장 미만이어야 합니다. (현재: $trainPerClass)" }
    }
}
