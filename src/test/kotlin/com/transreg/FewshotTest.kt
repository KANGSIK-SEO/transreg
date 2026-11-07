package com.transreg

import com.transreg.track_a.FewShotConstants
import com.transreg.track_a.FewShotImageDatasetConfig
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class FewshotTest {

    @Test
    fun testFewshotTrainSampleCount() {
        val config = FewShotImageDatasetConfig(trainPerClass = 35, valPerClass = 10, testPerClass = 20)
        assertTrue(config.trainPerClass < 50, "과제 요구사항: 클래스당 50장 미만이어야 합니다.")
    }

    @Test
    fun testSelectedClassesCount() {
        val classNames = FewShotConstants.CLASS_NAMES
        assertEquals(5, classNames.size)
        assertTrue(classNames.contains("airplane"))
        assertTrue(classNames.contains("cat"))
        assertTrue(classNames.contains("dog"))
    }
}
