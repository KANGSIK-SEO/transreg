package com.transreg

import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File

class TerminologyTest {

    private val forbiddenTerms = listOf(
        Regex("""\bDev\b"""),
        Regex("""\bdev\b"""),
        Regex("""\bVal_set\b"""),
        Regex("""\bdev_set\b""")
    )

    @Test
    fun testNoForbiddenTerminologyInReports() {
        val repoRoot = File("/Users/kangsikseo/transreg")
        val reportsDir = File(repoRoot, "reports")

        if (!reportsDir.exists()) {
            return // 아직 디렉토리가 없으면 패스
        }

        val violations = mutableListOf<String>()
        reportsDir.walkTopDown().filter { it.extension == "md" }.forEach { file ->
            val content = file.readText()
            for (pattern in forbiddenTerms) {
                if (pattern.containsMatchIn(content)) {
                    val matches = pattern.findAll(content).map { it.value }.toList()
                    violations.add("${file.name}: 발견된 비표준 용어 $matches")
                }
            }
        }

        assertTrue(violations.isEmpty(), "용어 통일성 위반 발견: $violations")
    }
}
