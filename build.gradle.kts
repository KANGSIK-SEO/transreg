plugins {
    kotlin("jvm") version "2.0.21"
    application
}

group = "com.transreg"
version = "1.0.0"

repositories {
    mavenCentral()
}

dependencies {
    implementation(kotlin("stdlib"))
    
    // 수치 계산 및 과학 라이브러리
    implementation("org.apache.commons:commons-math3:3.6.1")
    implementation("org.apache.commons:commons-csv:1.10.0")
    
    // JSON 직렬화 / 역직렬화
    implementation("com.google.code.gson:gson:2.10.1")
    
    // 시각화 차트 생성 (PNG 이미지 저장)
    implementation("org.knowm.xchart:xchart:3.8.7")

    // 테스트 프레임워크
    testImplementation(kotlin("test"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.10.2")
}

tasks.test {
    useJUnitPlatform()
}

kotlin {
    jvmToolchain(17)
}

application {
    mainClass.set("com.transreg.scripts.RunAllPipelineKt")
}
