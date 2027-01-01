import java.util.Properties
import org.gradle.api.tasks.testing.Test
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.tasks.KotlinCompile

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.kotlin.serialization)
    alias(libs.plugins.ksp)
    alias(libs.plugins.androidx.room)
}

android {
    // The editors are drawn for real in unit tests, so layout breaks show up without a phone.
    testOptions.unitTests.isIncludeAndroidResources = true
    namespace = "com.luminagallery.drive"
    compileSdk {
        version = release(37) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        applicationId = "com.luminagallery.drive"
        minSdk = 26
        targetSdk = 37
        versionCode = 149
        versionName = "2.10.25"

        val baseCommitEpochMs = providers.exec {
            commandLine("git", "log", "-1", "--format=%ct")
            isIgnoreExitValue = true
        }.standardOutput.asText.map { raw ->
            (raw.trim().toLongOrNull() ?: 0L) * 1000L
        }.getOrElse(0L)
        buildConfigField("long", "BASE_COMMIT_EPOCH_MS", "${baseCommitEpochMs}L")

        vectorDrawables {
            useSupportLibrary = true
        }
    }

    val keystorePropsFile = rootProject.file("keystore.properties")
    val keystoreProps = Properties().apply {
        if (keystorePropsFile.isFile) {
            keystorePropsFile.inputStream().use { load(it) }
        }
    }
    val releaseStorePath = System.getenv("LUMINA_KEYSTORE_PATH")
        ?: keystoreProps.getProperty("storeFile")
    val releaseStoreFile = releaseStorePath?.takeIf { it.isNotBlank() }?.let { rootProject.file(it) }
    val hasReleaseSigning = releaseStoreFile != null && releaseStoreFile.isFile

    signingConfigs {
        if (hasReleaseSigning) {
            create("release") {
                storeFile = releaseStoreFile
                storePassword = System.getenv("LUMINA_KEYSTORE_PASSWORD")
                    ?: keystoreProps.getProperty("storePassword", "")
                keyAlias = System.getenv("LUMINA_KEY_ALIAS")
                    ?: keystoreProps.getProperty("keyAlias", "")
                keyPassword = System.getenv("LUMINA_KEY_PASSWORD")
                    ?: keystoreProps.getProperty("keyPassword", "")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            signingConfig = if (hasReleaseSigning) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
            ndk {
                abiFilters += listOf("arm64-v8a", "armeabi-v7a")
            }
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        create("optimized") {
            initWith(getByName("release"))
            applicationIdSuffix = ".debug"
            matchingFallbacks += listOf("release")
        }
        debug {
            isMinifyEnabled = false
            applicationIdSuffix = ".debug"
            val debugAbis = providers.gradleProperty("lumina.debug.abi").orNull
                ?.split(",")
                ?.map { it.trim() }
                ?.filter { it.isNotEmpty() }
            if (!debugAbis.isNullOrEmpty()) {
                ndk {
                    abiFilters += debugAbis
                }
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    val includeFlagshipModels = providers.gradleProperty("lumina.flagshipModels")
        .map { it.equals("true", ignoreCase = true) }
        .getOrElse(false)

    androidResources {
        noCompress += "tflite"
        if (includeFlagshipModels) {
            // Exclude superseded compact duplicates in Flagship APKs (~31 MB saved) so total APK stays well under 500 MB
            ignoreAssetsPattern = "!.svn:!.git:!.ds_store:!*.scc:.*:!CVS:!thumbs.db:!picasa.ini:!*~:!" +
                "w600k_mbf.onnx:!face_detection_scrfd_2.5g.onnx:!pet_embedder_mobilenet_v3_small.tflite:!yolo11s-seg-int8.tflite"
        }
    }

    if (includeFlagshipModels) {
        sourceSets.getByName("main").assets.directories.add("src/main/flagship_assets")
    }

    packaging {
        jniLibs {
            // Compress native .so libs inside the APK and extract to nativeLibraryDir at install
            // (also required by Qualcomm Hexagon FastRPC skel loading on Android 10+).
            useLegacyPackaging = true
            // Exclude unused QNN GPU / legacy Snapdragon 845-855 DSP backends (~7.1 MB compressed saved);
            // keep all modern Hexagon HTP NPU runtimes (V68..V85: SD888 -> SD8 Gen 1/2/3/Elite/Gen 5).
            excludes += setOf(
                "lib/**/libQnnGpu.so",
                "lib/**/libQnnDsp.so",
                "lib/**/libQnnDspV66Skel.so",
                "lib/**/libQnnDspV66Stub.so"
            )
        }
        resources {
            excludes += setOf(
                "META-INF/DEPENDENCIES",
                "META-INF/LICENSE",
                "META-INF/LICENSE.txt",
                "META-INF/license.txt",
                "META-INF/LICENSE.md",
                "META-INF/LICENSE-notice.md",
                "META-INF/NOTICE",
                "META-INF/NOTICE.txt",
                "META-INF/notice.txt",
                "META-INF/ASL2.0",
                "META-INF/INDEX.LIST",
                "META-INF/io.netty.versions.properties",
                "META-INF/AL2.0",
                "META-INF/LGPL2.1",
                "mozilla/public-suffix-list.txt",
                "google/protobuf/*.proto"
            )
        }
    }
}

room {
    schemaDirectory("$projectDir/schemas")
}

tasks.withType<KotlinCompile>().configureEach {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
        freeCompilerArgs.addAll(
            "-opt-in=kotlinx.coroutines.ExperimentalCoroutinesApi",
            "-opt-in=kotlinx.coroutines.FlowPreview"
        )
    }
}

tasks.withType<Test>().configureEach {
    maxParallelForks = (Runtime.getRuntime().availableProcessors() / 2).coerceIn(2, 4)
    maxHeapSize = "768m"
}

dependencies {
    // Core & Lifecycle
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.profileinstaller)

    // Jetpack Compose (BOM 2026.11.01)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.foundation)
    implementation(libs.androidx.compose.animation)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.material.icons.extended)
    implementation(libs.androidx.navigation.compose)
    implementation(libs.androidx.navigationevent.compose)
    debugImplementation(libs.androidx.compose.ui.tooling)

    // Room Local Metadata Cache
    implementation(libs.androidx.room.runtime)
    implementation(libs.androidx.room.ktx)
    ksp(libs.androidx.room.compiler)

    // Preferences, Encrypted Storage & WorkManager
    implementation(libs.androidx.datastore.preferences)
    implementation(libs.androidx.security.crypto)
    implementation(libs.androidx.work.runtime.ktx)

    // Retrofit 2 + OkHttp 4 + Kotlinx Serialization + Coroutines
    implementation(libs.retrofit.core)
    implementation(libs.retrofit.kotlinx.serialization)
    implementation(libs.okhttp.core)
    implementation(libs.okhttp.logging)
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.kotlinx.coroutines.android)

    // Google Authentication (Native Android Sign-in + Service Account fallback)
    implementation(libs.play.services.auth)
    implementation(libs.google.auth.oauth2.http) {
        exclude(group = "org.apache.httpcomponents", module = "httpclient")
        exclude(group = "commons-logging", module = "commons-logging")
    }

    // Coil 3 Image & Local Video Frame Loading
    implementation(libs.coil.core)
    implementation(libs.coil.compose)
    implementation(libs.coil.network.okhttp)
    implementation(libs.coil.video)
    implementation(libs.androidx.exifinterface)

    // Media3 ExoPlayer Video Streaming + FFmpeg software codec fallback (MP2P / MPEG-2 / AC-3 / DTS)
    implementation(libs.androidx.media3.exoplayer)
    implementation(libs.androidx.media3.datasource.okhttp)
    implementation(libs.androidx.media3.ui)
    implementation(libs.androidx.media3.common)
    // Video studio: GPU effects preview + hardware-accelerated export
    implementation(libs.androidx.media3.effect)
    implementation(libs.androidx.media3.transformer)
    implementation(libs.nextlib.media3ext)

    // MapLibre Native 120Hz Vector Map (API-key-free OpenFreeMap tiles)
    implementation(libs.maplibre.android.sdk)

    // Biometric Private Vault Lock & Offline On-Device Vision (OCR, Faces, Objects, MobileFaceNet)
    implementation(libs.androidx.biometric)
    implementation(libs.mlkit.text.recognition)
    implementation(libs.mlkit.face.detection)
    implementation(libs.mlkit.image.labeling)
    implementation(libs.mlkit.objectDetection)
    implementation(libs.litert)
    implementation(libs.onnxruntime.android)
    implementation(libs.qnn.runtime)
    implementation(libs.qnn.litert.delegate)
    implementation(libs.qnn.ort.plugin)

    // JVM Unit Tests
    testImplementation("junit:junit:4.13.2")
    testImplementation(libs.robolectric)
    testImplementation(platform(libs.androidx.compose.bom))
    testImplementation(libs.androidx.compose.ui.test.junit4)
    debugImplementation(libs.androidx.compose.ui.test.manifest)
}
