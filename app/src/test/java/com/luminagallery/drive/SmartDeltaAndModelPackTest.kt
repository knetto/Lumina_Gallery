package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ApkDeltaPatcher
import com.luminagallery.drive.data.repository.AppUpdateManager
import com.luminagallery.drive.data.repository.ai.AiModelPackManager
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.Random
import java.util.zip.CRC32
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class SmartDeltaAndModelPackTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun apkDeltaPatcher_reconstructsBitExactTargetApkAndSavesUnchangedBlobs() {
        val rng = Random(20261206L)
        // Simulate large incompressible native libs & AI assets (~1.8 MB total) + small changed DEX (~64 KB)
        val unchangedLib1 = ByteArray(700 * 1024).also { rng.nextBytes(it) }
        val unchangedLib2 = ByteArray(600 * 1024).also { rng.nextBytes(it) }
        val unchangedAsset = ByteArray(500 * 1024).also { rng.nextBytes(it) }
        val oldDex = ByteArray(64 * 1024).also { rng.nextBytes(it) }
        val newDex = ByteArray(68 * 1024).also { rng.nextBytes(it) }
        val newIcon = ByteArray(4 * 1024).also { rng.nextBytes(it) }
        val removedOldRes = ByteArray(8 * 1024).also { rng.nextBytes(it) }

        val baseApk = tempFolder.newFile("base.apk")
        val targetApk = tempFolder.newFile("target.apk")
        val patchFile = tempFolder.newFile("update.lpatch")
        val rebuiltApk = tempFolder.newFile("rebuilt.apk")

        writeSyntheticApk(
            file = baseApk,
            entries = listOf(
                Triple("classes.dex", oldDex, ZipEntry.DEFLATED),
                Triple("lib/arm64-v8a/libonnxruntime.so", unchangedLib1, ZipEntry.STORED),
                Triple("lib/arm64-v8a/libmaplibre.so", unchangedLib2, ZipEntry.DEFLATED),
                Triple("assets/compact_model.tflite", unchangedAsset, ZipEntry.STORED),
                Triple("res/drawable/old_removed.webp", removedOldRes, ZipEntry.STORED)
            )
        )
        writeSyntheticApk(
            file = targetApk,
            entries = listOf(
                Triple("classes.dex", newDex, ZipEntry.DEFLATED),
                Triple("res/drawable/new_lens_icon.webp", newIcon, ZipEntry.STORED),
                Triple("lib/arm64-v8a/libmaplibre.so", unchangedLib2, ZipEntry.DEFLATED),
                Triple("assets/compact_model.tflite", unchangedAsset, ZipEntry.STORED),
                Triple("lib/arm64-v8a/libonnxruntime.so", unchangedLib1, ZipEntry.STORED)
            )
        )

        val stats = ApkDeltaPatcher.createPatch(baseApk, targetApk, patchFile)
        assertTrue(
            "Expected >= 3 unchanged entries matched via COPY, got ${stats.matchedEntries}",
            stats.matchedEntries >= 3
        )
        assertTrue(
            "Patch (${stats.patchSizeBytes} B) should be < 10% of target APK (${stats.targetApkSize} B)",
            stats.patchSizeBytes < (stats.targetApkSize / 10L)
        )

        var progressCalled = false
        val header = ApkDeltaPatcher.applyPatch(
            baseApk = baseApk,
            patchFile = patchFile,
            targetOutApk = rebuiltApk,
            expectedTargetSha256 = stats.targetApkSha256,
            onProgress = { _, _ -> progressCalled = true }
        )

        assertTrue(progressCalled)
        assertEquals(stats.targetApkSha256, header.targetApkSha256)
        assertEquals(targetApk.length(), rebuiltApk.length())
        assertArrayEquals(targetApk.readBytes(), rebuiltApk.readBytes())

        // Wrong base APK must be rejected before applying
        val wrongBase = tempFolder.newFile("wrong_base.apk").apply { writeBytes(ByteArray(2048) { 7 }) }
        val badOut = tempFolder.newFile("should_fail.apk")
        try {
            ApkDeltaPatcher.applyPatch(wrongBase, patchFile, badOut)
            fail("Expected IOException when base APK SHA-256 does not match patch header")
        } catch (_: IOException) {
            // Expected
        }

        // Tampered patch bytes (both GZIP trailer and mid-stream payload) must fail and clean up output
        for (flipOffset in listOf(patchFile.length().toInt() - 5, patchFile.length().toInt() / 2)) {
            val tamperedPatch = tempFolder.newFile("tampered_$flipOffset.lpatch").apply {
                val bytes = patchFile.readBytes()
                bytes[flipOffset] = (bytes[flipOffset].toInt() xor 0xFF).toByte()
                writeBytes(bytes)
            }
            val corruptOut = File(tempFolder.root, "corrupt_out_$flipOffset.apk")
            try {
                ApkDeltaPatcher.applyPatch(baseApk, tamperedPatch, corruptOut)
                fail("Expected IOException when delta patch is tampered at offset $flipOffset")
            } catch (_: IOException) {
                assertFalse("Corrupted reconstructed APK should be deleted", corruptOut.exists())
            }
        }
    }

    @Test
    fun appUpdateManager_parsesSmartDeltasAndStripsMetadataFromReleaseNotes() {
        val baseSha1 = "a".repeat(64)
        val patchSha1 = "b".repeat(64)
        val targetSha = "c".repeat(64)
        val rawJson = """
            {
              "tag_name": "v2.3.1",
              "name": "Lumina Gallery v2.3.1",
              "draft": false,
              "published_at": "2026-12-06T16:00:00Z",
              "body": "Faster gallery scrolling and polished Live Text.\n\nSHA256:$targetSha\nDELTA:$baseSha1:$patchSha1:Lumina-Gallery-delta-aaaaaaaaaaaa.lpatch",
              "assets": [
                {
                  "name": "Lumina-Gallery.apk",
                  "size": 92000000,
                  "digest": "sha256:$targetSha",
                  "browser_download_url": "https://github.com/knetto/Lumina_Gallery/releases/download/v2.3.1/Lumina-Gallery.apk"
                },
                {
                  "name": "Lumina-Gallery-delta-aaaaaaaaaaaa.lpatch",
                  "size": 6800000,
                  "browser_download_url": "https://github.com/knetto/Lumina_Gallery/releases/download/v2.3.1/Lumina-Gallery-delta-aaaaaaaaaaaa.lpatch"
                }
              ]
            }
        """.trimIndent()

        val parsed = AppUpdateManager.parseLatestReleaseJson(rawJson)
        assertNotNull(parsed)
        val update = parsed!!
        assertEquals("v2.3.1", update.releaseTag)
        assertEquals(targetSha, update.apkSha256)
        assertFalse("Release notes must hide DELTA metadata", update.commitMessage.contains("DELTA:"))
        assertFalse("Release notes must hide SHA256 metadata", update.commitMessage.contains("SHA256:"))
        assertTrue(update.commitMessage.contains("Faster gallery scrolling"))

        assertEquals(1, update.availableDeltas.size)
        val delta = update.availableDeltas.first()
        assertEquals(baseSha1, delta.baseApkSha256)
        assertEquals(patchSha1, delta.patchSha256)
        assertEquals(6_800_000L, delta.patchSizeBytes)

        val matched = update.copy(matchedDelta = delta)
        assertTrue(matched.isSmartDeltaUpdate)
        assertEquals(6_800_000L, matched.effectiveDownloadBytes)
        assertEquals(92_000_000L - 6_800_000L, matched.savedBytes)
    }

    @Test
    fun aiModelPackManager_validatesBuiltinCatalogManifestSecurityAndIncrementalDiff() {
        val specs = AiModelPackManager.BUILTIN_FLAGSHIP_SPECS
        assertEquals(12, specs.size)
        assertEquals(12, specs.map { it.fileName }.toSet().size)
        val shaRegex = Regex("^[0-9a-f]{64}$")
        for (s in specs) {
            assertTrue("Invalid size for ${s.fileName}", s.sizeBytes > 1_000_000L)
            assertTrue("Invalid SHA-256 for ${s.fileName}", shaRegex.matches(s.sha256))
            assertTrue("Must use HTTPS for ${s.fileName}", s.downloadUrl.startsWith("https://"))
        }

        // Simulate v2.2.1 -> v2.3.0 migration where 8 ONNX models are already extracted on device
        val preExtracted = specs
            .filter { it.fileName.endsWith(".onnx") }
            .associate { it.fileName to (it.sizeBytes to it.sha256) }
        val missing = AiModelPackManager.computeMissingOrChanged(specs, preExtracted)
        assertEquals(
            setOf("siglip2_tokenizer.model", "selfie_multiclass_256x256.tflite", "yolo11m-seg-int8.tflite"),
            missing.map { it.fileName }.toSet()
        )

        // Simulate single model upgrade: only that 1 changed model should be flagged
        val allInstalledExceptOneChanged = specs.associate { s ->
            val sha = if (s.fileName == "pet_embedder_dinov2_small_int8.onnx") "0".repeat(64) else s.sha256
            s.fileName to (s.sizeBytes to sha)
        }
        val upgraded = AiModelPackManager.computeMissingOrChanged(specs, allInstalledExceptOneChanged)
        assertEquals(listOf("pet_embedder_dinov2_small_int8.onnx"), upgraded.map { it.fileName })

        // Manifest parser accepts valid model and blocks path traversal / http / bad sha
        val manifestJson = """
            {
              "tag": "ai-models-v2",
              "models": [
                {
                  "fileName": "glintr100.onnx",
                  "displayName": "GlintR100",
                  "sizeBytes": 260665334,
                  "sha256": "${"a".repeat(64)}",
                  "downloadUrl": "https://github.com/knetto/Lumina_Gallery/releases/download/ai-models-v2/glintr100.onnx"
                },
                {
                  "fileName": "../evil.onnx",
                  "sizeBytes": 1000,
                  "sha256": "${"b".repeat(64)}",
                  "downloadUrl": "https://example.com/evil.onnx"
                },
                {
                  "fileName": "insecure.onnx",
                  "sizeBytes": 1000,
                  "sha256": "${"c".repeat(64)}",
                  "downloadUrl": "http://example.com/insecure.onnx"
                }
              ]
            }
        """.trimIndent()
        val parsedManifest = AiModelPackManager.parseManifestJson(manifestJson)
        assertEquals(1, parsedManifest.size)
        assertEquals("glintr100.onnx", parsedManifest.first().fileName)
    }

    private fun writeSyntheticApk(
        file: File,
        entries: List<Triple<String, ByteArray, Int>>
    ) {
        ZipOutputStream(FileOutputStream(file)).use { zos ->
            for ((name, bytes, method) in entries) {
                val entry = ZipEntry(name).apply {
                    setMethod(method)
                    time = 1_700_000_000_000L
                    if (method == ZipEntry.STORED) {
                        size = bytes.size.toLong()
                        compressedSize = bytes.size.toLong()
                        val crc = CRC32().apply { update(bytes) }
                        setCrc(crc.value)
                    }
                }
                zos.putNextEntry(entry)
                zos.write(bytes)
                zos.closeEntry()
            }
        }
    }
}
