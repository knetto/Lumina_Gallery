package com.luminagallery.drive

import android.app.Activity
import android.app.Instrumentation
import android.content.Context
import android.content.ContextWrapper
import android.os.Bundle
import androidx.core.content.FileProvider
import androidx.room.Room
import com.luminagallery.drive.data.local.GalleryDatabase
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.file.Files

/** Emulator-only fixture runner. Uses a fresh Room database and private, disposable model/crop cache. */
class RecognitionBenchmark : Instrumentation() {
    private var selected = emptySet<String>()
    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        selected = arguments?.getString("fixtures").orEmpty().split(',').filter { it.isNotBlank() }.toSet()
        start()
    }

    override fun onStart() {
        waitForIdleSync()
        val result = runCatching { runBlocking { scanFixtures() } }
        finish(if (result.isSuccess) Activity.RESULT_OK else Activity.RESULT_CANCELED, Bundle().apply {
            putString("stream", result.fold({ "Scored $it fixtures" }, { it.stackTraceToString() }))
        })
    }

    private suspend fun scanFixtures(): Int {
        val app = targetContext.applicationContext as LuminaApplication
        val root = File(app.cacheDir, "shared_media/recognition-benchmark")
        val fixtures = root.listFiles().orEmpty().filter { it.name in selected }.sortedBy { it.name }
        require(fixtures.isNotEmpty()) { "No benchmark fixtures were staged." }
        val workDir = Files.createTempDirectory(root.toPath(), "inference-").toFile()
        val isolated = object : ContextWrapper(app) {
            override fun getNoBackupFilesDir() = workDir
            override fun getSharedPreferences(name: String, mode: Int) =
                app.getSharedPreferences("recognition-benchmark-$name", Context.MODE_PRIVATE)
        }
        val db = Room.inMemoryDatabaseBuilder(app, GalleryDatabase::class.java).build()
        val c = app.container
        val manager = SmartRecognitionManager(isolated, db, c.localMediaRepository, c.offlineMediaManager,
            c.preferencesManager, c.okHttpClient, c.driveApiService, c.networkMonitor)
        try {
            File(root, "results.jsonl").bufferedWriter().use { out ->
                for (file in fixtures) {
                    val item = MediaItem(id = "benchmark-${file.name}", parentId = "benchmark",
                        name = file.name, mimeType = "image/jpeg", mediaType = MediaType.PHOTO,
                        sizeBytes = file.length(), createdTimeEpochMs = 0L, monthYearLabel = "",
                        fullDateLabel = "", thumbnailLink = null, width = null, height = null,
                        rotation = null, durationMillis = null,
                        exif = ExifMetadata(null, null, null, null, null, null, null, null), isLocal = true,
                        localContentUri = FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file).toString())
                    val labels = manager.analyzePhotoOnDemand(item)
                    check(db.smartRecognitionDao().getSmartIndexForPhoto(item.id) != null) {
                        "No index entry for ${file.name} (${file.length()} bytes)."
                    }
                    val faces = manager.getActiveFacesForPhotos(listOf(item.id))
                    val boxes = faces.associate { it.faceId to FaceBox(it.bboxLeft, it.bboxTop, it.bboxRight, it.bboxBottom) }
                    val faceById = faces.associateBy { it.faceId }
                    val petIds = boxes.keys.filterTo(HashSet()) { it.contains("_pet") }
                    val outlines = manager.extractFaceContoursForOverlay(item, boxes, petIds)
                    val subjects = JSONArray()
                    for ((id, box) in boxes) {
                        val entity = faceById[id]
                        subjects.put(JSONObject().put("pet", id in petIds)
                            .put("personId", entity?.personId ?: JSONObject.NULL)
                            .put("box", JSONArray(listOf(box.left, box.top, box.right, box.bottom)))
                            .put("outline", JSONArray(outlines[id].orEmpty().map { listOf(it.x, it.y) })))
                    }
                    out.appendLine(JSONObject().put("file", file.name).put("labels", JSONArray(labels))
                        .put("subjects", subjects).toString())
                    out.flush()
                }
            }
        } finally {
            manager.releaseHeavyAiModelsIfIdle()
            db.close()
            workDir.deleteRecursively()
        }
        return fixtures.size
    }
}
