package com.luminagallery.drive

import android.app.Activity
import android.app.Instrumentation
import android.content.Context
import android.content.ContextWrapper
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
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
    private var skipOutlines = false
    private var resultsName = "results.jsonl"
    private var mode = "recognition"
    private var tapXArg = 0.5f
    private var tapYArg = 0.5f
    private var enableTrace = false
    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        selected = arguments?.getString("fixtures").orEmpty().split(',').filter { it.isNotBlank() }.toSet()
        skipOutlines = arguments?.getString("skipOutlines") == "true"
        resultsName = arguments?.getString("results")?.takeIf { it.isNotBlank() } ?: "results.jsonl"
        mode = arguments?.getString("mode")?.takeIf { it.isNotBlank() } ?: "recognition"
        tapXArg = arguments?.getString("tapX")?.toFloatOrNull() ?: 0.5f
        tapYArg = arguments?.getString("tapY")?.toFloatOrNull() ?: 0.5f
        enableTrace = arguments?.getString("trace") == "true"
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
        val all = root.listFiles().orEmpty().filter { it.isFile && it.extension.lowercase() in setOf("jpg", "jpeg", "png") }
        val fixtures = (if ("*" in selected) all else all.filter { it.name in selected }).sortedBy { it.name }
        require(fixtures.isNotEmpty()) { "No benchmark fixtures were staged." }
        val workDir = Files.createTempDirectory(root.toPath(), "inference-").toFile()
        // Reuse the real persistent flagship model pack (SigLIP 2, glintr100, YOLO11m, EdgeSAM...) so the
        // benchmark scores exactly what the phone runs, while crops/caches stay disposable.
        val realModels = File(app.noBackupFilesDir, "models")
        if (realModels.isDirectory) {
            runCatching { Files.createSymbolicLink(File(workDir, "models").toPath(), realModels.toPath()) }
        }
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
            File(root, resultsName).bufferedWriter().use { out ->
                for (file in fixtures) {
                  try {
                    val item = MediaItem(id = "benchmark-${file.name}", parentId = "benchmark",
                        name = file.name, mimeType = "image/jpeg", mediaType = MediaType.PHOTO,
                        sizeBytes = file.length(), createdTimeEpochMs = 0L, monthYearLabel = "",
                        fullDateLabel = "", thumbnailLink = null, width = null, height = null,
                        rotation = null, durationMillis = null,
                        exif = ExifMetadata(null, null, null, null, null, null, null, null), isLocal = true,
                        localContentUri = FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file).toString())
                    if (mode == "cutout") {
                        val t0 = System.currentTimeMillis()
                        val lifted = manager.liftSubjectAtPoint(item, tapNormX = tapXArg, tapNormY = tapYArg)
                        val elapsedMs = System.currentTimeMillis() - t0
                        val outSubDir = File(root, "cutouts").apply { mkdirs() }
                        var previewName: String? = null
                        if (lifted != null) {
                            val bmp = lifted.cleanBitmap
                            val preview = Bitmap.createBitmap(bmp.width, bmp.height, Bitmap.Config.ARGB_8888)
                            val canvas = Canvas(preview)
                            val sq = 20
                            val pDark = Paint().apply { color = Color.rgb(42, 46, 54) }
                            val pLight = Paint().apply { color = Color.rgb(66, 72, 84) }
                            for (y in 0 until bmp.height step sq) {
                                for (x in 0 until bmp.width step sq) {
                                    val p = if (((x / sq) + (y / sq)) % 2 == 0) pDark else pLight
                                    canvas.drawRect(x.toFloat(), y.toFloat(), (x + sq).toFloat(), (y + sq).toFloat(), p)
                                }
                            }
                            canvas.drawBitmap(bmp, 0f, 0f, null)
                            val outFile = File(outSubDir, "${file.nameWithoutExtension}_cutout.png")
                            outFile.outputStream().use { preview.compress(Bitmap.CompressFormat.PNG, 95, it) }
                            preview.recycle()
                            previewName = outFile.name
                            lifted.cleanBitmap.recycle()
                            lifted.stickerBitmap.recycle()
                            lifted.alphaMaskBitmap.recycle()
                            lifted.edgeGlowBitmap.recycle()
                        }
                        out.appendLine(
                            JSONObject()
                                .put("file", file.name)
                                .put("ok", lifted != null)
                                .put("ms", elapsedMs)
                                .put("preview", previewName ?: JSONObject.NULL)
                                .put("box", lifted?.cropBox?.let { b -> JSONArray(listOf(b.left, b.top, b.right, b.bottom)) } ?: JSONObject.NULL)
                                .toString()
                        )
                        out.flush()
                        continue
                    }
                    val traceLines = if (enableTrace) ArrayList<String>(32) else null
                    manager.diagnosticTraceSink = if (traceLines != null) { line -> traceLines.add(line) } else null
                    val labels = try {
                        manager.analyzePhotoOnDemand(item)
                    } finally {
                        manager.diagnosticTraceSink = null
                    }
                    check(db.smartRecognitionDao().getSmartIndexForPhoto(item.id) != null) {
                        "No index entry for ${file.name} (${file.length()} bytes)."
                    }
                    val faces = manager.getActiveFacesForPhotos(listOf(item.id))
                    val boxes = faces.associate { it.faceId to FaceBox(it.bboxLeft, it.bboxTop, it.bboxRight, it.bboxBottom) }
                    val faceById = faces.associateBy { it.faceId }
                    val petIds = boxes.keys.filterTo(HashSet()) { it.contains("_pet") }
                    val outlines = if (skipOutlines) emptyMap() else manager.extractFaceContoursForOverlay(item, boxes, petIds)
                    val subjects = JSONArray()
                    for ((id, box) in boxes) {
                        val entity = faceById[id]
                        val kind = entity?.personId?.let { pid -> db.smartRecognitionDao().getPersonById(pid)?.entityKind }
                        subjects.put(JSONObject().put("pet", id in petIds)
                            .put("faceId", id)
                            .put("kind", kind ?: JSONObject.NULL)
                            .put("quality", entity?.qualityScore?.toDouble() ?: JSONObject.NULL)
                            .put("personId", entity?.personId ?: JSONObject.NULL)
                            .put("box", JSONArray(listOf(box.left, box.top, box.right, box.bottom)))
                            .put("outline", JSONArray(outlines[id].orEmpty().map { listOf(it.x, it.y) })))
                    }
                    val rowObj = JSONObject().put("file", file.name).put("labels", JSONArray(labels))
                        .put("subjects", subjects)
                    if (traceLines != null) rowObj.put("trace", JSONArray(traceLines))
                    out.appendLine(rowObj.toString())
                    out.flush()
                  } catch (t: Throwable) {
                    out.appendLine(JSONObject().put("file", file.name).put("error", t.toString())
                        .put("subjects", JSONArray()).toString())
                    out.flush()
                  }
                }
            }
        } finally {
            manager.releaseHeavyAiModelsIfIdle()
            db.close()
            // CRITICAL: unlink the models symlink BEFORE deleteRecursively(), because Kotlin's
            // File.deleteRecursively() follows directory symlinks and would wipe no_backup/models!
            runCatching { Files.deleteIfExists(File(workDir, "models").toPath()) }
            workDir.deleteRecursively()
        }
        return fixtures.size
    }
}
