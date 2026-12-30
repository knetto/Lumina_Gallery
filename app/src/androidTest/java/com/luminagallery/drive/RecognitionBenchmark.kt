package com.luminagallery.drive

import android.app.Activity
import android.app.Instrumentation
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.PackageManager
import android.database.DatabaseErrorHandler
import android.database.sqlite.SQLiteDatabase
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import androidx.core.content.FileProvider
import androidx.room.Room
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.luminagallery.drive.data.local.GalleryDatabase
import com.luminagallery.drive.data.local.entity.BackgroundFaceMemoryEntity
import com.luminagallery.drive.data.local.entity.UNLINKED_BACKGROUND_FACE_SUFFIX
import com.luminagallery.drive.data.local.entity.DetectedFaceEntity
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.PhotoSmartIndexEntity
import com.luminagallery.drive.data.local.entity.SavedPersonAnchorEntity
import com.luminagallery.drive.data.local.entity.SavedPersonMemoryEntity
import com.luminagallery.drive.data.repository.ai.AiModelStorage
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.abs
import kotlin.math.sqrt
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.file.Files
import kotlin.coroutines.Continuation
import kotlin.coroutines.intrinsics.suspendCoroutineUninterceptedOrReturn

/** Emulator-only fixture runner. Uses a fresh Room database and private, disposable model/crop cache. */
class RecognitionBenchmark : Instrumentation() {
    private var selected = emptySet<String>()
    private var skipOutlines = false
    private var resultsName = "results.jsonl"
    private var mode = "recognition"
    private var tapXArg = 0.5f
    private var tapYArg = 0.5f
    private var enableTrace = false
    private var useDownloadedModels = true
    private var viewerSeedResults: String? = null
    private var relativePath: String? = null
    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        selected = arguments?.getString("fixtures").orEmpty().split(',').filter { it.isNotBlank() }.toSet()
        skipOutlines = arguments?.getString("skipOutlines") == "true"
        resultsName = arguments?.getString("results")?.takeIf { it.isNotBlank() } ?: "results.jsonl"
        mode = arguments?.getString("mode")?.takeIf { it.isNotBlank() } ?: "recognition"
        tapXArg = arguments?.getString("tapX")?.toFloatOrNull() ?: 0.5f
        tapYArg = arguments?.getString("tapY")?.toFloatOrNull() ?: 0.5f
        enableTrace = arguments?.getString("trace") == "true"
        useDownloadedModels = arguments?.getString("bundledOnly") != "true"
        viewerSeedResults = arguments?.getString("viewerSeedResults")
        relativePath = arguments?.getString("relativePath")
        start()
    }

    override fun onStart() {
        waitForIdleSync()
        if (mode == "webgpuBench") {
            val report = runCatching { runWebGpuBench() }
                .fold({ it }, { it.stackTraceToString() })
            Log.i("WebGpuBench", "\n$report")
            finish(Activity.RESULT_OK, Bundle().apply {
                putString("stream", report)
            })
            return
        }
        val result = runCatching {
            when (mode) {
                "petCrop" -> checkPetAvatarOwnership()
                "semanticCache" -> runBlocking { checkSemanticCacheWrites() }
                "confirmation" -> runBlocking { checkConfirmationLearning() }
                "recovery" -> runBlocking { checkRetroactiveRecovery() }
                "paradeScenario" -> runBlocking { runParadeScenario() }
                "unnamedParadeAudit" -> runBlocking { runUnnamedParadeAudit() }
                "v21017Audit" -> runBlocking { runV21017RealPhoneAudit() }
                "faceScanMigration" -> runBlocking { checkFaceScanMigration() }
                else -> runBlocking { scanFixtures() }
            }
        }
        finish(if (result.isSuccess) Activity.RESULT_OK else Activity.RESULT_CANCELED, Bundle().apply {
            putString("stream", result.fold({ "Scored $it fixtures" }, { it.stackTraceToString() }))
        })
    }

    private fun runWebGpuBench(): String {
        val sb = StringBuilder()
        val pm = targetContext.packageManager
        val hasVulkan11 = pm.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_VERSION, 0x00401000)
        sb.appendLine("ENV sdk=${Build.VERSION.SDK_INT} abi=${Build.SUPPORTED_ABIS.joinToString()} vulkan11=$hasVulkan11")
        val env = OrtEnvironment.getEnvironment()
        data class Spec(val name: String, val inputNameHint: String, val shape: LongArray, val isInt8: Boolean)
        val specs = listOf(
            Spec("w600k_mbf.onnx", "input.1", longArrayOf(2, 3, 112, 112), isInt8 = false),
            Spec("face_detection_scrfd_2.5g.onnx", "input.1", longArrayOf(1, 3, 640, 640), isInt8 = false),
            Spec("adaface_ir_101_fp16.onnx", "input", longArrayOf(2, 3, 112, 112), isInt8 = false),
            Spec("face_detection_scrfd_10g.onnx", "input.1", longArrayOf(1, 3, 640, 640), isInt8 = false),
            Spec("siglip2_base_256_vision_int8.onnx", "pixel_values", longArrayOf(1, 3, 256, 256), isInt8 = true),
            Spec("depth_anything_v2_vits_int8.onnx", "pixel_values", longArrayOf(1, 3, 252, 252), isInt8 = true)
        )
        for (spec in specs) {
            val tmpPush = File("/data/local/tmp/bench_models/${spec.name}")
            val resolved = if (tmpPush.isFile && tmpPush.length() > 100_000L) tmpPush
            else AiModelStorage.resolveModelFile(targetContext, spec.name, minBytes = 100_000L)
            if (resolved == null) {
                sb.appendLine("${spec.name}: MISSING")
                continue
            }
            val elemCount = spec.shape.fold(1L) { a, b -> a * b }.toInt()
            val buf = ByteBuffer.allocateDirect(elemCount * Float.SIZE_BYTES).order(ByteOrder.nativeOrder()).asFloatBuffer()
            for (i in 0 until elemCount) buf.put((i % 29 - 14) * 0.06f)

            fun flattenFirst(sess: OrtSession): FloatArray {
                buf.rewind()
                val inName = sess.inputNames.firstOrNull() ?: spec.inputNameHint
                return OnnxTensor.createTensor(env, buf, spec.shape).use { t ->
                    sess.run(mapOf(inName to t)).use { res ->
                        val ot = res.firstOrNull()?.value as? OnnxTensor
                            ?: return@use FloatArray(0)
                        val fb = ot.floatBuffer
                        FloatArray(fb.remaining()).also { fb.get(it) }
                    }
                }
            }

            fun medianMs(sess: OrtSession, runs: Int = 5): Pair<Long, FloatArray> {
                val out0 = flattenFirst(sess)
                val times = LongArray(runs)
                for (r in 0 until runs) {
                    val t0 = SystemClock.elapsedRealtime()
                    flattenFirst(sess)
                    times[r] = SystemClock.elapsedRealtime() - t0
                }
                times.sort()
                return times[runs / 2] to out0
            }

            var cpuMed = -1L
            var cpuVec = FloatArray(0)
            val cpuRes = runCatching {
                OnnxRuntimeSupport.createSessionWithFallback(
                    env = env,
                    modelPath = resolved.absolutePath,
                    intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                    enableXnnpack = false,
                    enableNnapi = false,
                    isQuantizedInt8 = spec.isInt8,
                    hasStaticShape = false,
                    minimizeMemory = false,
                    enableWebGpu = false
                ).use { sess ->
                    val (m, v) = medianMs(sess)
                    cpuMed = m
                    cpuVec = v
                }
            }
            if (cpuRes.isFailure) {
                sb.appendLine("${spec.name}: CPU_ERR=${cpuRes.exceptionOrNull()?.message}")
                continue
            }

            val gpuRes = runCatching {
                OrtSession.SessionOptions().use { opts ->
                    OnnxRuntimeSupport.configureSessionOptions(
                        opts = opts,
                        intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                        enableXnnpack = false,
                        isQuantizedInt8 = spec.isInt8,
                        hasStaticShape = false,
                        minimizeMemory = false
                    )
                    opts.addWebGPU(mapOf("preferredLayout" to "NHWC", "validationMode" to "disabled"))
                    env.createSession(resolved.absolutePath, opts).use { sess ->
                        medianMs(sess)
                    }
                }
            }
            if (gpuRes.isFailure) {
                sb.appendLine("${spec.name}: CPU=${cpuMed}ms | WebGPU=ERR(${gpuRes.exceptionOrNull()?.message})")
            } else {
                val (gpuMed, gpuVec) = gpuRes.getOrThrow()
                val parity = OnnxRuntimeSupport.isVectorParityAcceptable(cpuVec, gpuVec)
                var dot = 0.0; var na = 0.0; var nb = 0.0
                for (i in 0 until minOf(cpuVec.size, gpuVec.size)) {
                    val a = cpuVec[i].toDouble(); val b = gpuVec[i].toDouble()
                    dot += a * b; na += a * a; nb += b * b
                }
                val cos = if (na > 0 && nb > 0) dot / (sqrt(na) * sqrt(nb)) else 0.0
                val normDiff = if (na > 0) abs(sqrt(nb) - sqrt(na)) / sqrt(na) else 1.0
                sb.appendLine(
                    "${spec.name}: CPU=${cpuMed}ms | WebGPU=${gpuMed}ms | parity=$parity | cos=${
                        String.format(Locale.US, "%.5f", cos)
                    } | normDiff=${String.format(Locale.US, "%.4f", normDiff)}"
                )
            }
        }
        return sb.toString().trim()
    }

    private suspend fun checkFaceScanMigration(): Int {
        val directory = Files.createTempDirectory(targetContext.cacheDir.toPath(), "face-scan-migration-").toFile()
        val databaseFile = File(directory, "legacy.db")
        val isolatedContext = object : ContextWrapper(targetContext) {
            override fun getApplicationContext(): Context = this
            override fun getDatabasePath(name: String): File = databaseFile
            override fun openOrCreateDatabase(
                name: String, mode: Int, factory: SQLiteDatabase.CursorFactory?
            ): SQLiteDatabase = SQLiteDatabase.openOrCreateDatabase(databaseFile, factory)

            override fun openOrCreateDatabase(
                name: String, mode: Int, factory: SQLiteDatabase.CursorFactory?, errorHandler: DatabaseErrorHandler?
            ): SQLiteDatabase = SQLiteDatabase.openOrCreateDatabase(databaseFile.path, factory, errorHandler)
        }
        try {
            val schema = context.assets.open("com.luminagallery.drive.data.local.GalleryDatabase/22.json")
                .bufferedReader().use { JSONObject(it.readText()).getJSONObject("database") }
            SQLiteDatabase.openOrCreateDatabase(databaseFile, null).use { legacy ->
                val entities = schema.getJSONArray("entities")
                for (i in 0 until entities.length()) {
                    val entity = entities.getJSONObject(i)
                    val table = entity.getString("tableName")
                    legacy.execSQL(entity.getString("createSql").replace("\${TABLE_NAME}", table))
                    val indices = entity.optJSONArray("indices") ?: continue
                    for (j in 0 until indices.length()) {
                        legacy.execSQL(indices.getJSONObject(j).getString("createSql").replace("\${TABLE_NAME}", table))
                    }
                }
                val setup = schema.getJSONArray("setupQueries")
                for (i in 0 until setup.length()) legacy.execSQL(setup.getString(i))
                legacy.execSQL("""
                    INSERT INTO photo_smart_index VALUES ('photo', 5, 1, 'Portrait', 'portrait', 0, 10, X'0102')
                """.trimIndent())
                legacy.execSQL("""
                    INSERT INTO person_clusters VALUES ('person', 'Saved name', 0, 1, 'linked', 'photo', NULL,
                        X'0000803F', 1, 10, NULL, 'HUMAN', 'STANDARD', 0, 0, X'', X'')
                """.trimIndent())
                legacy.execSQL("""
                    INSERT INTO detected_faces VALUES
                        ('linked', 'photo', 'person', X'0000803F', .1, .2, .3, .4, .9, 'saved.jpg', 0, 10, 'STANDARD', 0, 1, 0),
                        ('excluded', 'photo', NULL, X'', .5, .2, .7, .4, .8, NULL, 1, 10, 'STANDARD', 0, 0, 0)
                """.trimIndent())
                legacy.version = 22
            }
            val upgraded = GalleryDatabase.build(isolatedContext)
            try {
                val dao = upgraded.smartRecognitionDao()
                val originalIndex = checkNotNull(dao.getSmartIndexForPhoto("photo"))
                check(originalIndex == PhotoSmartIndexEntity(
                    "photo", 5, 1, "Portrait", "portrait", false, 10, byteArrayOf(1, 2)
                ))
                val migrated = upgraded.openHelper.readableDatabase
                check(migrated.path == databaseFile.absolutePath && migrated.version == 23)
                val linked = checkNotNull(dao.getFaceById("linked"))
                check(linked.personId == "person" && linked.isUserConfirmed && linked.cropPath == "saved.jpg")
                val person = checkNotNull(dao.getPersonById("person"))
                check(person.name == "Saved name" && person.isFavorite && person.coverFaceId == "linked")
                check(dao.getFaceById("excluded")?.isExcludedByUser == true)
                check(dao.getLegacyActiveFaceBoxesForPrune(2).map { it.faceId } == listOf("linked"))
                dao.upsertSmartIndex(listOf(originalIndex.copy(faceScanRevision = 2)))
                check(dao.getLegacyActiveFaceBoxesForPrune(2).isEmpty())
            } finally {
                upgraded.close()
            }
            return 1
        } finally {
            SQLiteDatabase.deleteDatabase(databaseFile)
            directory.delete()
        }
    }

    private fun checkPetAvatarOwnership(): Int {
        val sizes = listOf(32, 96, 192)
        for (size in sizes) {
            val mutable = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
            val source = try {
                mutable.eraseColor(Color.MAGENTA)
                checkNotNull(mutable.copy(Bitmap.Config.ARGB_8888, false))
            } finally {
                mutable.recycle()
            }
            try {
                val avatar = SmartRecognitionManager.createPetAvatarBitmap(source, FaceBox(0f, 0f, 1f, 1f))
                try {
                    check(avatar !== source && avatar.width == 192 && avatar.height == 192)
                } finally {
                    avatar.recycle()
                }
                check(!source.isRecycled && source.getPixel(0, 0) == Color.MAGENTA)
            } finally {
                source.recycle()
            }
        }
        return sizes.size
    }

    private suspend fun checkSemanticCacheWrites(): Int {
        val app = targetContext.applicationContext
        val db = Room.inMemoryDatabaseBuilder(app, GalleryDatabase::class.java).build()
        try {
            val dao = db.smartRecognitionDao()
            val initial = PhotoSmartIndexEntity("photo", 5, 1, "Portrait", "portrait", false, 10)
            val rescan = initial.copy(faceCount = 3, labelsCsv = "Family", labelSearchTokens = "family", indexedAtEpochMs = 20)
            val embedding = byteArrayOf(2, 4, 6)
            dao.upsertSmartIndex(listOf(initial))
            dao.upsertSmartIndex(listOf(rescan))
            check(dao.cacheSemanticEmbeddingForScan("photo", initial.indexedAtEpochMs, embedding) == 0)
            check(dao.getSmartIndexForPhoto("photo") == rescan)
            check(dao.cacheSemanticEmbeddingForScan("photo", rescan.indexedAtEpochMs, embedding) == 1)
            check(dao.cacheSemanticEmbeddingForScan("photo", rescan.indexedAtEpochMs, byteArrayOf(1, 1, 1)) == 0)
            check(dao.getSmartIndexForPhoto("photo") == rescan.copy(semanticEmbeddingBlob = embedding))
            check(dao.cacheSemanticEmbeddingForScan("missing", rescan.indexedAtEpochMs, embedding) == 0)
            check(dao.getSmartIndexForPhoto("missing") == null)
        } finally {
            db.close()
        }
        return 3
    }

    private suspend fun checkRetroactiveRecovery(): Int {
        val app = targetContext.applicationContext as LuminaApplication
        val db = Room.inMemoryDatabaseBuilder(app, GalleryDatabase::class.java).build()
        val c = app.container
        val manager = SmartRecognitionManager(app, db, c.localMediaRepository, c.offlineMediaManager,
            c.preferencesManager, c.okHttpClient, c.driveApiService, c.networkMonitor)
        try {
            val dao = db.smartRecognitionDao()
            val t = 10_000_000L
            fun vector(i: Int) = FaceClusteringEngine.encodeEmbedding(FloatArray(512).also { it[i] = 1f })
            val query = FaceClusteringEngine.encodeEmbedding(FloatArray(512).also {
                it[0] = 0.53f
                it[2] = kotlin.math.sqrt(1f - it[0] * it[0])
            })
            val companion = PersonClusterEntity("A", name = "", centroidBlob = vector(1),
                sampleCount = 3, updatedAtEpochMs = t)
            dao.upsertPerson(companion)
            val a = DetectedFaceEntity("old-a", "old", "A", vector(1), .1f, .1f, .2f, .2f,
                .9f, null, detectedAtEpochMs = t, photoEpochMs = t)
            val uncertain = a.copy(faceId = "old-b$UNLINKED_BACKGROUND_FACE_SUFFIX", personId = null,
                embeddingBlob = query, bboxLeft = .5f, bboxRight = .6f, isNoDrift = true)
            val excluded = uncertain.copy(faceId = "excluded", itemId = "skip", isExcludedByUser = true)
            dao.upsertFaces(listOf(a, uncertain, excluded))
            val memory = BackgroundFaceMemoryEntity("1", "old", query, .5f, .1f, .6f, .2f,
                .9f, detectedAtEpochMs = t, photoEpochMs = t)
            dao.upsertBackgroundFaceMemories(listOf(memory, memory.copy(bgFaceId = "2",
                itemId = "skip", embeddingBlob = vector(0))))
            check(manager.promoteBackgroundMatchesForRecurringPeople() == 0)
            val anchor = companion.copy(personId = "B", centroidBlob = vector(0), sampleCount = 2)
            dao.upsertPerson(anchor)
            for (i in 1..2) {
                val later = a.copy(itemId = "new$i", faceId = "a$i", photoEpochMs = t + i * 60_000L)
                dao.upsertFaces(listOf(later, later.copy(faceId = "b$i", personId = "B",
                    bboxLeft = .5f, bboxRight = .6f, embeddingBlob = vector(0))))
            }
            check(manager.promoteBackgroundMatchesForRecurringPeople() == 1)
            val recovered = checkNotNull(dao.getFaceById(uncertain.faceId))
            check(recovered.personId == "B" && recovered.isNoDrift)
            check(dao.getFaceById(excluded.faceId) == excluded)
            check(dao.getFacesForPhotos(listOf("old")).size == 2)
            check(dao.trustedEventParticipants().none { it.itemId == "old" && it.personId == "B" })
            check(checkNotNull(dao.getPersonById("B")).centroidBlob.contentEquals(anchor.centroidBlob))
            check(manager.promoteBackgroundMatchesForRecurringPeople() == 0)
            return 1
        } finally {
            db.close()
        }
    }

    private suspend fun checkConfirmationLearning(): Int {
        val app = targetContext.applicationContext as LuminaApplication
        val db = Room.inMemoryDatabaseBuilder(app, GalleryDatabase::class.java).build()
        val c = app.container
        val manager = SmartRecognitionManager(app, db, c.localMediaRepository, c.offlineMediaManager,
            c.preferencesManager, c.okHttpClient, c.driveApiService, c.networkMonitor)
        try {
            val dao = db.smartRecognitionDao()
            val cases = listOf(PersonClusterEntity.KIND_HUMAN to 512, PersonClusterEntity.KIND_PET_DOG to 608)
            for ((kind, dimension) in cases) {
                val memoryId = "$kind-memory"
                val core = FloatArray(dimension).apply { this[0] = 1f }
                val confirmed = FloatArray(dimension).apply {
                    this[0] = 0.6f
                    this[1] = 0.8f
                }
                val unrelated = FloatArray(dimension).apply { this[2] = 1f }
                val negatives = FaceClusteringEngine.encodeNegativePrototypes(listOf(confirmed, unrelated))
                val oldPrototypes = FaceClusteringEngine.encodePrototypes(listOf(FaceClusteringEngine.FacePrototype(core)))
                dao.upsertPerson(PersonClusterEntity(kind, name = kind, centroidBlob = FaceClusteringEngine.encodeEmbedding(core),
                    updatedAtEpochMs = 1, memoryId = memoryId, entityKind = kind, prototypesBlob = oldPrototypes,
                    negativePrototypesBlob = negatives))
                dao.upsertSavedPersonMemory(SavedPersonMemoryEntity(memoryId, name = kind, updatedAtEpochMs = 1,
                    entityKind = kind, negativePrototypesBlob = negatives))
                val face = DetectedFaceEntity("$kind-face", "$kind-photo", kind, FaceClusteringEngine.encodeEmbedding(confirmed),
                    0.1f, 0.1f, 0.3f, 0.3f, 0.85f, null, detectedAtEpochMs = 1)
                val blurry = face.copy(faceId = "$kind-blurry", itemId = "$kind-blurry-photo", isNoDrift = true)
                dao.upsertFaces(listOf(face, blurry))
                val oldExclusion = SavedPersonAnchorEntity("$kind-previous-exclusion", memoryId, face.itemId,
                    0.1f, 0.1f, 0.3f, 0.3f, kind, isUserAssigned = true, isExcluded = true, qualityScore = 0.85f,
                    updatedAtEpochMs = 1)
                val otherExclusion = oldExclusion.copy(anchorId = "$kind-other-exclusion", bboxLeft = 0.7f, bboxRight = 0.9f)
                dao.upsertSavedPersonAnchors(listOf(oldExclusion, otherExclusion))

                manager.confirmUncertainFaceForPerson(kind, face.faceId)
                val learned = checkNotNull(dao.getPersonById(kind))
                check(dao.getFaceById(face.faceId)?.isUserConfirmed == true)
                check(learned.centroidBlob.contentEquals(FaceClusteringEngine.encodeEmbedding(core)))
                val positiveBank = FaceClusteringEngine.decodePrototypes(learned.prototypesBlob)
                check(positiveBank.any { FaceClusteringEngine.cosineSimilarity(it.embedding, confirmed) > 0.98f })
                check(FaceClusteringEngine.decodeNegativePrototypes(learned.negativePrototypesBlob).single().contentEquals(unrelated))
                val memory = checkNotNull(dao.getSavedPersonMemoryById(memoryId))
                check(memory.negativePrototypesBlob.contentEquals(learned.negativePrototypesBlob))
                val anchors = dao.getAnchorsForMemory(memoryId)
                check(anchors.any { it.itemId == face.itemId && it.isUserAssigned && !it.isExcluded })
                check(anchors.filter { it.isExcluded }.single().anchorId == otherExclusion.anchorId)

                manager.confirmUncertainFaceForPerson(kind, face.faceId)
                manager.confirmUncertainFaceForPerson(kind, blurry.faceId)
                check(dao.getFaceById(blurry.faceId)?.isUserConfirmed == true)
                check(dao.getAnchorsForMemory(memoryId).any { it.itemId == blurry.itemId && it.isUserAssigned && !it.isExcluded })
                check(checkNotNull(dao.getPersonById(kind)).prototypesBlob.contentEquals(learned.prototypesBlob))
            }
            return cases.size
        } finally {
            db.close()
        }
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
        if (useDownloadedModels && realModels.isDirectory) {
            runCatching { Files.createSymbolicLink(File(workDir, "models").toPath(), realModels.toPath()) }
        }
        val isolated = object : ContextWrapper(app) {
            override fun getNoBackupFilesDir() = workDir
            override fun getSharedPreferences(name: String, mode: Int) =
                app.getSharedPreferences("recognition-benchmark-$name", Context.MODE_PRIVATE)
        }
        val db = Room.inMemoryDatabaseBuilder(app, GalleryDatabase::class.java).build()
        val c = app.container
        // Prevent any scheduled app background scan from competing for RAM with benchmark models.
        runCatching { c.smartRecognitionManager.pauseLibraryScan() }
        runCatching { androidx.work.WorkManager.getInstance(app).cancelAllWork() }
        val manager = SmartRecognitionManager(isolated, db, c.localMediaRepository, c.offlineMediaManager,
            c.preferencesManager, c.okHttpClient, c.driveApiService, c.networkMonitor)
        var knownPrintReference: PersonClusterEntity? = null
        val savedViewerScans = viewerSeedResults?.let { name ->
            File(root, name).readLines().filter { it.isNotBlank() }.map(::JSONObject)
                .associateBy { it.getString("file") }
        }.orEmpty()
        try {
            File(root, resultsName).bufferedWriter().use { out ->
                for (file in fixtures) {
                  try {
                    val item = MediaItem(id = "benchmark-${file.name}", parentId = "benchmark",
                        name = file.name, mimeType = if (file.extension.equals("png", true)) "image/png" else "image/jpeg",
                        mediaType = MediaType.PHOTO,
                        sizeBytes = file.length(), createdTimeEpochMs = 0L, monthYearLabel = "",
                        fullDateLabel = "", thumbnailLink = null, width = null, height = null,
                        rotation = null, durationMillis = null,
                        exif = ExifMetadata(null, null, null, null, null, null, null, null), isLocal = true,
                        localContentUri = FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file).toString(),
                        relativePath = relativePath)
                    if (mode == "tapFace") {
                        val tapTrace = if (enableTrace) ArrayList<String>(32) else null
                        manager.diagnosticTraceSink = tapTrace?.let { list -> { line -> list.add(line) } }
                        val res = try {
                            manager.rescanFaceOrPetRegion(
                                item = item,
                                tapNormX = tapXArg,
                                tapNormY = tapYArg,
                                allowManualBoxLink = false
                            )
                        } finally {
                            manager.diagnosticTraceSink = null
                        }
                        val rowObj = JSONObject()
                            .put("file", file.name)
                            .put("tapX", tapXArg.toDouble())
                            .put("tapY", tapYArg.toDouble())
                            .put("found", res?.foundByDetector == true)
                            .put("kind", res?.entityKind ?: JSONObject.NULL)
                            .put("status", res?.statusLabel ?: JSONObject.NULL)
                            .put("box", res?.box?.let { b -> JSONArray(listOf(b.left, b.top, b.right, b.bottom)) } ?: JSONObject.NULL)
                        if (tapTrace != null) rowObj.put("trace", JSONArray(tapTrace))
                        out.appendLine(rowObj.toString())
                        out.flush()
                        continue
                    }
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
                    val concurrentSeed = if (mode == "concurrentRescan") {
                        checkNotNull(savedViewerScans[file.name])
                    } else null
                    var injectedLibraryResult = false
                    manager.diagnosticTraceSink = if (traceLines != null || concurrentSeed != null) ({ line ->
                        traceLines?.add(line)
                        if (concurrentSeed != null && !injectedLibraryResult && line.startsWith("START ")) {
                            injectedLibraryResult = true
                            val faces = seedViewerFaces(item.id, concurrentSeed)
                            runBlocking {
                                val dao = db.smartRecognitionDao()
                                dao.upsertFaces(faces)
                                dao.upsertSmartIndex(listOf(PhotoSmartIndexEntity(
                                    item.id, 0L, faces.size, "Library scan", "library", false, 1L,
                                    faceScanRevision = concurrentSeed.optInt("faceScanRevision", 0)
                                )))
                            }
                        }
                    }) else null
                    var initialFaceCount: Int? = null
                    var beforeRescan: List<DetectedFaceEntity>? = null
                    var beforeCleanup: List<DetectedFaceEntity>? = null
                    val labels = try {
                        val initialLabels = if (mode == "viewerUpgrade") {
                            val previous = checkNotNull(savedViewerScans[file.name])
                            val previousFaces = seedViewerFaces(item.id, previous)
                            val dao = db.smartRecognitionDao()
                            dao.upsertFaces(previousFaces)
                            dao.upsertSmartIndex(listOf(PhotoSmartIndexEntity(
                                item.id, 0L, previousFaces.size, "Legacy", "legacy", false, 1L,
                                faceScanRevision = previous.optInt("faceScanRevision", 0)
                            )))
                            initialFaceCount = previousFaces.size
                            check(manager.needsViewerFaceScan(item.id))
                            manager.refreshFacesForViewer(item)
                            check(!manager.needsViewerFaceScan(item.id))
                            val refreshedFaces = manager.getActiveFacesForPhotos(listOf(item.id)).toSet()
                            val refreshedIndex = checkNotNull(dao.getSmartIndexForPhoto(item.id))
                            check(refreshedFaces.containsAll(previousFaces))
                            check(refreshedIndex.labelsCsv == "Legacy" && refreshedIndex.indexedAtEpochMs == 1L)
                            manager.refreshFacesForViewer(item)
                            check(manager.getActiveFacesForPhotos(listOf(item.id)).toSet() == refreshedFaces)
                            check(dao.getSmartIndexForPhoto(item.id) == refreshedIndex)
                            listOf("Legacy")
                        } else if (mode == "freshRescan" || mode == "freshViewer" || concurrentSeed != null) {
                            if (mode == "freshViewer") manager.refreshFacesForViewer(item) else manager.rescanPhotoDeep(item)
                            db.smartRecognitionDao().getSmartIndexForPhoto(item.id)?.labelsCsv
                                .orEmpty().split(',').filter { it.isNotBlank() }
                        } else {
                            manager.analyzePhotoOnDemand(item)
                        }
                        if (mode == "rescan") {
                            val initial = manager.getActiveFacesForPhotos(listOf(item.id))
                            beforeRescan = initial
                            initialFaceCount = initial.size
                            manager.rescanPhotoDeep(item)
                        }
                        if (mode == "maintenance") {
                            beforeCleanup = manager.getActiveFacesForPhotos(listOf(item.id))
                            runInstantCrowdCleanup(manager)
                        }
                        initialLabels
                    } finally {
                        manager.diagnosticTraceSink = null
                    }
                    val index = checkNotNull(db.smartRecognitionDao().getSmartIndexForPhoto(item.id)) {
                        "No index entry for ${file.name} (${file.length()} bytes)."
                    }
                    val faces = manager.getActiveFacesForPhotos(listOf(item.id))
                    if (mode == "knownPrint") {
                        val dao = db.smartRecognitionDao()
                        val personId = checkNotNull(faces.single().personId)
                        val person = checkNotNull(dao.getPersonById(personId))
                        if (file.name.startsWith("00-reference")) {
                            val named = person.copy(name = "Fixture reference")
                            dao.upsertPerson(named)
                            knownPrintReference = named
                        } else {
                            val reference = checkNotNull(knownPrintReference)
                            check(personId == reference.personId && faces.single().isNoDrift)
                            check(person.centroidBlob.contentEquals(reference.centroidBlob))
                            check(person.prototypesBlob.contentEquals(reference.prototypesBlob))
                            check(person.coverFaceId == reference.coverFaceId)
                        }
                    }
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
                        .put("subjects", subjects).put("faceScanRevision", index.faceScanRevision)
                    if (concurrentSeed != null) {
                        check(injectedLibraryResult && index.indexedAtEpochMs > 1L)
                        rowObj.put("replacedConcurrentLibraryResult", true)
                    }
                    if (initialFaceCount != null) rowObj.put("initialFaceCount", initialFaceCount)
                    beforeRescan?.let { before ->
                        rowObj.put("beforeRescan", JSONArray(before.filter { !it.faceId.contains("_pet") }.map {
                            listOf(it.bboxLeft, it.bboxTop, it.bboxRight, it.bboxBottom)
                        }))
                    }
                    beforeCleanup?.let { before ->
                        rowObj.put("beforeCleanup", JSONArray(before.filter { !it.faceId.contains("_pet") }.map {
                            listOf(it.bboxLeft, it.bboxTop, it.bboxRight, it.bboxBottom)
                        }))
                    }
                    if (traceLines != null) {
                        rowObj.put("trace", JSONArray(traceLines))
                        val bgRows = db.smartRecognitionDao().getBackgroundFaceMemoriesForItem(item.id)
                        val bgArr = JSONArray()
                        for (bg in bgRows) {
                            bgArr.put(
                                JSONObject()
                                    .put("bgFaceId", bg.bgFaceId)
                                    .put("quality", bg.qualityScore.toDouble())
                                    .put("box", JSONArray(listOf(bg.bboxLeft, bg.bboxTop, bg.bboxRight, bg.bboxBottom)))
                            )
                        }
                        rowObj.put("bgMemories", bgArr)
                    }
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

    private fun seedViewerFaces(itemId: String, previous: JSONObject): List<DetectedFaceEntity> {
        val subjects = previous.getJSONArray("subjects")
        return (0 until subjects.length()).map { index ->
            val face = subjects.getJSONObject(index)
            val box = face.getJSONArray("box")
            DetectedFaceEntity(
                faceId = face.getString("faceId"),
                itemId = itemId,
                personId = null,
                embeddingBlob = ByteArray(0),
                bboxLeft = box.getDouble(0).toFloat(),
                bboxTop = box.getDouble(1).toFloat(),
                bboxRight = box.getDouble(2).toFloat(),
                bboxBottom = box.getDouble(3).toFloat(),
                qualityScore = face.optDouble("quality", 0.5).toFloat(),
                cropPath = null,
                detectedAtEpochMs = 1L
            )
        }
    }

    // Replay the actual cleanup on both the shipped APK and the candidate without modifying the
    // remaining photo data or testing through a separate implementation of the pruning rules.
    private suspend fun runInstantCrowdCleanup(manager: SmartRecognitionManager): Unit =
        suspendCoroutineUninterceptedOrReturn { continuation ->
            SmartRecognitionManager::class.java.getDeclaredMethod(
                "pruneOrphanAndMicroscopicCrowdSpecksInstant", Boolean::class.javaPrimitiveType,
                Continuation::class.java
            ).apply { isAccessible = true }.invoke(manager, true, continuation)
        }

    private suspend fun runParadeScenario(): Int {
        val app = targetContext.applicationContext as LuminaApplication
        val root = File(app.cacheDir, "shared_media/recognition-benchmark")
        val workDir = Files.createTempDirectory(root.toPath(), "parade-").toFile()
        val realModels = File(app.noBackupFilesDir, "models")
        if (useDownloadedModels && realModels.isDirectory) {
            runCatching { Files.createSymbolicLink(File(workDir, "models").toPath(), realModels.toPath()) }
        }
        val isolated = object : ContextWrapper(app) {
            override fun getNoBackupFilesDir() = workDir
            override fun getSharedPreferences(name: String, mode: Int) =
                app.getSharedPreferences("recognition-benchmark-parade-$name", Context.MODE_PRIVATE)
        }
        val db = Room.inMemoryDatabaseBuilder(app, GalleryDatabase::class.java).build()
        val c = app.container
        val manager = SmartRecognitionManager(
            isolated, db, c.localMediaRepository, c.offlineMediaManager,
            c.preferencesManager, c.okHttpClient, c.driveApiService, c.networkMonitor
        )
        fun makeItem(file: File, epochMs: Long) = MediaItem(
            id = "parade-${file.name}",
            parentId = "parade-album",
            name = file.name,
            mimeType = "image/jpeg",
            mediaType = MediaType.PHOTO,
            sizeBytes = file.length(),
            createdTimeEpochMs = epochMs,
            monthYearLabel = "Nov 2022",
            fullDateLabel = "Nov 26, 2022",
            thumbnailLink = null,
            width = null,
            height = null,
            rotation = null,
            durationMillis = null,
            exif = ExifMetadata(null, null, null, null, null, null, null, null),
            isLocal = true,
            localContentUri = FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file).toString(),
            relativePath = "DCIM/Camera/"
        )
        try {
            val baseEpoch = 1669453800000L // 2022-11-26 10:10:00
            val dao = db.smartRecognitionDao()
            // 1) Seed Named "Sinterklaas" via real tap-scan + linkScannedFaceToPerson on 01_sinterklaas_closeup.jpg
            val sintSeedFile = File(root, "01_sinterklaas_closeup.jpg")
            require(sintSeedFile.isFile) { "Missing 01_sinterklaas_closeup.jpg" }
            val sintSeedItem = makeItem(sintSeedFile, baseEpoch)
            val sintTap = checkNotNull(
                manager.rescanFaceOrPetRegion(sintSeedItem, tapNormX = 0.55f, tapNormY = 0.37f, allowManualBoxLink = false)
            ) { "Failed to tap-seed Sinterklaas on 01_sinterklaas_closeup.jpg" }
            val sintPersonId = checkNotNull(
                manager.linkScannedFaceToPerson(sintSeedItem, sintTap, targetPersonId = null, newName = "Sinterklaas")
            ) { "Failed to link Sinterklaas seed" }
            val sintEmb = sintTap.embedding
            val sintTorso = if (sintTap.torsoBlob.isNotEmpty()) FaceClusteringEngine.decodeTorsoDescriptor(sintTap.torsoBlob) else null
            // Probe exact tap face + torso cosine similarities from 01_sinterklaas_closeup to the other 4 Sinterklaas photos!
            val probeTaps = listOf(
                Triple("04_sinterklaas_center.jpg", 0.57f, 0.43f),
                Triple("orig_20221126_101215.jpg", 0.255f, 0.475f),
                Triple("orig_20221126_100759.jpg", 0.298f, 0.542f),
                Triple("sinterklaas_boat_h037.jpg", 0.242f, 0.610f)
            )
            val probeSummary = ArrayList<String>()
            for ((pfName, px, py) in probeTaps) {
                val pf = File(root, pfName)
                if (!pf.isFile) continue
                val pTrace = ArrayList<String>(16)
                manager.diagnosticTraceSink = { line -> pTrace.add(line) }
                val pt = try {
                    manager.rescanFaceOrPetRegion(makeItem(pf, baseEpoch + 60_000L), tapNormX = px, tapNormY = py, allowManualBoxLink = false)
                } finally {
                    manager.diagnosticTraceSink = null
                }
                val pEmb = pt?.embedding
                val pTorso = pt?.torsoBlob?.takeIf { it.isNotEmpty() }?.let { FaceClusteringEngine.decodeTorsoDescriptor(it) }
                val fSim = if (sintEmb != null && pEmb != null && sintEmb.size == pEmb.size) {
                    FaceClusteringEngine.cosineSimilarity(sintEmb, pEmb)
                } else -1f
                val bSim = if (sintTorso != null && pTorso != null && sintTorso.size == pTorso.size) {
                    FaceClusteringEngine.computeTorsoSimilarity(sintTorso, pTorso)
                } else -1f
                val topRank = pt?.rankedMatches?.firstOrNull()?.let { "${it.displayTitle}:${"%.3f".format(Locale.US, it.similarity)}" } ?: "none"
                probeSummary.add("$pfName:found=${pt?.foundByDetector},fSim=${"%.3f".format(Locale.US, fSim)},bSim=${"%.3f".format(Locale.US, bSim)},top=$topRank,tr=${pTrace.joinToString(";")}")
            }
            Log.i("ParadeProbe", probeSummary.joinToString(" | "))
            // Also run rescanPhotoDeep on 01_sinterklaas_closeup.jpg so Sinterklaas gets a real deep torsoBlob in DB
            manager.rescanPhotoDeep(sintSeedItem)

            // 2) Seed an UNNAMED 2-photo same-parade cluster (45s span) for the red-purple hair lady
            //    from orig_20221126_101215.jpg, reproducing her appearing in two parade shots on the phone!
            val brickFile = File(root, "orig_20221126_101215.jpg")
            require(brickFile.isFile) { "Missing orig_20221126_101215.jpg" }
            val ladyTap = checkNotNull(
                manager.rescanFaceOrPetRegion(makeItem(brickFile, baseEpoch - 60_000L), tapNormX = 0.80f, tapNormY = 0.25f, allowManualBoxLink = false)
            ) { "Failed to tap-seed red-hair lady" }
            val ladyEmbBytes = FaceClusteringEngine.encodeEmbedding(checkNotNull(ladyTap.embedding))
            val ladyPid = "person_unnamed_redhair_parade"
            dao.upsertPerson(
                PersonClusterEntity(
                    personId = ladyPid,
                    name = "",
                    isHidden = false,
                    isFavorite = false,
                    coverFaceId = "redhair_seed_1",
                    coverPhotoId = "parade-seed-redhair-1",
                    coverCropPath = ladyTap.cropPath,
                    centroidBlob = ladyEmbBytes,
                    sampleCount = 2,
                    updatedAtEpochMs = baseEpoch,
                    memoryId = null,
                    entityKind = PersonClusterEntity.KIND_HUMAN,
                    ageBand = PersonClusterEntity.AGE_STANDARD,
                    minPhotoEpochMs = baseEpoch - 45_000L,
                    maxPhotoEpochMs = baseEpoch,
                    prototypesBlob = ByteArray(0),
                    embeddingModelVersion = 3
                )
            )
            dao.upsertFaces(
                listOf(
                    DetectedFaceEntity(
                        faceId = "redhair_seed_1",
                        itemId = "parade-seed-redhair-1",
                        personId = ladyPid,
                        embeddingBlob = ladyEmbBytes,
                        bboxLeft = ladyTap.box.left,
                        bboxTop = ladyTap.box.top,
                        bboxRight = ladyTap.box.right,
                        bboxBottom = ladyTap.box.bottom,
                        qualityScore = 0.80f,
                        cropPath = ladyTap.cropPath,
                        detectedAtEpochMs = baseEpoch - 45_000L,
                        photoEpochMs = baseEpoch - 45_000L
                    ),
                    DetectedFaceEntity(
                        faceId = "redhair_seed_2",
                        itemId = "parade-seed-redhair-2",
                        personId = ladyPid,
                        embeddingBlob = ladyEmbBytes,
                        bboxLeft = ladyTap.box.left,
                        bboxTop = ladyTap.box.top,
                        bboxRight = ladyTap.box.right,
                        bboxBottom = ladyTap.box.bottom,
                        qualityScore = 0.80f,
                        cropPath = ladyTap.cropPath,
                        detectedAtEpochMs = baseEpoch,
                        photoEpochMs = baseEpoch
                    )
                )
            )

            // 3) Now run rescanPhotoDeep on all target parade & boat photos and record every detected face!
            val targets = listOf(
                "orig_20221126_101215.jpg" to (baseEpoch + 135_000L),
                "04_sinterklaas_center.jpg" to (baseEpoch + 60_000L),
                "03_parade_branches.jpg" to (baseEpoch + 95_000L),
                "orig_20221126_100759.jpg" to (baseEpoch - 121_000L),
                "sinterklaas_boat_h037.jpg" to (baseEpoch - 150_000L)
            )
            File(root, resultsName).bufferedWriter().use { out ->
                for ((fname, ep) in targets) {
                    val f = File(root, fname)
                    if (!f.isFile) continue
                    val item = makeItem(f, ep)
                    val trace = if (enableTrace) ArrayList<String>(48) else null
                    manager.diagnosticTraceSink = trace?.let { list -> { line -> list.add(line) } }
                    try {
                        manager.rescanPhotoDeep(item)
                    } finally {
                        manager.diagnosticTraceSink = null
                    }
                    val faces = manager.getActiveFacesForPhotos(listOf(item.id))
                    val subs = JSONArray()
                    for (face in faces) {
                        val p = face.personId?.let { dao.getPersonById(it) }
                        subs.put(
                            JSONObject()
                                .put("faceId", face.faceId)
                                .put("personId", face.personId ?: JSONObject.NULL)
                                .put("personName", p?.name ?: JSONObject.NULL)
                                .put("isSint", face.personId == sintPersonId)
                                .put("isRedHair", face.personId == ladyPid)
                                .put("box", JSONArray(listOf(face.bboxLeft, face.bboxTop, face.bboxRight, face.bboxBottom)))
                        )
                    }
                    val row = JSONObject()
                        .put("file", fname)
                        .put("sintPersonId", sintPersonId)
                        .put("subjects", subs)
                    if (trace != null) row.put("trace", JSONArray(trace))
                    out.appendLine(row.toString())
                    out.flush()
                }
                // 4) 4-photo Sinterklaas test: add sinterklaas_boat_h037.jpg to Sinterklaas (simulating user's 4-photo cluster),
                //    then check retroactive auto-link + getPossibleMatchesForPerson("Sinterklaas") + rescan on orig_20221126_100759.jpg!
                val h037File = File(root, "sinterklaas_boat_h037.jpg")
                val boat1File = File(root, "orig_20221126_100759.jpg")
                if (h037File.isFile && boat1File.isFile) {
                    val h037Item = makeItem(h037File, baseEpoch - 150_000L)
                    val h037Tap = manager.rescanFaceOrPetRegion(h037Item, tapNormX = 0.242f, tapNormY = 0.610f, allowManualBoxLink = false)
                    val boat1Tap = manager.rescanFaceOrPetRegion(makeItem(boat1File, baseEpoch - 121_000L), tapNormX = 0.298f, tapNormY = 0.542f, allowManualBoxLink = false)
                    val boatPairSim = if (h037Tap?.embedding != null && boat1Tap?.embedding != null && h037Tap.embedding.size == boat1Tap.embedding.size) {
                        FaceClusteringEngine.cosineSimilarity(h037Tap.embedding, boat1Tap.embedding)
                    } else -1f
                    // Check if orig_20221126_100759.jpg ALREADY has a prompt or auto-link BEFORE adding h037!
                    val preAddPrompts = manager.getPossibleMatchesForPerson(sintPersonId, visibleItemIds = setOf(makeItem(boat1File, baseEpoch - 121_000L).id))
                    val preAddBgRows = dao.getBackgroundFaceMemoriesPage(limit = 50, offset = 0).filter { it.itemId == makeItem(boat1File, baseEpoch - 121_000L).id }
                    if (h037Tap != null && h037Tap.canLink) {
                        manager.linkScannedFaceToPerson(h037Item, h037Tap, targetPersonId = sintPersonId)
                    }
                    val boat1Item = makeItem(boat1File, baseEpoch - 121_000L)
                    val retroFacesBeforeRescan = manager.getActiveFacesForPhotos(listOf(boat1Item.id))
                    val trace4 = if (enableTrace) ArrayList<String>(48) else null
                    manager.diagnosticTraceSink = trace4?.let { list -> { line -> list.add(line) } }
                    try {
                        manager.rescanPhotoDeep(boat1Item)
                    } finally {
                        manager.diagnosticTraceSink = null
                    }
                    val boat1Faces = manager.getActiveFacesForPhotos(listOf(boat1Item.id))
                    val sintPrompts = manager.getPossibleMatchesForPerson(sintPersonId, visibleItemIds = setOf(boat1Item.id))
                    val bgRowsBoat1 = dao.getBackgroundFaceMemoriesPage(limit = 50, offset = 0).filter { it.itemId == boat1Item.id }
                    val subs4 = JSONArray()
                    for (face in boat1Faces) {
                        val p = face.personId?.let { dao.getPersonById(it) }
                        subs4.put(
                            JSONObject()
                                .put("faceId", face.faceId)
                                .put("personName", p?.name ?: JSONObject.NULL)
                                .put("isSint", face.personId == sintPersonId)
                                .put("box", JSONArray(listOf(face.bboxLeft, face.bboxTop, face.bboxRight, face.bboxBottom)))
                        )
                    }
                    val row4 = JSONObject()
                        .put("file", "boat1_after_4photo_sint")
                        .put("boatPairSim", boatPairSim.toDouble())
                        .put("boat1TapBox", boat1Tap?.box?.let { JSONArray(listOf(it.left, it.top, it.right, it.bottom)) } ?: JSONObject.NULL)
                        .put("h037TapBox", h037Tap?.box?.let { JSONArray(listOf(it.left, it.top, it.right, it.bottom)) } ?: JSONObject.NULL)
                        .put("preAddPromptsCount", preAddPrompts.size)
                        .put("preAddPromptsTopSim", preAddPrompts.firstOrNull()?.similarity?.toDouble() ?: -1.0)
                        .put("preAddBgRows", preAddBgRows.map { it.bgFaceId }.joinToString(","))
                        .put("retroFacesBeforeRescan", retroFacesBeforeRescan.size)
                        .put("bgRowsSaved", bgRowsBoat1.map { it.bgFaceId }.joinToString(","))
                        .put("sintPromptsCount", sintPrompts.size)
                        .put("sintPromptsTopSim", sintPrompts.firstOrNull()?.similarity?.toDouble() ?: -1.0)
                        .put("subjects", subs4)
                    if (trace4 != null) row4.put("trace", JSONArray(trace4))
                    out.appendLine(row4.toString())
                    out.flush()
                }
                // 5) End-to-end `_bg_masked_` prompt & unnamed isolation check:
                //    Scan orig_20221126_100759.jpg as a fresh item when only an unrelated Named person
                //    ("OtherNamed") exists (so Sinterklaas doesn't auto-link and is silently archived as `_bg_masked_`).
                //    Verify:
                //      a) 0 visible faces saved on that photo, and `_bg_masked_` IS stored in background_face_memory.
                //      b) An UNNAMED cluster with a borderline 0.43-sim vector gets 0 prompts from `_bg_masked_`.
                //      c) A NAMED cluster with that exact same borderline 0.43-sim vector gets 1 "Is this ...?" prompt!
                if (boat1File.isFile && sintEmb != null && sintEmb.size == 512) {
                    // Temporarily hide Sinterklaas so only a dummy unrelated Named person exists
                    val sintBefore = dao.getPersonById(sintPersonId)
                    if (sintBefore != null) {
                        dao.upsertPerson(sintBefore.copy(isHidden = true))
                        sintBefore.memoryId?.let { memId ->
                            dao.getSavedPersonMemoryById(memId)?.let { mem ->
                                dao.upsertSavedPersonMemory(mem.copy(isHidden = true))
                            }
                        }
                    }
                    val otherNamedEmb = FloatArray(512) { i -> if (i % 2 == 0) 1f else -1f }.also { v ->
                        val n = sqrt(v.fold(0f) { a, x -> a + x * x })
                        for (i in v.indices) v[i] /= n
                    }
                    dao.upsertPerson(
                        PersonClusterEntity(
                            personId = "person_other_named_test",
                            name = "OtherNamed",
                            isHidden = false,
                            isFavorite = false,
                            coverFaceId = "other_seed",
                            coverPhotoId = "other_photo_seed",
                            coverCropPath = null,
                            centroidBlob = FaceClusteringEngine.encodeEmbedding(otherNamedEmb),
                            sampleCount = 3,
                            updatedAtEpochMs = baseEpoch,
                            memoryId = null,
                            entityKind = PersonClusterEntity.KIND_HUMAN,
                            ageBand = PersonClusterEntity.AGE_STANDARD,
                            minPhotoEpochMs = baseEpoch - 86_400_000L,
                            maxPhotoEpochMs = baseEpoch,
                            prototypesBlob = ByteArray(0),
                            embeddingModelVersion = 3
                        )
                    )
                    val boat1ArchiveItem = makeItem(boat1File, baseEpoch - 121_000L).copy(id = "parade-boat1-bgmasked-test")
                    manager.rescanPhotoDeep(boat1ArchiveItem)
                    val archiveVisible = manager.getActiveFacesForPhotos(listOf(boat1ArchiveItem.id))
                    val archiveBgRows = dao.getBackgroundFaceMemoriesPage(limit = 50, offset = 0)
                        .filter { it.itemId == boat1ArchiveItem.id }
                    val maskedBgRow = archiveBgRows.firstOrNull { it.bgFaceId.contains("_bg_masked_") }
                    var unnamedPrompts = -1
                    var namedBorderlinePrompts = -1
                    var namedBorderlineSim = -1.0
                    if (maskedBgRow != null) {
                        val maskedEmb = FaceClusteringEngine.decodeEmbedding(maskedBgRow.embeddingBlob)
                        // Build a unit vector at ~0.43 cosine similarity to maskedEmb (orthogonal blend)
                        val ortho = FloatArray(maskedEmb.size) { i -> if (i % 2 == 0) 1f else -1f }
                        var dot = 0f
                        for (i in ortho.indices) dot += ortho[i] * maskedEmb[i]
                        var oNorm = 0f
                        for (i in ortho.indices) {
                            ortho[i] -= dot * maskedEmb[i]
                            oNorm += ortho[i] * ortho[i]
                        }
                        oNorm = sqrt(oNorm.coerceAtLeast(1e-6f))
                        val alpha = 0.43f
                        val beta = sqrt(1f - alpha * alpha)
                        val borderVec = FloatArray(maskedEmb.size) { i -> alpha * maskedEmb[i] + beta * (ortho[i] / oNorm) }
                        val borderBlob = FaceClusteringEngine.encodeEmbedding(borderVec)
                        val unnamedTestPid = "person_unnamed_border_test"
                        val namedTestPid = "person_named_border_test"
                        dao.upsertPerson(
                            PersonClusterEntity(
                                personId = unnamedTestPid,
                                name = "",
                                isHidden = false,
                                isFavorite = false,
                                coverFaceId = "un_b_1",
                                coverPhotoId = "un_b_p1",
                                coverCropPath = null,
                                centroidBlob = borderBlob,
                                sampleCount = 2,
                                updatedAtEpochMs = baseEpoch,
                                memoryId = null,
                                entityKind = PersonClusterEntity.KIND_HUMAN,
                                ageBand = PersonClusterEntity.AGE_STANDARD,
                                minPhotoEpochMs = baseEpoch - 45_000L,
                                maxPhotoEpochMs = baseEpoch,
                                prototypesBlob = ByteArray(0),
                                embeddingModelVersion = 3
                            )
                        )
                        dao.upsertPerson(
                            PersonClusterEntity(
                                personId = namedTestPid,
                                name = "BorderlineSint",
                                isHidden = false,
                                isFavorite = false,
                                coverFaceId = "nm_b_1",
                                coverPhotoId = "nm_b_p1",
                                coverCropPath = null,
                                centroidBlob = borderBlob,
                                sampleCount = 4,
                                updatedAtEpochMs = baseEpoch,
                                memoryId = null,
                                entityKind = PersonClusterEntity.KIND_HUMAN,
                                ageBand = PersonClusterEntity.AGE_STANDARD,
                                minPhotoEpochMs = baseEpoch - 7L * 86_400_000L,
                                maxPhotoEpochMs = baseEpoch,
                                prototypesBlob = ByteArray(0),
                                embeddingModelVersion = 3
                            )
                        )
                        unnamedPrompts = manager.getPossibleMatchesForPerson(
                            unnamedTestPid,
                            visibleItemIds = setOf(boat1ArchiveItem.id)
                        ).size
                        // Hide the ephemeral unnamed clone before testing the named target so identical
                        // synthetic centroids don't eclipse each other via temporal burst tie-breaking.
                        dao.getPersonById(unnamedTestPid)?.let { dao.upsertPerson(it.copy(isHidden = true)) }
                        val nmPrompts = manager.getPossibleMatchesForPerson(
                            namedTestPid,
                            visibleItemIds = setOf(boat1ArchiveItem.id)
                        )
                        namedBorderlinePrompts = nmPrompts.size
                        namedBorderlineSim = nmPrompts.firstOrNull()?.similarity?.toDouble() ?: -1.0
                    }
                    val row5 = JSONObject()
                        .put("file", "bg_masked_prompt_test")
                        .put("archiveVisibleCount", archiveVisible.size)
                        .put("archiveBgIds", archiveBgRows.map { it.bgFaceId }.joinToString(","))
                        .put("unnamedPrompts", unnamedPrompts)
                        .put("namedBorderlinePrompts", namedBorderlinePrompts)
                        .put("namedBorderlineSim", namedBorderlineSim)
                        .put("subjects", JSONArray())
                    out.appendLine(row5.toString())
                    out.flush()
                }
            }
            return targets.size
        } finally {
            manager.releaseHeavyAiModelsIfIdle()
            db.close()
            runCatching { Files.deleteIfExists(File(workDir, "models").toPath()) }
            workDir.deleteRecursively()
        }
    }

    /**
     * Exact real-phone reproduction of the user's 0-named-humans library on all 12 real
     * 2022-11-26 Sinterklaas parade photos.
     */
    private suspend fun runUnnamedParadeAudit(): Int {
        val app = targetContext.applicationContext as LuminaApplication
        val root = File(app.cacheDir, "shared_media/recognition-benchmark")
        val workDir = Files.createTempDirectory(root.toPath(), "unnamed-parade-").toFile()
        val realModels = File(app.noBackupFilesDir, "models")
        if (useDownloadedModels && realModels.isDirectory) {
            runCatching { Files.createSymbolicLink(File(workDir, "models").toPath(), realModels.toPath()) }
        }
        val isolated = object : ContextWrapper(app) {
            override fun getNoBackupFilesDir() = workDir
            override fun getSharedPreferences(name: String, mode: Int) =
                app.getSharedPreferences("recognition-benchmark-unnamed-$name", Context.MODE_PRIVATE)
        }
        val db = Room.inMemoryDatabaseBuilder(app, GalleryDatabase::class.java).build()
        val c = app.container
        val manager = SmartRecognitionManager(
            isolated, db, c.localMediaRepository, c.offlineMediaManager,
            c.preferencesManager, c.okHttpClient, c.driveApiService, c.networkMonitor
        )
        fun makeItem(file: File, epochMs: Long) = MediaItem(
            id = "up-${file.name}",
            parentId = "parade-album",
            name = file.name,
            mimeType = "image/jpeg",
            mediaType = MediaType.PHOTO,
            sizeBytes = file.length(),
            createdTimeEpochMs = epochMs,
            monthYearLabel = "Nov 2022",
            fullDateLabel = "Nov 26, 2022",
            thumbnailLink = null,
            width = null,
            height = null,
            rotation = null,
            durationMillis = null,
            exif = ExifMetadata(null, null, null, null, null, null, null, null),
            isLocal = true,
            localContentUri = FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file).toString(),
            relativePath = "DCIM/Camera/"
        )
        val seedPhotos = listOf(
            "20221126_100720.jpg" to 1669453640040L,
            "20221126_100840.jpg" to 1669453721005L,
            "20221126_101024.jpg" to 1669453824039L,
            "20221126_101220.jpg" to 1669453940064L
        )
        val testPhotos = listOf(
            "20221126_100649.jpg" to 1669453610048L,
            "20221126_100651.jpg" to 1669453612024L,
            "20221126_100759.jpg" to 1669453679075L,
            "20221126_100807.jpg" to 1669453688001L,
            "20221126_100814.jpg" to 1669453695018L,
            "20221126_100922.jpg" to 1669453762095L,
            "20221126_101038.jpg" to 1669453838076L,
            "20221126_101215.jpg" to 1669453935060L
        )
        try {
            val dao = db.smartRecognitionDao()
            File(root, resultsName).bufferedWriter().use { out ->
                // Exact real-phone reproduction:
                // Seed the user's 4 real Sinterklaas photos (100720, 100840, 101024, 101220) into ONE
                // UNNAMED (name="", isFavorite=false, memoryId=null) cluster with 5-minute span, AND
                // deliberately stamp its ageBand=YOUNG_CHILD (exactly matching person_3f7002c1-d63 on
                // the user's phone!) to verify auto-heal -> STANDARD + auto-link on 100759 & 101215!
                val seedTaps = listOf(
                    Triple("20221126_100840.jpg", 1669453721005L, 0.70f to 0.53f),
                    Triple("20221126_101220.jpg", 1669453940064L, 0.53f to 0.37f),
                    Triple("20221126_101024.jpg", 1669453824039L, 0.59f to 0.43f),
                    Triple("20221126_100720.jpg", 1669453640040L, 0.58f to 0.45f)
                )
                var sintPid: String? = null
                val seedLog = JSONArray()
                for ((fname, ep, tapPt) in seedTaps) {
                    val f = File(root, fname)
                    if (!f.isFile) continue
                    val item = makeItem(f, ep)
                    val tap = manager.rescanFaceOrPetRegion(
                        item = item,
                        tapNormX = tapPt.first,
                        tapNormY = tapPt.second,
                        allowManualBoxLink = true
                    )
                    if (tap != null && tap.canLink) {
                        val linkedPid = if (sintPid == null) {
                            manager.linkScannedFaceToPerson(item, tap, targetPersonId = null, newName = "")
                        } else {
                            manager.linkScannedFaceToPerson(item, tap, targetPersonId = sintPid)
                        }
                        if (sintPid == null) sintPid = linkedPid
                        seedLog.put(
                            JSONObject()
                                .put("file", fname)
                                .put("linkedPersonId", linkedPid ?: JSONObject.NULL)
                                .put("box", JSONArray(listOf(tap.box.left, tap.box.top, tap.box.right, tap.box.bottom)))
                        )
                    } else {
                        seedLog.put(JSONObject().put("file", fname).put("linkedPersonId", JSONObject.NULL))
                    }
                }
                // Deliberately mimic the user's real phone DB state: unnamed, not favorited, memoryId=null,
                // ageBand=YOUNG_CHILD, sampleCount=4, 5-minute span!
                if (sintPid != null) {
                    val cur = dao.getPersonById(sintPid)
                    if (cur != null) {
                        dao.updateFacesAgeBandForPerson(sintPid, PersonClusterEntity.AGE_YOUNG_CHILD)
                        dao.upsertPerson(
                            cur.copy(
                                name = "",
                                isFavorite = false,
                                memoryId = null,
                                ageBand = PersonClusterEntity.AGE_YOUNG_CHILD,
                                minPhotoEpochMs = 1669453640040L,
                                maxPhotoEpochMs = 1669453940064L
                            )
                        )
                    }
                }
                val beforeHealBand = sintPid?.let { dao.getPersonById(it)?.ageBand }
                val healedCount = manager.repairMisclassifiedYouthClusterAgeBandsIfNeeded()
                val sintCluster = sintPid?.let { dao.getPersonById(it) }
                val afterHealBand = sintCluster?.ageBand
                val sintCentroid = sintCluster?.let { FaceClusteringEngine.decodeEmbedding(it.centroidBlob) } ?: FloatArray(0)
                val sintProtos = sintCluster?.let { FaceClusteringEngine.decodePrototypes(it.prototypesBlob) }.orEmpty()
                val sintFaces = sintCluster?.let { dao.getFacesForPerson(it.personId) }.orEmpty()
                val sintFaceEmbs = sintFaces.map { FaceClusteringEngine.decodeEmbedding(it.embeddingBlob) }.filter { it.isNotEmpty() }
                val sintTorsos = sintFaces.mapNotNull { FaceClusteringEngine.decodeTorsoDescriptor(it.torsoBlob) }
                out.appendLine(
                    JSONObject()
                        .put("phase", "seed_and_heal")
                        .put("sintPersonId", sintPid ?: JSONObject.NULL)
                        .put("sampleCount", sintCluster?.sampleCount ?: 0)
                        .put("name", sintCluster?.name ?: "")
                        .put("beforeHealBand", beforeHealBand ?: JSONObject.NULL)
                        .put("healedCount", healedCount)
                        .put("afterHealBand", afterHealBand ?: JSONObject.NULL)
                        .put("seeded", seedLog)
                        .toString()
                )
                out.flush()

                val allItemIds = HashSet<String>()
                for ((fname, ep) in testPhotos) {
                    val f = File(root, fname)
                    if (!f.isFile) continue
                    val item = makeItem(f, ep)
                    allItemIds.add(item.id)
                    val trace = ArrayList<String>(48)
                    manager.diagnosticTraceSink = { trace.add(it) }
                    try {
                        manager.rescanPhotoDeep(item)
                    } finally {
                        manager.diagnosticTraceSink = null
                    }
                    val faces = manager.getActiveFacesForPhotos(listOf(item.id))
                    val subs = JSONArray()
                    for (face in faces) {
                        val p = face.personId?.let { dao.getPersonById(it) }
                        val emb = FaceClusteringEngine.decodeEmbedding(face.embeddingBlob)
                        val centSim = if (sintCentroid.size == emb.size && emb.isNotEmpty()) FaceClusteringEngine.cosineSimilarity(emb, sintCentroid) else -1f
                        val maxMemSim = sintFaceEmbs.filter { it.size == emb.size }.maxOfOrNull { FaceClusteringEngine.cosineSimilarity(emb, it) } ?: -1f
                        subs.put(
                            JSONObject()
                                .put("faceId", face.faceId)
                                .put("personId", face.personId ?: JSONObject.NULL)
                                .put("isSint", face.personId == sintCluster?.personId)
                                .put("faceAgeBand", face.ageBand)
                                .put("personAgeBand", p?.ageBand ?: JSONObject.NULL)
                                .put("centSim", centSim.toDouble())
                                .put("maxMemSim", maxMemSim.toDouble())
                                .put("box", JSONArray(listOf(face.bboxLeft, face.bboxTop, face.bboxRight, face.bboxBottom)))
                        )
                    }
                    val bgRows = dao.getBackgroundFaceMemoriesForItem(item.id)
                    val bgArr = JSONArray()
                    for (bg in bgRows) {
                        val emb = FaceClusteringEngine.decodeEmbedding(bg.embeddingBlob)
                        val centSim = if (sintCentroid.size == emb.size && emb.isNotEmpty()) FaceClusteringEngine.cosineSimilarity(emb, sintCentroid) else -1f
                        val maxProtoSim = sintProtos.filter { it.embedding.size == emb.size }.maxOfOrNull { FaceClusteringEngine.cosineSimilarity(emb, it.embedding) } ?: -1f
                        val maxMemSim = sintFaceEmbs.filter { it.size == emb.size }.maxOfOrNull { FaceClusteringEngine.cosineSimilarity(emb, it) } ?: -1f
                        val bgTorso = FaceClusteringEngine.decodeTorsoDescriptor(bg.torsoBlob)
                        val maxBodySim = if (bgTorso != null) sintTorsos.filter { it.size == bgTorso.size }.maxOfOrNull { FaceClusteringEngine.computeTorsoSimilarity(bgTorso, it) } ?: -1f else -1f
                        bgArr.put(
                            JSONObject()
                                .put("bgFaceId", bg.bgFaceId)
                                .put("ageBand", bg.ageBand)
                                .put("quality", bg.qualityScore.toDouble())
                                .put("centSim", centSim.toDouble())
                                .put("maxProtoSim", maxProtoSim.toDouble())
                                .put("maxMemSim", maxMemSim.toDouble())
                                .put("maxBodySim", maxBodySim.toDouble())
                                .put("box", JSONArray(listOf(bg.bboxLeft, bg.bboxTop, bg.bboxRight, bg.bboxBottom)))
                        )
                    }
                    out.appendLine(
                        JSONObject()
                            .put("phase", "test")
                            .put("file", fname)
                            .put("subjects", subs)
                            .put("bgRows", bgArr)
                            .put("trace", JSONArray(trace))
                            .toString()
                    )
                    out.flush()
                }
                manager.reconcileSavedMemoriesNow()
                val finalSintFaces = if (sintPid != null) dao.getFacesForPerson(sintPid).map { it.itemId } else emptyList()
                val prompts = if (sintPid != null) manager.getPossibleMatchesForPerson(sintPid, visibleItemIds = allItemIds) else emptyList()
                val promptArr = JSONArray()
                for (m in prompts) {
                    promptArr.put(JSONObject().put("itemId", m.itemId).put("faceId", m.faceId).put("sim", m.similarity.toDouble()).put("raw", m.rawVisualSimilarity.toDouble()))
                }
                out.appendLine(
                    JSONObject()
                        .put("phase", "summary")
                        .put("sintPersonId", sintPid ?: JSONObject.NULL)
                        .put("finalSintItems", JSONArray(finalSintFaces))
                        .put("prompts", promptArr)
                        .toString()
                )
                out.flush()
            }
            return seedPhotos.size + testPhotos.size
        } finally {
            manager.releaseHeavyAiModelsIfIdle()
            db.close()
            runCatching { Files.deleteIfExists(File(workDir, "models").toPath()) }
            workDir.deleteRecursively()
        }
    }

    /**
     * Exact end-to-end flagship ONNX verification of all 4 v2.10.17 real-phone scenarios:
     *  1. Lego car (`IMG_20181022_102214.jpg`) manual Rescan with seeded 11-face unnamed
     *     `isUserAssigned=true` same-photo combine dump -> must clear to 0 active faces & 0 dump anchors!
     *  2. Painting with Sara (`IMG_20261211_122448.jpg` + `IMG_20261211_122455.jpg`) manual Rescan
     *     from seeded `_bg_unlinked` Tap-to-tag -> every visible face gets a real Single-photo cluster!
     *  3. Purple-haired lady (`20221126_101215.jpg`) manual Rescan with seeded HIDDEN `"bystander lady"`
     *     -> 0 active faces (purple-haired lady gone, curly-bun lady NOT rescued by ROLE_TIEBREAKER)!
     *  4. Sinterklaas clean-rebuild -> `renamePerson("Sinterklaas")` on the 2-photo cluster (`101220` +
     *     `100840`) -> verifies `_bg_masked_` archival, retroactive auto-linking, AND `"Is this Sinterklaas?"`
     *     possible-match notifications across `101024`, `100922`, `100651`, `100649`, `100759`, `101215`!
     */
    private suspend fun runV21017RealPhoneAudit(): Int {
        val app = targetContext.applicationContext as LuminaApplication
        val root = File(app.cacheDir, "shared_media/recognition-benchmark")
        val workDir = Files.createTempDirectory(root.toPath(), "v21017-audit-").toFile()
        val realModels = File(app.noBackupFilesDir, "models")
        if (useDownloadedModels && realModels.isDirectory) {
            runCatching { Files.createSymbolicLink(File(workDir, "models").toPath(), realModels.toPath()) }
        }
        val isolated = object : ContextWrapper(app) {
            override fun getNoBackupFilesDir() = workDir
            override fun getSharedPreferences(name: String, mode: Int) =
                app.getSharedPreferences("recognition-benchmark-v21017-$name", Context.MODE_PRIVATE)
        }
        val db = Room.inMemoryDatabaseBuilder(app, GalleryDatabase::class.java).build()
        val c = app.container
        runCatching { c.smartRecognitionManager.pauseLibraryScan() }
        runCatching { androidx.work.WorkManager.getInstance(app).cancelAllWork() }
        val manager = SmartRecognitionManager(
            isolated, db, c.localMediaRepository, c.offlineMediaManager,
            c.preferencesManager, c.okHttpClient, c.driveApiService, c.networkMonitor
        )
        fun makeItem(file: File, epochMs: Long) = MediaItem(
            id = "v17-${file.name}",
            parentId = "camera",
            name = file.name,
            mimeType = "image/jpeg",
            mediaType = MediaType.PHOTO,
            sizeBytes = file.length(),
            createdTimeEpochMs = epochMs,
            monthYearLabel = "Nov 2022",
            fullDateLabel = "Nov 26, 2022",
            thumbnailLink = null,
            width = null,
            height = null,
            rotation = null,
            durationMillis = null,
            exif = ExifMetadata(null, null, null, null, null, null, null, null),
            isLocal = true,
            localContentUri = FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file).toString(),
            relativePath = "DCIM/Camera/"
        )
        try {
            val dao = db.smartRecognitionDao()
            val nowMs = 1_798_640_000_000L
            File(root, resultsName).bufferedWriter().use { out ->
                // ── Scenario 1: Lego car with 11-face unnamed same-photo combine dump + Rescan ──
                val legoFile = File(root, "IMG_20181022_102214.jpg")
                if (legoFile.isFile) {
                    val legoItem = makeItem(legoFile, 1_540_196_534_000L)
                    val dummyEmb = FaceClusteringEngine.encodeEmbedding(FloatArray(512) { if (it == 0) 1f else 0f })
                    val dumpPid = "person_lego_dump_sim"
                    val dumpMemId = "mem_lego_dump_sim"
                    dao.upsertSavedPersonMemory(
                        SavedPersonMemoryEntity(
                            memoryId = dumpMemId,
                            name = "",
                            isFavorite = false,
                            isHidden = false,
                            isUserMerged = true,
                            updatedAtEpochMs = nowMs,
                            entityKind = PersonClusterEntity.KIND_HUMAN
                        )
                    )
                    dao.upsertPerson(
                        PersonClusterEntity(
                            personId = dumpPid,
                            name = "",
                            isHidden = false,
                            isFavorite = false,
                            centroidBlob = dummyEmb,
                            sampleCount = 1,
                            updatedAtEpochMs = nowMs,
                            memoryId = dumpMemId,
                            entityKind = PersonClusterEntity.KIND_HUMAN,
                            ageBand = PersonClusterEntity.AGE_STANDARD,
                            embeddingModelVersion = 3
                        )
                    )
                    val dumpBoxes = listOf(
                        FaceBox(0.663f, 0.089f, 0.690f, 0.133f),
                        FaceBox(0.158f, 0.047f, 0.182f, 0.087f),
                        FaceBox(0.205f, 0.089f, 0.236f, 0.138f),
                        FaceBox(0.112f, 0.169f, 0.142f, 0.213f),
                        FaceBox(0.579f, 0.130f, 0.606f, 0.166f),
                        FaceBox(0.392f, 0.176f, 0.415f, 0.217f),
                        FaceBox(0.462f, 0.173f, 0.485f, 0.214f),
                        FaceBox(0.168f, 0.186f, 0.196f, 0.229f),
                        FaceBox(0.758f, 0.079f, 0.783f, 0.124f),
                        FaceBox(0.730f, 0.075f, 0.750f, 0.111f),
                        FaceBox(0.091f, 0.062f, 0.121f, 0.112f)
                    )
                    dao.upsertFaces(dumpBoxes.mapIndexed { i, b ->
                        DetectedFaceEntity(
                            faceId = "${legoItem.id}_f$i",
                            itemId = legoItem.id,
                            personId = dumpPid,
                            embeddingBlob = dummyEmb,
                            bboxLeft = b.left, bboxTop = b.top, bboxRight = b.right, bboxBottom = b.bottom,
                            qualityScore = 0.55f, cropPath = null,
                            detectedAtEpochMs = nowMs, photoEpochMs = legoItem.createdTimeEpochMs,
                            isUserConfirmed = true, embeddingModelVersion = 3
                        )
                    })
                    dao.upsertSavedPersonAnchors(dumpBoxes.mapIndexed { i, b ->
                        SavedPersonAnchorEntity(
                            anchorId = "anc_lego_$i",
                            memoryId = dumpMemId,
                            itemId = legoItem.id,
                            bboxLeft = b.left, bboxTop = b.top, bboxRight = b.right, bboxBottom = b.bottom,
                            originGroupId = "src_$i",
                            isUserAssigned = true,
                            isExcluded = false,
                            updatedAtEpochMs = nowMs
                        )
                    })
                    val trace = ArrayList<String>(64)
                    manager.diagnosticTraceSink = { trace.add(it) }
                    try { manager.rescanPhotoDeep(legoItem) } finally { manager.diagnosticTraceSink = null }
                    val legoFaces = manager.getActiveFacesForPhotos(listOf(legoItem.id))
                    val legoBg = dao.getBackgroundFaceMemoriesForItem(legoItem.id)
                    val remainingDumpAnchors = dao.getAnchorsForMemory(dumpMemId)
                    out.appendLine(
                        JSONObject()
                            .put("scenario", "lego_rescan_from_11face_dump")
                            .put("activeFaces", legoFaces.size)
                            .put("bgCount", legoBg.size)
                            .put("bgMaskedCount", legoBg.count { it.bgFaceId.contains("_bg_masked_") })
                            .put("remainingDumpAnchors", remainingDumpAnchors.size)
                            .put("dumpPersonStillExists", dao.getPersonById(dumpPid) != null)
                            .put("trace", JSONArray(trace))
                            .toString()
                    )
                    out.flush()
                }

                // ── Scenario 2: Painting photos (blond boy with Sara) rescan from stale _bg_unlinked ──
                for (paintName in listOf("IMG_20261211_122448.jpg", "IMG_20261211_122455.jpg")) {
                    val pf = File(root, paintName)
                    if (!pf.isFile) continue
                    val pItem = makeItem(pf, 1_796_988_288_000L)
                    // Seed stale _bg_unlinked Tap-to-tag face just like v2.10.15 DB
                    dao.upsertFaces(listOf(
                        DetectedFaceEntity(
                            faceId = "${pItem.id}_f0$UNLINKED_BACKGROUND_FACE_SUFFIX",
                            itemId = pItem.id,
                            personId = null,
                            embeddingBlob = FaceClusteringEngine.encodeEmbedding(FloatArray(512) { if (it == 1) 1f else 0f }),
                            bboxLeft = 0.70f, bboxTop = 0.34f, bboxRight = 0.78f, bboxBottom = 0.44f,
                            qualityScore = 0.55f, cropPath = null,
                            detectedAtEpochMs = nowMs, photoEpochMs = pItem.createdTimeEpochMs,
                            isNoDrift = true, embeddingModelVersion = 3
                        )
                    ))
                    val trace = ArrayList<String>(48)
                    manager.diagnosticTraceSink = { trace.add(it) }
                    val t0 = System.nanoTime()
                    try { manager.rescanPhotoDeep(pItem) } finally { manager.diagnosticTraceSink = null }
                    val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
                    val faces = manager.getActiveFacesForPhotos(listOf(pItem.id))
                    val subs = JSONArray()
                    for (f in faces) {
                        subs.put(JSONObject().put("faceId", f.faceId).put("personId", f.personId ?: JSONObject.NULL)
                            .put("isUnlinked", f.personId == null || f.faceId.endsWith(UNLINKED_BACKGROUND_FACE_SUFFIX))
                            .put("box", JSONArray(listOf(f.bboxLeft, f.bboxTop, f.bboxRight, f.bboxBottom))))
                    }
                    out.appendLine(
                        JSONObject()
                            .put("scenario", "painting_rescan_$paintName")
                            .put("elapsedMs", elapsedMs)
                            .put("activeFaces", faces.size)
                            .put("linkedFaces", faces.count { it.personId != null })
                            .put("unlinkedTapToTag", faces.count { it.personId == null })
                            .put("subjects", subs)
                            .put("trace", JSONArray(trace))
                            .toString()
                    )
                    out.flush()
                }
                // Verify both painting subjects (blond boy + Sara) survive global consolidation
                // (including demoteUncorroboratedSingleShotBystanders with >= 25 indexed photos!).
                val paint48 = File(root, "IMG_20261211_122448.jpg")
                if (paint48.isFile) {
                    val p48Id = "v17-${paint48.name}"
                    val dummyIdx = (1..25).map { k ->
                        PhotoSmartIndexEntity(
                            itemId = "dummy_idx_$k",
                            dateModifiedMs = nowMs - k * 1_000L,
                            faceCount = 0,
                            labelsCsv = "Landscape",
                            labelSearchTokens = "landscape",
                            isDriveItem = false,
                            indexedAtEpochMs = nowMs
                        )
                    }
                    dao.upsertSmartIndex(dummyIdx)
                    manager.optimizeAllClustersGlobally()
                    val afterConsFaces = manager.getActiveFacesForPhotos(listOf(p48Id))
                    val subsAfter = JSONArray()
                    for (f in afterConsFaces) {
                        subsAfter.put(JSONObject().put("faceId", f.faceId).put("personId", f.personId ?: JSONObject.NULL)
                            .put("box", JSONArray(listOf(f.bboxLeft, f.bboxTop, f.bboxRight, f.bboxBottom))))
                    }
                    out.appendLine(
                        JSONObject()
                            .put("scenario", "painting_after_global_consolidation")
                            .put("activeFaces", afterConsFaces.size)
                            .put("linkedFaces", afterConsFaces.count { it.personId != null })
                            .put("subjects", subsAfter)
                            .toString()
                    )
                    out.flush()
                }

                // ── Scenario 3: Clean Sinterklaas scan (0 named people initially!) -> rename -> prompts! ──
                // First seed HIDDEN "bystander lady" on 20221126_101215.jpg to also verify hidden rescan cleanup!
                val paradePhotos = listOf(
                    "20221126_101215.jpg" to 1_669_453_935_000L,
                    "20221126_101024.jpg" to 1_669_453_824_000L,
                    "20221126_100922.jpg" to 1_669_453_762_000L,
                    "20221126_100759.jpg" to 1_669_453_679_000L,
                    "20221126_100651.jpg" to 1_669_453_612_000L,
                    "20221126_100649.jpg" to 1_669_453_610_000L
                )
                val paradeFile1215 = File(root, "20221126_101215.jpg")
                if (paradeFile1215.isFile) {
                    val item1215 = makeItem(paradeFile1215, 1_669_453_935_000L)
                    val dummyEmb2 = FaceClusteringEngine.encodeEmbedding(FloatArray(512) { if (it == 2) 1f else 0f })
                    dao.upsertSavedPersonMemory(
                        SavedPersonMemoryEntity("mem_hidden_lady", "bystander lady", isHidden = true, updatedAtEpochMs = nowMs)
                    )
                    dao.upsertPerson(
                        PersonClusterEntity(
                            personId = "person_hidden_lady", name = "bystander lady", isHidden = true,
                            centroidBlob = dummyEmb2, sampleCount = 1, updatedAtEpochMs = nowMs,
                            memoryId = "mem_hidden_lady", embeddingModelVersion = 3
                        )
                    )
                    dao.upsertFaces(listOf(
                        DetectedFaceEntity(
                            faceId = "${item1215.id}_f1", itemId = item1215.id, personId = "person_hidden_lady",
                            embeddingBlob = dummyEmb2, bboxLeft = 0.762f, bboxTop = 0.195f, bboxRight = 0.838f, bboxBottom = 0.267f,
                            qualityScore = 0.62f, cropPath = null, detectedAtEpochMs = nowMs, photoEpochMs = item1215.createdTimeEpochMs,
                            isUserConfirmed = true, embeddingModelVersion = 3
                        )
                    ))
                    dao.upsertSavedPersonAnchors(listOf(
                        SavedPersonAnchorEntity(
                            "anc_hidden_lady", "mem_hidden_lady", item1215.id,
                            0.762f, 0.195f, 0.838f, 0.267f, "person_hidden_lady",
                            isUserAssigned = true, isExcluded = false, updatedAtEpochMs = nowMs
                        )
                    ))
                }
                val paradeItemIds = LinkedHashSet<String>()
                var sintPersonId: String? = null
                for ((fname, ep) in paradePhotos) {
                    val f = File(root, fname)
                    if (!f.isFile) continue
                    val item = makeItem(f, ep)
                    paradeItemIds.add(item.id)
                    val trace = ArrayList<String>(64)
                    manager.diagnosticTraceSink = { trace.add(it) }
                    try { manager.rescanPhotoDeep(item) } finally { manager.diagnosticTraceSink = null }
                    val faces = manager.getActiveFacesForPhotos(listOf(item.id))
                    val bgRows = dao.getBackgroundFaceMemoriesForItem(item.id)
                    if (fname == "20221126_101220.jpg") {
                        sintPersonId = faces.firstOrNull()?.personId
                    }
                    val subs = JSONArray()
                    for (fc in faces) {
                        val p = fc.personId?.let { dao.getPersonById(it) }
                        subs.put(JSONObject().put("faceId", fc.faceId).put("personId", fc.personId ?: JSONObject.NULL)
                            .put("personName", p?.name ?: JSONObject.NULL)
                            .put("isHidden", p?.isHidden ?: false)
                            .put("box", JSONArray(listOf(fc.bboxLeft, fc.bboxTop, fc.bboxRight, fc.bboxBottom))))
                    }
                    val bgArr = JSONArray()
                    for (bg in bgRows) {
                        bgArr.put(JSONObject().put("bgFaceId", bg.bgFaceId).put("quality", bg.qualityScore.toDouble())
                            .put("box", JSONArray(listOf(bg.bboxLeft, bg.bboxTop, bg.bboxRight, bg.bboxBottom))))
                    }
                    out.appendLine(
                        JSONObject()
                            .put("scenario", "parade_scan_$fname")
                            .put("activeFaces", faces.size)
                            .put("subjects", subs)
                            .put("bgRows", bgArr)
                            .put("trace", JSONArray(trace))
                            .toString()
                    )
                    out.flush()
                }
                // Now seed the user's exact 2-photo unnamed Sinterklaas cluster (101220 + 100840,
                // just like person_f1eaa772-933 on the user's phone BEFORE renaming to "Sinterklaas"),
                // then call manager.renamePerson(sintPersonId, "Sinterklaas") and check BOTH
                // retroactive auto-links AND "Is this Sinterklaas?" possible-match prompts!
                for ((seedName, seedEp, seedPt) in listOf(
                    Triple("20221126_101220.jpg", 1_669_453_940_000L, 0.54f to 0.38f),
                    Triple("20221126_100840.jpg", 1_669_453_721_000L, 0.70f to 0.53f)
                )) {
                    val sf = File(root, seedName)
                    if (!sf.isFile) continue
                    val sItem = makeItem(sf, seedEp)
                    val tap = manager.rescanFaceOrPetRegion(sItem, tapNormX = seedPt.first, tapNormY = seedPt.second, allowManualBoxLink = true)
                    if (tap != null && tap.canLink) {
                        val pid = if (sintPersonId == null) {
                            manager.linkScannedFaceToPerson(sItem, tap, targetPersonId = null, newName = "")
                        } else {
                            manager.linkScannedFaceToPerson(sItem, tap, targetPersonId = sintPersonId)
                        }
                        if (sintPersonId == null) sintPersonId = pid
                    }
                }
                if (sintPersonId != null) {
                    dao.getPersonById(sintPersonId)?.let { cur ->
                        dao.upsertPerson(cur.copy(name = "", isFavorite = false, memoryId = null))
                    }
                }
                // Now rename Sinterklaas (exact action user took on phone!) and inspect cameos + prompts!
                val renameCameos = if (sintPersonId != null) manager.renamePerson(sintPersonId, "Sinterklaas") else -1
                val sintFacesAfterRename = if (sintPersonId != null) dao.getFacesForPerson(sintPersonId) else emptyList()
                val sintPrompts = if (sintPersonId != null) {
                    manager.getPossibleMatchesForPerson(sintPersonId, visibleItemIds = paradeItemIds)
                } else emptyList()
                // Also compute raw cosine similarities between Sinterklaas centroid and EVERY bg row across all parade photos!
                val sintEntity = sintPersonId?.let { dao.getPersonById(it) }
                val sintCent = sintEntity?.let { FaceClusteringEngine.decodeEmbedding(it.centroidBlob) } ?: FloatArray(0)
                val sintBgSims = JSONArray()
                for (iid in paradeItemIds) {
                    for (bg in dao.getBackgroundFaceMemoriesForItem(iid)) {
                        val emb = FaceClusteringEngine.decodeEmbedding(bg.embeddingBlob)
                        val sim = if (sintCent.size == emb.size && emb.isNotEmpty()) {
                            FaceClusteringEngine.cosineSimilarity(emb, sintCent)
                        } else -1f
                        sintBgSims.put(
                            JSONObject()
                                .put("itemId", iid)
                                .put("bgFaceId", bg.bgFaceId)
                                .put("sim", sim.toDouble())
                                .put("quality", bg.qualityScore.toDouble())
                                .put("box", JSONArray(listOf(bg.bboxLeft, bg.bboxTop, bg.bboxRight, bg.bboxBottom)))
                        )
                    }
                }
                val promptArr = JSONArray()
                for (m in sintPrompts) {
                    promptArr.put(
                        JSONObject()
                            .put("itemId", m.itemId)
                            .put("faceId", m.faceId)
                            .put("sim", m.similarity.toDouble())
                            .put("rawSim", m.rawVisualSimilarity.toDouble())
                    )
                }
                out.appendLine(
                    JSONObject()
                        .put("scenario", "sinterklaas_after_rename")
                        .put("sintPersonId", sintPersonId ?: JSONObject.NULL)
                        .put("renameCameos", renameCameos)
                        .put("sintPhotoItems", JSONArray(sintFacesAfterRename.map { it.itemId }))
                        .put("possibleMatchPromptsCount", sintPrompts.size)
                        .put("possibleMatchPrompts", promptArr)
                        .put("remainingBgSimsToSint", sintBgSims)
                        .toString()
                )
                out.flush()
            }
            return 1
        } finally {
            manager.releaseHeavyAiModelsIfIdle()
            db.close()
            runCatching { Files.deleteIfExists(File(workDir, "models").toPath()) }
            workDir.deleteRecursively()
        }
    }
}
