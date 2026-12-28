package com.luminagallery.drive.data.repository.ai

import android.app.ActivityManager
import android.content.Context
import android.util.Log
import androidx.compose.runtime.Immutable
import com.luminagallery.drive.BuildConfig
import com.luminagallery.drive.data.remote.NetworkMonitor
import com.luminagallery.drive.data.repository.AppUpdateManager
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.longOrNull
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.TimeUnit

/**
 * Shared persistent storage resolver for on-device AI models (`noBackupFilesDir/models/` + APK
 * `assets/` fallback). Because Android preserves `noBackupFilesDir` across every app update,
 * flagship AI models (~816 MB uncompressed) stay stored ONCE on device instead of being duplicated
 * inside every APK download.
 */
object AiModelStorage {

    private val modelExistsCache = java.util.concurrent.ConcurrentHashMap<String, Boolean>()

    fun invalidateCache(fileName: String? = null) {
        if (fileName == null) {
            modelExistsCache.clear()
        } else {
            val prefix = "$fileName:"
            val it = modelExistsCache.keys.iterator()
            while (it.hasNext()) {
                if (it.next().startsWith(prefix)) it.remove()
            }
        }
    }

    fun modelsDir(context: Context): File =
        File(context.noBackupFilesDir, "models").apply { if (!exists()) mkdirs() }

    /**
     * Returns `true` if [fileName] is ready either in persistent `noBackupFilesDir/models/` OR
     * bundled inside the APK's `assets/`. Results are cached in memory and invalidated whenever
     * [AiModelPackManager] installs, removes, or resolves models (eliminating dozens of `stat()`
     * and `FileNotFoundException` syscalls per photo/face!).
     */
    fun hasModel(context: Context, fileName: String, minBytes: Long = 1024L): Boolean {
        val cacheKey = "$fileName:$minBytes"
        modelExistsCache[cacheKey]?.let { return it }
        val persisted = File(modelsDir(context), fileName)
        val present = if (persisted.isFile && persisted.length() >= minBytes) {
            true
        } else {
            runCatching {
                context.assets.open(fileName).close()
                true
            }.getOrDefault(false)
        }
        modelExistsCache[cacheKey] = present
        return present
    }

    /**
     * Returns a direct filesystem [File] for ONNX Runtime memory-mapping:
     *  1. Uses persistent `noBackupFilesDir/models/<fileName>` when present and valid.
     *  2. Falls back to extracting a bundled APK asset once into `noBackupFilesDir/models/`.
     */
    fun resolveModelFile(context: Context, fileName: String, minBytes: Long = 1024L): File? = runCatching {
        val dir = modelsDir(context)
        val target = File(dir, fileName)
        val bundledAssetSize = runCatching {
            context.assets.openFd(fileName).use { it.length }
        }.getOrDefault(-1L)

        // If present in persistent storage and matches any bundled copy (or no bundled copy exists), reuse immediately
        if (target.isFile && target.length() >= minBytes &&
            (bundledAssetSize <= 0L || target.length() == bundledAssetSize)
        ) {
            return@runCatching target
        }

        // Otherwise extract from APK assets if bundled (compact fallbacks or legacy monolithic builds)
        val tmp = File(dir, "$fileName.tmp")
        val extracted = runCatching {
            context.assets.open(fileName).use { input ->
                FileOutputStream(tmp).use { output ->
                    input.copyTo(output, bufferSize = 64 * 1024)
                }
            }
            true
        }.getOrDefault(false)
        if (!extracted) {
            runCatching { tmp.delete() }
            return@runCatching target.takeIf { it.isFile && it.length() >= minBytes }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        invalidateCache(fileName)
        target.takeIf { it.isFile && it.length() >= minBytes }
    }.getOrNull()

    /**
     * Zero-copy memory-maps a TFLite model directly from persistent `noBackupFilesDir/models/`
     * first, falling back to APK `assets/` if bundled.
     */
    fun loadMappedByteBuffer(context: Context, fileName: String, minBytes: Long = 1024L): ByteBuffer? {
        val persisted = File(modelsDir(context), fileName)
        if (persisted.isFile && persisted.length() >= minBytes) {
            val mapped = runCatching {
                FileInputStream(persisted).use { fis ->
                    fis.channel.map(FileChannel.MapMode.READ_ONLY, 0L, persisted.length()) as MappedByteBuffer
                }
            }.getOrNull()
            if (mapped != null) return mapped
        }
        return runCatching {
            context.assets.openFd(fileName).use { afd ->
                FileInputStream(afd.fileDescriptor).use { fis ->
                    fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.length) as MappedByteBuffer
                }
            }
        }.getOrNull() ?: runCatching {
            context.assets.open(fileName).use { input ->
                val bytes = input.readBytes()
                ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
                    put(bytes)
                    rewind()
                }
            }
        }.getOrNull()
    }

    /**
     * Opens a readable stream for auxiliary model files (e.g. `siglip2_tokenizer.model`), preferring
     * persistent `noBackupFilesDir/models/` first with APK `assets/` fallback.
     */
    fun openModelStream(context: Context, fileName: String, minBytes: Long = 1024L): InputStream? {
        val persisted = File(modelsDir(context), fileName)
        if (persisted.isFile && persisted.length() >= minBytes) {
            runCatching { return FileInputStream(persisted) }
        }
        return runCatching { context.assets.open(fileName) }.getOrNull()
    }
}

@Immutable
data class AiModelFileSpec(
    val fileName: String,
    val displayName: String,
    val sizeBytes: Long,
    val sha256: String,
    val downloadUrl: String
)

@Immutable
sealed interface AiModelPackState {
    data object Checking : AiModelPackState
    data class Ready(
        val installedCount: Int,
        val totalCount: Int,
        val totalBytes: Long
    ) : AiModelPackState

    data class NeedsDownload(
        val installedCount: Int,
        val totalCount: Int,
        val missingCount: Int,
        val missingBytes: Long,
        val waitingForWifi: Boolean
    ) : AiModelPackState

    data class Downloading(
        val currentModelName: String,
        val completedCount: Int,
        val totalCount: Int,
        val downloadedBytes: Long,
        val totalBytes: Long
    ) : AiModelPackState {
        val progress: Float
            get() = if (totalBytes > 0L) (downloadedBytes.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) else 0f
    }

    data class Error(
        val message: String,
        val installedCount: Int,
        val totalCount: Int,
        val missingBytes: Long
    ) : AiModelPackState
}

/**
 * Manages Lumina Gallery's decoupled persistent Flagship AI Model Pack (`ai-models-v2` on GitHub
 * Releases):
 *  - Reuses any flagship models already extracted in `noBackupFilesDir/models/` (0 MB re-downloaded
 *    when migrating from monolithic `v2.2.x` builds!).
 *  - Downloads ONLY missing or upgraded individual model files, verifying exact byte length and
 *    SHA-256 digest before atomically activating each file.
 *  - Supports HTTP byte-range resume on interrupted downloads (`.dlpart`) and never burns metered
 *    cellular data automatically on large initial packs.
 */
class AiModelPackManager(
    private val context: Context,
    private val networkMonitor: NetworkMonitor,
    private val onModelsUpdated: () -> Unit = {},
    private val onAdaFaceUpdated: (ready: Boolean) -> Unit = {},
    private val onLvFaceUpdated: (ready: Boolean) -> Unit = {}
) {
    private val httpClient: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(20, TimeUnit.SECONDS)
            .readTimeout(180, TimeUnit.SECONDS)
            .writeTimeout(20, TimeUnit.SECONDS)
            .followRedirects(true)
            .followSslRedirects(true)
            .retryOnConnectionFailure(true)
            .build()
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val _state = MutableStateFlow<AiModelPackState>(AiModelPackState.Checking)
    val state: StateFlow<AiModelPackState> = _state.asStateFlow()

    private val _qwenState = MutableStateFlow<AiModelPackState>(AiModelPackState.Checking)
    val qwenState: StateFlow<AiModelPackState> = _qwenState.asStateFlow()

    @Volatile
    private var activeJob: Job? = null

    @Volatile
    private var activeCall: Call? = null

    private val _adaState = MutableStateFlow<AiModelPackState>(AiModelPackState.Checking)
    val adaState = _adaState.asStateFlow()

    private val _lvFaceState = MutableStateFlow<AiModelPackState>(AiModelPackState.Checking)
    val lvFaceState = _lvFaceState.asStateFlow()

    // Independent of the automatic flagship pack. Only an explicit editor action
    // starts this download, and installing it must not restart gallery scans.
    // Select once by physical RAM, never by fluctuating free memory. Both variants
    // have a 640px input, but the smaller decoder uses much less native scratch space.
    private val highDetailReflection by lazy {
        val memory = ActivityManager.MemoryInfo()
        val manager = context.getSystemService(ActivityManager::class.java)
        manager?.getMemoryInfo(memory)
        manager?.isLowRamDevice == false && android.os.Process.is64Bit() &&
            memory.totalMem >= 7_000_000_000L
    }
    private val reflectionSpec by lazy {
        val large = highDetailReflection
        val side = if (large) 640 else 320
        AiModelFileSpec(
            "reflection_dinov3_${side}_v1.onnx", "Reflection removal",
            if (large) 89_281_486L else 89_242_337L,
            if (large) "f22232f1cc5b35f3395742bfbb3cf8dfcc9608ab72442835bcdfd62dc04ecc7f"
            else "99b197b7579f2022a38d8570ed94d972037304e5e689c51ba774e03f1f884b48",
            "https://github.com/PINTO0309/reflection-removal/releases/download/onnx/" +
                "dinov3_vits16_disthyper_residual_gennerator_640x640_${side}x$side.onnx"
        )
    }

    internal fun reflectionMemoryAvailable(): Boolean {
        val info = ActivityManager.MemoryInfo()
        val manager = context.getSystemService(ActivityManager::class.java) ?: return true
        manager.getMemoryInfo(info)
        val needed = if (highDetailReflection) 1_500_000_000L else 550_000_000L
        return !info.lowMemory && info.availMem - info.threshold >= needed
    }
    private val reflectionStatus = MutableStateFlow<AiModelPackState>(AiModelPackState.Checking)
    internal val reflectionState = reflectionStatus.asStateFlow()
    private var reflectionJob: Job? = null
    @Volatile private var reflectionCall: Call? = null

    @Synchronized
    internal fun prepareReflectionModel(download: Boolean) {
        if (reflectionJob?.isActive == true) return
        reflectionStatus.value = AiModelPackState.Checking
        reflectionJob = scope.launch {
            val specs = listOf(reflectionSpec)
            val missing = findMissingModels(specs)
            if (missing.isEmpty()) {
                reflectionStatus.value = AiModelPackState.Ready(1, 1, reflectionSpec.sizeBytes)
            } else if (!download) {
                reflectionStatus.value = AiModelPackState.NeedsDownload(0, 1, 1, reflectionSpec.sizeBytes, false)
            } else {
                downloadSpecsInternal(
                    targetState = reflectionStatus, assignCall = { reflectionCall = it },
                    currentCall = { reflectionCall }, allSpecs = specs, missing = missing,
                    storageLabel = reflectionSpec.displayName, activate = {}
                )
            }
        }
    }

    @Synchronized
    internal fun cancelReflectionDownload() {
        if (reflectionStatus.value !is AiModelPackState.Downloading) return
        val job = reflectionJob ?: return
        job.cancel()
        reflectionCall?.cancel()
        job.invokeOnCompletion {
            synchronized(this) {
                if (reflectionJob === job) prepareReflectionModel(download = false)
            }
        }
    }

    internal fun verifiedReflectionModel(): File {
        if (findMissingModels(listOf(reflectionSpec)).isNotEmpty()) {
            reflectionStatus.value = AiModelPackState.NeedsDownload(0, 1, 1, reflectionSpec.sizeBytes, false)
            throw IOException("Download the reflection model again.")
        }
        return File(modelsDir, reflectionSpec.fileName)
    }

    // Generative remove. Like reflection removal, it is only ever fetched from the editor.
    // The variant follows physical RAM so a phone never downloads a model it cannot run.
    internal val eraserUsesLama by lazy {
        val memory = ActivityManager.MemoryInfo()
        val manager = context.getSystemService(ActivityManager::class.java)
        manager?.getMemoryInfo(memory)
        manager?.isLowRamDevice == false && android.os.Process.is64Bit() && memory.totalMem >= 5_300_000_000L
    }
    internal val eraserSpec by lazy {
        if (eraserUsesLama) AiModelFileSpec(
            "eraser_lama_fp32_v1.onnx", "Generative remove", 208_044_816L,
            "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
            "https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx"
        ) else AiModelFileSpec(
            "eraser_migan_v2.onnx", "Generative remove", 28_079_181L,
            "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b",
            "https://huggingface.co/andraniksargsyan/migan/resolve/406830d0fa60666da0071c342ad2fbc8f30c5c64/migan_pipeline_v2.onnx"
        )
    }

    // Measured peaks: 525 MB for LaMa, 300 MB for MI-GAN, both without a CPU arena.
    internal fun eraserMemoryAvailable(): Boolean {
        val info = ActivityManager.MemoryInfo()
        val manager = context.getSystemService(ActivityManager::class.java) ?: return true
        manager.getMemoryInfo(info)
        val needed = if (eraserUsesLama) 700_000_000L else 380_000_000L
        return !info.lowMemory && info.availMem - info.threshold >= needed
    }

    private val eraserStatus = MutableStateFlow<AiModelPackState>(AiModelPackState.Checking)
    internal val eraserState = eraserStatus.asStateFlow()
    private var eraserJob: Job? = null
    @Volatile private var eraserCall: Call? = null

    @Synchronized
    internal fun prepareEraserModel(download: Boolean) {
        if (eraserJob?.isActive == true) return
        eraserStatus.value = AiModelPackState.Checking
        eraserJob = scope.launch {
            val specs = listOf(eraserSpec)
            val missing = findMissingModels(specs)
            if (missing.isEmpty()) {
                eraserStatus.value = AiModelPackState.Ready(1, 1, eraserSpec.sizeBytes)
            } else if (!download) {
                eraserStatus.value = AiModelPackState.NeedsDownload(0, 1, 1, eraserSpec.sizeBytes, false)
            } else {
                downloadSpecsInternal(
                    targetState = eraserStatus, assignCall = { eraserCall = it },
                    currentCall = { eraserCall }, allSpecs = specs, missing = missing,
                    storageLabel = eraserSpec.displayName, activate = {}
                )
            }
        }
    }

    @Synchronized
    internal fun cancelEraserDownload() {
        if (eraserStatus.value !is AiModelPackState.Downloading) return
        val job = eraserJob ?: return
        job.cancel()
        eraserCall?.cancel()
        job.invokeOnCompletion {
            synchronized(this) {
                if (eraserJob === job) prepareEraserModel(download = false)
            }
        }
    }

    internal fun verifiedEraserModel(): File {
        if (findMissingModels(listOf(eraserSpec)).isNotEmpty()) {
            eraserStatus.value = AiModelPackState.NeedsDownload(0, 1, 1, eraserSpec.sizeBytes, false)
            throw IOException("Download the eraser model again.")
        }
        return File(modelsDir, eraserSpec.fileName)
    }

    private val qwenRetry = MutableStateFlow(0)
    private val adaRetry = MutableStateFlow(0)
    private val lvFaceRetry = MutableStateFlow(0)

    fun retryOptionalPack(qwen: Boolean) {
        val retry = if (qwen) qwenRetry else adaRetry
        retry.value++
    }

    fun retryLvFacePack() {
        lvFaceRetry.value++
    }

    private val adaSpecs = listOf(AiModelFileSpec(
        AdaFaceVerifier.MODEL, "AdaFace", AdaFaceVerifier.BYTES, AdaFaceVerifier.SHA256,
        "https://huggingface.co/yakhyo/uniface-weights/resolve/main/adaface_ir_50.onnx"
    ))

    private val lvFaceSpecs = listOf(AiModelFileSpec(
        LvFaceVerifier.MODEL, "LVFace-S", LvFaceVerifier.BYTES, LvFaceVerifier.SHA256,
        LvFaceVerifier.DOWNLOAD_URL
    ))

    private val modelsDir: File
        get() = AiModelStorage.modelsDir(context)

    private val verifiedIndexFile: File
        get() = File(modelsDir, VERIFIED_MANIFEST_FILE)

    init {
        // Auto-resume the main flagship AI model pack the moment unmetered Wi-Fi reconnects
        // (mirroring observeOptionalPack / observeLvFacePack behavior).
        scope.launch {
            networkMonitor.networkState
                .map { it.isOnline && it.isUnmeteredWifi }
                .distinctUntilChanged()
                .collect { onWifi ->
                    if (!onWifi) return@collect
                    val cur = _state.value
                    if (cur is AiModelPackState.NeedsDownload || cur is AiModelPackState.Error) {
                        checkAndSyncIfAppropriate()
                    }
                }
        }
    }

    // Each model has its own lifecycle. A connection change cancels the HTTP call before
    // collectLatest waits for the old writer, so two jobs never append to the same partial file.
    fun observeOptionalPack(qwen: Boolean, enabled: Flow<Boolean>) {
        val state = if (qwen) _qwenState else _adaState
        val specs = if (qwen) QwenRoleReasonerEngine.QWEN_PACK_SPECS else adaSpecs
        val call = java.util.concurrent.atomic.AtomicReference<Call?>()
        val missingFiles: (List<AiModelFileSpec>) -> List<AiModelFileSpec> =
            if (qwen) ::findMissingQwenModels else ::findMissingModels
        val bytes: (List<AiModelFileSpec>) -> Long = { files ->
            if (qwen) installedQwenTotalBytes(files) else AdaFaceVerifier.BYTES
        }
        scope.launch {
            var previousRequest: Boolean? = null
            combine(enabled, networkMonitor.networkState, if (qwen) qwenRetry else adaRetry) { requested, net, attempt ->
                Triple(requested, requested && net.isOnline && net.isUnmeteredWifi, attempt)
            }.distinctUntilChanged().onEach { call.get()?.cancel() }.collectLatest { (requested, online) ->
                val reenabled = requested && previousRequest == false
                previousRequest = requested
                if (!qwen && !requested) onAdaFaceUpdated(false)
                val missing = missingFiles(specs)
                if (missing.isEmpty()) {
                    state.value = AiModelPackState.Ready(specs.size, specs.size, bytes(specs))
                    if (!qwen && reenabled) onAdaFaceUpdated(true)
                } else if (!online) {
                    state.value = AiModelPackState.NeedsDownload(
                        specs.size - missing.size, specs.size, missing.size, missing.sumOf { it.sizeBytes }, requested
                    )
                } else {
                    downloadSpecsInternal(
                        targetState = state, assignCall = call::set, currentCall = call::get,
                        allSpecs = specs, missing = missing,
                        storageLabel = if (qwen) "Qwen" else "AdaFace",
                        findMissing = missingFiles, computeTotalBytes = bytes,
                        // Optional models do not replace the scan backbone. In particular,
                        // installing AdaFace must not tear down an active Qwen session.
                        activate = {
                            if (qwen) {
                                val q8File = File(modelsDir, QwenRoleReasonerEngine.MMPROJ_Q8_FILE_NAME)
                                if (q8File.isFile && q8File.length() == QwenRoleReasonerEngine.MMPROJ_Q8_BYTES) {
                                    File(modelsDir, QwenRoleReasonerEngine.MMPROJ_FILE_NAME).delete()
                                    File(modelsDir, "${QwenRoleReasonerEngine.MMPROJ_FILE_NAME}.dlpart").delete()
                                }
                            } else {
                                onAdaFaceUpdated(true)
                            }
                        }
                    )
                }
            }
        }
    }

    fun observeLvFacePack(enabled: Flow<Boolean>) {
        val call = java.util.concurrent.atomic.AtomicReference<Call?>()
        scope.launch {
            var previousRequest: Boolean? = null
            combine(enabled, networkMonitor.networkState, lvFaceRetry) { requested, net, attempt ->
                Triple(requested, requested && net.isOnline && net.isUnmeteredWifi, attempt)
            }.distinctUntilChanged().onEach { call.get()?.cancel() }.collectLatest { (requested, online) ->
                val reenabled = requested && previousRequest == false
                previousRequest = requested
                if (!requested) onLvFaceUpdated(false)
                val missing = findMissingModels(lvFaceSpecs)
                if (missing.isEmpty()) {
                    _lvFaceState.value = AiModelPackState.Ready(lvFaceSpecs.size, lvFaceSpecs.size, LvFaceVerifier.BYTES)
                    if (reenabled) onLvFaceUpdated(true)
                } else if (!online) {
                    _lvFaceState.value = AiModelPackState.NeedsDownload(
                        lvFaceSpecs.size - missing.size, lvFaceSpecs.size, missing.size, missing.sumOf { it.sizeBytes }, requested
                    )
                } else {
                    downloadSpecsInternal(
                        targetState = _lvFaceState, assignCall = call::set, currentCall = call::get,
                        allSpecs = lvFaceSpecs, missing = missing,
                        storageLabel = "LVFace-S",
                        findMissing = ::findMissingModels, computeTotalBytes = { LvFaceVerifier.BYTES },
                        activate = { onLvFaceUpdated(true) }
                    )
                }
            }
        }
    }

    suspend fun removeLvFacePack(): Boolean = withContext(Dispatchers.IO) {
        if (_lvFaceState.value is AiModelPackState.Downloading) return@withContext false
        val removed = lvFaceSpecs.map { spec ->
            File(modelsDir, "${spec.fileName}.dlpart").delete()
            val f = File(modelsDir, spec.fileName)
            !f.exists() || f.delete()
        }.all { it }
        LvFaceVerifier.deleteVerifiedStamp(modelsDir)
        AiModelStorage.invalidateCache()
        val missing = findMissingModels(lvFaceSpecs)
        if (missing.isNotEmpty()) {
            _lvFaceState.value = AiModelPackState.NeedsDownload(
                lvFaceSpecs.size - missing.size, lvFaceSpecs.size, missing.size, missing.sumOf { it.sizeBytes }, false
            )
        }
        onLvFaceUpdated(false)
        removed
    }

    /** Settings exposes this only for disabled packs. Keep user choices and review rows. */
    suspend fun removeOptionalPack(qwen: Boolean): Boolean = withContext(Dispatchers.IO) {
        val state = if (qwen) _qwenState else _adaState
        if (state.value is AiModelPackState.Downloading) return@withContext false
        val files = if (qwen) QwenRoleReasonerEngine.QWEN_PACK_SPECS else adaSpecs
        val names = (files.map { it.fileName } + if (qwen) {
            listOf(QwenRoleReasonerEngine.MMPROJ_FILE_NAME, QwenRoleReasonerEngine.MMPROJ_Q8_FILE_NAME)
        } else {
            emptyList()
        }).distinct()
        val removed = names.map { name ->
            File(modelsDir, "$name.dlpart").delete()
            val f = File(modelsDir, name)
            !f.exists() || f.delete()
        }.all { it }
        if (!qwen) AdaFaceVerifier.deleteVerifiedStamp(modelsDir)
        AiModelStorage.invalidateCache()
        val missing = if (qwen) findMissingQwenModels(files) else findMissingModels(files)
        if (missing.isNotEmpty()) state.value = AiModelPackState.NeedsDownload(
            files.size - missing.size, files.size, missing.size, missing.sumOf { it.sizeBytes }, false
        )
        if (!qwen) onAdaFaceUpdated(false)
        removed
    }

    private fun installedQwenTotalBytes(specs: List<AiModelFileSpec>): Long {
        val q8File = File(modelsDir, QwenRoleReasonerEngine.MMPROJ_Q8_FILE_NAME)
        val hasQ8 = q8File.isFile && q8File.length() == QwenRoleReasonerEngine.MMPROJ_Q8_BYTES
        val f16File = File(modelsDir, QwenRoleReasonerEngine.MMPROJ_FILE_NAME)
        val hasF16 = f16File.isFile && f16File.length() == QwenRoleReasonerEngine.MMPROJ_BYTES
        return specs.sumOf { spec ->
            when {
                hasQ8 && spec.fileName == QwenRoleReasonerEngine.MMPROJ_FILE_NAME ->
                    QwenRoleReasonerEngine.MMPROJ_Q8_BYTES
                !hasQ8 && hasF16 && spec.fileName == QwenRoleReasonerEngine.MMPROJ_Q8_FILE_NAME ->
                    QwenRoleReasonerEngine.MMPROJ_BYTES
                else -> spec.sizeBytes
            }
        }
    }

    private fun findMissingQwenModels(specs: List<AiModelFileSpec>): List<AiModelFileSpec> {
        val q8File = File(modelsDir, QwenRoleReasonerEngine.MMPROJ_Q8_FILE_NAME)
        val hasQ8 = q8File.isFile && q8File.length() == QwenRoleReasonerEngine.MMPROJ_Q8_BYTES
        val effectiveSpecs = specs.filterNot {
            hasQ8 && it.fileName == QwenRoleReasonerEngine.MMPROJ_FILE_NAME
        }
        return findMissingModels(effectiveSpecs)
    }

    /**
     * Evaluates local persistent models immediately on IO, reusing any valid files already present
     * on disk, and starts a clean background sync of ONLY missing models when appropriate.
     */
    fun checkAndSyncIfAppropriate() {
        if (activeJob?.isActive == true) return
        activeJob = scope.launch {
            val specs = resolveActiveSpecs(fetchRemoteManifest = false)
            val missing = findMissingModels(specs)
            if (missing.isEmpty()) {
                val totalBytes = specs.sumOf { it.sizeBytes }
                _state.value = AiModelPackState.Ready(
                    installedCount = specs.size,
                    totalCount = specs.size,
                    totalBytes = totalBytes
                )
                return@launch
            }
            val missingBytes = missing.sumOf { it.sizeBytes }
            val installedCount = specs.size - missing.size
            val net = networkMonitor.networkState.value
            val canAutoDownload = net.isOnline && (net.isUnmeteredWifi || missingBytes <= AUTO_CELLULAR_THRESHOLD_BYTES)
            if (!canAutoDownload) {
                _state.value = AiModelPackState.NeedsDownload(
                    installedCount = installedCount,
                    totalCount = specs.size,
                    missingCount = missing.size,
                    missingBytes = missingBytes,
                    waitingForWifi = net.isOnline && !net.isUnmeteredWifi
                )
                return@launch
            }
            downloadMissingModels(specs, missing)
        }
    }

    /**
     * Manually triggered from Settings (or retry button) — downloads ONLY missing/upgraded models
     * over the active connection (Wi-Fi or cellular).
     */
    fun startManualDownload() {
        if (activeJob?.isActive == true) return
        activeJob = scope.launch {
            if (!networkMonitor.isOnline()) {
                val specs = resolveActiveSpecs(fetchRemoteManifest = false)
                val missing = findMissingModels(specs)
                _state.value = AiModelPackState.Error(
                    message = "No internet connection",
                    installedCount = specs.size - missing.size,
                    totalCount = specs.size,
                    missingBytes = missing.sumOf { it.sizeBytes }
                )
                return@launch
            }
            _state.value = AiModelPackState.Checking
            val specs = resolveActiveSpecs(fetchRemoteManifest = true)
            val missing = findMissingModels(specs)
            if (missing.isEmpty()) {
                _state.value = AiModelPackState.Ready(
                    installedCount = specs.size,
                    totalCount = specs.size,
                    totalBytes = specs.sumOf { it.sizeBytes }
                )
                onModelsUpdated()
                return@launch
            }
            downloadMissingModels(specs, missing)
        }
    }

    fun cancelDownload() {
        activeCall?.cancel()
        activeCall = null
        activeJob?.cancel()
        activeJob = null
        scope.launch {
            refreshLocalStatusOnly()
        }
    }

    suspend fun refreshLocalStatusOnly() = withContext(Dispatchers.IO) {
        if (activeJob?.isActive == true && _state.value is AiModelPackState.Downloading) return@withContext
        val specs = resolveActiveSpecs(fetchRemoteManifest = false)
        val missing = findMissingModels(specs)
        if (missing.isEmpty()) {
            _state.value = AiModelPackState.Ready(
                installedCount = specs.size,
                totalCount = specs.size,
                totalBytes = specs.sumOf { it.sizeBytes }
            )
        } else {
            val net = networkMonitor.networkState.value
            val missingBytes = missing.sumOf { it.sizeBytes }
            _state.value = AiModelPackState.NeedsDownload(
                installedCount = specs.size - missing.size,
                totalCount = specs.size,
                missingCount = missing.size,
                missingBytes = missingBytes,
                waitingForWifi = net.isOnline && !net.isUnmeteredWifi && missingBytes > AUTO_CELLULAR_THRESHOLD_BYTES
            )
        }
    }

    private fun resolveActiveSpecs(fetchRemoteManifest: Boolean): List<AiModelFileSpec> {
        if (!fetchRemoteManifest || !networkMonitor.isOnline()) return BUILTIN_FLAGSHIP_SPECS
        return runCatching {
            val req = Request.Builder()
                .url(MANIFEST_DOWNLOAD_URL)
                .header("User-Agent", USER_AGENT)
                .build()
            httpClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return@runCatching BUILTIN_FLAGSHIP_SPECS
                val parsed = parseManifestJson(resp.body?.string().orEmpty())
                if (parsed.isNotEmpty()) parsed else BUILTIN_FLAGSHIP_SPECS
            }
        }.getOrDefault(BUILTIN_FLAGSHIP_SPECS)
    }

    private fun findMissingModels(specs: List<AiModelFileSpec>): List<AiModelFileSpec> {
        val verifiedMap = readVerifiedCache()
        var cacheDirty = false
        val missing = ArrayList<AiModelFileSpec>(specs.size)

        for (spec in specs) {
            val localFile = File(modelsDir, spec.fileName)
            if (localFile.isFile && localFile.length() == spec.sizeBytes) {
                val expectedToken = "${spec.sizeBytes}:${localFile.lastModified()}:${spec.sha256}"
                if (verifiedMap[spec.fileName] == expectedToken) {
                    continue
                }
                // Pre-existing file (e.g. extracted earlier by v2.2.x): verify SHA-256 once & cache!
                val actualSha = computeSha256(localFile)
                if (actualSha != null && actualSha.equals(spec.sha256, ignoreCase = true)) {
                    verifiedMap[spec.fileName] = expectedToken
                    cacheDirty = true
                    continue
                }
            }
            // Also treat bundled APK asset (legacy/monolithic build) as already installed
            val bundledLen = runCatching {
                context.assets.openFd(spec.fileName).use { it.length }
            }.getOrDefault(-1L)
            if (bundledLen == spec.sizeBytes) {
                continue
            }
            missing.add(spec)
        }

        if (cacheDirty) {
            synchronized(this) {
                val latest = readVerifiedCache()
                for (spec in specs) verifiedMap[spec.fileName]?.let { latest[spec.fileName] = it }
                writeVerifiedCache(latest)
            }
        }
        // Download smallest missing models first so Selfie Multiclass, YOLO11m & tokenizer activate immediately
        return missing.sortedBy { it.sizeBytes }
    }

    private suspend fun downloadMissingModels(
        allSpecs: List<AiModelFileSpec>,
        missing: List<AiModelFileSpec>
    ) = downloadSpecsInternal(
        targetState = _state,
        assignCall = { activeCall = it },
        currentCall = { activeCall },
        allSpecs = allSpecs,
        missing = missing,
        storageLabel = "Flagship AI models"
    )

    private suspend fun downloadSpecsInternal(
        targetState: MutableStateFlow<AiModelPackState>,
        assignCall: (Call?) -> Unit,
        currentCall: () -> Call?,
        allSpecs: List<AiModelFileSpec>,
        missing: List<AiModelFileSpec>,
        storageLabel: String,
        findMissing: (List<AiModelFileSpec>) -> List<AiModelFileSpec> = ::findMissingModels,
        computeTotalBytes: (List<AiModelFileSpec>) -> Long = { list -> list.sumOf { it.sizeBytes } },
        activate: () -> Unit = onModelsUpdated,
        activatePerFile: Boolean = false
    ) = withContext(Dispatchers.IO) {
        val totalDownloadBytes = missing.sumOf { it.sizeBytes }
        val baseInstalledCount = allSpecs.size - missing.size
        var completedBytesBeforeCurrent = 0L
        var completedNewCount = 0
        var anyActivated = false

        val freeBytes = modelsDir.usableSpace
        val needBytes = totalDownloadBytes + 96L * 1024L * 1024L
        if (freeBytes in 1L until needBytes) {
            val needMb = (needBytes / (1024L * 1024L)).coerceAtLeast(1L)
            targetState.value = AiModelPackState.Error(
                message = "Need ~${needMb} MB free storage for $storageLabel",
                installedCount = baseInstalledCount,
                totalCount = allSpecs.size,
                missingBytes = totalDownloadBytes
            )
            return@withContext
        }

        val result = runCatching {
            for (spec in missing) {
                if (!isActive) throw CancellationException("AI model download cancelled")
                val targetFile = File(modelsDir, spec.fileName)
                val partFile = File(modelsDir, "${spec.fileName}.dlpart")
                val existingPartBytes = if (partFile.isFile && partFile.length() in 1L until spec.sizeBytes) {
                    partFile.length()
                } else {
                    if (partFile.exists()) runCatching { partFile.delete() }
                    0L
                }

                targetState.value = AiModelPackState.Downloading(
                    currentModelName = spec.displayName,
                    completedCount = baseInstalledCount + completedNewCount,
                    totalCount = allSpecs.size,
                    downloadedBytes = completedBytesBeforeCurrent + existingPartBytes,
                    totalBytes = totalDownloadBytes
                )

                val reqBuilder = Request.Builder()
                    .url(spec.downloadUrl)
                    .header("User-Agent", USER_AGENT)
                if (existingPartBytes > 0L) {
                    reqBuilder.header("Range", "bytes=$existingPartBytes-")
                }
                val call = httpClient.newCall(reqBuilder.build())
                assignCall(call)
                try {
                    call.execute().use { resp ->
                        if (resp.code == 416) {
                            // Corrupted or out-of-range partial file: delete it so the next retry downloads cleanly from 0!
                            runCatching { partFile.delete() }
                            throw IOException("Partial download reset for ${spec.displayName} (HTTP 416) — please retry")
                        }
                        if (!resp.isSuccessful && resp.code != 206) {
                            throw IOException("Failed to download ${spec.displayName} (HTTP ${resp.code})")
                        }
                        val contentRange = resp.header("Content-Range").orEmpty()
                        val rangeMatches = resp.code == 206 && existingPartBytes > 0L &&
                            contentRange.startsWith("bytes $existingPartBytes-")
                        val isResuming = rangeMatches
                        if (resp.code == 206 && existingPartBytes > 0L && !rangeMatches) {
                            runCatching { partFile.delete() }
                        }
                        val startOffset = if (isResuming) existingPartBytes else 0L
                        val body = resp.body ?: throw IOException("Empty response for ${spec.displayName}")
                        var fileDownloaded = startOffset
                        var lastEmit = 0L

                        body.byteStream().use { input ->
                            FileOutputStream(partFile, isResuming).use { output ->
                                val buf = ByteArray(64 * 1024)
                                while (isActive) {
                                    val n = input.read(buf)
                                    if (n < 0) break
                                    output.write(buf, 0, n)
                                    fileDownloaded += n
                                    val now = System.currentTimeMillis()
                                    if (now - lastEmit >= 120L || fileDownloaded >= spec.sizeBytes) {
                                        lastEmit = now
                                        targetState.value = AiModelPackState.Downloading(
                                            currentModelName = spec.displayName,
                                            completedCount = baseInstalledCount + completedNewCount,
                                            totalCount = allSpecs.size,
                                            downloadedBytes = (completedBytesBeforeCurrent + fileDownloaded).coerceAtMost(totalDownloadBytes),
                                            totalBytes = totalDownloadBytes
                                        )
                                    }
                                }
                                if (!isActive) throw CancellationException("AI model download cancelled")
                            }
                        }
                    }
                } finally {
                    if (currentCall() === call) assignCall(null)
                }

                // Verify exact byte size + SHA-256 before atomically replacing target
                if (partFile.length() != spec.sizeBytes) {
                    runCatching { partFile.delete() }
                    throw IOException("${spec.displayName} size mismatch — please retry")
                }
                val actualSha = computeSha256(partFile)
                if (!isActive) throw CancellationException("AI model download cancelled")
                if (actualSha == null || !actualSha.equals(spec.sha256, ignoreCase = true)) {
                    runCatching { partFile.delete() }
                    throw IOException("${spec.displayName} integrity check failed — please retry")
                }

                if (targetFile.exists()) targetFile.delete()
                if (!partFile.renameTo(targetFile)) {
                    partFile.copyTo(targetFile, overwrite = true)
                    partFile.delete()
                }
                AiModelStorage.invalidateCache(spec.fileName)
                if (spec.fileName == AdaFaceVerifier.MODEL) {
                    AdaFaceVerifier.writeVerifiedStamp(modelsDir, targetFile)
                } else if (spec.fileName == LvFaceVerifier.MODEL) {
                    LvFaceVerifier.writeVerifiedStamp(modelsDir, targetFile)
                }
                synchronized(this@AiModelPackManager) {
                    val latest = readVerifiedCache()
                    latest[spec.fileName] = "${spec.sizeBytes}:${targetFile.lastModified()}:${spec.sha256}"
                    writeVerifiedCache(latest)
                }

                completedBytesBeforeCurrent += spec.sizeBytes
                completedNewCount++
                anyActivated = true
                if (activatePerFile) {
                    runCatching { activate() }
                }
            }

            if (anyActivated && !activatePerFile) {
                runCatching { activate() }
            }
            targetState.value = AiModelPackState.Ready(
                installedCount = allSpecs.size,
                totalCount = allSpecs.size,
                totalBytes = computeTotalBytes(allSpecs)
            )
        }

        result.onFailure { err ->
            if (err is CancellationException) {
                throw err
            }
            Log.w(TAG, "$storageLabel sync interrupted: ${err.message}")
            val remainingMissing = findMissing(allSpecs)
            targetState.value = AiModelPackState.Error(
                message = err.localizedMessage ?: "AI model download paused — tap to resume",
                installedCount = allSpecs.size - remainingMissing.size,
                totalCount = allSpecs.size,
                missingBytes = remainingMissing.sumOf { it.sizeBytes }
            )
            if (anyActivated && !activatePerFile) {
                runCatching { activate() }
            }
        }
    }

    @Synchronized
    private fun readVerifiedCache(): MutableMap<String, String> = runCatching {
        if (!verifiedIndexFile.isFile) return@runCatching HashMap()
        val obj = JSONObject(verifiedIndexFile.readText(Charsets.UTF_8))
        val out = HashMap<String, String>(obj.length())
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            out[k] = obj.optString(k, "")
        }
        out
    }.getOrDefault(HashMap())

    private fun writeVerifiedCache(map: Map<String, String>) {
        runCatching {
            val obj = JSONObject()
            for ((k, v) in map) obj.put(k, v)
            verifiedIndexFile.writeText(obj.toString(), Charsets.UTF_8)
        }
    }

    private fun computeSha256(file: File): String? = runCatching {
        val md = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { input ->
            val buf = ByteArray(128 * 1024)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        md.digest().joinToString("") { "%02x".format(it) }
    }.getOrNull()

    companion object {
        private const val TAG = "AiModelPackManager"
        const val MODEL_PACK_TAG = "ai-models-v2"
        private const val MODEL_DOWNLOAD_BASE =
            "https://github.com/${AppUpdateManager.REPO_OWNER}/${AppUpdateManager.REPO_NAME}/releases/download/$MODEL_PACK_TAG"
        private const val MANIFEST_DOWNLOAD_URL = "$MODEL_DOWNLOAD_BASE/ai-models-manifest.json"
        private const val USER_AGENT = "LuminaGallery-Android/${BuildConfig.VERSION_NAME}"
        private const val VERIFIED_MANIFEST_FILE = ".verified_models.json"
        internal const val AUTO_CELLULAR_THRESHOLD_BYTES = 65L * 1024L * 1024L

        private val jsonParser = Json { ignoreUnknownKeys = true }
        private val SHA256_REGEX = Regex("""^[0-9a-f]{64}$""")

        /**
         * Cryptographically pinned catalog of all 11 Sweet-Spot Flagship AI models (`ai-models-v2`).
         * Stored ONCE in `noBackupFilesDir/models/` across app updates.
         */
        val BUILTIN_FLAGSHIP_SPECS: List<AiModelFileSpec> = listOf(
            AiModelFileSpec(
                fileName = "siglip2_tokenizer.model",
                displayName = "SigLIP 2 Tokenizer",
                sizeBytes = 4_241_003L,
                sha256 = "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/siglip2_tokenizer.model"
            ),
            AiModelFileSpec(
                fileName = "edge_sam_3x_decoder.onnx",
                displayName = "EdgeSAM 3x Decoder",
                sizeBytes = 15_937_006L,
                sha256 = "83a2174d54571596913dcb7455d021e713623c3dca30a31c8c41ab98c9fb0863",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/edge_sam_3x_decoder.onnx"
            ),
            AiModelFileSpec(
                fileName = "selfie_multiclass_256x256.tflite",
                displayName = "Selfie Multiclass Head Mask",
                sizeBytes = 16_371_837L,
                sha256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/selfie_multiclass_256x256.tflite"
            ),
            AiModelFileSpec(
                fileName = "face_detection_scrfd_10g.onnx",
                displayName = "SCRFD-10G Face Detector",
                sizeBytes = 16_923_827L,
                sha256 = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/face_detection_scrfd_10g.onnx"
            ),
            AiModelFileSpec(
                fileName = "edge_sam_3x_encoder.onnx",
                displayName = "EdgeSAM 3x Encoder",
                sizeBytes = 22_098_300L,
                sha256 = "719a498cf5b3fe9be9f01ee513e13d3915f9028aa4f23dfd30eaaa0a17143159",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/edge_sam_3x_encoder.onnx"
            ),
            AiModelFileSpec(
                fileName = "yolo11m-seg-int8.tflite",
                displayName = "YOLO11m-seg Object & Pet Masks",
                sizeBytes = 23_277_625L,
                sha256 = "13799a9f22a96861a286cc68dcf2c3117f6c9ff11c7ba25e2fa1f66e8c50a0fa",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/yolo11m-seg-int8.tflite"
            ),
            AiModelFileSpec(
                fileName = "depth_anything_v2_vits_int8.onnx",
                displayName = "DepthAnything V2 Poster Guard",
                sizeBytes = 27_258_801L,
                sha256 = "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/depth_anything_v2_vits_int8.onnx"
            ),
            AiModelFileSpec(
                fileName = "rmbg_1_4_uint8.onnx",
                displayName = "BRIA RMBG-1.4 Studio Cutout",
                sizeBytes = 44_403_226L,
                sha256 = "a6648479275dfd0ede0f3a8abc20aa5c437b394681b05e5af6d268250aaf40f3",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/rmbg_1_4_uint8.onnx"
            ),
            AiModelFileSpec(
                fileName = "pet_embedder_dinov2_small_int8.onnx",
                displayName = "DINOv2-Small Body & Pet Re-ID",
                sizeBytes = 24_820_785L,
                sha256 = "7a079ab557b03658350882af4e86f932f65a42c0c3d59627dbc38d96be9f33f3",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/pet_embedder_dinov2_small_int8.onnx"
            ),
            AiModelFileSpec(
                fileName = "pet_landmarks_rtmpose_m_ap10k_fp16.onnx",
                displayName = "RTMPose-AP10K Pet Face Alignment (FP16)",
                sizeBytes = 27_253_330L,
                sha256 = "f81d62c105b712f5fdde1f837cfdf7febdc8ce046eadc5c716d1f2d7049c717b",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/pet_landmarks_rtmpose_m_ap10k_fp16.onnx"
            ),
            AiModelFileSpec(
                fileName = "pet_embedder_megadescriptor_b_224_q4.onnx",
                displayName = "MegaDescriptor-B Cat/Pet Re-ID (Q4)",
                sizeBytes = 60_699_832L,
                sha256 = "3149cb71057d5b88b033150e4d553025d3601df030fdc91f9be2e4f6bfcef90b",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/pet_embedder_megadescriptor_b_224_q4.onnx"
            ),
            AiModelFileSpec(
                fileName = "pet_embedder_open_noodle_base_q4.onnx",
                displayName = "OpenNoodle-B Pet Re-ID (Q4)",
                sizeBytes = 62_250_706L,
                sha256 = "d738394512be914ce3535cab46bedcdfbea10ef41a53a51626cfbd2ab82d77dc",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/pet_embedder_open_noodle_base_q4.onnx"
            ),
            AiModelFileSpec(
                fileName = "siglip2_base_256_vision_int8.onnx",
                displayName = "SigLIP 2 Vision Search",
                sizeBytes = 94_737_653L,
                sha256 = "f2eb8ccfa3dc0b3761d9ea9a39554fe0f2be71b247ad7f68a80720ec88895650",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/siglip2_base_256_vision_int8.onnx"
            ),
            AiModelFileSpec(
                fileName = "adaface_ir_101_fp16.onnx",
                displayName = "AdaFace IR101 Face Re-ID (FP16)",
                sizeBytes = 130_464_193L,
                sha256 = "fe2e1fd50ca7de60406883bd894e1c5a2c937742347f1b3f3e3e4af2ff93bbf7",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/adaface_ir_101_fp16.onnx"
            ),
            AiModelFileSpec(
                fileName = "siglip2_base_256_text_int8.onnx",
                displayName = "SigLIP 2 Text Search",
                sizeBytes = 283_438_275L,
                sha256 = "6f59b39d880c413042314b79302b74d0dd93b273caf8fbfdb1eb2df61a7fefd4",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/siglip2_base_256_text_int8.onnx"
            )
        )

        /**
         * Pure-Kotlin parser for `ai-models-manifest.json` hosted on `ai-models-v2` so future
         * model pack updates can verify and download only individual changed models.
         */
        internal fun parseManifestJson(rawJson: String): List<AiModelFileSpec> {
            if (rawJson.isBlank()) return emptyList()
            val root = runCatching { jsonParser.parseToJsonElement(rawJson).jsonObject }.getOrNull()
                ?: return emptyList()
            val tag = (root["tag"] as? JsonPrimitive)?.contentOrNull?.trim().orEmpty()
                .ifBlank { MODEL_PACK_TAG }
            val models = root["models"] as? JsonArray ?: return emptyList()
            val out = ArrayList<AiModelFileSpec>(models.size)
            for (el in models) {
                val obj = el as? JsonObject ?: continue
                val fileName = (obj["fileName"] as? JsonPrimitive)?.contentOrNull?.trim().orEmpty()
                val displayName = (obj["displayName"] as? JsonPrimitive)?.contentOrNull?.trim().orEmpty()
                    .ifBlank { fileName }
                val sizeBytes = (obj["sizeBytes"] as? JsonPrimitive)?.longOrNull ?: 0L
                val sha256 = (obj["sha256"] as? JsonPrimitive)?.contentOrNull?.trim()?.lowercase(Locale.US).orEmpty()
                val url = (obj["downloadUrl"] as? JsonPrimitive)?.contentOrNull?.trim().orEmpty()
                    .ifBlank {
                        "https://github.com/${AppUpdateManager.REPO_OWNER}/${AppUpdateManager.REPO_NAME}/releases/download/$tag/$fileName"
                    }
                if (fileName.isNotBlank() &&
                    !fileName.contains('/') &&
                    !fileName.contains('\\') &&
                    sizeBytes > 0L &&
                    SHA256_REGEX.matches(sha256) &&
                    url.startsWith("https://")
                ) {
                    out.add(
                        AiModelFileSpec(
                            fileName = fileName,
                            displayName = displayName,
                            sizeBytes = sizeBytes,
                            sha256 = sha256,
                            downloadUrl = url
                        )
                    )
                }
            }
            return out
        }

        /**
         * Pure-Kotlin diff helper returning only models missing or differing in size/SHA from
         * [installedByName] (`fileName -> Pair(sizeBytes, sha256)`).
         */
        internal fun computeMissingOrChanged(
            specs: List<AiModelFileSpec>,
            installedByName: Map<String, Pair<Long, String>>
        ): List<AiModelFileSpec> = specs.filter { spec ->
            val local = installedByName[spec.fileName]
            local == null || local.first != spec.sizeBytes || !local.second.equals(spec.sha256, ignoreCase = true)
        }
    }
}
