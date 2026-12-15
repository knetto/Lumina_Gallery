package com.luminagallery.drive.data.repository.ai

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

    fun modelsDir(context: Context): File =
        File(context.noBackupFilesDir, "models").apply { if (!exists()) mkdirs() }

    /**
     * Returns `true` if [fileName] is ready either in persistent `noBackupFilesDir/models/` OR
     * bundled inside the APK's `assets/`.
     */
    fun hasModel(context: Context, fileName: String, minBytes: Long = 1024L): Boolean {
        val persisted = File(modelsDir(context), fileName)
        if (persisted.isFile && persisted.length() >= minBytes) return true
        return runCatching {
            context.assets.open(fileName).close()
            true
        }.getOrDefault(false)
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
    private val onModelsUpdated: () -> Unit = {}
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

    @Volatile
    private var activeQwenJob: Job? = null

    @Volatile
    private var activeQwenCall: Call? = null

    private val modelsDir: File
        get() = AiModelStorage.modelsDir(context)

    private val verifiedIndexFile: File
        get() = File(modelsDir, VERIFIED_MANIFEST_FILE)

    /** Optional local import. A failed or interrupted copy leaves any working model intact. */
    suspend fun importAdaFace(uri: android.net.Uri): Boolean = withContext(Dispatchers.IO) {
        val temp = File.createTempFile("adaface-", ".part", modelsDir)
        try {
            val source = context.contentResolver.openInputStream(uri) ?: return@withContext false
            source.use { input ->
                temp.outputStream().use { output ->
                    val buffer = ByteArray(128 * 1024)
                    var remaining = AdaFaceVerifier.BYTES
                    while (remaining > 0) {
                        val read = input.read(buffer, 0, minOf(buffer.size.toLong(), remaining).toInt())
                        if (read <= 0) return@withContext false
                        output.write(buffer, 0, read)
                        remaining -= read
                    }
                    if (input.read() != -1) return@withContext false
                }
            }
            if (computeSha256(temp)?.equals(AdaFaceVerifier.SHA256, ignoreCase = true) != true) return@withContext false
            val target = File(modelsDir, AdaFaceVerifier.MODEL)
            if (target.exists()) target.delete()
            if (!temp.renameTo(target)) {
                temp.copyTo(target, overwrite = true)
                temp.delete()
            }
            AdaFaceVerifier.writeVerifiedStamp(modelsDir, target)
            onModelsUpdated()
            true
        } finally {
            temp.delete()
        }
    }

    /** Removes the optional AdaFace model and its verification stamp so users can reclaim 174 MB. */
    suspend fun removeAdaFace(): Boolean = withContext(Dispatchers.IO) {
        val target = File(modelsDir, AdaFaceVerifier.MODEL)
        val removed = !target.exists() || target.delete()
        AdaFaceVerifier.deleteVerifiedStamp(modelsDir)
        onModelsUpdated()
        removed
    }

    /** Evaluates local installation status of the optional Qwen3.5-2B Group & Bystander pack. */
    suspend fun refreshQwenStatusOnly() = withContext(Dispatchers.IO) {
        if (activeQwenJob?.isActive == true && _qwenState.value is AiModelPackState.Downloading) return@withContext
        val specs = QwenRoleReasonerEngine.QWEN_PACK_SPECS
        val missing = findMissingQwenModels(specs)
        if (missing.isEmpty()) {
            _qwenState.value = AiModelPackState.Ready(
                installedCount = specs.size,
                totalCount = specs.size,
                totalBytes = installedQwenTotalBytes(specs)
            )
        } else {
            val net = networkMonitor.networkState.value
            val missingBytes = missing.sumOf { it.sizeBytes }
            _qwenState.value = AiModelPackState.NeedsDownload(
                installedCount = specs.size - missing.size,
                totalCount = specs.size,
                missingCount = missing.size,
                missingBytes = missingBytes,
                waitingForWifi = net.isOnline && !net.isUnmeteredWifi
            )
        }
    }

    fun startQwenDownload() {
        if (activeQwenJob?.isActive == true) return
        activeQwenJob = scope.launch {
            val specs = QwenRoleReasonerEngine.QWEN_PACK_SPECS
            if (!networkMonitor.isOnline()) {
                val missing = findMissingQwenModels(specs)
                _qwenState.value = AiModelPackState.Error(
                    message = "No internet connection",
                    installedCount = specs.size - missing.size,
                    totalCount = specs.size,
                    missingBytes = missing.sumOf { it.sizeBytes }
                )
                return@launch
            }
            _qwenState.value = AiModelPackState.Checking
            val missing = findMissingQwenModels(specs)
            if (missing.isEmpty()) {
                _qwenState.value = AiModelPackState.Ready(
                    installedCount = specs.size,
                    totalCount = specs.size,
                    totalBytes = installedQwenTotalBytes(specs)
                )
                onModelsUpdated()
                return@launch
            }
            downloadSpecsInternal(
                targetState = _qwenState,
                assignCall = { activeQwenCall = it },
                currentCall = { activeQwenCall },
                allSpecs = specs,
                missing = missing,
                storageLabel = "Qwen3.5-2B Group Reasoning",
                findMissing = ::findMissingQwenModels,
                computeTotalBytes = ::installedQwenTotalBytes
            )
        }
    }

    fun cancelQwenDownload() {
        activeQwenCall?.cancel()
        activeQwenCall = null
        activeQwenJob?.cancel()
        activeQwenJob = null
        scope.launch {
            refreshQwenStatusOnly()
        }
    }

    suspend fun removeQwenPack(): Boolean = withContext(Dispatchers.IO) {
        cancelQwenDownload()
        val verifiedMap = readVerifiedCache()
        var allRemoved = true
        for (name in listOf(
            QwenRoleReasonerEngine.MODEL_FILE_NAME,
            QwenRoleReasonerEngine.MMPROJ_FILE_NAME,
            QwenRoleReasonerEngine.MMPROJ_Q8_FILE_NAME
        )) {
            val f = File(modelsDir, name)
            val part = File(modelsDir, "$name.dlpart")
            if (part.exists()) runCatching { part.delete() }
            if (f.exists() && !f.delete()) allRemoved = false
            verifiedMap.remove(name)
        }
        writeVerifiedCache(verifiedMap)
        refreshQwenStatusOnly()
        onModelsUpdated()
        allRemoved
    }

    private fun installedQwenTotalBytes(specs: List<AiModelFileSpec>): Long {
        val q8File = File(modelsDir, QwenRoleReasonerEngine.MMPROJ_Q8_FILE_NAME)
        val hasQ8 = q8File.isFile && q8File.length() == QwenRoleReasonerEngine.MMPROJ_Q8_BYTES
        return specs.sumOf { spec ->
            if (hasQ8 && spec.fileName == QwenRoleReasonerEngine.MMPROJ_FILE_NAME) {
                QwenRoleReasonerEngine.MMPROJ_Q8_BYTES
            } else {
                spec.sizeBytes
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
                val specs = BUILTIN_FLAGSHIP_SPECS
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
        val specs = BUILTIN_FLAGSHIP_SPECS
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
            writeVerifiedCache(verifiedMap)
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
        computeTotalBytes: (List<AiModelFileSpec>) -> Long = { list -> list.sumOf { it.sizeBytes } }
    ) = withContext(Dispatchers.IO) {
        val totalDownloadBytes = missing.sumOf { it.sizeBytes }
        val baseInstalledCount = allSpecs.size - missing.size
        val verifiedMap = readVerifiedCache()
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
                        if (!resp.isSuccessful && resp.code != 206) {
                            throw IOException("Failed to download ${spec.displayName} (HTTP ${resp.code})")
                        }
                        val isResuming = resp.code == 206 && existingPartBytes > 0L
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
                if (actualSha == null || !actualSha.equals(spec.sha256, ignoreCase = true)) {
                    runCatching { partFile.delete() }
                    throw IOException("${spec.displayName} integrity check failed — please retry")
                }

                if (targetFile.exists()) targetFile.delete()
                if (!partFile.renameTo(targetFile)) {
                    partFile.copyTo(targetFile, overwrite = true)
                    partFile.delete()
                }
                verifiedMap[spec.fileName] = "${spec.sizeBytes}:${targetFile.lastModified()}:${spec.sha256}"
                writeVerifiedCache(verifiedMap)

                completedBytesBeforeCurrent += spec.sizeBytes
                completedNewCount++
                anyActivated = true
                // Activate freshly downloaded model immediately so engines pick it up live!
                runCatching { onModelsUpdated() }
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
            if (anyActivated) {
                runCatching { onModelsUpdated() }
            }
        }
    }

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
                displayName = "DINOv2-Small Pet Re-ID",
                sizeBytes = 24_427_763L,
                sha256 = "7cfc69bd1874d20b9dbecdab057f21aeac7b90c2f560bd0fb66af86c78024f62",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/pet_embedder_dinov2_small_int8.onnx"
            ),
            AiModelFileSpec(
                fileName = "siglip2_base_256_vision_int8.onnx",
                displayName = "SigLIP 2 Vision Search",
                sizeBytes = 94_737_653L,
                sha256 = "f2eb8ccfa3dc0b3761d9ea9a39554fe0f2be71b247ad7f68a80720ec88895650",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/siglip2_base_256_vision_int8.onnx"
            ),
            AiModelFileSpec(
                fileName = "glintr100.onnx",
                displayName = "ArcFace GlintR100 Face Re-ID",
                sizeBytes = 260_665_334L,
                sha256 = "4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf",
                downloadUrl = "$MODEL_DOWNLOAD_BASE/glintr100.onnx"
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
