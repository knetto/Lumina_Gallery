package com.luminagallery.drive.data.repository

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.compose.runtime.Immutable
import androidx.core.content.FileProvider
import com.luminagallery.drive.BuildConfig
import com.luminagallery.drive.data.local.PreferencesManager
import com.luminagallery.drive.data.remote.NetworkMonitor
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
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.longOrNull
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale
import java.util.concurrent.TimeUnit

@Immutable
data class GitHubDeltaPatch(
    val baseApkSha256: String,
    val patchSha256: String,
    val patchSizeBytes: Long,
    val assetName: String,
    val downloadUrl: String
)

@Immutable
data class GitHubAppUpdate(
    val commitSha: String,
    val shortSha: String,
    val commitMessage: String,
    val commitDateLabel: String,
    val commitEpochMs: Long,
    val apkBlobSha: String,
    val apkSizeBytes: Long,
    val downloadUrl: String,
    val apkSha256: String = "",
    val releaseTag: String = "",
    val availableDeltas: List<GitHubDeltaPatch> = emptyList(),
    val matchedDelta: GitHubDeltaPatch? = null
) {
    val isGitHubRelease: Boolean
        get() = releaseTag.isNotBlank()

    val isSmartDeltaUpdate: Boolean
        get() = matchedDelta != null &&
            matchedDelta.patchSizeBytes > 0L &&
            (apkSizeBytes <= 0L || matchedDelta.patchSizeBytes < apkSizeBytes)

    val effectiveDownloadBytes: Long
        get() = matchedDelta?.patchSizeBytes?.takeIf { it > 0L } ?: apkSizeBytes

    val savedBytes: Long
        get() = if (isSmartDeltaUpdate && apkSizeBytes > 0L) {
            (apkSizeBytes - (matchedDelta?.patchSizeBytes ?: apkSizeBytes)).coerceAtLeast(0L)
        } else {
            0L
        }
}

@Immutable
sealed interface AppUpdateState {
    data object Idle : AppUpdateState
    data object Checking : AppUpdateState
    data class UpToDate(val checkedAtEpochMs: Long) : AppUpdateState
    data class Available(
        val update: GitHubAppUpdate,
        val showPopup: Boolean
    ) : AppUpdateState
    data class Downloading(
        val update: GitHubAppUpdate,
        val downloadedBytes: Long,
        val totalBytes: Long,
        val phaseLabel: String = ""
    ) : AppUpdateState {
        val progress: Float
            get() = if (totalBytes > 0L) (downloadedBytes.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) else 0f
    }
    data class ReadyToInstall(
        val update: GitHubAppUpdate,
        val apkFilePath: String,
        val needsInstallPermission: Boolean
    ) : AppUpdateState
    data class Error(
        val message: String,
        val update: GitHubAppUpdate? = null,
        val showPopup: Boolean = false
    ) : AppUpdateState
}

/**
 * Checks the public GitHub repository (`knetto/Lumina_Gallery`) for newer APK builds:
 *  1. **GitHub Releases (`releases/latest`)** first — supports up to **2 GB APK assets** with
 *     SHA-256 integrity verification (`asset.digest` or `SHA256:` release metadata) + signing cert check.
 *  2. **Legacy Git-tracked `apk/Lumina-Gallery.apk` on `main`** as automatic fallback when no
 *     GitHub Release has been published yet.
 *
 * Uses exact installed-APK cryptographic hashes (`SHA-256` for Releases, Git Blob `SHA-1` for
 * legacy Contents API) paired with `BuildConfig.BASE_COMMIT_EPOCH_MS` so:
 *  - Every published release/APK build triggers an update popup automatically.
 *  - Installing an update immediately matches the remote hash (zero update loops).
 *  - Unpushed local ADB dev builds never trigger downgrade prompts.
 */
class AppUpdateManager(
    private val context: Context,
    private val preferencesManager: PreferencesManager,
    private val networkMonitor: NetworkMonitor
) {
    private val httpClient: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(20, TimeUnit.SECONDS)
            .readTimeout(300, TimeUnit.SECONDS)
            .writeTimeout(20, TimeUnit.SECONDS)
            .followRedirects(true)
            .followSslRedirects(true)
            .retryOnConnectionFailure(true)
            .build()
    }

    private val updatesDir: File
        get() = File(context.cacheDir, UPDATES_DIR_NAME).apply { if (!exists()) mkdirs() }

    private val _state = MutableStateFlow<AppUpdateState>(AppUpdateState.Idle)
    val state: StateFlow<AppUpdateState> = _state.asStateFlow()

    private val managerScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    @Volatile
    private var activeDownloadJob: Job? = null

    @Volatile
    private var activeDownloadCall: Call? = null

    @Volatile
    private var cachedInstalledBlobSha: String? = null

    @Volatile
    private var cachedInstalledSha256: String? = null

    fun startDownloadAndInstall(activityContext: Context, update: GitHubAppUpdate) {
        if (activeDownloadJob?.isActive == true) return
        val appOrActivityCtx = activityContext
        activeDownloadJob = managerScope.launch {
            downloadAndInstallUpdate(appOrActivityCtx, update)
        }
    }

    fun cancelDownload() {
        val current = _state.value
        activeDownloadCall?.cancel()
        activeDownloadCall = null
        activeDownloadJob?.cancel()
        activeDownloadJob = null
        if (current is AppUpdateState.Downloading) {
            val token = sanitizeFileToken(current.update.shortSha)
            runCatching { File(updatesDir, "Lumina-Gallery-$token.apk.part").delete() }
            runCatching { File(updatesDir, "Lumina-Gallery-$token.lpatch.part").delete() }
            _state.value = AppUpdateState.Available(update = current.update, showPopup = true)
        }
    }

    suspend fun checkForUpdate(manual: Boolean): AppUpdateState = withContext(Dispatchers.IO) {
        val current = _state.value
        if (current is AppUpdateState.Downloading) return@withContext current

        if (!networkMonitor.networkState.value.isOnline) {
            if (manual) {
                val err = AppUpdateState.Error("No internet connection", showPopup = false)
                _state.value = err
                return@withContext err
            }
            return@withContext current
        }

        if (!manual) {
            val prefs = preferencesManager.getCurrentPreferences()
            if (!prefs.autoCheckUpdates) return@withContext current
            val lastCheck = preferencesManager.getLastUpdateCheckEpochMs()
            if (System.currentTimeMillis() - lastCheck < AUTO_CHECK_INTERVAL_MS) {
                return@withContext current
            }
        }

        if (manual) {
            _state.value = AppUpdateState.Checking
        }

        runCatching {
            val releaseUpdate = fetchLatestGitHubReleaseUpdate()
            if (releaseUpdate != null) {
                preferencesManager.setLastUpdateCheckEpochMs(System.currentTimeMillis())
                val localSha256 = getInstalledApkSha256()
                if (releaseUpdate.apkSha256.isNotBlank() &&
                    localSha256 != null &&
                    releaseUpdate.apkSha256.equals(localSha256, ignoreCase = true)
                ) {
                    pruneCachedApks(keepFileName = null)
                    val upToDate = AppUpdateState.UpToDate(System.currentTimeMillis())
                    _state.value = upToDate
                    return@withContext upToDate
                }
                if (BuildConfig.BASE_COMMIT_EPOCH_MS > 0L &&
                    releaseUpdate.commitEpochMs > 0L &&
                    releaseUpdate.commitEpochMs <= BuildConfig.BASE_COMMIT_EPOCH_MS
                ) {
                    val upToDate = AppUpdateState.UpToDate(System.currentTimeMillis())
                    _state.value = upToDate
                    return@withContext upToDate
                }
                val matchedDelta = if (localSha256 != null) {
                    releaseUpdate.availableDeltas.firstOrNull { delta ->
                        delta.baseApkSha256.equals(localSha256, ignoreCase = true)
                    }
                } else {
                    null
                }
                val resolvedRelease = if (matchedDelta != null) {
                    releaseUpdate.copy(matchedDelta = matchedDelta)
                } else {
                    releaseUpdate
                }
                return@withContext resolveUpdateAvailability(resolvedRelease, manual)
            }

            // Fallback: legacy Git-tracked apk/Lumina-Gallery.apk (< 100 MB) on main branch
            val contentsReq = Request.Builder()
                .url(GITHUB_CONTENTS_URL)
                .header("Accept", "application/vnd.github+json")
                .header("User-Agent", USER_AGENT)
                .build()

            val (remoteBlobSha, remoteSizeBytes) = httpClient.newCall(contentsReq).execute().use { resp ->
                when (resp.code) {
                    200 -> {
                        val json = JSONObject(resp.body?.string().orEmpty())
                        val sha = json.optString("sha", "").trim()
                        val size = json.optLong("size", 0L)
                        if (sha.isBlank()) throw IOException("Missing APK metadata from GitHub")
                        sha to size
                    }
                    404 -> throw IOException("No release or APK found on GitHub")
                    403 -> throw IOException("GitHub API rate limit reached — try again later")
                    else -> throw IOException("GitHub returned HTTP ${resp.code}")
                }
            }
            preferencesManager.setLastUpdateCheckEpochMs(System.currentTimeMillis())

            val localBlobSha = getInstalledApkGitBlobSha1()
            if (localBlobSha != null && remoteBlobSha.equals(localBlobSha, ignoreCase = true)) {
                pruneCachedApks(keepFileName = null)
                val upToDate = AppUpdateState.UpToDate(System.currentTimeMillis())
                _state.value = upToDate
                return@withContext upToDate
            }

            val commitsReq = Request.Builder()
                .url(GITHUB_COMMITS_URL)
                .header("Accept", "application/vnd.github+json")
                .header("User-Agent", USER_AGENT)
                .build()

            val commitInfo = httpClient.newCall(commitsReq).execute().use { resp ->
                if (resp.code != 200) {
                    throw IOException("Could not load commit info (HTTP ${resp.code})")
                }
                val arr = JSONArray(resp.body?.string().orEmpty())
                if (arr.length() == 0) {
                    throw IOException("No APK commits found on main")
                }
                val first = arr.getJSONObject(0)
                val commitSha = first.optString("sha", "").trim()
                val commitObj = first.optJSONObject("commit")
                val rawMessage = commitObj?.optString("message", "").orEmpty().trim()
                val isoDate = commitObj?.optJSONObject("committer")?.optString("date", "").orEmpty()
                    .ifBlank { commitObj?.optJSONObject("author")?.optString("date", "").orEmpty() }
                val commitEpochMs = parseIsoEpochMs(isoDate)
                Triple(commitSha, rawMessage, commitEpochMs)
            }

            val (commitSha, rawMessage, commitEpochMs) = commitInfo

            if (BuildConfig.BASE_COMMIT_EPOCH_MS > 0L &&
                commitEpochMs > 0L &&
                commitEpochMs <= BuildConfig.BASE_COMMIT_EPOCH_MS
            ) {
                val upToDate = AppUpdateState.UpToDate(System.currentTimeMillis())
                _state.value = upToDate
                return@withContext upToDate
            }

            val shortSha = commitSha.take(7).ifBlank { remoteBlobSha.take(7) }
            val update = GitHubAppUpdate(
                commitSha = commitSha.ifBlank { remoteBlobSha },
                shortSha = shortSha,
                commitMessage = rawMessage.ifBlank { "New Lumina Gallery build available on GitHub." },
                commitDateLabel = formatCommitDate(commitEpochMs),
                commitEpochMs = commitEpochMs,
                apkBlobSha = remoteBlobSha,
                apkSizeBytes = remoteSizeBytes,
                downloadUrl = "https://raw.githubusercontent.com/$REPO_OWNER/$REPO_NAME/${commitSha.ifBlank { BRANCH }}/$APK_REPO_PATH"
            )
            resolveUpdateAvailability(update, manual)
        }.getOrElse { err ->
            if (manual) {
                val errState = AppUpdateState.Error(
                    message = err.localizedMessage ?: "Failed to check for updates",
                    showPopup = false
                )
                _state.value = errState
                errState
            } else {
                current
            }
        }
    }

    private fun fetchLatestGitHubReleaseUpdate(): GitHubAppUpdate? {
        val req = Request.Builder()
            .url(GITHUB_LATEST_RELEASE_URL)
            .header("Accept", "application/vnd.github+json")
            .header("X-GitHub-Api-Version", "2022-11-28")
            .header("User-Agent", USER_AGENT)
            .build()

        return httpClient.newCall(req).execute().use { resp ->
            when (resp.code) {
                200 -> parseLatestReleaseJson(resp.body?.string().orEmpty())
                404 -> null
                403 -> throw IOException("GitHub API rate limit reached — try again later")
                else -> null
            }
        }
    }

    private suspend fun resolveUpdateAvailability(
        update: GitHubAppUpdate,
        manual: Boolean
    ): AppUpdateState {
        val skippedSha = preferencesManager.getDismissedUpdateSha()
        val shouldPop = manual || !skippedSha.equals(update.commitSha, ignoreCase = true)

        val token = sanitizeFileToken(update.shortSha)
        val existingFile = File(updatesDir, "Lumina-Gallery-$token.apk")
        if (existingFile.exists() && verifyDownloadedApkIntegrity(existingFile, update)) {
            val ready = AppUpdateState.ReadyToInstall(
                update = update,
                apkFilePath = existingFile.absolutePath,
                needsInstallPermission = !canRequestPackageInstalls()
            )
            _state.value = if (shouldPop) ready else AppUpdateState.Available(update, showPopup = false)
            return _state.value
        }

        val available = AppUpdateState.Available(update = update, showPopup = shouldPop)
        _state.value = available
        return available
    }

    fun reopenAvailablePopup() {
        when (val current = _state.value) {
            is AppUpdateState.Available -> _state.value = current.copy(showPopup = true)
            is AppUpdateState.Error -> {
                if (current.update != null) {
                    _state.value = AppUpdateState.Available(current.update, showPopup = true)
                }
            }
            else -> Unit
        }
    }

    fun dismissPopup() {
        when (val current = _state.value) {
            is AppUpdateState.Available -> _state.value = current.copy(showPopup = false)
            is AppUpdateState.ReadyToInstall -> _state.value = AppUpdateState.Available(current.update, showPopup = false)
            is AppUpdateState.Error -> _state.value = if (current.update != null) {
                AppUpdateState.Available(current.update, showPopup = false)
            } else {
                AppUpdateState.Idle
            }
            else -> Unit
        }
    }

    suspend fun skipUpdate(commitSha: String) {
        preferencesManager.setDismissedUpdateSha(commitSha)
        dismissPopup()
    }

    suspend fun downloadAndInstallUpdate(
        activityContext: Context,
        update: GitHubAppUpdate
    ) = withContext(Dispatchers.IO) {
        val token = sanitizeFileToken(update.shortSha)
        val finalName = "Lumina-Gallery-$token.apk"
        val finalFile = File(updatesDir, finalName)
        val partFile = File(updatesDir, "$finalName.part")
        val deltaPartFile = File(updatesDir, "Lumina-Gallery-$token.lpatch.part")

        if (finalFile.exists() && verifyDownloadedApkIntegrity(finalFile, update)) {
            handleReadyApk(activityContext, update, finalFile)
            return@withContext
        }

        _state.value = AppUpdateState.Downloading(
            update = update,
            downloadedBytes = 0L,
            totalBytes = update.effectiveDownloadBytes,
            phaseLabel = if (update.isSmartDeltaUpdate) "Downloading smart update…" else "Downloading update…"
        )

        val downloadResult = runCatching {
            pruneCachedApks(keepFileName = finalName)
            if (partFile.exists()) partFile.delete()
            if (deltaPartFile.exists()) deltaPartFile.delete()

            val requiredBytes = update.apkSizeBytes.coerceAtLeast(0L) + 64L * 1024L * 1024L
            val freeBytes = updatesDir.usableSpace
            if (update.apkSizeBytes > 0L && freeBytes in 1L until requiredBytes) {
                val needMb = (requiredBytes / (1024L * 1024L)).coerceAtLeast(1L)
                throw IOException("Not enough free storage to install update (need ~${needMb} MB free)")
            }

            // Fast path: download ONLY the tiny smart delta patch (~6-8 MB) & reconstruct signed APK locally!
            // If delta fails for any non-cancellation reason, transparently fall back to the full slim APK.
            var reconstructedViaDelta = false
            val delta = update.matchedDelta
            val installedApkPath = context.applicationInfo.sourceDir
            if (update.isSmartDeltaUpdate && delta != null && !installedApkPath.isNullOrBlank()) {
                val installedApkFile = File(installedApkPath)
                if (installedApkFile.isFile && installedApkFile.canRead()) {
                    val deltaAttempt = runCatching {
                        streamDownloadToFile(
                            url = delta.downloadUrl,
                            destFile = deltaPartFile,
                            expectedSizeBytes = delta.patchSizeBytes,
                            update = update,
                            phaseLabel = "Downloading smart update…"
                        )
                        val actualPatchSha = computeSha256(deltaPartFile)
                        if (actualPatchSha == null || !actualPatchSha.equals(delta.patchSha256, ignoreCase = true)) {
                            throw IOException("Smart delta checksum mismatch")
                        }
                        _state.value = AppUpdateState.Downloading(
                            update = update,
                            downloadedBytes = 0L,
                            totalBytes = update.apkSizeBytes.coerceAtLeast(1L),
                            phaseLabel = "Applying smart patch…"
                        )
                        ApkDeltaPatcher.applyPatch(
                            baseApk = installedApkFile,
                            patchFile = deltaPartFile,
                            targetOutApk = partFile,
                            expectedTargetSha256 = update.apkSha256.ifBlank { null },
                            onProgress = { written, total ->
                                _state.value = AppUpdateState.Downloading(
                                    update = update,
                                    downloadedBytes = written,
                                    totalBytes = total,
                                    phaseLabel = "Applying smart patch…"
                                )
                            }
                        )
                    }
                    runCatching { deltaPartFile.delete() }
                    deltaAttempt.onFailure { err ->
                        if (err is CancellationException) throw err
                        runCatching { partFile.delete() }
                    }
                    reconstructedViaDelta = deltaAttempt.isSuccess
                }
            }

            // Full APK fallback (initial transition, skipped many versions, or delta mismatch)
            if (!reconstructedViaDelta) {
                val fallbackUpdate = if (update.matchedDelta != null) update.copy(matchedDelta = null) else update
                streamDownloadToFile(
                    url = fallbackUpdate.downloadUrl,
                    destFile = partFile,
                    expectedSizeBytes = fallbackUpdate.apkSizeBytes,
                    update = fallbackUpdate,
                    phaseLabel = "Downloading update…"
                )
            }

            // 1. Verify final APK matches cryptographic hash (SHA-256 for GitHub Releases, Git blob SHA-1 for legacy)
            if (!verifyDownloadedApkIntegrity(partFile, update)) {
                partFile.delete()
                throw IOException("Downloaded APK integrity check failed — please retry")
            }

            // 2. Verify APK package name & signing certificate SHA-256 match the installed app
            if (!verifyApkSignatureMatchesInstalled(partFile)) {
                partFile.delete()
                throw IOException("Update APK signature does not match installed Lumina Gallery — blocked for security")
            }

            if (finalFile.exists()) finalFile.delete()
            if (!partFile.renameTo(finalFile)) {
                partFile.copyTo(finalFile, overwrite = true)
                partFile.delete()
            }

            handleReadyApk(activityContext, update, finalFile)
        }
        downloadResult.onFailure { err ->
            runCatching { partFile.delete() }
            runCatching { deltaPartFile.delete() }
            if (err is CancellationException) {
                if (_state.value is AppUpdateState.Downloading) {
                    _state.value = AppUpdateState.Available(update = update, showPopup = true)
                }
                throw err
            }
            _state.value = AppUpdateState.Error(
                message = err.localizedMessage ?: "Failed to download update",
                update = update,
                showPopup = true
            )
        }
    }

    private suspend fun streamDownloadToFile(
        url: String,
        destFile: File,
        expectedSizeBytes: Long,
        update: GitHubAppUpdate,
        phaseLabel: String
    ) = withContext(Dispatchers.IO) {
        val req = Request.Builder()
            .url(url)
            .header("User-Agent", USER_AGENT)
            .build()

        val call = httpClient.newCall(req)
        activeDownloadCall = call
        try {
            call.execute().use { resp ->
                if (!resp.isSuccessful) {
                    throw IOException("Download failed (HTTP ${resp.code})")
                }
                val body = resp.body ?: throw IOException("Empty download response")
                val totalBytes = body.contentLength().takeIf { it > 0L } ?: expectedSizeBytes
                var downloaded = 0L
                var lastEmitTime = 0L

                body.byteStream().use { input ->
                    FileOutputStream(destFile).use { output ->
                        val buffer = ByteArray(64 * 1024)
                        while (isActive) {
                            val read = input.read(buffer)
                            if (read < 0) break
                            output.write(buffer, 0, read)
                            downloaded += read
                            val now = System.currentTimeMillis()
                            if (now - lastEmitTime >= 80L || downloaded == totalBytes) {
                                lastEmitTime = now
                                _state.value = AppUpdateState.Downloading(
                                    update = update,
                                    downloadedBytes = downloaded,
                                    totalBytes = totalBytes,
                                    phaseLabel = phaseLabel
                                )
                            }
                        }
                        if (!isActive) throw CancellationException("Update download cancelled")
                    }
                }
            }
        } finally {
            if (activeDownloadCall === call) activeDownloadCall = null
        }
    }

    private fun verifyApkSignatureMatchesInstalled(apkFile: File): Boolean = runCatching {
        val pm = context.packageManager
        val installedSigners = readInstalledSigningCertSha256s(pm)
        if (installedSigners.isEmpty()) return@runCatching true
        val archiveInfo = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            @Suppress("DEPRECATION")
            pm.getPackageArchiveInfo(apkFile.absolutePath, PackageManager.GET_SIGNING_CERTIFICATES)
        } else {
            @Suppress("DEPRECATION")
            pm.getPackageArchiveInfo(apkFile.absolutePath, PackageManager.GET_SIGNATURES)
        } ?: return@runCatching false

        // Allow base package match (release vs .debug suffix)
        val installedBasePkg = context.packageName.removeSuffix(".debug")
        val archiveBasePkg = archiveInfo.packageName.orEmpty().removeSuffix(".debug")
        if (archiveBasePkg != installedBasePkg) return@runCatching false

        val archiveSigners = extractSignerSha256s(archiveInfo)
        archiveSigners.isNotEmpty() && archiveSigners.any { it in installedSigners }
    }.getOrDefault(false)

    private fun readInstalledSigningCertSha256s(pm: PackageManager): Set<String> = runCatching {
        val info = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            pm.getPackageInfo(context.packageName, PackageManager.GET_SIGNING_CERTIFICATES)
        } else {
            @Suppress("DEPRECATION")
            pm.getPackageInfo(context.packageName, PackageManager.GET_SIGNATURES)
        }
        extractSignerSha256s(info)
    }.getOrDefault(emptySet())

    @Suppress("DEPRECATION")
    private fun extractSignerSha256s(pkgInfo: android.content.pm.PackageInfo): Set<String> {
        val sigs = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val signingInfo = pkgInfo.signingInfo
            if (signingInfo != null) {
                if (signingInfo.hasMultipleSigners()) signingInfo.apkContentsSigners
                else signingInfo.signingCertificateHistory
            } else {
                pkgInfo.signatures
            }
        } else {
            pkgInfo.signatures
        } ?: return emptySet()

        val md = MessageDigest.getInstance("SHA-256")
        return sigs.mapTo(HashSet()) { sig ->
            md.reset()
            md.digest(sig.toByteArray()).joinToString("") { "%02x".format(it) }
        }
    }

    private suspend fun handleReadyApk(
        activityContext: Context,
        update: GitHubAppUpdate,
        apkFile: File
    ) {
        val hasPerm = canRequestPackageInstalls()
        _state.value = AppUpdateState.ReadyToInstall(
            update = update,
            apkFilePath = apkFile.absolutePath,
            needsInstallPermission = !hasPerm
        )
        if (hasPerm) {
            withContext(Dispatchers.Main) {
                launchPackageInstaller(activityContext, apkFile)
            }
        }
    }

    fun canRequestPackageInstalls(): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            runCatching { context.packageManager.canRequestPackageInstalls() }.getOrDefault(true)
        } else {
            true
        }
    }

    fun openInstallUnknownAppsSettings(activityContext: Context) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val intent = Intent(
                Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                Uri.parse("package:${context.packageName}")
            ).apply {
                if (activityContext !is Activity) {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
            }
            runCatching { activityContext.startActivity(intent) }
        }
    }

    fun refreshInstallPermissionAndLaunchIfReady(activityContext: Context) {
        val current = _state.value as? AppUpdateState.ReadyToInstall ?: return
        val hasPerm = canRequestPackageInstalls()
        if (current.needsInstallPermission && hasPerm) {
            _state.value = current.copy(needsInstallPermission = false)
            val file = File(current.apkFilePath)
            if (file.exists()) {
                launchPackageInstaller(activityContext, file)
            }
        }
    }

    fun launchDownloadedInstaller(activityContext: Context) {
        val current = _state.value as? AppUpdateState.ReadyToInstall ?: return
        val file = File(current.apkFilePath)
        if (!file.exists()) {
            _state.value = AppUpdateState.Available(current.update, showPopup = true)
            return
        }
        if (!canRequestPackageInstalls()) {
            _state.value = current.copy(needsInstallPermission = true)
            openInstallUnknownAppsSettings(activityContext)
            return
        }
        launchPackageInstaller(activityContext, file)
    }

    private fun launchPackageInstaller(activityContext: Context, apkFile: File) {
        runCatching {
            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                apkFile
            )
            val intent = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(uri, "application/vnd.android.package-archive")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            activityContext.startActivity(intent)
        }.onFailure { err ->
            val current = _state.value as? AppUpdateState.ReadyToInstall
            _state.value = AppUpdateState.Error(
                message = err.localizedMessage ?: "Could not open Android package installer",
                update = current?.update,
                showPopup = true
            )
        }
    }

    private fun verifyDownloadedApkIntegrity(file: File, update: GitHubAppUpdate): Boolean {
        if (!file.isFile || file.length() <= 0L) return false
        if (update.apkSha256.isNotBlank()) {
            val actual = computeSha256(file) ?: return false
            return actual.equals(update.apkSha256, ignoreCase = true)
        }
        if (update.apkBlobSha.isNotBlank()) {
            val actual = computeGitBlobSha1(file) ?: return false
            return actual.equals(update.apkBlobSha, ignoreCase = true)
        }
        return update.apkSizeBytes <= 0L || file.length() == update.apkSizeBytes
    }

    private fun getInstalledApkGitBlobSha1(): String? {
        cachedInstalledBlobSha?.let { return it }
        val apkPath = context.applicationInfo.sourceDir ?: return null
        val computed = computeGitBlobSha1(File(apkPath))
        if (computed != null) {
            cachedInstalledBlobSha = computed
        }
        return computed
    }

    private fun getInstalledApkSha256(): String? {
        cachedInstalledSha256?.let { return it }
        val apkPath = context.applicationInfo.sourceDir ?: return null
        val computed = computeSha256(File(apkPath))
        if (computed != null) {
            cachedInstalledSha256 = computed
        }
        return computed
    }

    private fun computeSha256(file: File): String? = runCatching {
        if (!file.exists() || !file.canRead()) return null
        val digest = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { input ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val read = input.read(buf)
                if (read < 0) break
                digest.update(buf, 0, read)
            }
        }
        digest.digest().joinToString("") { "%02x".format(it) }
    }.getOrNull()

    private fun computeGitBlobSha1(file: File): String? = runCatching {
        if (!file.exists() || !file.canRead()) return null
        val digest = MessageDigest.getInstance("SHA-1")
        val header = "blob ${file.length()}\u0000".toByteArray(Charsets.US_ASCII)
        digest.update(header)
        FileInputStream(file).use { input ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val read = input.read(buf)
                if (read < 0) break
                digest.update(buf, 0, read)
            }
        }
        digest.digest().joinToString("") { "%02x".format(it) }
    }.getOrNull()

    private fun pruneCachedApks(keepFileName: String?) {
        updatesDir.listFiles()?.forEach { f ->
            if (keepFileName == null || f.name != keepFileName) {
                runCatching { f.delete() }
            }
        }
    }

    companion object {
        const val REPO_OWNER = "knetto"
        const val REPO_NAME = "Lumina_Gallery"
        const val BRANCH = "main"
        const val APK_REPO_PATH = "apk/Lumina-Gallery.apk"
        const val RELEASE_APK_ASSET_NAME = "Lumina-Gallery.apk"

        private const val GITHUB_LATEST_RELEASE_URL =
            "https://api.github.com/repos/$REPO_OWNER/$REPO_NAME/releases/latest"
        private const val GITHUB_CONTENTS_URL =
            "https://api.github.com/repos/$REPO_OWNER/$REPO_NAME/contents/$APK_REPO_PATH?ref=$BRANCH"
        private const val GITHUB_COMMITS_URL =
            "https://api.github.com/repos/$REPO_OWNER/$REPO_NAME/commits?path=$APK_REPO_PATH&sha=$BRANCH&per_page=1"
        private const val USER_AGENT = "LuminaGallery-Android/${BuildConfig.VERSION_NAME}"
        private const val UPDATES_DIR_NAME = "app_updates"
        private const val AUTO_CHECK_INTERVAL_MS = 15 * 60 * 1000L

        private val releaseJsonParser = Json { ignoreUnknownKeys = true }
        private val SHA256_HEX_REGEX = Regex("""(?i)\b(?:sha256[:\s=]+)([0-9a-f]{64})\b""")
        private val DELTA_LINE_REGEX = Regex("""(?i)^DELTA:([0-9a-f]{64}):([0-9a-f]{64}):([A-Za-z0-9._\-]+\.lpatch)$""")
        private val PURE_SHA256_REGEX = Regex("""(?i)^[0-9a-f]{64}$""")

        internal fun sanitizeFileToken(raw: String): String =
            raw.replace(Regex("""[^A-Za-z0-9._-]"""), "_").take(32).ifBlank { "latest" }

        internal fun extractReleaseSha256(assetDigest: String?, releaseBody: String?): String {
            val cleanDigest = assetDigest.orEmpty().trim()
            if (cleanDigest.startsWith("sha256:", ignoreCase = true)) {
                val hex = cleanDigest.substringAfter(':').trim()
                if (PURE_SHA256_REGEX.matches(hex)) return hex.lowercase(Locale.US)
            } else if (PURE_SHA256_REGEX.matches(cleanDigest)) {
                return cleanDigest.lowercase(Locale.US)
            }
            val bodyMatch = SHA256_HEX_REGEX.find(releaseBody.orEmpty())
            return bodyMatch?.groupValues?.getOrNull(1)?.lowercase(Locale.US).orEmpty()
        }

        internal fun cleanReleaseNotes(rawBody: String, releaseName: String, tagName: String): String {
            val filtered = rawBody
                .lineSequence()
                .filterNot { line ->
                    val trimmed = line.trim()
                    trimmed.startsWith("SHA256:", ignoreCase = true) ||
                        trimmed.startsWith("DELTA:", ignoreCase = true) ||
                        trimmed.startsWith("<!--") && trimmed.endsWith("-->")
                }
                .joinToString("\n")
                .trim()
            return when {
                filtered.isNotBlank() && releaseName.isNotBlank() && !filtered.startsWith(releaseName) ->
                    "$releaseName\n\n$filtered"
                filtered.isNotBlank() -> filtered
                releaseName.isNotBlank() -> releaseName
                tagName.isNotBlank() -> "New Lumina Gallery release ($tagName) available on GitHub."
                else -> "New Lumina Gallery release available on GitHub."
            }
        }

        internal fun parseLatestReleaseJson(rawJson: String): GitHubAppUpdate? {
            if (rawJson.isBlank()) return null
            val root = runCatching { releaseJsonParser.parseToJsonElement(rawJson).jsonObject }.getOrNull()
                ?: return null
            fun JsonObject.str(key: String): String =
                (this[key] as? JsonPrimitive)?.contentOrNull?.trim().orEmpty()
            fun JsonObject.lng(key: String): Long =
                (this[key] as? JsonPrimitive)?.longOrNull ?: 0L

            val isDraft = (root["draft"] as? JsonPrimitive)?.contentOrNull.equals("true", ignoreCase = true)
            if (isDraft) return null

            val assets = (root["assets"] as? JsonArray) ?: return null
            var chosenAsset: JsonObject? = null
            val assetsByName = HashMap<String, JsonObject>(assets.size * 2)
            for (el in assets) {
                val obj = el as? JsonObject ?: continue
                val name = obj.str("name")
                if (name.isNotBlank()) {
                    assetsByName[name.lowercase(Locale.US)] = obj
                }
                if (name.equals(RELEASE_APK_ASSET_NAME, ignoreCase = true)) {
                    chosenAsset = obj
                } else if (chosenAsset == null && name.endsWith(".apk", ignoreCase = true)) {
                    chosenAsset = obj
                }
            }
            val asset = chosenAsset ?: return null
            val downloadUrl = asset.str("browser_download_url")
            if (downloadUrl.isBlank()) return null

            val tagName = root.str("tag_name").ifBlank { "latest" }
            val releaseName = root.str("name")
            val rawBody = root.str("body")
            val sizeBytes = asset.lng("size")
            val assetDigest = asset.str("digest")
            val sha256 = extractReleaseSha256(assetDigest, rawBody)
            val publishedIso = asset.str("updated_at").ifBlank { root.str("published_at") }
            val epochMs = parseIsoEpochMs(publishedIso)
            val displayTag = tagName.take(18)

            val deltas = ArrayList<GitHubDeltaPatch>(4)
            for (line in rawBody.lineSequence()) {
                val m = DELTA_LINE_REGEX.matchEntire(line.trim()) ?: continue
                val baseSha = m.groupValues[1].lowercase(Locale.US)
                val patchSha = m.groupValues[2].lowercase(Locale.US)
                val assetName = m.groupValues[3]
                val deltaAsset = assetsByName[assetName.lowercase(Locale.US)] ?: continue
                val deltaUrl = deltaAsset.str("browser_download_url")
                val deltaSize = deltaAsset.lng("size")
                if (deltaUrl.isNotBlank() && deltaSize > 0L) {
                    deltas.add(
                        GitHubDeltaPatch(
                            baseApkSha256 = baseSha,
                            patchSha256 = patchSha,
                            patchSizeBytes = deltaSize,
                            assetName = assetName,
                            downloadUrl = deltaUrl
                        )
                    )
                }
            }

            return GitHubAppUpdate(
                commitSha = tagName,
                shortSha = displayTag,
                commitMessage = cleanReleaseNotes(rawBody, releaseName, tagName),
                commitDateLabel = formatCommitDate(epochMs),
                commitEpochMs = epochMs,
                apkBlobSha = "",
                apkSizeBytes = sizeBytes,
                downloadUrl = downloadUrl,
                apkSha256 = sha256,
                releaseTag = tagName,
                availableDeltas = deltas
            )
        }

        private fun parseIsoEpochMs(iso: String): Long {
            if (iso.isBlank()) return 0L
            return runCatching { Instant.parse(iso).toEpochMilli() }.getOrDefault(0L)
        }

        private fun formatCommitDate(epochMs: Long): String {
            if (epochMs <= 0L) return "Recent update"
            return runCatching {
                val zdt = Instant.ofEpochMilli(epochMs).atZone(ZoneId.systemDefault())
                DateTimeFormatter.ofPattern("MMM d, yyyy · HH:mm", Locale.getDefault()).format(zdt)
            }.getOrDefault("Recent update")
        }
    }
}
