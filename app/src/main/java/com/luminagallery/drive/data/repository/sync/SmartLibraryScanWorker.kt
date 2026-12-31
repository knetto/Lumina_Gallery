package com.luminagallery.drive.data.repository.sync

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.Data
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.luminagallery.drive.LuminaApplication
import com.luminagallery.drive.MainActivity
import com.luminagallery.drive.R
import com.luminagallery.drive.data.remote.NetworkMonitor
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SmartIndexProgress
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext
import java.text.NumberFormat
import java.util.concurrent.TimeUnit

/**
 * Foreground-service WorkManager worker that scans People, Pets & Objects across local and
 * Google Drive libraries reliably overnight while charging on Wi-Fi — even with the screen off!
 *
 * Key overnight-reliability guarantees for 30,000+ photo libraries:
 *  - Holds a `PARTIAL_WAKE_LOCK` while scanning. A `WifiLock` is only taken before Android 10: later
 *    versions ignore the low-latency lock with the screen off and only burn extra power with it on.
 *  - Separates OS/JobScheduler preemption (`SYSTEM_INTERRUPTED`) from user Pause (`PAUSED_BY_USER`)
 *    so OS timeouts NEVER falsely mark the scan "done".
 *  - Self-chains fresh continuation slices (resetting `runAttemptCount` cleanly) on OS timeouts,
 *    thermal cooldowns, or transient OOMs — and maintains a charging+Wi-Fi overnight watchdog so
 *    even after a hard process kill or reboot, scanning resumes from the exact Room checkpoint!
 *  - Works behind active VPN tunnels on Wi-Fi without stalling on WorkManager's `UNMETERED` bug.
 */
class SmartLibraryScanWorker(
    appContext: Context,
    workerParams: WorkerParameters,
    private val smartRecognitionManager: SmartRecognitionManager,
    private val networkMonitor: NetworkMonitor
) : CoroutineWorker(appContext, workerParams) {

    private val numberFormat = NumberFormat.getIntegerInstance()
    private var lastNotificationUpdateMs: Long = 0L

    override suspend fun doWork(): Result {
        val isWatchdog = inputData.getBoolean(KEY_IS_OVERNIGHT_WATCHDOG, false)
        val isQwenPassOnly = inputData.getBoolean(KEY_IS_QWEN_PASS_ONLY, false)
        val ignoreCharging = inputData.getBoolean(KEY_IGNORE_CHARGING, false)
        val bypassScanPause = inputData.getBoolean(KEY_BYPASS_SCAN_PAUSE, false)
        val requireWifi = inputData.getBoolean(KEY_REQUIRE_WIFI, false)

        if (isQwenPassOnly) {
            if (smartRecognitionManager.isScanPausedByUser && !bypassScanPause) {
                return Result.success()
            }
            return runQwenPassOnlyWork(
                ignoreCharging = ignoreCharging,
                bypassScanPause = bypassScanPause,
                requireWifi = requireWifi,
                attempt = inputData.getInt(KEY_QWEN_ATTEMPT, 0)
            )
        }
        if (smartRecognitionManager.isScanPausedByUser) {
            SmartScanScheduler.cancelActiveScan(applicationContext)
            return Result.success()
        }
        if (isWatchdog && !smartRecognitionManager.isFullLibraryScanPending) {
            if (!smartRecognitionManager.isQwenReviewRunningFlow.value &&
                smartRecognitionManager.hasPendingQwenReviewsForCharging()
            ) {
                return runQwenPassOnlyWork(
                    ignoreCharging = false,
                    bypassScanPause = false,
                    requireWifi = requireWifi,
                    attempt = 0
                )
            }
            return Result.success()
        }

        val liveNet = networkMonitor.refreshNow()
        val isChargingNow = smartRecognitionManager.isDeviceCharging()
        if (requireWifi && !liveNet.isUnmeteredWifi) {
            // Re-arm overnight watchdog so as soon as Wi-Fi + charger are present it resumes!
            if (smartRecognitionManager.isFullLibraryScanPending) {
                SmartScanScheduler.scheduleOvernightChargingWatchdog(
                    context = applicationContext,
                    wifiOnly = true,
                    initialDelayMinutes = 15L
                )
            }
            return if (isWatchdog) Result.success() else Result.retry()
        }

        ensureNotificationChannel()

        // Promote to a dataSync Foreground Service when allowed so Android / HyperOS keeps scanning
        // while locked. When invoked from background overnight (screen off), Android 12+ may refuse
        // FGS start if battery optimization is enabled — catch gracefully, avoid spamming
        // SystemForegroundService on every progress tick, and keep scanning inside JobScheduler!
        var foregroundPromoted = runCatching {
            setForeground(
                buildForegroundInfo(
                    indexed = 0,
                    total = 0,
                    statusText = when {
                        isChargingNow ->
                            "Scanning while charging…"
                        requireWifi -> "Scanning on Wi-Fi in background…"
                        else -> "Scanning local photos in background…"
                    },
                    indeterminate = true
                )
            )
            true
        }.getOrDefault(false)

        val powerManager = applicationContext.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val wakeLock = runCatching {
            powerManager?.newWakeLock(
                PowerManager.PARTIAL_WAKE_LOCK,
                "LuminaGallery:SmartLibraryScan"
            )?.apply {
                setReferenceCounted(false)
                acquire(WAKE_LOCK_SLICE_MS)
            }
        }.getOrNull()

        val wifiManager = applicationContext.applicationContext
            .getSystemService(Context.WIFI_SERVICE) as? WifiManager
        val wifiLock = if (requireWifi && Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            runCatching {
                @Suppress("DEPRECATION")
                wifiManager?.createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "LuminaGallery:SmartLibraryWifiScan")?.apply {
                    setReferenceCounted(false)
                    acquire()
                }
            }.getOrNull()
        } else null

        var lastWakeLockRenewMs = System.currentTimeMillis()
        var lastOutcome: SmartRecognitionManager.ScanRunOutcome? = null

        return try {
            val outcome = smartRecognitionManager.syncSmartIndex(
                maxNewItemsPerRun = Int.MAX_VALUE,
                includeDrive = true,
                respectWifiOnlyForDrive = true,
                requireWifiThroughout = requireWifi,
                runningInBackgroundService = true,
                shouldStop = { isStopped || smartRecognitionManager.isScanPausedByUser },
                onProgressUpdate = { prog ->
                    if (isStopped || smartRecognitionManager.isScanPausedByUser) return@syncSmartIndex
                    val now = System.currentTimeMillis()
                    if (wakeLock != null && (now - lastWakeLockRenewMs) >= WAKE_LOCK_RENEW_INTERVAL_MS) {
                        runCatching { wakeLock.acquire(WAKE_LOCK_SLICE_MS) }
                        lastWakeLockRenewMs = now
                    }
                    if ((now - lastNotificationUpdateMs) >= NOTIFICATION_UPDATE_INTERVAL_MS) {
                        lastNotificationUpdateMs = now
                        foregroundPromoted = updateProgressNotification(prog, requireWifi, foregroundPromoted)
                    }
                },
                userInitiatedResume = false
            )
            lastOutcome = outcome
            // Only hand off to the standalone Qwen worker once Pass-1 finishes (or is not immediately
            // scheduling a competing continuation slice) so both workers never collide on scanMutex
            // or overwrite each other's NOTIFICATION_ID!
            if (outcome == SmartRecognitionManager.ScanRunOutcome.COMPLETED_ALL &&
                !smartRecognitionManager.isScanPausedByUser &&
                smartRecognitionManager.hasPendingQwenReviewsForCharging()
            ) {
                SmartScanScheduler.scheduleQwenRoleReviewPass(
                    context = applicationContext,
                    requireCharging = smartRecognitionManager.qwenChargingOnly,
                    keepExisting = true,
                    initialDelayMinutes = 0L
                )
            }
            handleCompletedSlice(
                outcome = outcome,
                requireWifi = requireWifi,
                isWatchdog = isWatchdog
            )
        } catch (ce: CancellationException) {
            withContext(NonCancellable) {
                val pausedByUser = smartRecognitionManager.isScanPausedByUser
                val cancelledByApp = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                    stopReason == WorkInfo.STOP_REASON_CANCELLED_BY_APP
                if (pausedByUser) {
                    cancelNotification(applicationContext)
                } else if (!cancelledByApp && smartRecognitionManager.isFullLibraryScanPending) {
                    // Android JobScheduler / HyperOS stopped us while the screen was off — arm an
                    // immediate continuation slice + charging watchdog so overnight scan NEVER stalls!
                    // Skip when STOP_REASON_CANCELLED_BY_APP (e.g. ExistingWorkPolicy.REPLACE) so we
                    // never race and enqueue a duplicate continuation slice!
                    SmartScanScheduler.scheduleContinuationSlice(
                        context = applicationContext,
                        wifiOnly = requireWifi,
                        initialDelaySeconds = 10L
                    )
                    SmartScanScheduler.scheduleOvernightChargingWatchdog(
                        context = applicationContext,
                        wifiOnly = requireWifi,
                        initialDelayMinutes = 12L
                    )
                }
            }
            throw ce
        } catch (oom: OutOfMemoryError) {
            runCatching { smartRecognitionManager.onSystemMemoryPressure(critical = true) }
            handleCompletedSlice(
                outcome = SmartRecognitionManager.ScanRunOutcome.PARTIAL_BATCH,
                requireWifi = requireWifi,
                isWatchdog = isWatchdog
            )
        } catch (e: Exception) {
            android.util.Log.w("SmartLibraryScanWorker", "Library scan worker failed", e)
            handleCompletedSlice(
                outcome = SmartRecognitionManager.ScanRunOutcome.PARTIAL_BATCH,
                requireWifi = requireWifi,
                isWatchdog = isWatchdog
            )
        } finally {
            runCatching {
                if (wifiLock?.isHeld == true) wifiLock.release()
            }
            runCatching {
                if (wakeLock?.isHeld == true) wakeLock.release()
            }
            // If completed all or user paused, always clear the ongoing notification cleanly
            if (lastOutcome == SmartRecognitionManager.ScanRunOutcome.COMPLETED_ALL ||
                smartRecognitionManager.isScanPausedByUser
            ) {
                cancelNotification(applicationContext)
            }
        }
    }

    private suspend fun runQwenPassOnlyWork(
        ignoreCharging: Boolean,
        bypassScanPause: Boolean = false,
        requireWifi: Boolean = false,
        attempt: Int
    ): Result {
        ensureNotificationChannel()
        var foregroundPromoted = runCatching {
            setForeground(
                buildForegroundInfo(
                    indexed = 0,
                    total = 0,
                    statusText = "Refining People & Groups with Qwen3.5-2B…",
                    indeterminate = true,
                    title = "Refining People & Groups"
                )
            )
            true
        }.getOrDefault(false)
        val powerManager = applicationContext.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val wakeLock = runCatching {
            powerManager?.newWakeLock(
                PowerManager.PARTIAL_WAKE_LOCK,
                "LuminaGallery:QwenRoleReview"
            )?.apply {
                setReferenceCounted(false)
                acquire(WAKE_LOCK_SLICE_MS)
            }
        }.getOrNull()

        var handedOffToNextSlice = false
        return try {
            val stats = smartRecognitionManager.runDeferredQwenRoleReviewPass(
                maxPhotosPerRun = 45,
                maxWallClockMs = 6L * 60L * 1000L,
                ignoreChargingRequirement = ignoreCharging,
                bypassScanPause = bypassScanPause,
                shouldStop = { isStopped || (!bypassScanPause && smartRecognitionManager.isScanPausedByUser) },
                onProgressUpdate = { reviewed, total, statusText ->
                    val now = System.currentTimeMillis()
                    if ((now - lastNotificationUpdateMs) >= NOTIFICATION_UPDATE_INTERVAL_MS) {
                        lastNotificationUpdateMs = now
                        foregroundPromoted = postProgressNotification(
                            indexed = reviewed,
                            total = total,
                            statusText = statusText,
                            indeterminate = total <= 0,
                            title = "Refining People & Groups",
                            foregroundPromoted = foregroundPromoted
                        )
                    }
                }
            )
            if (stats.outcome == SmartRecognitionManager.QwenPassOutcome.ALREADY_BUSY) {
                // Another Qwen worker or short maintenance lock holds scanMutex: never REPLACE or
                // kill an already-running Qwen pass; if a non-Qwen scan holds scanMutex, schedule
                // a gentle 2-minute keepExisting retry.
                if (!smartRecognitionManager.isQwenReviewRunningFlow.value &&
                    !isStopped &&
                    (bypassScanPause || !smartRecognitionManager.isScanPausedByUser) &&
                    smartRecognitionManager.hasAnyPendingQwenReviews()
                ) {
                    SmartScanScheduler.scheduleQwenRoleReviewPass(
                        context = applicationContext,
                        requireCharging = !ignoreCharging && smartRecognitionManager.isQwenChargingOnly(),
                        initialDelayMinutes = 2L,
                        ignoreCharging = ignoreCharging,
                        requireWifi = requireWifi,
                        attempt = attempt,
                        keepExisting = true,
                        bypassScanPause = bypassScanPause
                    )
                }
                return Result.success()
            }
            val cancelledByApp = SmartScanScheduler.qwenCancelledByApp ||
                (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                    isStopped && stopReason == WorkInfo.STOP_REASON_CANCELLED_BY_APP)
            val pausedByUser = !bypassScanPause && smartRecognitionManager.isScanPausedByUser
            if (!cancelledByApp && !pausedByUser) {
                val passEnd = if (isStopped) {
                    QwenRoleReasonerCore.PassEnd.INTERRUPTED
                } else {
                    when (stats.outcome) {
                        SmartRecognitionManager.QwenPassOutcome.COMPLETED_ALL -> QwenRoleReasonerCore.PassEnd.FINISHED
                        SmartRecognitionManager.QwenPassOutcome.PAUSED_THERMAL -> QwenRoleReasonerCore.PassEnd.THERMAL
                        SmartRecognitionManager.QwenPassOutcome.PAUSED_BATTERY_OR_CHARGING ->
                            QwenRoleReasonerCore.PassEnd.BATTERY_OR_CHARGING
                        SmartRecognitionManager.QwenPassOutcome.PAUSED_LOW_MEMORY -> QwenRoleReasonerCore.PassEnd.LOW_MEMORY
                        SmartRecognitionManager.QwenPassOutcome.STOPPED_BY_USER_OR_SYSTEM ->
                            QwenRoleReasonerCore.PassEnd.INTERRUPTED
                        SmartRecognitionManager.QwenPassOutcome.SESSION_UNAVAILABLE ->
                            QwenRoleReasonerCore.PassEnd.SESSION_FAILED
                        SmartRecognitionManager.QwenPassOutcome.SKIPPED_DISABLED_OR_INELIGIBLE ->
                            QwenRoleReasonerCore.PassEnd.DISABLED
                        SmartRecognitionManager.QwenPassOutcome.ALREADY_BUSY ->
                            QwenRoleReasonerCore.PassEnd.INTERRUPTED
                    }
                }
                val next = QwenRoleReasonerCore.planNextPass(
                    end = passEnd,
                    readyCount = stats.readyCount,
                    retryCount = stats.retryCount,
                    waitingForWifiCount = stats.waitingForWifiCount,
                    attempt = attempt,
                    requireCharging = !ignoreCharging && smartRecognitionManager.isQwenChargingOnly()
                )
                if (next != null) {
                    val sameUniqueWork = next.needsWifi == requireWifi
                    handedOffToNextSlice = sameUniqueWork && next.delayMinutes == 0L
                    SmartScanScheduler.scheduleQwenRoleReviewPass(
                        context = applicationContext,
                        requireCharging = next.needsCharging,
                        initialDelayMinutes = next.delayMinutes,
                        ignoreCharging = ignoreCharging && !next.needsCharging,
                        requireWifi = next.needsWifi,
                        attempt = next.attempt,
                        keepExisting = !sameUniqueWork,
                        appendOrReplace = sameUniqueWork,
                        bypassScanPause = bypassScanPause
                    )
                }
            }
            Result.success()
        } catch (ce: CancellationException) {
            withContext(NonCancellable) {
                val cancelledByApp = SmartScanScheduler.qwenCancelledByApp ||
                    (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                        stopReason == WorkInfo.STOP_REASON_CANCELLED_BY_APP)
                val pausedByUser = !bypassScanPause && smartRecognitionManager.isScanPausedByUser
                if (!cancelledByApp && !pausedByUser && attempt < 4 &&
                    !smartRecognitionManager.isQwenReviewRunningFlow.value &&
                    runCatching { smartRecognitionManager.hasAnyPendingQwenReviews() }.getOrDefault(false)
                ) {
                    val nextAttempt = (attempt + 1).coerceAtMost(4)
                    SmartScanScheduler.scheduleQwenRoleReviewPass(
                        context = applicationContext,
                        requireCharging = !ignoreCharging && smartRecognitionManager.isQwenChargingOnly(),
                        initialDelayMinutes = 3L,
                        ignoreCharging = ignoreCharging,
                        requireWifi = requireWifi,
                        attempt = nextAttempt,
                        keepExisting = true,
                        bypassScanPause = bypassScanPause
                    )
                }
            }
            throw ce
        } catch (e: Exception) {
            android.util.Log.w("SmartLibraryScanWorker", "Qwen role review worker failed", e)
            val pausedByUser = !bypassScanPause && smartRecognitionManager.isScanPausedByUser
            if (!isStopped && !pausedByUser &&
                smartRecognitionManager.hasAnyPendingQwenReviews()
            ) {
                val next = QwenRoleReasonerCore.planNextPass(
                    end = QwenRoleReasonerCore.PassEnd.SESSION_FAILED,
                    readyCount = 1,
                    retryCount = 0,
                    waitingForWifiCount = 0,
                    attempt = attempt,
                    requireCharging = !ignoreCharging && smartRecognitionManager.isQwenChargingOnly()
                )
                if (next != null) {
                    val sameUniqueWork = next.needsWifi == requireWifi
                    SmartScanScheduler.scheduleQwenRoleReviewPass(
                        context = applicationContext,
                        requireCharging = next.needsCharging,
                        initialDelayMinutes = next.delayMinutes,
                        ignoreCharging = ignoreCharging && !next.needsCharging,
                        requireWifi = next.needsWifi,
                        attempt = next.attempt,
                        keepExisting = !sameUniqueWork,
                        appendOrReplace = sameUniqueWork,
                        bypassScanPause = bypassScanPause
                    )
                }
            }
            Result.success()
        } finally {
            runCatching {
                if (wakeLock?.isHeld == true) wakeLock.release()
            }
            if (!handedOffToNextSlice) {
                cancelNotification(applicationContext)
            }
        }
    }

    private fun handleCompletedSlice(
        outcome: SmartRecognitionManager.ScanRunOutcome,
        requireWifi: Boolean,
        isWatchdog: Boolean
    ): Result {
        val pausedByUser = smartRecognitionManager.isScanPausedByUser
        val pendingFullScan = smartRecognitionManager.isFullLibraryScanPending
        val isCharging = smartRecognitionManager.isDeviceCharging()
        val isOnWifi = networkMonitor.refreshNow().isUnmeteredWifi
        val batteryTooLow = smartRecognitionManager.isBatteryTooLowForBackgroundScan()
        val isThermallyWarm = outcome == SmartRecognitionManager.ScanRunOutcome.PARTIAL_BATCH &&
            smartRecognitionManager.isDeviceThermallyWarmForBackground()

        val plan = planOvernightContinuation(
            outcome = outcome,
            isPausedByUser = pausedByUser,
            isFullScanPending = pendingFullScan,
            isCharging = isCharging,
            isOnWifi = isOnWifi,
            requireWifi = requireWifi,
            isBatteryTooLow = batteryTooLow,
            isThermallyWarm = isThermallyWarm
        )

        when (plan.action) {
            OvernightContinuationAction.CLEAR_AND_STOP -> {
                smartRecognitionManager.setFullLibraryScanPending(pending = false)
                SmartScanScheduler.cancelOvernightWatchdog(applicationContext)
                cancelNotification(applicationContext)
                return Result.success()
            }
            OvernightContinuationAction.CONTINUE_FRESH_SLICE -> {
                // Schedule a brand-new continuation slice (resets runAttemptCount to 0 so overnight
                // scans NEVER give up after 4 thermal/OS slices!) + keep charging watchdog armed.
                if (isWatchdog && outcome == SmartRecognitionManager.ScanRunOutcome.ALREADY_BUSY) {
                    // Main worker is already actively running — just keep the watchdog armed!
                    SmartScanScheduler.scheduleOvernightChargingWatchdog(
                        context = applicationContext,
                        wifiOnly = requireWifi,
                        initialDelayMinutes = 15L
                    )
                    return Result.success()
                }
                SmartScanScheduler.scheduleContinuationSlice(
                    context = applicationContext,
                    wifiOnly = requireWifi,
                    initialDelaySeconds = plan.delaySeconds
                )
                SmartScanScheduler.scheduleOvernightChargingWatchdog(
                    context = applicationContext,
                    wifiOnly = requireWifi,
                    initialDelayMinutes = 15L
                )
                return Result.success()
            }
            OvernightContinuationAction.WAIT_FOR_CHARGING_OR_WIFI -> {
                val needConnectivityForDrive = outcome == SmartRecognitionManager.ScanRunOutcome.WAITING_FOR_WIFI
                val effectiveWifiConstraint = requireWifi || needConnectivityForDrive
                SmartScanScheduler.scheduleOvernightChargingWatchdog(
                    context = applicationContext,
                    wifiOnly = effectiveWifiConstraint,
                    initialDelayMinutes = 15L
                )
                if (shouldDeferToNetworkConstrainedResume(outcome, pendingFullScan, pausedByUser, batteryTooLow)) {
                    SmartScanScheduler.scheduleContinuationSlice(
                        context = applicationContext,
                        wifiOnly = true,
                        initialDelaySeconds = 60L
                    )
                    return Result.success()
                }
                return if (isWatchdog || batteryTooLow) Result.success() else resultForFullScan(outcome, runAttemptCount, isPausedByUser = false)
            }
        }
    }

    private suspend fun updateProgressNotification(
        progress: SmartIndexProgress,
        requireWifi: Boolean,
        foregroundPromoted: Boolean
    ): Boolean {
        val total = progress.totalEligiblePhotos.coerceAtLeast(progress.totalInRun)
        val indexed = progress.totalIndexedPhotos.coerceIn(0, total.coerceAtLeast(1))
        val charging = smartRecognitionManager.isDeviceCharging()
        val text = if (total > 0) {
            val suffix = when {
                requireWifi -> " · Wi-Fi"
                charging -> " · Charging"
                else -> ""
            }
            val eta = progress.estimatedRemainingMs?.let {
                " · " + com.luminagallery.drive.data.repository.ai.formatScanEta(it)
            }
            val percent = com.luminagallery.drive.data.repository.ai.scanPercent(indexed, total)
            "$percent% · ${numberFormat.format(indexed)} / ${numberFormat.format(total)}${eta ?: suffix}"
        } else {
            progress.statusText ?: "Scanning photos & videos…"
        }
        return postProgressNotification(
            indexed = indexed,
            total = total,
            statusText = text,
            indeterminate = total <= 0 || progress.isDownloadingModels,
            foregroundPromoted = foregroundPromoted
        )
    }

    private suspend fun postProgressNotification(
        indexed: Int,
        total: Int,
        statusText: String,
        indeterminate: Boolean,
        title: String = "Scanning People & Objects",
        foregroundPromoted: Boolean
    ): Boolean {
        if (foregroundPromoted) {
            val stillFg = runCatching {
                setForeground(
                    buildForegroundInfo(
                        indexed = indexed,
                        total = total,
                        statusText = statusText,
                        indeterminate = indeterminate,
                        title = title
                    )
                )
                true
            }.getOrDefault(false)
            if (stillFg) return true
        }
        // When Android 12+ denied background FGS promotion, update the notification directly
        // via NotificationManager instead of repeatedly invoking SystemForegroundService!
        runCatching {
            val manager = applicationContext.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
            manager?.notify(
                NOTIFICATION_ID,
                buildNotification(
                    indexed = indexed,
                    total = total,
                    statusText = statusText,
                    indeterminate = indeterminate,
                    title = title
                )
            )
        }
        return false
    }

    private fun buildForegroundInfo(
        indexed: Int,
        total: Int,
        statusText: String,
        indeterminate: Boolean,
        title: String = "Scanning People & Objects"
    ): ForegroundInfo {
        val notification = buildNotification(
            indexed = indexed,
            total = total,
            statusText = statusText,
            indeterminate = indeterminate,
            title = title
        )
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ForegroundInfo(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            )
        } else {
            ForegroundInfo(NOTIFICATION_ID, notification)
        }
    }

    private fun buildNotification(
        indexed: Int,
        total: Int,
        statusText: String,
        indeterminate: Boolean,
        title: String = "Scanning People & Objects"
    ): Notification {
        val launchIntent = Intent(applicationContext, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val contentPendingIntent = PendingIntent.getActivity(
            applicationContext,
            0,
            launchIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val pauseIntent = Intent(applicationContext, SmartScanActionReceiver::class.java).apply {
            action = SmartScanActionReceiver.ACTION_PAUSE_SCAN
        }
        val pausePendingIntent = PendingIntent.getBroadcast(
            applicationContext,
            PAUSE_ACTION_REQUEST_CODE,
            pauseIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        return NotificationCompat.Builder(applicationContext, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle(title)
            .setContentText(statusText)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setCategory(NotificationCompat.CATEGORY_PROGRESS)
            .setContentIntent(contentPendingIntent)
            .setProgress(
                total.coerceAtLeast(1),
                indexed.coerceIn(0, total.coerceAtLeast(1)),
                indeterminate
            )
            .addAction(
                android.R.drawable.ic_media_pause,
                "Pause",
                pausePendingIntent
            )
            .build()
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val manager = applicationContext.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
            ?: return
        if (manager.getNotificationChannel(CHANNEL_ID) != null) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "People & Objects Background Scan",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Shows live progress while scanning photos on Wi-Fi in the background"
            setShowBadge(false)
            enableLights(false)
            enableVibration(false)
        }
        manager.createNotificationChannel(channel)
    }

    internal enum class OvernightContinuationAction {
        CLEAR_AND_STOP,
        CONTINUE_FRESH_SLICE,
        WAIT_FOR_CHARGING_OR_WIFI
    }

    internal data class OvernightContinuationPlan(
        val action: OvernightContinuationAction,
        val delaySeconds: Long = 0L
    )

    companion object {
        /**
         * Pure-Kotlin overnight continuation policy (100% JVM unit-testable):
         *  - Never stops early on OS/JobScheduler preemption (`SYSTEM_INTERRUPTED`) or thermal cooldown
         *    (`PARTIAL_BATCH`) while a full library scan is pending — chains a fresh continuation slice
         *    with a sensible cooldown delay AND keeps the charging+Wi-Fi watchdog armed all night!
         *  - Stops cleanly ONLY when `COMPLETED_ALL` or the user explicitly paused (`PAUSED_BY_USER`).
         */
        internal fun planOvernightContinuation(
            outcome: SmartRecognitionManager.ScanRunOutcome,
            isPausedByUser: Boolean,
            isFullScanPending: Boolean,
            isCharging: Boolean,
            isOnWifi: Boolean,
            requireWifi: Boolean,
            isBatteryTooLow: Boolean = false,
            isThermallyWarm: Boolean = false
        ): OvernightContinuationPlan {
            if (isPausedByUser || outcome == SmartRecognitionManager.ScanRunOutcome.PAUSED_BY_USER ||
                outcome == SmartRecognitionManager.ScanRunOutcome.COMPLETED_ALL
            ) {
                return OvernightContinuationPlan(OvernightContinuationAction.CLEAR_AND_STOP, 0L)
            }
            if (!isFullScanPending || isBatteryTooLow) {
                return OvernightContinuationPlan(OvernightContinuationAction.WAIT_FOR_CHARGING_OR_WIFI, 0L)
            }
            return when (outcome) {
                SmartRecognitionManager.ScanRunOutcome.SYSTEM_INTERRUPTED ->
                    if (!requireWifi || isOnWifi || isCharging) {
                        OvernightContinuationPlan(OvernightContinuationAction.CONTINUE_FRESH_SLICE, delaySeconds = 5L)
                    } else {
                        OvernightContinuationPlan(OvernightContinuationAction.WAIT_FOR_CHARGING_OR_WIFI, delaySeconds = 0L)
                    }
                SmartRecognitionManager.ScanRunOutcome.PARTIAL_BATCH ->
                    // Thermal severe / battery temperature cooldown: rest 3.5-4 min so phone cools down cleanly!
                    OvernightContinuationPlan(
                        action = OvernightContinuationAction.CONTINUE_FRESH_SLICE,
                        delaySeconds = when {
                            isThermallyWarm -> if (isCharging) 210L else 240L
                            isCharging -> 90L
                            else -> 120L
                        }
                    )
                SmartRecognitionManager.ScanRunOutcome.WAITING_FOR_WIFI ->
                    OvernightContinuationPlan(OvernightContinuationAction.WAIT_FOR_CHARGING_OR_WIFI, delaySeconds = 0L)
                SmartRecognitionManager.ScanRunOutcome.MODEL_DOWNLOADING,
                SmartRecognitionManager.ScanRunOutcome.ALREADY_BUSY ->
                    OvernightContinuationPlan(OvernightContinuationAction.CONTINUE_FRESH_SLICE, delaySeconds = 45L)
            }
        }

        internal fun shouldDeferToNetworkConstrainedResume(
            outcome: SmartRecognitionManager.ScanRunOutcome,
            pendingFullScan: Boolean,
            pausedByUser: Boolean,
            batteryTooLow: Boolean
        ): Boolean = outcome == SmartRecognitionManager.ScanRunOutcome.WAITING_FOR_WIFI &&
            pendingFullScan && !pausedByUser && !batteryTooLow

        internal fun resultForFullScan(
            outcome: SmartRecognitionManager.ScanRunOutcome,
            attempt: Int,
            isPausedByUser: Boolean = false
        ): Result {
            if (isPausedByUser) return Result.success()
            return when (outcome) {
                SmartRecognitionManager.ScanRunOutcome.COMPLETED_ALL,
                SmartRecognitionManager.ScanRunOutcome.PAUSED_BY_USER -> Result.success()
                SmartRecognitionManager.ScanRunOutcome.PARTIAL_BATCH ->
                    if (attempt < 4) Result.retry() else Result.failure()
                SmartRecognitionManager.ScanRunOutcome.SYSTEM_INTERRUPTED,
                SmartRecognitionManager.ScanRunOutcome.WAITING_FOR_WIFI,
                SmartRecognitionManager.ScanRunOutcome.MODEL_DOWNLOADING,
                SmartRecognitionManager.ScanRunOutcome.ALREADY_BUSY -> Result.retry()
            }
        }

        internal fun cancelNotification(context: Context) {
            runCatching {
                val manager = context.applicationContext
                    .getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
                manager?.cancel(NOTIFICATION_ID)
            }
        }

        const val UNIQUE_WORK_NAME = "lumina_smart_ai_library_scan"
        const val OVERNIGHT_CHARGING_WATCHDOG_WORK_NAME = "lumina_smart_ai_overnight_charging_watchdog"
        const val QWEN_ROLE_REVIEW_WORK_NAME = "lumina_qwen_role_review_pass"
        const val QWEN_DRIVE_WORK_NAME = "lumina_qwen_drive_review_pass"
        const val KEY_REQUIRE_WIFI = "require_wifi"
        const val KEY_IS_OVERNIGHT_WATCHDOG = "is_overnight_watchdog"
        const val KEY_IS_QWEN_PASS_ONLY = "is_qwen_pass_only"
        const val KEY_IGNORE_CHARGING = "ignore_charging"
        const val KEY_BYPASS_SCAN_PAUSE = "bypass_scan_pause"
        const val KEY_QWEN_ATTEMPT = "qwen_attempt"
        private const val CHANNEL_ID = "lumina_ai_library_scan"
        private const val NOTIFICATION_ID = 4108
        private const val PAUSE_ACTION_REQUEST_CODE = 4109
        private const val NOTIFICATION_UPDATE_INTERVAL_MS = 1_500L
        private const val WAKE_LOCK_SLICE_MS = 25L * 60L * 1000L
        private const val WAKE_LOCK_RENEW_INTERVAL_MS = 15L * 60L * 1000L
    }
}

/**
 * Handles the 1-tap "Pause" action button directly on the foreground scan notification so
 * pausing from the lock screen / notification shade persists the exact same durable user pause
 * as pausing inside People or Settings.
 */
class SmartScanActionReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        if (intent?.action != ACTION_PAUSE_SCAN) return
        val appContext = context.applicationContext
        val app = appContext as? LuminaApplication
        if (app != null) {
            runCatching { app.container.smartRecognitionManager.pauseLibraryScan() }
        } else {
            SmartRecognitionManager.persistUserScanPausedFlag(appContext, paused = true)
        }
        SmartScanScheduler.cancelActiveScan(appContext)
    }

    companion object {
        const val ACTION_PAUSE_SCAN = "com.luminagallery.drive.action.PAUSE_SMART_SCAN"
    }
}

object SmartScanScheduler {

    /**
     * Local and pinned photos scan offline. Gate Drive fetches per item.
     */
    fun startBackgroundLibraryScan(context: Context) {
        val wifiOnly = false
        val appContext = context.applicationContext
        SmartRecognitionManager.persistFullLibraryScanPending(
            context = appContext,
            pending = true,
            wifiOnly = wifiOnly
        )
        (appContext as? LuminaApplication)?.let { app ->
            runCatching { app.container.smartRecognitionManager.setFullLibraryScanPending(true, wifiOnly) }
        }

        val networkType = resolveWorkNetworkType(appContext, wifiOnly)
        val constraints = Constraints.Builder()
            .setRequiredNetworkType(networkType)
            .build()
        val input = Data.Builder()
            .putBoolean(SmartLibraryScanWorker.KEY_REQUIRE_WIFI, wifiOnly)
            .putBoolean(SmartLibraryScanWorker.KEY_IS_OVERNIGHT_WATCHDOG, false)
            .build()
        val request = OneTimeWorkRequestBuilder<SmartLibraryScanWorker>()
            .setConstraints(constraints)
            .setBackoffCriteria(BackoffPolicy.LINEAR, 30L, TimeUnit.SECONDS)
            .setInputData(input)
            .build()

        WorkManager.getInstance(appContext).enqueueUniqueWork(
            SmartLibraryScanWorker.UNIQUE_WORK_NAME,
            ExistingWorkPolicy.REPLACE,
            request
        )
        scheduleOvernightChargingWatchdog(
            context = appContext,
            wifiOnly = wifiOnly,
            initialDelayMinutes = 12L
        )
    }

    /**
     * Chains a fresh continuation slice (with `runAttemptCount = 0`) after an OS/JobScheduler
     * stop or thermal cooldown so overnight scans continue seamlessly for hours without hitting
     * retry limits.
     */
    internal fun scheduleContinuationSlice(
        context: Context,
        wifiOnly: Boolean,
        initialDelaySeconds: Long
    ) {
        val appContext = context.applicationContext
        if (SmartRecognitionManager.isUserScanPaused(appContext) ||
            !SmartRecognitionManager.isFullLibraryScanPending(appContext)
        ) {
            return
        }
        val networkType = resolveWorkNetworkType(appContext, wifiOnly)
        val constraints = Constraints.Builder()
            .setRequiredNetworkType(networkType)
            .build()
        val input = Data.Builder()
            .putBoolean(SmartLibraryScanWorker.KEY_REQUIRE_WIFI, wifiOnly)
            .putBoolean(SmartLibraryScanWorker.KEY_IS_OVERNIGHT_WATCHDOG, false)
            .build()
        val request = OneTimeWorkRequestBuilder<SmartLibraryScanWorker>()
            .setConstraints(constraints)
            .setInitialDelay(initialDelaySeconds.coerceAtLeast(0L), TimeUnit.SECONDS)
            .setBackoffCriteria(BackoffPolicy.LINEAR, 30L, TimeUnit.SECONDS)
            .setInputData(input)
            .build()

        WorkManager.getInstance(appContext).enqueueUniqueWork(
            SmartLibraryScanWorker.UNIQUE_WORK_NAME,
            ExistingWorkPolicy.APPEND_OR_REPLACE,
            request
        )
    }

    /**
     * Charging + Wi-Fi overnight safety-net worker: wakes up on Android's native charging/idle
     * JobScheduler window even if HyperOS or Doze killed the app process while the screen was off!
     */
    internal fun scheduleOvernightChargingWatchdog(
        context: Context,
        wifiOnly: Boolean,
        initialDelayMinutes: Long = 15L
    ) {
        val appContext = context.applicationContext
        if (SmartRecognitionManager.isUserScanPaused(appContext) ||
            !SmartRecognitionManager.isFullLibraryScanPending(appContext)
        ) {
            return
        }
        val constraints = Constraints.Builder()
            .setRequiresCharging(true)
            .setRequiredNetworkType(if (wifiOnly) NetworkType.CONNECTED else NetworkType.NOT_REQUIRED)
            .build()
        val input = Data.Builder()
            .putBoolean(SmartLibraryScanWorker.KEY_REQUIRE_WIFI, wifiOnly)
            .putBoolean(SmartLibraryScanWorker.KEY_IS_OVERNIGHT_WATCHDOG, true)
            .build()
        val request = OneTimeWorkRequestBuilder<SmartLibraryScanWorker>()
            .setConstraints(constraints)
            .setInitialDelay(initialDelayMinutes.coerceAtLeast(1L), TimeUnit.MINUTES)
            .setBackoffCriteria(BackoffPolicy.LINEAR, 5L, TimeUnit.MINUTES)
            .setInputData(input)
            .build()

        WorkManager.getInstance(appContext).enqueueUniqueWork(
            SmartLibraryScanWorker.OVERNIGHT_CHARGING_WATCHDOG_WORK_NAME,
            ExistingWorkPolicy.REPLACE,
            request
        )
    }

    /**
     * Self-healing hook invoked on cold start, reboot (`BOOT_COMPLETED`), app update
     * (`MY_PACKAGE_REPLACED`), and periodic `MediaIndexWorker` windows: if the user previously
     * started a full library scan that hasn't finished yet and hasn't been paused, automatically
     * re-arms the charging + Wi-Fi overnight scan!
     */
    fun restoreOvernightScanIfPending(context: Context) {
        val appContext = context.applicationContext
        if (!SmartRecognitionManager.isFullLibraryScanPending(appContext) ||
            SmartRecognitionManager.isUserScanPaused(appContext)
        ) {
            return
        }
        val wifiOnly = false // Discard the old network constraint on upgrade.
        scheduleOvernightChargingWatchdog(
            context = appContext,
            wifiOnly = wifiOnly,
            initialDelayMinutes = 1L
        )
        val app = appContext as? LuminaApplication
        if (app != null) {
            val isCharging = runCatching { app.container.smartRecognitionManager.isDeviceCharging() }.getOrDefault(false)
            if (isCharging) {
                scheduleContinuationSlice(
                    context = appContext,
                    wifiOnly = wifiOnly,
                    initialDelaySeconds = 5L
                )
            }
        }
    }

    internal fun cancelOvernightWatchdog(context: Context) {
        WorkManager.getInstance(context.applicationContext)
            .cancelUniqueWork(SmartLibraryScanWorker.OVERNIGHT_CHARGING_WATCHDOG_WORK_NAME)
    }

    @Volatile
    internal var qwenCancelledByApp: Boolean = false

    fun scheduleQwenRoleReviewPass(
        context: Context,
        requireCharging: Boolean,
        initialDelayMinutes: Long = 0L,
        ignoreCharging: Boolean = false,
        requireWifi: Boolean = false,
        attempt: Int = 0,
        keepExisting: Boolean = false,
        appendOrReplace: Boolean = false,
        bypassScanPause: Boolean = false,
        cancelOpposingWork: Boolean = false
    ) {
        val appContext = context.applicationContext
        if (!bypassScanPause && SmartRecognitionManager.isUserScanPaused(appContext)) return
        qwenCancelledByApp = false
        val constraints = Constraints.Builder()
            .setRequiresCharging(requireCharging)
            .setRequiredNetworkType(resolveWorkNetworkType(appContext, wifiOnly = requireWifi))
            .build()
        val input = Data.Builder()
            .putBoolean(SmartLibraryScanWorker.KEY_IS_QWEN_PASS_ONLY, true)
            .putBoolean(SmartLibraryScanWorker.KEY_IGNORE_CHARGING, ignoreCharging)
            .putBoolean(SmartLibraryScanWorker.KEY_REQUIRE_WIFI, requireWifi)
            .putBoolean(SmartLibraryScanWorker.KEY_BYPASS_SCAN_PAUSE, bypassScanPause)
            .putInt(SmartLibraryScanWorker.KEY_QWEN_ATTEMPT, attempt)
            .build()
        val requestBuilder = OneTimeWorkRequestBuilder<SmartLibraryScanWorker>()
            .setConstraints(constraints)
            .setInputData(input)
        if (initialDelayMinutes > 0L) {
            requestBuilder.setInitialDelay(initialDelayMinutes, TimeUnit.MINUTES)
        }
        val wm = WorkManager.getInstance(appContext)
        val targetWorkName = if (requireWifi) {
            SmartLibraryScanWorker.QWEN_DRIVE_WORK_NAME
        } else {
            SmartLibraryScanWorker.QWEN_ROLE_REVIEW_WORK_NAME
        }
        if (cancelOpposingWork) {
            val opposing = if (requireWifi) {
                SmartLibraryScanWorker.QWEN_ROLE_REVIEW_WORK_NAME
            } else {
                SmartLibraryScanWorker.QWEN_DRIVE_WORK_NAME
            }
            wm.cancelUniqueWork(opposing)
        }
        val policy = when {
            appendOrReplace -> ExistingWorkPolicy.APPEND_OR_REPLACE
            keepExisting -> ExistingWorkPolicy.KEEP
            else -> ExistingWorkPolicy.REPLACE
        }
        wm.enqueueUniqueWork(targetWorkName, policy, requestBuilder.build())
    }

    fun cancelQwenRoleReviewPass(context: Context) {
        qwenCancelledByApp = true
        val wm = WorkManager.getInstance(context.applicationContext)
        wm.cancelUniqueWork(SmartLibraryScanWorker.QWEN_ROLE_REVIEW_WORK_NAME)
        wm.cancelUniqueWork(SmartLibraryScanWorker.QWEN_DRIVE_WORK_NAME)
    }

    fun cancelActiveScan(context: Context) {
        qwenCancelledByApp = true
        val appContext = context.applicationContext
        SmartRecognitionManager.persistFullLibraryScanPending(appContext, pending = false)
        (appContext as? LuminaApplication)?.let { app ->
            runCatching { app.container.smartRecognitionManager.setFullLibraryScanPending(false) }
        }
        val wm = WorkManager.getInstance(appContext)
        wm.cancelUniqueWork(SmartLibraryScanWorker.UNIQUE_WORK_NAME)
        wm.cancelUniqueWork(SmartLibraryScanWorker.OVERNIGHT_CHARGING_WATCHDOG_WORK_NAME)
        wm.cancelUniqueWork(SmartLibraryScanWorker.QWEN_ROLE_REVIEW_WORK_NAME)
        wm.cancelUniqueWork(SmartLibraryScanWorker.QWEN_DRIVE_WORK_NAME)
        SmartLibraryScanWorker.cancelNotification(appContext)
    }

    private fun resolveWorkNetworkType(context: Context, wifiOnly: Boolean): NetworkType {
        if (!wifiOnly) return NetworkType.NOT_REQUIRED
        val vpnActive = (context.applicationContext as? LuminaApplication)?.let { app ->
            runCatching { app.container.networkMonitor.isVpnActive() }.getOrDefault(false)
        } ?: false
        // When a VPN tunnel is active, Android's WorkManager NetworkType.UNMETERED often misreports
        // Wi-Fi as metered and stalls jobs overnight; use CONNECTED here and let NetworkMonitor
        // enforce true underlying unmetered Wi-Fi inside the worker!
        return if (vpnActive) NetworkType.CONNECTED else NetworkType.UNMETERED
    }
}
