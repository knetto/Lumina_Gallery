package com.luminagallery.drive

import android.app.Application
import android.content.ComponentCallbacks2
import androidx.work.Configuration
import coil3.ImageLoader
import coil3.PlatformContext
import coil3.SingletonImageLoader
import com.luminagallery.drive.data.local.CrashLogRecorder
import com.luminagallery.drive.data.repository.sync.LuminaWorkerFactory
import com.luminagallery.drive.data.repository.sync.MediaIndexScheduler
import com.luminagallery.drive.data.repository.sync.SmartScanScheduler
import com.luminagallery.drive.widget.LuminaPhotoWidgetProvider
import com.luminagallery.drive.widget.WidgetRefreshScheduler

class LuminaApplication : Application(), Configuration.Provider, SingletonImageLoader.Factory {

    lateinit var container: AppContainer
        private set

    override fun onCreate() {
        super.onCreate()
        CrashLogRecorder.install(this)
        container = AppContainer(this)
        runCatching { MediaIndexScheduler.ensureScheduled(this) }
        runCatching { SmartScanScheduler.restoreOvernightScanIfPending(this) }
        runCatching { WidgetRefreshScheduler.syncSchedule(this) }
        runCatching { LuminaPhotoWidgetProvider.scheduleColdStartRecovery(this) }
        LuminaPhotoWidgetProvider.refreshOnExclusionsChanged(this, container.galleryExtrasRepository.excludedAlbumIdsFlow)
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (!::container.isInitialized) return
        @Suppress("DEPRECATION")
        val critical = level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
            level >= ComponentCallbacks2.TRIM_MEMORY_MODERATE
        @Suppress("DEPRECATION")
        val shouldRelease = critical ||
            level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW ||
            level == ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN
        if (shouldRelease) {
            runCatching { container.smartRecognitionManager.onSystemMemoryPressure(critical = critical) }
        }
    }

    override fun onLowMemory() {
        super.onLowMemory()
        if (!::container.isInitialized) return
        runCatching { container.smartRecognitionManager.onSystemMemoryPressure(critical = true) }
    }

    override val workManagerConfiguration: Configuration
        get() = Configuration.Builder()
            .setWorkerFactory(
                LuminaWorkerFactory(
                    repository = container.galleryRepository,
                    localMediaRepository = container.localMediaRepository,
                    extrasRepository = container.galleryExtrasRepository,
                    ocrIndexerManager = container.ocrIndexerManager,
                    smartRecognitionManager = container.smartRecognitionManager,
                    networkMonitor = container.networkMonitor
                )
            )
            .build()

    override fun newImageLoader(context: PlatformContext): ImageLoader =
        container.coilCacheManager.currentImageLoader
}
