package com.luminagallery.drive

import android.app.Application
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
        container.startRecognitionSettings()
        runCatching { MediaIndexScheduler.ensureScheduled(this) }
        runCatching { SmartScanScheduler.restoreOvernightScanIfPending(this) }
        runCatching { WidgetRefreshScheduler.syncSchedule(this) }
        runCatching { LuminaPhotoWidgetProvider.scheduleColdStartRecovery(this) }
        LuminaPhotoWidgetProvider.refreshOnExclusionsChanged(this, container.galleryExtrasRepository.excludedAlbumIdsFlow)
        LuminaPhotoWidgetProvider.refreshOnHiddenPeopleChanged(this, container.smartRecognitionManager.allPersonsFlow)
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (!::container.isInitialized) return
        runCatching { container.smartRecognitionManager.onTrimMemoryLevel(level) }
    }

    override fun onLowMemory() {
        super.onLowMemory()
        if (!::container.isInitialized) return
        runCatching { container.smartRecognitionManager.onSystemLowMemory() }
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
