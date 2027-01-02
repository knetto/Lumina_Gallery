package com.luminagallery.drive.ui.components

import android.annotation.SuppressLint
import android.graphics.Bitmap
import android.graphics.PointF
import android.os.Looper
import android.os.SystemClock
import android.view.MotionEvent
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CloseFullscreen
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.DarkMode
import androidx.compose.material.icons.rounded.LightMode
import androidx.compose.material.icons.rounded.Map
import androidx.compose.material.icons.rounded.MoreVert
import androidx.compose.material.icons.rounded.MyLocation
import androidx.compose.material.icons.rounded.OpenInFull
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.zIndex
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import coil3.compose.AsyncImage
import coil3.request.ImageRequest
import com.luminagallery.drive.LocalGalleryImageLoader
import com.luminagallery.drive.data.remote.DriveConstants
import com.luminagallery.drive.domain.model.GeoTaggedMediaItem
import org.maplibre.android.MapLibre
import org.maplibre.android.camera.CameraPosition
import org.maplibre.android.camera.CameraUpdateFactory
import org.maplibre.android.geometry.LatLng
import org.maplibre.android.geometry.LatLngBounds
import org.maplibre.android.maps.MapLibreMap
import org.maplibre.android.maps.MapLibreMapOptions
import org.maplibre.android.maps.MapView
import org.maplibre.android.maps.Style
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.tan

@Immutable
data class MapPhotoCluster(
    val id: String,
    val latitude: Double,
    val longitude: Double,
    val items: List<GeoTaggedMediaItem>
) {
    val coverItem get() = items.first().item
    val count get() = items.size
}

/**
 * Pure-Kotlin screen-space hit-testing for touch-transparent map photo pins so MapLibre receives
 * 100% of raw multi-touch pinch/zoom/pan gestures even when fingers start directly on photo pins!
 */
internal object MapPinHitTest {
    data class ProjectedPin(
        val cluster: MapPhotoCluster,
        val anchorX: Float,
        val anchorY: Float
    )

    /**
     * Resolves which photo pin (if any) sits beneath a screen tap at ([tapX], [tapY]), matching
     * exact visual Z-order: selected pin first (`zIndex = 10f`), then remaining pins in reverse
     * draw order (topmost painted pin wins) with a comfortable [slopPx] touch margin.
     */
    fun findTappedCluster(
        tapX: Float,
        tapY: Float,
        pins: List<ProjectedPin>,
        pinWidthPx: Float,
        pinTotalHeightPx: Float,
        selectedClusterId: String?,
        slopPx: Float = 0f
    ): MapPhotoCluster? {
        if (pins.isEmpty()) return null
        val halfW = pinWidthPx * 0.5f + slopPx
        fun hits(pin: ProjectedPin): Boolean {
            val left = pin.anchorX - halfW
            val right = pin.anchorX + halfW
            val top = pin.anchorY - pinTotalHeightPx - slopPx
            val bottom = pin.anchorY + slopPx
            return tapX in left..right && tapY in top..bottom
        }

        // 1. Selected pin is rendered on top (`zIndex = 10f`), so test it first.
        if (selectedClusterId != null) {
            pins.firstOrNull { it.cluster.id == selectedClusterId }?.let { selectedPin ->
                if (hits(selectedPin)) return selectedPin.cluster
            }
        }
        // 2. Otherwise check in reverse paint order so the visually front-most pin always wins.
        for (i in pins.lastIndex downTo 0) {
            val pin = pins[i]
            if (pin.cluster.id == selectedClusterId) continue
            if (hits(pin)) return pin.cluster
        }
        return null
    }
}

private const val STYLE_OPENFREEMAP_LIBERTY = "https://tiles.openfreemap.org/styles/liberty"
private const val STYLE_OPENFREEMAP_DARK = "https://tiles.openfreemap.org/styles/dark"

private class LiveMapCaptureHolder {
    // Double-buffered ping/pong bitmaps so RenderThread never reads a bitmap while UI thread
    // writes a fresh TextureView frame into it, and Skia always sees a distinct Bitmap for upload.
    private val buffers = arrayOfNulls<Bitmap>(2)
    private var nextSlot: Int = 0
    private var lastCaptureUptimeMs: Long = 0L
    private var lastCapLat: Double = Double.NaN
    private var lastCapLon: Double = Double.NaN
    private var lastCapWorldPx: Float = 0f
    private var lastCapBearing: Double = Double.NaN
    private var lastCapDark: Boolean? = null
    private var revision: Int = 0

    fun reset() {
        lastCaptureUptimeMs = 0L
        lastCapLat = Double.NaN
        lastCapLon = Double.NaN
        lastCapWorldPx = 0f
        lastCapBearing = Double.NaN
        lastCapDark = null
    }

    fun capture(
        mapView: MapView,
        map: MapLibreMap,
        density: Float,
        isDarkStyle: Boolean,
        force: Boolean = false
    ): LiveMapGlobeSnapshot? {
        val now = SystemClock.uptimeMillis()
        val vw = mapView.width
        val vh = mapView.height
        if (vw < 32 || vh < 32) return null
        if (abs(map.cameraPosition.tilt) > 1.5) return null
        val tv = findMapTextureView(mapView) ?: return null
        if (!tv.isAvailable) return null

        val proj = map.projection
        val center = proj.fromScreenLocation(PointF(vw * 0.5f, vh * 0.5f))
        val cLat = center.latitude.coerceIn(-85.0, 85.0)
        val cLon = center.longitude
        val pCenter = proj.toScreenLocation(LatLng(cLat, cLon))
        val dLon = if (cLon > 179.0) -0.05 else 0.05
        val pEast = proj.toScreenLocation(LatLng(cLat, cLon + dLon))
        val pxPerDeg = hypot((pEast.x - pCenter.x).toDouble(), (pEast.y - pCenter.y).toDouble()) / abs(dLon)
        val mapWorldPx = if (pxPerDeg > 0.01) {
            pxPerDeg * 360.0
        } else {
            512.0 * density.toDouble().coerceAtLeast(1.0) * 2.0.pow(map.cameraPosition.zoom.coerceIn(0.0, 22.0))
        }
        val maxSide = 720
        val scale = (maxSide.toFloat() / maxOf(vw, vh).toFloat()).coerceAtMost(1f)
        val bw = (vw * scale).roundToInt().coerceAtLeast(32)
        val bh = (vh * scale).roundToInt().coerceAtLeast(32)
        val capWorldPx = (mapWorldPx * (bw.toDouble() / vw.toDouble())).toFloat()
        val bearing = map.cameraPosition.bearing

        val cameraMoved = !lastCapLat.isFinite() ||
            abs(cLat - lastCapLat) > 1e-4 ||
            abs(cLon - lastCapLon) > 1e-4 ||
            abs(capWorldPx - lastCapWorldPx) > 1.5f ||
            abs(bearing - lastCapBearing) > 0.25 ||
            lastCapDark != isDarkStyle

        // MapLibre is demand-driven and only fires frame-rendered callbacks when camera moves or
        // new vector tiles/labels finish drawing. Throttle smoothly so streamed tiles ALWAYS land
        // on the 3D globe without ever skipping newly decoded network tiles!
        val minIntervalMs = if (cameraMoved) 65L else 180L
        if (!force && now - lastCaptureUptimeMs < minIntervalMs) return null

        val slot = nextSlot
        var target = buffers[slot]
        if (target == null || target.isRecycled || target.width != bw || target.height != bh) {
            // Do not synchronously recycle a bitmap that RenderThread might still reference;
            // drop our reference cleanly so GC reclaims it after the current GPU frame finishes.
            target = runCatching { Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888) }.getOrNull()
                ?: return null
            buffers[slot] = target
        }
        val captured = runCatching { tv.getBitmap(target) }.getOrNull() ?: return null
        nextSlot = 1 - slot
        lastCaptureUptimeMs = now
        lastCapLat = cLat
        lastCapLon = cLon
        lastCapWorldPx = capWorldPx
        lastCapBearing = bearing
        lastCapDark = isDarkStyle
        revision++
        return LiveMapGlobeSnapshot(
            bitmap = captured,
            revision = revision,
            centerLatDeg = cLat,
            centerLonDeg = cLon,
            worldPx = capWorldPx,
            bearingDeg = bearing,
            isDarkStyle = isDarkStyle
        )
    }

    fun release() {
        buffers[0] = null
        buffers[1] = null
        reset()
    }
}

/**
 * Flagship 120Hz GPU-accelerated Vector Photo Map powered by MapLibre Native + OpenFreeMap
 * (100% API-key-free, zero watermarks, silky native C++ fling/pinch/scroll-wheel/rotate/tilt controls!):
 *  - Defaults to sleek AMOLED dark vector streets (`dark`) matching Samsung One UI Gallery,
 *    with 1-tap toggle to crisp pastel daytime vector streets (`liberty`).
 *  - `initialFocusItems` lets the Locations hero map frame your #1 country (e.g. Netherlands)
 *    nicely while keeping ALL worldwide geotagged pins seamlessly available when panning/zooming!
 *  - Hooks `MapView`'s direct native camera & render-frame listeners (`OnCameraIsChanging`,
 *    `OnCameraDidChange`, `OnDidFinishRenderingFrame`) + live projection scale so mouse-wheel
 *    scrolling, pinch-zooming, panning, flinging, rotating, and tilting ALL update photo clusters
 *    & screen positions smoothly on EVERY frame (even when MapLibre's CameraChangeDispatcher is idle!).
 */
@SuppressLint("ClickableViewAccessibility")
@Composable
fun SamsungPhotoMap(
    geoItems: List<GeoTaggedMediaItem>,
    selectedClusterId: String?,
    onSelectCluster: (MapPhotoCluster?) -> Unit,
    modifier: Modifier = Modifier,
    initialFocusItems: List<GeoTaggedMediaItem> = geoItems,
    cameraPaddingBottomPx: Int = 0,
    isMapExpanded: Boolean = false,
    onUserInteractMap: (() -> Unit)? = null,
    onToggleExpandMap: (() -> Unit)? = null
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val density = LocalDensity.current
    val haptic = LocalHapticFeedback.current

    // Initialize MapLibre native library once cleanly
    remember(context) {
        MapLibre.getInstance(context.applicationContext)
        true
    }

    val defaultDark = MaterialTheme.colorScheme.background.luminance() < 0.5f
    var isDarkStyle by remember { mutableStateOf(defaultDark) }
    var mapLibreRef by remember { mutableStateOf<MapLibreMap?>(null) }
    var mapLoadFailed by remember { mutableStateOf(false) }
    var cameraTick by remember { mutableIntStateOf(0) }
    var lastSyncUptimeMs by remember { mutableLongStateOf(0L) }
    var currentZoom by remember { mutableDoubleStateOf(7.0) }
    var globeCenterLat by remember { mutableDoubleStateOf(52.1) }
    var globeCenterLon by remember { mutableDoubleStateOf(5.3) }
    var globeBearing by remember { mutableDoubleStateOf(0.0) }
    var isGlobeGestureActive by remember { mutableStateOf(false) }
    var isSideZoomActive by remember { mutableStateOf(false) }
    var isPinchGlobeTakeover by remember { mutableStateOf(false) }
    var isMapTouchActive by remember { mutableStateOf(false) }
    var isCameraAnimating by remember { mutableStateOf(false) }
    var hasFittedInitial by remember(initialFocusItems) { mutableStateOf(false) }
    var pressedClusterId by remember { mutableStateOf<String?>(null) }
    var liveGlobeSnapshot by remember { mutableStateOf<LiveMapGlobeSnapshot?>(null) }
    val liveCaptureHolder = remember { LiveMapCaptureHolder() }
    val flatEdgeZoomTracker = remember { HiddenRightEdgeZoomTracker() }
    val latestIsDarkStyle by rememberUpdatedState(isDarkStyle)
    val latestCurrentZoom by rememberUpdatedState(currentZoom)
    val fullEdgeWidthDp = 38.dp
    val fullEdgeWidthPx = with(density) { fullEdgeWidthDp.toPx() }
    val fullEdgeSlopPx = with(density) { 6.dp.toPx() }

    // Camera fingerprint to avoid idle recompositions while guaranteeing zero missed frames
    var lastProjCenterLat by remember { mutableDoubleStateOf(Double.NaN) }
    var lastProjCenterLon by remember { mutableDoubleStateOf(Double.NaN) }
    var lastProjZoom by remember { mutableDoubleStateOf(Double.NaN) }
    var lastProjBearing by remember { mutableDoubleStateOf(Double.NaN) }
    var lastProjTilt by remember { mutableDoubleStateOf(Double.NaN) }

    val pinWidthPx = with(density) { 54.dp.toPx() }
    val pinTotalHeightPx = with(density) { 62.dp.toPx() }
    val pinTapSlopPx = with(density) { 6.dp.toPx() }
    val zoomBucket = (currentZoom * 2.0).roundToInt() / 2.0
    val clusterCellPx = with(density) { 58.dp.toPx() }.toDouble()
    val clusters = remember(geoItems, zoomBucket) {
        buildVectorClusters(
            items = geoItems,
            zoom = zoomBucket,
            density = density.density.toDouble(),
            cellSizePx = clusterCellPx
        )
    }

    val latestClusters by rememberUpdatedState(clusters)
    val latestSelectedClusterId by rememberUpdatedState(selectedClusterId)
    val latestOnSelectCluster by rememberUpdatedState(onSelectCluster)
    val latestOnUserInteract by rememberUpdatedState(onUserInteractMap)
    val latestFocusItems by rememberUpdatedState(initialFocusItems.ifEmpty { geoItems })
    val latestCameraPaddingBottomPx by rememberUpdatedState(cameraPaddingBottomPx)

    fun hitTestPinAtScreenPoint(map: MapLibreMap, sx: Float, sy: Float): MapPhotoCluster? {
        val current = latestClusters
        if (current.isEmpty()) return null
        val projection = map.projection
        val projected = ArrayList<MapPinHitTest.ProjectedPin>(current.size)
        for (cluster in current) {
            val pt = projection.toScreenLocation(LatLng(cluster.latitude, cluster.longitude))
            projected.add(MapPinHitTest.ProjectedPin(cluster, pt.x, pt.y))
        }
        return MapPinHitTest.findTappedCluster(
            tapX = sx,
            tapY = sy,
            pins = projected,
            pinWidthPx = pinWidthPx,
            pinTotalHeightPx = pinTotalHeightPx,
            selectedClusterId = latestSelectedClusterId,
            slopPx = pinTapSlopPx
        )
    }

    fun applyDirectZoomFromTouch(targetZoom: Double) {
        isCameraAnimating = false
        val prevZoom = currentZoom
        val clamped = targetZoom.coerceIn(MapGlobeMath.MIN_ZOOM, MapGlobeMath.MAX_ZOOM)
        if (MapGlobeMath.crossedGlobeBoundary(prevZoom, clamped)) {
            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
        }
        currentZoom = clamped
        val map = mapLibreRef ?: return
        val camPos = CameraPosition.Builder(map.cameraPosition)
            .target(LatLng(globeCenterLat, globeCenterLon))
            .zoom(clamped)
            .bearing(globeBearing)
            .tilt(if (clamped <= MapGlobeMath.GLOBE_ENTER_ZOOM) 0.0 else map.cameraPosition.tilt)
            .build()
        map.moveCamera(CameraUpdateFactory.newCameraPosition(camPos))
        lastProjCenterLat = globeCenterLat
        lastProjCenterLon = globeCenterLon
        lastProjZoom = clamped
        lastProjBearing = globeBearing
        cameraTick++
    }

    val mapView = remember {
        val options = MapLibreMapOptions.createFromAttributes(context)
            .textureMode(true) // TextureView respects Compose rounded corners & overlapping sheets cleanly!
            .attributionEnabled(false)
            .logoEnabled(false)
            .compassEnabled(false)
        var prevPinchSpan = 0f
        MapView(context, options).apply {
            onCreate(null)
            // Unified gesture handler on MapView:
            //  1. Snapchat 100% hidden full-right-edge vertical swipe-to-zoom (top to bottom!)
            //     — only locks on vertical drag so taps on pins & horizontal pans stay 100% free!
            //  2. Continuous 2-finger pinch-out past MapLibre's viewport minZoom clamp into 3D Globe!
            //  3. Multi-touch gestures stay inside MapView even when fingers start over photo pins!
            setOnTouchListener { v, event ->
                v.parent?.requestDisallowInterceptTouchEvent(true)
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        isMapTouchActive = true
                        isCameraAnimating = false
                        isSideZoomActive = false
                        isPinchGlobeTakeover = false
                        prevPinchSpan = 0f
                        flatEdgeZoomTracker.onDown(
                            x = event.x,
                            y = event.y,
                            viewportWidthPx = v.width.toFloat(),
                            edgeWidthPx = fullEdgeWidthPx,
                            currentZoom = latestCurrentZoom
                        )
                        val hit = mapLibreRef?.let { hitTestPinAtScreenPoint(it, event.x, event.y) }
                        pressedClusterId = hit?.id
                        false
                    }
                    MotionEvent.ACTION_POINTER_DOWN -> {
                        isMapTouchActive = true
                        isCameraAnimating = false
                        flatEdgeZoomTracker.onMultiTouchOrCancel()
                        isSideZoomActive = false
                        if (event.pointerCount >= 2) {
                            prevPinchSpan = hypot(
                                event.getX(0) - event.getX(1),
                                event.getY(0) - event.getY(1)
                            )
                        }
                        pressedClusterId = null
                        latestOnUserInteract?.invoke()
                        false
                    }
                    MotionEvent.ACTION_MOVE -> {
                        if (event.pointerCount == 1 && !isPinchGlobeTakeover) {
                            val outcome = flatEdgeZoomTracker.onMove(
                                x = event.x,
                                y = event.y,
                                viewportHeightPx = v.height.toFloat(),
                                slopPx = fullEdgeSlopPx
                            )
                            if (outcome.consumed) {
                                if (outcome.justLocked) {
                                    isSideZoomActive = true
                                    pressedClusterId = null
                                    latestOnUserInteract?.invoke()
                                    mapLibreRef?.let { m ->
                                        if (v.width > 0 && v.height > 0) {
                                            val c = m.projection.fromScreenLocation(PointF(v.width * 0.5f, v.height * 0.5f))
                                            globeCenterLat = MapGlobeMath.clampLatitude(c.latitude)
                                            globeCenterLon = MapGlobeMath.normalizeLongitude(c.longitude)
                                            globeBearing = m.cameraPosition.bearing
                                        }
                                    }
                                    val cancel = MotionEvent.obtain(event).apply {
                                        action = MotionEvent.ACTION_CANCEL
                                    }
                                    try {
                                        onTouchEvent(cancel)
                                    } finally {
                                        cancel.recycle()
                                    }
                                }
                                if (outcome.crossedGlobe) {
                                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                } else if (outcome.hapticStepTick) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                                outcome.nextZoom?.let { applyDirectZoomFromTouch(it) }
                                return@setOnTouchListener true
                            }
                        } else if (event.pointerCount >= 2) {
                            val curSpan = hypot(
                                event.getX(0) - event.getX(1),
                                event.getY(0) - event.getY(1)
                            )
                            val activeZ = latestCurrentZoom
                            if (prevPinchSpan > 20f && curSpan > 20f &&
                                (isPinchGlobeTakeover || (activeZ <= MapGlobeMath.GLOBE_INTERACTIVE_ZOOM && curSpan < prevPinchSpan))
                            ) {
                                if (!isPinchGlobeTakeover) {
                                    isPinchGlobeTakeover = true
                                    val cancel = MotionEvent.obtain(event).apply {
                                        action = MotionEvent.ACTION_CANCEL
                                    }
                                    try {
                                        onTouchEvent(cancel)
                                    } finally {
                                        cancel.recycle()
                                    }
                                }
                                val scale = (curSpan / prevPinchSpan).toDouble().coerceIn(0.4, 2.5)
                                prevPinchSpan = curSpan
                                applyDirectZoomFromTouch(activeZ + ln(scale) / ln(2.0))
                                return@setOnTouchListener true
                            }
                            prevPinchSpan = curSpan
                        }
                        false
                    }
                    MotionEvent.ACTION_POINTER_UP -> {
                        prevPinchSpan = 0f
                        isPinchGlobeTakeover
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        isMapTouchActive = false
                        pressedClusterId = null
                        prevPinchSpan = 0f
                        val wasEdge = flatEdgeZoomTracker.onUp()
                        val wasPinch = isPinchGlobeTakeover
                        isSideZoomActive = false
                        isPinchGlobeTakeover = false
                        wasEdge || wasPinch
                    }
                    else -> false
                }
            }
            // Mouse-wheel / trackpad scroll zoom (e.g. Phone Link / DeX) -> also focus map & hide sheet!
            setOnGenericMotionListener { _, event ->
                if (event.actionMasked == MotionEvent.ACTION_SCROLL) {
                    latestOnUserInteract?.invoke()
                }
                false
            }
        }
    }

    /**
     * Reads LIVE center & pixel-exact zoom directly from MapLibre's C++ NativeMapView projection
     * (never stale `Transform.cameraPosition` cache!) and triggers pin re-projection/re-clustering
     * whenever the camera moved, zoomed, rotated, or tilted.
     */
    fun syncCameraFromMap(map: MapLibreMap, force: Boolean = false, unlockGlobe: Boolean = false) {
        val now = SystemClock.uptimeMillis()
        if (!force && now - lastSyncUptimeMs < 16L) return
        val applySync = {
            val w = mapView.width
            val h = mapView.height
            if (w > 0 && h > 0) {
                val proj = map.projection
                val center = proj.fromScreenLocation(PointF(w * 0.5f, h * 0.5f))
                val cLat = center.latitude.coerceIn(-85.0, 85.0)
                val cLon = center.longitude

                // Measure live world pixel width directly via native `pixelForLatLng` (rotation-invariant!)
                val pCenter = proj.toScreenLocation(LatLng(cLat, cLon))
                val dLon = if (cLon > 179.0) -0.05 else 0.05
                val pEast = proj.toScreenLocation(LatLng(cLat, cLon + dLon))
                val pxPerDeg = hypot((pEast.x - pCenter.x).toDouble(), (pEast.y - pCenter.y).toDouble()) / abs(dLon)
                val worldPx = pxPerDeg * 360.0
                val baseWorldPx = 512.0 * density.density.toDouble().coerceAtLeast(1.0)
                val liveZoom = if (worldPx > 1.0) {
                    (ln(worldPx / baseWorldPx) / ln(2.0)).coerceIn(0.0, 22.0)
                } else {
                    map.cameraPosition.zoom
                }

                val cam = map.cameraPosition
                val changed = force ||
                    !lastProjCenterLat.isFinite() ||
                    abs(cLat - lastProjCenterLat) > 1e-6 ||
                    abs(cLon - lastProjCenterLon) > 1e-6 ||
                    abs(liveZoom - lastProjZoom) > 1e-3 ||
                    abs(cam.bearing - lastProjBearing) > 1e-2 ||
                    abs(cam.tilt - lastProjTilt) > 1e-2

                if (changed) {
                    lastSyncUptimeMs = SystemClock.uptimeMillis()
                    lastProjCenterLat = cLat
                    lastProjCenterLon = cLon
                    lastProjZoom = liveZoom
                    lastProjBearing = cam.bearing
                    lastProjTilt = cam.tilt
                    val waitingForInitialFit = !hasFittedInitial && latestFocusItems.isNotEmpty()
                    val lockedInGlobe = !unlockGlobe && (
                        isGlobeGestureActive || isSideZoomActive || isPinchGlobeTakeover ||
                            (!isCameraAnimating && MapGlobeMath.isGlobeInteractive(currentZoom))
                        )
                    if (!waitingForInitialFit && !lockedInGlobe && (unlockGlobe || force || isMapTouchActive || isCameraAnimating)) {
                        currentZoom = liveZoom
                        globeCenterLat = MapGlobeMath.clampLatitude(cLat)
                        globeCenterLon = MapGlobeMath.normalizeLongitude(cLon)
                        globeBearing = cam.bearing
                    }
                    cameraTick++
                }
                if (currentZoom <= MapGlobeMath.GLOBE_ENTER_ZOOM + 1.8 || liveZoom <= MapGlobeMath.GLOBE_ENTER_ZOOM + 1.8) {
                    liveCaptureHolder.capture(
                        mapView = mapView,
                        map = map,
                        density = density.density,
                        isDarkStyle = latestIsDarkStyle,
                        force = force || liveGlobeSnapshot == null
                    )?.let { liveGlobeSnapshot = it }
                }
            }
        }
        if (Looper.myLooper() == Looper.getMainLooper()) {
            applySync()
        } else {
            mapView.post(applySync)
        }
    }

    DisposableEffect(lifecycleOwner, mapView) {
        val cameraChangingListener = MapView.OnCameraIsChangingListener {
            mapLibreRef?.let { syncCameraFromMap(it) }
        }
        val cameraDidChangeListener = MapView.OnCameraDidChangeListener { _ ->
            mapLibreRef?.let { syncCameraFromMap(it, force = true) }
        }
        val frameRenderedListener = MapView.OnDidFinishRenderingFrameListener { _, _, _ ->
            val map = mapLibreRef ?: return@OnDidFinishRenderingFrameListener
            if (latestCurrentZoom <= MapGlobeMath.GLOBE_ENTER_ZOOM + 1.8) {
                mapView.post {
                    liveCaptureHolder.capture(
                        mapView = mapView,
                        map = map,
                        density = density.density,
                        isDarkStyle = latestIsDarkStyle,
                        force = liveGlobeSnapshot == null || liveGlobeSnapshot?.isDarkStyle != latestIsDarkStyle
                    )?.let { liveGlobeSnapshot = it }
                }
            }
        }
        val mapRenderedListener = MapView.OnDidFinishRenderingMapListener { fully ->
            val map = mapLibreRef ?: return@OnDidFinishRenderingMapListener
            if (fully && latestCurrentZoom <= MapGlobeMath.GLOBE_ENTER_ZOOM + 1.8) {
                mapView.post {
                    liveCaptureHolder.capture(
                        mapView = mapView,
                        map = map,
                        density = density.density,
                        isDarkStyle = latestIsDarkStyle,
                        force = true
                    )?.let { liveGlobeSnapshot = it }
                }
            }
        }
        val failLoadListener = MapView.OnDidFailLoadingMapListener {
            mapLoadFailed = true
        }
        mapView.addOnCameraIsChangingListener(cameraChangingListener)
        mapView.addOnCameraDidChangeListener(cameraDidChangeListener)
        mapView.addOnDidFinishRenderingFrameListener(frameRenderedListener)
        mapView.addOnDidFinishRenderingMapListener(mapRenderedListener)
        mapView.addOnDidFailLoadingMapListener(failLoadListener)

        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_START -> mapView.onStart()
                Lifecycle.Event.ON_RESUME -> mapView.onResume()
                Lifecycle.Event.ON_PAUSE -> mapView.onPause()
                Lifecycle.Event.ON_STOP -> mapView.onStop()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
            mapView.onStart()
        }
        if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
            mapView.onResume()
        }
        onDispose {
            mapView.removeOnCameraIsChangingListener(cameraChangingListener)
            mapView.removeOnCameraDidChangeListener(cameraDidChangeListener)
            mapView.removeOnDidFinishRenderingFrameListener(frameRenderedListener)
            mapView.removeOnDidFinishRenderingMapListener(mapRenderedListener)
            mapView.removeOnDidFailLoadingMapListener(failLoadListener)
            lifecycleOwner.lifecycle.removeObserver(observer)
            liveCaptureHolder.release()
            mapView.onPause()
            mapView.onStop()
            mapView.onDestroy()
        }
    }

    // Bind MapLibreMap once ready — expose ref immediately so photo pins render even offline!
    LaunchedEffect(mapView) {
        mapView.getMapAsync { map ->
            map.uiSettings.apply {
                isLogoEnabled = false
                isAttributionEnabled = false
                isCompassEnabled = false
                isRotateGesturesEnabled = true
                isTiltGesturesEnabled = true
                isZoomGesturesEnabled = true
                isScrollGesturesEnabled = true
                isDoubleTapGesturesEnabled = true
                isQuickZoomGesturesEnabled = true
                isFlingVelocityAnimationEnabled = true
                isScaleVelocityAnimationEnabled = true
            }
            map.setMinZoomPreference(MapGlobeMath.MIN_ZOOM)
            map.setMaxZoomPreference(MapGlobeMath.MAX_ZOOM)
            mapLibreRef = map
            syncCameraFromMap(map, force = true)
            map.setStyle(Style.Builder().fromUri(if (isDarkStyle) STYLE_OPENFREEMAP_DARK else STYLE_OPENFREEMAP_LIBERTY)) {
                mapLoadFailed = false
                syncCameraFromMap(map, force = true)
            }
            map.addOnCameraMoveStartedListener { reason ->
                if (reason == MapLibreMap.OnCameraMoveStartedListener.REASON_API_GESTURE) {
                    pressedClusterId = null
                    latestOnUserInteract?.invoke()
                }
            }
            map.addOnCameraMoveListener {
                syncCameraFromMap(map)
            }
            map.addOnCameraIdleListener {
                syncCameraFromMap(map, force = true)
            }
            map.addOnMapClickListener { latLng ->
                pressedClusterId = null
                val tapPt = map.projection.toScreenLocation(latLng)
                val tappedCluster = hitTestPinAtScreenPoint(map, tapPt.x, tapPt.y)
                if (tappedCluster != null) {
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    latestOnSelectCluster(tappedCluster)
                    true
                } else {
                    latestOnSelectCluster(null)
                    latestOnUserInteract?.invoke()
                    false
                }
            }
        }
    }

    // Apply Light/Dark OpenFreeMap vector style switch smoothly
    LaunchedEffect(isDarkStyle, mapLibreRef) {
        val map = mapLibreRef ?: return@LaunchedEffect
        val targetUri = if (isDarkStyle) STYLE_OPENFREEMAP_DARK else STYLE_OPENFREEMAP_LIBERTY
        if (map.style?.uri != targetUri) {
            liveGlobeSnapshot = null
            liveCaptureHolder.reset()
            map.setStyle(Style.Builder().fromUri(targetUri)) {
                syncCameraFromMap(map, force = true)
            }
        }
    }

    fun fitCameraTo(map: MapLibreMap, focus: List<GeoTaggedMediaItem>, animated: Boolean) {
        if (focus.isEmpty()) return
        val viewW = mapView.width
        val viewH = mapView.height
        if (viewW <= 0 || viewH <= 0) return

        val padSide = with(density) { 40.dp.roundToPx() }.coerceAtMost((viewW * 0.25f).roundToInt())
        val rawPadBottom = with(density) { 28.dp.roundToPx() } + latestCameraPaddingBottomPx
        val padBottom = rawPadBottom.coerceAtMost((viewH * 0.62f).roundToInt())
        val padTop = with(density) { 54.dp.roundToPx() }.coerceAtMost((viewH - padBottom - 80).coerceAtLeast(16))

        val minLat = focus.minOf { it.latitude }
        val maxLat = focus.maxOf { it.latitude }
        val minLon = focus.minOf { it.longitude }
        val maxLon = focus.maxOf { it.longitude }

        val update = if ((maxLat - minLat) < 0.004 && (maxLon - minLon) < 0.004) {
            CameraUpdateFactory.newLatLngZoom(LatLng((minLat + maxLat) / 2.0, (minLon + maxLon) / 2.0), 13.5)
        } else {
            val bounds = LatLngBounds.Builder()
                .include(LatLng(minLat, minLon))
                .include(LatLng(maxLat, maxLon))
                .build()
            CameraUpdateFactory.newLatLngBounds(bounds, padSide, padTop, padSide, padBottom)
        }
        if (animated) {
            isCameraAnimating = true
            map.animateCamera(
                update,
                480,
                object : MapLibreMap.CancelableCallback {
                    override fun onCancel() {
                        isCameraAnimating = false
                        syncCameraFromMap(map, force = true, unlockGlobe = true)
                    }
                    override fun onFinish() {
                        isCameraAnimating = false
                        syncCameraFromMap(map, force = true, unlockGlobe = true)
                    }
                }
            )
        } else {
            isCameraAnimating = false
            map.moveCamera(update)
            syncCameraFromMap(map, force = true, unlockGlobe = true)
        }
    }

    fun applyDirectZoom(targetZoom: Double) {
        applyDirectZoomFromTouch(targetZoom)
    }

    BoxWithConstraints(
        modifier = modifier
            .fillMaxSize()
            .background(if (isDarkStyle) Color(0xFF14161A) else Color(0xFFE6EFF4))
    ) {
        val widthPx = with(density) { maxWidth.toPx() }
        val heightPx = with(density) { maxHeight.toPx() }
        val animatedBottomPadPx by animateFloatAsState(
            targetValue = cameraPaddingBottomPx.toFloat(),
            animationSpec = spring(dampingRatio = 0.86f, stiffness = 420f),
            label = "globeBottomPad"
        )
        val usableGlobeHeightPx = (heightPx - animatedBottomPadPx).coerceAtLeast(heightPx * 0.44f)
        val globeAlpha = MapGlobeMath.globeBlend(currentZoom)
        val isGlobeMode = MapGlobeMath.isGlobeInteractive(currentZoom)
        val globeCenterX = widthPx * 0.5f
        // Smoothly align globe center with MapView center (`heightPx * 0.5`) at the flat handoff
        // and gently float up above the bottom sheet as it shrinks into the round 3D Earth!
        val floatingCenterY = usableGlobeHeightPx * 0.5f
        val globeCenterY = heightPx * 0.5f + (floatingCenterY - heightPx * 0.5f) * globeAlpha
        val globeRadiusPx = MapGlobeMath.computeGlobeRadiusPx(
            zoom = currentZoom,
            viewportWidthPx = widthPx,
            viewportHeightPx = usableGlobeHeightPx,
            density = density.density,
            centerLatDeg = globeCenterLat
        )

        // Auto-fit initial camera onto `initialFocusItems` (e.g. Netherlands or selected city!)
        // Wait until the MapView has real measured bounds so `newLatLngBounds` centers dead-on!
        LaunchedEffect(mapLibreRef, latestFocusItems, hasFittedInitial, widthPx, heightPx) {
            val map = mapLibreRef ?: return@LaunchedEffect
            if (!hasFittedInitial && latestFocusItems.isNotEmpty() && widthPx > 0f && heightPx > 0f) {
                mapView.post {
                    if (!hasFittedInitial && mapView.width > 0 && mapView.height > 0) {
                        hasFittedInitial = true
                        fitCameraTo(map, latestFocusItems, animated = false)
                    }
                }
            }
        }

        // 1. GPU-Accelerated Native MapLibre Vector Map
        AndroidView(
            factory = { mapView },
            modifier = Modifier.fillMaxSize()
        )

        // 1B. Seamless 3D Spherical Earth Globe powered by our LIVE OpenFreeMap vector map!
        Interactive3DEarthGlobeLayer(
            centerLat = globeCenterLat,
            centerLon = globeCenterLon,
            bearingDeg = globeBearing,
            zoom = currentZoom,
            isDarkStyle = isDarkStyle,
            globeAlpha = globeAlpha,
            interactive = isGlobeMode,
            centerX = globeCenterX,
            centerY = globeCenterY,
            radiusPx = globeRadiusPx,
            liveSnapshot = liveGlobeSnapshot,
            hiddenEdgeWidthDp = fullEdgeWidthDp,
            onDragGlobe = { dx, dy ->
                val (nextLat, nextLon) = MapGlobeMath.applyGlobeDrag(
                    centerLatDeg = globeCenterLat,
                    centerLonDeg = globeCenterLon,
                    bearingDeg = globeBearing,
                    dragDxPx = dx,
                    dragDyPx = dy,
                    radiusPx = globeRadiusPx
                )
                globeCenterLat = nextLat
                globeCenterLon = nextLon
                pressedClusterId = null
                latestOnUserInteract?.invoke()
                // Keep hidden MapView synced to the spun hemisphere so fresh live OpenFreeMap tiles
                // & country/city labels stream continuously onto the 3D sphere!
                mapLibreRef?.moveCamera(
                    CameraUpdateFactory.newCameraPosition(
                        CameraPosition.Builder()
                            .target(LatLng(nextLat, nextLon))
                            .zoom(currentZoom.coerceAtLeast(MapGlobeMath.MIN_ZOOM))
                            .bearing(globeBearing)
                            .build()
                    )
                )
                cameraTick++
            },
            onPinchZoomGlobe = { zoomScale ->
                val zoomDelta = ln(zoomScale.toDouble().coerceIn(0.25, 4.0)) / ln(2.0)
                latestOnUserInteract?.invoke()
                applyDirectZoom(currentZoom + zoomDelta)
            },
            onEdgeZoomDirect = { nextZoom ->
                pressedClusterId = null
                latestOnUserInteract?.invoke()
                applyDirectZoom(nextZoom)
            },
            onGlobeGestureActiveChanged = { active ->
                isGlobeGestureActive = active
                if (!active) {
                    mapLibreRef?.let { map ->
                        map.moveCamera(
                            CameraUpdateFactory.newCameraPosition(
                                CameraPosition.Builder(map.cameraPosition)
                                    .target(LatLng(globeCenterLat, globeCenterLon))
                                    .zoom(currentZoom)
                                    .bearing(globeBearing)
                                    .build()
                            )
                        )
                        liveCaptureHolder.capture(
                            mapView = mapView,
                            map = map,
                            density = density.density,
                            isDarkStyle = isDarkStyle,
                            force = true
                        )?.let { liveGlobeSnapshot = it }
                        cameraTick++
                    }
                }
            },
            onTapGlobe = { tapOffset ->
                val projectedPins = ArrayList<MapPinHitTest.ProjectedPin>(latestClusters.size)
                for (c in latestClusters) {
                    val gp = MapGlobeMath.projectLatLonToGlobe(
                        latDeg = c.latitude,
                        lonDeg = c.longitude,
                        centerLatDeg = globeCenterLat,
                        centerLonDeg = globeCenterLon,
                        bearingDeg = globeBearing,
                        centerX = globeCenterX,
                        centerY = globeCenterY,
                        radiusPx = globeRadiusPx
                    )
                    if (gp.isVisible) {
                        projectedPins.add(MapPinHitTest.ProjectedPin(c, gp.screenX, gp.screenY))
                    }
                }
                val tapped = MapPinHitTest.findTappedCluster(
                    tapX = tapOffset.x,
                    tapY = tapOffset.y,
                    pins = projectedPins,
                    pinWidthPx = pinWidthPx,
                    pinTotalHeightPx = pinTotalHeightPx,
                    selectedClusterId = latestSelectedClusterId,
                    slopPx = pinTapSlopPx
                )
                if (tapped != null) {
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    latestOnSelectCluster(tapped)
                } else {
                    latestOnSelectCluster(null)
                    latestOnUserInteract?.invoke()
                }
            }
        )

        // 2. Dynamic Screen-Space Clustered Samsung Speech-Bubble Photo Pins
        //    Projected onto flat MapLibre when zoomed in, and onto the 3D Earth surface when zoomed out!
        val map = mapLibreRef

        // Read `cameraTick` so pins re-project smoothly on EVERY camera & render frame!
        val activeTick = cameraTick
        if ((map != null || globeAlpha >= 0.95f) && activeTick >= 0) {
            val projection = map?.projection

            for (cluster in clusters) {
                val sx: Float
                val sy: Float
                val pinAlpha: Float
                val pinDepthScale: Float
                val pinZDepth: Float

                if (globeAlpha >= 0.01f) {
                    val gp = MapGlobeMath.projectLatLonToGlobe(
                        latDeg = cluster.latitude,
                        lonDeg = cluster.longitude,
                        centerLatDeg = globeCenterLat,
                        centerLonDeg = globeCenterLon,
                        bearingDeg = globeBearing,
                        centerX = globeCenterX,
                        centerY = globeCenterY,
                        radiusPx = globeRadiusPx
                    )
                    if (globeAlpha >= 0.95f || projection == null) {
                        if (!gp.isVisible) continue
                        sx = gp.screenX
                        sy = gp.screenY
                        pinAlpha = gp.limbAlpha
                        pinZDepth = gp.zDepth.coerceIn(0f, 1f)
                        pinDepthScale = 0.84f + 0.16f * pinZDepth
                    } else {
                        val flatPt = projection.toScreenLocation(LatLng(cluster.latitude, cluster.longitude))
                        if (gp.isVisible) {
                            sx = flatPt.x + (gp.screenX - flatPt.x) * globeAlpha
                            sy = flatPt.y + (gp.screenY - flatPt.y) * globeAlpha
                            pinAlpha = 1f - (1f - gp.limbAlpha) * globeAlpha
                            pinZDepth = gp.zDepth.coerceIn(0f, 1f)
                            pinDepthScale = 1f - (1f - (0.84f + 0.16f * pinZDepth)) * globeAlpha
                        } else {
                            sx = flatPt.x
                            sy = flatPt.y
                            pinAlpha = (1f - globeAlpha).coerceIn(0f, 1f)
                            pinZDepth = 0f
                            pinDepthScale = 1f
                        }
                    }
                } else {
                    val pt = projection?.toScreenLocation(LatLng(cluster.latitude, cluster.longitude)) ?: continue
                    sx = pt.x
                    sy = pt.y
                    pinAlpha = 1f
                    pinZDepth = 0.5f
                    pinDepthScale = 1f
                }

                if (pinAlpha <= 0.02f ||
                    sx < -pinWidthPx || sx > widthPx + pinWidthPx ||
                    sy < -pinTotalHeightPx || sy > heightPx + pinTotalHeightPx
                ) {
                    continue
                }
                val isSelected = cluster.id == selectedClusterId
                val isPressed = cluster.id == pressedClusterId
                key(cluster.id) {
                    SamsungPhotoPinMarker(
                        cluster = cluster,
                        isSelected = isSelected,
                        isPressed = isPressed,
                        modifier = Modifier
                            .zIndex(if (isSelected) 10f else 1f + pinZDepth * 2f)
                            .offset {
                                IntOffset(
                                    x = (sx - pinWidthPx / 2f).roundToInt(),
                                    y = (sy - pinTotalHeightPx).roundToInt()
                                )
                            }
                            .graphicsLayer {
                                alpha = pinAlpha
                                scaleX = pinDepthScale
                                scaleY = pinDepthScale
                                transformOrigin = androidx.compose.ui.graphics.TransformOrigin(0.5f, 1f)
                            }
                    )
                }
            }
        }

        // 3. Sleek Floating Map Controls (Expand/Collapse + Light/Dark + Recenter)
        Column(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(top = 12.dp, end = 12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (onToggleExpandMap != null) {
                MapControlCircle(
                    icon = if (isMapExpanded) Icons.Rounded.CloseFullscreen else Icons.Rounded.OpenInFull,
                    contentDescription = if (isMapExpanded) "Show folders" else "Expand map",
                    onClick = onToggleExpandMap
                )
            }
            MapControlCircle(
                icon = if (isDarkStyle) Icons.Rounded.LightMode else Icons.Rounded.DarkMode,
                contentDescription = if (isDarkStyle) "Light map" else "Dark map",
                onClick = { isDarkStyle = !isDarkStyle }
            )
            MapControlCircle(
                icon = Icons.Rounded.MyLocation,
                contentDescription = "Recenter",
                onClick = {
                    mapLibreRef?.let { map ->
                        isGlobeGestureActive = false
                        fitCameraTo(map, latestFocusItems, animated = true)
                    }
                }
            )
        }

        // 3B. Non-consuming system back-gesture exclusion along the ENTIRE hidden right side edge
        //     (Snapchat-style invisible full-edge swipe-to-zoom handled seamlessly in MapView & Globe!)
        HiddenRightEdgeSystemGestureExclusion(
            edgeWidth = fullEdgeWidthDp,
            modifier = Modifier.align(Alignment.CenterEnd)
        )

        // Subtle OpenFreeMap / 3D Globe attribution badge
        Text(
            text = when {
                isGlobeMode -> "3D Earth Globe · drag to spin"
                mapLoadFailed -> "Offline map · showing photo pins"
                else -> "© OpenFreeMap · OSM"
            },
            fontSize = 9.sp,
            color = if (isDarkStyle) Color.White.copy(alpha = 0.72f) else Color(0xFF303036).copy(alpha = 0.80f),
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(start = 10.dp, top = 10.dp)
                .clip(RoundedCornerShape(6.dp))
                .background(
                    if (isDarkStyle) Color.Black.copy(alpha = 0.56f)
                    else Color.White.copy(alpha = 0.80f)
                )
                .padding(horizontal = 6.dp, vertical = 2.dp)
        )
    }
}

/**
 * Pixel-faithful Samsung Gallery map photo pin:
 *  - Crisp `52.dp` rounded photo square with `2.5.dp` white frame (or Samsung Blue `#2B7CFF` when active)
 *  - Downward speech-bubble pointer triangle anchored right onto the GPS coordinate
 *  - Centered bold white item count (`810`, `166`, `7`)
 */
@Composable
private fun SamsungPhotoPinMarker(
    cluster: MapPhotoCluster,
    isSelected: Boolean,
    isPressed: Boolean,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val imageLoader = LocalGalleryImageLoader.current
    val frameColor = if (isSelected) Color(0xFF2B7CFF) else Color.White

    val scale by animateFloatAsState(
        targetValue = when {
            isPressed -> 0.91f
            isSelected -> 1.14f
            else -> 1.0f
        },
        animationSpec = spring(dampingRatio = 0.72f, stiffness = 480f),
        label = "pinScale"
    )

    val thumbReq = remember(cluster.coverItem.id, cluster.coverItem.localContentUri) {
        ImageRequest.Builder(context)
            .data(cluster.coverItem.localContentUri)
            .memoryCacheKey(DriveConstants.stableThumbMemoryKey(cluster.coverItem.id))
            .size(160)
            .build()
    }

    // Touch-transparent visual marker — taps & pinch-zooms are handled directly by MapLibre!
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = modifier.graphicsLayer {
            scaleX = scale
            scaleY = scale
        }
    ) {
        Box(
            modifier = Modifier
                .size(52.dp)
                .shadow(elevation = if (isSelected) 8.dp else 4.dp, shape = RoundedCornerShape(9.dp))
                .clip(RoundedCornerShape(9.dp))
                .background(frameColor)
                .padding(2.5.dp)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .clip(RoundedCornerShape(7.dp))
                    .background(Color(0xFF222226)),
                contentAlignment = Alignment.Center
            ) {
                AsyncImage(
                    model = thumbReq,
                    imageLoader = imageLoader,
                    contentDescription = null,
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize()
                )
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(Color.Black.copy(alpha = 0.24f))
                )
                Text(
                    text = cluster.count.toString(),
                    color = Color.White,
                    fontSize = if (cluster.count >= 100) 13.5.sp else 15.sp,
                    fontWeight = FontWeight.Bold
                )
            }
        }

        Canvas(modifier = Modifier.size(width = 12.dp, height = 7.dp)) {
            val path = Path().apply {
                moveTo(0f, 0f)
                lineTo(size.width, 0f)
                lineTo(size.width / 2f, size.height)
                close()
            }
            drawPath(path = path, color = frameColor)
        }
    }
}

@Composable
private fun MapControlCircle(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    contentDescription: String,
    onClick: () -> Unit
) {
    Box(
        modifier = Modifier
            .size(38.dp)
            .shadow(4.dp, CircleShape)
            .clip(CircleShape)
            .background(Color(0xE61B1B1F))
            .border(0.8.dp, Color.White.copy(alpha = 0.16f), CircleShape)
            .oneUiClickable(pressedScale = 0.88f, hoveredScale = 1.06f, onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        Icon(
            imageVector = icon,
            contentDescription = contentDescription,
            tint = Color.White,
            modifier = Modifier.size(19.dp)
        )
    }
}

private fun buildVectorClusters(
    items: List<GeoTaggedMediaItem>,
    zoom: Double,
    density: Double,
    cellSizePx: Double
): List<MapPhotoCluster> {
    if (items.isEmpty()) return emptyList()
    // MapLibre uses 512dp logical world at zoom 0 -> scale to screen px cleanly (including full 3D Globe at z=0!)
    val worldPx = 512.0 * density * 2.0.pow(zoom.coerceIn(0.0, 19.0))
    val buckets = LinkedHashMap<Long, MutableList<GeoTaggedMediaItem>>()

    for (g in items) {
        val wx = ((g.longitude + 180.0) / 360.0) * worldPx
        val clampedLat = g.latitude.coerceIn(-85.0511, 85.0511)
        val rad = Math.toRadians(clampedLat)
        val mercN = ln(tan(rad) + 1.0 / cos(rad))
        val wy = (1.0 - mercN / PI) / 2.0 * worldPx

        val bx = floor(wx / cellSizePx).toLong()
        val by = floor(wy / cellSizePx).toLong()
        val key = (bx shl 32) xor (by and 0xffffffffL)
        buckets.getOrPut(key) { mutableListOf() }.add(g)
    }

    return buckets.entries.map { (key, list) ->
        val avgLat = list.sumOf { it.latitude } / list.size
        val avgLon = list.sumOf { it.longitude } / list.size
        MapPhotoCluster(
            id = "pin_${key}_${list.first().item.id}",
            latitude = avgLat,
            longitude = avgLon,
            items = list
        )
    }.sortedBy { it.count }
}

/**
 * Interactive, zoomable MapLibre Native mini-map for the swipe-up Photo Details sheet.
 * Uses `textureMode(true)` so it clips cleanly inside rounded sheet cards, supports pinch/double-tap/
 * button zoom and panning without bottom-sheet scroll hijacking, projects the photo pin live onto
 * the exact GPS coordinate, and tucks map actions (Open in Maps, Copy coordinates, Light/Dark map,
 * Recenter) behind a single clean 3-dots corner menu.
 */
@SuppressLint("ClickableViewAccessibility")
@Composable
fun PhotoLocationMiniMap(
    latitude: Double,
    longitude: Double,
    thumbnailData: Any?,
    thumbnailMemoryKey: String?,
    modifier: Modifier = Modifier,
    onOpenInMaps: (() -> Unit)? = null,
    onCopyCoords: (() -> Unit)? = null
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val imageLoader = LocalGalleryImageLoader.current
    val density = LocalDensity.current
    val haptic = LocalHapticFeedback.current

    remember(context) {
        MapLibre.getInstance(context.applicationContext)
        true
    }

    val defaultDark = MaterialTheme.colorScheme.background.luminance() < 0.5f
    var isDarkStyle by remember { mutableStateOf(defaultDark) }
    var mapLibreRef by remember { mutableStateOf<MapLibreMap?>(null) }
    var mapLoadFailed by remember { mutableStateOf(false) }
    var cameraTick by remember { mutableIntStateOf(0) }
    var menuExpanded by remember { mutableStateOf(false) }
    var currentZoom by remember(latitude, longitude) { mutableDoubleStateOf(14.5) }
    var globeCenterLat by remember(latitude, longitude) { mutableDoubleStateOf(MapGlobeMath.clampLatitude(latitude)) }
    var globeCenterLon by remember(latitude, longitude) { mutableDoubleStateOf(MapGlobeMath.normalizeLongitude(longitude)) }
    var isGlobeGestureActive by remember { mutableStateOf(false) }
    var isMiniSideZoomActive by remember { mutableStateOf(false) }
    var isMiniPinchGlobeTakeover by remember { mutableStateOf(false) }
    var isMapTouchActive by remember { mutableStateOf(false) }
    var isMiniCameraAnimating by remember { mutableStateOf(false) }
    var miniLiveGlobeSnapshot by remember { mutableStateOf<LiveMapGlobeSnapshot?>(null) }
    val miniLiveCaptureHolder = remember { LiveMapCaptureHolder() }
    val miniEdgeZoomTracker = remember { HiddenRightEdgeZoomTracker() }
    val latestMiniIsDark by rememberUpdatedState(isDarkStyle)
    val latestMiniZoom by rememberUpdatedState(currentZoom)
    val miniEdgeWidthDp = 32.dp
    val miniEdgeWidthPx = with(density) { miniEdgeWidthDp.toPx() }
    val miniEdgeSlopPx = with(density) { 5.dp.toPx() }

    fun applyMiniDirectZoomFromTouch(targetZoom: Double) {
        isMiniCameraAnimating = false
        val prevZoom = currentZoom
        val clamped = targetZoom.coerceIn(MapGlobeMath.MIN_ZOOM, MapGlobeMath.MAX_ZOOM)
        if (MapGlobeMath.crossedGlobeBoundary(prevZoom, clamped)) {
            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
        }
        currentZoom = clamped
        val map = mapLibreRef ?: return
        map.moveCamera(
            CameraUpdateFactory.newLatLngZoom(LatLng(globeCenterLat, globeCenterLon), clamped)
        )
        cameraTick++
    }

    val mapView = remember {
        val options = MapLibreMapOptions.createFromAttributes(context)
            .textureMode(true)
            .attributionEnabled(false)
            .logoEnabled(false)
            .compassEnabled(false)
        var prevMiniPinchSpan = 0f
        MapView(context, options).apply {
            onCreate(null)
            // Keep pinch-zoom, pan, and Snapchat hidden full-right-edge vertical swipe-to-zoom
            // inside the mini-map so parent ModalBottomSheet / verticalScroll never steals them!
            setOnTouchListener { v, event ->
                v.parent?.requestDisallowInterceptTouchEvent(true)
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        isMapTouchActive = true
                        isMiniCameraAnimating = false
                        isMiniSideZoomActive = false
                        isMiniPinchGlobeTakeover = false
                        prevMiniPinchSpan = 0f
                        miniEdgeZoomTracker.onDown(
                            x = event.x,
                            y = event.y,
                            viewportWidthPx = v.width.toFloat(),
                            edgeWidthPx = miniEdgeWidthPx,
                            currentZoom = latestMiniZoom
                        )
                        false
                    }
                    MotionEvent.ACTION_POINTER_DOWN -> {
                        isMapTouchActive = true
                        isMiniCameraAnimating = false
                        miniEdgeZoomTracker.onMultiTouchOrCancel()
                        isMiniSideZoomActive = false
                        if (event.pointerCount >= 2) {
                            prevMiniPinchSpan = hypot(
                                event.getX(0) - event.getX(1),
                                event.getY(0) - event.getY(1)
                            )
                        }
                        false
                    }
                    MotionEvent.ACTION_MOVE -> {
                        if (event.pointerCount == 1 && !isMiniPinchGlobeTakeover) {
                            val outcome = miniEdgeZoomTracker.onMove(
                                x = event.x,
                                y = event.y,
                                viewportHeightPx = v.height.toFloat(),
                                slopPx = miniEdgeSlopPx,
                                zoomLevelsPerViewport = 15.5
                            )
                            if (outcome.consumed) {
                                if (outcome.justLocked) {
                                    isMiniSideZoomActive = true
                                    mapLibreRef?.let { m ->
                                        if (v.width > 0 && v.height > 0) {
                                            val c = m.projection.fromScreenLocation(PointF(v.width * 0.5f, v.height * 0.5f))
                                            globeCenterLat = MapGlobeMath.clampLatitude(c.latitude)
                                            globeCenterLon = MapGlobeMath.normalizeLongitude(c.longitude)
                                        }
                                    }
                                    val cancel = MotionEvent.obtain(event).apply {
                                        action = MotionEvent.ACTION_CANCEL
                                    }
                                    try {
                                        onTouchEvent(cancel)
                                    } finally {
                                        cancel.recycle()
                                    }
                                }
                                if (outcome.crossedGlobe) {
                                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                } else if (outcome.hapticStepTick) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                                outcome.nextZoom?.let { applyMiniDirectZoomFromTouch(it) }
                                return@setOnTouchListener true
                            }
                        } else if (event.pointerCount >= 2) {
                            val curSpan = hypot(
                                event.getX(0) - event.getX(1),
                                event.getY(0) - event.getY(1)
                            )
                            val activeZ = latestMiniZoom
                            if (prevMiniPinchSpan > 16f && curSpan > 16f &&
                                (isMiniPinchGlobeTakeover || (activeZ <= MapGlobeMath.GLOBE_INTERACTIVE_ZOOM && curSpan < prevMiniPinchSpan))
                            ) {
                                if (!isMiniPinchGlobeTakeover) {
                                    isMiniPinchGlobeTakeover = true
                                    val cancel = MotionEvent.obtain(event).apply {
                                        action = MotionEvent.ACTION_CANCEL
                                    }
                                    try {
                                        onTouchEvent(cancel)
                                    } finally {
                                        cancel.recycle()
                                    }
                                }
                                val scale = (curSpan / prevMiniPinchSpan).toDouble().coerceIn(0.4, 2.5)
                                prevMiniPinchSpan = curSpan
                                applyMiniDirectZoomFromTouch(activeZ + ln(scale) / ln(2.0))
                                return@setOnTouchListener true
                            }
                            prevMiniPinchSpan = curSpan
                        }
                        false
                    }
                    MotionEvent.ACTION_POINTER_UP -> {
                        prevMiniPinchSpan = 0f
                        isMiniPinchGlobeTakeover
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        isMapTouchActive = false
                        prevMiniPinchSpan = 0f
                        val wasEdge = miniEdgeZoomTracker.onUp()
                        val wasPinch = isMiniPinchGlobeTakeover
                        isMiniSideZoomActive = false
                        isMiniPinchGlobeTakeover = false
                        wasEdge || wasPinch
                    }
                    else -> false
                }
            }
        }
    }

    fun syncMiniCameraFromMap(map: MapLibreMap? = mapLibreRef, force: Boolean = false, unlockGlobe: Boolean = false) {
        val applySync: () -> Unit = {
            if (map != null && mapView.width > 0 && mapView.height > 0) {
                val proj = map.projection
                val center = proj.fromScreenLocation(PointF(mapView.width * 0.5f, mapView.height * 0.5f))
                val cLat = center.latitude.coerceIn(-85.0, 85.0)
                val cLon = center.longitude
                val pCenter = proj.toScreenLocation(LatLng(cLat, cLon))
                val dLon = if (cLon > 179.0) -0.05 else 0.05
                val pEast = proj.toScreenLocation(LatLng(cLat, cLon + dLon))
                val pxPerDeg = hypot((pEast.x - pCenter.x).toDouble(), (pEast.y - pCenter.y).toDouble()) / abs(dLon)
                val worldPx = pxPerDeg * 360.0
                val baseWorldPx = 512.0 * density.density.toDouble().coerceAtLeast(1.0)
                val liveZoom = if (worldPx > 1.0) {
                    (ln(worldPx / baseWorldPx) / ln(2.0)).coerceIn(MapGlobeMath.MIN_ZOOM, MapGlobeMath.MAX_ZOOM)
                } else {
                    map.cameraPosition.zoom.coerceIn(MapGlobeMath.MIN_ZOOM, MapGlobeMath.MAX_ZOOM)
                }
                val lockedInMiniGlobe = !unlockGlobe && (
                    isGlobeGestureActive || isMiniSideZoomActive || isMiniPinchGlobeTakeover ||
                        (!isMiniCameraAnimating && MapGlobeMath.isGlobeInteractive(currentZoom))
                    )
                if (!lockedInMiniGlobe && (unlockGlobe || force || isMapTouchActive || isMiniCameraAnimating)) {
                    currentZoom = liveZoom
                    globeCenterLat = MapGlobeMath.clampLatitude(cLat)
                    globeCenterLon = MapGlobeMath.normalizeLongitude(cLon)
                }
                if (currentZoom <= MapGlobeMath.GLOBE_ENTER_ZOOM + 1.8 || liveZoom <= MapGlobeMath.GLOBE_ENTER_ZOOM + 1.8) {
                    miniLiveCaptureHolder.capture(
                        mapView = mapView,
                        map = map,
                        density = density.density,
                        isDarkStyle = latestMiniIsDark,
                        force = force || miniLiveGlobeSnapshot == null
                    )?.let { miniLiveGlobeSnapshot = it }
                }
            }
            cameraTick++
        }
        if (Looper.myLooper() == Looper.getMainLooper()) {
            applySync()
        } else {
            mapView.post(applySync)
        }
    }

    DisposableEffect(lifecycleOwner, mapView) {
        val failListener = MapView.OnDidFailLoadingMapListener {
            mapLoadFailed = true
        }
        val cameraChangingListener = MapView.OnCameraIsChangingListener {
            syncMiniCameraFromMap()
        }
        val cameraDidChangeListener = MapView.OnCameraDidChangeListener { _ ->
            syncMiniCameraFromMap()
        }
        val frameRenderedListener = MapView.OnDidFinishRenderingFrameListener { _, _, _ ->
            val map = mapLibreRef ?: return@OnDidFinishRenderingFrameListener
            if (latestMiniZoom <= MapGlobeMath.GLOBE_ENTER_ZOOM + 1.8) {
                mapView.post {
                    miniLiveCaptureHolder.capture(
                        mapView = mapView,
                        map = map,
                        density = density.density,
                        isDarkStyle = latestMiniIsDark,
                        force = miniLiveGlobeSnapshot == null || miniLiveGlobeSnapshot?.isDarkStyle != latestMiniIsDark
                    )?.let { miniLiveGlobeSnapshot = it }
                }
            }
        }
        val mapRenderedListener = MapView.OnDidFinishRenderingMapListener { fully ->
            val map = mapLibreRef ?: return@OnDidFinishRenderingMapListener
            if (fully && latestMiniZoom <= MapGlobeMath.GLOBE_ENTER_ZOOM + 1.8) {
                mapView.post {
                    miniLiveCaptureHolder.capture(
                        mapView = mapView,
                        map = map,
                        density = density.density,
                        isDarkStyle = latestMiniIsDark,
                        force = true
                    )?.let { miniLiveGlobeSnapshot = it }
                }
            }
        }
        mapView.addOnDidFailLoadingMapListener(failListener)
        mapView.addOnCameraIsChangingListener(cameraChangingListener)
        mapView.addOnCameraDidChangeListener(cameraDidChangeListener)
        mapView.addOnDidFinishRenderingFrameListener(frameRenderedListener)
        mapView.addOnDidFinishRenderingMapListener(mapRenderedListener)

        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_START -> mapView.onStart()
                Lifecycle.Event.ON_RESUME -> mapView.onResume()
                Lifecycle.Event.ON_PAUSE -> mapView.onPause()
                Lifecycle.Event.ON_STOP -> mapView.onStop()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
            mapView.onStart()
        }
        if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
            mapView.onResume()
        }
        onDispose {
            mapView.removeOnDidFailLoadingMapListener(failListener)
            mapView.removeOnCameraIsChangingListener(cameraChangingListener)
            mapView.removeOnCameraDidChangeListener(cameraDidChangeListener)
            mapView.removeOnDidFinishRenderingFrameListener(frameRenderedListener)
            mapView.removeOnDidFinishRenderingMapListener(mapRenderedListener)
            lifecycleOwner.lifecycle.removeObserver(observer)
            miniLiveCaptureHolder.release()
            mapView.onPause()
            mapView.onStop()
            mapView.onDestroy()
        }
    }

    LaunchedEffect(mapView) {
        mapView.getMapAsync { map ->
            map.uiSettings.apply {
                isLogoEnabled = false
                isAttributionEnabled = false
                isCompassEnabled = false
                isScrollGesturesEnabled = true
                isZoomGesturesEnabled = true
                isRotateGesturesEnabled = false
                isTiltGesturesEnabled = false
                isDoubleTapGesturesEnabled = true
                isQuickZoomGesturesEnabled = true
                isFlingVelocityAnimationEnabled = true
                isScaleVelocityAnimationEnabled = true
            }
            map.setMinZoomPreference(MapGlobeMath.MIN_ZOOM)
            map.setMaxZoomPreference(MapGlobeMath.MAX_ZOOM)
            mapLibreRef = map
            map.moveCamera(CameraUpdateFactory.newLatLngZoom(LatLng(latitude, longitude), 14.5))
            syncMiniCameraFromMap(map, force = true)
            map.addOnCameraMoveListener { syncMiniCameraFromMap(map) }
            map.addOnCameraIdleListener { syncMiniCameraFromMap(map) }
            map.setStyle(Style.Builder().fromUri(if (isDarkStyle) STYLE_OPENFREEMAP_DARK else STYLE_OPENFREEMAP_LIBERTY)) {
                mapLoadFailed = false
                syncMiniCameraFromMap(map, force = true)
            }
        }
    }

    LaunchedEffect(mapLibreRef, latitude, longitude) {
        val map = mapLibreRef ?: return@LaunchedEffect
        isGlobeGestureActive = false
        isMiniCameraAnimating = false
        currentZoom = 14.5
        globeCenterLat = MapGlobeMath.clampLatitude(latitude)
        globeCenterLon = MapGlobeMath.normalizeLongitude(longitude)
        map.moveCamera(CameraUpdateFactory.newLatLngZoom(LatLng(latitude, longitude), 14.5))
        syncMiniCameraFromMap(map, force = true, unlockGlobe = true)
    }

    LaunchedEffect(isDarkStyle, mapLibreRef) {
        val map = mapLibreRef ?: return@LaunchedEffect
        val targetUri = if (isDarkStyle) STYLE_OPENFREEMAP_DARK else STYLE_OPENFREEMAP_LIBERTY
        if (map.style?.uri != targetUri) {
            miniLiveGlobeSnapshot = null
            miniLiveCaptureHolder.reset()
            map.setStyle(Style.Builder().fromUri(targetUri)) {
                mapLoadFailed = false
                syncMiniCameraFromMap(map, force = true)
            }
        }
    }

    fun applyMiniDirectZoom(targetZoom: Double) {
        applyMiniDirectZoomFromTouch(targetZoom)
    }

    val thumbRequest = remember(thumbnailData, thumbnailMemoryKey) {
        thumbnailData?.let { data ->
            ImageRequest.Builder(context)
                .data(data)
                .apply {
                    if (!thumbnailMemoryKey.isNullOrBlank()) {
                        memoryCacheKey(thumbnailMemoryKey)
                    }
                }
                .size(160)
                .build()
        }
    }

    BoxWithConstraints(
        modifier = modifier
            .background(if (isDarkStyle) Color(0xFF14171D) else Color(0xFFE4EEF3))
    ) {
        val widthPx = with(density) { maxWidth.toPx() }
        val heightPx = with(density) { maxHeight.toPx() }
        val pinWidthPx = with(density) { 44.dp.toPx() }
        val pinAnchorYPx = with(density) { 51.dp.toPx() } // 44dp photo + 7dp tip = center of 12dp GPS dot

        val globeCenterX = widthPx * 0.5f
        val globeCenterY = heightPx * 0.5f
        val globeRadiusPx = MapGlobeMath.computeGlobeRadiusPx(
            zoom = currentZoom,
            viewportWidthPx = widthPx,
            viewportHeightPx = heightPx,
            density = density.density,
            centerLatDeg = globeCenterLat
        )
        val globeAlpha = MapGlobeMath.globeBlend(currentZoom)
        val isGlobeMode = MapGlobeMath.isGlobeInteractive(currentZoom)

        AndroidView(
            factory = { mapView },
            modifier = Modifier.fillMaxSize()
        )

        // Seamless 3D Spherical Earth Globe powered by our LIVE OpenFreeMap vector map!
        Interactive3DEarthGlobeLayer(
            centerLat = globeCenterLat,
            centerLon = globeCenterLon,
            bearingDeg = 0.0,
            zoom = currentZoom,
            isDarkStyle = isDarkStyle,
            globeAlpha = globeAlpha,
            interactive = isGlobeMode,
            centerX = globeCenterX,
            centerY = globeCenterY,
            radiusPx = globeRadiusPx,
            liveSnapshot = miniLiveGlobeSnapshot,
            hiddenEdgeWidthDp = miniEdgeWidthDp,
            onDragGlobe = { dx, dy ->
                val (nextLat, nextLon) = MapGlobeMath.applyGlobeDrag(
                    centerLatDeg = globeCenterLat,
                    centerLonDeg = globeCenterLon,
                    bearingDeg = 0.0,
                    dragDxPx = dx,
                    dragDyPx = dy,
                    radiusPx = globeRadiusPx
                )
                globeCenterLat = nextLat
                globeCenterLon = nextLon
                mapLibreRef?.moveCamera(
                    CameraUpdateFactory.newLatLngZoom(LatLng(nextLat, nextLon), currentZoom.coerceAtLeast(MapGlobeMath.MIN_ZOOM))
                )
                cameraTick++
            },
            onPinchZoomGlobe = { zoomScale ->
                val zoomDelta = ln(zoomScale.toDouble().coerceIn(0.25, 4.0)) / ln(2.0)
                applyMiniDirectZoom(currentZoom + zoomDelta)
            },
            onEdgeZoomDirect = { nextZoom ->
                applyMiniDirectZoom(nextZoom)
            },
            onGlobeGestureActiveChanged = { active ->
                isGlobeGestureActive = active
                if (!active) {
                    mapLibreRef?.let { map ->
                        map.moveCamera(
                            CameraUpdateFactory.newLatLngZoom(LatLng(globeCenterLat, globeCenterLon), currentZoom)
                        )
                        miniLiveCaptureHolder.capture(
                            mapView = mapView,
                            map = map,
                            density = density.density,
                            isDarkStyle = isDarkStyle,
                            force = true
                        )?.let { miniLiveGlobeSnapshot = it }
                    }
                    cameraTick++
                }
            },
            onTapGlobe = { }
        )

        // Live screen-projected photo-thumbnail pin anchored directly onto the capture coordinate
        // (transitions seamlessly from flat MapLibre onto the spinning 3D Earth surface!)
        val map = mapLibreRef
        val activeTick = cameraTick
        var pinAlpha = 1f
        var pinScale = 1f
        val projectedPt: PointF? = if ((map != null || globeAlpha >= 0.95f) && activeTick >= 0 && widthPx > 0f && heightPx > 0f) {
            if (globeAlpha >= 0.01f) {
                val gp = MapGlobeMath.projectLatLonToGlobe(
                    latDeg = latitude,
                    lonDeg = longitude,
                    centerLatDeg = globeCenterLat,
                    centerLonDeg = globeCenterLon,
                    bearingDeg = 0.0,
                    centerX = globeCenterX,
                    centerY = globeCenterY,
                    radiusPx = globeRadiusPx
                )
                if (globeAlpha >= 0.95f || map == null || mapView.width <= 0 || mapView.height <= 0) {
                    pinAlpha = if (gp.isVisible) gp.limbAlpha else 0f
                    pinScale = 0.80f + 0.20f * gp.zDepth.coerceIn(0f, 1f)
                    PointF(gp.screenX, gp.screenY)
                } else {
                    val flatPt = map.projection.toScreenLocation(LatLng(latitude, longitude))
                    if (gp.isVisible) {
                        pinAlpha = 1f - (1f - gp.limbAlpha) * globeAlpha
                        pinScale = 1f - (1f - (0.80f + 0.20f * gp.zDepth.coerceIn(0f, 1f))) * globeAlpha
                        PointF(
                            flatPt.x + (gp.screenX - flatPt.x) * globeAlpha,
                            flatPt.y + (gp.screenY - flatPt.y) * globeAlpha
                        )
                    } else {
                        pinAlpha = (1f - globeAlpha).coerceIn(0f, 1f)
                        flatPt
                    }
                }
            } else if (map != null && mapView.width > 0 && mapView.height > 0) {
                map.projection.toScreenLocation(LatLng(latitude, longitude))
            } else {
                null
            }
        } else {
            null
        }
        val showPin = pinAlpha > 0.02f && (projectedPt == null || (
            projectedPt.x >= -pinWidthPx &&
                projectedPt.x <= widthPx + pinWidthPx &&
                projectedPt.y >= -pinAnchorYPx &&
                projectedPt.y <= heightPx + pinAnchorYPx
            ))

        if (showPin) {
            Box(
                modifier = (if (projectedPt != null) {
                    Modifier.offset {
                        IntOffset(
                            x = (projectedPt.x - pinWidthPx * 0.5f).roundToInt(),
                            y = (projectedPt.y - pinAnchorYPx).roundToInt()
                        )
                    }
                } else {
                    Modifier.align(Alignment.Center)
                }).graphicsLayer {
                    alpha = pinAlpha
                    scaleX = pinScale
                    scaleY = pinScale
                    transformOrigin = androidx.compose.ui.graphics.TransformOrigin(0.5f, 1f)
                },
                contentAlignment = Alignment.BottomCenter
            ) {
                // Soft GPS pulse dot right at the coordinate point
                Box(
                    modifier = Modifier
                        .size(12.dp)
                        .clip(CircleShape)
                        .background(Color(0xFF2B7CFF).copy(alpha = 0.28f))
                        .padding(3.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .clip(CircleShape)
                            .background(Color(0xFF2B7CFF))
                    )
                }

                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    modifier = Modifier.padding(bottom = 6.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(44.dp)
                            .shadow(elevation = 6.dp, shape = RoundedCornerShape(11.dp))
                            .clip(RoundedCornerShape(11.dp))
                            .background(Color.White)
                            .padding(2.5.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .clip(RoundedCornerShape(8.5.dp))
                                .background(Color(0xFF23252C)),
                            contentAlignment = Alignment.Center
                        ) {
                            if (thumbRequest != null) {
                                AsyncImage(
                                    model = thumbRequest,
                                    imageLoader = imageLoader,
                                    contentDescription = null,
                                    contentScale = ContentScale.Crop,
                                    modifier = Modifier.fillMaxSize()
                                )
                            } else {
                                Icon(
                                    imageVector = Icons.Rounded.MyLocation,
                                    contentDescription = null,
                                    tint = Color(0xFF2B7CFF),
                                    modifier = Modifier.size(20.dp)
                                )
                            }
                        }
                    }
                    Canvas(modifier = Modifier.size(width = 12.dp, height = 7.dp)) {
                        val path = Path().apply {
                            moveTo(0f, 0f)
                            lineTo(size.width, 0f)
                            lineTo(size.width / 2f, size.height)
                            close()
                        }
                        drawPath(path = path, color = Color.White)
                    }
                }
            }
        }

        // Top-right 3-dots menu holding Open in Maps, Copy coordinates, Light/Dark map, and Recenter
        Box(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(10.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(32.dp)
                    .shadow(4.dp, CircleShape)
                    .clip(CircleShape)
                    .background(Color(0xD91B1B1F))
                    .border(0.7.dp, Color.White.copy(alpha = 0.16f), CircleShape)
                    .oneUiClickable(pressedScale = 0.88f, hoveredScale = 1.05f) {
                        menuExpanded = true
                    },
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Rounded.MoreVert,
                    contentDescription = "Map options",
                    tint = Color.White,
                    modifier = Modifier.size(17.dp)
                )
            }

            DropdownMenu(
                expanded = menuExpanded,
                onDismissRequest = { menuExpanded = false },
                shape = RoundedCornerShape(18.dp),
                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh
            ) {
                if (onOpenInMaps != null) {
                    DropdownMenuItem(
                        leadingIcon = {
                            Icon(
                                imageVector = Icons.Rounded.Map,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(18.dp)
                            )
                        },
                        text = { Text("Open in Maps", fontWeight = FontWeight.Medium) },
                        onClick = {
                            menuExpanded = false
                            onOpenInMaps()
                        }
                    )
                }
                if (onCopyCoords != null) {
                    DropdownMenuItem(
                        leadingIcon = {
                            Icon(
                                imageVector = Icons.Rounded.ContentCopy,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(18.dp)
                            )
                        },
                        text = { Text("Copy coordinates", fontWeight = FontWeight.Medium) },
                        onClick = {
                            menuExpanded = false
                            onCopyCoords()
                        }
                    )
                }
                DropdownMenuItem(
                    leadingIcon = {
                        Icon(
                            imageVector = if (isDarkStyle) Icons.Rounded.LightMode else Icons.Rounded.DarkMode,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.size(18.dp)
                        )
                    },
                    text = {
                        Text(
                            text = if (isDarkStyle) "Light map" else "Dark map",
                            fontWeight = FontWeight.Medium
                        )
                    },
                    onClick = {
                        menuExpanded = false
                        isDarkStyle = !isDarkStyle
                    }
                )
                DropdownMenuItem(
                    leadingIcon = {
                        Icon(
                            imageVector = Icons.Rounded.MyLocation,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.size(18.dp)
                        )
                    },
                    text = { Text("Recenter", fontWeight = FontWeight.Medium) },
                    onClick = {
                        menuExpanded = false
                        isGlobeGestureActive = false
                        val map = mapLibreRef
                        if (map != null) {
                            isMiniCameraAnimating = true
                            map.animateCamera(
                                CameraUpdateFactory.newLatLngZoom(LatLng(latitude, longitude), 14.5),
                                360,
                                object : MapLibreMap.CancelableCallback {
                                    override fun onCancel() {
                                        isMiniCameraAnimating = false
                                        syncMiniCameraFromMap(map, force = true, unlockGlobe = true)
                                    }
                                    override fun onFinish() {
                                        isMiniCameraAnimating = false
                                        syncMiniCameraFromMap(map, force = true, unlockGlobe = true)
                                    }
                                }
                            )
                        }
                    }
                )
            }
        }

        // Non-consuming system back-gesture exclusion along the ENTIRE hidden right side edge of the mini-map
        HiddenRightEdgeSystemGestureExclusion(
            edgeWidth = miniEdgeWidthDp,
            modifier = Modifier.align(Alignment.CenterEnd)
        )

        // Subtle OpenFreeMap / 3D Globe / offline attribution pill
        Text(
            text = when {
                isGlobeMode -> "3D Earth Globe"
                mapLoadFailed -> "Offline preview"
                else -> "© OpenFreeMap"
            },
            fontSize = 9.sp,
            color = if (isDarkStyle) Color.White.copy(alpha = 0.72f) else Color(0xFF303036).copy(alpha = 0.82f),
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(start = 10.dp, top = 10.dp)
                .clip(RoundedCornerShape(6.dp))
                .background(
                    if (isDarkStyle) Color.Black.copy(alpha = 0.56f)
                    else Color.White.copy(alpha = 0.82f)
                )
                .padding(horizontal = 6.dp, vertical = 2.dp)
        )
    }
}
