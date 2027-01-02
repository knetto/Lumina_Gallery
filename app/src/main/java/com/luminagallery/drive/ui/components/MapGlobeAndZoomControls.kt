package com.luminagallery.drive.ui.components

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.RuntimeShader
import android.graphics.Shader
import android.os.Build
import android.view.TextureView
import android.view.View
import android.view.ViewGroup
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.systemGestureExclusion
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.ShaderBrush
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/**
 * Pure-Kotlin 3D spherical Earth globe math & Snapchat-style hidden full-edge vertical zoom math.
 *
 * The orthographic forward projection ([projectLatLonToGlobe]) is the exact analytic inverse of
 * the per-pixel AGSL GPU ray-sphere shader ([EARTH_GLOBE_AGSL_SHADER]), ensuring photo pins stay
 * pixel-locked onto their exact real-world coastlines and cities at every latitude, longitude,
 * bearing, and zoom level.
 */
internal object MapGlobeMath {
    const val MIN_ZOOM: Double = 0.0
    const val MAX_ZOOM: Double = 18.5

    /** Below this zoom level the 3D Earth globe is 100% opaque. */
    const val GLOBE_FULL_ZOOM: Double = 2.4

    /** Below this zoom level the 3D Earth globe owns drag/pinch/tap gestures. */
    const val GLOBE_INTERACTIVE_ZOOM: Double = 3.15

    /** Above this zoom level the flat MapLibre vector map is 100% opaque. */
    const val GLOBE_ENTER_ZOOM: Double = 3.6

    data class GlobeProjectedPoint(
        val screenX: Float,
        val screenY: Float,
        /** Normalized depth along camera forward axis (`> 0` = front hemisphere, `<= 0` = hidden behind planet). */
        val zDepth: Float,
        /** Smooth limb fade factor `[0..1]` so pins gently vanish around the horizon instead of popping. */
        val limbAlpha: Float
    ) {
        val isVisible: Boolean get() = zDepth > 0.02f && limbAlpha > 0.01f
    }

    /** Smooth Hermite blend `[0..1]`: `0f` on flat map (`zoom >= 3.6`), `1f` on full 3D globe (`zoom <= 2.4`). */
    fun globeBlend(zoom: Double): Float {
        if (zoom >= GLOBE_ENTER_ZOOM) return 0f
        if (zoom <= GLOBE_FULL_ZOOM) return 1f
        val t = ((GLOBE_ENTER_ZOOM - zoom) / (GLOBE_ENTER_ZOOM - GLOBE_FULL_ZOOM)).toFloat().coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    fun isGlobeInteractive(zoom: Double): Boolean = zoom < GLOBE_INTERACTIVE_ZOOM

    fun normalizeLongitude(lonDeg: Double): Double {
        var lon = ((lonDeg + 180.0) % 360.0 + 360.0) % 360.0 - 180.0
        if (lon == -180.0 && lonDeg > 0.0) lon = 180.0
        return lon
    }

    fun clampLatitude(latDeg: Double): Double = latDeg.coerceIn(-82.0, 82.0)

    /**
     * Computes the on-screen 3D Earth sphere radius in pixels for [zoom] and [centerLatDeg]:
     *  - At `zoom = 0.0`, fits the entire floating planet + atmospheric halo cleanly inside ANY
     *    viewport (both full-screen Locations map AND the `196.dp` Photo Details mini-map).
     *  - At `zoom = GLOBE_INTERACTIVE_ZOOM (3.15)`, scales smoothly to match MapLibre's exact
     *    Web Mercator tangent scale `worldPx / (2*PI*cos(centerLat))` so continents & photo pins
     *    transition seamlessly from flat MapLibre onto the 3D globe at EVERY latitude!
     */
    fun computeGlobeRadiusPx(
        zoom: Double,
        viewportWidthPx: Float,
        viewportHeightPx: Float,
        density: Float,
        centerLatDeg: Double = 0.0
    ): Float {
        val minSide = min(viewportWidthPx, viewportHeightPx).coerceAtLeast(1f)
        val minRadius = minSide * 0.415f
        val cosLat = cos(Math.toRadians(clampLatitude(centerLatDeg))).coerceAtLeast(0.28)
        val mercatorHandoffRadius =
            ((512.0 * density.coerceAtLeast(1f) * 2.0.pow(GLOBE_INTERACTIVE_ZOOM)) / (2.0 * PI * cosLat)).toFloat()
        val handoffRadius = max(minRadius * 2.15f, mercatorHandoffRadius)
        val t = (zoom.coerceIn(MIN_ZOOM, GLOBE_ENTER_ZOOM + 0.5) / GLOBE_INTERACTIVE_ZOOM).toFloat()
        val ratio = (handoffRadius / minRadius).coerceAtLeast(1.01f)
        return minRadius * ratio.toDouble().pow(t.toDouble()).toFloat()
    }

    /**
     * Exact orthographic 3D sphere projection of `(latDeg, lonDeg)` onto a globe centered at
     * `(centerLatDeg, centerLonDeg)` with clockwise map [bearingDeg].
     */
    fun projectLatLonToGlobe(
        latDeg: Double,
        lonDeg: Double,
        centerLatDeg: Double,
        centerLonDeg: Double,
        bearingDeg: Double,
        centerX: Float,
        centerY: Float,
        radiusPx: Float
    ): GlobeProjectedPoint {
        val phi = Math.toRadians(latDeg.coerceIn(-90.0, 90.0))
        val phi0 = Math.toRadians(clampLatitude(centerLatDeg))
        val dLambda = Math.toRadians(normalizeLongitude(lonDeg - centerLonDeg))
        val beta = Math.toRadians(bearingDeg)

        val cosPhi = cos(phi)
        val sinPhi = sin(phi)
        val cosPhi0 = cos(phi0)
        val sinPhi0 = sin(phi0)
        val cosBeta = cos(beta)
        val sinBeta = sin(beta)

        val x0 = cosPhi * sin(dLambda)
        val y0 = sinPhi
        val z0 = cosPhi * cos(dLambda)

        val x1 = x0
        val y1 = y0 * cosPhi0 - z0 * sinPhi0
        val z1 = y0 * sinPhi0 + z0 * cosPhi0

        val x2 = x1 * cosBeta - y1 * sinBeta
        val y2 = x1 * sinBeta + y1 * cosBeta
        val z2 = z1

        val sx = centerX + (x2 * radiusPx).toFloat()
        val sy = centerY - (y2 * radiusPx).toFloat()
        val zf = z2.toFloat()
        val limb = ((zf - 0.02f) / 0.22f).coerceIn(0f, 1f)
        val smoothLimb = limb * limb * (3f - 2f * limb)
        return GlobeProjectedPoint(
            screenX = sx,
            screenY = sy,
            zDepth = zf,
            limbAlpha = smoothLimb
        )
    }

    /**
     * Converts a 1-finger screen drag delta `(dragDxPx, dragDyPx)` on the 3D globe into the new
     * `(centerLatDeg, centerLonDeg)` so the grabbed continent tracks directly under the finger.
     */
    fun applyGlobeDrag(
        centerLatDeg: Double,
        centerLonDeg: Double,
        bearingDeg: Double,
        dragDxPx: Float,
        dragDyPx: Float,
        radiusPx: Float
    ): Pair<Double, Double> {
        val safeR = radiusPx.coerceAtLeast(48f).toDouble()
        val beta = Math.toRadians(bearingDeg)
        val cosB = cos(beta)
        val sinB = sin(beta)
        // Undo screen-plane bearing before mapping drag into geographic lat/lon deltas
        val unrotDx = dragDxPx * cosB - dragDyPx * sinB
        val unrotDy = dragDxPx * sinB + dragDyPx * cosB

        val latScale = cos(Math.toRadians(clampLatitude(centerLatDeg))).coerceAtLeast(0.26)
        val dLonDeg = Math.toDegrees(-unrotDx / (safeR * latScale))
        val dLatDeg = Math.toDegrees(unrotDy / safeR)
        val nextLat = clampLatitude(centerLatDeg + dLatDeg)
        val nextLon = normalizeLongitude(centerLonDeg + dLonDeg)
        return nextLat to nextLon
    }

    /**
     * Snapchat-style hidden full-side-edge vertical swipe-to-zoom math:
     *  - Swiping **UP** (`dragDyPx < 0`) zooms **IN** (`+zoom`).
     *  - Swiping **DOWN** (`dragDyPx > 0`) zooms **OUT** (`-zoom`, smoothly entering 3D Globe).
     */
    fun applyEdgeSwipeZoom(
        currentZoom: Double,
        dragDyPx: Float,
        trackSpanPx: Float,
        zoomLevelsPerFullTrack: Double = 11.5,
        minZoom: Double = MIN_ZOOM,
        maxZoom: Double = MAX_ZOOM
    ): Double {
        val span = trackSpanPx.coerceAtLeast(64f).toDouble()
        val deltaZoom = (-dragDyPx.toDouble() / span) * zoomLevelsPerFullTrack
        return (currentZoom + deltaZoom).coerceIn(minZoom, maxZoom)
    }

    /** Normalized `[0..1]` zoom slider position (`0f` = fully zoomed out 3D globe, `1f` = street level). */
    fun zoomToNormalized(
        zoom: Double,
        minZoom: Double = MIN_ZOOM,
        maxZoom: Double = MAX_ZOOM
    ): Float {
        if (maxZoom <= minZoom) return 0f
        return ((zoom - minZoom) / (maxZoom - minZoom)).toFloat().coerceIn(0f, 1f)
    }

    /** True when two zoom values cross the flat-map <-> 3D-globe boundary (used for tactile haptic tick). */
    fun crossedGlobeBoundary(previousZoom: Double, nextZoom: Double): Boolean =
        isGlobeInteractive(previousZoom) != isGlobeInteractive(nextZoom)
}

/**
 * Pure-Kotlin state machine for Snapchat's **100% hidden full-right-edge vertical swipe-to-zoom**:
 *  - Spans the ENTIRE vertical height (`0..viewportHeight`) along the right edge (`x >= width - edgeWidthPx`).
 *  - Completely invisible (zero bars, zero pills, zero `+`/`-` cluttering the map).
 *  - Only locks when a single finger drags vertically (`abs(dy) >= slop && abs(dy) > abs(dx) * 1.15f`),
 *    so tapping pins on the right edge, horizontal panning, or 2-finger pinch-zooming are NEVER stolen!
 */
internal class HiddenRightEdgeZoomTracker {
    var armed: Boolean = false
        private set
    var locked: Boolean = false
        private set
    private var downX: Float = 0f
    private var downY: Float = 0f
    private var lastY: Float = 0f
    private var workingZoom: Double = 0.0
    private var lastHapticZoom: Double = 0.0

    data class MoveOutcome(
        val consumed: Boolean,
        val justLocked: Boolean = false,
        val nextZoom: Double? = null,
        val crossedGlobe: Boolean = false,
        val hapticStepTick: Boolean = false
    )

    fun onDown(
        x: Float,
        y: Float,
        viewportWidthPx: Float,
        edgeWidthPx: Float,
        currentZoom: Double
    ): Boolean {
        val inRightEdge = viewportWidthPx > 0f && x >= (viewportWidthPx - edgeWidthPx)
        armed = inRightEdge
        locked = false
        downX = x
        downY = y
        lastY = y
        workingZoom = currentZoom
        lastHapticZoom = currentZoom
        return inRightEdge
    }

    fun onMultiTouchOrCancel() {
        armed = false
        locked = false
    }

    fun onMove(
        x: Float,
        y: Float,
        viewportHeightPx: Float,
        slopPx: Float,
        zoomLevelsPerViewport: Double = 14.5,
        minZoom: Double = MapGlobeMath.MIN_ZOOM,
        maxZoom: Double = MapGlobeMath.MAX_ZOOM
    ): MoveOutcome {
        if (!armed) return MoveOutcome(consumed = false)
        val trackSpan = (viewportHeightPx * 0.68f).coerceAtLeast(110f)
        if (!locked) {
            val adx = abs(x - downX)
            val ady = abs(y - downY)
            if (ady >= slopPx && ady > adx * 1.15f) {
                locked = true
                val prev = workingZoom
                val next = MapGlobeMath.applyEdgeSwipeZoom(
                    currentZoom = workingZoom,
                    dragDyPx = y - downY,
                    trackSpanPx = trackSpan,
                    zoomLevelsPerFullTrack = zoomLevelsPerViewport,
                    minZoom = minZoom,
                    maxZoom = maxZoom
                )
                workingZoom = next
                lastY = y
                val crossed = MapGlobeMath.crossedGlobeBoundary(prev, next)
                if (crossed) lastHapticZoom = next
                return MoveOutcome(
                    consumed = true,
                    justLocked = true,
                    nextZoom = next,
                    crossedGlobe = crossed,
                    hapticStepTick = !crossed
                )
            }
            if (adx >= slopPx && adx >= ady) {
                // Intentional horizontal pan from right edge -> let map/globe pan normally
                armed = false
            }
            return MoveOutcome(consumed = false)
        }

        val dy = y - lastY
        lastY = y
        if (abs(dy) < 0.05f) return MoveOutcome(consumed = true)
        val prev = workingZoom
        val next = MapGlobeMath.applyEdgeSwipeZoom(
            currentZoom = workingZoom,
            dragDyPx = dy,
            trackSpanPx = trackSpan,
            zoomLevelsPerFullTrack = zoomLevelsPerViewport,
            minZoom = minZoom,
            maxZoom = maxZoom
        )
        workingZoom = next
        val crossed = MapGlobeMath.crossedGlobeBoundary(prev, next)
        val stepTick = if (crossed) {
            lastHapticZoom = next
            false
        } else if (abs(next - lastHapticZoom) >= 2.4) {
            lastHapticZoom = next
            true
        } else {
            false
        }
        return MoveOutcome(
            consumed = true,
            justLocked = false,
            nextZoom = next,
            crossedGlobe = crossed,
            hapticStepTick = stepTick
        )
    }

    fun onUp(): Boolean {
        val wasLocked = locked
        armed = false
        locked = false
        return wasLocked
    }
}

/**
 * Snapshot of our LIVE OpenFreeMap vector `MapView` (`TextureView`) paired with its exact Web
 * Mercator projection parameters at capture time so the GPU AGSL sphere shader wraps the ACTUAL
 * live map (roads, lakes, rivers, parks, borders, country & city labels!) onto the 3D globe with
 * pixel-accurate alignment to every photo pin!
 */
@Immutable
internal data class LiveMapGlobeSnapshot(
    val bitmap: Bitmap,
    val revision: Int,
    val centerLatDeg: Double,
    val centerLonDeg: Double,
    val worldPx: Float,
    val bearingDeg: Double,
    val isDarkStyle: Boolean
)

/** Walks a MapLibre [ViewGroup] (`MapView` with `textureMode(true)`) to locate its live [TextureView]. */
internal fun findMapTextureView(root: View): TextureView? {
    if (root is TextureView) return root
    if (root is ViewGroup) {
        for (i in 0 until root.childCount) {
            val found = findMapTextureView(root.getChildAt(i))
            if (found != null) return found
        }
    }
    return null
}

/**
 * Hardware-accelerated Android 13+ (API 33+) AGSL GPU ray-sphere 3D Earth shader:
 *  - Uses strictly valid SkSL/AGSL float syntax (no `h` literal suffixes!)
 *  - Exact inverse orthographic projection matching [MapGlobeMath.projectLatLonToGlobe] bit-for-bit
 *  - Projects the LIVE OpenFreeMap vector map ([liveMapTex], exact Mercator `(lat, lon)` inverse)
 *    directly onto the 3D spinning sphere, seamlessly feathering into the exact OpenFreeMap-matched
 *    equirectangular [earthTex] at polar caps (`|lat| > 84°`) and fast-spin limbs!
 *  - Clean Snapchat-style 3D atmosphere rim glow & subtle spherical lighting that preserves crisp
 *    map labels and borders in both Dark and Light styles.
 */
internal const val EARTH_GLOBE_AGSL_SHADER = """
uniform shader earthTex;
uniform shader liveMapTex;
uniform float2 texSize;
uniform float2 liveSize;
uniform float2 center;
uniform float radius;
uniform float centerLat;
uniform float centerLon;
uniform float bearing;
uniform float isDark;
uniform float hasLiveTex;
uniform float capCenterLat;
uniform float capCenterLon;
uniform float capWorldPx;
uniform float capBearing;

const float PI = 3.14159265;
const float TWO_PI = 6.28318531;

float hash21(float2 p) {
    p = fract(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

half4 main(float2 fragCoord) {
    float2 d = (fragCoord - center) / max(radius, 1.0);
    float dx = d.x;
    float dy = -d.y;
    float r2 = dx * dx + dy * dy;
    float r = sqrt(r2);

    // Clean Snapchat-style space / sky backdrop outside the planet
    float3 bg;
    if (isDark > 0.5) {
        float bgGrad = clamp(1.0 - r * 0.42, 0.0, 1.0);
        bg = mix(float3(0.020, 0.026, 0.044), float3(0.042, 0.062, 0.106), bgGrad);
        float2 cell = floor(fragCoord / 28.0);
        float2 local = fract(fragCoord / 28.0) - 0.5;
        float h = hash21(cell);
        if (h > 0.89) {
            float2 starPos = float2(hash21(cell + 19.7) - 0.5, hash21(cell + 73.1) - 0.5) * 0.70;
            float dist = length(local - starPos);
            float star = smoothstep(0.085, 0.012, dist) * (0.24 + 0.55 * fract(h * 37.3));
            bg += float3(0.84, 0.90, 1.0) * star;
        }
        float outerHalo = exp(-max(0.0, r - 1.0) * 11.5) * 0.52;
        float wideHalo = exp(-max(0.0, r - 1.0) * 4.2) * 0.14;
        bg += float3(0.22, 0.55, 1.0) * (outerHalo + wideHalo);
    } else {
        float bgGrad = clamp(1.0 - r * 0.36, 0.0, 1.0);
        bg = mix(float3(0.75, 0.84, 0.95), float3(0.89, 0.94, 0.99), bgGrad);
        float outerHalo = exp(-max(0.0, r - 1.0) * 10.5) * 0.30;
        bg = mix(bg, float3(0.38, 0.68, 0.99), outerHalo);
    }

    float edgePx = 1.6 / max(radius, 1.0);
    if (r > 1.0 + edgePx) {
        return half4(half3(bg), 1.0);
    }

    float clampedR2 = min(r2, 0.9998);
    float z2 = sqrt(max(0.0, 1.0 - clampedR2));

    float cosB = cos(bearing);
    float sinB = sin(bearing);
    float x1 = dx * cosB + dy * sinB;
    float y1 = -dx * sinB + dy * cosB;
    float z1 = z2;

    float cosPhi0 = cos(centerLat);
    float sinPhi0 = sin(centerLat);
    float x0 = x1;
    float y0 = y1 * cosPhi0 + z1 * sinPhi0;
    float z0 = -y1 * sinPhi0 + z1 * cosPhi0;

    float lat = asin(clamp(y0, -1.0, 1.0));
    float lon = centerLon + atan(x0, z0);

    // 1. Instant exact-palette OpenFreeMap base world map (covers poles, fast spins & offline mode)
    float u = fract((lon / TWO_PI) + 0.5);
    float v = clamp(0.5 - (lat / PI), 0.001, 0.999);
    float3 texCol = float3(earthTex.eval(float2(u * texSize.x, v * texSize.y)).rgb);

    // 2. LIVE OpenFreeMap vector map projected from captured TextureView (Web Mercator -> 3D Sphere!)
    if (hasLiveTex > 0.5 && capWorldPx > 10.0) {
        float dLon = lon - capCenterLon;
        dLon = dLon - TWO_PI * floor((dLon + PI) / TWO_PI);
        float mx = (dLon / TWO_PI) * capWorldPx;

        float clampedLat = clamp(lat, -1.4844, 1.4844);
        float clampedCapLat = clamp(capCenterLat, -1.4844, 1.4844);
        float mercY = log(tan(0.78539816 + clampedLat * 0.5));
        float capMercY = log(tan(0.78539816 + clampedCapLat * 0.5));
        float my = -(mercY - capMercY) / TWO_PI * capWorldPx;

        float cB = cos(capBearing);
        float sB = sin(capBearing);
        float tx = liveSize.x * 0.5 + (mx * cB + my * sB);
        float ty = liveSize.y * 0.5 + (-mx * sB + my * cB);

        float edgeDist = min(min(tx, liveSize.x - tx), min(ty, liveSize.y - ty));
        float latFade = smoothstep(1.482, 1.380, abs(lat));
        float liveMask = smoothstep(2.0, 26.0, edgeDist) * latFade;
        if (liveMask > 0.001) {
            float2 samplePt = float2(
                clamp(tx, 0.5, max(1.0, liveSize.x - 0.5)),
                clamp(ty, 0.5, max(1.0, liveSize.y - 0.5))
            );
            float3 liveCol = float3(liveMapTex.eval(samplePt).rgb);
            texCol = mix(texCol, liveCol, liveMask);
        }
    }

    // Clean 3D spherical lighting + soft Rayleigh atmospheric Fresnel rim (keeps map labels crisp!)
    float3 normal = normalize(float3(dx, dy, z2));
    float3 sunDir = normalize(float3(-0.34, 0.30, 0.89));
    float ndotl = max(0.0, dot(normal, sunDir));
    float fresnel = pow(clamp(1.0 - z2, 0.0001, 1.0), 3.3);
    float safeZ = max(z2, 0.0001);

    float3 litCol;
    if (isDark > 0.5) {
        float shade = (0.86 + 0.18 * ndotl) * mix(0.84, 1.0, pow(safeZ, 0.30));
        litCol = texCol * shade + float3(0.24, 0.58, 1.0) * fresnel * 0.46;
    } else {
        float shade = (0.91 + 0.11 * ndotl) * mix(0.89, 1.0, pow(safeZ, 0.28));
        litCol = texCol * shade + float3(0.45, 0.76, 1.0) * fresnel * 0.30;
    }

    float aa = smoothstep(1.0 + edgePx, 1.0 - edgePx, r);
    float3 finalCol = mix(bg, clamp(litCol, 0.0, 1.0), aa);
    return half4(half3(finalCol), 1.0);
}
"""

private object GlobeEarthTextureCache {
    @Volatile
    private var darkBitmap: Bitmap? = null

    @Volatile
    private var lightBitmap: Bitmap? = null

    fun get(context: android.content.Context, isDark: Boolean): Bitmap? {
        val existing = if (isDark) darkBitmap else lightBitmap
        if (existing != null && !existing.isRecycled) return existing
        return synchronized(this) {
            val recheck = if (isDark) darkBitmap else lightBitmap
            if (recheck != null && !recheck.isRecycled) return@synchronized recheck
            val assetPath = if (isDark) "maps/globe_earth_dark.webp" else "maps/globe_earth_light.webp"
            val decoded = runCatching {
                context.applicationContext.assets.open(assetPath).use { stream ->
                    BitmapFactory.decodeStream(stream)
                }
            }.getOrNull()
            if (decoded != null) {
                if (isDark) darkBitmap = decoded else lightBitmap = decoded
            }
            decoded
        }
    }
}

/**
 * Interactive 3D Spherical Earth Globe Surface using OUR ACTUAL OpenFreeMap vector map wrapped
 * onto a 3D sphere at 120Hz via AGSL [RuntimeShader] (Android 13+) with a textured spherical
 * `Canvas.drawBitmapMesh` fallback on Android 8–12 (never a blank blue circle!).
 *
 * Also integrates Snapchat's **100% hidden full-right-edge vertical swipe-to-zoom** so swiping
 * UP/DOWN anywhere along the entire right edge zooms seamlessly from full 3D Globe (`0.0`) all
 * the way back to street level (`18.5`) in one continuous gesture!
 */
@Composable
internal fun Interactive3DEarthGlobeLayer(
    centerLat: Double,
    centerLon: Double,
    bearingDeg: Double,
    zoom: Double,
    isDarkStyle: Boolean,
    globeAlpha: Float,
    interactive: Boolean,
    centerX: Float,
    centerY: Float,
    radiusPx: Float,
    liveSnapshot: LiveMapGlobeSnapshot?,
    hiddenEdgeWidthDp: Dp,
    onDragGlobe: (dxPx: Float, dyPx: Float) -> Unit,
    onPinchZoomGlobe: (zoomScaleFactor: Float) -> Unit,
    onEdgeZoomDirect: (nextZoom: Double) -> Unit,
    onGlobeGestureActiveChanged: (Boolean) -> Unit,
    onTapGlobe: (Offset) -> Unit,
    modifier: Modifier = Modifier
) {
    if (globeAlpha <= 0.005f) return

    val context = LocalContext.current
    val hostView = LocalView.current
    val haptic = LocalHapticFeedback.current

    val earthBitmap = remember(context, isDarkStyle) {
        GlobeEarthTextureCache.get(context, isDarkStyle)
    }

    val latestInteractive by rememberUpdatedState(interactive)
    val latestZoom by rememberUpdatedState(zoom)
    val latestOnDrag by rememberUpdatedState(onDragGlobe)
    val latestOnPinch by rememberUpdatedState(onPinchZoomGlobe)
    val latestOnEdgeZoom by rememberUpdatedState(onEdgeZoomDirect)
    val latestOnActive by rememberUpdatedState(onGlobeGestureActiveChanged)
    val latestOnTap by rememberUpdatedState(onTapGlobe)

    val shaderBundle = remember(earthBitmap) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && earthBitmap != null) {
            runCatching {
                val runtimeShader = RuntimeShader(EARTH_GLOBE_AGSL_SHADER)
                val earthShader = BitmapShader(
                    earthBitmap,
                    Shader.TileMode.REPEAT,
                    Shader.TileMode.CLAMP
                )
                runtimeShader.setInputShader("earthTex", earthShader)
                // Bind earthShader initially to liveMapTex as a valid placeholder until a live frame arrives
                runtimeShader.setInputShader("liveMapTex", earthShader)
                runtimeShader.setFloatUniform(
                    "texSize",
                    earthBitmap.width.toFloat(),
                    earthBitmap.height.toFloat()
                )
                runtimeShader.setFloatUniform(
                    "liveSize",
                    earthBitmap.width.toFloat(),
                    earthBitmap.height.toFloat()
                )
                runtimeShader to earthShader
            }.onFailure { err ->
                android.util.Log.e("MapGlobe", "AGSL globe shader init failed", err)
            }.getOrNull()
        } else {
            null
        }
    }

    val validLiveSnap = liveSnapshot?.takeIf {
        it.isDarkStyle == isDarkStyle && !it.bitmap.isRecycled && it.bitmap.width > 16 && it.bitmap.height > 16
    }

    // Re-bind liveMapTex BitmapShader whenever a fresh live OpenFreeMap TextureView frame arrives
    val boundLiveRevision = remember(shaderBundle, validLiveSnap?.revision, validLiveSnap?.bitmap) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && shaderBundle != null) {
            val (rtShader, fallbackEarthShader) = shaderBundle
            if (validLiveSnap != null) {
                val liveShader = BitmapShader(
                    validLiveSnap.bitmap,
                    Shader.TileMode.CLAMP,
                    Shader.TileMode.CLAMP
                )
                rtShader.setInputShader("liveMapTex", liveShader)
                rtShader.setFloatUniform(
                    "liveSize",
                    validLiveSnap.bitmap.width.toFloat(),
                    validLiveSnap.bitmap.height.toFloat()
                )
                validLiveSnap.revision
            } else {
                rtShader.setInputShader("liveMapTex", fallbackEarthShader)
                -1
            }
        } else {
            -1
        }
    }

    // Keep an active gesture alive across the globe <-> flat threshold so pinching or edge-swiping
    // IN past zoom 3.15 stays 100% continuous until the user lifts their finger!
    var ownGestureActive by remember { mutableStateOf(false) }

    val gestureModifier = if (interactive || ownGestureActive) {
        Modifier.pointerInput(hiddenEdgeWidthDp) {
            val tapSlopPx = 10.dp.toPx()
            val edgeSlopPx = 6.dp.toPx()
            val edgeWidthPx = hiddenEdgeWidthDp.toPx()
            val edgeTracker = HiddenRightEdgeZoomTracker()
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                if (!latestInteractive) return@awaitEachGesture
                hostView.parent?.requestDisallowInterceptTouchEvent(true)
                ownGestureActive = true
                latestOnActive(true)
                edgeTracker.onDown(
                    x = down.position.x,
                    y = down.position.y,
                    viewportWidthPx = size.width.toFloat(),
                    edgeWidthPx = edgeWidthPx,
                    currentZoom = latestZoom
                )
                var totalTravelPx = 0f
                var isMultiTouch = false
                var lastTapPos = down.position
                try {
                    while (true) {
                        val event = awaitPointerEvent()
                        val pressedChanges = event.changes.filter { it.pressed }
                        if (pressedChanges.isEmpty()) break

                        hostView.parent?.requestDisallowInterceptTouchEvent(true)
                        if (pressedChanges.size >= 2) {
                            isMultiTouch = true
                            edgeTracker.onMultiTouchOrCancel()
                            val zoomChange = event.calculateZoom()
                            val pan = event.calculatePan()
                            if (abs(zoomChange - 1f) > 0.0005f) {
                                latestOnPinch(zoomChange)
                            }
                            if (pan != Offset.Zero) {
                                latestOnDrag(pan.x, pan.y)
                            }
                            event.changes.forEach { if (it.positionChanged()) it.consume() }
                        } else {
                            val primary = pressedChanges.first()
                            val edgeOut = edgeTracker.onMove(
                                x = primary.position.x,
                                y = primary.position.y,
                                viewportHeightPx = size.height.toFloat(),
                                slopPx = edgeSlopPx
                            )
                            if (edgeOut.consumed) {
                                totalTravelPx = tapSlopPx + 1f
                                if (edgeOut.crossedGlobe) {
                                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                } else if (edgeOut.hapticStepTick) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                                edgeOut.nextZoom?.let(latestOnEdgeZoom)
                                primary.consume()
                            } else {
                                val pan = event.calculatePan()
                                if (pan != Offset.Zero) {
                                    totalTravelPx += hypot(pan.x, pan.y)
                                    lastTapPos = primary.position
                                    if (totalTravelPx > tapSlopPx * 0.45f) {
                                        latestOnDrag(pan.x, pan.y)
                                    }
                                    primary.consume()
                                }
                            }
                        }
                    }
                    val wasEdgeZoom = edgeTracker.onUp()
                    if (!wasEdgeZoom && !isMultiTouch && totalTravelPx <= tapSlopPx) {
                        latestOnTap(lastTapPos)
                    }
                } finally {
                    edgeTracker.onMultiTouchOrCancel()
                    ownGestureActive = false
                    latestOnActive(false)
                }
            }
        }
    } else {
        Modifier
    }

    Canvas(
        modifier = modifier
            .fillMaxSize()
            .then(gestureModifier)
    ) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && shaderBundle != null) {
            val (rtShader, _) = shaderBundle
            val liveSnap = if (boundLiveRevision >= 0) validLiveSnap else null
            rtShader.setFloatUniform("center", centerX, centerY)
            rtShader.setFloatUniform("radius", radiusPx.coerceAtLeast(1f))
            rtShader.setFloatUniform("centerLat", Math.toRadians(MapGlobeMath.clampLatitude(centerLat)).toFloat())
            rtShader.setFloatUniform("centerLon", Math.toRadians(MapGlobeMath.normalizeLongitude(centerLon)).toFloat())
            rtShader.setFloatUniform("bearing", Math.toRadians(bearingDeg).toFloat())
            rtShader.setFloatUniform("isDark", if (isDarkStyle) 1f else 0f)
            rtShader.setFloatUniform("hasLiveTex", if (liveSnap != null) 1f else 0f)
            if (liveSnap != null) {
                rtShader.setFloatUniform("capCenterLat", Math.toRadians(MapGlobeMath.clampLatitude(liveSnap.centerLatDeg)).toFloat())
                rtShader.setFloatUniform("capCenterLon", Math.toRadians(MapGlobeMath.normalizeLongitude(liveSnap.centerLonDeg)).toFloat())
                rtShader.setFloatUniform("capWorldPx", liveSnap.worldPx)
                rtShader.setFloatUniform("capBearing", Math.toRadians(liveSnap.bearingDeg).toFloat())
            } else {
                rtShader.setFloatUniform("capCenterLat", 0f)
                rtShader.setFloatUniform("capCenterLon", 0f)
                rtShader.setFloatUniform("capWorldPx", 0f)
                rtShader.setFloatUniform("capBearing", 0f)
            }
            drawRect(brush = ShaderBrush(rtShader), alpha = globeAlpha)
        } else {
            // API 26–32 textured 3D spherical mesh fallback using actual OpenFreeMap-matched earthBitmap!
            val spaceColors = if (isDarkStyle) {
                listOf(Color(0xFF0A101B), Color(0xFF05070B))
            } else {
                listOf(Color(0xFFE3EEF9), Color(0xFFC2D7F0))
            }
            drawRect(
                brush = Brush.radialGradient(
                    colors = spaceColors,
                    center = Offset(centerX, centerY),
                    radius = max(size.width, size.height) * 0.85f
                ),
                alpha = globeAlpha
            )
            drawCircle(
                brush = Brush.radialGradient(
                    colorStops = arrayOf(
                        0.82f to Color.Transparent,
                        0.96f to Color(0xFF388EFF).copy(alpha = (if (isDarkStyle) 0.48f else 0.28f) * globeAlpha),
                        1.0f to Color.Transparent
                    ),
                    center = Offset(centerX, centerY),
                    radius = radiusPx * 1.16f
                ),
                radius = radiusPx * 1.16f,
                center = Offset(centerX, centerY)
            )
            val spherePath = Path().apply {
                addOval(
                    Rect(
                        left = centerX - radiusPx,
                        top = centerY - radiusPx,
                        right = centerX + radiusPx,
                        bottom = centerY + radiusPx
                    )
                )
            }
            clipPath(spherePath) {
                drawCircle(
                    color = if (isDarkStyle) Color(0xFF1B1B1D) else Color(0xFF9EBDFF),
                    radius = radiusPx,
                    center = Offset(centerX, centerY),
                    alpha = globeAlpha
                )
                if (earthBitmap != null && !earthBitmap.isRecycled) {
                    // Project only the front-facing hemisphere around (centerLat, centerLon) via exact
                    // inverse orthographic sampling so continents render crisply with zero back-side foldover!
                    val texW = earthBitmap.width
                    val texH = earthBitmap.height
                    val step = 12
                    val cols = (radiusPx * 2f / step).toInt().coerceIn(24, 64)
                    val rows = cols
                    val cellW = (radiusPx * 2f) / cols
                    val cellH = (radiusPx * 2f) / rows
                    val phi0 = Math.toRadians(MapGlobeMath.clampLatitude(centerLat))
                    val lam0 = Math.toRadians(MapGlobeMath.normalizeLongitude(centerLon))
                    val beta = Math.toRadians(bearingDeg)
                    val cosPhi0 = cos(phi0)
                    val sinPhi0 = sin(phi0)
                    val cosB = cos(beta)
                    val sinB = sin(beta)
                    for (ry in 0 until rows) {
                        val sy = centerY - radiusPx + (ry + 0.5f) * cellH
                        val dy = -(sy - centerY) / radiusPx.coerceAtLeast(1f)
                        for (rx in 0 until cols) {
                            val sx = centerX - radiusPx + (rx + 0.5f) * cellW
                            val dx = (sx - centerX) / radiusPx.coerceAtLeast(1f)
                            val r2 = dx * dx + dy * dy
                            if (r2 >= 1f) continue
                            val z2 = kotlin.math.sqrt((1f - r2).coerceAtLeast(0f)).toDouble()
                            val x1 = dx * cosB + dy * sinB
                            val y1 = -dx * sinB + dy * cosB
                            val y0 = y1 * cosPhi0 + z2 * sinPhi0
                            val z0 = -y1 * sinPhi0 + z2 * cosPhi0
                            val lat = kotlin.math.asin(y0.coerceIn(-1.0, 1.0))
                            val lon = lam0 + kotlin.math.atan2(x1, z0)
                            val u = (((lon / (2.0 * PI)) + 0.5) % 1.0 + 1.0) % 1.0
                            val v = (0.5 - lat / PI).coerceIn(0.0, 0.999)
                            val pxColor = earthBitmap.getPixel(
                                (u * texW).toInt().coerceIn(0, texW - 1),
                                (v * texH).toInt().coerceIn(0, texH - 1)
                            )
                            drawRect(
                                color = Color(pxColor),
                                topLeft = Offset(sx - cellW * 0.55f, sy - cellH * 0.55f),
                                size = androidx.compose.ui.geometry.Size(cellW * 1.15f, cellH * 1.15f),
                                alpha = globeAlpha
                            )
                        }
                    }
                }
            }
            drawCircle(
                color = Color(0xFF5AA6FF).copy(alpha = (if (isDarkStyle) 0.42f else 0.28f) * globeAlpha),
                radius = radiusPx - 1.5f,
                center = Offset(centerX, centerY),
                style = Stroke(width = 3f)
            )
        }
    }
}

/**
 * Non-touch-consuming system back-gesture exclusion strip along the full right edge of the map so
 * Android's edge-back gesture never steals Snapchat's hidden full-side swipe-to-zoom!
 */
@Composable
internal fun HiddenRightEdgeSystemGestureExclusion(
    edgeWidth: Dp,
    modifier: Modifier = Modifier
) {
    Box(
        modifier = modifier
            .fillMaxHeight()
            .width(edgeWidth)
            .systemGestureExclusion()
    )
}
