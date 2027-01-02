package com.luminagallery.drive.ui.components

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.RuntimeShader
import android.graphics.Shader
import android.os.Build
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.systemGestureExclusion
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Public
import androidx.compose.material.icons.rounded.Remove
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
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
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/**
 * Pure-Kotlin 3D spherical Earth globe math & Snapchat-style side edge-zoom math.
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
     * Computes the on-screen 3D Earth sphere radius in pixels for [zoom]:
     *  - At `zoom = 0.0`, fits the entire floating planet + atmospheric halo cleanly inside ANY
     *    viewport (both full-screen Locations map AND the `196.dp` Photo Details mini-map).
     *  - At `zoom = GLOBE_INTERACTIVE_ZOOM (3.15)`, scales smoothly to match MapLibre's Mercator
     *    continent scale for a seamless globe <-> flat-map handoff.
     */
    fun computeGlobeRadiusPx(
        zoom: Double,
        viewportWidthPx: Float,
        viewportHeightPx: Float,
        density: Float
    ): Float {
        val minSide = min(viewportWidthPx, viewportHeightPx).coerceAtLeast(1f)
        val minRadius = minSide * 0.405f
        val mercatorHandoffRadius = ((512.0 * density.coerceAtLeast(1f) * 2.0.pow(GLOBE_INTERACTIVE_ZOOM)) / (2.0 * PI)).toFloat()
        val handoffRadius = max(minRadius * 2.15f, mercatorHandoffRadius)
        val t = (zoom.coerceIn(MIN_ZOOM, GLOBE_ENTER_ZOOM + 0.4) / GLOBE_INTERACTIVE_ZOOM).toFloat()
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
     * Snapchat-style vertical side-edge swipe-to-zoom math:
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
 * Hardware-accelerated Android 13+ (API 33+) AGSL GPU ray-sphere 3D Earth shader:
 *  - Exact inverse orthographic projection matching [MapGlobeMath.projectLatLonToGlobe] bit-for-bit
 *  - Seamless 360° wrapping across the International Date Line
 *  - Sculpted directional 3D sunlight, subtle spherical graticule, Rayleigh atmospheric Fresnel rim
 *    glow, deep-space starfield in dark mode, and soft daylight sky halo in light mode.
 */
private const val EARTH_GLOBE_AGSL_SHADER = """
uniform shader earthTex;
uniform float2 texSize;
uniform float2 center;
uniform float radius;
uniform float centerLat;
uniform float centerLon;
uniform float bearing;
uniform float isDark;

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;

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

    // Space / daylight backdrop outside the planet
    float3 bg;
    if (isDark > 0.5) {
        float bgGrad = clamp(1.0 - r * 0.42, 0.0, 1.0);
        bg = mix(float3(0.024, 0.036, 0.068), float3(0.048, 0.078, 0.145), bgGrad);
        // Subtle deterministic crisp starfield in outer space
        float2 cell = floor(fragCoord / 26.0);
        float2 local = fract(fragCoord / 26.0) - 0.5;
        float h = hash21(cell);
        if (h > 0.87) {
            float2 starPos = float2(hash21(cell + 19.7) - 0.5, hash21(cell + 73.1) - 0.5) * 0.72;
            float dist = length(local - starPos);
            float star = smoothstep(0.09, 0.012, dist) * (0.30 + 0.65 * fract(h * 37.3));
            bg += float3(0.84, 0.90, 1.0) * star;
        }
        // Electric-blue atmospheric outer glow hugging Earth's horizon
        float outerHalo = exp(-max(0.0, r - 1.0) * 10.5) * 0.62;
        float wideHalo = exp(-max(0.0, r - 1.0) * 3.8) * 0.16;
        bg += float3(0.18, 0.52, 1.0) * (outerHalo + wideHalo);
    } else {
        float bgGrad = clamp(1.0 - r * 0.38, 0.0, 1.0);
        bg = mix(float3(0.80, 0.87, 0.94), float3(0.90, 0.94, 0.98), bgGrad);
        // Subtle drop shadow + sky-blue atmospheric halo
        float outerHalo = exp(-max(0.0, r - 1.0) * 9.5) * 0.32;
        bg = mix(bg, float3(0.36, 0.66, 0.98), outerHalo);
    }

    float edgePx = 1.6 / max(radius, 1.0);
    if (r > 1.0 + edgePx) {
        return half4(half3(bg), 1.0h);
    }

    // Clamp slightly inside unit disk for clean anti-aliased edge sampling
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

    float u = fract((lon / TWO_PI) + 0.5);
    float v = clamp(0.5 - (lat / PI), 0.001, 0.999);
    float3 texCol = float3(earthTex.eval(float2(u * texSize.x, v * texSize.y)).rgb);

    // Subtle 30-degree latitude/longitude graticule lines for unmistakable 3D spherical rotation cues
    float lonDeg = fract((lon / TWO_PI) + 0.5) * 360.0;
    float latDeg = (lat / PI) * 180.0 + 90.0;
    float lonGrid = abs(fract(lonDeg / 30.0 + 0.5) - 0.5) * 30.0 * max(0.2, cos(lat));
    float latGrid = abs(fract(latDeg / 30.0 + 0.5) - 0.5) * 30.0;
    float gridLine = max(smoothstep(0.35, 0.05, lonGrid), smoothstep(0.35, 0.05, latGrid));
    if (isDark > 0.5) {
        texCol = mix(texCol, float3(0.26, 0.42, 0.65), gridLine * 0.14);
    } else {
        texCol = mix(texCol, float3(0.35, 0.56, 0.78), gridLine * 0.12);
    }

    // 3D directional spherical lighting + Rayleigh atmospheric Fresnel rim
    float3 normal = normalize(float3(dx, dy, z2));
    float3 sunDir = normalize(float3(-0.38, 0.34, 0.86));
    float ndotl = max(0.0, dot(normal, sunDir));
    float fresnel = pow(clamp(1.0 - z2, 0.0, 1.0), 3.1);

    float3 litCol;
    if (isDark > 0.5) {
        float shade = (0.64 + 0.42 * ndotl) * mix(0.76, 1.0, pow(z2, 0.36));
        litCol = texCol * shade + float3(0.20, 0.56, 1.0) * fresnel * 0.68;
    } else {
        float shade = (0.78 + 0.25 * ndotl) * mix(0.84, 1.0, pow(z2, 0.32));
        litCol = texCol * shade + float3(0.46, 0.76, 1.0) * fresnel * 0.48;
    }

    float aa = smoothstep(1.0 + edgePx, 1.0 - edgePx, r);
    float3 finalCol = mix(bg, clamp(litCol, 0.0, 1.0), aa);
    return half4(half3(finalCol), 1.0h);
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
 * Interactive 3D Spherical Earth Globe Surface.
 *
 * Renders the planet on GPU at 120Hz via AGSL [RuntimeShader] on Android 13+ (API 33+) with a
 * clean Canvas 3D orthographic graticule fallback on Android 8–12 (API 26–32).
 *
 * When [interactive] is true, handles 1-finger spherical spinning, 2-finger pinch zoom (including
 * seamlessly zooming back into flat MapLibre street tiles without dropping the gesture!), and
 * single-tap pin selection.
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
    onDragGlobe: (dxPx: Float, dyPx: Float) -> Unit,
    onPinchZoomGlobe: (zoomScaleFactor: Float) -> Unit,
    onGlobeGestureActiveChanged: (Boolean) -> Unit,
    onTapGlobe: (Offset) -> Unit,
    modifier: Modifier = Modifier
) {
    if (globeAlpha <= 0.005f) return

    val context = LocalContext.current
    val hostView = LocalView.current

    val earthBitmap = remember(context, isDarkStyle) {
        GlobeEarthTextureCache.get(context, isDarkStyle)
    }

    val latestInteractive by rememberUpdatedState(interactive)
    val latestOnDrag by rememberUpdatedState(onDragGlobe)
    val latestOnPinch by rememberUpdatedState(onPinchZoomGlobe)
    val latestOnActive by rememberUpdatedState(onGlobeGestureActiveChanged)
    val latestOnTap by rememberUpdatedState(onTapGlobe)

    val shaderState = remember(earthBitmap) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && earthBitmap != null) {
            runCatching {
                val runtimeShader = RuntimeShader(EARTH_GLOBE_AGSL_SHADER)
                val bitmapShader = BitmapShader(
                    earthBitmap,
                    Shader.TileMode.REPEAT,
                    Shader.TileMode.CLAMP
                )
                runtimeShader.setInputShader("earthTex", bitmapShader)
                runtimeShader.setFloatUniform(
                    "texSize",
                    earthBitmap.width.toFloat(),
                    earthBitmap.height.toFloat()
                )
                runtimeShader
            }.getOrNull()
        } else {
            null
        }
    }

    // Track whether an active gesture started while the globe was interactive so pinching IN
    // past the globe->flat threshold stays 100% continuous until fingers lift!
    var ownGestureActive by remember { mutableStateOf(false) }

    val gestureModifier = if (interactive || ownGestureActive) {
        Modifier.pointerInput(Unit) {
            val tapSlopPx = 10.dp.toPx()
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                if (!latestInteractive) return@awaitEachGesture
                hostView.parent?.requestDisallowInterceptTouchEvent(true)
                ownGestureActive = true
                latestOnActive(true)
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
                            val pan = event.calculatePan()
                            if (pan != Offset.Zero) {
                                totalTravelPx += hypot(pan.x, pan.y)
                                lastTapPos = pressedChanges.first().position
                                if (totalTravelPx > tapSlopPx * 0.45f) {
                                    latestOnDrag(pan.x, pan.y)
                                }
                                pressedChanges.first().consume()
                            }
                        }
                    }
                    if (!isMultiTouch && totalTravelPx <= tapSlopPx) {
                        latestOnTap(lastTapPos)
                    }
                } finally {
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
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && shaderState != null) {
            shaderState.setFloatUniform("center", centerX, centerY)
            shaderState.setFloatUniform("radius", radiusPx.coerceAtLeast(1f))
            shaderState.setFloatUniform("centerLat", Math.toRadians(MapGlobeMath.clampLatitude(centerLat)).toFloat())
            shaderState.setFloatUniform("centerLon", Math.toRadians(MapGlobeMath.normalizeLongitude(centerLon)).toFloat())
            shaderState.setFloatUniform("bearing", Math.toRadians(bearingDeg).toFloat())
            shaderState.setFloatUniform("isDark", if (isDarkStyle) 1f else 0f)
            drawRect(brush = ShaderBrush(shaderState), alpha = globeAlpha)
        } else {
            // API 26–32 hardware Canvas 3D sphere fallback (space + halo + shaded globe + 3D graticule)
            val spaceColors = if (isDarkStyle) {
                listOf(Color(0xFF0B1426), Color(0xFF060912))
            } else {
                listOf(Color(0xFFE6EEF7), Color(0xFFCDDCEB))
            }
            drawRect(
                brush = Brush.radialGradient(
                    colors = spaceColors,
                    center = Offset(centerX, centerY),
                    radius = max(size.width, size.height) * 0.85f
                ),
                alpha = globeAlpha
            )
            // Atmospheric outer halo
            drawCircle(
                brush = Brush.radialGradient(
                    colorStops = arrayOf(
                        0.82f to Color.Transparent,
                        0.96f to Color(0xFF3388FF).copy(alpha = (if (isDarkStyle) 0.55f else 0.30f) * globeAlpha),
                        1.0f to Color.Transparent
                    ),
                    center = Offset(centerX, centerY),
                    radius = radiusPx * 1.18f
                ),
                radius = radiusPx * 1.18f,
                center = Offset(centerX, centerY)
            )
            // Lit sphere body
            val spherePath = Path().apply {
                addOval(
                    androidx.compose.ui.geometry.Rect(
                        left = centerX - radiusPx,
                        top = centerY - radiusPx,
                        right = centerX + radiusPx,
                        bottom = centerY + radiusPx
                    )
                )
            }
            clipPath(spherePath) {
                val oceanColors = if (isDarkStyle) {
                    listOf(Color(0xFF1A2D4A), Color(0xFF101A2C), Color(0xFF0A101D))
                } else {
                    listOf(Color(0xFFB3D8F4), Color(0xFF8BBCE3), Color(0xFF6B9EC8))
                }
                drawCircle(
                    brush = Brush.radialGradient(
                        colors = oceanColors,
                        center = Offset(centerX - radiusPx * 0.28f, centerY - radiusPx * 0.28f),
                        radius = radiusPx * 1.35f
                    ),
                    radius = radiusPx,
                    center = Offset(centerX, centerY),
                    alpha = globeAlpha
                )
                val gridColor = (if (isDarkStyle) Color(0xFF4C72A6) else Color(0xFF4A78A8)).copy(alpha = 0.30f * globeAlpha)
                // Draw 3D latitude circles
                for (lat in -60..60 step 30) {
                    var prev: Offset? = null
                    for (lon in -180..180 step 10) {
                        val pt = MapGlobeMath.projectLatLonToGlobe(
                            latDeg = lat.toDouble(),
                            lonDeg = lon.toDouble(),
                            centerLatDeg = centerLat,
                            centerLonDeg = centerLon,
                            bearingDeg = bearingDeg,
                            centerX = centerX,
                            centerY = centerY,
                            radiusPx = radiusPx
                        )
                        if (pt.zDepth > 0f) {
                            val cur = Offset(pt.screenX, pt.screenY)
                            prev?.let { drawLine(gridColor, it, cur, strokeWidth = 1.2f) }
                            prev = cur
                        } else {
                            prev = null
                        }
                    }
                }
                // Draw 3D longitude meridians
                for (lon in -180 until 180 step 30) {
                    var prev: Offset? = null
                    for (lat in -80..80 step 8) {
                        val pt = MapGlobeMath.projectLatLonToGlobe(
                            latDeg = lat.toDouble(),
                            lonDeg = lon.toDouble(),
                            centerLatDeg = centerLat,
                            centerLonDeg = centerLon,
                            bearingDeg = bearingDeg,
                            centerX = centerX,
                            centerY = centerY,
                            radiusPx = radiusPx
                        )
                        if (pt.zDepth > 0f) {
                            val cur = Offset(pt.screenX, pt.screenY)
                            prev?.let { drawLine(gridColor, it, cur, strokeWidth = 1.2f) }
                            prev = cur
                        } else {
                            prev = null
                        }
                    }
                }
            }
            // Inner atmospheric rim
            drawCircle(
                color = Color(0xFF55A2FF).copy(alpha = 0.42f * globeAlpha),
                radius = radiusPx - 1.5f,
                center = Offset(centerX, centerY),
                style = Stroke(width = 3f)
            )
        }
    }
}

/**
 * Snapchat-style one-handed vertical side-edge zoom rail shared by both [SamsungPhotoMap] and
 * [PhotoLocationMiniMap]:
 *  - Swipe **UP** along the right side to smoothly zoom **IN** to street level.
 *  - Swipe **DOWN** along the right side to smoothly zoom **OUT** into the spinning **3D Globe**.
 *  - Tapping the top `+` or bottom `-`/Globe cap steps zoom smoothly for quick one-tap adjustments.
 *  - Applies [Modifier.systemGestureExclusion] + parent scroll disallow so Android system back
 *    gestures and bottom-sheet vertical scrolling never hijack the thumb swipe!
 */
@Composable
internal fun SnapchatSideZoomControl(
    currentZoom: Double,
    onZoomChange: (Double) -> Unit,
    onStepZoom: (delta: Double) -> Unit,
    modifier: Modifier = Modifier,
    compact: Boolean = false,
    minZoom: Double = MapGlobeMath.MIN_ZOOM,
    maxZoom: Double = MapGlobeMath.MAX_ZOOM,
    onDragStart: (() -> Unit)? = null
) {
    val density = LocalDensity.current
    val haptic = LocalHapticFeedback.current
    val hostView = LocalView.current

    var isDragging by remember { mutableStateOf(false) }
    var showFeedbackBadge by remember { mutableStateOf(false) }
    var lastHapticZoom by remember { mutableFloatStateOf(currentZoom.toFloat()) }

    val latestZoom by rememberUpdatedState(currentZoom)
    val latestOnZoomChange by rememberUpdatedState(onZoomChange)
    val latestOnStepZoom by rememberUpdatedState(onStepZoom)
    val latestOnDragStart by rememberUpdatedState(onDragStart)

    LaunchedEffect(isDragging) {
        if (isDragging) {
            showFeedbackBadge = true
        } else if (showFeedbackBadge) {
            delay(520L)
            showFeedbackBadge = false
        }
    }

    val isGlobe = MapGlobeMath.isGlobeInteractive(currentZoom)
    val normalized = MapGlobeMath.zoomToNormalized(currentZoom, minZoom, maxZoom)
    val smoothNorm by animateFloatAsState(
        targetValue = normalized,
        animationSpec = spring(dampingRatio = 0.85f, stiffness = 750f),
        label = "edgeZoomThumbNorm"
    )

    val railHeight: Dp = if (compact) 118.dp else 188.dp
    val visualWidth by animateDpAsState(
        targetValue = when {
            isDragging -> if (compact) 34.dp else 38.dp
            compact -> 30.dp
            else -> 28.dp
        },
        animationSpec = spring(dampingRatio = 0.78f, stiffness = 560f),
        label = "edgeZoomWidth"
    )
    val trackSpanPx = with(density) { (railHeight - 40.dp).toPx() }.coerceAtLeast(64f)

    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        modifier = modifier
    ) {
        // Floating live zoom / "3D Globe" pill shown cleanly beside the thumb while dragging
        AnimatedVisibility(
            visible = showFeedbackBadge,
            enter = fadeIn(),
            exit = fadeOut()
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp),
                modifier = Modifier
                    .shadow(6.dp, RoundedCornerShape(14.dp))
                    .clip(RoundedCornerShape(14.dp))
                    .background(
                        if (isGlobe) Color(0xEB15305C) else Color(0xE6181A20)
                    )
                    .border(
                        width = 0.8.dp,
                        color = if (isGlobe) Color(0xFF4DA3FF).copy(alpha = 0.7f) else Color.White.copy(alpha = 0.18f),
                        shape = RoundedCornerShape(14.dp)
                    )
                    .padding(horizontal = 10.dp, vertical = 5.dp)
            ) {
                if (isGlobe) {
                    Icon(
                        imageVector = Icons.Rounded.Public,
                        contentDescription = null,
                        tint = Color(0xFF66B2FF),
                        modifier = Modifier.size(14.dp)
                    )
                }
                Text(
                    text = if (isGlobe) "3D Globe" else "${"%.1f".format(java.util.Locale.US, currentZoom)}z",
                    color = Color.White,
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }
        }

        // Generous right-edge touch zone with system back-gesture exclusion
        Box(
            contentAlignment = Alignment.CenterEnd,
            modifier = Modifier
                .width(if (compact) 40.dp else 44.dp)
                .height(railHeight)
                .systemGestureExclusion()
                .pointerInput(compact, minZoom, maxZoom, trackSpanPx) {
                    val dragSlopPx = 5.dp.toPx()
                    val fullHeightPx = size.height.toFloat().coerceAtLeast(1f)
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        hostView.parent?.requestDisallowInterceptTouchEvent(true)
                        var accumY = 0f
                        var startedDrag = false
                        var workingZoom = latestZoom
                        lastHapticZoom = workingZoom.toFloat()
                        try {
                            while (true) {
                                val event = awaitPointerEvent()
                                val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                if (!change.pressed) break
                                hostView.parent?.requestDisallowInterceptTouchEvent(true)
                                val dy = change.position.y - change.previousPosition.y
                                accumY += dy
                                if (!startedDrag && abs(accumY) >= dragSlopPx) {
                                    startedDrag = true
                                    isDragging = true
                                    latestOnDragStart?.invoke()
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    val prev = workingZoom
                                    workingZoom = MapGlobeMath.applyEdgeSwipeZoom(
                                        currentZoom = workingZoom,
                                        dragDyPx = accumY,
                                        trackSpanPx = trackSpanPx,
                                        zoomLevelsPerFullTrack = if (compact) 13.0 else 12.0,
                                        minZoom = minZoom,
                                        maxZoom = maxZoom
                                    )
                                    if (MapGlobeMath.crossedGlobeBoundary(prev, workingZoom)) {
                                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                    }
                                    latestOnZoomChange(workingZoom)
                                    change.consume()
                                } else if (startedDrag && abs(dy) > 0.01f) {
                                    val prev = workingZoom
                                    workingZoom = MapGlobeMath.applyEdgeSwipeZoom(
                                        currentZoom = workingZoom,
                                        dragDyPx = dy,
                                        trackSpanPx = trackSpanPx,
                                        zoomLevelsPerFullTrack = if (compact) 13.0 else 12.0,
                                        minZoom = minZoom,
                                        maxZoom = maxZoom
                                    )
                                    if (MapGlobeMath.crossedGlobeBoundary(prev, workingZoom)) {
                                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                        lastHapticZoom = workingZoom.toFloat()
                                    } else if (abs(workingZoom.toFloat() - lastHapticZoom) >= 2.2f) {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        lastHapticZoom = workingZoom.toFloat()
                                    }
                                    latestOnZoomChange(workingZoom)
                                    change.consume()
                                }
                            }
                            if (!startedDrag) {
                                // Clean single tap on top half -> zoom in, bottom half -> zoom out (towards 3D Globe!)
                                latestOnDragStart?.invoke()
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                val tapY = down.position.y
                                val step = if (tapY < fullHeightPx * 0.5f) 1.35 else -1.35
                                latestOnStepZoom(step)
                                showFeedbackBadge = true
                            }
                        } finally {
                            isDragging = false
                        }
                    }
                }
        ) {
            // Frosted vertical pill track with live gradient fill & glowing thumb indicator
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier
                    .width(visualWidth)
                    .fillMaxHeight()
                    .shadow(if (isDragging) 8.dp else 4.dp, RoundedCornerShape(20.dp))
                    .clip(RoundedCornerShape(20.dp))
                    .background(
                        if (isDragging) Color(0xEB151821) else Color(0xCC181A20)
                    )
                    .border(
                        width = if (isDragging) 1.dp else 0.7.dp,
                        color = if (isGlobe) Color(0xFF4DA3FF).copy(alpha = 0.65f)
                        else Color.White.copy(alpha = if (isDragging) 0.28f else 0.16f),
                        shape = RoundedCornerShape(20.dp)
                    )
                    .padding(vertical = if (compact) 6.dp else 8.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Add,
                    contentDescription = "Swipe up to zoom in",
                    tint = Color.White.copy(alpha = if (isDragging) 0.96f else 0.80f),
                    modifier = Modifier.size(if (compact) 14.dp else 15.dp)
                )

                // Live vertical zoom slider rail
                Box(
                    contentAlignment = Alignment.BottomCenter,
                    modifier = Modifier
                        .weight(1f)
                        .padding(vertical = if (compact) 4.dp else 6.dp)
                        .width(if (isDragging) 5.dp else 3.5.dp)
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.18f))
                ) {
                    val fillFraction = smoothNorm.coerceIn(0.04f, 1f)
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .fillMaxHeight(fillFraction)
                            .clip(CircleShape)
                            .background(
                                Brush.verticalGradient(
                                    colors = listOf(
                                        Color(0xFF66B2FF),
                                        Color(0xFF2B7CFF)
                                    )
                                )
                            )
                    )
                    // Subtle thumb dot right at the live fill tip
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val thumbY = size.height * (1f - smoothNorm)
                        drawCircle(
                            color = Color.White,
                            radius = if (isDragging) 5.dp.toPx() else 3.5.dp.toPx(),
                            center = Offset(size.width * 0.5f, thumbY.coerceIn(3f, size.height - 3f))
                        )
                    }
                }

                Icon(
                    imageVector = if (isGlobe) Icons.Rounded.Public else Icons.Rounded.Remove,
                    contentDescription = "Swipe down to zoom out to 3D globe",
                    tint = if (isGlobe) Color(0xFF66B2FF) else Color.White.copy(alpha = if (isDragging) 0.96f else 0.80f),
                    modifier = Modifier.size(if (compact) 14.dp else 15.dp)
                )
            }
        }
    }
}
