package com.luminagallery.drive.ui.screens.editor

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.abs
import kotlin.math.roundToInt

internal enum class AdjustGroup(val label: String) {
    LIGHT("Light"), COLOR("Color"), EFFECTS("Effects"), DETAIL("Detail"), MIXER("Mixer"), CURVE("Curve"), TONING("Toning");

    fun edited(r: PhotoEditRecipe): Boolean = when (this) {
        MIXER -> r.hasHslEdits
        CURVE -> r.hasCurveEdits
        TONING -> r.hasGradeEdits
        else -> Tone.entries.any { it.group == this && abs(it.get(r)) > 0.002f }
    }

    fun cleared(r: PhotoEditRecipe): PhotoEditRecipe = when (this) {
        MIXER -> r.copy(hsl = emptyMap())
        CURVE -> r.copy(curves = ToneCurveSet())
        TONING -> r.copy(grade = SplitToneGrade())
        else -> Tone.entries.filter { it.group == this }.fold(r) { now, tone -> tone.set(now, 0f) }
    }
}

private val WARM_TRACK = listOf(Color(0xFF3F7BFF), Color(0xFF8F98A3), Color(0xFFFFB42E))
private val TINT_TRACK = listOf(Color(0xFF3DBE6C), Color(0xFF8F98A3), Color(0xFFE05BD0))
private val COLOR_TRACK = listOf(Color(0xFF7C828A), Color(0xFFB08A7A), Color(0xFFFF6A4D))

/** Every slider there is, for photos and videos, with where its value lives. */
internal enum class Tone(
    val group: AdjustGroup,
    val label: String,
    val get: (PhotoEditRecipe) -> Float,
    val set: (PhotoEditRecipe, Float) -> PhotoEditRecipe,
    val range: ClosedFloatingPointRange<Float> = -1f..1f,
    val track: List<Color>? = null,
    /** Needs only the pixel itself, so it also works on moving video and on a part of the photo. */
    val perPixel: Boolean = true
) {
    EXPOSURE(AdjustGroup.LIGHT, "Exposure", { it.exposure }, { r, v -> r.copy(exposure = v) }, -2f..2f),
    CONTRAST(AdjustGroup.LIGHT, "Contrast", { it.contrast }, { r, v -> r.copy(contrast = v) }),
    HIGHLIGHTS(AdjustGroup.LIGHT, "Highlights", { it.highlights }, { r, v -> r.copy(highlights = v) }),
    SHADOWS(AdjustGroup.LIGHT, "Shadows", { it.shadows }, { r, v -> r.copy(shadows = v) }),
    WHITES(AdjustGroup.LIGHT, "Whites", { it.whites }, { r, v -> r.copy(whites = v) }),
    BLACKS(AdjustGroup.LIGHT, "Blacks", { it.blacks }, { r, v -> r.copy(blacks = v) }),
    WARMTH(AdjustGroup.COLOR, "Warmth", { it.temperature }, { r, v -> r.copy(temperature = v) }, track = WARM_TRACK),
    TINT(AdjustGroup.COLOR, "Tint", { it.tint }, { r, v -> r.copy(tint = v) }, track = TINT_TRACK),
    VIBRANCE(AdjustGroup.COLOR, "Vibrance", { it.vibrance }, { r, v -> r.copy(vibrance = v) }, track = COLOR_TRACK),
    SATURATION(AdjustGroup.COLOR, "Saturation", { it.saturation }, { r, v -> r.copy(saturation = v) }, track = COLOR_TRACK),
    CLARITY(AdjustGroup.EFFECTS, "Clarity", { it.clarity }, { r, v -> r.copy(clarity = v) }, perPixel = false),
    DEHAZE(AdjustGroup.EFFECTS, "Dehaze", { it.dehaze }, { r, v -> r.copy(dehaze = v) }, perPixel = false),
    VIGNETTE(AdjustGroup.EFFECTS, "Vignette", { it.vignette }, { r, v -> r.copy(vignette = v) }, perPixel = false),
    FADE(AdjustGroup.EFFECTS, "Fade", { it.fade }, { r, v -> r.copy(fade = v) }, 0f..1f),
    GRAIN(AdjustGroup.EFFECTS, "Grain", { it.grain }, { r, v -> r.copy(grain = v) }, 0f..1f, perPixel = false),
    SHARPEN(AdjustGroup.DETAIL, "Sharpen", { it.sharpen }, { r, v -> r.copy(sharpen = v) }, 0f..1f, perPixel = false),
    TEXTURE(AdjustGroup.DETAIL, "Texture", { it.texture }, { r, v -> r.copy(texture = v) }, perPixel = false),
    DENOISE(AdjustGroup.DETAIL, "Less noise", { it.denoise }, { r, v -> r.copy(denoise = v) }, 0f..1f, perPixel = false);

    val step: Float get() = if (this == EXPOSURE) 0.02f else 0.01f
    fun show(v: Float): String = when {
        this == EXPOSURE -> if (abs(v) < 0.005f) "0" else String.format(java.util.Locale.US, "%+.2f", v)
        range.start < 0f -> signedPercent(v)
        else -> plainPercent(v)
    }
}

/** What the sliders change: everything, or only one side of the outline around the subject. */
internal enum class AdjustArea(val label: String) { ALL("All"), SUBJECT("Subject"), BACKGROUND("Background") }

/**
 * The groups of [AdjustPanel]. They stay in one place under the sliders, so going through them never
 * means chasing a tab that moved because the next group has fewer sliders.
 */
@Composable
internal fun AdjustTabs(
    groups: List<AdjustGroup>, group: AdjustGroup, recipe: PhotoEditRecipe, modifier: Modifier = Modifier, onGroup: (AdjustGroup) -> Unit
) = PanelTabs(groups, group.takeIf { it in groups } ?: groups.first(), { it.label }, { it.edited(recipe) }, modifier, onGroup)

@Composable
internal fun AdjustPanel(
    recipe: PhotoEditRecipe,
    tones: List<Tone>,
    groups: List<AdjustGroup>,
    group: AdjustGroup,
    autoOn: Boolean,
    onAuto: (() -> Unit)?,
    histogram: FloatArray?,
    checkpoint: () -> Unit,
    onDialing: (Boolean) -> Unit,
    onChange: (PhotoEditRecipe) -> Unit,
    areas: List<AdjustArea> = emptyList(),
    area: AdjustArea = AdjustArea.ALL,
    areaEdited: (AdjustArea) -> Boolean = { false },
    areaMessage: String? = null,
    onArea: (AdjustArea) -> Unit = {}
) {
    var dragged by remember { mutableStateOf<Any?>(null) }
    val calm by animateFloatAsState(if (dragged != null) 0.2f else 1f, label = "adjustCalm")
    fun drag(key: Any): (Boolean) -> Unit = { on ->
        dragged = if (on) key else null
        onDialing(on)
    }
    // Three areas and a button with a name don't fit next to each other on the smallest phones.
    val narrow = areas.isNotEmpty() && LocalConfiguration.current.screenWidthDp < 350
    val current = group.takeIf { it in groups } ?: groups.first()

    Column(Modifier.fillMaxWidth()) {
        Row(
            Modifier.fillMaxWidth().graphicsLayer { alpha = calm }.padding(start = 14.dp, end = 8.dp).height(42.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (areas.isNotEmpty()) {
                SegmentedPill(areas, area, { it.label }, Modifier.weight(1f), areaEdited, onArea)
            }
            if (onAuto != null && area == AdjustArea.ALL) {
                if (narrow) EditorAction(Icons.Rounded.AutoAwesome, "Auto", tint = if (autoOn) EditorAccent else Color.White, onClick = onAuto)
                else EditorChip("Auto", autoOn, Icons.Rounded.AutoAwesome, onAuto)
            }
            if (areas.isEmpty()) Spacer(Modifier.weight(1f))
            EditorAction(Icons.Rounded.Refresh, "Reset ${current.label}", current.edited(recipe)) {
                checkpoint()
                onChange(current.cleared(recipe))
            }
        }
        if (areaMessage != null) {
            Row(
                Modifier.fillMaxWidth().height(120.dp).padding(horizontal = 24.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp, Alignment.CenterHorizontally), verticalAlignment = Alignment.CenterVertically
            ) {
                if (areaMessage.endsWith("…")) CircularProgressIndicator(Modifier.size(20.dp), color = EditorAccent, strokeWidth = 2.5.dp)
                Text(areaMessage, color = EditorMuted, fontSize = 13.sp)
            }
            return@Column
        }
        AnimatedContent(
            current,
            transitionSpec = { fadeIn(tween(160, 40)).togetherWith(fadeOut(tween(80))).using(SizeTransform(clip = true) { _, _ -> editorSpring() }) },
            contentAlignment = Alignment.TopCenter, label = "adjustGroup"
        ) { page ->
            Column(Modifier.fillMaxWidth().padding(top = 4.dp)) {
                when (page) {
                    AdjustGroup.MIXER -> MixerPanel(recipe.hsl, dragged, ::drag, checkpoint) { onChange(recipe.copy(hsl = it)) }
                    AdjustGroup.CURVE -> InteractiveToneCurvePanel(recipe.curves, histogram, checkpoint) { onChange(recipe.copy(curves = it)) }
                    AdjustGroup.TONING -> ToningPanel(recipe.grade, dragged, ::drag, checkpoint) { onChange(recipe.copy(grade = it)) }
                    else -> tones.filter { it.group == page }.forEach { tone ->
                        ToneSlider(
                            tone.label, tone.get(recipe), tone.range, step = tone.step, track = tone.track, display = tone::show,
                            dimmed = dragged != null && dragged != tone, checkpoint = checkpoint, onDragging = drag(tone)
                        ) { onChange(tone.set(recipe, it)) }
                    }
                }
            }
        }
    }
}

private fun hue(degrees: Float, saturation: Float = 0.72f, lightness: Float = 0.58f) =
    Color.hsl(((degrees % 360f) + 360f) % 360f, saturation, lightness)

/** One colour of the photo at a time, with all three of its sliders in view. */
@Composable
private fun MixerPanel(
    hsl: Map<HslBand, HslChannelShift>,
    dragged: Any?,
    drag: (Any) -> (Boolean) -> Unit,
    checkpoint: () -> Unit,
    onChange: (Map<HslBand, HslChannelShift>) -> Unit
) {
    var band by remember { mutableStateOf(HslBand.BLUE) }
    val calm by animateFloatAsState(if (dragged != null) 0.2f else 1f, label = "mixerCalm")
    val shift = hsl[band] ?: HslChannelShift()
    fun put(next: HslChannelShift) = onChange(if (next.isZero) hsl - band else hsl + (band to next))

    Row(
        Modifier.fillMaxWidth().graphicsLayer { alpha = calm }.padding(horizontal = 12.dp, vertical = 4.dp).selectableGroup(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        HslBand.entries.forEach { b ->
            val on = b == band
            val ring by animateFloatAsState(if (on) 1f else 0f, editorSpring(), label = "swatch")
            Column(
                Modifier.weight(1f).semantics { contentDescription = b.label }.clip(CircleShape).selectable(on, role = Role.RadioButton) { band = b },
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Box(Modifier.size(38.dp).border(2.dp, Color.White.copy(alpha = ring), CircleShape), contentAlignment = Alignment.Center) {
                    Box(Modifier.size(28.dp).background(Color(b.swatchArgb), CircleShape))
                }
                Box(Modifier.padding(top = 3.dp).size(4.dp).background(if (hsl[b]?.isZero == false) EditorAccent else Color.Transparent, CircleShape))
            }
        }
    }
    val mid = band.centerDeg
    ToneSlider(
        "Hue", shift.hue, track = listOf(hue(mid - 36f), hue(mid), hue(mid + 36f)),
        display = { (it * 36f).roundToInt().let { d -> if (d > 0) "+$d°" else "$d°" } },
        dimmed = dragged != null && dragged != "hue", checkpoint = checkpoint, onDragging = drag("hue")
    ) { put(shift.copy(hue = it)) }
    ToneSlider(
        "Saturation", shift.saturation, track = listOf(hue(mid, 0.04f), hue(mid, 0.5f), hue(mid, 1f)),
        dimmed = dragged != null && dragged != "sat", checkpoint = checkpoint, onDragging = drag("sat")
    ) { put(shift.copy(saturation = it)) }
    ToneSlider(
        "Brightness", shift.luminance, track = listOf(hue(mid, lightness = 0.18f), hue(mid), hue(mid, lightness = 0.88f)),
        dimmed = dragged != null && dragged != "lum", checkpoint = checkpoint, onDragging = drag("lum")
    ) { put(shift.copy(luminance = it)) }
}

private val HUE_TRACK = (0..12).map { hue(it * 30f) }

/** A colour laid over the dark parts and another over the light parts. */
@Composable
private fun ToningPanel(
    grade: SplitToneGrade,
    dragged: Any?,
    drag: (Any) -> (Boolean) -> Unit,
    checkpoint: () -> Unit,
    onChange: (SplitToneGrade) -> Unit
) {
    @Composable
    fun row(
        key: String, label: String, value: Float, range: ClosedFloatingPointRange<Float>, reset: Float, step: Float,
        track: List<Color>?, display: (Float) -> String, change: (Float) -> Unit
    ) = ToneSlider(
        label, value, range, reset = reset, step = step, track = track, display = display,
        dimmed = dragged != null && dragged != key, checkpoint = checkpoint, onDragging = drag(key), onChange = change
    )

    val degrees: (Float) -> String = { "${it.roundToInt()}°" }
    // Choosing a colour does nothing at strength zero, so picking one also turns it on.
    fun lit(amount: Float) = if (amount < 0.01f) 0.25f else amount
    row("sh", "Shadows", grade.shadowHue, 0f..360f, 215f, 1f, HUE_TRACK, degrees) { onChange(grade.copy(shadowHue = it, shadowSat = lit(grade.shadowSat))) }
    row("ss", "Strength", grade.shadowSat, 0f..1f, 0f, 0.01f, listOf(Color(0xFF5B626B), hue(grade.shadowHue)), ::plainPercent) { onChange(grade.copy(shadowSat = it)) }
    row("hh", "Highlights", grade.highlightHue, 0f..360f, 42f, 1f, HUE_TRACK, degrees) { onChange(grade.copy(highlightHue = it, highlightSat = lit(grade.highlightSat))) }
    row("hs", "Strength", grade.highlightSat, 0f..1f, 0f, 0.01f, listOf(Color(0xFF5B626B), hue(grade.highlightHue)), ::plainPercent) { onChange(grade.copy(highlightSat = it)) }
    row("ba", "Balance", grade.balance, -1f..1f, 0f, 0.01f, null, ::signedPercent) { onChange(grade.copy(balance = it)) }
}
