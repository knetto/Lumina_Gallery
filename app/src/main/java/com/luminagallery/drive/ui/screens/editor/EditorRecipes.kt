package com.luminagallery.drive.ui.screens.editor

import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlin.math.abs

@Serializable
internal enum class HslBand(
    val label: String,
    val centerDeg: Float,
    val swatchArgb: Long
) {
    RED("Red", 0f, 0xFFFF4D58L),
    ORANGE("Orange", 30f, 0xFFFF963EL),
    YELLOW("Yellow", 60f, 0xFFFFD84BL),
    GREEN("Green", 120f, 0xFF4CD97BL),
    AQUA("Aqua", 180f, 0xFF4DE2D8L),
    BLUE("Blue", 225f, 0xFF4E8BFFL),
    PURPLE("Purple", 275f, 0xFFA56EFFL),
    MAGENTA("Magenta", 320f, 0xFFFF5EB5L)
}

@Serializable
internal data class HslChannelShift(
    val hue: Float = 0f,
    val saturation: Float = 0f,
    val luminance: Float = 0f
) {
    val isZero: Boolean
        get() = abs(hue) < 0.001f && abs(saturation) < 0.001f && abs(luminance) < 0.001f
}

@Serializable
internal data class CurveNode(
    val x: Float,
    val y: Float
)

internal val DEFAULT_CURVE_NODES: List<CurveNode> = listOf(CurveNode(0f, 0f), CurveNode(1f, 1f))

@Serializable
internal data class ToneCurveSet(
    val master: List<CurveNode> = DEFAULT_CURVE_NODES,
    val red: List<CurveNode> = DEFAULT_CURVE_NODES,
    val green: List<CurveNode> = DEFAULT_CURVE_NODES,
    val blue: List<CurveNode> = DEFAULT_CURVE_NODES
) {
    val isIdentity: Boolean
        get() = isLinearCurve(master) && isLinearCurve(red) && isLinearCurve(green) && isLinearCurve(blue)

    companion object {
        fun isLinearCurve(nodes: List<CurveNode>): Boolean {
            if (nodes.size < 2) return true
            return nodes.all { abs(it.x - it.y) < 0.003f }
        }
    }
}

@Serializable
internal data class SplitToneGrade(
    val shadowHue: Float = 215f,
    val shadowSat: Float = 0f,
    val highlightHue: Float = 42f,
    val highlightSat: Float = 0f,
    val balance: Float = 0f
) {
    val isZero: Boolean
        get() = shadowSat < 0.002f && highlightSat < 0.002f
}

@Serializable
internal data class PhotoEditRecipe(
    // Light
    val exposure: Float = 0f,      // -2f..2f EV
    val contrast: Float = 0f,      // -1f..1f
    val highlights: Float = 0f,    // -1f..1f
    val shadows: Float = 0f,       // -1f..1f
    val whites: Float = 0f,        // -1f..1f
    val blacks: Float = 0f,        // -1f..1f
    // Color
    val temperature: Float = 0f,   // -1f..1f
    val tint: Float = 0f,          // -1f..1f
    val vibrance: Float = 0f,      // -1f..1f
    val saturation: Float = 0f,    // -1f..1f
    // Selective HSL
    val hsl: Map<HslBand, HslChannelShift> = emptyMap(),
    // Tone Curves
    val curves: ToneCurveSet = ToneCurveSet(),
    // Split-Tone Color Grading
    val grade: SplitToneGrade = SplitToneGrade(),
    // Detail & Finishing
    val clarity: Float = 0f,       // -1f..1f
    val sharpen: Float = 0f,       // 0f..1f
    val dehaze: Float = 0f,        // -1f..1f
    val vignette: Float = 0f,      // -1f..1f
    val grain: Float = 0f,         // 0f..1f
    val fade: Float = 0f,          // 0f..1f
    val texture: Float = 0f,       // -1f..1f
    val denoise: Float = 0f        // 0f..1f
) {
    val hasLightEdits: Boolean
        get() = abs(exposure) > 0.002f || abs(contrast) > 0.002f ||
            abs(highlights) > 0.002f || abs(shadows) > 0.002f ||
            abs(whites) > 0.002f || abs(blacks) > 0.002f

    val hasColorEdits: Boolean
        get() = abs(temperature) > 0.002f || abs(tint) > 0.002f ||
            abs(vibrance) > 0.002f || abs(saturation) > 0.002f

    val hasHslEdits: Boolean
        get() = hsl.values.any { !it.isZero }

    val hasCurveEdits: Boolean
        get() = !curves.isIdentity

    val hasGradeEdits: Boolean
        get() = !grade.isZero

    val hasDetailEdits: Boolean
        get() = abs(clarity) > 0.002f || sharpen > 0.002f ||
            abs(dehaze) > 0.002f || abs(vignette) > 0.002f ||
            grain > 0.002f || fade > 0.002f ||
            abs(texture) > 0.002f || denoise > 0.002f

    val hasSpatialEdits: Boolean
        get() = abs(clarity) > 0.002f || sharpen > 0.002f || abs(dehaze) > 0.002f ||
            abs(texture) > 0.002f || denoise > 0.002f

    val isNeutral: Boolean
        get() = !hasLightEdits && !hasColorEdits && !hasHslEdits &&
            !hasCurveEdits && !hasGradeEdits && !hasDetailEdits
}

internal data class LookPreset(
    val id: String,
    val label: String,
    val category: String,
    val recipe: PhotoEditRecipe,
    val isCustom: Boolean = false
)

@Serializable
internal data class SavedCustomPreset(
    val id: String,
    val name: String,
    val recipe: PhotoEditRecipe
)

internal val BUILT_IN_LOOKS: List<LookPreset> = listOf(
    LookPreset(
        id = "original",
        label = "Original",
        category = "Reset",
        recipe = PhotoEditRecipe()
    ),
    // Natural
    LookPreset(
        id = "vivid",
        label = "Vivid",
        category = "Natural",
        recipe = PhotoEditRecipe(
            contrast = 0.18f,
            highlights = -0.10f,
            shadows = 0.12f,
            vibrance = 0.34f,
            saturation = 0.10f,
            clarity = 0.14f
        )
    ),
    LookPreset(
        id = "crisp",
        label = "Crisp",
        category = "Natural",
        recipe = PhotoEditRecipe(
            contrast = 0.22f,
            highlights = -0.14f,
            whites = 0.12f,
            blacks = -0.10f,
            vibrance = 0.16f,
            clarity = 0.26f,
            sharpen = 0.22f,
            dehaze = 0.12f
        )
    ),
    LookPreset(
        id = "soft_light",
        label = "Soft Light",
        category = "Natural",
        recipe = PhotoEditRecipe(
            exposure = 0.12f,
            contrast = -0.10f,
            highlights = -0.22f,
            shadows = 0.22f,
            temperature = 0.08f,
            vibrance = 0.12f,
            clarity = -0.14f
        )
    ),
    LookPreset(
        id = "clean",
        label = "Clean",
        category = "Natural",
        recipe = PhotoEditRecipe(exposure = 0.10f, contrast = 0.08f, highlights = -0.20f, shadows = 0.20f, whites = 0.10f, vibrance = 0.12f, texture = 0.10f)
    ),
    // Portrait
    LookPreset(
        id = "glow",
        label = "Glow",
        category = "Portrait",
        recipe = PhotoEditRecipe(exposure = 0.12f, contrast = -0.06f, highlights = -0.18f, shadows = 0.16f, temperature = 0.08f, vibrance = 0.08f, clarity = -0.22f, texture = -0.18f, hsl = mapOf(HslBand.ORANGE to HslChannelShift(0.02f, -0.06f, 0.16f), HslBand.RED to HslChannelShift(0.04f, -0.08f, 0.08f)))
    ),
    LookPreset(
        id = "peach",
        label = "Peach",
        category = "Portrait",
        recipe = PhotoEditRecipe(exposure = 0.08f, shadows = 0.18f, highlights = -0.16f, temperature = 0.14f, tint = 0.08f, vibrance = 0.10f, hsl = mapOf(HslBand.ORANGE to HslChannelShift(-0.1f, -0.04f, 0.12f), HslBand.YELLOW to HslChannelShift(-0.18f, -0.14f, 0.06f)), grade = SplitToneGrade(20f, 0.1f, 30f, 0.12f, 0.2f))
    ),
    LookPreset(
        id = "studio",
        label = "Studio",
        category = "Portrait",
        recipe = PhotoEditRecipe(contrast = 0.16f, highlights = -0.12f, whites = 0.10f, blacks = -0.10f, vibrance = 0.06f, texture = -0.10f, sharpen = 0.16f, vignette = -0.16f, hsl = mapOf(HslBand.ORANGE to HslChannelShift(0f, -0.06f, 0.1f)))
    ),
    // Film
    LookPreset(
        id = "portra",
        label = "Portra",
        category = "Film",
        recipe = PhotoEditRecipe(
            exposure = 0.08f,
            highlights = -0.24f,
            shadows = 0.18f,
            temperature = 0.14f,
            tint = 0.05f,
            vibrance = 0.14f,
            saturation = -0.06f,
            hsl = mapOf(
                HslBand.ORANGE to HslChannelShift(hue = 0.04f, saturation = -0.08f, luminance = 0.14f),
                HslBand.GREEN to HslChannelShift(hue = 0.10f, saturation = -0.18f, luminance = -0.04f),
                HslBand.BLUE to HslChannelShift(hue = -0.06f, saturation = -0.10f, luminance = 0.06f)
            ),
            curves = ToneCurveSet(
                master = listOf(
                    CurveNode(0f, 0.04f),
                    CurveNode(0.25f, 0.23f),
                    CurveNode(0.75f, 0.78f),
                    CurveNode(1f, 0.96f)
                )
            ),
            grade = SplitToneGrade(shadowHue = 195f, shadowSat = 0.08f, highlightHue = 44f, highlightSat = 0.10f, balance = 0.15f),
            grain = 0.16f
        )
    ),
    LookPreset(
        id = "chrome",
        label = "Chrome",
        category = "Film",
        recipe = PhotoEditRecipe(
            contrast = 0.16f,
            highlights = -0.18f,
            shadows = -0.08f,
            temperature = -0.06f,
            vibrance = -0.06f,
            saturation = -0.18f,
            hsl = mapOf(
                HslBand.RED to HslChannelShift(hue = 0.06f, saturation = 0.08f, luminance = -0.06f),
                HslBand.GREEN to HslChannelShift(hue = 0.18f, saturation = -0.28f, luminance = -0.10f),
                HslBand.AQUA to HslChannelShift(hue = -0.08f, saturation = -0.16f, luminance = 0f),
                HslBand.BLUE to HslChannelShift(hue = -0.08f, saturation = -0.18f, luminance = -0.12f)
            ),
            curves = ToneCurveSet(
                master = listOf(
                    CurveNode(0f, 0.03f),
                    CurveNode(0.24f, 0.19f),
                    CurveNode(0.55f, 0.56f),
                    CurveNode(0.82f, 0.85f),
                    CurveNode(1f, 0.97f)
                )
            ),
            grade = SplitToneGrade(shadowHue = 205f, shadowSat = 0.14f, highlightHue = 48f, highlightSat = 0.06f, balance = -0.10f),
            clarity = 0.12f,
            grain = 0.14f
        )
    ),
    LookPreset(
        id = "kodak",
        label = "Kodak",
        category = "Film",
        recipe = PhotoEditRecipe(
            contrast = 0.22f,
            highlights = -0.15f,
            shadows = 0.10f,
            blacks = -0.12f,
            temperature = 0.16f,
            vibrance = 0.24f,
            hsl = mapOf(
                HslBand.RED to HslChannelShift(hue = -0.04f, saturation = 0.18f, luminance = -0.04f),
                HslBand.YELLOW to HslChannelShift(hue = -0.10f, saturation = 0.14f, luminance = 0.05f),
                HslBand.BLUE to HslChannelShift(hue = 0.06f, saturation = 0.12f, luminance = -0.14f)
            ),
            curves = ToneCurveSet(
                master = listOf(
                    CurveNode(0f, 0.02f),
                    CurveNode(0.22f, 0.17f),
                    CurveNode(0.78f, 0.83f),
                    CurveNode(1f, 0.98f)
                )
            ),
            grain = 0.18f
        )
    ),
    LookPreset(
        id = "velvia",
        label = "Velvia",
        category = "Film",
        recipe = PhotoEditRecipe(
            contrast = 0.28f,
            highlights = -0.12f,
            blacks = -0.14f,
            vibrance = 0.36f,
            saturation = 0.16f,
            hsl = mapOf(
                HslBand.GREEN to HslChannelShift(hue = 0.06f, saturation = 0.24f, luminance = -0.08f),
                HslBand.BLUE to HslChannelShift(hue = 0.04f, saturation = 0.26f, luminance = -0.16f),
                HslBand.MAGENTA to HslChannelShift(hue = -0.05f, saturation = 0.16f, luminance = 0f)
            ),
            clarity = 0.16f
        )
    ),
    LookPreset(
        id = "cine_800t",
        label = "Cine 800T",
        category = "Film",
        recipe = PhotoEditRecipe(
            contrast = 0.20f,
            highlights = -0.20f,
            shadows = 0.12f,
            temperature = -0.22f,
            tint = -0.04f,
            saturation = -0.08f,
            hsl = mapOf(
                HslBand.AQUA to HslChannelShift(hue = -0.08f, saturation = 0.20f, luminance = -0.04f),
                HslBand.ORANGE to HslChannelShift(hue = -0.06f, saturation = 0.14f, luminance = 0.08f)
            ),
            curves = ToneCurveSet(
                master = listOf(
                    CurveNode(0f, 0.05f),
                    CurveNode(0.25f, 0.21f),
                    CurveNode(0.75f, 0.79f),
                    CurveNode(1f, 0.95f)
                )
            ),
            grade = SplitToneGrade(shadowHue = 190f, shadowSat = 0.26f, highlightHue = 38f, highlightSat = 0.20f, balance = -0.05f),
            vignette = -0.22f,
            grain = 0.22f
        )
    ),
    LookPreset(
        id = "fresh_400",
        label = "Fresh 400",
        category = "Film",
        recipe = PhotoEditRecipe(exposure = 0.14f, contrast = 0.06f, highlights = -0.20f, shadows = 0.18f, temperature = -0.06f, vibrance = 0.12f, hsl = mapOf(HslBand.GREEN to HslChannelShift(0.16f, -0.1f, 0.1f), HslBand.AQUA to HslChannelShift(-0.1f, -0.06f, 0.08f), HslBand.BLUE to HslChannelShift(-0.14f, -0.08f, 0.12f)), grade = SplitToneGrade(170f, 0.08f, 52f, 0.06f, 0.1f), grain = 0.12f)
    ),
    LookPreset(
        id = "nineties",
        label = "90s",
        category = "Film",
        recipe = PhotoEditRecipe(contrast = 0.10f, highlights = -0.10f, saturation = 0.06f, temperature = 0.10f, grade = SplitToneGrade(262f, 0.16f, 46f, 0.14f, 0f), fade = 0.22f, vignette = -0.14f, grain = 0.26f)
    ),
    LookPreset(
        id = "instant",
        label = "Instant",
        category = "Film",
        recipe = PhotoEditRecipe(exposure = 0.10f, contrast = -0.08f, highlights = -0.22f, saturation = -0.12f, grade = SplitToneGrade(200f, 0.18f, 48f, 0.18f, 0.1f), fade = 0.34f, vignette = -0.18f, grain = 0.12f)
    ),
    // Cinema
    LookPreset(
        id = "teal_orange",
        label = "Teal & Orange",
        category = "Cinema",
        recipe = PhotoEditRecipe(contrast = 0.18f, highlights = -0.16f, shadows = 0.08f, vibrance = 0.12f, hsl = mapOf(HslBand.ORANGE to HslChannelShift(-0.04f, 0.16f, 0.04f), HslBand.AQUA to HslChannelShift(0f, 0.16f, -0.06f), HslBand.BLUE to HslChannelShift(-0.3f, 0.04f, -0.08f), HslBand.GREEN to HslChannelShift(0.24f, -0.24f, -0.06f)), grade = SplitToneGrade(188f, 0.24f, 34f, 0.18f, 0f), clarity = 0.10f)
    ),
    LookPreset(
        id = "blockbuster",
        label = "Blockbuster",
        category = "Cinema",
        recipe = PhotoEditRecipe(exposure = -0.06f, contrast = 0.28f, highlights = -0.22f, blacks = -0.16f, saturation = -0.16f, grade = SplitToneGrade(210f, 0.22f, 40f, 0.12f, -0.1f), clarity = 0.18f, vignette = -0.26f)
    ),
    LookPreset(
        id = "neon",
        label = "Neon",
        category = "Cinema",
        recipe = PhotoEditRecipe(contrast = 0.22f, highlights = -0.10f, temperature = -0.16f, tint = 0.18f, vibrance = 0.30f, hsl = mapOf(HslBand.MAGENTA to HslChannelShift(0f, 0.3f, 0.06f), HslBand.BLUE to HslChannelShift(0.08f, 0.24f, 0f), HslBand.PURPLE to HslChannelShift(0.06f, 0.24f, 0.04f)), grade = SplitToneGrade(268f, 0.24f, 318f, 0.14f, 0f))
    ),
    LookPreset(
        id = "day_night",
        label = "Moonlight",
        category = "Cinema",
        recipe = PhotoEditRecipe(exposure = -0.42f, contrast = 0.14f, highlights = -0.30f, temperature = -0.44f, saturation = -0.22f, grade = SplitToneGrade(222f, 0.3f, 206f, 0.12f, -0.1f), vignette = -0.28f)
    ),
    // Mood
    LookPreset(
        id = "golden",
        label = "Golden",
        category = "Mood",
        recipe = PhotoEditRecipe(
            exposure = 0.10f,
            highlights = -0.18f,
            shadows = 0.16f,
            temperature = 0.42f,
            tint = 0.06f,
            vibrance = 0.20f,
            grade = SplitToneGrade(shadowHue = 28f, shadowSat = 0.12f, highlightHue = 44f, highlightSat = 0.24f, balance = 0.25f),
            fade = 0.08f
        )
    ),
    LookPreset(
        id = "nordic",
        label = "Nordic",
        category = "Mood",
        recipe = PhotoEditRecipe(
            contrast = 0.14f,
            highlights = -0.22f,
            shadows = 0.14f,
            temperature = -0.26f,
            vibrance = -0.10f,
            saturation = -0.20f,
            hsl = mapOf(
                HslBand.BLUE to HslChannelShift(hue = -0.05f, saturation = 0.12f, luminance = -0.10f),
                HslBand.GREEN to HslChannelShift(hue = 0.12f, saturation = -0.30f, luminance = -0.10f)
            ),
            grade = SplitToneGrade(shadowHue = 212f, shadowSat = 0.18f, highlightHue = 200f, highlightSat = 0.08f, balance = -0.15f),
            clarity = 0.14f
        )
    ),
    LookPreset(
        id = "matte",
        label = "Matte",
        category = "Mood",
        recipe = PhotoEditRecipe(
            contrast = -0.08f,
            highlights = -0.20f,
            shadows = 0.16f,
            temperature = 0.08f,
            saturation = -0.18f,
            curves = ToneCurveSet(
                master = listOf(
                    CurveNode(0f, 0.09f),
                    CurveNode(0.28f, 0.26f),
                    CurveNode(0.75f, 0.76f),
                    CurveNode(1f, 0.92f)
                )
            ),
            fade = 0.24f
        )
    ),
    LookPreset(
        id = "forest",
        label = "Forest",
        category = "Mood",
        recipe = PhotoEditRecipe(
            contrast = 0.18f,
            highlights = -0.24f,
            shadows = 0.06f,
            blacks = -0.12f,
            temperature = -0.06f,
            vibrance = 0.12f,
            saturation = -0.10f,
            hsl = mapOf(
                HslBand.GREEN to HslChannelShift(hue = 0.14f, saturation = -0.14f, luminance = -0.22f),
                HslBand.YELLOW to HslChannelShift(hue = 0.18f, saturation = -0.20f, luminance = -0.14f)
            ),
            grade = SplitToneGrade(shadowHue = 165f, shadowSat = 0.16f, highlightHue = 45f, highlightSat = 0.10f, balance = -0.10f),
            vignette = -0.20f
        )
    ),
    LookPreset(
        id = "sunset",
        label = "Sunset",
        category = "Mood",
        recipe = PhotoEditRecipe(exposure = 0.04f, contrast = 0.10f, highlights = -0.26f, shadows = 0.12f, temperature = 0.28f, tint = 0.12f, vibrance = 0.22f, grade = SplitToneGrade(292f, 0.14f, 26f, 0.22f, 0.1f))
    ),
    LookPreset(
        id = "pastel",
        label = "Pastel",
        category = "Mood",
        recipe = PhotoEditRecipe(exposure = 0.20f, contrast = -0.22f, highlights = -0.18f, shadows = 0.26f, vibrance = 0.10f, saturation = -0.14f, clarity = -0.12f, grade = SplitToneGrade(216f, 0.1f, 336f, 0.1f, 0f), fade = 0.20f)
    ),
    LookPreset(
        id = "autumn",
        label = "Autumn",
        category = "Mood",
        recipe = PhotoEditRecipe(contrast = 0.12f, highlights = -0.20f, temperature = 0.18f, vibrance = 0.10f, hsl = mapOf(HslBand.GREEN to HslChannelShift(-0.6f, -0.12f, -0.06f), HslBand.YELLOW to HslChannelShift(-0.42f, 0.1f, -0.04f), HslBand.ORANGE to HslChannelShift(-0.1f, 0.16f, 0f)), grade = SplitToneGrade(24f, 0.1f, 42f, 0.12f, 0f))
    ),
    // Food & travel
    LookPreset(
        id = "tasty",
        label = "Tasty",
        category = "Food & travel",
        recipe = PhotoEditRecipe(exposure = 0.12f, contrast = 0.14f, highlights = -0.14f, shadows = 0.14f, temperature = 0.10f, vibrance = 0.26f, hsl = mapOf(HslBand.RED to HslChannelShift(0f, 0.14f, 0.04f), HslBand.ORANGE to HslChannelShift(0f, 0.12f, 0.06f), HslBand.YELLOW to HslChannelShift(-0.06f, 0.1f, 0.04f)), texture = 0.20f, sharpen = 0.14f)
    ),
    LookPreset(
        id = "beach",
        label = "Beach",
        category = "Food & travel",
        recipe = PhotoEditRecipe(exposure = 0.16f, contrast = 0.08f, highlights = -0.24f, shadows = 0.16f, temperature = 0.06f, vibrance = 0.22f, hsl = mapOf(HslBand.AQUA to HslChannelShift(-0.1f, 0.24f, 0.08f), HslBand.BLUE to HslChannelShift(-0.16f, 0.14f, 0.04f)))
    ),
    LookPreset(
        id = "alpine",
        label = "Alpine",
        category = "Food & travel",
        recipe = PhotoEditRecipe(contrast = 0.16f, highlights = -0.30f, shadows = 0.14f, temperature = -0.08f, vibrance = 0.24f, hsl = mapOf(HslBand.BLUE to HslChannelShift(0f, 0.16f, -0.18f), HslBand.GREEN to HslChannelShift(0.06f, 0.1f, -0.06f)), clarity = 0.20f, dehaze = 0.22f)
    ),
    // Mono
    LookPreset(
        id = "soft_mono",
        label = "Soft Mono",
        category = "Mono",
        recipe = PhotoEditRecipe(exposure = 0.08f, contrast = -0.04f, highlights = -0.18f, shadows = 0.20f, saturation = -1f, clarity = -0.14f, fade = 0.12f)
    ),
    LookPreset(
        id = "sepia",
        label = "Sepia",
        category = "Mono",
        recipe = PhotoEditRecipe(contrast = 0.08f, saturation = -1f, grade = SplitToneGrade(32f, 0.26f, 42f, 0.24f, 0f), fade = 0.10f, vignette = -0.14f)
    ),
    LookPreset(
        id = "silver_bw",
        label = "Silver B&W",
        category = "Mono",
        recipe = PhotoEditRecipe(
            contrast = 0.24f,
            highlights = -0.16f,
            shadows = 0.12f,
            whites = 0.14f,
            blacks = -0.12f,
            saturation = -1f,
            clarity = 0.20f,
            grain = 0.16f
        )
    ),
    LookPreset(
        id = "trix_noir",
        label = "Tri-X Noir",
        category = "Mono",
        recipe = PhotoEditRecipe(
            exposure = -0.08f,
            contrast = 0.44f,
            highlights = -0.10f,
            shadows = -0.16f,
            whites = 0.20f,
            blacks = -0.24f,
            saturation = -1f,
            curves = ToneCurveSet(
                master = listOf(
                    CurveNode(0f, 0.04f),
                    CurveNode(0.22f, 0.14f),
                    CurveNode(0.76f, 0.84f),
                    CurveNode(1f, 0.96f)
                )
            ),
            clarity = 0.28f,
            vignette = -0.32f,
            grain = 0.30f
        )
    ),
    LookPreset(
        id = "platinum",
        label = "Platinum",
        category = "Mono",
        recipe = PhotoEditRecipe(
            contrast = 0.18f,
            highlights = -0.18f,
            shadows = 0.18f,
            saturation = -1f,
            grade = SplitToneGrade(shadowHue = 225f, shadowSat = 0.14f, highlightHue = 38f, highlightSat = 0.16f, balance = 0.10f),
            fade = 0.10f,
            grain = 0.14f
        )
    )
)

internal fun PhotoEditRecipe.combineWithLook(look: PhotoEditRecipe, strength: Float): PhotoEditRecipe {
    val s = strength.coerceIn(0f, 1f)
    if (s <= 0.001f || look.isNeutral) return this
    if (this.isNeutral && s >= 0.999f) return look

    val mergedHsl = if (s <= 0.001f || !look.hasHslEdits) {
        hsl
    } else {
        buildMap {
            for (band in HslBand.entries) {
                val u = hsl[band]
                val l = look.hsl[band]
                val h = ((u?.hue ?: 0f) + (l?.hue ?: 0f) * s).coerceIn(-1f, 1f)
                val sat = ((u?.saturation ?: 0f) + (l?.saturation ?: 0f) * s).coerceIn(-1f, 1f)
                val lum = ((u?.luminance ?: 0f) + (l?.luminance ?: 0f) * s).coerceIn(-1f, 1f)
                val combined = HslChannelShift(h, sat, lum)
                if (!combined.isZero) put(band, combined)
            }
        }
    }

    val mergedCurves = combineToneCurves(curves, look.curves, s)
    val mergedGrade = combineGrades(grade, look.grade, s)

    return PhotoEditRecipe(
        exposure = (exposure + look.exposure * s).coerceIn(-2f, 2f),
        contrast = (contrast + look.contrast * s).coerceIn(-1f, 1f),
        highlights = (highlights + look.highlights * s).coerceIn(-1f, 1f),
        shadows = (shadows + look.shadows * s).coerceIn(-1f, 1f),
        whites = (whites + look.whites * s).coerceIn(-1f, 1f),
        blacks = (blacks + look.blacks * s).coerceIn(-1f, 1f),
        temperature = (temperature + look.temperature * s).coerceIn(-1f, 1f),
        tint = (tint + look.tint * s).coerceIn(-1f, 1f),
        vibrance = (vibrance + look.vibrance * s).coerceIn(-1f, 1f),
        saturation = (saturation + look.saturation * s).coerceIn(-1f, 1f),
        hsl = mergedHsl,
        curves = mergedCurves,
        grade = mergedGrade,
        clarity = (clarity + look.clarity * s).coerceIn(-1f, 1f),
        sharpen = (sharpen + look.sharpen * s).coerceIn(0f, 1f),
        dehaze = (dehaze + look.dehaze * s).coerceIn(-1f, 1f),
        vignette = (vignette + look.vignette * s).coerceIn(-1f, 1f),
        grain = (grain + look.grain * s).coerceIn(0f, 1f),
        fade = (fade + look.fade * s).coerceIn(0f, 1f),
        texture = (texture + look.texture * s).coerceIn(-1f, 1f),
        denoise = (denoise + look.denoise * s).coerceIn(0f, 1f)
    )
}

private fun combineToneCurves(user: ToneCurveSet, look: ToneCurveSet, strength: Float): ToneCurveSet {
    if (look.isIdentity || strength <= 0.001f) return user
    fun mergeChannel(uNodes: List<CurveNode>, lNodes: List<CurveNode>): List<CurveNode> {
        if (ToneCurveSet.isLinearCurve(lNodes)) return uNodes
        if (ToneCurveSet.isLinearCurve(uNodes)) {
            if (strength >= 0.999f) return lNodes
            return lNodes.map { node ->
                CurveNode(node.x, (node.x + (node.y - node.x) * strength).coerceIn(0f, 1f))
            }
        }
        val xs = listOf(0f, 0.2f, 0.4f, 0.6f, 0.8f, 1f)
        return xs.map { x ->
            val uVal = sampleCurveValue(uNodes, x)
            val lDelta = (sampleCurveValue(lNodes, x) - x) * strength
            CurveNode(x, (uVal + lDelta).coerceIn(0f, 1f))
        }
    }
    return ToneCurveSet(
        master = mergeChannel(user.master, look.master),
        red = mergeChannel(user.red, look.red),
        green = mergeChannel(user.green, look.green),
        blue = mergeChannel(user.blue, look.blue)
    )
}

private fun combineGrades(user: SplitToneGrade, look: SplitToneGrade, strength: Float): SplitToneGrade {
    if (look.isZero || strength <= 0.001f) return user
    val scaledLookShadow = (look.shadowSat * strength).coerceIn(0f, 1f)
    val scaledLookHighlight = (look.highlightSat * strength).coerceIn(0f, 1f)
    if (user.isZero) {
        return SplitToneGrade(
            shadowHue = look.shadowHue,
            shadowSat = scaledLookShadow,
            highlightHue = look.highlightHue,
            highlightSat = scaledLookHighlight,
            balance = look.balance
        )
    }
    fun blendHue(h1: Float, w1: Float, h2: Float, w2: Float): Float {
        val total = w1 + w2
        if (total < 0.001f) return h1
        var diff = ((h2 - h1 + 540f) % 360f) - 180f
        if (diff < -180f) diff += 360f
        return ((h1 + diff * (w2 / total)) % 360f + 360f) % 360f
    }
    return SplitToneGrade(
        shadowHue = blendHue(user.shadowHue, user.shadowSat, look.shadowHue, scaledLookShadow),
        shadowSat = (user.shadowSat + scaledLookShadow).coerceIn(0f, 1f),
        highlightHue = blendHue(user.highlightHue, user.highlightSat, look.highlightHue, scaledLookHighlight),
        highlightSat = (user.highlightSat + scaledLookHighlight).coerceIn(0f, 1f),
        balance = (user.balance + (look.balance - user.balance) * strength * 0.5f).coerceIn(-1f, 1f)
    )
}

private val editorRecipeJson = Json {
    ignoreUnknownKeys = true
    encodeDefaults = false
}

internal fun encodeRecipeJson(recipe: PhotoEditRecipe): String =
    runCatching { editorRecipeJson.encodeToString(recipe) }.getOrDefault("")

internal fun decodeRecipeJson(raw: String): PhotoEditRecipe? {
    if (raw.isBlank()) return null
    return runCatching { editorRecipeJson.decodeFromString<PhotoEditRecipe>(raw) }.getOrNull()
}

internal fun encodeCustomPresetsJson(presets: List<SavedCustomPreset>): String =
    runCatching { editorRecipeJson.encodeToString(presets) }.getOrDefault("[]")

internal fun decodeCustomPresetsJson(raw: String): List<SavedCustomPreset> {
    if (raw.isBlank()) return emptyList()
    return runCatching { editorRecipeJson.decodeFromString<List<SavedCustomPreset>>(raw) }.getOrDefault(emptyList())
}
