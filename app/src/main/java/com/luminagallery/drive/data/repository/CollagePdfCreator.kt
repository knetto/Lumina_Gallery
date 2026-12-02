package com.luminagallery.drive.data.repository

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.ImageDecoder
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RadialGradient
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.graphics.pdf.PdfDocument
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import com.luminagallery.drive.data.remote.DriveApiService
import com.luminagallery.drive.domain.model.CollageAspectRatio
import com.luminagallery.drive.domain.model.CollageCaptionFont
import com.luminagallery.drive.domain.model.MagicEditFrame
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.StoryLook
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class CollageLayoutMode(val label: String) {
    AUTO_GRID("Grid"),
    BENTO_EDITORIAL("Bento"),
    HERO_TOP("Hero"),
    POLAROID_STACK("Polaroid"),
    FILM_STRIP("35mm Film"),
    POSTCARD_HERO("Postcard"),
    SPOTLIGHT_SPLIT("Spotlight"),
    SIDE_BY_SIDE("Row"),
    VERTICAL_STACK("Strip")
}

data class CollageOptions(
    val layout: CollageLayoutMode = CollageLayoutMode.AUTO_GRID,
    val spacingPx: Int = 20,
    val cornerRadiusPx: Float = 28f,
    val backgroundColor: Int = Color.BLACK,
    val backgroundEndColor: Int? = null,
    val aspectRatio: CollageAspectRatio? = null,
    val look: StoryLook = StoryLook.NATURAL,
    val lookIntensity: Float = 1f,
    val captionText: String = "",
    val captionSubtitle: String = "",
    val captionFont: CollageCaptionFont = CollageCaptionFont.EDITORIAL_SERIF,
    val captionIsLightText: Boolean = true,
    val outputWidthPx: Int = 2048
)

data class CollageCellSpec(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val rotationDeg: Float = 0f,
    val isPolaroidCard: Boolean = false,
    val zIndex: Float = 0f
)

data class MagicEditRenderOptions(
    val look: StoryLook = StoryLook.GOLDEN,
    val intensity: Float = 0.9f,
    val frame: MagicEditFrame = MagicEditFrame.NONE,
    val showDateStamp: Boolean = true,
    val stampText: String = "",
    val outputMaxDimPx: Int = 2400
)

/**
 * Pure layout math for responsive editorial collages (shared identically between Compose
 * live previews and high-resolution Android Canvas export, and unit-tested!).
 */
object CollageLayoutMath {

    private val POLAROID_ANGLES = floatArrayOf(-4.2f, 3.8f, -2.6f, 4.4f, -3.5f, 2.9f, -4.8f, 3.1f, -2.0f)

    fun resolveCanvasHeight(
        width: Float,
        layout: CollageLayoutMode,
        aspectRatio: CollageAspectRatio?
    ): Float {
        if (aspectRatio != null) {
            return (width / aspectRatio.ratio).coerceIn(width * 0.5f, width * 1.95f)
        }
        return when (layout) {
            CollageLayoutMode.SIDE_BY_SIDE -> width * 0.62f
            CollageLayoutMode.VERTICAL_STACK -> width * 1.45f
            CollageLayoutMode.HERO_TOP -> width * 1.15f
            CollageLayoutMode.POSTCARD_HERO -> width * 1.25f
            CollageLayoutMode.FILM_STRIP -> width * 1.38f
            CollageLayoutMode.BENTO_EDITORIAL -> width * 1.22f
            CollageLayoutMode.SPOTLIGHT_SPLIT -> width * 1.20f
            CollageLayoutMode.POLAROID_STACK -> width * 1.05f
            CollageLayoutMode.AUTO_GRID -> width
        }
    }

    fun computeCells(
        count: Int,
        layout: CollageLayoutMode,
        canvasWidth: Float,
        canvasHeight: Float,
        spacing: Float,
        bottomCaptionReserve: Float = 0f
    ): List<CollageCellSpec> {
        if (count <= 0 || canvasWidth <= 2f || canvasHeight <= 2f) return emptyList()
        val usableH = (canvasHeight - bottomCaptionReserve.coerceAtLeast(0f)).coerceAtLeast(canvasHeight * 0.55f)
        val pad = spacing.coerceIn(0f, min(canvasWidth, usableH) * 0.14f)

        if (count == 1) {
            return listOf(
                CollageCellSpec(pad, pad, canvasWidth - pad, usableH - pad)
            )
        }

        return when (layout) {
            CollageLayoutMode.SIDE_BY_SIDE -> {
                val cellW = (canvasWidth - pad * (count + 1)) / count
                (0 until count).map { i ->
                    val l = pad + i * (cellW + pad)
                    CollageCellSpec(l, pad, l + cellW, usableH - pad)
                }
            }

            CollageLayoutMode.VERTICAL_STACK -> {
                val cellH = (usableH - pad * (count + 1)) / count
                (0 until count).map { i ->
                    val t = pad + i * (cellH + pad)
                    CollageCellSpec(pad, t, canvasWidth - pad, t + cellH)
                }
            }

            CollageLayoutMode.HERO_TOP -> {
                val topH = (usableH - pad * 3f) * 0.56f
                val bottomTop = pad * 2f + topH
                val bottomH = (usableH - bottomTop - pad).coerceAtLeast(4f)
                val bottomCount = count - 1
                val bottomW = (canvasWidth - pad * (bottomCount + 1)) / bottomCount
                buildList {
                    add(CollageCellSpec(pad, pad, canvasWidth - pad, pad + topH))
                    for (i in 0 until bottomCount) {
                        val l = pad + i * (bottomW + pad)
                        add(CollageCellSpec(l, bottomTop, l + bottomW, bottomTop + bottomH))
                    }
                }
            }

            CollageLayoutMode.POSTCARD_HERO -> {
                val topH = (usableH - pad * 3f) * 0.65f
                val bottomTop = pad * 2f + topH
                val bottomH = (usableH - bottomTop - pad).coerceAtLeast(4f)
                val bottomCount = count - 1
                val bottomW = (canvasWidth - pad * (bottomCount + 1)) / bottomCount
                buildList {
                    add(CollageCellSpec(pad, pad, canvasWidth - pad, pad + topH))
                    for (i in 0 until bottomCount) {
                        val l = pad + i * (bottomW + pad)
                        add(CollageCellSpec(l, bottomTop, l + bottomW, bottomTop + bottomH))
                    }
                }
            }

            CollageLayoutMode.BENTO_EDITORIAL -> {
                computeBentoCells(count, canvasWidth, usableH, pad)
            }

            CollageLayoutMode.SPOTLIGHT_SPLIT -> {
                computeSpotlightCells(count, canvasWidth, usableH, pad)
            }

            CollageLayoutMode.FILM_STRIP -> {
                val isWide = canvasWidth > usableH * 1.18f
                val rail = min(canvasWidth, usableH) * 0.105f
                if (isWide) {
                    val innerTop = rail
                    val innerBottom = usableH - rail
                    val gap = max(pad * 0.7f, canvasWidth * 0.018f)
                    val cellW = (canvasWidth - gap * (count + 1)) / count
                    (0 until count).map { i ->
                        val l = gap + i * (cellW + gap)
                        CollageCellSpec(l, innerTop, l + cellW, innerBottom)
                    }
                } else {
                    val innerLeft = rail
                    val innerRight = canvasWidth - rail
                    val gap = max(pad * 0.7f, usableH * 0.018f)
                    val cellH = (usableH - gap * (count + 1)) / count
                    (0 until count).map { i ->
                        val t = gap + i * (cellH + gap)
                        CollageCellSpec(innerLeft, t, innerRight, t + cellH)
                    }
                }
            }

            CollageLayoutMode.POLAROID_STACK -> {
                computePolaroidCells(count, canvasWidth, usableH, pad)
            }

            CollageLayoutMode.AUTO_GRID -> {
                computeAutoGridCells(count, canvasWidth, usableH, pad)
            }
        }
    }

    private fun computeAutoGridCells(
        count: Int,
        canvasWidth: Float,
        canvasHeight: Float,
        spacing: Float
    ): List<CollageCellSpec> {
        val cols = ceil(sqrt(count.toDouble())).toInt().coerceAtLeast(1)
        val rows = ceil(count.toDouble() / cols).toInt().coerceAtLeast(1)
        val cellH = (canvasHeight - spacing * (rows + 1)) / rows
        return buildList {
            var idx = 0
            for (r in 0 until rows) {
                val itemsInRow = if (r == rows - 1) count - idx else cols
                val cellW = (canvasWidth - spacing * (itemsInRow + 1)) / itemsInRow
                val top = spacing + r * (cellH + spacing)
                for (c in 0 until itemsInRow) {
                    val left = spacing + c * (cellW + spacing)
                    add(CollageCellSpec(left, top, left + cellW, top + cellH))
                    idx++
                }
            }
        }
    }

    private fun computeBentoCells(
        count: Int,
        w: Float,
        h: Float,
        p: Float
    ): List<CollageCellSpec> = when (count) {
        2 -> {
            val leftW = (w - p * 3f) * 0.60f
            val rightL = p * 2f + leftW
            listOf(
                CollageCellSpec(p, p, p + leftW, h - p),
                CollageCellSpec(rightL, p, w - p, h - p)
            )
        }
        3 -> {
            val leftW = (w - p * 3f) * 0.56f
            val rightL = p * 2f + leftW
            val halfH = (h - p * 3f) * 0.5f
            listOf(
                CollageCellSpec(p, p, p + leftW, h - p),
                CollageCellSpec(rightL, p, w - p, p + halfH),
                CollageCellSpec(rightL, p * 2f + halfH, w - p, h - p)
            )
        }
        4 -> {
            // Classic asymmetric Apple/editorial Bento: tall top-left + compact bottom-left,
            // compact top-right + tall bottom-right!
            val colW = (w - p * 3f) * 0.5f
            val rightL = p * 2f + colW
            val tallH = (h - p * 3f) * 0.59f
            val shortH = (h - p * 3f) - tallH
            listOf(
                CollageCellSpec(p, p, p + colW, p + tallH),
                CollageCellSpec(rightL, p, w - p, p + shortH),
                CollageCellSpec(p, p * 2f + tallH, p + colW, h - p),
                CollageCellSpec(rightL, p * 2f + shortH, w - p, h - p)
            )
        }
        5 -> {
            val topH = (h - p * 3f) * 0.52f
            val botTop = p * 2f + topH
            val botH = h - botTop - p
            val topLeftW = (w - p * 3f) * 0.60f
            val botCellW = (w - p * 4f) / 3f
            listOf(
                CollageCellSpec(p, p, p + topLeftW, p + topH),
                CollageCellSpec(p * 2f + topLeftW, p, w - p, p + topH),
                CollageCellSpec(p, botTop, p + botCellW, botTop + botH),
                CollageCellSpec(p * 2f + botCellW, botTop, p * 2f + botCellW * 2f, botTop + botH),
                CollageCellSpec(p * 3f + botCellW * 2f, botTop, w - p, botTop + botH)
            )
        }
        else -> {
            val topH = (h - p * 3f) * 0.44f
            val topW = (w - p * 3f) * 0.5f
            val rem = count - 2
            val lowerCells = computeAutoGridCells(rem, w, h - topH - p, p)
            buildList {
                add(CollageCellSpec(p, p, p + topW, p + topH))
                add(CollageCellSpec(p * 2f + topW, p, w - p, p + topH))
                lowerCells.forEach { cell ->
                    add(cell.copy(top = cell.top + topH + p, bottom = cell.bottom + topH + p))
                }
            }
        }
    }

    private fun computeSpotlightCells(
        count: Int,
        w: Float,
        h: Float,
        p: Float
    ): List<CollageCellSpec> = when (count) {
        2 -> {
            val topH = (h - p * 3f) * 0.64f
            listOf(
                CollageCellSpec(p, p, w - p, p + topH),
                CollageCellSpec(p, p * 2f + topH, w - p, h - p)
            )
        }
        3 -> {
            val topH = (h - p * 3f) * 0.40f
            val topW = (w - p * 3f) * 0.5f
            listOf(
                CollageCellSpec(p, p, p + topW, p + topH),
                CollageCellSpec(p * 2f + topW, p, w - p, p + topH),
                CollageCellSpec(p, p * 2f + topH, w - p, h - p)
            )
        }
        else -> {
            val rightW = (w - p * 3f) * 0.58f
            val leftW = (w - p * 3f) - rightW
            val leftCount = count - 1
            val leftCellH = (h - p * (leftCount + 1)) / leftCount
            buildList {
                add(CollageCellSpec(p * 2f + leftW, p, w - p, h - p))
                for (i in 0 until leftCount) {
                    val t = p + i * (leftCellH + p)
                    add(CollageCellSpec(p, t, p + leftW, t + leftCellH))
                }
            }
        }
    }

    private fun computePolaroidCells(
        count: Int,
        w: Float,
        h: Float,
        p: Float
    ): List<CollageCellSpec> {
        val marginX = max(w * 0.055f, p * 0.9f)
        val marginY = max(h * 0.055f, p * 0.9f)
        val innerW = (w - marginX * 2f).coerceAtLeast(10f)
        val innerH = (h - marginY * 2f).coerceAtLeast(10f)

        val baseCells = when (count) {
            2 -> listOf(
                CollageCellSpec(marginX, marginY + innerH * 0.04f, marginX + innerW * 0.54f, marginY + innerH * 0.88f),
                CollageCellSpec(marginX + innerW * 0.46f, marginY + innerH * 0.12f, w - marginX, h - marginY)
            )
            3 -> listOf(
                CollageCellSpec(marginX, marginY + innerH * 0.02f, marginX + innerW * 0.54f, marginY + innerH * 0.55f),
                CollageCellSpec(marginX + innerW * 0.46f, marginY + innerH * 0.08f, w - marginX, marginY + innerH * 0.62f),
                CollageCellSpec(marginX + innerW * 0.16f, marginY + innerH * 0.46f, marginX + innerW * 0.84f, h - marginY)
            )
            else -> {
                val cols = ceil(sqrt(count.toDouble())).toInt().coerceAtLeast(2)
                val rows = ceil(count.toDouble() / cols).toInt().coerceAtLeast(2)
                val gap = max(p * 0.7f, min(w, h) * 0.028f)
                val cellW = (innerW - gap * (cols - 1)) / cols
                val cellH = (innerH - gap * (rows - 1)) / rows
                buildList {
                    var idx = 0
                    for (r in 0 until rows) {
                        val inRow = if (r == rows - 1) count - idx else cols
                        val rowStartX = marginX + (innerW - (inRow * cellW + (inRow - 1) * gap)) * 0.5f
                        val top = marginY + r * (cellH + gap)
                        for (c in 0 until inRow) {
                            val left = rowStartX + c * (cellW + gap)
                            add(CollageCellSpec(left, top, left + cellW, top + cellH))
                            idx++
                        }
                    }
                }
            }
        }

        return baseCells.mapIndexed { idx, cell ->
            cell.copy(
                left = cell.left.coerceIn(0f, w - 4f),
                top = cell.top.coerceIn(0f, h - 4f),
                right = cell.right.coerceIn(cell.left + 4f, w),
                bottom = cell.bottom.coerceIn(cell.top + 4f, h),
                rotationDeg = POLAROID_ANGLES[idx % POLAROID_ANGLES.size],
                isPolaroidCard = true,
                zIndex = idx.toFloat()
            )
        }
    }
}

/**
 * Generates high-resolution Photo Collages, Stylized Magic Edits, and multi-page A4 PDF documents
 * directly on-device using Android's native `Canvas` and `PdfDocument` APIs (zero extra dependencies).
 */
class CollagePdfCreator(
    private val context: Context,
    private val driveApi: DriveApiService,
    private val offlineMediaManager: OfflineMediaManager
) {
    private val shareDir: File
        get() = File(context.cacheDir, CoilCacheManager.SHARE_DIR_NAME).apply {
            if (!exists()) mkdirs()
        }

    suspend fun createCollage(
        items: List<MediaItem>,
        options: CollageOptions,
        saveToGallery: Boolean
    ): Result<Uri> = withContext(Dispatchers.IO) {
        runCatching {
            val photos = items.filter { !it.isVideo }.take(9)
            require(photos.size >= 2) { "Select at least 2 photos to create a collage" }

            val bitmaps = photos.mapNotNull { decodeScaledPhoto(it, maxDim = 1500) }
            require(bitmaps.size >= 2) { "Could not decode selected photos for collage" }

            val width = options.outputWidthPx
            val height = CollageLayoutMath.resolveCanvasHeight(
                width = width.toFloat(),
                layout = options.layout,
                aspectRatio = options.aspectRatio
            ).roundToInt()

            val hasCaption = options.captionText.isNotBlank() || options.captionSubtitle.isNotBlank()
            val captionReserve = if (hasCaption) (height * 0.115f).coerceIn(140f, 260f) else 0f

            val output = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            try {
                val canvas = Canvas(output)
                drawBackdrop(canvas, width.toFloat(), height.toFloat(), options.backgroundColor, options.backgroundEndColor)

                val cells = CollageLayoutMath.computeCells(
                    count = bitmaps.size,
                    layout = options.layout,
                    canvasWidth = width.toFloat(),
                    canvasHeight = height.toFloat(),
                    spacing = options.spacingPx.toFloat(),
                    bottomCaptionReserve = captionReserve
                )

                val photoPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
                    if (options.look != StoryLook.NATURAL && options.lookIntensity > 0.01f) {
                        val cm = ColorMatrix(StoryColorMatrixMath.buildLookColorMatrixValues(options.look, options.lookIntensity))
                        colorFilter = ColorMatrixColorFilter(cm)
                    }
                }

                if (options.layout == CollageLayoutMode.FILM_STRIP) {
                    drawFilmStripSprockets(
                        canvas = canvas,
                        width = width.toFloat(),
                        usableHeight = height - captionReserve,
                        frameCount = cells.size,
                        isLightBg = !options.captionIsLightText
                    )
                }

                val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.argb(65, 0, 0, 0)
                }
                val polaroidCardPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(252, 250, 245)
                }

                cells.forEachIndexed { idx, cell ->
                    val bmp = bitmaps[idx]
                    val cardRect = RectF(cell.left, cell.top, cell.right, cell.bottom)
                    canvas.save()
                    if (cell.rotationDeg != 0f) {
                        canvas.rotate(cell.rotationDeg, cardRect.centerX(), cardRect.centerY())
                    }

                    if (cell.isPolaroidCard) {
                        val border = (min(cardRect.width(), cardRect.height()) * 0.055f).coerceIn(10f, 34f)
                        val bottomChin = border * 2.75f
                        val cardRadius = (options.cornerRadiusPx * 0.45f).coerceIn(6f, 20f)

                        // Soft physical elevation shadow
                        val shadowRect = RectF(
                            cardRect.left + 8f,
                            cardRect.top + 14f,
                            cardRect.right + 8f,
                            cardRect.bottom + 14f
                        )
                        canvas.drawRoundRect(shadowRect, cardRadius, cardRadius, shadowPaint)
                        canvas.drawRoundRect(cardRect, cardRadius, cardRadius, polaroidCardPaint)

                        val photoDst = RectF(
                            cardRect.left + border,
                            cardRect.top + border,
                            cardRect.right - border,
                            (cardRect.bottom - bottomChin).coerceAtLeast(cardRect.top + border + 12f)
                        )
                        val src = computeCenterCropRect(bmp.width, bmp.height, photoDst.width(), photoDst.height())
                        canvas.drawBitmap(bmp, src, photoDst, photoPaint)
                    } else {
                        val src = computeCenterCropRect(bmp.width, bmp.height, cardRect.width(), cardRect.height())
                        if (options.cornerRadiusPx > 0f) {
                            val clipPath = Path().apply {
                                addRoundRect(cardRect, options.cornerRadiusPx, options.cornerRadiusPx, Path.Direction.CW)
                            }
                            canvas.clipPath(clipPath)
                        }
                        canvas.drawBitmap(bmp, src, cardRect, photoPaint)
                    }
                    canvas.restore()
                }

                if (hasCaption) {
                    drawCollageCaption(
                        canvas = canvas,
                        width = width.toFloat(),
                        height = height.toFloat(),
                        captionReserve = captionReserve,
                        title = options.captionText,
                        subtitle = options.captionSubtitle,
                        font = options.captionFont,
                        isLightText = options.captionIsLightText
                    )
                }

                val filename = "Lumina_Collage_${System.currentTimeMillis()}.jpg"
                if (saveToGallery) {
                    saveBitmapToPictures(output, filename)
                } else {
                    val file = File(shareDir, filename)
                    FileOutputStream(file).use { out ->
                        output.compress(Bitmap.CompressFormat.JPEG, 94, out)
                    }
                    FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
                }
            } finally {
                output.recycle()
                bitmaps.forEach { runCatching { it.recycle() } }
            }
        }
    }

    /**
     * Renders a full-resolution Stylized Magic Edit (color grade + subtle vignette + editorial frame
     * such as Polaroid, 35mm Film with date stamp, Gallery Mat, or 21:9 Cinema) and either saves it
     * to `Pictures/LuminaGallery` or prepares a shareable FileProvider URI.
     */
    suspend fun renderMagicEdit(
        item: MediaItem,
        options: MagicEditRenderOptions,
        saveToGallery: Boolean
    ): Result<Uri> = withContext(Dispatchers.IO) {
        runCatching {
            val source = decodeScaledPhoto(item, maxDim = options.outputMaxDimPx)
                ?: throw IOException("Could not decode photo for stylized edit")
            try {
                val srcW = source.width.toFloat()
                val srcH = source.height.toFloat()

                val output: Bitmap = when (options.frame) {
                    MagicEditFrame.NONE -> {
                        val out = Bitmap.createBitmap(source.width, source.height, Bitmap.Config.ARGB_8888)
                        val canvas = Canvas(out)
                        drawGradedPhoto(canvas, source, RectF(0f, 0f, srcW, srcH), options.look, options.intensity)
                        if (options.showDateStamp && options.stampText.isNotBlank()) {
                            drawCornerQuartzStamp(canvas, srcW, srcH, options.stampText)
                        }
                        out
                    }

                    MagicEditFrame.POLAROID -> {
                        val sidePad = (min(srcW, srcH) * 0.065f).coerceAtLeast(36f)
                        val bottomChin = (sidePad * 3.1f).coerceAtLeast(150f)
                        val outW = (srcW + sidePad * 2f).roundToInt()
                        val outH = (srcH + sidePad + bottomChin).roundToInt()
                        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
                        val canvas = Canvas(out)
                        canvas.drawColor(Color.rgb(250, 247, 240))
                        val photoRect = RectF(sidePad, sidePad, sidePad + srcW, sidePad + srcH)
                        drawGradedPhoto(canvas, source, photoRect, options.look, options.intensity)
                        // Subtle inner hairline frame
                        val frameLine = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                            style = Paint.Style.STROKE
                            strokeWidth = 2f
                            color = Color.argb(28, 0, 0, 0)
                        }
                        canvas.drawRect(photoRect, frameLine)
                        if (options.showDateStamp && options.stampText.isNotBlank()) {
                            val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                                color = Color.rgb(42, 39, 36)
                                textAlign = Paint.Align.CENTER
                                textSize = (bottomChin * 0.25f).coerceIn(28f, 68f)
                                typeface = Typeface.create(Typeface.SERIF, Typeface.ITALIC)
                                letterSpacing = 0.08f
                            }
                            val textY = photoRect.bottom + bottomChin * 0.56f
                            canvas.drawText(options.stampText, outW * 0.5f, textY, textPaint)
                        }
                        out
                    }

                    MagicEditFrame.FILM_35MM -> {
                        val railH = (min(srcW, srcH) * 0.11f).coerceAtLeast(64f)
                        val sidePad = (railH * 0.42f).coerceAtLeast(24f)
                        val outW = (srcW + sidePad * 2f).roundToInt()
                        val outH = (srcH + railH * 2f).roundToInt()
                        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
                        val canvas = Canvas(out)
                        canvas.drawColor(Color.rgb(15, 15, 17))
                        val photoRect = RectF(sidePad, railH, sidePad + srcW, railH + srcH)
                        drawGradedPhoto(canvas, source, photoRect, options.look, options.intensity)

                        // Top & bottom 35mm sprocket perforations
                        val holePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(36, 36, 40) }
                        val holeW = railH * 0.44f
                        val holeH = railH * 0.46f
                        val holeCount = (outW / (holeW * 2.1f)).toInt().coerceIn(5, 16)
                        val step = outW.toFloat() / holeCount
                        for (i in 0 until holeCount) {
                            val cx = step * (i + 0.5f)
                            canvas.drawRoundRect(
                                RectF(cx - holeW * 0.5f, railH * 0.26f, cx + holeW * 0.5f, railH * 0.26f + holeH),
                                holeW * 0.2f, holeW * 0.2f, holePaint
                            )
                            canvas.drawRoundRect(
                                RectF(cx - holeW * 0.5f, outH - railH * 0.74f, cx + holeW * 0.5f, outH - railH * 0.74f + holeH),
                                holeW * 0.2f, holeW * 0.2f, holePaint
                            )
                        }

                        // Film edge markings & quartz amber date stamp
                        val markPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                            color = Color.argb(190, 245, 178, 86)
                            textSize = (railH * 0.24f).coerceIn(18f, 38f)
                            typeface = Typeface.MONOSPACE
                            letterSpacing = 0.14f
                        }
                        canvas.drawText("LUMINA 400", sidePad, railH * 0.20f + markPaint.textSize * 0.5f, markPaint)
                        if (options.showDateStamp && options.stampText.isNotBlank()) {
                            drawCornerQuartzStamp(canvas, photoRect.right, photoRect.bottom, options.stampText)
                        }
                        out
                    }

                    MagicEditFrame.GALLERY_MAT -> {
                        val mat = (min(srcW, srcH) * 0.11f).coerceAtLeast(64f)
                        val bottomExtra = mat * 0.55f
                        val outW = (srcW + mat * 2f).roundToInt()
                        val outH = (srcH + mat * 2f + bottomExtra).roundToInt()
                        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
                        val canvas = Canvas(out)
                        canvas.drawColor(Color.rgb(246, 244, 240))
                        val photoRect = RectF(mat, mat, mat + srcW, mat + srcH)
                        // Subtle recessed bevel shadow
                        val bevel = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                            color = Color.argb(38, 0, 0, 0)
                        }
                        canvas.drawRect(
                            RectF(photoRect.left - 3f, photoRect.top - 3f, photoRect.right + 4f, photoRect.bottom + 5f),
                            bevel
                        )
                        drawGradedPhoto(canvas, source, photoRect, options.look, options.intensity)
                        if (options.showDateStamp && options.stampText.isNotBlank()) {
                            val plaquePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                                color = Color.rgb(92, 92, 98)
                                textAlign = Paint.Align.CENTER
                                textSize = (mat * 0.22f).coerceIn(22f, 46f)
                                typeface = Typeface.create(Typeface.SERIF, Typeface.NORMAL)
                                letterSpacing = 0.16f
                            }
                            canvas.drawText(
                                options.stampText,
                                outW * 0.5f,
                                photoRect.bottom + (mat + bottomExtra) * 0.56f,
                                plaquePaint
                            )
                        }
                        out
                    }

                    MagicEditFrame.CINEMA_WIDE -> {
                        val outW = source.width
                        val outH = source.height
                        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
                        val canvas = Canvas(out)
                        drawGradedPhoto(canvas, source, RectF(0f, 0f, srcW, srcH), options.look, options.intensity)
                        val barH = (srcH * 0.115f).coerceAtLeast(48f)
                        val barPaint = Paint().apply { color = Color.BLACK }
                        canvas.drawRect(0f, 0f, srcW, barH, barPaint)
                        canvas.drawRect(0f, srcH - barH, srcW, srcH, barPaint)
                        if (options.showDateStamp && options.stampText.isNotBlank()) {
                            val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                                color = Color.argb(210, 245, 245, 247)
                                textAlign = Paint.Align.CENTER
                                textSize = (barH * 0.30f).coerceIn(22f, 48f)
                                typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
                                letterSpacing = 0.24f
                            }
                            canvas.drawText(
                                options.stampText,
                                srcW * 0.5f,
                                srcH - barH * 0.42f,
                                subPaint
                            )
                        }
                        out
                    }
                }

                try {
                    val filename = "Lumina_Edit_${options.look.name.lowercase()}_${System.currentTimeMillis()}.jpg"
                    if (saveToGallery) {
                        saveBitmapToPictures(output, filename)
                    } else {
                        val file = File(shareDir, filename)
                        FileOutputStream(file).use { outStream ->
                            output.compress(Bitmap.CompressFormat.JPEG, 95, outStream)
                        }
                        FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
                    }
                } finally {
                    output.recycle()
                }
            } finally {
                runCatching { source.recycle() }
            }
        }
    }

    private fun drawGradedPhoto(
        canvas: Canvas,
        source: Bitmap,
        dst: RectF,
        look: StoryLook,
        intensity: Float
    ) {
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
            if (look != StoryLook.NATURAL && intensity > 0.01f) {
                val cm = ColorMatrix(StoryColorMatrixMath.buildLookColorMatrixValues(look, intensity))
                colorFilter = ColorMatrixColorFilter(cm)
            }
        }
        canvas.drawBitmap(source, null, dst, paint)

        // Subtle photographic vignette for moody/film/golden styles
        val vignetteAlpha = when (look) {
            StoryLook.CINEMA -> (88 * intensity).roundToInt()
            StoryLook.NOIR -> (105 * intensity).roundToInt()
            StoryLook.FILM_35MM, StoryLook.GOLDEN -> (58 * intensity).roundToInt()
            StoryLook.MOODY_COOL -> (72 * intensity).roundToInt()
            else -> 0
        }.coerceIn(0, 120)

        if (vignetteAlpha > 4) {
            val radius = max(dst.width(), dst.height()) * 0.72f
            val vigPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                shader = RadialGradient(
                    dst.centerX(),
                    dst.centerY(),
                    radius.coerceAtLeast(10f),
                    intArrayOf(Color.TRANSPARENT, Color.TRANSPARENT, Color.argb(vignetteAlpha, 0, 0, 0)),
                    floatArrayOf(0f, 0.56f, 1f),
                    Shader.TileMode.CLAMP
                )
            }
            canvas.drawRect(dst, vigPaint)
        }
    }

    private fun drawCornerQuartzStamp(canvas: Canvas, rightEdge: Float, bottomEdge: Float, text: String) {
        val size = (min(rightEdge, bottomEdge) * 0.028f).coerceIn(22f, 54f)
        val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(140, 255, 110, 30)
            textAlign = Paint.Align.RIGHT
            textSize = size
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            letterSpacing = 0.08f
        }
        val mainPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(235, 255, 186, 92)
            textAlign = Paint.Align.RIGHT
            textSize = size
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            letterSpacing = 0.08f
        }
        val margin = size * 1.15f
        canvas.drawText(text, rightEdge - margin + 1.5f, bottomEdge - margin + 1.5f, glowPaint)
        canvas.drawText(text, rightEdge - margin, bottomEdge - margin, mainPaint)
    }

    private fun drawBackdrop(
        canvas: Canvas,
        width: Float,
        height: Float,
        startColor: Int,
        endColor: Int?
    ) {
        if (endColor == null || endColor == startColor) {
            canvas.drawColor(startColor)
            return
        }
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                0f, 0f, width * 0.35f, height,
                startColor, endColor,
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(0f, 0f, width, height, bgPaint)
    }

    private fun drawFilmStripSprockets(
        canvas: Canvas,
        width: Float,
        usableHeight: Float,
        frameCount: Int,
        isLightBg: Boolean
    ) {
        val isWide = width > usableHeight * 1.18f
        val rail = min(width, usableHeight) * 0.105f
        val holeColor = if (isLightBg) Color.argb(46, 0, 0, 0) else Color.argb(72, 255, 255, 255)
        val holePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = holeColor }
        val markPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = if (isLightBg) Color.argb(120, 120, 80, 30) else Color.argb(165, 245, 184, 96)
            textSize = (rail * 0.20f).coerceIn(18f, 34f)
            typeface = Typeface.MONOSPACE
            textAlign = Paint.Align.CENTER
        }

        if (isWide) {
            val holeW = rail * 0.42f
            val holeH = rail * 0.46f
            val count = (width / (holeW * 2.2f)).toInt().coerceIn(6, 18)
            val step = width / count
            for (i in 0 until count) {
                val cx = step * (i + 0.5f)
                canvas.drawRoundRect(
                    RectF(cx - holeW * 0.5f, rail * 0.26f, cx + holeW * 0.5f, rail * 0.26f + holeH),
                    holeW * 0.2f, holeW * 0.2f, holePaint
                )
                canvas.drawRoundRect(
                    RectF(cx - holeW * 0.5f, usableHeight - rail * 0.74f, cx + holeW * 0.5f, usableHeight - rail * 0.74f + holeH),
                    holeW * 0.2f, holeW * 0.2f, holePaint
                )
            }
        } else {
            val holeW = rail * 0.46f
            val holeH = rail * 0.40f
            val count = (usableHeight / (holeH * 2.3f)).toInt().coerceIn(6, 20)
            val step = usableHeight / count
            for (i in 0 until count) {
                val cy = step * (i + 0.5f)
                canvas.drawRoundRect(
                    RectF(rail * 0.27f, cy - holeH * 0.5f, rail * 0.27f + holeW, cy + holeH * 0.5f),
                    holeW * 0.2f, holeW * 0.2f, holePaint
                )
                canvas.drawRoundRect(
                    RectF(width - rail * 0.73f, cy - holeH * 0.5f, width - rail * 0.73f + holeW, cy + holeH * 0.5f),
                    holeW * 0.2f, holeW * 0.2f, holePaint
                )
            }
            // Subtle frame index markers on right rail
            val perFrame = usableHeight / frameCount.coerceAtLeast(1)
            for (f in 0 until frameCount) {
                val y = perFrame * (f + 0.5f)
                canvas.drawText("${f + 1}A", width - rail * 0.5f, y, markPaint)
            }
        }
    }

    private fun drawCollageCaption(
        canvas: Canvas,
        width: Float,
        height: Float,
        captionReserve: Float,
        title: String,
        subtitle: String,
        font: CollageCaptionFont,
        isLightText: Boolean
    ) {
        val primaryColor = if (isLightText) Color.rgb(248, 248, 252) else Color.rgb(24, 24, 28)
        val secondaryColor = if (isLightText) Color.argb(180, 232, 232, 240) else Color.argb(165, 52, 52, 60)

        val typeface = when (font) {
            CollageCaptionFont.EDITORIAL_SERIF -> Typeface.create(Typeface.SERIF, Typeface.BOLD)
            CollageCaptionFont.MODERN_SANS -> Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            CollageCaptionFont.FILM_MONO -> Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        }
        val titlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = primaryColor
            textAlign = Paint.Align.CENTER
            textSize = (captionReserve * 0.28f).coerceIn(36f, 72f)
            this.typeface = typeface
            letterSpacing = if (font == CollageCaptionFont.FILM_MONO) 0.14f else 0.04f
        }
        val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = secondaryColor
            textAlign = Paint.Align.CENTER
            textSize = (captionReserve * 0.155f).coerceIn(22f, 38f)
            this.typeface = if (font == CollageCaptionFont.FILM_MONO) Typeface.MONOSPACE else Typeface.SANS_SERIF
            letterSpacing = 0.14f
        }

        val bandTop = height - captionReserve
        if (title.isNotBlank() && subtitle.isNotBlank()) {
            canvas.drawText(title, width * 0.5f, bandTop + captionReserve * 0.47f, titlePaint)
            canvas.drawText(subtitle.uppercase(), width * 0.5f, bandTop + captionReserve * 0.76f, subPaint)
        } else if (title.isNotBlank()) {
            canvas.drawText(title, width * 0.5f, bandTop + captionReserve * 0.58f, titlePaint)
        } else if (subtitle.isNotBlank()) {
            canvas.drawText(subtitle.uppercase(), width * 0.5f, bandTop + captionReserve * 0.58f, subPaint)
        }
    }

    suspend fun createPdf(
        items: List<MediaItem>,
        documentTitle: String,
        saveToDocuments: Boolean
    ): Result<Uri> = withContext(Dispatchers.IO) {
        runCatching {
            val photos = items.filter { !it.isVideo }.take(40)
            require(photos.isNotEmpty()) { "Select at least 1 photo to create a PDF" }

            val pdf = PdfDocument()
            // A4 at 150 DPI (1240 x 1754 pt) — crisp print & screen quality with compact file size
            val pageW = 1240
            val pageH = 1754
            val margin = 56f
            val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
            var pagesWritten = 0

            try {
                photos.forEachIndexed { idx, item ->
                    val bmp = decodeScaledPhoto(item, maxDim = 1800) ?: return@forEachIndexed
                    try {
                        val pageInfo = PdfDocument.PageInfo.Builder(pageW, pageH, idx + 1).create()
                        val page = pdf.startPage(pageInfo)
                        val canvas = page.canvas
                        canvas.drawColor(Color.WHITE)

                        val availW = pageW - margin * 2f
                        val availH = pageH - margin * 2f
                        val scale = min(availW / bmp.width.toFloat(), availH / bmp.height.toFloat())
                        val drawW = bmp.width * scale
                        val drawH = bmp.height * scale
                        val left = (pageW - drawW) / 2f
                        val top = (pageH - drawH) / 2f
                        canvas.drawBitmap(bmp, null, RectF(left, top, left + drawW, top + drawH), paint)
                        pdf.finishPage(page)
                        pagesWritten++
                    } finally {
                        bmp.recycle()
                    }
                }
                require(pagesWritten > 0) { "Unable to decode any selected photos for PDF" }

                val cleanTitle = documentTitle.trim()
                    .replace(Regex("[\\\\/:*?\"<>|]"), "_")
                    .ifBlank { "Lumina_Photos_${System.currentTimeMillis()}" }
                val filename = if (cleanTitle.endsWith(".pdf", ignoreCase = true)) cleanTitle else "$cleanTitle.pdf"

                if (saveToDocuments && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    val values = ContentValues().apply {
                        put(MediaStore.MediaColumns.DISPLAY_NAME, filename)
                        put(MediaStore.MediaColumns.MIME_TYPE, "application/pdf")
                        put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_DOCUMENTS}/LuminaGallery")
                        put(MediaStore.MediaColumns.IS_PENDING, 1)
                    }
                    val uri = context.contentResolver.insert(MediaStore.Files.getContentUri("external"), values)
                        ?: throw IOException("Could not create PDF in Documents/LuminaGallery")
                    try {
                        context.contentResolver.openOutputStream(uri)?.use { out ->
                            pdf.writeTo(out)
                        } ?: throw IOException("Unable to write PDF output")
                        context.contentResolver.update(
                            uri,
                            ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) },
                            null,
                            null
                        )
                        uri
                    } catch (e: Exception) {
                        context.contentResolver.delete(uri, null, null)
                        throw e
                    }
                } else {
                    val file = File(shareDir, filename)
                    FileOutputStream(file).use { out -> pdf.writeTo(out) }
                    FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
                }
            } finally {
                pdf.close()
            }
        }
    }

    private fun saveBitmapToPictures(bitmap: Bitmap, filename: String): Uri {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, filename)
            put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/LuminaGallery")
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("Could not save image to Pictures")
        try {
            resolver.openOutputStream(uri)?.use { out ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 94, out)
            } ?: throw IOException("Unable to write image")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                resolver.update(
                    uri,
                    ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) },
                    null,
                    null
                )
            }
            return uri
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
    }

    private fun computeCenterCropRect(srcW: Int, srcH: Int, dstW: Float, dstH: Float): Rect {
        val srcAspect = srcW.toFloat() / srcH.toFloat()
        val dstAspect = dstW / dstH
        return if (srcAspect > dstAspect) {
            val cropW = (srcH * dstAspect).toInt().coerceIn(1, srcW)
            val left = (srcW - cropW) / 2
            Rect(left, 0, left + cropW, srcH)
        } else {
            val cropH = (srcW / dstAspect).toInt().coerceIn(1, srcH)
            val top = (srcH - cropH) / 2
            Rect(0, top, srcW, top + cropH)
        }
    }

    private suspend fun decodeScaledPhoto(item: MediaItem, maxDim: Int): Bitmap? {
        if (item.isLocal && !item.localContentUri.isNullOrBlank()) {
            val uri = Uri.parse(item.localContentUri)
            return runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    val src = ImageDecoder.createSource(context.contentResolver, uri)
                    ImageDecoder.decodeBitmap(src) { dec, info, _ ->
                        dec.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                        val m = maxOf(info.size.width, info.size.height)
                        if (m > maxDim) {
                            val s = maxDim.toFloat() / m
                            dec.setTargetSize(
                                (info.size.width * s).toInt().coerceAtLeast(1),
                                (info.size.height * s).toInt().coerceAtLeast(1)
                            )
                        }
                    }
                } else {
                    context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
                }
            }.getOrNull()
        }

        val offlinePath = offlineMediaManager.getOfflineFilePath(item.id)
        if (!offlinePath.isNullOrBlank()) {
            val f = File(offlinePath)
            if (f.exists()) return decodeFileScaled(f, maxDim)
        }

        val tmp = File(context.cacheDir, "collage_tmp_${item.id.take(10)}_${System.currentTimeMillis()}.jpg")
        return try {
            driveApi.downloadFile(item.id).use { body ->
                tmp.outputStream().use { out -> body.byteStream().copyTo(out) }
            }
            decodeFileScaled(tmp, maxDim)
        } finally {
            runCatching { tmp.delete() }
        }
    }

    private fun decodeFileScaled(file: File, maxDim: Int): Bitmap? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val src = ImageDecoder.createSource(file)
            ImageDecoder.decodeBitmap(src) { dec, info, _ ->
                dec.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val m = maxOf(info.size.width, info.size.height)
                if (m > maxDim) {
                    val s = maxDim.toFloat() / m
                    dec.setTargetSize(
                        (info.size.width * s).toInt().coerceAtLeast(1),
                        (info.size.height * s).toInt().coerceAtLeast(1)
                    )
                }
            }
        } else {
            BitmapFactory.decodeFile(file.absolutePath)
        }
    }.getOrNull()
}
