package com.luminagallery.drive.ui.screens.editor

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.provider.OpenableColumns
import androidx.annotation.OptIn
import androidx.core.net.toUri
import androidx.media3.common.C
import androidx.media3.common.Effect
import androidx.media3.common.MediaItem
import androidx.media3.common.MimeTypes
import androidx.media3.common.SpeedParameters
import androidx.media3.common.audio.AudioProcessor
import androidx.media3.common.audio.DefaultGainProvider
import androidx.media3.common.audio.GainProcessor
import androidx.media3.common.audio.SpeedProvider
import androidx.media3.common.util.ExperimentalApi
import androidx.media3.common.util.GlUtil
import androidx.media3.common.util.Size
import androidx.media3.common.util.UnstableApi
import androidx.media3.effect.BitmapOverlay
import androidx.media3.effect.ColorLut
import androidx.media3.effect.FrameDropEffect
import androidx.media3.effect.MatrixTransformation
import androidx.media3.effect.OverlayEffect
import androidx.media3.exoplayer.DefaultRenderersFactory
import androidx.media3.exoplayer.Renderer
import androidx.media3.exoplayer.mediacodec.MediaCodecSelector
import androidx.media3.exoplayer.video.MediaCodecVideoRenderer
import androidx.media3.exoplayer.video.PlaybackVideoGraphWrapper
import androidx.media3.exoplayer.video.VideoFrameReleaseControl
import androidx.media3.exoplayer.video.VideoRendererEventListener
import androidx.media3.transformer.Composition
import androidx.media3.transformer.DefaultEncoderFactory
import androidx.media3.transformer.EditedMediaItem
import androidx.media3.transformer.EditedMediaItemSequence
import androidx.media3.transformer.Effects
import androidx.media3.transformer.ExportException
import androidx.media3.transformer.ExportResult
import androidx.media3.transformer.ProgressHolder
import androidx.media3.transformer.Transformer
import androidx.media3.transformer.VideoEncoderSettings
import com.luminagallery.drive.data.remote.DriveApiService
import com.luminagallery.drive.data.repository.OfflineMediaManager
import com.luminagallery.drive.data.repository.VideoTrimmer
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

internal data class VideoSource(
    val uri: Uri,
    val name: String,
    val size: FrameSize,
    val durationMs: Long,
    val bitrate: Int,
    val fps: Float,
    val hasAudio: Boolean,
    /** Downloaded only for this edit, so it goes away with the editor. */
    val temporary: File? = null
)

/** Colour table that can be swapped while the video is on screen, without rebuilding the pipeline. */
@OptIn(UnstableApi::class)
internal class LiveColorTable(recipe: PhotoEditRecipe = PhotoEditRecipe()) : ColorLut {
    @Volatile private var table: Bitmap = bitmapOf(recipe)
    private var uploaded: Bitmap? = null
    private var texture = NO_TEXTURE

    fun set(recipe: PhotoEditRecipe) {
        table = bitmapOf(recipe)
    }

    // Both run on the video graph's OpenGL thread.
    override fun getLutTextureId(presentationTimeUs: Long): Int {
        val wanted = table
        if (texture == NO_TEXTURE || uploaded !== wanted) {
            val next = GlUtil.createTexture(wanted)
            if (texture != NO_TEXTURE) GlUtil.deleteTexture(texture)
            texture = next
            uploaded = wanted
        }
        return texture
    }

    override fun getLength(presentationTimeUs: Long): Int = COLOR_TABLE_SIZE

    override fun release() {
        if (texture != NO_TEXTURE) GlUtil.deleteTexture(texture)
        texture = NO_TEXTURE
        uploaded = null
    }

    private companion object {
        const val NO_TEXTURE = -1
        fun bitmapOf(recipe: PhotoEditRecipe): Bitmap = Bitmap.createBitmap(
            buildColorTable(recipe), COLOR_TABLE_SIZE, COLOR_TABLE_SIZE * COLOR_TABLE_SIZE, Bitmap.Config.ARGB_8888
        )
    }
}

/** Turn, mirror, straighten, crop and resize in a single pass, so the picture is sampled once. */
@OptIn(UnstableApi::class)
internal class VideoFrameTransform(private val edits: VideoEdits, private val maxShortSide: Int?) : MatrixTransformation {
    private val matrix = Matrix()

    override fun configure(inputWidth: Int, inputHeight: Int): Size {
        val source = FrameSize(inputWidth, inputHeight)
        matrix.setValues(VideoGeometry.toDeviceMatrix(source, edits))
        val out = VideoGeometry.output(source, edits, maxShortSide)
        return Size(out.width, out.height)
    }

    override fun getMatrix(presentationTimeUs: Long): Matrix = matrix
}

/**
 * Darkening or lightening towards the edges, as see-through black or white. The same curve as on
 * photos. Small, because a soft gradient can be stretched without anyone noticing.
 */
internal fun vignetteLayer(amount: Float, width: Int, height: Int): Bitmap? {
    if (abs(amount) <= 0.005f || width <= 0 || height <= 0) return null
    val scale = 192f / max(width, height)
    val w = (width * scale).roundToInt().coerceAtLeast(2)
    val h = (height * scale).roundToInt().coerceAtLeast(2)
    val pixels = IntArray(w * h) { i ->
        val nx = (i % w + 0.5f) / w * 2f - 1f
        val ny = (i / w + 0.5f) / h * 2f - 1f
        val t = ((hypot(nx, ny) - 0.55f) / 0.87f).coerceIn(0f, 1f)
        val falloff = t * t * (3f - 2f * t)
        val alpha = if (amount < 0f) min(0.85f, -amount * 0.72f * falloff) else amount * 0.55f * falloff
        ((alpha * 255f).roundToInt() shl 24) or if (amount < 0f) 0 else 0xFFFFFF
    }
    return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
}

/** Draws the vignette and everything drawn by hand over a finished frame. */
internal fun paintVideoOverlay(canvas: Canvas, width: Int, height: Int, edits: VideoEdits, vignette: Float) {
    vignetteLayer(vignette, width, height)?.let {
        canvas.drawBitmap(it, null, RectF(0f, 0f, width.toFloat(), height.toFloat()), Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG))
        it.recycle()
    }
    if (edits.markup.isEmpty()) return
    val fullW = width / (edits.crop.right - edits.crop.left)
    val fullH = height / (edits.crop.bottom - edits.crop.top)
    canvas.save()
    canvas.translate(-edits.crop.left * fullW, -edits.crop.top * fullH)
    MarkupPainter.draw(canvas, edits.markup, fullW, fullH)
    canvas.restore()
}

/** One picture on top of every frame. Painted once the real frame size is known, so it always fits. */
@OptIn(UnstableApi::class)
private class FrameOverlay(private val edits: VideoEdits, private val vignette: Float) : BitmapOverlay() {
    private var picture: Bitmap? = null

    override fun configure(videoSize: Size) {
        super.configure(videoSize)
        picture = Bitmap.createBitmap(videoSize.width, videoSize.height, Bitmap.Config.ARGB_8888).also {
            paintVideoOverlay(Canvas(it), it.width, it.height, edits, vignette)
        }
    }

    override fun getBitmap(presentationTimeUs: Long): Bitmap = checkNotNull(picture)
}

/** Preview renderers: HDR is shown as SDR like it will be saved, and a paused frame can be redrawn. */
@OptIn(UnstableApi::class)
internal class EditorRenderersFactory(context: Context) : DefaultRenderersFactory(context) {
    init {
        setEnableDecoderFallback(true)
    }

    override fun buildVideoRenderers(
        context: Context,
        extensionRendererMode: Int,
        mediaCodecSelector: MediaCodecSelector,
        enableDecoderFallback: Boolean,
        eventHandler: Handler,
        eventListener: VideoRendererEventListener,
        allowedVideoJoiningTimeMs: Long,
        out: ArrayList<Renderer>
    ) {
        val builder = MediaCodecVideoRenderer.Builder(context)
            .setCodecAdapterFactory(codecAdapterFactory)
            .setMediaCodecSelector(mediaCodecSelector)
            .setAllowedJoiningTimeMs(allowedVideoJoiningTimeMs)
            .setEnableDecoderFallback(enableDecoderFallback)
            .setEventHandler(eventHandler)
            .setEventListener(eventListener)
            .setMaxDroppedFramesToNotify(MAX_DROPPED_VIDEO_FRAME_COUNT_TO_NOTIFY)
        out.add(PreviewRenderer(builder))
    }

    private class PreviewRenderer(builder: Builder) : MediaCodecVideoRenderer(builder) {
        override fun createPlaybackVideoGraphWrapper(
            context: Context,
            videoFrameReleaseControl: VideoFrameReleaseControl
        ): PlaybackVideoGraphWrapper =
            PlaybackVideoGraphWrapper.Builder(context, videoFrameReleaseControl)
                .setEnablePlaylistMode(true)
                .setEnableReplayableCache(true)
                .setClock(clock)
                .build()
                .apply { setRequestOpenGlToneMapping(true) }
    }
}

@OptIn(UnstableApi::class)
internal class VideoEditEngine(
    private val context: Context,
    private val driveApi: DriveApiService,
    private val offline: OfflineMediaManager,
    private val trimmer: VideoTrimmer
) {
    /** Finds the file, fetching it first when it only lives in Drive. */
    suspend fun open(itemId: String, sourceUri: String, name: String, onDownload: (Float?) -> Unit): VideoSource =
        withContext(Dispatchers.IO) {
            context.cacheDir.listFiles { f -> f.name.startsWith(TEMP_PREFIX) }?.forEach { it.delete() }
            val saved = offline.getOfflineFilePath(itemId)?.let(::File)?.takeIf { it.exists() }
            when {
                saved != null -> describe(Uri.fromFile(saved), name, null)
                sourceUri.isNotBlank() -> describe(sourceUri.toUri(), name, null)
                else -> {
                    val file = download(itemId, onDownload)
                    try {
                        describe(Uri.fromFile(file), name, file)
                    } catch (e: Exception) {
                        file.delete()
                        throw e
                    }
                }
            }
        }

    private suspend fun download(itemId: String, onDownload: (Float?) -> Unit): File {
        onDownload(null)
        val file = File(context.cacheDir, "${TEMP_PREFIX}src_${System.currentTimeMillis()}")
        try {
            driveApi.downloadFile(itemId).use { body ->
                val total = body.contentLength()
                // Room for the download and for the finished copy next to it.
                if (total > 0 && context.cacheDir.usableSpace < total * 2) throw IOException("Not enough free space to edit this video")
                file.outputStream().use { out ->
                    val input = body.byteStream()
                    val buffer = ByteArray(256 * 1024)
                    var done = 0L
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val read = input.read(buffer)
                        if (read < 0) break
                        out.write(buffer, 0, read)
                        done += read
                        if (total > 0) onDownload(done.toFloat() / total)
                    }
                }
            }
            return file
        } catch (e: Exception) {
            file.delete()
            throw e
        }
    }

    private fun describe(uri: Uri, name: String, temporary: File?): VideoSource = withRetriever(uri) { r ->
        fun number(key: Int) = r.extractMetadata(key)?.toFloatOrNull()
        val w = number(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toInt() ?: 0
        val h = number(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toInt() ?: 0
        val duration = number(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0L
        if (w <= 0 || h <= 0 || duration <= 0L) throw IOException("This video can't be edited on this device")
        val sideways = (number(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toInt() ?: 0) % 180 != 0
        val frames = if (Build.VERSION.SDK_INT >= 28) number(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT) else null
        VideoSource(
            uri = uri,
            name = name,
            size = if (sideways) FrameSize(h, w) else FrameSize(w, h),
            durationMs = duration,
            bitrate = number(MediaMetadataRetriever.METADATA_KEY_BITRATE)?.toInt() ?: 0,
            fps = frames?.let { it * 1000f / duration } ?: 30f,
            hasAudio = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_AUDIO) != null,
            temporary = temporary
        )
    }

    /** Small frames for the filmstrip, handed over one by one so the strip fills in right away. */
    suspend fun filmstrip(source: VideoSource, count: Int, heightPx: Int, onFrame: (Int, Bitmap) -> Unit) =
        withContext(Dispatchers.IO) {
            val width = (heightPx.toFloat() * source.size.width / source.size.height).toInt().coerceAtLeast(1)
            withRetriever(source.uri) { r ->
                for (i in 0 until count) {
                    ensureActive()
                    val atUs = source.durationMs * 1000L * (2 * i + 1) / (2 * count)
                    val frame = runCatching { grab(r, atUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC, width, heightPx) }.getOrNull()
                        ?: continue
                    withContext(Dispatchers.Main) { onFrame(i, frame) }
                }
            }
        }

    private fun grab(r: MediaMetadataRetriever, atUs: Long, option: Int, w: Int, h: Int): Bitmap? =
        if (Build.VERSION.SDK_INT >= 27) r.getScaledFrameAtTime(atUs, option, w, h)
        else r.getFrameAtTime(atUs, option)?.let { full ->
            Bitmap.createScaledBitmap(full, w, h, true).also { if (it !== full) full.recycle() }
        }

    /** Saves what is on screen as a photo, in the resolution of the video. */
    suspend fun savePhoto(source: VideoSource, atMs: Long, edits: VideoEdits, color: PhotoEditRecipe): String =
        withContext(Dispatchers.IO) {
            val frame = withRetriever(source.uri) { r ->
                r.getFrameAtTime(atMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
            } ?: throw IOException("Couldn't read this frame")
            ensureActive()
            val size = FrameSize(frame.width, frame.height)
            val out = VideoGeometry.output(size, edits)
            val shaped = Bitmap.createBitmap(out.width, out.height, Bitmap.Config.ARGB_8888)
            Canvas(shaped).drawBitmap(
                frame,
                Matrix().apply { setValues(VideoGeometry.toPixelMatrix(size, edits, out)) },
                Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
            )
            frame.recycle()
            val finished = if (color.isNeutral) shaped else PhotoColorEngine.renderBitmap(shaped, color, owned = true).first
            try {
                if (edits.markup.isNotEmpty()) paintVideoOverlay(Canvas(finished), finished.width, finished.height, edits, vignette = 0f)
                val name = "${stem(source)}_frame_${System.currentTimeMillis() % 100000}.jpg"
                saveBitmapToMediaStore(context, finished, name, OriginalExifSnapshot())
                name
            } finally {
                finished.recycle()
                if (shaped !== finished) shaped.recycle()
            }
        }

    suspend fun save(
        source: VideoSource,
        edits: VideoEdits,
        color: PhotoEditRecipe,
        quality: VideoQuality,
        plan: VideoSavePlan,
        onProgress: (Float?) -> Unit
    ): String {
        if (plan.copiesStream) {
            onProgress(null)
            val copied = trimmer.trimAndSaveCopy(
                source.uri, source.name, edits.kept.first().from, edits.kept.first().to, keepAudio = edits.volume > 0.005f
            )
            copied.onSuccess { return it }
            // Some codecs can't be copied into a new file. Encoding again still works for those.
            currentCoroutineContext().ensureActive()
        }
        val file = File(context.cacheDir, "${TEMP_PREFIX}out_${System.currentTimeMillis()}.mp4")
        try {
            encode(source, edits, color, quality, plan, file, onProgress)
            onProgress(1f)
            return withContext(Dispatchers.IO) {
                val name = "${stem(source)}_edited_${System.currentTimeMillis() % 100000}.mp4"
                trimmer.publish(file, name, "video/mp4")
                name
            }
        } finally {
            withContext(kotlinx.coroutines.NonCancellable + Dispatchers.IO) { file.delete() }
        }
    }

    @OptIn(ExperimentalApi::class)
    private suspend fun encode(
        source: VideoSource,
        edits: VideoEdits,
        color: PhotoEditRecipe,
        quality: VideoQuality,
        plan: VideoSavePlan,
        file: File,
        onProgress: (Float?) -> Unit
    ) = withContext(Dispatchers.Main) {
        val painted = color.vignette != 0f || edits.markup.isNotEmpty()
        val graded = !videoColor(color).isNeutral
        val withSound = source.hasAudio && edits.volume > 0.005f
        val items = edits.kept.map { span ->
            // Built for every part, because an effect belongs to one run of the video pipeline.
            val video = buildList<Effect> {
                if (source.fps * edits.speed > 61f) add(FrameDropEffect.createDefaultFrameDropEffect(60f))
                if (graded) add(LiveColorTable(color))
                if (edits.hasGeometry || quality.shortSide != null || painted) add(VideoFrameTransform(edits, quality.shortSide))
                if (painted) add(OverlayEffect(listOf(FrameOverlay(edits, color.vignette))))
            }
            val audio = buildList<AudioProcessor> { if (edits.hasSound) add(volumeOf(edits.volume)) }
            EditedMediaItem.Builder(
                MediaItem.Builder().setUri(source.uri).setClippingConfiguration(
                    MediaItem.ClippingConfiguration.Builder()
                        .setStartPositionMs(span.from)
                        .setEndPositionMs(if (span.to >= source.durationMs) C.TIME_END_OF_SOURCE else span.to)
                        .build()
                ).build()
            )
                .setRemoveAudio(!withSound)
                .setEffects(Effects(audio, video))
                .apply { if (edits.hasSpeed) setSpeed(SpeedParameters(ConstantSpeed(edits.speed), true)) }
                .build()
        }
        val main = if (withSound) EditedMediaItemSequence.withAudioAndVideoFrom(items) else EditedMediaItemSequence.withVideoFrom(items)
        val music = edits.music?.takeIf { edits.musicVolume > 0.005f }?.let { track ->
            val item = EditedMediaItem.Builder(MediaItem.fromUri(track.uri)).setRemoveVideo(true)
                .setEffects(Effects(listOf(volumeOf(edits.musicVolume)), emptyList())).build()
            // Goes round until the video is over, and stops with it.
            EditedMediaItemSequence.Builder(setOf(C.TRACK_TYPE_AUDIO)).addItem(item).setIsLooping(true).build()
        }
        val composition = Composition.Builder(listOfNotNull(main, music))
            // Colour tables and drawings only exist for SDR. Without them an HDR video stays HDR.
            .setHdrMode(
                if (!graded && !painted || Build.VERSION.SDK_INT < 29) Composition.HDR_MODE_KEEP_HDR
                else Composition.HDR_MODE_TONE_MAP_HDR_TO_SDR_USING_OPEN_GL
            )
            .build()
        val encoders = DefaultEncoderFactory.Builder(context)
            .setRequestedVideoEncoderSettings(VideoEncoderSettings.Builder().setBitrate(plan.bitrate).build())
            .build()

        coroutineScope {
            val finished = Transformer.Builder(context).setEncoderFactory(encoders)
                .setAudioMimeType(MimeTypes.AUDIO_AAC)
            var ticker: kotlinx.coroutines.Job? = null
            try {
                suspendCancellableCoroutine { continuation ->
                    val transformer = finished.addListener(object : Transformer.Listener {
                        override fun onCompleted(composition: Composition, exportResult: ExportResult) {
                            if (continuation.isActive) continuation.resume(Unit)
                        }

                        override fun onError(composition: Composition, exportResult: ExportResult, exportException: ExportException) {
                            if (continuation.isActive) continuation.resumeWithException(IOException(explain(exportException), exportException))
                        }
                    }).build()
                    continuation.invokeOnCancellation {
                        // Cancelling has to happen on the thread that started the export.
                        Handler(context.mainLooper).post { transformer.cancel() }
                    }
                    transformer.start(composition, file.absolutePath)
                    ticker = launch {
                        val holder = ProgressHolder()
                        while (isActive) {
                            if (transformer.getProgress(holder) == Transformer.PROGRESS_STATE_AVAILABLE) onProgress(holder.progress / 100f)
                            delay(120L)
                        }
                    }
                }
            } finally {
                ticker?.cancel()
            }
        }
    }

    private fun explain(e: ExportException): String = when (e.errorCode) {
        ExportException.ERROR_CODE_DECODER_INIT_FAILED,
        ExportException.ERROR_CODE_DECODING_FAILED,
        ExportException.ERROR_CODE_DECODING_FORMAT_UNSUPPORTED -> "This device can't read this video format"
        ExportException.ERROR_CODE_ENCODER_INIT_FAILED,
        ExportException.ERROR_CODE_ENCODING_FAILED,
        ExportException.ERROR_CODE_ENCODING_FORMAT_UNSUPPORTED -> "This size is too heavy for this device. Try 1080p."
        else -> "Couldn't save the video. Nothing was changed."
    }

    private fun volumeOf(gain: Float) = GainProcessor(DefaultGainProvider.Builder(gain).build())

    /** Checks that a picked file really is music this phone can read. */
    suspend fun openMusic(uri: Uri): MusicTrack = withContext(Dispatchers.IO) {
        val (duration, title) = withRetriever(uri) { r ->
            if (r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_AUDIO) == null) throw IOException("There is no sound in this file")
            (r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L) to
                r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_TITLE)
        }
        if (duration <= 0L) throw IOException("This sound file can't be used")
        val file = runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
                if (it.moveToFirst()) it.getString(0) else null
            }
        }.getOrNull()
        MusicTrack(uri.toString(), title?.takeIf { it.isNotBlank() } ?: file?.substringBeforeLast('.') ?: "Music", duration)
    }

    private fun stem(source: VideoSource) = source.name.substringBeforeLast('.').take(70).ifBlank { "video" }

    private inline fun <T> withRetriever(uri: Uri, block: (MediaMetadataRetriever) -> T): T {
        val retriever = MediaMetadataRetriever()
        try {
            if (uri.scheme == "file") retriever.setDataSource(uri.path) else retriever.setDataSource(context, uri)
            return block(retriever)
        } catch (e: CancellationException) {
            throw e
        } catch (e: IOException) {
            throw e
        } catch (e: RuntimeException) {
            throw IOException("This file can't be opened", e)
        } finally {
            runCatching { retriever.release() }
        }
    }

    private class ConstantSpeed(private val speed: Float) : SpeedProvider {
        override fun getSpeed(timeUs: Long): Float = speed
        override fun getNextSpeedChangeTimeUs(timeUs: Long): Long = C.TIME_UNSET
    }

    private companion object {
        const val TEMP_PREFIX = "video_edit_"
    }
}
