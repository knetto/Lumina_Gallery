package com.luminagallery.drive.ui.screens.editor

import android.content.Context
import androidx.annotation.OptIn
import androidx.compose.runtime.*
import androidx.media3.common.AudioAttributes
import androidx.media3.common.C
import androidx.media3.common.MediaItem
import androidx.media3.common.PlaybackException
import androidx.media3.common.Player
import androidx.media3.common.VideoFrameProcessor
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.ExoPlayer

/** Plays the untouched file. Colours go through the live table, shape is done by the screen. */
@OptIn(UnstableApi::class)
@Stable
internal class VideoPreview(private val context: Context, private val source: VideoSource) {
    val colors = LiveColorTable()
    var player by mutableStateOf<ExoPlayer?>(null)
        private set
    var playing by mutableStateOf(false)
        private set
    var positionMs by mutableLongStateOf(0L)
        private set
    var ready by mutableStateOf(false)
        private set
    var problem by mutableStateOf<String?>(null)
        private set

    private var startMs = 0L
    private var endMs = source.durationMs
    private var speed = 1f
    private var volume = 1f
    private var wantedMs: Long? = null
    private var released = false

    init {
        create(withColors = true)
    }

    private fun create(withColors: Boolean) {
        val next = ExoPlayer.Builder(context, EditorRenderersFactory(context))
            .setAudioAttributes(
                AudioAttributes.Builder().setUsage(C.USAGE_MEDIA).setContentType(C.AUDIO_CONTENT_TYPE_MOVIE).build(), true
            )
            .setHandleAudioBecomingNoisy(true)
            .build()
        next.addListener(object : Player.Listener {
            override fun onIsPlayingChanged(isPlaying: Boolean) {
                playing = isPlaying
            }

            override fun onRenderedFirstFrame() {
                ready = true
            }

            override fun onPlaybackStateChanged(state: Int) {
                if (state == Player.STATE_ENDED) {
                    if (next.playWhenReady) seekNow(startMs)
                } else if (state == Player.STATE_READY) {
                    // While dragging, only the newest position counts once the last frame is up.
                    wantedMs?.let { ms ->
                        wantedMs = null
                        seekNow(ms)
                    }
                }
            }

            override fun onPlayerError(error: PlaybackException) {
                if (released) return
                next.release()
                if (withColors) {
                    // Rather a preview without colours than no preview.
                    problem = "Colours show in the saved video. This phone can't preview them live."
                    create(withColors = false)
                } else {
                    player = null
                    problem = "This phone can't play this video, so it can't be edited here."
                }
            }
        })
        if (withColors) next.setVideoEffects(listOf(colors))
        next.setMediaItem(MediaItem.fromUri(source.uri))
        next.volume = volume
        next.setPlaybackSpeed(speed)
        next.prepare()
        if (positionMs > 0L) next.seekTo(positionMs)
        player = next
    }

    fun setClip(start: Long, end: Long) {
        startMs = start
        endMs = end
    }

    fun setSound(volume: Float, speed: Float) {
        this.volume = volume
        this.speed = speed
        player?.volume = volume
        player?.setPlaybackSpeed(speed)
    }

    fun seek(ms: Long) {
        positionMs = ms
        val p = player ?: return
        if (p.playbackState == Player.STATE_BUFFERING) wantedMs = ms else seekNow(ms)
    }

    private fun seekNow(ms: Long) {
        positionMs = ms
        player?.seekTo(ms)
    }

    fun toggle() = if (playing) pause() else play()

    fun play() {
        val p = player ?: return
        if (positionMs < startMs || positionMs >= endMs - 60L) seekNow(startMs)
        p.play()
    }

    fun pause() {
        player?.pause()
    }

    /** Called every frame while playing. Loops inside the kept part. */
    fun tick() {
        val p = player ?: return
        if (wantedMs != null) return
        val now = p.currentPosition
        if (now >= endMs && p.playbackState != Player.STATE_BUFFERING) seekNow(startMs) else positionMs = now
    }

    /** Shows new colours on a paused frame. A playing video picks them up by itself. */
    fun redraw() {
        if (!playing) player?.setVideoEffects(VideoFrameProcessor.REDRAW)
    }

    fun release() {
        released = true
        player?.release()
        player = null
    }
}
