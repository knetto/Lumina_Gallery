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

    private var kept = listOf(Span(0L, source.durationMs))
    private val startMs: Long get() = kept.first().from
    private val endMs: Long get() = kept.last().to
    private var musicPlayer: ExoPlayer? = null
    private var music: MusicTrack? = null
    private var musicVolume = 1f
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
                musicPlayer?.playWhenReady = isPlaying
                if (isPlaying) alignMusic()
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

    fun setKept(spans: List<Span>) {
        if (spans.isNotEmpty()) kept = spans
    }

    fun setMusic(track: MusicTrack?, volume: Float) {
        musicVolume = volume
        if (track != music) {
            music = track
            musicPlayer?.release()
            musicPlayer = track?.let {
                ExoPlayer.Builder(context).build().apply {
                    setMediaItem(MediaItem.fromUri(it.uri))
                    repeatMode = Player.REPEAT_MODE_ONE
                    prepare()
                }
            }
            alignMusic()
            musicPlayer?.playWhenReady = playing
        }
        musicPlayer?.volume = volume
    }

    /** Puts the music where it will be at this moment of the finished video. */
    private fun alignMusic() {
        val track = music ?: return
        val at = (kept.sumOf { (minOf(positionMs, it.to) - it.from).coerceAtLeast(0L) } / speed).toLong()
        musicPlayer?.seekTo(at % track.durationMs.coerceAtLeast(1L))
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
        if (p.playbackState == Player.STATE_BUFFERING) return
        val here = kept.firstOrNull { now < it.to }
        when {
            here == null -> {
                seekNow(startMs)
                alignMusic()
            }
            // Jump over what was cut out. The music simply plays on, as it will in the saved video.
            now < here.from - 40L -> seekNow(here.from)
            else -> positionMs = now
        }
    }

    /** Shows new colours on a paused frame. A playing video picks them up by itself. */
    fun redraw() {
        if (!playing) player?.setVideoEffects(VideoFrameProcessor.REDRAW)
    }

    fun release() {
        released = true
        player?.release()
        player = null
        musicPlayer?.release()
        musicPlayer = null
    }
}
