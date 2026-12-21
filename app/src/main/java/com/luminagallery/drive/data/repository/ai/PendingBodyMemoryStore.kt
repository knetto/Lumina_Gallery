package com.luminagallery.drive.data.repository.ai

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File

/**
 * Atomic, zero-Room-migration cross-session persistence for salient unmatched body-only shots
 * (back-of-head / turned-away outing photos scanned before a front-facing photo of the same person
 * arrives via Google Drive sync, WhatsApp share, or another camera batch).
 *
 * Stored in `noBackupFilesDir/pending_body_reid_v1.bin` (`PBM1` binary codec), capped at
 * [MAX_ENTRIES] entries with automatic [TTL_MS] (30-day) expiration and corruption safety.
 */
internal object PendingBodyMemoryStore {

    private val MAGIC = byteArrayOf('P'.code.toByte(), 'B'.code.toByte(), 'M'.code.toByte(), '1'.code.toByte())
    private const val FORMAT_VERSION = 1
    private const val FILE_NAME = "pending_body_reid_v1.bin"
    internal const val MAX_ENTRIES = 256
    internal const val TTL_MS = 30L * 86_400_000L
    private const val MAX_BODIES_PER_SHOT = 4
    private const val MAX_DESC_FLOATS = 1024
    private const val MAX_USED_IDS = 32

    private const val MAX_BACKWARD_CLOCK_SKEW_MS = 86_400_000L

    private val ioLock = Any()

    data class PersistedBodyShot(
        val savedAtEpochMs: Long,
        val itemId: String,
        val photoEpochMs: Long,
        val albumId: String?,
        val city: String?,
        val latitude: Double?,
        val longitude: Double?,
        val alreadyUsedPersonIds: Set<String>,
        val bodies: List<FaceClusteringEngine.UnmatchedBodyObservation>
    )

    fun storeFile(noBackupFilesDir: File): File = File(noBackupFilesDir, FILE_NAME)

    fun load(noBackupFilesDir: File, nowMs: Long = System.currentTimeMillis()): List<PersistedBodyShot> =
        synchronized(ioLock) {
            val file = storeFile(noBackupFilesDir)
            if (!file.isFile || file.length() <= 8L || file.length() > 4L * 1024 * 1024) {
                return emptyList()
            }
            val bytes = runCatching { file.readBytes() }.getOrNull() ?: return emptyList()
            decode(bytes, nowMs)
        }

    fun save(
        noBackupFilesDir: File,
        shots: List<PersistedBodyShot>,
        nowMs: Long = System.currentTimeMillis()
    ) {
        synchronized(ioLock) {
            val file = storeFile(noBackupFilesDir)
            val tmp = File(noBackupFilesDir, "$FILE_NAME.tmp")
            val valid = shots
                .asSequence()
                .filter { shot ->
                    shot.itemId.isNotBlank() &&
                        shot.photoEpochMs > 0L &&
                        shot.bodies.isNotEmpty() &&
                        (nowMs - shot.savedAtEpochMs) in -MAX_BACKWARD_CLOCK_SKEW_MS..TTL_MS
                }
                .sortedByDescending { it.savedAtEpochMs }
                .distinctBy { it.itemId }
                .take(MAX_ENTRIES)
                .toList()
            if (valid.isEmpty()) {
                runCatching { file.delete() }
                runCatching { tmp.delete() }
                return
            }
            val bytes = encode(valid)
            runCatching {
                noBackupFilesDir.mkdirs()
                tmp.writeBytes(bytes)
                if (!tmp.renameTo(file)) {
                    file.writeBytes(bytes)
                    tmp.delete()
                }
            }.onFailure {
                runCatching { tmp.delete() }
            }
        }
    }

    fun pruneItemIds(
        noBackupFilesDir: File,
        removedItemIds: Set<String>,
        nowMs: Long = System.currentTimeMillis()
    ) {
        if (removedItemIds.isEmpty()) return
        synchronized(ioLock) {
            val existing = load(noBackupFilesDir, nowMs)
            if (existing.isEmpty()) return
            val kept = existing.filter { it.itemId !in removedItemIds }
            if (kept.size != existing.size) {
                save(noBackupFilesDir, kept, nowMs)
            }
        }
    }

    fun clear(noBackupFilesDir: File) {
        synchronized(ioLock) {
            val file = storeFile(noBackupFilesDir)
            val tmp = File(noBackupFilesDir, "$FILE_NAME.tmp")
            runCatching { file.delete() }
            runCatching { tmp.delete() }
        }
    }

    internal fun encode(shots: List<PersistedBodyShot>): ByteArray {
        val baos = ByteArrayOutputStream(16 * 1024)
        DataOutputStream(baos).use { out ->
            out.write(MAGIC)
            out.writeInt(FORMAT_VERSION)
            val trimmed = shots.take(MAX_ENTRIES)
            out.writeInt(trimmed.size)
            for (s in trimmed) {
                out.writeLong(s.savedAtEpochMs)
                out.writeUTF(s.itemId)
                out.writeLong(s.photoEpochMs)
                out.writeUTF(s.albumId.orEmpty())
                out.writeUTF(s.city.orEmpty())
                val lat = s.latitude
                val lon = s.longitude
                val hasCoords = lat != null && lon != null && lat.isFinite() && lon.isFinite()
                out.writeBoolean(hasCoords)
                if (hasCoords) {
                    out.writeDouble(lat)
                    out.writeDouble(lon)
                }
                val used = s.alreadyUsedPersonIds.filter { it.isNotBlank() }.take(MAX_USED_IDS)
                out.writeInt(used.size)
                for (uid in used) out.writeUTF(uid)

                val bodies = s.bodies.take(MAX_BODIES_PER_SHOT)
                out.writeInt(bodies.size)
                for (b in bodies) {
                    out.writeInt(b.bodyIndex)
                    out.writeFloat(b.personBox.left)
                    out.writeFloat(b.personBox.top)
                    out.writeFloat(b.personBox.right)
                    out.writeFloat(b.personBox.bottom)
                    out.writeFloat(b.detectionScore)
                    val desc = b.torsoDescriptor
                    val descLen = desc.size.coerceAtMost(MAX_DESC_FLOATS)
                    out.writeInt(descLen)
                    for (i in 0 until descLen) out.writeFloat(desc[i])
                }
            }
        }
        return baos.toByteArray()
    }

    internal fun decode(bytes: ByteArray, nowMs: Long = System.currentTimeMillis()): List<PersistedBodyShot> {
        if (bytes.size < 12) return emptyList()
        if (bytes[0] != MAGIC[0] || bytes[1] != MAGIC[1] ||
            bytes[2] != MAGIC[2] || bytes[3] != MAGIC[3]
        ) return emptyList()
        return runCatching {
            DataInputStream(ByteArrayInputStream(bytes)).use { inp ->
                val magic = ByteArray(4)
                inp.readFully(magic)
                val version = inp.readInt()
                if (version != FORMAT_VERSION) return emptyList()
                val count = inp.readInt()
                if (count <= 0 || count > MAX_ENTRIES) return emptyList()
                val out = ArrayList<PersistedBodyShot>(count)
                for (e in 0 until count) {
                    val savedAt = inp.readLong()
                    val itemId = inp.readUTF()
                    val photoEpoch = inp.readLong()
                    val albumRaw = inp.readUTF()
                    val cityRaw = inp.readUTF()
                    val hasCoords = inp.readBoolean()
                    val lat = if (hasCoords) inp.readDouble().takeIf { it.isFinite() } else null
                    val lon = if (hasCoords) inp.readDouble().takeIf { it.isFinite() } else null
                    val usedCount = inp.readInt()
                    if (usedCount < 0 || usedCount > MAX_USED_IDS) return emptyList()
                    val used = LinkedHashSet<String>(usedCount)
                    for (u in 0 until usedCount) {
                        val id = inp.readUTF()
                        if (id.isNotBlank()) used.add(id)
                    }
                    val bodyCount = inp.readInt()
                    if (bodyCount < 0 || bodyCount > MAX_BODIES_PER_SHOT) return emptyList()
                    val bodies = ArrayList<FaceClusteringEngine.UnmatchedBodyObservation>(bodyCount)
                    for (b in 0 until bodyCount) {
                        val bIdx = inp.readInt()
                        val l = inp.readFloat()
                        val t = inp.readFloat()
                        val r = inp.readFloat()
                        val bot = inp.readFloat()
                        val score = inp.readFloat()
                        val descLen = inp.readInt()
                        if (descLen < 0 || descLen > MAX_DESC_FLOATS) return emptyList()
                        val desc = FloatArray(descLen) { inp.readFloat() }
                        if (desc.isNotEmpty() && l.isFinite() && t.isFinite() && r.isFinite() && bot.isFinite()) {
                            bodies.add(
                                FaceClusteringEngine.UnmatchedBodyObservation(
                                    bodyIndex = bIdx,
                                    personBox = PersonMemoryEngine.FaceBox(l, t, r, bot),
                                    torsoDescriptor = desc,
                                    detectionScore = score.takeIf { it.isFinite() } ?: 0.85f
                                )
                            )
                        }
                    }
                    val ageMs = nowMs - savedAt
                    if (itemId.isNotBlank() && photoEpoch > 0L && bodies.isNotEmpty() && ageMs in -MAX_BACKWARD_CLOCK_SKEW_MS..TTL_MS) {
                        out.add(
                            PersistedBodyShot(
                                savedAtEpochMs = savedAt,
                                itemId = itemId,
                                photoEpochMs = photoEpoch,
                                albumId = albumRaw.ifBlank { null },
                                city = cityRaw.ifBlank { null },
                                latitude = lat,
                                longitude = lon,
                                alreadyUsedPersonIds = used,
                                bodies = bodies
                            )
                        )
                    }
                }
                out
            }
        }.getOrDefault(emptyList())
    }
}
