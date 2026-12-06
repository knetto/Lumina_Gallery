package com.luminagallery.drive.data.repository

import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.EOFException
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.util.zip.Deflater
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream

/**
 * Pure-Kotlin bit-exact ZIP-entry binary delta patcher (`LMNDLT01`) for Android APKs.
 *
 * Reconstructs a validly APK-Signature-Scheme-v2/v3 signed target APK byte-for-byte from the
 * already-installed base APK (`context.applicationInfo.sourceDir`) plus a tiny `.lpatch` diff
 * containing only changed entries (e.g. `classes*.dex`, updated resources, signing block),
 * skipping 100% of unchanged native `.so` libraries and assets.
 *
 * Binary format (`LMNDLT01`):
 *  - Header (84 bytes, uncompressed, big-endian):
 *      - 8 bytes: ASCII magic `"LMNDLT01"`
 *      - 32 bytes: base APK SHA-256
 *      - 32 bytes: target APK SHA-256
 *      - 8 bytes: target APK exact byte size (`Long`)
 *      - 4 bytes: flags (`Int`, bit 0 = GZIP-compressed op stream)
 *  - Op stream (GZIP-compressed when `flags & 1 != 0`):
 *      - `0x01` COPY: `baseOffset (Long)` + `length (Long)`
 *      - `0x02` LITERAL: `length (Int)` + `data (ByteArray[length])`
 *      - `0x00` EOF
 */
object ApkDeltaPatcher {

    private val MAGIC = byteArrayOf(
        'L'.code.toByte(), 'M'.code.toByte(), 'N'.code.toByte(), 'D'.code.toByte(),
        'L'.code.toByte(), 'T'.code.toByte(), '0'.code.toByte(), '1'.code.toByte()
    )
    private const val FLAG_GZIP = 1
    private const val OP_EOF = 0
    private const val OP_COPY = 1
    private const val OP_LITERAL = 2
    private const val MIN_MATCH_BYTES = 64L
    private const val MAX_LITERAL_CHUNK = 512 * 1024
    private const val IO_BUFFER_SIZE = 128 * 1024

    data class PatchHeader(
        val baseApkSha256: String,
        val targetApkSha256: String,
        val targetApkSize: Long,
        val isGzipped: Boolean
    )

    data class PatchBuildStats(
        val baseApkSha256: String,
        val targetApkSha256: String,
        val targetApkSize: Long,
        val patchSizeBytes: Long,
        val copiedBytes: Long,
        val literalBytes: Long,
        val matchedEntries: Int
    )

    private data class ZipPayloadSpan(
        val name: String,
        val crc32: Long,
        val localHeaderOffset: Long,
        val dataStart: Long,
        val dataLength: Long
    )

    private data class EntryKey(
        val crc32: Long,
        val compressedSize: Long
    )

    fun readHeader(patchFile: File): PatchHeader {
        DataInputStream(BufferedInputStream(FileInputStream(patchFile), 256)).use { input ->
            return readHeaderFromStream(input)
        }
    }

    private fun readHeaderFromStream(input: DataInputStream): PatchHeader {
        val magic = ByteArray(8)
        input.readFully(magic)
        if (!magic.contentEquals(MAGIC)) {
            throw IOException("Invalid delta patch header magic")
        }
        val baseSha = ByteArray(32)
        val targetSha = ByteArray(32)
        input.readFully(baseSha)
        input.readFully(targetSha)
        val targetSize = input.readLong()
        val flags = input.readInt()
        if (targetSize <= 0L) {
            throw IOException("Invalid target APK size in delta patch: $targetSize")
        }
        return PatchHeader(
            baseApkSha256 = baseSha.toHex(),
            targetApkSha256 = targetSha.toHex(),
            targetApkSize = targetSize,
            isGzipped = (flags and FLAG_GZIP) != 0
        )
    }

    /**
     * Generates a bit-exact `LMNDLT01` delta patch transforming [baseApk] into [targetApk].
     */
    fun createPatch(
        baseApk: File,
        targetApk: File,
        outPatchFile: File
    ): PatchBuildStats {
        require(baseApk.isFile && baseApk.length() > 0L) { "Base APK missing: ${baseApk.absolutePath}" }
        require(targetApk.isFile && targetApk.length() > 0L) { "Target APK missing: ${targetApk.absolutePath}" }

        val baseShaBytes = computeSha256Bytes(baseApk)
        val targetShaBytes = computeSha256Bytes(targetApk)
        val targetLen = targetApk.length()

        val baseEntries = parseZipPayloadSpans(baseApk)
        val targetEntries = parseZipPayloadSpans(targetApk).sortedBy { it.localHeaderOffset }

        val baseIndex = HashMap<EntryKey, MutableList<ZipPayloadSpan>>(baseEntries.size * 2)
        for (e in baseEntries) {
            if (e.dataLength >= MIN_MATCH_BYTES) {
                baseIndex.getOrPut(EntryKey(e.crc32, e.dataLength)) { ArrayList(2) }.add(e)
            }
        }

        // Collect verified byte-for-byte COPY matches in ascending target offset order
        val copyMatches = ArrayList<Pair<Long, Pair<Long, Long>>>(targetEntries.size) // targetStart -> (baseStart, len)
        RandomAccessFile(baseApk, "r").use { baseRaf ->
            RandomAccessFile(targetApk, "r").use { targetRaf ->
                val bufA = ByteArray(64 * 1024)
                val bufB = ByteArray(64 * 1024)
                var prevEnd = 0L
                for (te in targetEntries) {
                    if (te.dataLength < MIN_MATCH_BYTES) continue
                    if (te.dataStart < prevEnd) continue
                    if (te.dataStart + te.dataLength > targetLen) continue
                    val candidates = baseIndex[EntryKey(te.crc32, te.dataLength)] ?: continue
                    // Prefer same-name candidate first to minimize byte comparisons
                    val ordered = if (candidates.size > 1) {
                        candidates.sortedBy { if (it.name == te.name) 0 else 1 }
                    } else {
                        candidates
                    }
                    var matchedBaseStart = -1L
                    for (cand in ordered) {
                        if (rangesEqual(baseRaf, cand.dataStart, targetRaf, te.dataStart, te.dataLength, bufA, bufB)) {
                            matchedBaseStart = cand.dataStart
                            break
                        }
                    }
                    if (matchedBaseStart >= 0L) {
                        copyMatches.add(te.dataStart to (matchedBaseStart to te.dataLength))
                        prevEnd = te.dataStart + te.dataLength
                    }
                }
            }
        }

        var copiedBytes = 0L
        var literalBytes = 0L

        outPatchFile.parentFile?.mkdirs()
        FileOutputStream(outPatchFile).use { fos ->
            val rawHeaderOut = DataOutputStream(BufferedOutputStream(fos, 256))
            rawHeaderOut.write(MAGIC)
            rawHeaderOut.write(baseShaBytes)
            rawHeaderOut.write(targetShaBytes)
            rawHeaderOut.writeLong(targetLen)
            rawHeaderOut.writeInt(FLAG_GZIP)
            rawHeaderOut.flush()

            val gzipOut = object : GZIPOutputStream(BufferedOutputStream(fos, IO_BUFFER_SIZE), 64 * 1024) {
                init {
                    def.setLevel(Deflater.BEST_COMPRESSION)
                }
            }
            DataOutputStream(BufferedOutputStream(gzipOut, IO_BUFFER_SIZE)).use { opOut ->
                RandomAccessFile(targetApk, "r").use { targetRaf ->
                    val copyBuf = ByteArray(IO_BUFFER_SIZE)
                    var cursor = 0L

                    fun emitLiteralRange(start: Long, length: Long) {
                        var rem = length
                        var pos = start
                        while (rem > 0L) {
                            val chunk = minOf(rem, MAX_LITERAL_CHUNK.toLong()).toInt()
                            opOut.writeByte(OP_LITERAL)
                            opOut.writeInt(chunk)
                            targetRaf.seek(pos)
                            var chunkRem = chunk
                            while (chunkRem > 0) {
                                val n = targetRaf.read(copyBuf, 0, minOf(chunkRem, copyBuf.size))
                                if (n <= 0) throw EOFException("Unexpected EOF reading target APK at $pos")
                                opOut.write(copyBuf, 0, n)
                                pos += n
                                chunkRem -= n
                            }
                            literalBytes += chunk
                            rem -= chunk
                        }
                    }

                    // Coalesce contiguous COPY spans if any exist
                    var pendingCopyBase = -1L
                    var pendingCopyLen = 0L
                    fun flushPendingCopy() {
                        if (pendingCopyLen > 0L) {
                            opOut.writeByte(OP_COPY)
                            opOut.writeLong(pendingCopyBase)
                            opOut.writeLong(pendingCopyLen)
                            copiedBytes += pendingCopyLen
                            pendingCopyBase = -1L
                            pendingCopyLen = 0L
                        }
                    }

                    for ((tStart, pair) in copyMatches) {
                        val (bStart, len) = pair
                        if (tStart > cursor) {
                            flushPendingCopy()
                            emitLiteralRange(cursor, tStart - cursor)
                            cursor = tStart
                        }
                        if (pendingCopyLen > 0L && pendingCopyBase + pendingCopyLen == bStart) {
                            pendingCopyLen += len
                        } else {
                            flushPendingCopy()
                            pendingCopyBase = bStart
                            pendingCopyLen = len
                        }
                        cursor = tStart + len
                    }
                    flushPendingCopy()

                    if (cursor < targetLen) {
                        emitLiteralRange(cursor, targetLen - cursor)
                    }
                    opOut.writeByte(OP_EOF)
                    opOut.flush()
                }
            }
        }

        return PatchBuildStats(
            baseApkSha256 = baseShaBytes.toHex(),
            targetApkSha256 = targetShaBytes.toHex(),
            targetApkSize = targetLen,
            patchSizeBytes = outPatchFile.length(),
            copiedBytes = copiedBytes,
            literalBytes = literalBytes,
            matchedEntries = copyMatches.size
        )
    }

    /**
     * Applies [patchFile] onto [baseApk], streaming the exact reconstructed target APK to
     * [targetOutApk] and verifying BOTH base and reconstructed target SHA-256 digests.
     */
    fun applyPatch(
        baseApk: File,
        patchFile: File,
        targetOutApk: File,
        expectedTargetSha256: String? = null,
        onProgress: ((writtenBytes: Long, totalBytes: Long) -> Unit)? = null
    ): PatchHeader {
        if (!baseApk.isFile || !baseApk.canRead()) {
            throw IOException("Installed base APK is unreadable")
        }
        val baseLen = baseApk.length()
        val header = readHeader(patchFile)

        if (!expectedTargetSha256.isNullOrBlank() &&
            !header.targetApkSha256.equals(expectedTargetSha256, ignoreCase = true)
        ) {
            throw IOException("Delta patch target digest does not match release digest")
        }

        val actualBaseSha = computeSha256Bytes(baseApk).toHex()
        if (!actualBaseSha.equals(header.baseApkSha256, ignoreCase = true)) {
            throw IOException("Installed APK digest does not match delta base digest")
        }

        targetOutApk.parentFile?.mkdirs()
        val digest = MessageDigest.getInstance("SHA-256")
        var totalWritten = 0L
        var lastReportAt = 0L

        try {
            FileInputStream(patchFile).use { rawFis ->
                // Skip exact 84-byte header on the unbuffered stream so GZIP starts at exact byte 84
                var toSkip = 84L
                while (toSkip > 0L) {
                    val skipped = rawFis.skip(toSkip)
                    if (skipped <= 0L) {
                        if (rawFis.read() < 0) throw EOFException("Truncated delta patch header")
                        toSkip -= 1L
                    } else {
                        toSkip -= skipped
                    }
                }
                val opStream = if (header.isGzipped) {
                    GZIPInputStream(BufferedInputStream(rawFis, IO_BUFFER_SIZE), 64 * 1024)
                } else {
                    BufferedInputStream(rawFis, IO_BUFFER_SIZE)
                }
                DataInputStream(opStream).use { opIn ->
                    RandomAccessFile(baseApk, "r").use { baseRaf ->
                        BufferedOutputStream(FileOutputStream(targetOutApk), IO_BUFFER_SIZE).use { out ->
                            val buf = ByteArray(IO_BUFFER_SIZE)
                            var eofReached = false
                            while (!eofReached) {
                                val op = opIn.read()
                                if (op < 0) throw EOFException("Unexpected EOF in delta patch op stream")
                                when (op) {
                                    OP_EOF -> {
                                        eofReached = true
                                        // Drain GZIP trailer so CRC32/ISIZE are verified and reject trailing data
                                        if (opIn.read() != -1) {
                                            throw IOException("Unexpected trailing bytes after delta EOF")
                                        }
                                    }
                                    OP_COPY -> {
                                        val baseOffset = opIn.readLong()
                                        var rem = opIn.readLong()
                                        if (baseOffset < 0L || rem < 0L || baseOffset + rem > baseLen) {
                                            throw IOException("Out-of-bounds COPY op ($baseOffset + $rem > $baseLen)")
                                        }
                                        baseRaf.seek(baseOffset)
                                        while (rem > 0L) {
                                            val n = baseRaf.read(buf, 0, minOf(rem, buf.size.toLong()).toInt())
                                            if (n <= 0) throw EOFException("Unexpected EOF reading base APK")
                                            out.write(buf, 0, n)
                                            digest.update(buf, 0, n)
                                            rem -= n
                                            totalWritten += n
                                            if (onProgress != null && totalWritten - lastReportAt >= 512 * 1024L) {
                                                lastReportAt = totalWritten
                                                onProgress(totalWritten, header.targetApkSize)
                                            }
                                        }
                                    }
                                    OP_LITERAL -> {
                                        var rem = opIn.readInt()
                                        if (rem < 0 || rem > 32 * 1024 * 1024) {
                                            throw IOException("Invalid LITERAL length: $rem")
                                        }
                                        while (rem > 0) {
                                            val want = minOf(rem, buf.size)
                                            opIn.readFully(buf, 0, want)
                                            out.write(buf, 0, want)
                                            digest.update(buf, 0, want)
                                            rem -= want
                                            totalWritten += want
                                            if (onProgress != null && totalWritten - lastReportAt >= 512 * 1024L) {
                                                lastReportAt = totalWritten
                                                onProgress(totalWritten, header.targetApkSize)
                                            }
                                        }
                                    }
                                    else -> throw IOException("Unknown delta patch opcode: $op")
                                }
                            }
                            out.flush()
                        }
                    }
                }
            }

            onProgress?.invoke(totalWritten, header.targetApkSize)

            if (totalWritten != header.targetApkSize) {
                throw IOException("Reconstructed APK size mismatch ($totalWritten != ${header.targetApkSize})")
            }
            val actualTargetSha = digest.digest().toHex()
            if (!actualTargetSha.equals(header.targetApkSha256, ignoreCase = true)) {
                throw IOException("Reconstructed APK SHA-256 verification failed")
            }
            return header
        } catch (t: Throwable) {
            runCatching { targetOutApk.delete() }
            throw t
        }
    }

    /**
     * Parses a ZIP/APK Central Directory + Local File Header lengths to return exact byte ranges
     * for every entry's raw compressed/stored payload (Data Descriptor & zipalign safe).
     */
    private fun parseZipPayloadSpans(apkFile: File): List<ZipPayloadSpan> {
        RandomAccessFile(apkFile, "r").use { raf ->
            val fileLen = raf.length()
            if (fileLen < 22L) return emptyList()

            val searchSize = minOf(fileLen, 65557L).toInt()
            val tail = ByteArray(searchSize)
            val tailStart = fileLen - searchSize
            raf.seek(tailStart)
            raf.readFully(tail)

            var eocdPosInTail = -1
            for (i in (searchSize - 22) downTo 0) {
                if (tail[i] == 0x50.toByte() &&
                    tail[i + 1] == 0x4B.toByte() &&
                    tail[i + 2] == 0x05.toByte() &&
                    tail[i + 3] == 0x06.toByte()
                ) {
                    val commentLen = readU16Le(tail, i + 20)
                    if (tailStart + i + 22L + commentLen == fileLen) {
                        eocdPosInTail = i
                        break
                    }
                }
            }
            if (eocdPosInTail < 0) return emptyList()

            val cdSize = readU32Le(tail, eocdPosInTail + 12)
            val cdOffset = readU32Le(tail, eocdPosInTail + 16)
            if (cdOffset + cdSize > fileLen || cdSize > 64L * 1024L * 1024L) return emptyList()

            val cdBytes = ByteArray(cdSize.toInt())
            raf.seek(cdOffset)
            raf.readFully(cdBytes)

            val spans = ArrayList<ZipPayloadSpan>(512)
            val lfhHeader = ByteArray(30)
            var pos = 0
            while (pos + 46 <= cdBytes.size) {
                if (readU32Le(cdBytes, pos) != 0x02014B50L) break
                val crc32 = readU32Le(cdBytes, pos + 16)
                val compSize = readU32Le(cdBytes, pos + 20)
                val nameLen = readU16Le(cdBytes, pos + 28)
                val extraLen = readU16Le(cdBytes, pos + 30)
                val commentLen = readU16Le(cdBytes, pos + 32)
                val lfhOffset = readU32Le(cdBytes, pos + 42)
                val nameEnd = pos + 46 + nameLen
                if (nameEnd > cdBytes.size) break
                val name = String(cdBytes, pos + 46, nameLen, Charsets.UTF_8)

                if (lfhOffset + 30L <= fileLen) {
                    raf.seek(lfhOffset)
                    raf.readFully(lfhHeader)
                    if (readU32Le(lfhHeader, 0) == 0x04034B50L) {
                        val lfhNameLen = readU16Le(lfhHeader, 26)
                        val lfhExtraLen = readU16Le(lfhHeader, 28)
                        val dataStart = lfhOffset + 30L + lfhNameLen + lfhExtraLen
                        if (dataStart + compSize <= fileLen) {
                            spans.add(
                                ZipPayloadSpan(
                                    name = name,
                                    crc32 = crc32,
                                    localHeaderOffset = lfhOffset,
                                    dataStart = dataStart,
                                    dataLength = compSize
                                )
                            )
                        }
                    }
                }
                pos = nameEnd + extraLen + commentLen
            }
            return spans
        }
    }

    private fun rangesEqual(
        rafA: RandomAccessFile,
        offsetA: Long,
        rafB: RandomAccessFile,
        offsetB: Long,
        length: Long,
        bufA: ByteArray,
        bufB: ByteArray
    ): Boolean {
        rafA.seek(offsetA)
        rafB.seek(offsetB)
        var rem = length
        while (rem > 0L) {
            val want = minOf(rem, bufA.size.toLong()).toInt()
            rafA.readFully(bufA, 0, want)
            rafB.readFully(bufB, 0, want)
            for (i in 0 until want) {
                if (bufA[i] != bufB[i]) return false
            }
            rem -= want
        }
        return true
    }

    internal fun computeSha256Bytes(file: File): ByteArray {
        val md = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { input ->
            val buf = ByteArray(IO_BUFFER_SIZE)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest()
    }

    internal fun computeSha256Hex(file: File): String = computeSha256Bytes(file).toHex()

    private fun readU16Le(b: ByteArray, off: Int): Int =
        (b[off].toInt() and 0xFF) or ((b[off + 1].toInt() and 0xFF) shl 8)

    private fun readU32Le(b: ByteArray, off: Int): Long =
        (b[off].toLong() and 0xFFL) or
            ((b[off + 1].toLong() and 0xFFL) shl 8) or
            ((b[off + 2].toLong() and 0xFFL) shl 16) or
            ((b[off + 3].toLong() and 0xFFL) shl 24)

    private fun ByteArray.toHex(): String {
        val hex = CharArray(size * 2)
        val digits = "0123456789abcdef"
        for (i in indices) {
            val v = this[i].toInt() and 0xFF
            hex[i * 2] = digits[v ushr 4]
            hex[i * 2 + 1] = digits[v and 0x0F]
        }
        return String(hex)
    }
}
