import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.Deflater;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;

/**
 * Standalone JDK-21 single-file CLI that builds and self-verifies bit-exact `LMNDLT01` APK delta
 * patches for Lumina Gallery's smart updater (`ApkDeltaPatcher.kt`).
 *
 * Usage:
 *   java tools/ApkDeltaBuilder.java <baseApk> <targetApk> <outPatchFile> [--verify]
 */
public class ApkDeltaBuilder {

    private static final byte[] MAGIC = new byte[]{'L', 'M', 'N', 'D', 'L', 'T', '0', '1'};
    private static final int FLAG_GZIP = 1;
    private static final int OP_EOF = 0;
    private static final int OP_COPY = 1;
    private static final int OP_LITERAL = 2;
    private static final long MIN_MATCH_BYTES = 64L;
    private static final int MAX_LITERAL_CHUNK = 512 * 1024;
    private static final int IO_BUF = 128 * 1024;

    record ZipSpan(String name, long crc32, long lfhOffset, long dataStart, long dataLen) {}
    record EntryKey(long crc32, long compSize) {}
    record CopyMatch(long targetStart, long baseStart, long length) {}

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("Usage: java tools/ApkDeltaBuilder.java <baseApk> <targetApk> <outPatch> [--verify]");
            System.exit(2);
        }
        File baseApk = new File(args[0]);
        File targetApk = new File(args[1]);
        File outPatch = new File(args[2]);
        boolean verify = args.length >= 4 && "--verify".equals(args[3]);

        if (!baseApk.isFile()) throw new IOException("Base APK not found: " + baseApk);
        if (!targetApk.isFile()) throw new IOException("Target APK not found: " + targetApk);

        byte[] baseSha = computeSha256(baseApk);
        byte[] targetSha = computeSha256(targetApk);
        long targetLen = targetApk.length();

        List<ZipSpan> baseEntries = parseZipSpans(baseApk);
        List<ZipSpan> targetEntries = parseZipSpans(targetApk);
        targetEntries.sort(Comparator.comparingLong(ZipSpan::lfhOffset));

        Map<EntryKey, List<ZipSpan>> baseIndex = new HashMap<>(baseEntries.size() * 2);
        for (ZipSpan e : baseEntries) {
            if (e.dataLen >= MIN_MATCH_BYTES) {
                baseIndex.computeIfAbsent(new EntryKey(e.crc32, e.dataLen), k -> new ArrayList<>(2)).add(e);
            }
        }

        List<CopyMatch> matches = new ArrayList<>(targetEntries.size());
        try (RandomAccessFile baseRaf = new RandomAccessFile(baseApk, "r");
             RandomAccessFile targetRaf = new RandomAccessFile(targetApk, "r")) {
            byte[] bufA = new byte[64 * 1024];
            byte[] bufB = new byte[64 * 1024];
            long prevEnd = 0L;
            for (ZipSpan te : targetEntries) {
                if (te.dataLen < MIN_MATCH_BYTES) continue;
                if (te.dataStart < prevEnd) continue;
                if (te.dataStart + te.dataLen > targetLen) continue;
                List<ZipSpan> cands = baseIndex.get(new EntryKey(te.crc32, te.dataLen));
                if (cands == null) continue;
                if (cands.size() > 1) {
                    cands = new ArrayList<>(cands);
                    cands.sort(Comparator.comparingInt(c -> c.name.equals(te.name) ? 0 : 1));
                }
                long matchedBase = -1L;
                for (ZipSpan c : cands) {
                    if (rangesEqual(baseRaf, c.dataStart, targetRaf, te.dataStart, te.dataLen, bufA, bufB)) {
                        matchedBase = c.dataStart;
                        break;
                    }
                }
                if (matchedBase >= 0L) {
                    matches.add(new CopyMatch(te.dataStart, matchedBase, te.dataLen));
                    prevEnd = te.dataStart + te.dataLen;
                }
            }
        }

        long copiedBytes = 0L;
        long literalBytes = 0L;
        File parent = outPatch.getParentFile();
        if (parent != null) parent.mkdirs();

        try (FileOutputStream fos = new FileOutputStream(outPatch)) {
            DataOutputStream headerOut = new DataOutputStream(new BufferedOutputStream(fos, 256));
            headerOut.write(MAGIC);
            headerOut.write(baseSha);
            headerOut.write(targetSha);
            headerOut.writeLong(targetLen);
            headerOut.writeInt(FLAG_GZIP);
            headerOut.flush();

            GZIPOutputStream gzipOut = new GZIPOutputStream(new BufferedOutputStream(fos, IO_BUF), 64 * 1024) {
                { def.setLevel(Deflater.BEST_COMPRESSION); }
            };
            try (DataOutputStream opOut = new DataOutputStream(new BufferedOutputStream(gzipOut, IO_BUF));
                 RandomAccessFile targetRaf = new RandomAccessFile(targetApk, "r")) {
                byte[] copyBuf = new byte[IO_BUF];
                long cursor = 0L;
                long pendingCopyBase = -1L;
                long pendingCopyLen = 0L;

                for (CopyMatch m : matches) {
                    if (m.targetStart > cursor) {
                        if (pendingCopyLen > 0L) {
                            opOut.writeByte(OP_COPY);
                            opOut.writeLong(pendingCopyBase);
                            opOut.writeLong(pendingCopyLen);
                            copiedBytes += pendingCopyLen;
                            pendingCopyBase = -1L;
                            pendingCopyLen = 0L;
                        }
                        literalBytes += emitLiteral(targetRaf, opOut, copyBuf, cursor, m.targetStart - cursor);
                        cursor = m.targetStart;
                    }
                    if (pendingCopyLen > 0L && pendingCopyBase + pendingCopyLen == m.baseStart) {
                        pendingCopyLen += m.length;
                    } else {
                        if (pendingCopyLen > 0L) {
                            opOut.writeByte(OP_COPY);
                            opOut.writeLong(pendingCopyBase);
                            opOut.writeLong(pendingCopyLen);
                            copiedBytes += pendingCopyLen;
                        }
                        pendingCopyBase = m.baseStart;
                        pendingCopyLen = m.length;
                    }
                    cursor = m.targetStart + m.length;
                }
                if (pendingCopyLen > 0L) {
                    opOut.writeByte(OP_COPY);
                    opOut.writeLong(pendingCopyBase);
                    opOut.writeLong(pendingCopyLen);
                    copiedBytes += pendingCopyLen;
                }
                if (cursor < targetLen) {
                    literalBytes += emitLiteral(targetRaf, opOut, copyBuf, cursor, targetLen - cursor);
                }
                opOut.writeByte(OP_EOF);
                opOut.flush();
            }
        }

        if (verify) {
            verifyPatch(baseApk, outPatch, baseSha, targetSha, targetLen);
        }

        String patchShaHex = toHex(computeSha256(outPatch));
        System.out.println("BASE_SHA256=" + toHex(baseSha));
        System.out.println("TARGET_SHA256=" + toHex(targetSha));
        System.out.println("PATCH_SHA256=" + patchShaHex);
        System.out.println("PATCH_SIZE=" + outPatch.length());
        System.out.println("TARGET_SIZE=" + targetLen);
        System.out.println("COPIED_BYTES=" + copiedBytes);
        System.out.println("LITERAL_BYTES=" + literalBytes);
        System.out.println("MATCHED_ENTRIES=" + matches.size());
    }

    private static long emitLiteral(
            RandomAccessFile targetRaf,
            DataOutputStream opOut,
            byte[] buf,
            long start,
            long length
    ) throws IOException {
        long rem = length;
        long pos = start;
        long written = 0L;
        while (rem > 0L) {
            int chunk = (int) Math.min(rem, MAX_LITERAL_CHUNK);
            opOut.writeByte(OP_LITERAL);
            opOut.writeInt(chunk);
            targetRaf.seek(pos);
            int chunkRem = chunk;
            while (chunkRem > 0) {
                int n = targetRaf.read(buf, 0, Math.min(chunkRem, buf.length));
                if (n <= 0) throw new EOFException("Unexpected EOF reading target APK at " + pos);
                opOut.write(buf, 0, n);
                pos += n;
                chunkRem -= n;
            }
            written += chunk;
            rem -= chunk;
        }
        return written;
    }

    private static void verifyPatch(
            File baseApk,
            File patchFile,
            byte[] expectedBaseSha,
            byte[] expectedTargetSha,
            long expectedTargetLen
    ) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        long totalOut = 0L;
        try (FileInputStream rawFis = new FileInputStream(patchFile)) {
            byte[] headerBytes = rawFis.readNBytes(84);
            if (headerBytes.length != 84) throw new IOException("Truncated header during verify");
            DataInputStream hin = new DataInputStream(new java.io.ByteArrayInputStream(headerBytes));
            byte[] magic = new byte[8];
            hin.readFully(magic);
            if (!Arrays.equals(magic, MAGIC)) throw new IOException("Bad magic during verify");
            byte[] bSha = new byte[32];
            byte[] tSha = new byte[32];
            hin.readFully(bSha);
            hin.readFully(tSha);
            long tLen = hin.readLong();
            int flags = hin.readInt();
            if (!Arrays.equals(bSha, expectedBaseSha) || !Arrays.equals(tSha, expectedTargetSha) || tLen != expectedTargetLen) {
                throw new IOException("Header metadata mismatch during verify");
            }
            InputStream opRaw = ((flags & FLAG_GZIP) != 0)
                    ? new GZIPInputStream(new BufferedInputStream(rawFis, IO_BUF), 64 * 1024)
                    : new BufferedInputStream(rawFis, IO_BUF);
            try (DataInputStream opIn = new DataInputStream(opRaw);
                 RandomAccessFile baseRaf = new RandomAccessFile(baseApk, "r")) {
                byte[] buf = new byte[IO_BUF];
                while (true) {
                    int op = opIn.read();
                    if (op == OP_EOF) {
                        if (opIn.read() != -1) {
                            throw new IOException("Unexpected trailing data after EOF during verify");
                        }
                        break;
                    }
                    if (op == OP_COPY) {
                        long off = opIn.readLong();
                        long rem = opIn.readLong();
                        baseRaf.seek(off);
                        while (rem > 0L) {
                            int n = baseRaf.read(buf, 0, (int) Math.min(rem, buf.length));
                            if (n <= 0) throw new EOFException("Base EOF during verify");
                            md.update(buf, 0, n);
                            rem -= n;
                            totalOut += n;
                        }
                    } else if (op == OP_LITERAL) {
                        int rem = opIn.readInt();
                        while (rem > 0) {
                            int want = Math.min(rem, buf.length);
                            opIn.readFully(buf, 0, want);
                            md.update(buf, 0, want);
                            rem -= want;
                            totalOut += want;
                        }
                    } else {
                        throw new IOException("Unknown op during verify: " + op);
                    }
                }
            }
        }
        if (totalOut != expectedTargetLen) {
            throw new IOException("Verify length mismatch: " + totalOut + " != " + expectedTargetLen);
        }
        byte[] actualTargetSha = md.digest();
        if (!Arrays.equals(actualTargetSha, expectedTargetSha)) {
            throw new IOException("Verify SHA-256 mismatch! Got " + toHex(actualTargetSha));
        }
    }

    private static List<ZipSpan> parseZipSpans(File apkFile) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(apkFile, "r")) {
            long fileLen = raf.length();
            if (fileLen < 22L) return new ArrayList<>();
            int searchSize = (int) Math.min(fileLen, 65557L);
            byte[] tail = new byte[searchSize];
            long tailStart = fileLen - searchSize;
            raf.seek(tailStart);
            raf.readFully(tail);

            int eocdPos = -1;
            for (int i = searchSize - 22; i >= 0; i--) {
                if (tail[i] == 0x50 && tail[i + 1] == 0x4B && tail[i + 2] == 0x05 && tail[i + 3] == 0x06) {
                    int commentLen = u16(tail, i + 20);
                    if (tailStart + i + 22L + commentLen == fileLen) {
                        eocdPos = i;
                        break;
                    }
                }
            }
            if (eocdPos < 0) return new ArrayList<>();

            long cdSize = u32(tail, eocdPos + 12);
            long cdOffset = u32(tail, eocdPos + 16);
            byte[] cd = new byte[(int) cdSize];
            raf.seek(cdOffset);
            raf.readFully(cd);

            List<ZipSpan> spans = new ArrayList<>(512);
            byte[] lfh = new byte[30];
            int pos = 0;
            while (pos + 46 <= cd.length) {
                if (u32(cd, pos) != 0x02014B50L) break;
                long crc = u32(cd, pos + 16);
                long compSize = u32(cd, pos + 20);
                int nameLen = u16(cd, pos + 28);
                int extraLen = u16(cd, pos + 30);
                int commentLen = u16(cd, pos + 32);
                long lfhOff = u32(cd, pos + 42);
                int nameEnd = pos + 46 + nameLen;
                if (nameEnd > cd.length) break;
                String name = new String(cd, pos + 46, nameLen, StandardCharsets.UTF_8);

                if (lfhOff + 30L <= fileLen) {
                    raf.seek(lfhOff);
                    raf.readFully(lfh);
                    if (u32(lfh, 0) == 0x04034B50L) {
                        int lfhName = u16(lfh, 26);
                        int lfhExtra = u16(lfh, 28);
                        long dataStart = lfhOff + 30L + lfhName + lfhExtra;
                        if (dataStart + compSize <= fileLen) {
                            spans.add(new ZipSpan(name, crc, lfhOff, dataStart, compSize));
                        }
                    }
                }
                pos = nameEnd + extraLen + commentLen;
            }
            return spans;
        }
    }

    private static boolean rangesEqual(
            RandomAccessFile a, long offA,
            RandomAccessFile b, long offB,
            long len, byte[] bufA, byte[] bufB
    ) throws IOException {
        a.seek(offA);
        b.seek(offB);
        long rem = len;
        while (rem > 0L) {
            int want = (int) Math.min(rem, bufA.length);
            a.readFully(bufA, 0, want);
            b.readFully(bufB, 0, want);
            if (!Arrays.equals(bufA, 0, want, bufB, 0, want)) return false;
            rem -= want;
        }
        return true;
    }

    private static byte[] computeSha256(File f) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        try (FileInputStream in = new FileInputStream(f)) {
            byte[] buf = new byte[IO_BUF];
            int n;
            while ((n = in.read(buf)) >= 0) {
                md.update(buf, 0, n);
            }
        }
        return md.digest();
    }

    private static int u16(byte[] b, int o) {
        return (b[o] & 0xFF) | ((b[o + 1] & 0xFF) << 8);
    }

    private static long u32(byte[] b, int o) {
        return (b[o] & 0xFFL)
                | ((b[o + 1] & 0xFFL) << 8)
                | ((b[o + 2] & 0xFFL) << 16)
                | ((b[o + 3] & 0xFFL) << 24);
    }

    private static String toHex(byte[] bytes) {
        char[] digits = "0123456789abcdef".toCharArray();
        char[] out = new char[bytes.length * 2];
        for (int i = 0; i < bytes.length; i++) {
            int v = bytes[i] & 0xFF;
            out[i * 2] = digits[v >>> 4];
            out[i * 2 + 1] = digits[v & 0x0F];
        }
        return new String(out);
    }
}
