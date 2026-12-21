import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine.DetectedFaceCandidate;
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine;
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox;
import com.luminagallery.drive.data.repository.ai.RecognitionRecovery;
import com.luminagallery.drive.data.repository.ai.ScrfdFaceDecoder;
import java.io.*;
import java.util.*;

/** Replays cache_scrfd_replay.py output through the actual Kotlin decoder.
 * Counts confident proposals at IoU >= 0.5. Excludes ML Kit, contour verification,
 * person cues, portrait retries, background classification and identity matching. */
final class ScrfdReplay {
    private static final RecognitionRecovery RECOVERY = RecognitionRecovery.INSTANCE;
    private static final float STRONG = ScrfdFaceDecoder.DEFAULT_MIN_SCORE;

    static List<DetectedFaceCandidate> decode(DataInputStream in, int w, int h, int size) throws IOException {
        int x = in.readInt(), y = in.readInt(), dw = in.readInt(), dh = in.readInt();
        var layers = new ArrayList<ScrfdFaceDecoder.StrideOutputs>();
        for (int stride : new int[]{8, 16, 32}) {
            int n = 2 * (size / stride) * (size / stride);
            int hits = in.readInt();
            if (hits < 0 || hits > n) throw new IOException("Invalid number of anchors");
            int[] ids = new int[hits];
            for (int i = 0; i < hits; i++) ids[i] = in.readInt();
            var layer = new ScrfdFaceDecoder.StrideOutputs(stride, new float[n], new float[4*n], new float[10*n]);
            for (float[] dest : List.of(layer.getScores(), layer.getBboxes(), layer.getKps())) {
                int cols = dest.length / n;
                for (int id : ids) for (int k = 0; k < cols; k++) dest[id*cols+k] = in.readFloat();
            }
            layers.add(layer);
        }
        return ScrfdFaceDecoder.INSTANCE.decode(layers, x, y, dw, dh, w, h, 0.50f, 1f, size);
    }

    static float iou(FaceBox a, FaceBox b) {
        return PersonMemoryEngine.INSTANCE.computeIoU(a, b);
    }

    static final class Counts {
        int found, total, falsePositives, found32, total32;

        void add(List<DetectedFaceCandidate> predictions, List<FaceBox> truth,
                 List<FaceBox> ignored, int w, int h) {
            boolean[] used = new boolean[truth.size()];
            total += truth.size();
            for (var b : truth) if (Math.round(b.getHeight()*h) >= 32) total32++;
            var sorted = new ArrayList<>(predictions);
            sorted.sort(Comparator.comparing(DetectedFaceCandidate::getScrfdConfidence).reversed());
            for (var pred : sorted) {
                if (pred.getScrfdConfidence() < STRONG) continue;
                var box = pred.toNormalizedBox(w, h);
                int best = -1;
                float high = 0f;
                for (int i = 0; i < truth.size(); i++) {
                    float overlap = iou(box, truth.get(i));
                    if (!used[i] && overlap >= .5f && overlap > high) {
                        high = overlap;
                        best = i;
                    }
                }
                if (best >= 0) {
                    used[best] = true;
                    found++;
                    if (Math.round(truth.get(best).getHeight()*h) >= 32) found32++;
                } else if (ignored.stream().noneMatch(b -> iou(box, b) >= .5f)) falsePositives++;
            }
        }

        void print(String mode) {
            System.out.printf(Locale.ROOT, "%s TP=%d FP=%d total=%d precision=%.2f recall=%.2f recall32=%.2f (%d/%d)%n",
                mode, found, falsePositives, total, 100.0*found/(found+falsePositives),
                100.0*found/total, 100.0*found32/total32, found32, total32);
        }
    }

    public static void main(String[] args) throws IOException {
        Counts before = new Counts(), after = new Counts();
        try (var in = new DataInputStream(new BufferedInputStream(new FileInputStream(args[0])))) {
            if (in.readInt() != 1) throw new IOException("Unsupported cache version");
            int photos = in.readInt(), rescans = 0;
            for (int row = 0; row < photos; row++) {
                int w = in.readInt(), h = in.readInt(), valid = in.readInt(), ignored = in.readInt();
                var truth = new ArrayList<FaceBox>();
                var skip = new ArrayList<FaceBox>();
                for (int k = 0; k < valid + ignored; k++) {
                    (k < valid ? truth : skip).add(new FaceBox(in.readInt()/(float)w, in.readInt()/(float)h,
                        in.readInt()/(float)w, in.readInt()/(float)h));
                }
                var primary = decode(in, w, h, 640);
                var detail = decode(in, w, h, 960);
                var previous = new ArrayList<>(primary);
                var updated = primary;
                if (RECOVERY.needsStandardGroupDetail(false, Math.max(w, h), 512L << 20, primary.size(),
                        primary.stream().anyMatch(f -> f.getWidth() < w * .085f))) {
                    rescans++;
                    // Historical overlap-only baseline on the same input tensors.
                    var all = primary.stream().map(f -> f.toNormalizedBox(w, h)).toList();
                    var peers = primary.stream().filter(f -> f.getScrfdConfidence() >= STRONG)
                        .map(f -> f.toNormalizedBox(w, h)).toList();
                    for (var hit : detail) {
                        var box = hit.toNormalizedBox(w, h);
                        if (box.getWidth() < .12f && all.stream().noneMatch(b -> iou(b, box) >= .30f)
                                && RECOVERY.nearGroup(box, peers, hit.getScrfdConfidence() < STRONG)) previous.add(hit);
                    }
                    updated = RECOVERY.mergeGroupDetail(primary, detail, w, h);
                }
                before.add(previous, truth, skip, w, h);
                after.add(updated, truth, skip, w, h);
            }
            System.out.printf("photos=%d detail=%d%n", photos, rescans);
        }
        before.print("overlap-only");
        after.print("landmarks");
    }
}
