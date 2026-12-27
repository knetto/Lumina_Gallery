import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine;
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.*;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/** Replays ordinary, unnamed adult photos through the compiled app matcher and global graph. */
final class FaceBackboneReplay {
    private static final FaceClusteringEngine ENGINE = FaceClusteringEngine.INSTANCE;
    private static final int DIM = 512;

    private static float[][] read(Path root, String name) throws IOException {
        var data = ByteBuffer.wrap(Files.readAllBytes(root.resolve(name + ".dat")))
                .order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        if (data.remaining() != (70 * 8 + 83 * 6) * DIM) throw new IOException("Unexpected size for " + name);
        float[][] rows = new float[data.remaining() / DIM][DIM];
        for (var row : rows) data.get(row);
        return rows;
    }

    private static ClusterCandidate profile(String id, List<Integer> members, float[][] x, int modelVersion, boolean usePhotoIds) {
        var refs = new ArrayList<float[]>();
        var seeds = new ArrayList<FacePrototypeSeed>();
        var photos = new HashSet<String>();
        for (int i : members) {
            refs.add(x[i]);
            seeds.add(new FacePrototypeSeed(x[i], FaceAgeBand.STANDARD, 0, .85f));
            if (usePhotoIds) photos.add("p-" + i);
        }
        return new ClusterCandidate(
                id,
                ENGINE.averageNormalizedEmbeddings(refs),
                refs.size(),
                false,
                photos,
                null,
                "HUMAN",
                FaceAgeBand.STANDARD,
                0,
                0,
                refs.subList(0, Math.min(5, refs.size())),
                ENGINE.buildPrototypeBankFromFaces(seeds, 18, false),
                List.of(),
                Map.of(),
                List.of(),
                Set.of(),
                Set.of(),
                false,
                false,
                null,
                modelVersion,
                List.of()
        );
    }

    private static void run(String label, float[][] x, float[][] verifier, int modelVersion, int seed,
                            int start, int count, int views) {
        var order = new ArrayList<Integer>();
        for (int i = start; i < start + count * views; i++) order.add(i);
        Collections.shuffle(order, new Random(seed));
        var groups = new LinkedHashMap<String, List<Integer>>();
        var profiles = new LinkedHashMap<String, ClusterCandidate>();
        for (int i : order) {
            var query = new PhotoFaceForAssignment(0, x[i], .85f, FaceAgeBand.STANDARD, 0,
                    Set.of(), new PhotoMatchContext(), false, false, false, false);
            var result = ENGINE.assignPhotoFacesToClusters(List.of(query),
                    new ArrayList<>(profiles.values()), Set.of(), Set.of()).get(0);
            String id = result == null ? Integer.toString(i) : result.getPersonId();
            var group = groups.computeIfAbsent(id, k -> new ArrayList<>());
            group.add(i);
            profiles.put(id, profile(id, group, x, modelVersion, false));
        }
        int initial = groups.size();
        for (int pass = 0; pass < 4; pass++) {
            var plans = ENGINE.findGlobalGraphConsolidationGroups(new ArrayList<>(profiles.values()), Set.of(), 850);
            if (plans.isEmpty()) break;
            for (var plan : plans) {
                var id = plan.getTargetPersonId();
                var group = groups.get(id);
                for (String from : plan.getSourcePersonIds()) {
                    group.addAll(groups.remove(from));
                    profiles.remove(from);
                }
                profiles.put(id, profile(id, group, x, modelVersion, false));
            }
        }
        int checked = 0, accepted = 0;
        if (verifier != null) {
            boolean useLvVerifier = label.startsWith("ada101_lvs");
            for (var pair : ENGINE.findAdaFaceConsolidationCandidates(new ArrayList<>(profiles.values()), Set.of(), 48, null, true)) {
                var a = groups.get(pair.getTargetPersonId());
                var b = groups.get(pair.getSourcePersonId());
                if (a == null || b == null) continue;
                checked++;
                float best = -1;
                for (int i : a.subList(0, Math.min(a.size(), 3))) {
                    for (int j : b.subList(0, Math.min(b.size(), 3))) {
                        best = Math.max(best, ENGINE.cosineSimilarity(verifier[i], verifier[j]));
                    }
                }
                boolean ok = useLvVerifier
                        ? ENGINE.shouldAutoMergeWithLvFaceConsensus(pair.getGlintSimilarity(), best, false)
                        : ENGINE.shouldAutoMergeWithAdaFaceConsensus(pair.getGlintSimilarity(), best, false);
                if (ok) {
                    a.addAll(groups.remove(pair.getSourcePersonId()));
                    profiles.remove(pair.getSourcePersonId());
                    profiles.put(pair.getTargetPersonId(), profile(pair.getTargetPersonId(), a, x, modelVersion, false));
                    accepted++;
                }
            }
        }
        int mixed = 0, whole = 0, extra = 0, wrongPairs = 0;
        int grouped = 0, cleanGrouped = 0, pairs = 0;
        int[] fragments = new int[count];
        for (var group : groups.values()) {
            var people = new HashSet<Integer>();
            for (int i : group) people.add((i - start) / views);
            for (int p : people) fragments[p]++;
            if (people.size() > 1) mixed++;
            else if (group.size() == views) whole++;
            if (group.size() >= 2) {
                grouped += group.size();
                if (people.size() == 1) cleanGrouped += group.size();
                pairs += group.size() * (group.size() - 1) / 2;
            }
            for (int i : group) for (int j : group) {
                if (j < i && (i - start) / views != (j - start) / views) wrongPairs++;
            }
        }
        for (int f : fragments) extra += f - 1;
        System.out.printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",
                label, seed, count, initial, whole, extra, mixed, wrongPairs, checked, accepted,
                grouped, cleanGrouped, pairs - wrongPairs, count * views, count * views * (views - 1) / 2);
    }

    private static void runManualMergeEval(String label, float[][] x, int modelVersion, boolean confirmFirstHardView) {
        var anchors = new ArrayList<ClusterCandidate>();
        var frags = new ArrayList<ClusterCandidate>();
        var personByFragId = new HashMap<String, Integer>();
        var fragIdxByPerson = new ArrayList<Integer>();
        int start = 0;
        for (int cohort = 0; cohort < 2; cohort++) {
            int count = cohort == 0 ? 70 : 83;
            int views = cohort == 0 ? 8 : 6;
            for (int p = 0; p < count; p++) {
                int pid = cohort == 0 ? p : 70 + p;
                int base = start + p * views;
                int hardMergedIdx = base;
                int hardQueryIdx = base + 1;
                var refs = new ArrayList<float[]>();
                var seeds = new ArrayList<FacePrototypeSeed>();
                var photos = new HashSet<String>();
                // Clean baseline views
                for (int v = 2; v < views; v++) {
                    int idx = base + v;
                    refs.add(x[idx]);
                    seeds.add(new FacePrototypeSeed(x[idx], FaceAgeBand.STANDARD, v * 1000L, .88f, false));
                    photos.add("p-" + idx);
                }
                // Manually merged / confirmed hard view 0 (e.g. sunglasses/lowlight/tilt)
                refs.add(x[hardMergedIdx]);
                seeds.add(new FacePrototypeSeed(x[hardMergedIdx], FaceAgeBand.STANDARD, 50000L, .70f, confirmFirstHardView));
                photos.add("p-" + hardMergedIdx);
                var centroid = ENGINE.averageNormalizedEmbeddings(refs);
                var bank = ENGINE.buildPrototypeBankFromFaces(seeds, 18, false);
                var anchor = new ClusterCandidate(
                        "anchor-" + pid, centroid, refs.size(), confirmFirstHardView, photos, null, "HUMAN",
                        FaceAgeBand.STANDARD, 0, 50000L, refs.subList(0, Math.min(5, refs.size())), bank,
                        List.of(), Map.of(), List.of(), Set.of(), Set.of(),
                        false, confirmFirstHardView, null, modelVersion, List.of()
                );
                anchors.add(anchor);
                var fragCentroid = x[hardQueryIdx];
                String fid = "frag-" + pid;
                var frag = new ClusterCandidate(
                        fid, fragCentroid, 1, false, Set.of("p-" + hardQueryIdx), null, "HUMAN",
                        FaceAgeBand.STANDARD, 60000L, 60000L, List.of(fragCentroid),
                        List.of(new FacePrototype(fragCentroid, FaceAgeBand.STANDARD, 60000L, 60000L, 1, false)),
                        List.of(), Map.of(), List.of(), Set.of(), Set.of(),
                        false, false, null, modelVersion, List.of()
                );
                frags.add(frag);
                personByFragId.put(fid, pid);
                fragIdxByPerson.add(hardQueryIdx);
            }
            start += count * views;
        }
        int onlineCorrect = 0, onlineWrong = 0;
        for (int pid = 0; pid < 153; pid++) {
            int qIdx = fragIdxByPerson.get(pid);
            var query = new PhotoFaceForAssignment(0, x[qIdx], .70f, FaceAgeBand.STANDARD, 60000L,
                    Set.of(), new PhotoMatchContext(), false, false, false, false);
            var match = ENGINE.assignPhotoFacesToClusters(List.of(query), anchors, Set.of(), Set.of()).get(0);
            if (match != null) {
                if (("anchor-" + pid).equals(match.getPersonId())) onlineCorrect++;
                else onlineWrong++;
            }
        }
        var all = new ArrayList<ClusterCandidate>(anchors.size() + frags.size());
        all.addAll(anchors);
        all.addAll(frags);
        int consCorrect = 0, consWrong = 0;
        var seenMerged = new HashSet<String>();
        for (var m : ENGINE.findAutoConsolidationPairs(all, Set.of(), null)) {
            String aId = m.getTargetPersonId();
            String bId = m.getSourcePersonId();
            if (aId.startsWith("anchor-") && bId.startsWith("frag-") && seenMerged.add(bId)) {
                int aPid = Integer.parseInt(aId.substring("anchor-".length()));
                int bPid = personByFragId.getOrDefault(bId, -1);
                if (aPid == bPid) consCorrect++;
                else consWrong++;
            } else if (aId.startsWith("frag-") && bId.startsWith("anchor-") && seenMerged.add(aId)) {
                int bPid = Integer.parseInt(bId.substring("anchor-".length()));
                int aPid = personByFragId.getOrDefault(aId, -1);
                if (aPid == bPid) consCorrect++;
                else consWrong++;
            } else {
                consWrong++;
            }
        }
        System.out.printf("MANUAL,%s,confirm=%s,people=%d,online_ok=%d,online_wrong=%d,auto_cons_ok=%d,auto_cons_wrong=%d%n",
                label, confirmFirstHardView, anchors.size(), onlineCorrect, onlineWrong, consCorrect, consWrong);
    }

    public static void main(String[] args) throws IOException {
        if (args.length >= 3 && args[0].equals("--manual-merge")) {
            Path root = Path.of(args[1]);
            for (String spec : Arrays.copyOfRange(args, 2, args.length)) {
                int at = spec.indexOf('@');
                String name = at >= 0 ? spec.substring(0, at) : spec;
                int ver = at >= 0 ? Integer.parseInt(spec.substring(at + 1)) : 0;
                var x = read(root, name);
                runManualMergeEval(spec, x, ver, false);
                runManualMergeEval(spec, x, ver, true);
            }
            return;
        }
        Path root = Path.of(args[0]);
        System.out.println("model,seed,people,initial,whole,extra,mixed,wrong_pairs,checked,accepted,grouped,clean_grouped,correct_pairs,photos,true_pairs");
        for (String spec : Arrays.copyOfRange(args, 1, args.length)) {
            int at = spec.indexOf('@');
            String name = at >= 0 ? spec.substring(0, at) : spec;
            int ver = at >= 0 ? Integer.parseInt(spec.substring(at + 1)) : 0;
            boolean both = name.equals("both");
            boolean adaLv = name.equals("ada101_lvs");
            var x = read(root, adaLv ? "ada101fp16" : (both ? "glint" : name));
            var verifier = adaLv ? read(root, "lvs") : (both ? read(root, "ada") : null);
            for (int seed = 1; seed <= 3; seed++) {
                run(spec, x, verifier, ver, seed, 0, 70, 8);
                run(spec, x, verifier, ver, seed, 560, 83, 6);
            }
        }
    }
}
