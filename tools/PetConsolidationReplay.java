import com.luminagallery.drive.data.local.entity.PersonClusterEntity;
import com.luminagallery.drive.data.repository.ai.DogProfileMetric;
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine;
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.*;
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine;
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * Replays real DogFaceNet (200 dogs x 4 views) and Oxford-IIIT 12-breed Cat (144 cats x 4 views)
 * embeddings through the compiled PetRecognitionEngine, DogProfileMetric, and FaceClusteringEngine.
 */
final class PetConsolidationReplay {
    private static final FaceClusteringEngine FACE = FaceClusteringEngine.INSTANCE;
    private static final PetRecognitionEngine PET = PetRecognitionEngine.INSTANCE;
    private static final int DINO_DIM = 384;
    private static final int PET_DIM = PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM; // 608
    private static final int COAT_DIM = PetRecognitionEngine.PET_EMBEDDING_DIM; // 224

    private static float[][] readFloatRows(Path path, int cols) throws IOException {
        byte[] bytes = Files.readAllBytes(path);
        var buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        int rows = buf.remaining() / cols;
        if (buf.remaining() != rows * cols) {
            throw new IOException("Unexpected float count in " + path + ": " + buf.remaining());
        }
        float[][] out = new float[rows][cols];
        for (int i = 0; i < rows; i++) buf.get(out[i]);
        return out;
    }

    private static float[] packPet608(float[] dino384) {
        float[] u = FACE.l2Normalize(dino384);
        float[] out = new float[PET_DIM];
        System.arraycopy(u, 0, out, COAT_DIM, DINO_DIM);
        return out;
    }

    private static ClusterCandidate petProfile(
            String id,
            List<Integer> members,
            float[][] emb608,
            float[][] heads384,
            String entityKind,
            boolean includeMultiHeadBank
    ) {
        var refs = new ArrayList<float[]>(members.size());
        var seeds = new ArrayList<FacePrototypeSeed>(members.size());
        var photos = new HashSet<String>(members.size());
        var rawHeads = new ArrayList<float[]>(members.size());
        for (int idx : members) {
            refs.add(emb608[idx]);
            seeds.add(new FacePrototypeSeed(emb608[idx], FaceAgeBand.STANDARD, idx * 1000L, 0.85f, false));
            photos.add("img-" + idx);
            if (heads384 != null && heads384[idx] != null) {
                rawHeads.add(FACE.l2Normalize(heads384[idx]));
            }
        }
        float[] headCentroid = rawHeads.isEmpty() ? null : FACE.averageNormalizedEmbeddings(rawHeads);
        List<float[]> headBank = List.of();
        if (includeMultiHeadBank && !rawHeads.isEmpty()) {
            var chosen = new ArrayList<float[]>(4);
            chosen.add(rawHeads.get(0));
            while (chosen.size() < 4 && chosen.size() < rawHeads.size()) {
                float[] best = null;
                float lowestMax = Float.MAX_VALUE;
                for (float[] h : rawHeads) {
                    float maxS = -1f;
                    for (float[] c : chosen) {
                        float s = FACE.cosineSimilarity(h, c);
                        if (s > maxS) maxS = s;
                    }
                    if (maxS < 0.94f && maxS < lowestMax) {
                        lowestMax = maxS;
                        best = h;
                    }
                }
                if (best == null) break;
                chosen.add(best);
            }
            headBank = chosen;
        }
        return new ClusterCandidate(
                id,
                FACE.averageNormalizedEmbeddings(refs),
                refs.size(),
                false,
                photos,
                null,
                entityKind,
                FaceAgeBand.STANDARD,
                0L,
                members.size() * 1000L,
                refs.subList(0, Math.min(5, refs.size())),
                FACE.buildPrototypeBankFromFaces(seeds, FaceClusteringEngine.MAX_PROTOTYPES_PER_PET, true),
                List.of(),
                Map.of(),
                List.of(),
                Set.of(),
                Set.of(),
                false,
                false,
                headCentroid,
                0,
                headBank
        );
    }

    private static int[] scoreGroups(Collection<List<Integer>> groups, int numPets, int views, int petsPerBreed) {
        int mixed = 0, whole = 0, extra = 0, wrongPairs = 0, sameBreedWrong = 0;
        int grouped = 0, cleanGrouped = 0, pairs = 0;
        int[] frags = new int[numPets];
        for (var g : groups) {
            var set = new HashSet<Integer>();
            for (int idx : g) set.add(idx / views);
            for (int p : set) frags[p]++;
            if (set.size() > 1) mixed++;
            else if (g.size() == views) whole++;
            if (g.size() >= 2) {
                grouped += g.size();
                if (set.size() == 1) cleanGrouped += g.size();
                pairs += g.size() * (g.size() - 1) / 2;
            }
            for (int i : g) {
                for (int j : g) {
                    if (j < i && (i / views) != (j / views)) {
                        wrongPairs++;
                        if (petsPerBreed > 0 && ((i / views) / petsPerBreed) == ((j / views) / petsPerBreed)) {
                            sameBreedWrong++;
                        }
                    }
                }
            }
        }
        for (int f : frags) extra += f - 1;
        return new int[]{whole, extra, mixed, wrongPairs, sameBreedWrong, grouped, cleanGrouped, pairs - wrongPairs};
    }

    private static void runPetReplay(
            String tag,
            float[][] emb608,
            float[][] heads384,
            int numPets,
            int views,
            int petsPerBreed,
            PetSpecies species,
            int seed,
            boolean split211,
            boolean includeMultiHeadBank,
            boolean runAlphaQe
    ) {
        String entityKind = species.getEntityKind();
        var groups = new LinkedHashMap<String, List<Integer>>();
        var profiles = new LinkedHashMap<String, ClusterCandidate>();
        int initialClusters;
        if (!split211) {
            var order = new ArrayList<Integer>(numPets * views);
            for (int i = 0; i < numPets * views; i++) order.add(i);
            Collections.shuffle(order, new Random(seed));
            for (int idx : order) {
                var headVec = heads384 != null ? heads384[idx] : null;
                var ctx = new PhotoMatchContext(idx * 1000L, null, null, Set.of(), null, false, null, null, headVec);
                var candList = new ArrayList<ClusterCandidate>(profiles.values());
                var match = PET.findBestMatchingPetCluster(species, emb608[idx], candList, Set.of(), ctx, true, null, Set.of());
                String id = match == null ? ("p-" + idx) : match.getPersonId();
                var g = groups.computeIfAbsent(id, k -> new ArrayList<>());
                g.add(idx);
                profiles.put(id, petProfile(id, g, emb608, heads384, entityKind, includeMultiHeadBank));
            }
            initialClusters = groups.size();
        } else {
            var rng = new Random(seed);
            for (int p = 0; p < numPets; p++) {
                var perm = new ArrayList<Integer>(views);
                for (int v = 0; v < views; v++) perm.add(p * views + v);
                Collections.shuffle(perm, rng);
                String idA = "s-" + p + "-a";
                var gA = new ArrayList<>(List.of(perm.get(0), perm.get(1)));
                groups.put(idA, gA);
                profiles.put(idA, petProfile(idA, gA, emb608, heads384, entityKind, includeMultiHeadBank));
                for (int k = 2; k < views; k++) {
                    String idS = "s-" + p + "-" + k;
                    var gS = new ArrayList<>(List.of(perm.get(k)));
                    groups.put(idS, gS);
                    profiles.put(idS, petProfile(idS, gS, emb608, heads384, entityKind, includeMultiHeadBank));
                }
            }
            initialClusters = groups.size();
        }

        for (int pass = 0; pass < 4; pass++) {
            var plans = FACE.findGlobalGraphConsolidationGroups(new ArrayList<>(profiles.values()), Set.of(), 850);
            if (plans.isEmpty()) break;
            for (var plan : plans) {
                String id = plan.getTargetPersonId();
                var g = groups.get(id);
                if (g == null) continue;
                for (String from : plan.getSourcePersonIds()) {
                    var rem = groups.remove(from);
                    if (rem != null) g.addAll(rem);
                    profiles.remove(from);
                }
                profiles.put(id, petProfile(id, g, emb608, heads384, entityKind, includeMultiHeadBank));
            }
        }
        int afterGraphClusters = groups.size();
        int aqeOk = 0, aqeWrong = 0;
        if (runAlphaQe) {
            var anchors = new ArrayList<ClusterCandidate>();
            var smallFaces = new ArrayList<RetroactiveFaceCandidate>();
            var memberToGroupKey = new HashMap<Integer, String>();
            for (var e : groups.entrySet()) {
                var c = profiles.get(e.getKey());
                if (c.getSampleCount() >= 3) {
                    anchors.add(c);
                } else if (e.getValue().size() <= 2) {
                    for (int idx : e.getValue()) {
                        memberToGroupKey.put(idx, e.getKey());
                        smallFaces.add(new RetroactiveFaceCandidate(
                                "f-" + idx, "img-" + idx, e.getKey(), emb608[idx], 0.85f,
                                FaceAgeBand.STANDARD, idx * 1000L, null, 0f, 0f, 0f, 0f,
                                Set.of(), null, null, null, null, null,
                                heads384 != null ? heads384[idx] : null, entityKind
                        ));
                    }
                }
            }
            var moves = FACE.refineUnconfirmedFaceAssignments(
                    anchors, smallFaces, Set.of(), Map.of(), 2.0, new ArrayList<>(profiles.values()));
            for (var m : moves) {
                int idx = Integer.parseInt(m.getFaceId().substring(2));
                var srcList = groups.get(m.getSourcePersonId());
                var dstList = groups.get(m.getTargetPersonId());
                if (srcList == null || dstList == null) continue;
                int dstPet = dstList.get(0) / views;
                if (idx / views == dstPet) aqeOk++; else aqeWrong++;
                srcList.remove(Integer.valueOf(idx));
                if (srcList.isEmpty()) {
                    groups.remove(m.getSourcePersonId());
                    profiles.remove(m.getSourcePersonId());
                } else {
                    profiles.put(m.getSourcePersonId(), petProfile(m.getSourcePersonId(), srcList, emb608, heads384, entityKind, includeMultiHeadBank));
                }
                dstList.add(idx);
                profiles.put(m.getTargetPersonId(), petProfile(m.getTargetPersonId(), dstList, emb608, heads384, entityKind, includeMultiHeadBank));
            }
        }
        int[] stats = scoreGroups(groups.values(), numPets, views, petsPerBreed);
        System.out.printf("%s,seed=%d,init=%d,post_graph=%d,final=%d,whole=%d/%d,extra=%d,mixed=%d,wrong_pairs=%d,same_breed_wrong=%d,aqe_ok=%d,aqe_wrong=%d,grouped=%d,clean_grouped=%d,correct_pairs=%d,photos=%d,true_pairs=%d%n",
                tag, seed, initialClusters, afterGraphClusters, groups.size(),
                stats[0], numPets, stats[1], stats[2], stats[3], stats[4], aqeOk, aqeWrong,
                stats[5], stats[6], stats[7], numPets * views, numPets * views * (views - 1) / 2);
    }

    public static void main(String[] args) throws IOException {
        String mode = args[0];
        Path dataPath = Path.of(args[1]);
        if (mode.equals("dogs")) {
            float[][] raw = readFloatRows(dataPath, DINO_DIM);
            int numDogs = raw.length / 4;
            float[][] emb608 = new float[raw.length][];
            for (int i = 0; i < raw.length; i++) emb608[i] = packPet608(raw[i]);
            float probeAdj = DogProfileMetric.INSTANCE.pairAdjustment(
                    emb608[0], emb608[1], FACE.cosineSimilarity(emb608[0], emb608[1]));
            System.out.printf("# dogs=%d dog_metric_loaded=%s sample_pair_adj=%.5f%n",
                    numDogs, Math.abs(probeAdj) > 1e-7f, probeAdj);
            boolean aqe = args.length > 2 && Boolean.parseBoolean(args[2]);
            String prefix = args.length > 3 ? args[3] : "dogs";
            for (int seed = 1; seed <= 3; seed++) {
                runPetReplay(prefix + "-seq", emb608, null, numDogs, 4, 0, PetSpecies.DOG, seed, false, false, aqe);
                runPetReplay(prefix + "-split211", emb608, null, numDogs, 4, 0, PetSpecies.DOG, seed, true, false, aqe);
            }
        } else if (mode.equals("cats")) {
            // Packed rows: [body_384, head_384] per photo (768 floats per row), 4 views per cat, 12 breeds.
            float[][] raw = readFloatRows(dataPath, DINO_DIM * 2);
            int numCats = raw.length / 4;
            int petsPerBreed = Integer.parseInt(args[2]);
            boolean useHeadBank = Boolean.parseBoolean(args[3]);
            boolean useAqe = Boolean.parseBoolean(args[4]);
            String prefix = args.length > 5 ? args[5] : "cats";
            float[][] emb608 = new float[raw.length][];
            float[][] heads384 = new float[raw.length][];
            for (int i = 0; i < raw.length; i++) {
                float[] body = Arrays.copyOfRange(raw[i], 0, DINO_DIM);
                float[] head = Arrays.copyOfRange(raw[i], DINO_DIM, DINO_DIM * 2);
                emb608[i] = packPet608(body);
                heads384[i] = FACE.l2Normalize(head);
            }
            for (int seed = 1; seed <= 3; seed++) {
                runPetReplay(prefix + "-seq", emb608, heads384, numCats, 4, petsPerBreed, PetSpecies.CAT, seed, false, useHeadBank, useAqe);
                runPetReplay(prefix + "-split211", emb608, heads384, numCats, 4, petsPerBreed, PetSpecies.CAT, seed, true, useHeadBank, useAqe);
            }
        } else {
            throw new IllegalArgumentException("Unknown mode: " + mode);
        }
    }
}
