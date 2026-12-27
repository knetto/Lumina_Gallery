import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine;
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.*;

/** Leave-one-out replay of visual-only DogFaceNet profiles using the compiled app matcher. */
class PetProfileReplay {
    private static final int VIEWS = 4;
    private static final int OFFSET = 224;

    public static void main(String[] args) throws Exception {
        var dog = PetRecognitionEngine.PetSpecies.DOG;
        for (String file : args) {
            var bytes = Files.readAllBytes(Path.of(file));
            int features = Integer.getInteger("lumina.features", 384);
            if (features != 384 && features != 768 && features != 1152) {
                throw new IllegalArgumentException("Expected 384, 768, or 1152 features");
            }
            int stride = VIEWS * features * Float.BYTES;
            if (bytes.length == 0 || bytes.length % stride != 0) throw new IllegalArgumentException(file);
            var data = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            int count = bytes.length / stride;
            float[][][] images = new float[count][VIEWS][OFFSET + features];
            var scores = ByteBuffer.allocate(count * count * VIEWS * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            for (var views : images) {
                for (var vector : views) data.get(vector, OFFSET, features);
            }
            int correct = 0, wrong = 0, unassigned = 0;
            int first = 0, absentErrors = 0;
            try (var audit = new PrintWriter(file + ".audit.csv")) {
                audit.println("dog,view,rank,correctScore,bestRival,secondRival,accepted,absentAccepted");
                for (int heldOut = 0; heldOut < VIEWS; heldOut++) {
                    var profiles = new ArrayList<ClusterCandidate>();
                    for (int i = 0; i < count; i++) {
                        var bank = new ArrayList<FacePrototype>();
                        float[] mean = new float[OFFSET + features];
                        for (int j = 0; j < VIEWS; j++) {
                            if (j == heldOut) continue;
                            var vector = images[i][j];
                            bank.add(new FacePrototype(vector, FaceAgeBand.STANDARD, 0, 0, 1));
                            for (int k = OFFSET; k < mean.length; k++) mean[k] += vector[k] / (VIEWS - 1);
                        }
                        profiles.add(new ClusterCandidate(Integer.toString(i), mean, bank.size(), false,
                            Set.of(), null, dog.getEntityKind(), FaceAgeBand.STANDARD, 0, 0, List.of(),
                            bank, List.of(), Map.of(), List.of(), Set.of(), Set.of(), false, false));
                    }
                    for (int i = 0; i < count; i++) {
                        var query = images[i][heldOut];
                        var context = new PhotoMatchContext();
                        var engine = PetRecognitionEngine.INSTANCE;
                        float qInv = com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.INSTANCE.computeInvNorm$app(query);
                        float correctScore = engine.evaluatePetAgainstCandidate$app(
                            query, context, profiles.get(i), null, qInv, null, null).getEffectiveSim();
                        float best = -1, second = -1;
                        int rank = 1;
                        for (int j = 0; j < count; j++) {
                            float score = i == j ? correctScore : engine.evaluatePetAgainstCandidate$app(
                                query, context, profiles.get(j), null, qInv, null, null).getEffectiveSim();
                            scores.putFloat(score);
                            if (i == j) continue;
                            if (score >= correctScore) rank++;
                            if (score > best) {
                                second = best;
                                best = score;
                            } else if (score > second) second = score;
                        }
                        if (rank == 1) first++;
                        var absent = engine.findBestMatchingPetCluster(dog, query, profiles,
                            Set.of(Integer.toString(i)), context, true, null, Set.of());
                        if (absent != null) absentErrors++;
                        var match = PetRecognitionEngine.INSTANCE.findBestMatchingPetCluster(
                            dog, images[i][heldOut], profiles, Set.of(), new PhotoMatchContext(), true, null, Set.of());
                        if (match == null) unassigned++;
                        else if (match.getPersonId().equals(Integer.toString(i))) correct++;
                        else wrong++;
                        audit.printf(java.util.Locale.ROOT, "%d,%d,%d,%.9f,%.9f,%.9f,%s,%s%n", i, heldOut,
                            rank, correctScore, best, second, match == null ? "" : match.getPersonId(),
                            absent == null ? "" : absent.getPersonId());
                    }
                }
            }
            Files.write(Path.of(file + ".scores"), scores.array());
            System.out.printf("Unique first=%d, wrong when true profile blocked=%d%n", first, absentErrors);
            System.out.printf("%s correct=%d wrong=%d unassigned=%d%n", file, correct, wrong, unassigned);
        }
    }
}
