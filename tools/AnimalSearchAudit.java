import com.luminagallery.drive.data.repository.ai.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;

/** Host-only audit. Use the app's compiled tokenizer, concept bank and production ranker. */
public class AnimalSearchAudit {
    static final Path BUILD = Path.of("build");
    static final SemanticEmbeddingCodec CODEC = SemanticEmbeddingCodec.INSTANCE;
    static final List<String> QUERIES = List.of("bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "teddy bear", "bears");

    static void prompts() throws IOException {
        var model = Path.of("app/src/main/flagship_assets/siglip2_tokenizer.model");
        try (var stream = Files.newInputStream(model);
             var writer = Files.newBufferedWriter(BUILD.resolve("animal-prompts.tsv"))) {
            var tokenizer = GemmaSentencePieceTokenizer.Companion.loadFromProtobufStream(stream);
            for (String query : QUERIES) {
                writer.write(query);
                for (String prefix : List.of("this is a photo of ", "a photo of ", "")) {
                    for (long token : tokenizer.tokenize(prefix + query + ".", 64)) writer.write("\t" + token);
                }
                writer.newLine();
            }
        }
    }

    static List<float[]> probes() throws IOException {
        var bytes = Files.readAllBytes(BUILD.resolve("search-bank.bin"));
        var data = new DataInputStream(new ByteArrayInputStream(bytes));
        data.skipNBytes(12);
        var bank = Objects.requireNonNull(ConceptBankCacheCodec.INSTANCE.decode(bytes, data.readUTF(), 768));
        var probes = new ArrayList<float[]>();
        for (var scene : bank.getSmartScenes()) probes.add(scene.getSecond());
        probes.add(bank.getFaceJury()[SubjectVerificationJury.FaceConcept.REAL_HUMAN.ordinal()]);
        for (var kind : List.of(SubjectVerificationJury.PetConcept.DOG, SubjectVerificationJury.PetConcept.CAT,
                SubjectVerificationJury.PetConcept.PET_BIRD)) probes.add(bank.getPetJury()[kind.ordinal()]);
        return probes;
    }

    public static void main(String[] args) throws IOException {
        if (args.length > 0 && args[0].equals("prompts")) {
            prompts();
            return;
        }
        boolean baseline = args.length > 0 && args[0].equals("baseline");
        var blobs = new LinkedHashMap<String, byte[]>();
        var labels = new HashMap<String, List<String>>();
        for (String line : Files.readAllLines(BUILD.resolve("animal-search.tsv"))) {
            var parts = line.split("\t");
            blobs.put(parts[0], HexFormat.of().parseHex(parts[2]));
            labels.put(parts[0], Arrays.asList(parts[1].split(",")));
        }
        var queries = new LinkedHashMap<String, float[]>();
        for (String line : Files.readAllLines(BUILD.resolve("animal-queries.tsv"))) {
            var parts = line.split("\t");
            float[] vec = new float[768];
            for (int i = 0; i < vec.length; i++) vec[i] = Float.parseFloat(parts[i + 1]);
            queries.put(parts[0], vec);
        }
        System.out.println("Photos " + blobs.size() + (baseline ? " (original floor)" : " (current floor)"));
        for (boolean absent : List.of(false, true)) {
            if (absent) {
                blobs.keySet().removeIf(id -> labels.get(id).contains("23") || labels.get(id).contains("88"));
                System.out.println("No bears or teddy bears, " + blobs.size() + " photos");
            }
            var hub = CODEC.computeHubnessBaselines(blobs, probes(), 4);
            for (String query : QUERIES) {
                var index = QUERIES.indexOf(query);
                String target = index < 10 ? String.valueOf(index + 16) : index == 10 ? "88" : "23";
                if (absent && !target.equals("23")) continue;
                // In baseline mode select the default short-query floor for the same embedding.
                boolean ambiguous = query.equals("bear") || query.equals("bears");
                var ranked = CODEC.rankMatches(queries.get(!baseline && ambiguous ? "bear" : query), blobs,
                    baseline && ambiguous ? "animal" : query,
                    240, hub, List.of(), List.of());
                var accepted = ambiguous ? Set.of("23", "88") : Set.of(target);
                var expected = blobs.keySet().stream().filter(id -> !Collections.disjoint(labels.get(id), accepted)).count();
                var errors = ranked.keySet().stream().filter(id -> Collections.disjoint(labels.get(id), accepted)).toList();
                var toys = ranked.keySet().stream().filter(id -> labels.get(id).contains("88")).count();
                System.out.printf("%-20s hit %3d/%3d extra %3d toy photos returned %3d%n", query,
                    ranked.size() - errors.size(), expected, errors.size(), toys);
            }
        }
    }
}
