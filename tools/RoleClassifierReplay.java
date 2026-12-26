import java.io.BufferedReader;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine;
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand;
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceDecision;
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput;
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier;
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType;
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.SemanticGroupRoleAction;
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine;
import com.luminagallery.drive.data.repository.ai.RecognitionRecovery;

/**
 * Replays the compiled Kotlin subject/group/bystander pipeline on real extracted features.
 * Usage: java -cp <classpath> tools/RoleClassifierReplay.java <input.tsv> <out_prefix>
 */
class RoleClassifierReplay {
    static final class Row {
        String photoId, split, category, sceneTruth, label;
        int imgW, imgH, scenePersonCnt, faceIdx;
        boolean hasNoFg, hasLargerNonFaceFg, salConn;
        float maskFgCov, maxScenePh, sceneFgDepth, maxNonPersonArea, incidentalMargin;
        float s6Posed, s6Candid, s6Portrait, s6Incidental, s6Crowd, s6Printed;
        float left, top, right, bottom;
        float scrfdScore, absEulerY, roll, sharpness, contrast, edgeAcuity, minAx, maxAx;
        float matchedPh, aiSaliency, faceOnlySal, salContrast, relMaxDim, aiDepth, rawNorm, yoloScore;
        float matchedBodySal, roleMargin;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: RoleClassifierReplay <input.tsv> <out_prefix>");
            System.exit(1);
        }
        Path inPath = Path.of(args[0]);
        String outPrefix = args[1];
        Map<String, Float> gazeByKey = new HashMap<>();
        Map<String, Float> gazeYawByKey = new HashMap<>();
        if (args.length >= 3 && !args[2].isBlank()) {
            Path gazePath = Path.of(args[2]);
            try (BufferedReader gbr = Files.newBufferedReader(gazePath, StandardCharsets.UTF_8)) {
                String gline;
                while ((gline = gbr.readLine()) != null) {
                    if (gline.isBlank()) continue;
                    String[] gc = gline.split("\t");
                    if (gc.length < 3) continue;
                    String key = gc[0] + ":" + gc[1];
                    gazeByKey.put(key, Float.parseFloat(gc[2]));
                    if (gc.length >= 4) {
                        gazeYawByKey.put(key, Float.parseFloat(gc[3]));
                    }
                }
            }
        }
        Map<String, Float> poseByKey = new HashMap<>();
        if (args.length >= 4 && !args[3].isBlank()) {
            Path posePath = Path.of(args[3]);
            try (BufferedReader pbr = Files.newBufferedReader(posePath, StandardCharsets.UTF_8)) {
                String pline;
                while ((pline = pbr.readLine()) != null) {
                    if (pline.isBlank()) continue;
                    String[] pc = pline.split("\t");
                    if (pc.length < 3) continue;
                    poseByKey.put(pc[0] + ":" + pc[1], Float.parseFloat(pc[2]));
                }
            }
        }
        Map<String, boolean[]> socialByPhoto = new HashMap<>();
        Map<String, Float> lumaByPhoto = new HashMap<>();
        if (args.length >= 5 && !args[4].isBlank()) {
            Path socialPath = Path.of(args[4]);
            try (BufferedReader sbr = Files.newBufferedReader(socialPath, StandardCharsets.UTF_8)) {
                String sline;
                while ((sline = sbr.readLine()) != null) {
                    if (sline.isBlank()) continue;
                    String[] sc = sline.split("\t");
                    if (sc.length < 3) continue;
                    socialByPhoto.put(sc[0], new boolean[] {
                        "1".equals(sc[1]) || "true".equalsIgnoreCase(sc[1]),
                        "1".equals(sc[2]) || "true".equalsIgnoreCase(sc[2])
                    });
                    if (sc.length >= 4) {
                        lumaByPhoto.put(sc[0], Float.parseFloat(sc[3]));
                    }
                }
            }
        }

        Map<String, List<Row>> byPhoto = new LinkedHashMap<>();
        try (BufferedReader br = Files.newBufferedReader(inPath, StandardCharsets.UTF_8)) {
            br.readLine();
            String line;
            while ((line = br.readLine()) != null) {
                if (line.isBlank()) continue;
                String[] c = line.split("\t");
                Row r = new Row();
                int i = 0;
                r.photoId = c[i++]; r.split = c[i++]; r.category = c[i++]; r.sceneTruth = c[i++];
                r.imgW = Integer.parseInt(c[i++]); r.imgH = Integer.parseInt(c[i++]);
                r.hasNoFg = "1".equals(c[i++]); r.maskFgCov = Float.parseFloat(c[i++]);
                r.scenePersonCnt = Integer.parseInt(c[i++]); r.maxScenePh = Float.parseFloat(c[i++]);
                r.sceneFgDepth = Float.parseFloat(c[i++]);
                r.hasLargerNonFaceFg = "1".equals(c[i++]); r.maxNonPersonArea = Float.parseFloat(c[i++]);
                r.incidentalMargin = Float.parseFloat(c[i++]);
                r.s6Posed = Float.parseFloat(c[i++]); r.s6Candid = Float.parseFloat(c[i++]);
                r.s6Portrait = Float.parseFloat(c[i++]); r.s6Incidental = Float.parseFloat(c[i++]);
                r.s6Crowd = Float.parseFloat(c[i++]); r.s6Printed = Float.parseFloat(c[i++]);
                r.faceIdx = Integer.parseInt(c[i++]); r.label = c[i++];
                r.left = Float.parseFloat(c[i++]); r.top = Float.parseFloat(c[i++]);
                r.right = Float.parseFloat(c[i++]); r.bottom = Float.parseFloat(c[i++]);
                r.scrfdScore = Float.parseFloat(c[i++]); r.absEulerY = Float.parseFloat(c[i++]);
                r.roll = Float.parseFloat(c[i++]); r.sharpness = Float.parseFloat(c[i++]);
                r.contrast = Float.parseFloat(c[i++]); r.edgeAcuity = Float.parseFloat(c[i++]);
                r.minAx = Float.parseFloat(c[i++]); r.maxAx = Float.parseFloat(c[i++]);
                r.matchedPh = Float.parseFloat(c[i++]); r.aiSaliency = Float.parseFloat(c[i++]);
                r.faceOnlySal = Float.parseFloat(c[i++]); r.salContrast = Float.parseFloat(c[i++]);
                r.salConn = "1".equals(c[i++]); r.relMaxDim = Float.parseFloat(c[i++]);
                r.aiDepth = Float.parseFloat(c[i++]); r.rawNorm = Float.parseFloat(c[i++]);
                r.yoloScore = Float.parseFloat(c[i++]); r.matchedBodySal = Float.parseFloat(c[i++]);
                r.roleMargin = Float.parseFloat(c[i++]);
                byPhoto.computeIfAbsent(r.photoId, k -> new ArrayList<>()).add(r);
            }
        }

        Map<String, PrintWriter> writers = new HashMap<>();
        try {
            writers.put("dev", new PrintWriter(Files.newBufferedWriter(Path.of(outPrefix + "_dev.jsonl"), StandardCharsets.UTF_8)));
            writers.put("holdout", new PrintWriter(Files.newBufferedWriter(Path.of(outPrefix + "_holdout.jsonl"), StandardCharsets.UTF_8)));
            writers.put("aux", new PrintWriter(Files.newBufferedWriter(Path.of(outPrefix + "_aux.jsonl"), StandardCharsets.UTF_8)));

            for (List<Row> rows : byPhoto.values()) {
                Row first = rows.get(0);
                boolean hasGroupEvidence = rows.size() >= 3 && first.scenePersonCnt >= 3;
                float maxFaceSal = -1f;
                for (Row r : rows) if (r.aiSaliency > maxFaceSal) maxFaceSal = r.aiSaliency;
                boolean isLandmarkOrScenic = !(rows.size() >= 5 && hasGroupEvidence) && (
                    first.incidentalMargin >= 0.015f ||
                    (first.incidentalMargin >= 0.012f && maxFaceSal >= 0f && maxFaceSal <= 0.24f)
                );

                List<FaceSalienceInput> inputs = new ArrayList<>(rows.size());
                float maxRelW = 0f;
                for (Row r : rows) {
                    PersonMemoryEngine.FaceBox box = new PersonMemoryEngine.FaceBox(r.left, r.top, r.right, r.bottom);
                    maxRelW = Math.max(maxRelW, box.getWidth());
                    String gazeKey = r.photoId + ":" + r.faceIdx;
                    float eyeContact = gazeByKey.getOrDefault(gazeKey, -1f);
                    if (eyeContact >= 0f && Float.isFinite(r.absEulerY) && r.absEulerY >= 36f) {
                        float yawCap;
                        if (r.absEulerY >= 55f) {
                            yawCap = 0.14f;
                        } else if (r.absEulerY >= 45f) {
                            yawCap = 0.14f + ((55f - r.absEulerY) / 10f) * 0.24f;
                        } else {
                            yawCap = 0.38f + ((45f - r.absEulerY) / 9f) * 0.62f;
                        }
                        if (eyeContact > yawCap) eyeContact = yawCap;
                    }
                    float gazeYaw = gazeYawByKey.getOrDefault(gazeKey, Float.NaN);
                    float torsoEngagement = poseByKey.getOrDefault(gazeKey, -1f);
                    boolean[] socialFlags = socialByPhoto.getOrDefault(r.photoId, new boolean[] { false, false });
                    float meanLuma = lumaByPhoto.getOrDefault(r.photoId, Float.NaN);
                    inputs.add(new FaceSalienceInput(
                        r.faceIdx,
                        box,
                        r.sharpness,
                        FaceAgeBand.STANDARD,
                        r.edgeAcuity,
                        r.matchedPh,
                        r.absEulerY,
                        r.aiSaliency,
                        r.maskFgCov,
                        r.relMaxDim,
                        r.hasNoFg,
                        r.scenePersonCnt,
                        r.aiDepth,
                        r.rawNorm,
                        r.yoloScore,
                        r.sceneFgDepth,
                        r.maxScenePh,
                        r.hasLargerNonFaceFg,
                        isLandmarkOrScenic,
                        Float.NaN,
                        0f,
                        -1f,
                        -1f,
                        -1f,
                        true,
                        0f,
                        -1f,
                        false,
                        false,
                        false, false, false, // No crowd, exhibit or stage cue in the saved features.
                        eyeContact,
                        gazeYaw,
                        0,
                        0f,
                        torsoEngagement,
                        socialFlags[0],
                        socialFlags[1],
                        meanLuma,
                        r.faceOnlySal,
                        r.salContrast,
                        0f,
                        -1f,
                        Float.NaN,
                        Float.NaN,
                        Float.NaN,
                        0f,
                        -1f,
                        0f,
                        -1f,
                        Float.NaN,
                        r.s6Posed,
                        r.s6Candid,
                        r.s6Portrait,
                        r.s6Incidental,
                        r.s6Crowd,
                        r.s6Printed,
                        false,
                        false,
                        false
                    ));
                }

                Map<Integer, FaceSalienceDecision> initial = FaceClusteringEngine.INSTANCE.classifyFaceSalienceDetailed(inputs);
                Map<Integer, FaceSalienceDecision> adjusted = new HashMap<>(initial);

                List<Row> tieCandidates = new ArrayList<>();
                for (int k = 0; k < rows.size(); k++) {
                    Row r = rows.get(k);
                    FaceSalienceInput inp = inputs.get(k);
                    FaceSalienceDecision dec = initial.get(r.faceIdx);
                    if (dec == null) continue;
                    boolean canRescue = (rows.size() >= 2 || dec.getSceneType() == PhotoSceneType.NON_FACE_MAIN_SUBJECT)
                        && FaceClusteringEngine.INSTANCE.isSemanticGroupRoleRescueCandidate$app(inp, dec, maxRelW)
                        && r.scrfdScore >= 0.68f;
                    boolean canVeto = FaceClusteringEngine.INSTANCE.isSemanticGroupRoleVetoCandidate$app(inp, dec, maxRelW);
                    if (canRescue || canVeto) tieCandidates.add(r);
                }
                tieCandidates.sort((a, b) -> Float.compare(b.right - b.left, a.right - a.left));
                if (tieCandidates.size() > 6) tieCandidates = tieCandidates.subList(0, 6);

                Set<Integer> semanticRescued = new HashSet<>();
                for (Row r : tieCandidates) {
                    int idx = r.faceIdx;
                    FaceSalienceInput inp = null;
                    for (FaceSalienceInput x : inputs) if (x.getIndex() == idx) { inp = x; break; }
                    FaceSalienceDecision dec = initial.get(idx);
                    if (inp == null || dec == null) continue;
                    SemanticGroupRoleAction action = FaceClusteringEngine.INSTANCE.evaluateSemanticGroupRoleTieBreaker$app(
                        inp, dec, maxRelW, r.roleMargin, inputs
                    );
                    if (action == SemanticGroupRoleAction.RESCUE_AS_PRIMARY) {
                        adjusted.put(idx, new FaceSalienceDecision(
                            FaceSalienceTier.PRIMARY_SUBJECT, dec.isPosedGroupMember(), false, dec.getSceneType(), dec.isAnonymousCrowd(), dec.getRoleProb()
                        ));
                        semanticRescued.add(idx);
                    } else if (action == SemanticGroupRoleAction.VETO_AS_BYSTANDER) {
                        adjusted.put(idx, new FaceSalienceDecision(
                            FaceSalienceTier.BACKGROUND_PASSERBY, dec.isPosedGroupMember(), true, dec.getSceneType(), dec.isAnonymousCrowd(), dec.getRoleProb()
                        ));
                    }
                }

                String writerKey = ("dev".equals(first.split) || "holdout".equals(first.split)) ? first.split : "aux";
                PrintWriter pw = writers.get(writerKey);
                for (int k = 0; k < rows.size(); k++) {
                    Row r = rows.get(k);
                    FaceSalienceInput inp = inputs.get(k);
                    FaceSalienceDecision dec = adjusted.get(r.faceIdx);
                    if (!semanticRescued.contains(r.faceIdx) &&
                        FaceClusteringEngine.INSTANCE.evaluateSetContextBystanderVeto(
                            inp, inputs, dec, r.roleMargin, r.incidentalMargin, r.s6Crowd - r.s6Posed
                        )) {
                        dec = new FaceSalienceDecision(
                            FaceSalienceTier.BACKGROUND_PASSERBY, dec.isPosedGroupMember(), true, dec.getSceneType(), dec.isAnonymousCrowd(), dec.getRoleProb()
                        );
                    }
                    if (!semanticRescued.contains(r.faceIdx) &&
                        RecognitionRecovery.INSTANCE.isolatedBackgroundFace(inp, inputs)) {
                        dec = new FaceSalienceDecision(
                            FaceSalienceTier.BACKGROUND_PASSERBY, dec.isPosedGroupMember(), true, dec.getSceneType(), dec.isAnonymousCrowd(), dec.getRoleProb()
                        );
                    }
                    boolean isPasserby = dec.getTier() == FaceSalienceTier.BACKGROUND_PASSERBY;
                    boolean rowPeer = isPasserby && hasGroupEvidence && !dec.isDistantBystander()
                        && dec.getSceneType() != PhotoSceneType.NON_FACE_MAIN_SUBJECT
                        && r.scrfdScore >= 0.76f && Math.min((r.right - r.left) * r.imgW, (r.bottom - r.top) * r.imgH) >= 16f
                        && RecognitionRecovery.INSTANCE.continuesRow(inp, inputs);
                    RecognitionRecovery.Role recRole = RecognitionRecovery.INSTANCE.role(
                        inp, dec, inputs,
                        r.scrfdScore >= 0.76f && Math.min((r.right - r.left) * r.imgW, (r.bottom - r.top) * r.imgH) >= 24f
                    );
                    boolean probablePeer = rowPeer || (isPasserby && hasGroupEvidence && recRole == RecognitionRecovery.Role.PROBABLE);
                    boolean predPrimary = !isPasserby || rowPeer || probablePeer;

                    pw.printf(Locale.US,
                        "{\"photo_id\":\"%s\",\"split\":\"%s\",\"category\":\"%s\",\"scene_truth\":\"%s\","
                        + "\"face_idx\":%d,\"label\":\"%s\",\"pred_primary\":%s,\"tier\":\"%s\","
                        + "\"scene_type\":\"%s\",\"is_posed_group\":%s,\"is_distant_bystander\":%s}%n",
                        r.photoId, r.split, r.category, r.sceneTruth,
                        r.faceIdx, r.label, predPrimary ? "true" : "false",
                        dec.getTier().name(), dec.getSceneType().name(),
                        dec.isPosedGroupMember() ? "true" : "false",
                        dec.isDistantBystander() ? "true" : "false"
                    );
                }
            }
        } finally {
            for (PrintWriter pw : writers.values()) pw.close();
        }
        System.out.println("Wrote replay JSONLs with prefix " + outPrefix);
    }
}
