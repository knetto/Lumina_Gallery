package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.os.Build
import com.luminagallery.drive.data.local.dao.AuditFaceRow
import com.luminagallery.drive.data.local.dao.SmartIndexMetaRow
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.min

/**
 * 100% read-only developer AI audit snapshot exporter.
 *
 * Writes a bounded diagnostic JSON file (`ai_cluster_audit.json`, never containing raw float
 * embedding blobs) solely into `context.getExternalFilesDir("diagnostics")/` so it can be pulled
 * cleanly over `adb pull` without root, without making release builds debuggable, and without
 * ever modifying or deleting any user photo or Room row.
 */
object AiClusterAuditExporter {

    const val DIAGNOSTICS_DIR_NAME = "diagnostics"
    const val AUDIT_FILE_NAME = "ai_cluster_audit.json"

    private const val MAX_CLUSTERS = 500
    private const val MAX_SAMPLES_PER_CLUSTER = 6
    private const val MAX_MERGE_PROMPTS_RETURNED = 300
    private const val MAX_MERGE_PROMPTS_EXPORTED = 150
    private const val MAX_EVALUATED_CLUSTERS = 600
    private const val MAX_UNCLUSTERED_CANDIDATE_CLUSTERS = 300
    private const val MAX_UNCLUSTERED_PAIRS = 150
    private const val MAX_PET_PAIRS = 200
    private const val MAX_SUSPICIOUS_PAINTINGS = 100
    private const val MAX_SUSPICIOUS_CROWD_BYSTANDERS = 100
    private const val MAX_IGNORED_FACE_CANDIDATES = 120
    private const val MAX_QWEN_REVIEWS_EXPORTED = 200
    private const val SAME_OUTING_WINDOW_MS = 30L * 60L * 1000L

    private val PAINTING_KEYWORDS = listOf(
        "painting", "artwork", "illustration", "drawing", "poster",
        "museum", "sculpture", "statue", "comics", "cartoon",
        "visual arts", "portrait painting"
    )

    private val CROWD_KEYWORDS = listOf(
        "crowd", "concert", "festival", "carnival", "parade",
        "audience", "musician", "stage", "event"
    )

    private val HUMAN_CUE_KEYWORDS = listOf(
        "person", "portrait", "selfie", "people", "smile",
        "family", "child", "baby", "bride", "groom", "human", "face"
    )

    data class AuditMediaInfo(
        val fileName: String,
        val relativePath: String,
        val parentId: String
    )

    data class QwenReviewFaceAudit(
        val faceIndex: Int,
        val somNumber: Int,
        val gate: String,
        val beforePrimary: Boolean,
        val relW: Float,
        val pSubject: Float?,
        val appliedDecision: String?
    )

    data class QwenReviewAuditEntry(
        val itemId: String,
        val updatedAtEpochMs: Long,
        val inferenceMs: Long?,
        val seededFromLibrary: Boolean,
        val posterCue: Boolean,
        val faces: List<QwenReviewFaceAudit>
    )

    data class AuditExportInput(
        val exportedAtEpochMs: Long,
        val appVersionName: String,
        val appVersionCode: Int,
        val deviceModel: String,
        val sdkInt: Int,
        val activeModelsSummary: String,
        val isFlagshipStack: Boolean,
        val isSigLip2Active: Boolean,
        val isAdaFace101Active: Boolean,
        val isWebGpuAdaFaceActive: Boolean,
        val totalIndexedPhotos: Int,
        val semanticIndexedCount: Int,
        val totalBackgroundFaceMemories: Int,
        val totalRejectedMergePairs: Int,
        val totalIgnoredSignatures: Int,
        val persons: List<PersonClusterEntity>,
        val faces: List<AuditFaceRow>,
        val indexMeta: List<SmartIndexMetaRow>,
        val bgFaceCountsByItem: Map<String, Int>,
        val mediaByItemId: Map<String, AuditMediaInfo>,
        val clusterCandidates: List<FaceClusteringEngine.ClusterCandidate>,
        val rejectedPairs: Set<String>,
        val qwenReviewedRows: List<QwenReviewAuditEntry> = emptyList(),
        val qwenPendingCount: Int = 0,
        val qwenSkippedCount: Int = 0
    )

    data class AiClusterAuditExportResult(
        val filePath: String,
        val sizeBytes: Long,
        val humanClusters: Int,
        val petClusters: Int,
        val mergePrompts: Int,
        val exportedAtEpochMs: Long
    )

    fun isSuspiciousPaintingLabel(labelsCsv: String): Boolean =
        matchesAnyKeyword(labelsCsv, PAINTING_KEYWORDS)

    fun isSuspiciousCrowdLabel(labelsCsv: String): Boolean =
        matchesAnyKeyword(labelsCsv, CROWD_KEYWORDS)

    fun isPotentialHumanCueLabel(labelsCsv: String): Boolean =
        matchesAnyKeyword(labelsCsv, HUMAN_CUE_KEYWORDS)

    private fun matchesAnyKeyword(labelsCsv: String, keywords: List<String>): Boolean {
        if (labelsCsv.isBlank()) return false
        val lower = labelsCsv.lowercase(Locale.ROOT)
        for (kw in keywords) {
            if (lower.contains(kw)) return true
        }
        return false
    }

    fun diagnosticsDir(context: Context): File? = context.getExternalFilesDir(DIAGNOSTICS_DIR_NAME)

    fun auditFile(context: Context): File? = diagnosticsDir(context)?.let { File(it, AUDIT_FILE_NAME) }

    fun readExistingAuditMetadata(context: Context): Pair<Long, Long>? {
        val file = auditFile(context) ?: return null
        if (!file.isFile || file.length() <= 0L) return null
        return file.lastModified() to file.length()
    }

    /** Deletes ONLY the AI cluster audit JSON files in `diagnostics/`. Never touches user media or live monitor logs. */
    fun clearAuditSnapshot(context: Context): Boolean {
        val dir = diagnosticsDir(context) ?: return false
        if (!dir.exists()) return true
        return runCatching {
            var ok = true
            for (name in listOf(AUDIT_FILE_NAME, "$AUDIT_FILE_NAME.tmp")) {
                val f = File(dir, name)
                if (f.exists()) ok = f.delete() && ok
            }
            val remaining = dir.listFiles().orEmpty().filterNot { it.name == ".nomedia" }
            if (remaining.isEmpty()) {
                dir.deleteRecursively()
            }
            ok
        }.getOrDefault(false)
    }

    fun exportAuditSnapshot(context: Context, input: AuditExportInput): AiClusterAuditExportResult {
        val dir = diagnosticsDir(context)
            ?: throw IllegalStateException("External app diagnostics directory is unavailable")
        if (!dir.exists()) dir.mkdirs()
        val nomedia = File(dir, ".nomedia")
        if (!nomedia.exists()) runCatching { nomedia.createNewFile() }

        val targetFile = File(dir, AUDIT_FILE_NAME)
        val tempFile = File(dir, "$AUDIT_FILE_NAME.tmp")
        val built = buildAuditJson(input)
        tempFile.writeText(built.json, Charsets.UTF_8)
        if (!tempFile.renameTo(targetFile)) {
            tempFile.copyTo(targetFile, overwrite = true)
            tempFile.delete()
        }
        return AiClusterAuditExportResult(
            filePath = targetFile.absolutePath,
            sizeBytes = targetFile.length(),
            humanClusters = built.humanClusters,
            petClusters = built.petClusters,
            mergePrompts = built.mergePrompts,
            exportedAtEpochMs = input.exportedAtEpochMs
        )
    }

    internal data class BuiltAuditPayload(
        val json: String,
        val humanClusters: Int,
        val petClusters: Int,
        val mergePrompts: Int
    )

    internal fun buildAuditJson(input: AuditExportInput): BuiltAuditPayload {
        val nonHidden = input.persons.filterNot { it.isHidden }
        val hiddenCount = input.persons.size - nonHidden.size
        val personById = nonHidden.associateBy { it.personId }
        val candById = input.clusterCandidates.associateBy { it.personId }
        val indexByItem = input.indexMeta.associateBy { it.itemId }

        val facesByPerson = HashMap<String, MutableList<AuditFaceRow>>(nonHidden.size.coerceAtLeast(16))
        val photoFaceCounts = HashMap<String, Int>(input.faces.size / 2 + 1)
        for (f in input.faces) {
            val pid = f.personId ?: continue
            val owner = personById[pid] ?: continue
            facesByPerson.getOrPut(pid) { ArrayList(4) }.add(f)
            if (!owner.isPet) {
                photoFaceCounts[f.itemId] = (photoFaceCounts[f.itemId] ?: 0) + 1
            }
        }

        // Cluster summary counts
        val byKind = LinkedHashMap<String, Int>()
        val byModelVer = LinkedHashMap<String, Int>()
        val byDim = LinkedHashMap<String, Int>()
        var namedHumans = 0
        var unnamedMultiHumans = 0
        var unnamedSingletonHumans = 0
        var petDogs = 0
        var petCats = 0
        var petBirds = 0
        var petOther = 0
        var humanTotal = 0
        var petTotal = 0
        for (p in nonHidden) {
            byKind[p.entityKind] = (byKind[p.entityKind] ?: 0) + 1
            val mvKey = p.embeddingModelVersion.toString()
            byModelVer[mvKey] = (byModelVer[mvKey] ?: 0) + 1
            val dimKey = (p.centroidBlob.size / 4).toString()
            byDim[dimKey] = (byDim[dimKey] ?: 0) + 1
            if (p.isPet) {
                petTotal++
                when (p.entityKind) {
                    PersonClusterEntity.KIND_PET_DOG -> petDogs++
                    PersonClusterEntity.KIND_PET_CAT -> petCats++
                    PersonClusterEntity.KIND_PET_BIRD -> petBirds++
                    else -> petOther++
                }
            } else {
                humanTotal++
                when {
                    p.name.isNotBlank() -> namedHumans++
                    p.sampleCount >= 2 -> unnamedMultiHumans++
                    else -> unnamedSingletonHumans++
                }
            }
        }

        fun sampleFileOf(personId: String): String {
            val top = facesByPerson[personId]?.maxByOrNull { it.qualityScore } ?: return ""
            return input.mediaByItemId[top.itemId]?.fileName ?: top.itemId
        }

        fun albumsOf(personId: String): Set<String> {
            val list = facesByPerson[personId] ?: return emptySet()
            val out = HashSet<String>(min(list.size, 16))
            for (f in list) {
                val pid = input.mediaByItemId[f.itemId]?.parentId ?: continue
                if (pid.isNotBlank()) out.add(pid)
                if (out.size >= 32) break
            }
            return out
        }

        fun topLabelsOf(personId: String): List<String> {
            val list = facesByPerson[personId] ?: return emptyList()
            val counts = HashMap<String, Int>()
            for (f in list.take(40)) {
                val csv = indexByItem[f.itemId]?.labelsCsv.orEmpty()
                if (csv.isBlank()) continue
                for (raw in csv.split(',')) {
                    val lbl = raw.trim()
                    if (lbl.isNotEmpty()) counts[lbl] = (counts[lbl] ?: 0) + 1
                }
            }
            return counts.entries.sortedByDescending { it.value }.take(5).map { it.key }
        }

        fun minTimeGapSec(idA: String, idB: String): Long? {
            val timesA = facesByPerson[idA]?.mapNotNull { it.photoEpochMs.takeIf { t -> t > 0L } }?.take(60) ?: return null
            val timesB = facesByPerson[idB]?.mapNotNull { it.photoEpochMs.takeIf { t -> t > 0L } }?.take(60) ?: return null
            if (timesA.isEmpty() || timesB.isEmpty()) return null
            var bestMs = Long.MAX_VALUE
            for (ta in timesA) {
                for (tb in timesB) {
                    val d = abs(ta - tb)
                    if (d < bestMs) bestMs = d
                    if (bestMs == 0L) return 0L
                }
            }
            return if (bestMs == Long.MAX_VALUE) null else bestMs / 1000L
        }

        val sortedNonHidden = nonHidden.sortedWith(
            compareByDescending<PersonClusterEntity> { it.sampleCount }
                .thenByDescending { it.name.isNotBlank() }
        )

        // Merge prompts audit
        val mergeSuggestions = FaceClusteringEngine.findInteractiveMergeSuggestions(
            clusters = input.clusterCandidates,
            rejectedPairs = input.rejectedPairs,
            maxSuggestions = MAX_MERGE_PROMPTS_RETURNED,
            maxEvaluatedClusters = MAX_EVALUATED_CLUSTERS
        )

        // Unclustered same-outing pairs (non-co-occurring, same entityKind, shared album OR <= 30 min gap)
        val unclusteredCandidates = sortedNonHidden
            .mapNotNull { candById[it.personId] }
            .take(MAX_UNCLUSTERED_CANDIDATE_CLUSTERS)
        data class UnclusteredPairRow(
            val a: FaceClusteringEngine.ClusterCandidate,
            val b: FaceClusteringEngine.ClusterCandidate,
            val centroidSim: Float,
            val bestProtoSim: Float,
            val bodySim: Float,
            val gapSec: Long?,
            val sameAlbum: Boolean
        )
        val unclusteredPairs = ArrayList<UnclusteredPairRow>(MAX_UNCLUSTERED_PAIRS * 2)
        val albumCache = HashMap<String, Set<String>>(unclusteredCandidates.size)
        for (c in unclusteredCandidates) albumCache[c.personId] = albumsOf(c.personId)
        for (i in unclusteredCandidates.indices) {
            val a = unclusteredCandidates[i]
            val pA = personById[a.personId] ?: continue
            val albumsA = albumCache[a.personId].orEmpty()
            for (j in (i + 1) until unclusteredCandidates.size) {
                val b = unclusteredCandidates[j]
                if (a.entityKind != b.entityKind) continue
                if (pA.name.isNotBlank() && (personById[b.personId]?.name.orEmpty()).isNotBlank()) continue
                if (FaceClusteringEngine.canonicalPairKey(a.personId, b.personId) in input.rejectedPairs) continue
                if (b.personId in a.cannotLinkPersonIds || a.personId in b.cannotLinkPersonIds) continue
                if (a.photoIds.isNotEmpty() && b.photoIds.isNotEmpty() && a.photoIds.any { it in b.photoIds }) continue
                val albumsB = albumCache[b.personId].orEmpty()
                val sameAlbum = albumsA.isNotEmpty() && albumsB.any { it in albumsA }
                val gapSec = minTimeGapSec(a.personId, b.personId)
                val closeInTime = gapSec != null && gapSec * 1000L <= SAME_OUTING_WINDOW_MS
                if (!sameAlbum && !closeInTime) continue
                if (a.centroid.size != b.centroid.size || a.centroid.isEmpty()) continue
                val centroidSim = FaceClusteringEngine.fastCosineSimilarity(
                    a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm
                )
                val protoSim = FaceClusteringEngine.bestPrototypePairSimilarity(a, b)
                val floor = if (a.entityKind == PersonClusterEntity.KIND_HUMAN) 0.22f else 0.45f
                if (maxOf(centroidSim, protoSim) < floor) continue
                val bodySim = if (a.entityKind == PersonClusterEntity.KIND_HUMAN) {
                    FaceClusteringEngine.bestSameOutingDeepBodySimilarity(a, b)
                } else -1f
                unclusteredPairs.add(
                    UnclusteredPairRow(
                        a = a,
                        b = b,
                        centroidSim = centroidSim,
                        bestProtoSim = protoSim,
                        bodySim = bodySim,
                        gapSec = gapSec,
                        sameAlbum = sameAlbum
                    )
                )
            }
        }
        unclusteredPairs.sortByDescending { maxOf(it.centroidSim, it.bestProtoSim) }

        // Pet clusters + pairwise pet matrix
        val petPersons = sortedNonHidden.filter { it.isPet }
        data class PetPairRow(
            val a: PersonClusterEntity,
            val b: PersonClusterEntity,
            val dimA: Int,
            val dimB: Int,
            val rawSim: Float,
            val headSim: Float,
            val coatOk: Boolean,
            val coatSim: Float,
            val spatialSim: Float,
            val autoThreshold: Float,
            val suggestThreshold: Float
        )
        val petPairs = ArrayList<PetPairRow>()
        for (i in petPersons.indices) {
            val pa = petPersons[i]
            val ca = candById[pa.personId] ?: continue
            for (j in (i + 1) until petPersons.size) {
                val pb = petPersons[j]
                val cb = candById[pb.personId] ?: continue
                val dimA = ca.centroid.size
                val dimB = cb.centroid.size
                val sameDim = dimA == dimB && dimA > 0
                val crossDim = !sameDim && PetRecognitionEngine.isCrossDimMammalPair(dimA, dimB)
                if (!sameDim && !crossDim) continue
                val effA = if (crossDim) {
                    ca.copy(
                        centroid = PetRecognitionEngine.projectToCommonDino608Subspace(ca.centroid),
                        prototypes = ca.prototypes.map { it.copy(embedding = PetRecognitionEngine.projectToCommonDino608Subspace(it.embedding)) }
                    )
                } else ca
                val effB = if (crossDim) {
                    cb.copy(
                        centroid = PetRecognitionEngine.projectToCommonDino608Subspace(cb.centroid),
                        prototypes = cb.prototypes.map { it.copy(embedding = PetRecognitionEngine.projectToCommonDino608Subspace(it.embedding)) }
                    )
                } else cb
                val rawSim = FaceClusteringEngine.bestPrototypePairSimilarity(effA, effB)
                if (rawSim < 0f) continue
                val species = PetRecognitionEngine.PetSpecies.fromEntityKind(
                    if (pb.sampleCount > pa.sampleCount) pb.entityKind else pa.entityKind
                )
                val comp = if (effA.centroid.size == effB.centroid.size) {
                    PetRecognitionEngine.computePetAppearanceComponents(effA.centroid, effB.centroid)
                } else null
                val coatOk = effA.centroid.size == effB.centroid.size &&
                    PetRecognitionEngine.passesCoatAndMarkingCompatibility(species, effA.centroid, effB.centroid, rawSim)
                val headSim = PetRecognitionEngine.evaluateDualPetHeadPair(effA, effB)
                petPairs.add(
                    PetPairRow(
                        a = pa,
                        b = pb,
                        dimA = dimA,
                        dimB = dimB,
                        rawSim = rawSim,
                        headSim = headSim,
                        coatOk = coatOk,
                        coatSim = comp?.coatSim ?: -1f,
                        spatialSim = comp?.spatialSim ?: -1f,
                        autoThreshold = PetRecognitionEngine.autoConsolidateThresholdFor(effA.centroid.size, species),
                        suggestThreshold = PetRecognitionEngine.suggestMergeMinThresholdFor(effA.centroid.size, species)
                    )
                )
            }
        }
        petPairs.sortByDescending { it.rawSim }

        // Suspicious paintings, crowd bystanders, potential ignored faces
        val suspiciousPaintings = ArrayList<Pair<AuditFaceRow, PersonClusterEntity>>(MAX_SUSPICIOUS_PAINTINGS)
        val suspiciousCrowds = ArrayList<Pair<AuditFaceRow, PersonClusterEntity>>(MAX_SUSPICIOUS_CROWD_BYSTANDERS)
        for (f in input.faces) {
            val pid = f.personId ?: continue
            val person = personById[pid] ?: continue
            if (person.isPet) continue
            val csv = indexByItem[f.itemId]?.labelsCsv.orEmpty()
            if (suspiciousPaintings.size < MAX_SUSPICIOUS_PAINTINGS && isSuspiciousPaintingLabel(csv)) {
                suspiciousPaintings.add(f to person)
            }
            if (suspiciousCrowds.size < MAX_SUSPICIOUS_CROWD_BYSTANDERS &&
                person.name.isBlank() &&
                person.sampleCount <= 2 &&
                (isSuspiciousCrowdLabel(csv) || (photoFaceCounts[f.itemId] ?: 0) >= 4)
            ) {
                suspiciousCrowds.add(f to person)
            }
            if (suspiciousPaintings.size >= MAX_SUSPICIOUS_PAINTINGS &&
                suspiciousCrowds.size >= MAX_SUSPICIOUS_CROWD_BYSTANDERS
            ) {
                break
            }
        }

        val ignoredCandidates = input.indexMeta
            .asSequence()
            .filter { row ->
                row.faceCount == 0 && (
                    (input.bgFaceCountsByItem[row.itemId] ?: 0) > 0 ||
                        isPotentialHumanCueLabel(row.labelsCsv)
                    )
            }
            .sortedByDescending { input.bgFaceCountsByItem[it.itemId] ?: 0 }
            .take(MAX_IGNORED_FACE_CANDIDATES)
            .toList()

        val sb = StringBuilder(64 * 1024)
        sb.append("{\n")

        // meta
        sb.append("  \"meta\": {")
            .append("\"exportedAtEpochMs\":").append(input.exportedAtEpochMs)
            .append(",\"appVersionName\":").append(q(input.appVersionName))
            .append(",\"appVersionCode\":").append(input.appVersionCode)
            .append(",\"deviceModel\":").append(q(input.deviceModel))
            .append(",\"sdkInt\":").append(input.sdkInt)
            .append(",\"activeModelsSummary\":").append(q(input.activeModelsSummary))
            .append(",\"isFlagshipStack\":").append(input.isFlagshipStack)
            .append(",\"isSigLip2Active\":").append(input.isSigLip2Active)
            .append(",\"isAdaFace101Active\":").append(input.isAdaFace101Active)
            .append(",\"isWebGpuAdaFaceActive\":").append(input.isWebGpuAdaFaceActive)
            .append(",\"totalIndexedPhotos\":").append(input.totalIndexedPhotos)
            .append(",\"semanticIndexedCount\":").append(input.semanticIndexedCount)
            .append(",\"totalActiveFaces\":").append(input.faces.size)
            .append(",\"totalBackgroundFaceMemories\":").append(input.totalBackgroundFaceMemories)
            .append(",\"totalRejectedMergePairs\":").append(input.totalRejectedMergePairs)
            .append(",\"totalIgnoredSignatures\":").append(input.totalIgnoredSignatures)
            .append("},\n")

        // clusterSummary
        sb.append("  \"clusterSummary\": {")
            .append("\"totalClusters\":").append(input.persons.size)
            .append(",\"nonHiddenClusters\":").append(nonHidden.size)
            .append(",\"hiddenClusters\":").append(hiddenCount)
            .append(",\"namedHumans\":").append(namedHumans)
            .append(",\"unnamedMultiHumans\":").append(unnamedMultiHumans)
            .append(",\"unnamedSingletonHumans\":").append(unnamedSingletonHumans)
            .append(",\"petDogs\":").append(petDogs)
            .append(",\"petCats\":").append(petCats)
            .append(",\"petBirds\":").append(petBirds)
            .append(",\"petOther\":").append(petOther)
            .append(",\"byEntityKind\":").append(intMapJson(byKind))
            .append(",\"byModelVersion\":").append(intMapJson(byModelVer))
            .append(",\"byEmbeddingDim\":").append(intMapJson(byDim))
            .append("},\n")

        // clusters
        sb.append("  \"clusters\": [\n")
        val exportedClusters = sortedNonHidden.take(MAX_CLUSTERS)
        exportedClusters.forEachIndexed { idx, p ->
            val cand = candById[p.personId]
            val pFaces = facesByPerson[p.personId].orEmpty().sortedByDescending { it.qualityScore }.take(MAX_SAMPLES_PER_CLUSTER)
            sb.append("    {")
                .append("\"personId\":").append(q(p.personId))
                .append(",\"name\":").append(q(p.name))
                .append(",\"entityKind\":").append(q(p.entityKind))
                .append(",\"ageBand\":").append(q(p.ageBand))
                .append(",\"sampleCount\":").append(p.sampleCount)
                .append(",\"embeddingDim\":").append(p.centroidBlob.size / 4)
                .append(",\"modelVersion\":").append(p.embeddingModelVersion)
                .append(",\"prototypeCount\":").append(cand?.prototypes?.size ?: 0)
                .append(",\"negativeCount\":").append(cand?.negativePrototypes?.size ?: 0)
                .append(",\"minEpochMs\":").append(p.minPhotoEpochMs)
                .append(",\"maxEpochMs\":").append(p.maxPhotoEpochMs)
                .append(",\"topLabels\":").append(strListJson(topLabelsOf(p.personId)))
                .append(",\"samplePhotos\":[")
            pFaces.forEachIndexed { sIdx, sf ->
                val m = input.mediaByItemId[sf.itemId]
                val csv = indexByItem[sf.itemId]?.labelsCsv.orEmpty()
                sb.append("{")
                    .append("\"itemId\":").append(q(sf.itemId))
                    .append(",\"fileName\":").append(q(m?.fileName.orEmpty()))
                    .append(",\"relativePath\":").append(q(m?.relativePath.orEmpty()))
                    .append(",\"parentId\":").append(q(m?.parentId.orEmpty()))
                    .append(",\"epochMs\":").append(sf.photoEpochMs)
                    .append(",\"quality\":").append(f4(sf.qualityScore))
                    .append(",\"box\":[").append(f4(sf.bboxLeft)).append(',').append(f4(sf.bboxTop)).append(',')
                    .append(f4(sf.bboxRight)).append(',').append(f4(sf.bboxBottom)).append(']')
                    .append(",\"isNoDrift\":").append(sf.isNoDrift)
                    .append(",\"hasBodyEmb\":").append(sf.hasBodyEmb)
                    .append(",\"labels\":").append(q(csv))
                    .append('}')
                if (sIdx < pFaces.lastIndex) sb.append(',')
            }
            sb.append("]}")
            if (idx < exportedClusters.lastIndex) sb.append(',')
            sb.append('\n')
        }
        sb.append("  ],\n")

        // mergePromptsAudit
        sb.append("  \"mergePromptsAudit\": {")
            .append("\"returnedCount\":").append(mergeSuggestions.size)
            .append(",\"pairs\":[\n")
        val exportedMerges = mergeSuggestions.take(MAX_MERGE_PROMPTS_EXPORTED)
        exportedMerges.forEachIndexed { idx, m ->
            val pA = personById[m.targetPersonId]
            val pB = personById[m.sourcePersonId]
            val cA = candById[m.targetPersonId]
            val cB = candById[m.sourcePersonId]
            val bodySim = if (cA != null && cB != null && pA?.isPet == false && pB?.isPet == false) {
                FaceClusteringEngine.bestSameOutingDeepBodySimilarity(cA, cB)
            } else -1f
            val sharedCompanions = if (cA != null && cB != null) {
                var shared = 0
                for (id in cA.companionAdultCounts.keys) {
                    if (id in cB.companionAdultCounts) shared++
                }
                shared
            } else 0
            val albumsA = albumsOf(m.targetPersonId)
            val albumsB = albumsOf(m.sourcePersonId)
            val sharedAlbums = albumsA.count { it in albumsB }
            val gapSec = minTimeGapSec(m.targetPersonId, m.sourcePersonId)
            sb.append("    {")
                .append("\"targetId\":").append(q(m.targetPersonId))
                .append(",\"targetName\":").append(q(pA?.name.orEmpty()))
                .append(",\"targetCount\":").append(pA?.sampleCount ?: 0)
                .append(",\"sourceId\":").append(q(m.sourcePersonId))
                .append(",\"sourceName\":").append(q(pB?.name.orEmpty()))
                .append(",\"sourceCount\":").append(pB?.sampleCount ?: 0)
                .append(",\"entityKind\":").append(q(pA?.entityKind.orEmpty()))
                .append(",\"ageBandA\":").append(q(pA?.ageBand.orEmpty()))
                .append(",\"ageBandB\":").append(q(pB?.ageBand.orEmpty()))
                .append(",\"modelVerA\":").append(pA?.embeddingModelVersion ?: 0)
                .append(",\"modelVerB\":").append(pB?.embeddingModelVersion ?: 0)
                .append(",\"similarity\":").append(f4(m.similarity))
                .append(",\"reason\":").append(q(m.reason.name))
                .append(",\"sharedCompanions\":").append(sharedCompanions)
                .append(",\"sameOutingBodySim\":").append(f4(bodySim))
                .append(",\"minTimeGapSec\":").append(gapSec ?: -1L)
                .append(",\"sharedAlbums\":").append(sharedAlbums)
                .append(",\"targetSampleFile\":").append(q(sampleFileOf(m.targetPersonId)))
                .append(",\"sourceSampleFile\":").append(q(sampleFileOf(m.sourcePersonId)))
                .append('}')
            if (idx < exportedMerges.lastIndex) sb.append(',')
            sb.append('\n')
        }
        sb.append("  ]},\n")

        // unclusteredSameOutingPairs
        sb.append("  \"unclusteredSameOutingPairs\": [\n")
        val exportedUnclustered = unclusteredPairs.take(MAX_UNCLUSTERED_PAIRS)
        exportedUnclustered.forEachIndexed { idx, row ->
            val pA = personById[row.a.personId]
            val pB = personById[row.b.personId]
            sb.append("    {")
                .append("\"personA\":").append(q(row.a.personId))
                .append(",\"nameA\":").append(q(pA?.name.orEmpty()))
                .append(",\"countA\":").append(pA?.sampleCount ?: 0)
                .append(",\"personB\":").append(q(row.b.personId))
                .append(",\"nameB\":").append(q(pB?.name.orEmpty()))
                .append(",\"countB\":").append(pB?.sampleCount ?: 0)
                .append(",\"entityKind\":").append(q(row.a.entityKind))
                .append(",\"modelVerA\":").append(pA?.embeddingModelVersion ?: 0)
                .append(",\"modelVerB\":").append(pB?.embeddingModelVersion ?: 0)
                .append(",\"centroidSim\":").append(f4(row.centroidSim))
                .append(",\"bestProtoSim\":").append(f4(row.bestProtoSim))
                .append(",\"sameOutingBodySim\":").append(f4(row.bodySim))
                .append(",\"minTimeGapSec\":").append(row.gapSec ?: -1L)
                .append(",\"sameAlbum\":").append(row.sameAlbum)
                .append(",\"sampleFileA\":").append(q(sampleFileOf(row.a.personId)))
                .append(",\"sampleFileB\":").append(q(sampleFileOf(row.b.personId)))
                .append(",\"labelsA\":").append(strListJson(topLabelsOf(row.a.personId)))
                .append(",\"labelsB\":").append(strListJson(topLabelsOf(row.b.personId)))
                .append('}')
            if (idx < exportedUnclustered.lastIndex) sb.append(',')
            sb.append('\n')
        }
        sb.append("  ],\n")

        // petsAudit
        sb.append("  \"petsAudit\": {\"petClusters\":[\n")
        petPersons.forEachIndexed { idx, p ->
            val pFaces = facesByPerson[p.personId].orEmpty().sortedByDescending { it.qualityScore }.take(MAX_SAMPLES_PER_CLUSTER)
            sb.append("    {")
                .append("\"personId\":").append(q(p.personId))
                .append(",\"name\":").append(q(p.name))
                .append(",\"entityKind\":").append(q(p.entityKind))
                .append(",\"sampleCount\":").append(p.sampleCount)
                .append(",\"embeddingDim\":").append(p.centroidBlob.size / 4)
                .append(",\"samplePhotos\":[")
            pFaces.forEachIndexed { sIdx, sf ->
                val m = input.mediaByItemId[sf.itemId]
                val csv = indexByItem[sf.itemId]?.labelsCsv.orEmpty()
                sb.append("{")
                    .append("\"fileName\":").append(q(m?.fileName.orEmpty()))
                    .append(",\"relativePath\":").append(q(m?.relativePath.orEmpty()))
                    .append(",\"labelsCsv\":").append(q(csv))
                    .append(",\"quality\":").append(f4(sf.qualityScore))
                    .append(",\"box\":[").append(f4(sf.bboxLeft)).append(',').append(f4(sf.bboxTop)).append(',')
                    .append(f4(sf.bboxRight)).append(',').append(f4(sf.bboxBottom)).append(']')
                    .append('}')
                if (sIdx < pFaces.lastIndex) sb.append(',')
            }
            sb.append("]}")
            if (idx < petPersons.lastIndex) sb.append(',')
            sb.append('\n')
        }
        sb.append("  ],\"petPairs\":[\n")
        val exportedPetPairs = petPairs.take(MAX_PET_PAIRS)
        exportedPetPairs.forEachIndexed { idx, row ->
            sb.append("    {")
                .append("\"personA\":").append(q(row.a.personId))
                .append(",\"nameA\":").append(q(row.a.name))
                .append(",\"kindA\":").append(q(row.a.entityKind))
                .append(",\"countA\":").append(row.a.sampleCount)
                .append(",\"personB\":").append(q(row.b.personId))
                .append(",\"nameB\":").append(q(row.b.name))
                .append(",\"kindB\":").append(q(row.b.entityKind))
                .append(",\"countB\":").append(row.b.sampleCount)
                .append(",\"dimA\":").append(row.dimA)
                .append(",\"dimB\":").append(row.dimB)
                .append(",\"rawSim\":").append(f4(row.rawSim))
                .append(",\"headSim\":").append(f4(row.headSim))
                .append(",\"coatOk\":").append(row.coatOk)
                .append(",\"coatSim\":").append(f4(row.coatSim))
                .append(",\"spatialSim\":").append(f4(row.spatialSim))
                .append(",\"autoThreshold\":").append(f4(row.autoThreshold))
                .append(",\"suggestThreshold\":").append(f4(row.suggestThreshold))
                .append('}')
            if (idx < exportedPetPairs.lastIndex) sb.append(',')
            sb.append('\n')
        }
        sb.append("  ]},\n")

        // suspiciousPaintings
        sb.append("  \"suspiciousPaintings\": [\n")
        suspiciousPaintings.forEachIndexed { idx, (f, p) ->
            val m = input.mediaByItemId[f.itemId]
            val csv = indexByItem[f.itemId]?.labelsCsv.orEmpty()
            sb.append("    {")
                .append("\"personId\":").append(q(p.personId))
                .append(",\"name\":").append(q(p.name))
                .append(",\"clusterCount\":").append(p.sampleCount)
                .append(",\"fileName\":").append(q(m?.fileName.orEmpty()))
                .append(",\"relativePath\":").append(q(m?.relativePath.orEmpty()))
                .append(",\"box\":[").append(f4(f.bboxLeft)).append(',').append(f4(f.bboxTop)).append(',')
                .append(f4(f.bboxRight)).append(',').append(f4(f.bboxBottom)).append(']')
                .append(",\"quality\":").append(f4(f.qualityScore))
                .append(",\"labelsCsv\":").append(q(csv))
                .append('}')
            if (idx < suspiciousPaintings.lastIndex) sb.append(',')
            sb.append('\n')
        }
        sb.append("  ],\n")

        // suspiciousCrowdBystanders
        sb.append("  \"suspiciousCrowdBystanders\": [\n")
        suspiciousCrowds.forEachIndexed { idx, (f, p) ->
            val m = input.mediaByItemId[f.itemId]
            val csv = indexByItem[f.itemId]?.labelsCsv.orEmpty()
            sb.append("    {")
                .append("\"personId\":").append(q(p.personId))
                .append(",\"clusterCount\":").append(p.sampleCount)
                .append(",\"photoFaceCount\":").append(photoFaceCounts[f.itemId] ?: 0)
                .append(",\"fileName\":").append(q(m?.fileName.orEmpty()))
                .append(",\"relativePath\":").append(q(m?.relativePath.orEmpty()))
                .append(",\"box\":[").append(f4(f.bboxLeft)).append(',').append(f4(f.bboxTop)).append(',')
                .append(f4(f.bboxRight)).append(',').append(f4(f.bboxBottom)).append(']')
                .append(",\"quality\":").append(f4(f.qualityScore))
                .append(",\"labelsCsv\":").append(q(csv))
                .append('}')
            if (idx < suspiciousCrowds.lastIndex) sb.append(',')
            sb.append('\n')
        }
        sb.append("  ],\n")

        // potentialIgnoredFaces
        sb.append("  \"potentialIgnoredFaces\": [\n")
        ignoredCandidates.forEachIndexed { idx, row ->
            val m = input.mediaByItemId[row.itemId]
            sb.append("    {")
                .append("\"itemId\":").append(q(row.itemId))
                .append(",\"fileName\":").append(q(m?.fileName.orEmpty()))
                .append(",\"relativePath\":").append(q(m?.relativePath.orEmpty()))
                .append(",\"labelsCsv\":").append(q(row.labelsCsv))
                .append(",\"bgFaceCount\":").append(input.bgFaceCountsByItem[row.itemId] ?: 0)
                .append(",\"dateModifiedMs\":").append(row.dateModifiedMs)
                .append('}')
            if (idx < ignoredCandidates.lastIndex) sb.append(',')
            sb.append('\n')
        }
        sb.append("  ],\n")

        // qwenReviewsAudit
        val exportedReviews = input.qwenReviewedRows.take(MAX_QWEN_REVIEWS_EXPORTED)
        var totalQwenRescued = 0
        var totalQwenVetoed = 0
        val timingsMs = ArrayList<Long>(exportedReviews.size)
        for (rev in exportedReviews) {
            rev.inferenceMs?.takeIf { it > 0L }?.let { timingsMs.add(it) }
            for (rf in rev.faces) {
                when (rf.appliedDecision) {
                    QwenRoleReasonerCore.VlmRoleDecision.RESCUE_TO_PRIMARY.name -> totalQwenRescued++
                    QwenRoleReasonerCore.VlmRoleDecision.VETO_TO_BYSTANDER.name -> totalQwenVetoed++
                }
            }
        }
        timingsMs.sort()
        val medianInfMs = if (timingsMs.isEmpty()) 0L else timingsMs[timingsMs.size / 2]
        val meanInfMs = if (timingsMs.isEmpty()) 0L else timingsMs.sum() / timingsMs.size
        sb.append("  \"qwenReviewsAudit\": {\"summary\":{")
            .append("\"reviewedCount\":").append(input.qwenReviewedRows.size)
            .append(",\"pendingCount\":").append(input.qwenPendingCount)
            .append(",\"skippedCount\":").append(input.qwenSkippedCount)
            .append(",\"totalRescued\":").append(totalQwenRescued)
            .append(",\"totalVetoed\":").append(totalQwenVetoed)
            .append(",\"medianInferenceMs\":").append(medianInfMs)
            .append(",\"meanInferenceMs\":").append(meanInfMs)
            .append("},\"reviews\":[\n")
        exportedReviews.forEachIndexed { idx, rev ->
            val m = input.mediaByItemId[rev.itemId]
            val rescuedInPhoto = rev.faces.count {
                it.appliedDecision == QwenRoleReasonerCore.VlmRoleDecision.RESCUE_TO_PRIMARY.name
            }
            val vetoedInPhoto = rev.faces.count {
                it.appliedDecision == QwenRoleReasonerCore.VlmRoleDecision.VETO_TO_BYSTANDER.name
            }
            sb.append("    {")
                .append("\"itemId\":").append(q(rev.itemId))
                .append(",\"fileName\":").append(q(m?.fileName.orEmpty()))
                .append(",\"updatedAtEpochMs\":").append(rev.updatedAtEpochMs)
                .append(",\"inferenceMs\":").append(rev.inferenceMs ?: -1L)
                .append(",\"seededFromLibrary\":").append(rev.seededFromLibrary)
                .append(",\"posterCue\":").append(rev.posterCue)
                .append(",\"faceCount\":").append(rev.faces.size)
                .append(",\"rescuedCount\":").append(rescuedInPhoto)
                .append(",\"vetoedCount\":").append(vetoedInPhoto)
                .append(",\"faces\":[")
            rev.faces.forEachIndexed { fIdx, rf ->
                sb.append('{')
                    .append("\"faceIndex\":").append(rf.faceIndex)
                    .append(",\"som\":").append(rf.somNumber)
                    .append(",\"gate\":").append(q(rf.gate))
                    .append(",\"beforePrimary\":").append(rf.beforePrimary)
                    .append(",\"relW\":").append(f4(rf.relW))
                    .append(",\"pSubject\":").append(rf.pSubject?.let { f4(it) } ?: "null")
                    .append(",\"decision\":").append(rf.appliedDecision?.let { q(it) } ?: "null")
                    .append('}')
                if (fIdx < rev.faces.lastIndex) sb.append(',')
            }
            sb.append("]}")
            if (idx < exportedReviews.lastIndex) sb.append(',')
            sb.append('\n')
        }
        sb.append("  ]}\n")
        sb.append("}\n")

        return BuiltAuditPayload(
            json = sb.toString(),
            humanClusters = humanTotal,
            petClusters = petTotal,
            mergePrompts = mergeSuggestions.size
        )
    }

    private fun f4(v: Float): String =
        if (v.isFinite()) String.format(Locale.US, "%.4f", v) else "0.0000"

    private fun intMapJson(map: Map<String, Int>): String = buildString {
        append('{')
        map.entries.forEachIndexed { idx, (k, v) ->
            append(q(k)).append(':').append(v)
            if (idx < map.size - 1) append(',')
        }
        append('}')
    }

    private fun strListJson(list: List<String>): String = buildString {
        append('[')
        list.forEachIndexed { idx, s ->
            append(q(s))
            if (idx < list.size - 1) append(',')
        }
        append(']')
    }

    private fun q(raw: String): String = buildString(raw.length + 2) {
        append('"')
        for (ch in raw) {
            when (ch) {
                '\\' -> append("\\\\")
                '"' -> append("\\\"")
                '\n' -> append("\\n")
                '\r' -> append("\\r")
                '\t' -> append("\\t")
                '\b' -> append("\\b")
                '\u000C' -> append("\\f")
                else -> {
                    if (ch.code < 0x20) {
                        append(String.format(Locale.US, "\\u%04x", ch.code))
                    } else {
                        append(ch)
                    }
                }
            }
        }
        append('"')
    }
}
