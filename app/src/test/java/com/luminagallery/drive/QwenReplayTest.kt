package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore as Core
import kotlinx.serialization.json.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Replays saved local model outputs. No identity history is available in these fixtures. */
class QwenReplayTest {
    private fun JsonObject.str(key: String) = getValue(key).jsonPrimitive.content
    private fun JsonObject.num(key: String) = str(key).toFloat()
    private fun parse(line: String) = Json.parseToJsonElement(line).jsonObject

    @Test fun replayCachedRoles() {
        replay(false)
        replay(true)
    }

    @Test fun focusedReviewReplay() {
        replay(secondLook = true, focused = true)
    }

    private fun replay(secondLook: Boolean, focused: Boolean = false) {
        val root = File("../build/eval")
        val results = root.resolve(if (focused) "v2_qwen_f16.jsonl" else "vlm_bench/results_qwen35_2b_q40_f16mm_v1json_768.jsonl")
        assumeTrue(results.exists())
        val second = if (focused) {
            val cache = root.resolve("v2_qwen_focused.jsonl")
            assumeTrue(cache.exists())
            cache.readLines().map(::parse).associateBy { it.str("photo_id") }
        } else emptyMap()
        val replies = results.readLines().map(::parse).associateBy { it.str("photo_id") }
        val photos = parse(root.resolve(if (focused) "role_v2_features.json" else "role_bench_features.json").readText()).getValue("photos").jsonArray
        for (split in if (focused) listOf("v2") else listOf("dev", "holdout", "aux")) {
            val rows = root.resolve(if (focused) "replay_v2_aux.jsonl" else "replay_before_$split.jsonl").readLines().map(::parse)
                .associateBy { it.str("photo_id") to it.str("face_idx").toInt() }
            var extraCalls = 0
            var beforeFp = 0
            var beforeFn = 0
            var calls = 0
            var missing = 0
            var unanswered = 0
            var partial = 0
            var actionableMissing = 0
            var ms = 0.0
            var fp = 0
            var fn = 0
            var count = 0
            var total = 0
            for (photo in photos) {
                val p = photo.jsonObject
                val id = p.str("photo_id")
                if (rows.keys.none { it.first == id }) continue
                total++
                val scene = p.getValue("scene_6way").jsonObject
                val poster = !focused && Core.isPosterCue(scene.num("scenePrintedDepiction"), scene.num("scenePosedGroup"),
                    scene.num("sceneCandidGroup"), scene.num("scenePortraitFg"))
                val noFg = p.str("has_no_fg").toBooleanStrict()
                val persons = p.str("scene_person_count").toInt()
                val original = p.getValue("faces").jsonArray.map { element ->
                    val f = element.jsonObject
                    val idx = f.str("idx").toInt()
                    val r = rows.getValue(id to idx)
                    check(r.str("label") == f.str("label"))
                    val kept = r.str("pred_primary").toBooleanStrict()
                    val gate = Core.classifyFaceGate(kept, r.str("is_posed_group").toBooleanStrict(),
                        r.str("is_distant_bystander").toBooleanStrict(), f.num("rel_w"), f.num("ai_saliency"),
                        f.num("ai_depth"), f.num("sharpness"), f.num("matched_person_height"), noFg, poster)
                    val box = f.getValue("norm_box").jsonArray.map { it.jsonPrimitive.float }
                    Core.VlmFaceEvidence(idx, idx + 1, left = box[0], top = box[1], right = box[2], bottom = box[3],
                        gate = gate.name, beforePrimary = kept, relW = f.num("rel_w"), aiDepth = f.num("ai_depth"),
                        aiSaliency = f.num("ai_saliency"), matchedPersonHeight = f.num("matched_person_height"),
                        sharpness = f.num("sharpness"), absEulerY = f.num("abs_euler_y"))
                }
                // Stress case: every automatic identity is new, unnamed and unconfirmed.
                val faces = if (secondLook) Core.withSmallFaceReview(original, poster, noFg, persons) { true } else original
                check(faces.size <= Core.MAX_VLM_FACES_PER_PHOTO)
                val ask = Core.shouldEnqueuePhotoForReview(faces, poster, noFg, persons)
                val reply = replies.getValue(id)
                val probs = mutableMapOf<Int, Float>()
                if (ask) {
                    calls++
                    if (reply.str("skipped").toBooleanStrict()) missing++ else {
                        ms += reply.num("wall_ms")
                        for ((n, idx) in reply.getValue("num_to_face_idx").jsonObject) {
                            val prob = reply.getValue("probs").jsonObject[n]?.jsonPrimitive?.floatOrNull
                            if (prob == null) unanswered++ else probs[idx.jsonPrimitive.int] = prob
                        }
                    }
                }
                if (ask) {
                    val targets = Core.unanswered(Core.VlmPhotoReviewPayload(id, faces.size, persons, noFg, poster, faces), probs)
                    if (targets.isNotEmpty()) partial++
                    actionableMissing += targets.size
                }
                val payload = Core.VlmPhotoReviewPayload(id, faces.size, persons, noFg, poster, faces)
                val request = if (focused) Core.focusedRequest(payload, probs) else null
                val rescued = if (request != null) {
                    extraCalls++
                    val reply2 = second.getValue(id)
                    for (mark in request.faces) {
                        check(reply2.getValue("num_to_face_idx").jsonObject.str(mark.somNumber.toString()).toInt() == mark.faceIndex)
                    }
                    Core.focusedRescues(payload, request, reply2.getValue("probs").jsonObject.entries.associate {
                        it.key.toInt() to it.value.jsonPrimitive.float
                    })
                } else emptySet()
                for (face in faces) {
                    val label = rows.getValue(id to face.faceIndex).str("label")
                    if (label == "AMBIGUOUS") continue
                    count++
                    val prob = probs[face.faceIndex] ?: Float.NaN
                    val decision = Core.reviewDecision(face, prob)
                    val baseline = when (decision) {
                        Core.VlmRoleDecision.KEEP -> face.beforePrimary
                        Core.VlmRoleDecision.VETO_TO_BYSTANDER -> false
                        Core.VlmRoleDecision.RESCUE_TO_PRIMARY -> true
                    }
                    if (baseline && label == "BYSTANDER") beforeFp++
                    if (!baseline && label != "BYSTANDER") beforeFn++
                    val keep = baseline || face.faceIndex in rescued
                    if (keep && label == "BYSTANDER") fp++
                    if (!keep && label != "BYSTANDER") fn++
                }
            }
            check(total > 0 && count > 0)
            if (focused) {
                println("baseline FP=$beforeFp FN=$beforeFn additional calls=$extraCalls")
                check(fp <= beforeFp && fn < beforeFn)
            }
            println("secondLook=$secondLook $split photos=$total calls=$calls missing=$missing unanswered=$unanswered " +
                "partial=$partial missingTargets=$actionableMissing cachedMs=$ms clear=$count FP=$fp FN=$fn")
        }
    }

    @Test fun burstPlannerTiming() {
        for (size in listOf(64, 4096)) {
            val payload = Core.VlmPhotoReviewPayload("test", 0, 0, false, false, emptyList())
            val items = List(size) { Core.BurstReviewCandidate("p$it", "a", (it + 1) * 20000L, 123L, payload) }
            val timings = List(15) {
                kotlin.system.measureNanoTime { check(Core.selectBurstKeyframesAndSiblings(items).keyframeItemIds.size == size) }
            }.drop(5).sorted()
            println("spaced=$size medianNs=${(timings[4] + timings[5]) / 2}")
        }
    }
}
