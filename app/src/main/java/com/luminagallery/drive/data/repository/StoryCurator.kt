package com.luminagallery.drive.data.repository

import com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec
import com.luminagallery.drive.domain.model.CollageAspectRatio
import com.luminagallery.drive.domain.model.CollageBackdropPreset
import com.luminagallery.drive.domain.model.CollageCaptionFont
import com.luminagallery.drive.domain.model.GalleryStory
import com.luminagallery.drive.domain.model.LocationPhotoGroup
import com.luminagallery.drive.domain.model.MagicEditFrame
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.PremadeCollage
import com.luminagallery.drive.domain.model.PremadeCollageKind
import com.luminagallery.drive.domain.model.StoriesFeedData
import com.luminagallery.drive.domain.model.StoryAiThemeInput
import com.luminagallery.drive.domain.model.StoryCategory
import com.luminagallery.drive.domain.model.StoryDayBucket
import com.luminagallery.drive.domain.model.StoryKind
import com.luminagallery.drive.domain.model.StoryLook
import com.luminagallery.drive.domain.model.StoryMagicEdit
import com.luminagallery.drive.domain.model.StoryPersonInput
import java.time.DayOfWeek
import java.time.Instant
import java.time.LocalDate
import java.time.Month
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.temporal.ChronoUnit
import java.util.Locale
import kotlin.math.abs
import kotlin.math.min

/**
 * Pure-Kotlin Stories Curation Engine:
 * Transforms raw photos, dates, favorites, GPS locations, and recognized People & Pets into:
 *  - Clean Featured Memories (On This Day, Top Trips, Day Trips, People/Pets, Favorites)
 *  - Visit-clustered Trips & Day Trips (splitting repeat visits >3 days apart + active day outings)
 *  - People & Pets Spotlights (named/favorite people, pets, and shared "Together" moments)
 *  - Clean, natural-color geometric Collages built from Trips, Day Trips, People, and Pets
 */
object StoryCurator {

    private const val NEUTRAL_ACCENT = 0xFF4E8BFFL

    private val MONTH_DAY_FMT: DateTimeFormatter = DateTimeFormatter.ofPattern("MMMM d", Locale.getDefault())
    private val SHORT_DATE_FMT: DateTimeFormatter = DateTimeFormatter.ofPattern("MMM d", Locale.getDefault())
    private val WEEKDAY_SHORT_FMT: DateTimeFormatter = DateTimeFormatter.ofPattern("EEE, MMM d", Locale.getDefault())
    private val STAMP_DATE_FMT: DateTimeFormatter = DateTimeFormatter.ofPattern("MMM d, yyyy", Locale.US)

    private val SCREENSHOT_HINTS = listOf("screenshot", "screen_shot", "screencap", "screenrecord")
    private val LOW_SIGNAL_STORY_HINTS = listOf(
        "screenshot", "screen_shot", "screencap", "screenrecord",
        "sticker", "cache", "temp", ".thumbnails", "thumbnails", "emoji"
    )
    private val LOW_SIGNAL_HINTS = listOf("screenshot", "download", "sticker", "meme", "cache", "temp")

    /**
     * File extensions that cannot be reliably decoded into standard Story cards/slides (camera RAWs
     * including Fujifilm `.raf`, proprietary `.fif`, Fujifilm 10-bit `.hif`, high-bit-depth TIFF,
     * vector/layered graphics). Standard `.jpg`/`.jpeg`/`.png`/`.webp`/`.heic` photos remain allowed.
     */
    private val UNSUPPORTED_STORY_EXTS: Set<String> = setOf(
        "dng", "cr2", "cr3", "nef", "nrw", "arw", "srf", "sr2",
        "orf", "rw2", "raf", "pef", "srw", "x3f", "raw", "iiq",
        "rwl", "3fr", "erf", "mef", "mrw", "mos", "kdc", "dcr", "gpr",
        "fif", "hif", "tif", "tiff", "psd", "bmp", "svg", "ico", "exr", "hdr", "jxl"
    )

    private val CLEAN_COLLAGE_LAYOUTS = listOf(
        CollageLayoutMode.BENTO_EDITORIAL,
        CollageLayoutMode.HERO_TOP,
        CollageLayoutMode.AUTO_GRID,
        CollageLayoutMode.SPOTLIGHT_SPLIT
    )

    fun curateFeed(
        allMedia: List<MediaItem>,
        locations: List<LocationPhotoGroup>,
        favoriteStoryIds: Set<String>,
        favoriteItemIds: Set<String> = emptySet(),
        dayLocations: Map<String, String> = emptyMap(),
        people: List<StoryPersonInput> = emptyList(),
        aiThemes: List<StoryAiThemeInput> = emptyList(),
        semanticEmbeddings: Map<String, ByteArray> = emptyMap(),
        excludedLowValueItemIds: Set<String> = emptySet(),
        today: LocalDate = LocalDate.now(),
        zone: ZoneId = ZoneId.systemDefault()
    ): StoriesFeedData {
        if (allMedia.isEmpty()) return StoriesFeedData()

        val allPhotos = allMedia.filter { isDisplayableStoryPhoto(it) }
        val nonLowSignalPhotos = allPhotos.filterNot {
            isLikelyScreenshot(it) || isLowSignalForStory(it) || it.id in excludedLowValueItemIds
        }
        val curatedPhotos = nonLowSignalPhotos.ifEmpty { allPhotos }
        val curatedById = curatedPhotos.associateBy { it.id }

        // Map each itemId -> resolved city name from location groups for smart titling
        val cityByItemId = HashMap<String, String>(locations.sumOf { it.items.size }.coerceAtLeast(16))
        for (loc in locations) {
            val cleanCity = loc.displayName.trim()
            if (cleanCity.isNotBlank() && !cleanCity.contains("°")) {
                for (item in loc.items) {
                    cityByItemId[item.id] = cleanCity
                }
            }
        }

        val stories = mutableListOf<GalleryStory>()
        val magicEdits = mutableListOf<StoryMagicEdit>()

        // Group curated photos by LocalDate (descending)
        val byDate = curatedPhotos.groupBy { item ->
            Instant.ofEpochMilli(item.createdTimeEpochMs).atZone(zone).toLocalDate()
        }.toSortedMap(compareByDescending { it })

        fun resolveCityForItems(items: List<MediaItem>): String? {
            val counts = LinkedHashMap<String, Int>()
            for (item in items) {
                val c = cityByItemId[item.id]
                    ?: dayLocations[item.daySectionLabel]?.substringBefore(",")?.trim()?.takeIf { it.isNotBlank() }
                if (!c.isNullOrBlank()) {
                    counts[c] = (counts[c] ?: 0) + 1
                }
            }
            return counts.maxByOrNull { it.value }?.key
        }

        // =========================================================================
        // 1. VISIT-CLUSTERED TRIPS (splitting repeat visits > 3 days apart)
        // =========================================================================
        val tripVisits = mutableListOf<TripVisit>()
        for (loc in locations) {
            if (loc.items.size < 2) continue
            val sortedLocItems = loc.items
                .filter {
                    isDisplayableStoryPhoto(it) &&
                        !isLikelyScreenshot(it) &&
                        !isLowSignalForStory(it) &&
                        it.id !in excludedLowValueItemIds
                }
                .ifEmpty { loc.items.filter { isDisplayableStoryPhoto(it) } }
                .sortedByDescending { it.createdTimeEpochMs }
            if (sortedLocItems.size < 2) continue

            var start = 0
            for (end in 1..sortedLocItems.size) {
                val prevDay = Instant.ofEpochMilli(sortedLocItems[end - 1].createdTimeEpochMs).atZone(zone).toLocalDate()
                val nextDay = sortedLocItems.getOrNull(end)?.let {
                    Instant.ofEpochMilli(it.createdTimeEpochMs).atZone(zone).toLocalDate()
                }
                if (nextDay != null && abs(ChronoUnit.DAYS.between(nextDay, prevDay)) <= 3L) continue
                val visitItems = sortedLocItems.subList(start, end)
                if (visitItems.size >= 3 || (locations.size <= 3 && visitItems.size >= 2)) {
                    val newest = Instant.ofEpochMilli(visitItems.first().createdTimeEpochMs).atZone(zone).toLocalDate()
                    val oldest = Instant.ofEpochMilli(visitItems.last().createdTimeEpochMs).atZone(zone).toLocalDate()
                    tripVisits += TripVisit(
                        location = loc,
                        items = visitItems.take(50),
                        newestDate = newest,
                        oldestDate = oldest
                    )
                }
                start = end
            }
        }

        val sortedTrips = tripVisits.sortedByDescending { it.newestDate }.take(14)
        val tripCoveredDates = HashSet<LocalDate>()
        val tripStories = mutableListOf<GalleryStory>()

        sortedTrips.forEach { visit ->
            val daySpan = (ChronoUnit.DAYS.between(visit.oldestDate, visit.newestDate) + 1).toInt().coerceAtLeast(1)
            var d = visit.oldestDate
            while (!d.isAfter(visit.newestDate)) {
                tripCoveredDates.add(d)
                d = d.plusDays(1)
            }
            val dateRange = if (daySpan > 1) {
                "${SHORT_DATE_FMT.format(visit.oldestDate)} – ${SHORT_DATE_FMT.format(visit.newestDate)}, ${visit.newestDate.year}"
            } else {
                "${SHORT_DATE_FMT.format(visit.newestDate)}, ${visit.newestDate.year}"
            }
            val storyId = "trip_${visit.location.locationKey}_${visit.newestDate}"
            val cover = pickHeroCover(visit.items, favoriteItemIds)
            val isDayTrip = daySpan == 1
            val tripStory = GalleryStory(
                id = storyId,
                title = visit.location.displayName,
                subtitle = if (visit.location.country.isNotBlank()) {
                    "${visit.location.country} · $dateRange"
                } else {
                    dateRange
                },
                dateRangeLabel = dateRange,
                daySpanLabel = if (isDayTrip) {
                    "Day trip · ${visit.items.size} photos"
                } else {
                    "$daySpan days · ${visit.items.size} photos"
                },
                category = StoryCategory.TRIP,
                coverItem = cover,
                items = visit.items,
                isNew = false,
                isFavorited = storyId in favoriteStoryIds,
                kind = if (isDayTrip) StoryKind.DAY_TRIP else StoryKind.TRIP_RECAP,
                defaultLook = StoryLook.NATURAL,
                locationLabel = visit.location.displayName,
                badgeLabel = if (isDayTrip) "Day trip" else "Trip",
                accentColorArgb = NEUTRAL_ACCENT,
                previewItems = selectDiversePhotos(visit.items, 4, favoriteItemIds, semanticEmbeddings)
            )
            tripStories += tripStory
        }

        // =========================================================================
        // 2. DAY TRIPS & RECENT DAY HIGHLIGHTS (for days not already covered by GPS trips)
        // =========================================================================
        val dayBuckets = mutableListOf<StoryDayBucket>()
        val dayTripStories = mutableListOf<GalleryStory>()

        byDate.entries.forEach { (date, dayItems) ->
            if (dayItems.size >= 2) {
                val city = resolveCityForItems(dayItems)
                val dayLabel = WEEKDAY_SHORT_FMT.format(date)
                if (dayBuckets.size < 30) {
                    dayBuckets += StoryDayBucket(
                        id = "daybucket_$date",
                        title = city?.let { "$dayLabel · $it" } ?: dayLabel,
                        subtitle = "${dayItems.size} photos",
                        locationLabel = city,
                        items = dayItems.take(30)
                    )
                }
                if (date !in tripCoveredDates && dayTripStories.size < 10 &&
                    (dayItems.size >= 4 || (tripStories.isEmpty() && dayItems.size >= 2))
                ) {
                    val storyId = "daytrip_$date"
                    val cover = pickHeroCover(dayItems, favoriteItemIds)
                    val dateLabel = "${MONTH_DAY_FMT.format(date)}, ${date.year}"
                    val title = if (!city.isNullOrBlank()) {
                        "Day in $city"
                    } else {
                        dayLabel
                    }
                    dayTripStories += GalleryStory(
                        id = storyId,
                        title = title,
                        subtitle = "$dateLabel · ${dayItems.size} photos",
                        dateRangeLabel = dateLabel,
                        daySpanLabel = "${dayItems.size} photos",
                        category = StoryCategory.DAY_TRIP,
                        coverItem = cover,
                        items = dayItems.sortedByDescending { it.createdTimeEpochMs }.take(40),
                        isNew = false,
                        isFavorited = storyId in favoriteStoryIds,
                        kind = if (!city.isNullOrBlank()) StoryKind.DAY_TRIP else StoryKind.DAY_SPOTLIGHT,
                        defaultLook = StoryLook.NATURAL,
                        locationLabel = city,
                        badgeLabel = "Day trip",
                        accentColorArgb = NEUTRAL_ACCENT,
                        previewItems = selectDiversePhotos(dayItems, 4, favoriteItemIds, semanticEmbeddings)
                    )
                }
            }
        }

        // =========================================================================
        // 3. PEOPLE & PETS SPOTLIGHTS (plus "Together" Duo Memories)
        // =========================================================================
        val resolvedPeople = people.mapNotNull { person ->
            val items = person.photoIds.mapNotNull { curatedById[it] }
                .sortedByDescending { it.createdTimeEpochMs }
            if (items.size < 2) return@mapNotNull null
            ResolvedPersonPool(person = person, items = items)
        }

        val humanPools = resolvedPeople
            .filter { !it.person.isPet }
            .sortedWith(
                compareByDescending<ResolvedPersonPool> { it.person.name.isNotBlank() }
                    .thenByDescending { it.person.isFavorite }
                    .thenByDescending { it.items.size }
            )
        val hasNamedHumans = humanPools.any { it.person.name.isNotBlank() }
        // Show named people with their real names; never backfill generic "Spotlight" cards
        // when the user already has named people.
        val selectedHumans = if (hasNamedHumans) {
            humanPools.filter { it.person.name.isNotBlank() }.take(12)
        } else {
            humanPools.filter { it.items.size >= 3 }.ifEmpty { humanPools }.take(6)
        }

        val namedPersonStoryIds = HashSet<String>()
        val personStories = mutableListOf<GalleryStory>()
        selectedHumans.forEachIndexed { idx, pool ->
            val p = pool.person
            val storyId = "person_${p.personId}"
            val cover = p.coverPhotoId?.let { curatedById[it] } ?: pickHeroCover(pool.items, favoriteItemIds)
            val trimmedName = p.name.trim()
            val isNamed = trimmedName.isNotBlank()
            if (isNamed) namedPersonStoryIds.add(storyId)
            val displayTitle = if (isNamed) trimmedName else "Person ${idx + 1}"
            val newestDate = Instant.ofEpochMilli(pool.items.first().createdTimeEpochMs).atZone(zone).toLocalDate()
            val oldestDate = Instant.ofEpochMilli(pool.items.last().createdTimeEpochMs).atZone(zone).toLocalDate()
            val spanLabel = if (oldestDate.year != newestDate.year) {
                "${oldestDate.year} – ${newestDate.year}"
            } else {
                "${newestDate.year}"
            }
            val storyItems = selectDiversePhotos(pool.items, 40, favoriteItemIds, semanticEmbeddings)
            personStories += GalleryStory(
                id = storyId,
                title = displayTitle,
                subtitle = "${pool.items.size} photos · $spanLabel",
                dateRangeLabel = spanLabel,
                daySpanLabel = "${pool.items.size} photos",
                category = StoryCategory.PERSON,
                coverItem = cover,
                items = storyItems,
                isNew = false,
                isFavorited = storyId in favoriteStoryIds,
                kind = StoryKind.PERSON_SPOTLIGHT,
                defaultLook = StoryLook.NATURAL,
                badgeLabel = "Person",
                accentColorArgb = NEUTRAL_ACCENT,
                previewItems = selectDiversePhotos(pool.items, 4, favoriteItemIds, semanticEmbeddings),
                personId = p.personId,
                avatarCropPath = p.avatarCropPath
            )
        }

        // Pet Spotlights (mirror humans: suppress unnamed pet spotlights once named pets exist)
        val allPetPools = resolvedPeople
            .filter { it.person.isPet }
            .sortedWith(
                compareByDescending<ResolvedPersonPool> { it.person.name.isNotBlank() }
                    .thenByDescending { it.person.isFavorite }
                    .thenByDescending { it.items.size }
            )
        val namedPetPools = allPetPools.filter { it.person.name.isNotBlank() }
        val petPools = (if (namedPetPools.isNotEmpty()) namedPetPools else allPetPools).take(8)

        val petStories = mutableListOf<GalleryStory>()
        petPools.forEach { pool ->
            val p = pool.person
            val storyId = "pet_${p.personId}"
            val cover = p.coverPhotoId?.let { curatedById[it] } ?: pickHeroCover(pool.items, favoriteItemIds)
            val species = p.speciesLabel?.takeIf { it.isNotBlank() }
            val displayTitle = p.name.trim().ifBlank { species ?: "Pet" }
            val subtitle = if (p.name.isNotBlank() && species != null && !p.name.equals(species, ignoreCase = true)) {
                "$species · ${pool.items.size} photos"
            } else {
                "${pool.items.size} photos"
            }
            val storyItems = selectDiversePhotos(pool.items, 40, favoriteItemIds, semanticEmbeddings)
            petStories += GalleryStory(
                id = storyId,
                title = displayTitle,
                subtitle = subtitle,
                dateRangeLabel = species ?: "Pet",
                daySpanLabel = "${pool.items.size} photos",
                category = StoryCategory.PET,
                coverItem = cover,
                items = storyItems,
                isNew = false,
                isFavorited = storyId in favoriteStoryIds,
                kind = StoryKind.PET_SPOTLIGHT,
                defaultLook = StoryLook.NATURAL,
                badgeLabel = species ?: "Pet",
                accentColorArgb = NEUTRAL_ACCENT,
                previewItems = selectDiversePhotos(pool.items, 4, favoriteItemIds, semanticEmbeddings),
                personId = p.personId,
                avatarCropPath = p.avatarCropPath
            )
        }

        // "Together" Duo Stories (reserve up to 4 named pet slots so families with >= 8 named humans
        // still get "Person & Pet" and "Pet & Pet" Together stories!)
        val namedHumanPools = selectedHumans.filter { it.person.name.isNotBlank() }
        val namedPetDuoPools = petPools.filter { it.person.name.isNotBlank() }.take(4)
        val humanCap = (10 - namedPetDuoPools.size).coerceAtLeast(6)
        val namedPools = namedHumanPools.take(humanCap) + namedPetDuoPools
        val duoCandidates = mutableListOf<Pair<Pair<ResolvedPersonPool, ResolvedPersonPool>, List<MediaItem>>>()
        for (i in 0 until namedPools.size) {
            val a = namedPools[i]
            val aIds = a.items.mapTo(HashSet()) { it.id }
            for (j in i + 1 until namedPools.size) {
                val b = namedPools[j]
                val shared = b.items.filter { it.id in aIds }
                if (shared.size >= 3) {
                    duoCandidates += (a to b) to shared
                }
            }
        }
        duoCandidates
            .sortedByDescending { it.second.size }
            .take(3)
            .forEach { (pair, sharedItems) ->
                val (a, b) = pair
                val idPair = listOf(a.person.personId, b.person.personId).sorted().joinToString("_")
                val storyId = "together_$idPair"
                val cover = pickHeroCover(sharedItems, favoriteItemIds)
                personStories += GalleryStory(
                    id = storyId,
                    title = "${a.person.name.trim()} & ${b.person.name.trim()}",
                    subtitle = "${sharedItems.size} photos together",
                    dateRangeLabel = "Together",
                    daySpanLabel = "${sharedItems.size} photos",
                    category = StoryCategory.PERSON,
                    coverItem = cover,
                    items = selectDiversePhotos(sharedItems, 36, favoriteItemIds, semanticEmbeddings),
                    isNew = false,
                    isFavorited = storyId in favoriteStoryIds,
                    kind = StoryKind.TOGETHER,
                    defaultLook = StoryLook.NATURAL,
                    badgeLabel = "Together",
                    accentColorArgb = NEUTRAL_ACCENT,
                    previewItems = selectDiversePhotos(sharedItems, 4, favoriteItemIds, semanticEmbeddings)
                )
            }

        // =========================================================================
        // 3B. ON-DEVICE AI SMART HIGHLIGHTS (Visual Echoes & Curated Scene Themes)
        // =========================================================================
        val aiHighlightStories = mutableListOf<GalleryStory>()
        val themeItemSets = LinkedHashMap<String, Set<String>>()
        for (theme in aiThemes) {
            val validIds = theme.itemIds.filterTo(HashSet()) { it in curatedById }
            if (validIds.size >= 3) {
                themeItemSets[theme.title] = validIds
            }
        }

        // Cross-day Visual Echoes ("Through Time" / "Similar Moments" across different days)
        val visualEchoStories = buildVisualEchoStories(
            curatedPhotos = curatedPhotos,
            semanticEmbeddings = semanticEmbeddings,
            favoriteStoryIds = favoriteStoryIds,
            favoriteItemIds = favoriteItemIds,
            themeItemSets = themeItemSets,
            resolveCity = ::resolveCityForItems,
            zone = zone
        )
        aiHighlightStories += visualEchoStories

        // Editorial AI Scene Themes (Golden Hour, By the Water, Coffee & Cafes, City Nights, ...)
        val acceptedThemePhotoSets = mutableListOf<Set<String>>()
        for (theme in aiThemes) {
            if (aiHighlightStories.size >= 7) break
            val rankedPhotos = theme.itemIds.mapNotNull { curatedById[it] }
            if (rankedPhotos.size < 4) continue
            val rankedIdSet = rankedPhotos.mapTo(HashSet(rankedPhotos.size)) { it.id }
            val redundant = acceptedThemePhotoSets.any { existing ->
                val overlap = rankedIdSet.count { it in existing }
                overlap.toFloat() / min(rankedIdSet.size, existing.size).coerceAtLeast(1) > 0.70f
            }
            if (redundant) continue
            acceptedThemePhotoSets += rankedIdSet

            val storyId = "ai_theme_${theme.themeId}"
            val diverseItems = selectDiversePhotos(rankedPhotos, 36, favoriteItemIds, semanticEmbeddings)
            if (diverseItems.size < 3) continue
            // Ranked list is ordered by AI match confidence — prefer a top-ranked favorite or crisp top match as cover
            val topConfident = rankedPhotos.take(6)
            val cover = topConfident.firstOrNull { it.id in favoriteItemIds && !isLowSignalPath(it) }
                ?: topConfident.firstOrNull { !isLowSignalPath(it) }
                ?: topConfident.first()

            val newestDate = Instant.ofEpochMilli(diverseItems.maxOf { it.createdTimeEpochMs }).atZone(zone).toLocalDate()
            val oldestDate = Instant.ofEpochMilli(diverseItems.minOf { it.createdTimeEpochMs }).atZone(zone).toLocalDate()
            val spanLabel = if (oldestDate.year != newestDate.year) {
                "${oldestDate.year} – ${newestDate.year}"
            } else {
                "${newestDate.year}"
            }
            aiHighlightStories += GalleryStory(
                id = storyId,
                title = theme.title,
                subtitle = "${rankedPhotos.size} photos · $spanLabel",
                dateRangeLabel = spanLabel,
                daySpanLabel = "${rankedPhotos.size} photos",
                category = StoryCategory.AI_HIGHLIGHT,
                coverItem = cover,
                items = diverseItems,
                isNew = false,
                isFavorited = storyId in favoriteStoryIds,
                kind = StoryKind.AI_SCENE_THEME,
                defaultLook = StoryLook.NATURAL,
                badgeLabel = "Highlight",
                accentColorArgb = NEUTRAL_ACCENT,
                previewItems = selectDiversePhotos(rankedPhotos, 4, favoriteItemIds, semanticEmbeddings)
            )
        }

        // =========================================================================
        // 4. FEATURED HERO STORIES (clean, concise top highlights)
        // =========================================================================
        val featuredStories = mutableListOf<GalleryStory>()

        // 4A. "On This Day" Flashbacks (±3 days in prior years)
        val onThisDayByYear = byDate.entries
            .filter { (date, _) ->
                val yearsAgo = today.year - date.year
                if (yearsAgo < 1) return@filter false
                val anniversary = runCatching { date.withYear(today.year) }.getOrNull() ?: return@filter false
                abs(ChronoUnit.DAYS.between(today, anniversary)) <= 3L
            }
            .groupBy { it.key.year }
            .entries
            .sortedByDescending { it.key }

        onThisDayByYear.take(2).forEach { (year, dayEntries) ->
            val items = dayEntries.flatMap { it.value }.sortedByDescending { it.createdTimeEpochMs }.take(36)
            if (items.size >= 2) {
                val yearsAgo = today.year - year
                val city = resolveCityForItems(items)
                val anchorDate = dayEntries.first().key
                val cover = pickHeroCover(items, favoriteItemIds)
                val storyId = "onthisday_${year}_${anchorDate.monthValue}_${anchorDate.dayOfMonth}"
                val title = if (city != null) {
                    "$city · ${if (yearsAgo == 1) "1 year ago" else "$yearsAgo years ago"}"
                } else {
                    if (yearsAgo == 1) "1 year ago" else "$yearsAgo years ago"
                }
                featuredStories += GalleryStory(
                    id = storyId,
                    title = title,
                    subtitle = "${MONTH_DAY_FMT.format(anchorDate)}, $year",
                    dateRangeLabel = "${MONTH_DAY_FMT.format(anchorDate)}, $year",
                    daySpanLabel = "${items.size} photos",
                    category = StoryCategory.FEATURED,
                    coverItem = cover,
                    items = items,
                    isNew = false,
                    isFavorited = storyId in favoriteStoryIds,
                    kind = StoryKind.ON_THIS_DAY,
                    defaultLook = StoryLook.NATURAL,
                    locationLabel = city,
                    badgeLabel = "On this day",
                    accentColorArgb = NEUTRAL_ACCENT,
                    previewItems = selectDiversePhotos(items, 4, favoriteItemIds)
                )
            }
        }

        // 4B. Recent Multi-day / Weekend / Active Day Hero Clusters
        val activeDates = byDate.entries.filter { it.value.size >= 4 }
            .ifEmpty { byDate.entries.filter { it.value.size >= 2 } }
            .ifEmpty { byDate.entries.take(1) }

        val clusters = mutableListOf<List<Pair<LocalDate, List<MediaItem>>>>()
        for ((date, dayItems) in activeDates) {
            val current = clusters.lastOrNull()
            if (current != null && ChronoUnit.DAYS.between(date, current.last().first) <= 2L) {
                clusters[clusters.lastIndex] = current + (date to dayItems)
            } else {
                clusters.add(listOf(date to dayItems))
            }
        }

        clusters.take(3).forEach { cluster ->
            val clusterItems = cluster.flatMap { it.second }.sortedByDescending { it.createdTimeEpochMs }.take(45)
            val newestDate = cluster.first().first
            val oldestDate = cluster.last().first
            val daySpan = (ChronoUnit.DAYS.between(oldestDate, newestDate) + 1).toInt().coerceAtLeast(1)
            val city = resolveCityForItems(clusterItems)
            val isWeekend = cluster.any { (d, _) -> d.dayOfWeek == DayOfWeek.SATURDAY || d.dayOfWeek == DayOfWeek.SUNDAY }
            val cover = pickHeroCover(clusterItems, favoriteItemIds)
            val storyId = "journal_$newestDate"

            val dateRange = if (daySpan > 1) {
                "${SHORT_DATE_FMT.format(oldestDate)} – ${SHORT_DATE_FMT.format(newestDate)}, ${newestDate.year}"
            } else {
                "${MONTH_DAY_FMT.format(newestDate)}, ${newestDate.year}"
            }

            val (title, badge, kind) = when {
                city != null && daySpan >= 2 -> Triple(
                    if (isWeekend && daySpan <= 3) "$city Weekend" else city,
                    "Trip",
                    StoryKind.TRIP_RECAP
                )
                city != null -> Triple(
                    "Day in $city",
                    "Day trip",
                    StoryKind.DAY_TRIP
                )
                isWeekend && daySpan in 2..3 -> Triple(
                    "Weekend",
                    "Weekend",
                    StoryKind.WEEKEND_ESCAPE
                )
                else -> Triple(
                    WEEKDAY_SHORT_FMT.format(newestDate),
                    "Day",
                    StoryKind.DAY_SPOTLIGHT
                )
            }

            featuredStories += GalleryStory(
                id = storyId,
                title = title,
                subtitle = "$dateRange · ${clusterItems.size} photos",
                dateRangeLabel = dateRange,
                daySpanLabel = if (daySpan > 1) "$daySpan days" else "${clusterItems.size} photos",
                category = StoryCategory.FEATURED,
                coverItem = cover,
                items = clusterItems,
                isNew = false,
                isFavorited = storyId in favoriteStoryIds,
                kind = kind,
                defaultLook = StoryLook.NATURAL,
                locationLabel = city,
                badgeLabel = badge,
                accentColorArgb = NEUTRAL_ACCENT,
                previewItems = selectDiversePhotos(clusterItems, 4, favoriteItemIds)
            )
        }

        // 4C. Top Named Person or Pet Highlight in Hero Carousel (when present)
        val topSpotlight = (personStories.firstOrNull { it.kind == StoryKind.TOGETHER }
            ?: personStories.firstOrNull { it.id in namedPersonStoryIds }
            ?: petStories.firstOrNull())
        if (topSpotlight != null && featuredStories.size < 5) {
            featuredStories += topSpotlight.copy(
                id = "featured_${topSpotlight.id}",
                category = StoryCategory.FEATURED,
                isFavorited = "featured_${topSpotlight.id}" in favoriteStoryIds || topSpotlight.isFavorited
            )
        }

        // 4C-AI. Promote strongest AI Highlight (Visual Echoes or Scene Theme) into Featured Carousel
        val topAiHighlight = aiHighlightStories.firstOrNull { it.kind == StoryKind.VISUAL_ECHOES }
            ?: aiHighlightStories.firstOrNull { it.items.size >= 4 }
        if (topAiHighlight != null && featuredStories.size < 6) {
            featuredStories += topAiHighlight.copy(
                id = "featured_${topAiHighlight.id}",
                category = StoryCategory.FEATURED,
                isFavorited = "featured_${topAiHighlight.id}" in favoriteStoryIds || topAiHighlight.isFavorited
            )
        }

        // 4D. Favorites Showcase Featured Story (if user has 3+ favorite photos)
        val favoritePhotos = curatedPhotos.filter { it.id in favoriteItemIds }
        if (favoritePhotos.size >= 3) {
            val favItems = favoritePhotos.take(40)
            val favId = "featured_favorites_best"
            featuredStories += GalleryStory(
                id = favId,
                title = "Favorites",
                subtitle = "${favoritePhotos.size} favorite photos",
                dateRangeLabel = favItems.first().monthYearLabel,
                daySpanLabel = "${favItems.size} photos",
                category = StoryCategory.FEATURED,
                coverItem = favItems.first(),
                items = favItems,
                isNew = false,
                isFavorited = favId in favoriteStoryIds,
                kind = StoryKind.FAVORITES,
                defaultLook = StoryLook.NATURAL,
                badgeLabel = "Favorites",
                accentColorArgb = NEUTRAL_ACCENT,
                previewItems = selectDiversePhotos(favItems, 4, favoriteItemIds)
            )
        }

        // Assemble stories list
        stories += featuredStories
        stories += tripStories
        stories += dayTripStories
        stories += personStories
        stories += petStories
        stories += aiHighlightStories

        // =========================================================================
        // 5. CLEAN PREMADE COLLAGES (Trips, AI Visual Match, People, Pets, Days & Favorites)
        // =========================================================================
        val tripCollages = mutableListOf<PremadeCollage>()
        val aiVibeCollages = mutableListOf<PremadeCollage>()
        val personCollages = mutableListOf<PremadeCollage>()
        val petCollages = mutableListOf<PremadeCollage>()
        val dayCollages = mutableListOf<PremadeCollage>()
        var layoutCursor = 0

        fun nextCleanLayout(): CollageLayoutMode =
            CLEAN_COLLAGE_LAYOUTS[(layoutCursor++) % CLEAN_COLLAGE_LAYOUTS.size]

        // 5A. Trip Collages
        sortedTrips.take(4).forEach { visit ->
            val tripPhotos = visit.items.filterNot { it.isVideo }
            if (tripPhotos.size >= 2) {
                val picked = selectDiversePhotos(tripPhotos, minOf(4, tripPhotos.size), favoriteItemIds, semanticEmbeddings)
                if (picked.size >= 2) {
                    val dateStamp = "${visit.location.displayName} · ${SHORT_DATE_FMT.format(visit.newestDate)}"
                    tripCollages += PremadeCollage(
                        id = "collage_trip_${visit.location.locationKey}_${visit.newestDate}",
                        title = visit.location.displayName,
                        subtitle = "Trip · ${picked.size} photos",
                        stampLabel = dateStamp,
                        kind = PremadeCollageKind.TRIP_POSTCARD,
                        items = picked,
                        layoutName = nextCleanLayout().name,
                        aspectRatio = CollageAspectRatio.PORTRAIT_4_5,
                        backdrop = CollageBackdropPreset.OBSIDIAN,
                        look = StoryLook.NATURAL,
                        showCaptionStamp = false,
                        captionFont = CollageCaptionFont.MODERN_SANS,
                        accentColorArgb = NEUTRAL_ACCENT
                    )
                }
            }
        }

        // 5A-AI. Visually Cohesive AI Collages (photos sharing a harmonious color, mood & subject)
        aiVibeCollages += buildVisualVibeCollages(
            curatedPhotos = curatedPhotos,
            semanticEmbeddings = semanticEmbeddings,
            themeItemSets = themeItemSets,
            resolveCity = ::resolveCityForItems,
            nextLayout = ::nextCleanLayout
        )

        // 5B. Person Collages (named people only so unnamed placeholders never clutter collages)
        personStories.filter { it.kind != StoryKind.TOGETHER && it.id in namedPersonStoryIds }.take(4).forEach { ps ->
            val photos = ps.items.filterNot { it.isVideo }
            if (photos.size >= 2) {
                val picked = selectDiversePhotos(photos, minOf(4, photos.size), favoriteItemIds, semanticEmbeddings)
                if (picked.size >= 2) {
                    personCollages += PremadeCollage(
                        id = "collage_${ps.id}",
                        title = ps.title,
                        subtitle = "Person · ${picked.size} photos",
                        stampLabel = ps.title,
                        kind = PremadeCollageKind.PERSON_COLLAGE,
                        items = picked,
                        layoutName = nextCleanLayout().name,
                        aspectRatio = CollageAspectRatio.PORTRAIT_4_5,
                        backdrop = CollageBackdropPreset.OBSIDIAN,
                        look = StoryLook.NATURAL,
                        showCaptionStamp = false,
                        captionFont = CollageCaptionFont.MODERN_SANS,
                        accentColorArgb = NEUTRAL_ACCENT
                    )
                }
            }
        }

        // 5C. Pet Collages
        petStories.take(3).forEach { pet ->
            val photos = pet.items.filterNot { it.isVideo }
            if (photos.size >= 2) {
                val picked = selectDiversePhotos(photos, minOf(4, photos.size), favoriteItemIds, semanticEmbeddings)
                if (picked.size >= 2) {
                    petCollages += PremadeCollage(
                        id = "collage_${pet.id}",
                        title = pet.title,
                        subtitle = "Pet · ${picked.size} photos",
                        stampLabel = pet.title,
                        kind = PremadeCollageKind.PET_COLLAGE,
                        items = picked,
                        layoutName = nextCleanLayout().name,
                        aspectRatio = CollageAspectRatio.PORTRAIT_4_5,
                        backdrop = CollageBackdropPreset.OBSIDIAN,
                        look = StoryLook.NATURAL,
                        showCaptionStamp = false,
                        captionFont = CollageCaptionFont.MODERN_SANS,
                        accentColorArgb = NEUTRAL_ACCENT
                    )
                }
            }
        }

        // 5D. Day Trip / Day Collages
        byDate.entries.forEach { (date, dayItems) ->
            if (dayCollages.size >= 4) return@forEach
            if (dayItems.size >= 2) {
                val city = resolveCityForItems(dayItems)
                val dayLabel = WEEKDAY_SHORT_FMT.format(date)
                val picked = selectDiversePhotos(dayItems, minOf(4, dayItems.size), favoriteItemIds, semanticEmbeddings)
                if (picked.size >= 2) {
                    val title = city?.let { "Day in $it" } ?: dayLabel
                    val stamp = if (!city.isNullOrBlank()) "$city · ${SHORT_DATE_FMT.format(date)}" else dayLabel
                    dayCollages += PremadeCollage(
                        id = "collage_day_$date",
                        title = title,
                        subtitle = "Day · ${picked.size} photos",
                        stampLabel = stamp,
                        kind = PremadeCollageKind.DAY_RECAP,
                        items = picked,
                        layoutName = nextCleanLayout().name,
                        aspectRatio = CollageAspectRatio.PORTRAIT_4_5,
                        backdrop = CollageBackdropPreset.OBSIDIAN,
                        look = StoryLook.NATURAL,
                        showCaptionStamp = false,
                        captionFont = CollageCaptionFont.MODERN_SANS,
                        accentColorArgb = NEUTRAL_ACCENT
                    )
                }
            }
        }

        // Interleave collages thoughtfully across Trips, AI Visual Match, People, Pets, and Days
        val premadeCollages = mutableListOf<PremadeCollage>()
        val queues = listOf(tripCollages, aiVibeCollages, personCollages, petCollages, dayCollages)
        val maxQueueSize = queues.maxOfOrNull { it.size } ?: 0
        for (idx in 0 until maxQueueSize) {
            for (q in queues) {
                q.getOrNull(idx)?.let { premadeCollages += it }
            }
        }

        // 5E. Favorites Collage if user has 3+ favorite photos
        if (favoritePhotos.size >= 3) {
            val favPicked = selectDiversePhotos(favoritePhotos, 4.coerceAtMost(favoritePhotos.size), favoriteItemIds)
            if (favPicked.size >= 2) {
                premadeCollages += PremadeCollage(
                    id = "collage_favorites_mix",
                    title = "Favorites",
                    subtitle = "${favPicked.size} favorite photos",
                    stampLabel = "Favorites · ${today.year}",
                    kind = PremadeCollageKind.FAVORITES_GRID,
                    items = favPicked,
                    layoutName = CollageLayoutMode.BENTO_EDITORIAL.name,
                    aspectRatio = CollageAspectRatio.PORTRAIT_4_5,
                    backdrop = CollageBackdropPreset.OBSIDIAN,
                    look = StoryLook.NATURAL,
                    showCaptionStamp = false,
                    captionFont = CollageCaptionFont.MODERN_SANS,
                    accentColorArgb = NEUTRAL_ACCENT
                )
            }
        }

        // =========================================================================
        // 6. SECONDARY METADATA (Magic edits & archive reels kept for studio/tests)
        // =========================================================================
        val usedEditPhotoIds = HashSet<String>()
        fun addMagicEditCandidate(item: MediaItem, city: String?, slotIdx: Int) {
            if (!usedEditPhotoIds.add(item.id)) return
            val zdt = Instant.ofEpochMilli(item.createdTimeEpochMs).atZone(zone)
            val dateStamp = STAMP_DATE_FMT.format(zdt.toLocalDate()).uppercase(Locale.US)
            val stampText = if (!city.isNullOrBlank()) "${city.uppercase(Locale.US)} · $dateStamp" else dateStamp
            val look = when (slotIdx % 4) {
                0 -> StoryLook.GOLDEN
                1 -> StoryLook.VIVID
                2 -> StoryLook.FILM_35MM
                else -> StoryLook.CINEMA
            }
            magicEdits += StoryMagicEdit(
                id = "edit_${item.id}_${look.name}",
                title = city ?: look.label,
                subtitle = "${look.label} · ${SHORT_DATE_FMT.format(zdt.toLocalDate())}",
                badge = look.label.uppercase(Locale.US),
                item = item,
                look = look,
                frame = MagicEditFrame.NONE,
                intensity = 0.85f,
                showDateStamp = true,
                stampText = stampText,
                accentColorArgb = NEUTRAL_ACCENT
            )
        }

        var editSlot = 0
        for (visit in sortedTrips.take(3)) {
            val pick = pickHeroCover(visit.items.filterNot { it.isVideo }, favoriteItemIds)
            if (!pick.isVideo) addMagicEditCandidate(pick, visit.location.displayName, editSlot++)
        }
        for (fav in favoritePhotos.take(3)) {
            if (magicEdits.size >= 6) break
            addMagicEditCandidate(fav, cityByItemId[fav.id], editSlot++)
        }
        for ((_, dayItems) in byDate.entries) {
            if (magicEdits.size >= 6) break
            addMagicEditCandidate(pickHeroCover(dayItems, favoriteItemIds), resolveCityForItems(dayItems), editSlot++)
        }

        val videos = allMedia.filter { it.isVideo }
        if (videos.size >= 2) {
            val storyId = "story_video_highlights"
            stories += GalleryStory(
                id = storyId,
                title = "Videos",
                subtitle = "${videos.size} clips",
                dateRangeLabel = videos.first().monthYearLabel,
                daySpanLabel = "${videos.size} videos",
                category = StoryCategory.OTHER,
                coverItem = videos.first(),
                items = videos.take(30),
                isNew = false,
                isFavorited = storyId in favoriteStoryIds,
                kind = StoryKind.VIDEO_REEL,
                defaultLook = StoryLook.NATURAL,
                badgeLabel = "Videos",
                accentColorArgb = NEUTRAL_ACCENT,
                previewItems = videos.take(3)
            )
        }

        return StoriesFeedData(
            stories = stories,
            premadeCollages = premadeCollages,
            magicEdits = magicEdits,
            dayBuckets = dayBuckets
        )
    }

    /**
     * Picks up to [maxCount] visually & temporally diverse photos from [items] so collages and
     * multi-photo covers show varied moments rather than identical burst shots or retakes.
     * When [semanticEmbeddings] are available, skips visually near-identical retakes even when
     * captured minutes apart.
     */
    fun selectDiversePhotos(
        items: List<MediaItem>,
        maxCount: Int,
        favoriteIds: Set<String> = emptySet(),
        semanticEmbeddings: Map<String, ByteArray> = emptyMap()
    ): List<MediaItem> {
        if (items.size <= maxCount) return items
        if (maxCount <= 0) return emptyList()

        val chrono = items.sortedBy { it.createdTimeEpochMs }

        val momentClusters = mutableListOf<MutableList<MediaItem>>()
        for (item in chrono) {
            val current = momentClusters.lastOrNull()
            if (current != null && abs(item.createdTimeEpochMs - current.last().createdTimeEpochMs) < 8_000L) {
                current.add(item)
            } else {
                momentClusters.add(mutableListOf(item))
            }
        }

        val representatives = momentClusters.map { cluster ->
            cluster.firstOrNull { it.id in favoriteIds } ?: cluster[cluster.size / 2]
        }

        val chosen = ArrayList<MediaItem>(maxCount)
        val chosenIds = HashSet<String>(maxCount * 2)
        val chosenEmbeddings = ArrayList<ByteArray>(maxCount)

        fun isVisuallyNearDuplicate(itemId: String): Boolean {
            if (semanticEmbeddings.isEmpty() || chosenEmbeddings.isEmpty()) return false
            val emb = semanticEmbeddings[itemId] ?: return false
            if (!SemanticEmbeddingCodec.isValidEmbeddingDim(emb.size)) return false
            val dupThreshold = if (SemanticEmbeddingCodec.isSigLip2Dim(emb.size)) 0.91f else 0.88f
            for (existing in chosenEmbeddings) {
                if (existing.size != emb.size) continue
                if (SemanticEmbeddingCodec.cosineSimilarityInt8(existing, emb) >= dupThreshold) {
                    return true
                }
            }
            return false
        }

        fun tryAdd(item: MediaItem, allowNearDuplicate: Boolean): Boolean {
            if (item.id in chosenIds) return false
            if (!allowNearDuplicate && isVisuallyNearDuplicate(item.id)) return false
            chosenIds.add(item.id)
            chosen += item
            semanticEmbeddings[item.id]
                ?.takeIf { SemanticEmbeddingCodec.isValidEmbeddingDim(it.size) }
                ?.let { chosenEmbeddings += it }
            return true
        }

        // Pass 1: Prioritize up to 2 favorite photos (visually distinct)
        for (rep in representatives) {
            if (chosen.size >= minOf(2, maxCount)) break
            if (rep.id in favoriteIds) {
                tryAdd(rep, allowNearDuplicate = false)
            }
        }

        // Pass 2: Spread evenly across the timeline while skipping visual near-duplicates
        val remainingReps = representatives.filter { it.id !in chosenIds }
        val neededFromReps = (maxCount - chosen.size).coerceAtLeast(0)
        if (neededFromReps > 0 && remainingReps.isNotEmpty()) {
            if (remainingReps.size <= neededFromReps) {
                remainingReps.forEach { rep -> tryAdd(rep, allowNearDuplicate = false) }
            } else {
                val step = remainingReps.size.toFloat() / neededFromReps.toFloat()
                for (slot in 0 until neededFromReps) {
                    val targetIdx = (slot * step + step * 0.5f).toInt().coerceIn(0, remainingReps.lastIndex)
                    // Prefer the anchor slot, or its nearest visually distinct neighbor within the window
                    val maxRadius = (step.toInt() + 1).coerceAtMost(remainingReps.size)
                    var added = false
                    for (r in 0..maxRadius) {
                        val right = targetIdx + r
                        if (right in remainingReps.indices && tryAdd(remainingReps[right], allowNearDuplicate = false)) {
                            added = true
                            break
                        }
                        val left = targetIdx - r
                        if (r > 0 && left in remainingReps.indices && tryAdd(remainingReps[left], allowNearDuplicate = false)) {
                            added = true
                            break
                        }
                    }
                    if (!added) {
                        tryAdd(remainingReps[targetIdx], allowNearDuplicate = false)
                    }
                }
            }
        }

        // Pass 3: Pick any remaining visually distinct photos from the full pool
        if (chosen.size < maxCount) {
            for (item in chrono) {
                if (chosen.size >= maxCount) break
                tryAdd(item, allowNearDuplicate = false)
            }
        }

        // Pass 4: Only backfill near-duplicates if fewer than maxCount distinct shots exist
        if (chosen.size < maxCount) {
            for (item in chrono) {
                if (chosen.size >= maxCount) break
                tryAdd(item, allowNearDuplicate = true)
            }
        }
        return chosen.sortedByDescending { it.createdTimeEpochMs }
    }

    /**
     * Discovers up to 2 cross-day **Visual Echoes** stories using on-device semantic embeddings:
     * groups visually similar moments captured across distinct days (>= 2 days apart) — e.g.
     * recurring sunset views, favorite cafés, pet poses, or scenic walks through time.
     */
    private fun buildVisualEchoStories(
        curatedPhotos: List<MediaItem>,
        semanticEmbeddings: Map<String, ByteArray>,
        favoriteStoryIds: Set<String>,
        favoriteItemIds: Set<String>,
        themeItemSets: Map<String, Set<String>>,
        resolveCity: (List<MediaItem>) -> String?,
        zone: ZoneId
    ): List<GalleryStory> {
        val pool = sampleIndexedPhotos(curatedPhotos, semanticEmbeddings, maxPool = 420)
        if (pool.size < 4) return emptyList()

        val dim = pool.first().embedding.size
        val isSigLip2 = SemanticEmbeddingCodec.isSigLip2Dim(dim)
        val minEchoSim = if (isSigLip2) 0.80f else 0.76f
        val maxExactDupSim = if (isSigLip2) 0.965f else 0.955f
        val dates = Array(pool.size) { idx ->
            Instant.ofEpochMilli(pool[idx].item.createdTimeEpochMs).atZone(zone).toLocalDate()
        }

        data class EchoCandidate(
            val items: List<MediaItem>,
            val daySpan: Long,
            val score: Float
        )

        val candidates = ArrayList<EchoCandidate>(24)
        for (i in pool.indices) {
            val anchor = pool[i]
            val anchorDate = dates[i]
            // Keep at most the strongest match per distinct day (>= 2 days away from anchor & each other)
            val bestPerDay = LinkedHashMap<LocalDate, Pair<MediaItem, Float>>()
            for (j in pool.indices) {
                if (i == j) continue
                val dayDelta = abs(ChronoUnit.DAYS.between(anchorDate, dates[j]))
                if (dayDelta < 2L) continue
                val sim = SemanticEmbeddingCodec.cosineSimilarityInt8(anchor.embedding, pool[j].embedding)
                if (sim < minEchoSim || sim > maxExactDupSim) continue
                val existing = bestPerDay[dates[j]]
                if (existing == null || sim > existing.second) {
                    bestPerDay[dates[j]] = pool[j].item to sim
                }
            }
            if (bestPerDay.size < 2) continue

            // Filter chosen days so no two chosen echo frames fall on adjacent days (< 2 days apart)
            val pickedPeers = mutableListOf<Pair<LocalDate, Pair<MediaItem, Float>>>()
            for ((date, entry) in bestPerDay.entries.sortedByDescending { it.value.second }) {
                if (pickedPeers.size >= 11) break
                val tooClose = pickedPeers.any { abs(ChronoUnit.DAYS.between(it.first, date)) < 2L }
                if (!tooClose) pickedPeers += date to entry
            }
            if (pickedPeers.size < 2) continue

            val clusterItems = (listOf(anchor.item) + pickedPeers.map { it.second.first })
                .sortedByDescending { it.createdTimeEpochMs }
            val newest = Instant.ofEpochMilli(clusterItems.first().createdTimeEpochMs).atZone(zone).toLocalDate()
            val oldest = Instant.ofEpochMilli(clusterItems.last().createdTimeEpochMs).atZone(zone).toLocalDate()
            val daySpan = abs(ChronoUnit.DAYS.between(oldest, newest))
            val avgSim = pickedPeers.sumOf { it.second.second.toDouble() }.toFloat() / pickedPeers.size
            val rankScore = avgSim * (1f + 0.14f * min(clusterItems.size, 8))
            candidates += EchoCandidate(clusterItems, daySpan, rankScore)
        }

        if (candidates.isEmpty()) return emptyList()
        val results = mutableListOf<GalleryStory>()
        val usedPhotoIds = HashSet<String>()
        val usedTitles = HashSet<String>()

        for (cand in candidates.sortedByDescending { it.score }) {
            if (results.size >= 2) break
            val overlap = cand.items.count { it.id in usedPhotoIds }
            if (overlap.toFloat() / cand.items.size > 0.25f) continue

            val itemIds = cand.items.mapTo(HashSet(cand.items.size)) { it.id }
            val matchedTheme = themeItemSets.entries
                .map { (title, ids) -> title to itemIds.count { it in ids } }
                .filter { it.second >= (cand.items.size + 1) / 2 }
                .maxByOrNull { it.second }
                ?.first
            val matchedCity = resolveCity(cand.items)

            val rawTitle = when {
                cand.daySpan >= 21L && matchedTheme != null -> "$matchedTheme · Through Time"
                cand.daySpan >= 21L && matchedCity != null -> "$matchedCity · Through Time"
                cand.daySpan >= 21L -> "Through Time"
                matchedTheme != null -> "Similar · $matchedTheme"
                matchedCity != null -> "$matchedCity · Similar Views"
                else -> "Similar Moments"
            }
            val title = if (usedTitles.add(rawTitle)) {
                rawTitle
            } else if (usedTitles.add("Similar Moments")) {
                "Similar Moments"
            } else {
                "Visual Echoes"
            }

            val newest = Instant.ofEpochMilli(cand.items.first().createdTimeEpochMs).atZone(zone).toLocalDate()
            val oldest = Instant.ofEpochMilli(cand.items.last().createdTimeEpochMs).atZone(zone).toLocalDate()
            val dateRange = if (oldest.year != newest.year) {
                "${oldest.year} – ${newest.year}"
            } else {
                "${SHORT_DATE_FMT.format(oldest)} – ${SHORT_DATE_FMT.format(newest)}"
            }

            val storyId = "ai_echo_${cand.items.first().id}"
            val cover = pickHeroCover(cand.items, favoriteItemIds)
            results += GalleryStory(
                id = storyId,
                title = title,
                subtitle = "${cand.items.size} similar moments · $dateRange",
                dateRangeLabel = dateRange,
                daySpanLabel = "${cand.items.size} similar moments",
                category = StoryCategory.AI_HIGHLIGHT,
                coverItem = cover,
                items = cand.items,
                isNew = false,
                isFavorited = storyId in favoriteStoryIds,
                kind = StoryKind.VISUAL_ECHOES,
                defaultLook = StoryLook.NATURAL,
                locationLabel = matchedCity,
                badgeLabel = "Similar",
                accentColorArgb = NEUTRAL_ACCENT,
                previewItems = cand.items.take(4)
            )
            usedPhotoIds.addAll(itemIds)
        }
        return results
    }

    /**
     * Curates up to 2 visually harmonious 4-photo collages where photos share an editorial
     * visual vibe (lighting, palette, or subject) without being near-duplicate retakes.
     */
    private fun buildVisualVibeCollages(
        curatedPhotos: List<MediaItem>,
        semanticEmbeddings: Map<String, ByteArray>,
        themeItemSets: Map<String, Set<String>>,
        resolveCity: (List<MediaItem>) -> String?,
        nextLayout: () -> CollageLayoutMode
    ): List<PremadeCollage> {
        val pool = sampleIndexedPhotos(curatedPhotos, semanticEmbeddings, maxPool = 360)
        if (pool.size < 4) return emptyList()

        val dim = pool.first().embedding.size
        val isSigLip2 = SemanticEmbeddingCodec.isSigLip2Dim(dim)
        val minVibeSim = if (isSigLip2) 0.72f else 0.66f
        val maxVibeSim = if (isSigLip2) 0.90f else 0.87f
        val peerFloor = minVibeSim - 0.06f

        data class VibeSet(val items: List<MediaItem>, val cohesion: Float)
        val candidates = ArrayList<VibeSet>(16)

        for (i in pool.indices) {
            val anchor = pool[i]
            val matches = ArrayList<Pair<IndexedPhoto, Float>>()
            for (j in pool.indices) {
                if (i == j) continue
                val sim = SemanticEmbeddingCodec.cosineSimilarityInt8(anchor.embedding, pool[j].embedding)
                if (sim in minVibeSim..maxVibeSim) {
                    matches.add(pool[j] to sim)
                }
            }
            if (matches.size < 3) continue
            matches.sortByDescending { it.second }

            val picked = ArrayList<IndexedPhoto>(4)
            picked += anchor
            var simSum = 0f
            for ((cand, anchorSim) in matches) {
                if (picked.size >= 4) break
                var ok = true
                for (existing in picked) {
                    if (existing.item.id == anchor.item.id) continue
                    val pairSim = SemanticEmbeddingCodec.cosineSimilarityInt8(existing.embedding, cand.embedding)
                    if (pairSim > maxVibeSim || pairSim < peerFloor) {
                        ok = false
                        break
                    }
                }
                if (ok) {
                    picked += cand
                    simSum += anchorSim
                }
            }
            if (picked.size == 4) {
                candidates += VibeSet(
                    items = picked.map { it.item }.sortedByDescending { it.createdTimeEpochMs },
                    cohesion = simSum / 3f
                )
            }
        }

        if (candidates.isEmpty()) return emptyList()
        val collages = mutableListOf<PremadeCollage>()
        val usedIds = HashSet<String>()
        val usedTitles = HashSet<String>()

        for (set in candidates.sortedByDescending { it.cohesion }) {
            if (collages.size >= 2) break
            if (set.items.any { it.id in usedIds }) continue
            val ids = set.items.mapTo(HashSet(4)) { it.id }
            val matchedTheme = themeItemSets.entries
                .map { (title, tIds) -> title to ids.count { it in tIds } }
                .filter { it.second >= 2 }
                .maxByOrNull { it.second }
                ?.first
            val matchedCity = resolveCity(set.items)
            val baseTitle = matchedTheme ?: matchedCity?.let { "$it Vibes" } ?: "Visual Match"
            val title = if (usedTitles.add(baseTitle)) baseTitle else "Visual Match"

            collages += PremadeCollage(
                id = "collage_vibe_${set.items.first().id}",
                title = title,
                subtitle = "Similar vibe · ${set.items.size} photos",
                stampLabel = title,
                kind = PremadeCollageKind.VISUAL_VIBE,
                items = set.items,
                layoutName = nextLayout().name,
                aspectRatio = CollageAspectRatio.PORTRAIT_4_5,
                backdrop = CollageBackdropPreset.OBSIDIAN,
                look = StoryLook.NATURAL,
                showCaptionStamp = false,
                captionFont = CollageCaptionFont.MODERN_SANS,
                accentColorArgb = NEUTRAL_ACCENT
            )
            usedIds.addAll(ids)
        }
        return collages
    }

    private data class IndexedPhoto(val item: MediaItem, val embedding: ByteArray)

    private fun sampleIndexedPhotos(
        curatedPhotos: List<MediaItem>,
        semanticEmbeddings: Map<String, ByteArray>,
        maxPool: Int
    ): List<IndexedPhoto> {
        if (semanticEmbeddings.isEmpty() || curatedPhotos.size < 4) return emptyList()
        val byDimCount512 = curatedPhotos.count { semanticEmbeddings[it.id]?.size == SemanticEmbeddingCodec.EMBEDDING_DIM }
        val byDimCount768 = curatedPhotos.count { semanticEmbeddings[it.id]?.size == SemanticEmbeddingCodec.SIGLIP2_EMBEDDING_DIM }
        val targetDim = when {
            byDimCount768 >= byDimCount512 && byDimCount768 >= 4 -> SemanticEmbeddingCodec.SIGLIP2_EMBEDDING_DIM
            byDimCount512 >= 4 -> SemanticEmbeddingCodec.EMBEDDING_DIM
            else -> return emptyList()
        }
        val indexed = ArrayList<IndexedPhoto>(min(curatedPhotos.size, maxPool))
        for (item in curatedPhotos) {
            val emb = semanticEmbeddings[item.id] ?: continue
            if (emb.size == targetDim) indexed += IndexedPhoto(item, emb)
        }
        if (indexed.size <= maxPool) return indexed
        val sampled = ArrayList<IndexedPhoto>(maxPool)
        val step = indexed.size.toFloat() / maxPool.toFloat()
        for (k in 0 until maxPool) {
            sampled += indexed[(k * step).toInt().coerceIn(0, indexed.lastIndex)]
        }
        return sampled
    }

    internal fun isDisplayableStoryPhoto(item: MediaItem): Boolean {
        if (item.isVideo || item.isRaw || item.createdTimeEpochMs <= 0L) return false
        val nameExt = item.name.substringAfterLast('.', "").lowercase(Locale.US)
        if (nameExt in UNSUPPORTED_STORY_EXTS) return false
        val pathExt = item.storagePath?.substringAfterLast('.', "")?.lowercase(Locale.US).orEmpty()
        if (pathExt in UNSUPPORTED_STORY_EXTS) return false
        val mime = item.mimeType.lowercase(Locale.US)
        if (mime.contains("raw") ||
            mime.contains("dng") ||
            mime.contains("raf") ||
            mime.contains("fuji") ||
            mime.contains("tiff") ||
            mime.contains("fif") ||
            mime.contains("photoshop") ||
            mime.contains("svg") ||
            mime == "application/octet-stream"
        ) {
            return false
        }
        if (item.isLocal) {
            if (item.localContentUri.isNullOrBlank()) return false
            val hasKnownDims = (item.width ?: 0) > 0 && (item.height ?: 0) > 0
            if (item.sizeBytes <= 0L && !hasKnownDims) return false
        } else {
            // Google Drive items without a generated thumbnailLink that exceed the direct-media
            // thumbnail download ceiling (~24 MB) cannot load into Story cards and would render black.
            if (item.thumbnailLink.isNullOrBlank() && item.sizeBytes > 24_000_000L) return false
        }
        return true
    }

    private fun isLowSignalForStory(item: MediaItem): Boolean {
        val path = "${item.relativePath.orEmpty()} ${item.storagePath.orEmpty()} ${item.name}".lowercase(Locale.US)
        return LOW_SIGNAL_STORY_HINTS.any { path.contains(it) }
    }

    /** Picks the strongest cover photo (prefers favorited, non-screenshot, camera shots). */
    internal fun pickHeroCover(items: List<MediaItem>, favoriteIds: Set<String>): MediaItem {
        val nonVideo = items.filterNot { it.isVideo }
        val pool = nonVideo.ifEmpty { items }
        return pool.firstOrNull { it.id in favoriteIds && !isLowSignalPath(it) }
            ?: pool.firstOrNull { !isLowSignalPath(it) }
            ?: pool.first()
    }

    internal fun isLikelyScreenshot(item: MediaItem): Boolean {
        val path = "${item.relativePath.orEmpty()} ${item.storagePath.orEmpty()} ${item.name}".lowercase(Locale.US)
        return SCREENSHOT_HINTS.any { path.contains(it) }
    }

    private fun isLowSignalPath(item: MediaItem): Boolean {
        val path = "${item.relativePath.orEmpty()} ${item.storagePath.orEmpty()} ${item.name}".lowercase(Locale.US)
        return LOW_SIGNAL_HINTS.any { path.contains(it) }
    }

    private data class TripVisit(
        val location: LocationPhotoGroup,
        val items: List<MediaItem>,
        val newestDate: LocalDate,
        val oldestDate: LocalDate
    )

    private data class ResolvedPersonPool(
        val person: StoryPersonInput,
        val items: List<MediaItem>
    )
}
