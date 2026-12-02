package com.luminagallery.drive.data.repository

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
import com.luminagallery.drive.domain.model.StoryCategory
import com.luminagallery.drive.domain.model.StoryDayBucket
import com.luminagallery.drive.domain.model.StoryKind
import com.luminagallery.drive.domain.model.StoryLook
import com.luminagallery.drive.domain.model.StoryMagicEdit
import java.time.DayOfWeek
import java.time.Instant
import java.time.LocalDate
import java.time.Month
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.temporal.ChronoUnit
import java.util.Locale
import kotlin.math.abs

/**
 * Pure-Kotlin Stories & Creative Curation Engine:
 * Transforms raw photos, dates, favorites, and GPS locations into:
 *  - Living Editorial Hero Stories (On This Day, Trips, Weekend Escapes, Day Spotlights, Favorites)
 *  - Visit-clustered Trip Stories (splitting repeat visits >3 days apart)
 *  - Ready-made Day & Trip Collages with diverse, non-burst photo picks & matched design templates
 *  - Curated Magic Edits pairing standout shots with tailored color grades & editorial frames
 *  - Seasonal, Monthly, Camera/RAW & Video chapters
 */
object StoryCurator {

    private val MONTH_DAY_FMT: DateTimeFormatter = DateTimeFormatter.ofPattern("MMMM d", Locale.getDefault())
    private val SHORT_DATE_FMT: DateTimeFormatter = DateTimeFormatter.ofPattern("MMM d", Locale.getDefault())
    private val WEEKDAY_SHORT_FMT: DateTimeFormatter = DateTimeFormatter.ofPattern("EEE, MMM d", Locale.getDefault())
    private val STAMP_DATE_FMT: DateTimeFormatter = DateTimeFormatter.ofPattern("MMM d, yyyy", Locale.US)

    private val SCREENSHOT_HINTS = listOf("screenshot", "screen_shot", "screencap", "screenrecord")
    private val LOW_SIGNAL_HINTS = listOf("screenshot", "download", "sticker", "meme", "cache", "temp")

    fun curateFeed(
        allMedia: List<MediaItem>,
        locations: List<LocationPhotoGroup>,
        favoriteStoryIds: Set<String>,
        favoriteItemIds: Set<String> = emptySet(),
        dayLocations: Map<String, String> = emptyMap(),
        today: LocalDate = LocalDate.now(),
        zone: ZoneId = ZoneId.systemDefault()
    ): StoriesFeedData {
        if (allMedia.isEmpty()) return StoriesFeedData()

        val allPhotos = allMedia.filter { !it.isVideo && it.createdTimeEpochMs > 0L }
        val nonScreenshotPhotos = allPhotos.filterNot { isLikelyScreenshot(it) }
        val curatedPhotos = nonScreenshotPhotos.ifEmpty { allPhotos }

        // Map each itemId -> resolved city name from location groups for smart titling
        val cityByItemId = HashMap<String, String>(locations.sumOf { it.items.size }.coerceAtLeast(16))
        val countryByItemId = HashMap<String, String>()
        for (loc in locations) {
            val cleanCity = loc.displayName.trim()
            if (cleanCity.isNotBlank() && !cleanCity.contains("°")) {
                for (item in loc.items) {
                    cityByItemId[item.id] = cleanCity
                    if (loc.country.isNotBlank()) countryByItemId[item.id] = loc.country.trim()
                }
            }
        }

        val stories = mutableListOf<GalleryStory>()
        val premadeCollages = mutableListOf<PremadeCollage>()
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
        // 1. FEATURED HERO STORIES
        // =========================================================================

        // 1A. "On This Day" Flashbacks (±3 days in prior years)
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
                    if (yearsAgo == 1) "One year ago today" else "$yearsAgo years ago"
                }
                stories += GalleryStory(
                    id = storyId,
                    title = title,
                    subtitle = "${MONTH_DAY_FMT.format(anchorDate)}, $year",
                    dateRangeLabel = "${MONTH_DAY_FMT.format(anchorDate)}, $year",
                    daySpanLabel = "${items.size} memories",
                    category = StoryCategory.FEATURED,
                    coverItem = cover,
                    items = items,
                    isNew = true,
                    isFavorited = storyId in favoriteStoryIds,
                    kind = StoryKind.ON_THIS_DAY,
                    defaultLook = StoryLook.GOLDEN,
                    locationLabel = city,
                    badgeLabel = "ON THIS DAY",
                    accentColorArgb = 0xFFFFA94DL,
                    previewItems = selectDiversePhotos(items, 4, favoriteItemIds)
                )
            }
        }

        // 1B. Multi-day / Weekend / Active Day Hero Clusters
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

        clusters.take(4).forEachIndexed { idx, cluster ->
            val clusterItems = cluster.flatMap { it.second }.sortedByDescending { it.createdTimeEpochMs }.take(45)
            val newestDate = cluster.first().first
            val oldestDate = cluster.last().first
            val daySpan = (ChronoUnit.DAYS.between(oldestDate, newestDate) + 1).toInt().coerceAtLeast(1)
            val city = resolveCityForItems(clusterItems)
            val isWeekend = cluster.any { (d, _) -> d.dayOfWeek == DayOfWeek.SATURDAY || d.dayOfWeek == DayOfWeek.SUNDAY }
            val cover = pickHeroCover(clusterItems, favoriteItemIds)
            val storyId = "journal_$newestDate"
            val dominantHour = dominantPhotoHour(clusterItems, zone)

            val (title, badge, kind, look, accent) = when {
                city != null && daySpan >= 2 -> StoryMeta(
                    title = if (isWeekend && daySpan <= 3) "$city Weekend" else "Days in $city",
                    badge = "TRIP STORY",
                    kind = StoryKind.TRIP_RECAP,
                    look = StoryLook.VIVID,
                    accent = 0xFF38BDF8L
                )
                city != null -> StoryMeta(
                    title = "A Day in $city",
                    badge = "DAY RECAP",
                    kind = StoryKind.DAY_SPOTLIGHT,
                    look = if (dominantHour in 16..20) StoryLook.GOLDEN else StoryLook.NATURAL,
                    accent = 0xFF5CE1E6L
                )
                isWeekend && daySpan in 2..3 -> StoryMeta(
                    title = "Weekend Highlights",
                    badge = "WEEKEND",
                    kind = StoryKind.WEEKEND_ESCAPE,
                    look = StoryLook.GOLDEN,
                    accent = 0xFFFF8F6BL
                )
                dominantHour in 17..20 -> StoryMeta(
                    title = "Golden ${dayOfWeekName(newestDate)}",
                    badge = "GOLDEN HOUR",
                    kind = StoryKind.DAY_SPOTLIGHT,
                    look = StoryLook.GOLDEN,
                    accent = 0xFFFFA94DL
                )
                dominantHour >= 21 || dominantHour <= 4 -> StoryMeta(
                    title = "After Dark · ${SHORT_DATE_FMT.format(newestDate)}",
                    badge = "NIGHT OUT",
                    kind = StoryKind.DAY_SPOTLIGHT,
                    look = StoryLook.CINEMA,
                    accent = 0xFF818CF8L
                )
                else -> StoryMeta(
                    title = "${seasonName(newestDate.month)} Moments · ${SHORT_DATE_FMT.format(newestDate)}",
                    badge = "HIGHLIGHT",
                    kind = StoryKind.DAY_SPOTLIGHT,
                    look = StoryLook.NATURAL,
                    accent = 0xFF4E8BFFL
                )
            }

            val dateRange = if (daySpan > 1) {
                "${SHORT_DATE_FMT.format(oldestDate)} – ${SHORT_DATE_FMT.format(newestDate)}, ${newestDate.year}"
            } else {
                "${MONTH_DAY_FMT.format(newestDate)}, ${newestDate.year}"
            }

            stories += GalleryStory(
                id = storyId,
                title = title,
                subtitle = if (city != null) "$dateRange · ${clusterItems.size} photos" else dateRange,
                dateRangeLabel = dateRange,
                daySpanLabel = if (daySpan > 1) "$daySpan days" else "${clusterItems.size} moments",
                category = StoryCategory.FEATURED,
                coverItem = cover,
                items = clusterItems,
                isNew = idx == 0,
                isFavorited = storyId in favoriteStoryIds,
                kind = kind,
                defaultLook = look,
                locationLabel = city,
                badgeLabel = badge,
                accentColorArgb = accent,
                previewItems = selectDiversePhotos(clusterItems, 4, favoriteItemIds)
            )
        }

        // 1C. Favorites Showcase Featured Story (if user has 3+ favorite photos)
        val favoritePhotos = curatedPhotos.filter { it.id in favoriteItemIds }
        if (favoritePhotos.size >= 3) {
            val favItems = favoritePhotos.take(40)
            val favId = "featured_favorites_best"
            stories += GalleryStory(
                id = favId,
                title = "Your Best Shots",
                subtitle = "${favoritePhotos.size} handpicked favorites",
                dateRangeLabel = favItems.first().monthYearLabel,
                daySpanLabel = "${favItems.size} favorites",
                category = StoryCategory.FEATURED,
                coverItem = favItems.first(),
                items = favItems,
                isNew = false,
                isFavorited = favId in favoriteStoryIds,
                kind = StoryKind.FAVORITES,
                defaultLook = StoryLook.VIVID,
                badgeLabel = "FAVORITES",
                accentColorArgb = 0xFFFF5C77L,
                previewItems = selectDiversePhotos(favItems, 4, favoriteItemIds)
            )
        }

        // =========================================================================
        // 2. VISIT-CLUSTERED TRIPS (splitting repeat visits > 3 days apart!)
        // =========================================================================
        val tripVisits = mutableListOf<TripVisit>()
        for (loc in locations) {
            if (loc.items.size < 2) continue
            val sortedLocItems = loc.items
                .filter { it.createdTimeEpochMs > 0L }
                .sortedByDescending { it.createdTimeEpochMs }
            if (sortedLocItems.isEmpty()) continue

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
        sortedTrips.forEachIndexed { idx, visit ->
            val daySpan = (ChronoUnit.DAYS.between(visit.oldestDate, visit.newestDate) + 1).toInt().coerceAtLeast(1)
            val dateRange = if (daySpan > 1) {
                "${SHORT_DATE_FMT.format(visit.oldestDate)} – ${SHORT_DATE_FMT.format(visit.newestDate)}, ${visit.newestDate.year}"
            } else {
                "${SHORT_DATE_FMT.format(visit.newestDate)}, ${visit.newestDate.year}"
            }
            val storyId = "trip_${visit.location.locationKey}_${visit.newestDate}"
            val cover = pickHeroCover(visit.items, favoriteItemIds)
            val tripAccent = TRIP_ACCENTS[idx % TRIP_ACCENTS.size]
            stories += GalleryStory(
                id = storyId,
                title = visit.location.displayName,
                subtitle = visit.location.country.ifBlank { visit.location.subtitle },
                dateRangeLabel = dateRange,
                daySpanLabel = if (daySpan > 1) "$daySpan days · ${visit.items.size}" else "${visit.items.size} shots",
                category = StoryCategory.TRIP,
                coverItem = cover,
                items = visit.items,
                isNew = idx < 2,
                isFavorited = storyId in favoriteStoryIds,
                kind = StoryKind.TRIP_RECAP,
                defaultLook = if (idx % 2 == 0) StoryLook.VIVID else StoryLook.GOLDEN,
                locationLabel = visit.location.displayName,
                badgeLabel = visit.location.country.uppercase(Locale.US).takeIf { it.isNotBlank() },
                accentColorArgb = tripAccent,
                previewItems = selectDiversePhotos(visit.items, 4, favoriteItemIds)
            )
        }

        // =========================================================================
        // 3. PREMADE COLLAGES (Days, Trips, Favorites & Monthly Mosaics!)
        // =========================================================================
        val collageTemplates = listOf(
            CollageRecipe(
                layout = CollageLayoutMode.BENTO_EDITORIAL,
                aspect = CollageAspectRatio.PORTRAIT_4_5,
                backdrop = CollageBackdropPreset.OBSIDIAN,
                look = StoryLook.NATURAL,
                font = CollageCaptionFont.EDITORIAL_SERIF,
                targetPhotos = 4,
                accent = 0xFF4E8BFFL
            ),
            CollageRecipe(
                layout = CollageLayoutMode.POLAROID_STACK,
                aspect = CollageAspectRatio.SQUARE,
                backdrop = CollageBackdropPreset.WARM_PAPER,
                look = StoryLook.FILM_35MM,
                font = CollageCaptionFont.EDITORIAL_SERIF,
                targetPhotos = 3,
                accent = 0xFFE8A87CL
            ),
            CollageRecipe(
                layout = CollageLayoutMode.FILM_STRIP,
                aspect = CollageAspectRatio.CLASSIC_3_4,
                backdrop = CollageBackdropPreset.CHARCOAL,
                look = StoryLook.GOLDEN,
                font = CollageCaptionFont.FILM_MONO,
                targetPhotos = 3,
                accent = 0xFFFFA94DL
            ),
            CollageRecipe(
                layout = CollageLayoutMode.POSTCARD_HERO,
                aspect = CollageAspectRatio.PORTRAIT_4_5,
                backdrop = CollageBackdropPreset.CRISP_WHITE,
                look = StoryLook.VIVID,
                font = CollageCaptionFont.EDITORIAL_SERIF,
                targetPhotos = 4,
                accent = 0xFF38BDF8L
            ),
            CollageRecipe(
                layout = CollageLayoutMode.SPOTLIGHT_SPLIT,
                aspect = CollageAspectRatio.PORTRAIT_4_5,
                backdrop = CollageBackdropPreset.AURORA,
                look = StoryLook.CINEMA,
                font = CollageCaptionFont.MODERN_SANS,
                targetPhotos = 5,
                accent = 0xFFA78BFAL
            ),
            CollageRecipe(
                layout = CollageLayoutMode.HERO_TOP,
                aspect = CollageAspectRatio.CLASSIC_3_4,
                backdrop = CollageBackdropPreset.SUNSET,
                look = StoryLook.GOLDEN,
                font = CollageCaptionFont.EDITORIAL_SERIF,
                targetPhotos = 4,
                accent = 0xFFFF7A6BL
            )
        )

        var recipeIdx = 0

        // 3A. Premade Trip Postcard Collages (top 4 trips)
        sortedTrips.take(4).forEach { visit ->
            val tripPhotos = visit.items.filterNot { it.isVideo }
            if (tripPhotos.size >= 2) {
                val recipe = collageTemplates[recipeIdx % collageTemplates.size]
                recipeIdx++
                val picked = selectDiversePhotos(tripPhotos, recipe.targetPhotos.coerceAtMost(tripPhotos.size), favoriteItemIds)
                if (picked.size >= 2) {
                    val dateStamp = "${visit.location.displayName.uppercase(Locale.US)} · ${SHORT_DATE_FMT.format(visit.newestDate).uppercase(Locale.US)}"
                    premadeCollages += PremadeCollage(
                        id = "collage_trip_${visit.location.locationKey}_${visit.newestDate}",
                        title = "${visit.location.displayName} Postcard",
                        subtitle = "${picked.size} frames · ${SHORT_DATE_FMT.format(visit.newestDate)}",
                        stampLabel = dateStamp,
                        kind = PremadeCollageKind.TRIP_POSTCARD,
                        items = picked,
                        layoutName = recipe.layout.name,
                        aspectRatio = recipe.aspect,
                        backdrop = recipe.backdrop,
                        look = recipe.look,
                        showCaptionStamp = true,
                        captionFont = recipe.font,
                        accentColorArgb = recipe.accent
                    )
                }
            }
        }

        // 3B. Premade Day Collages (top 6 recent photo days with ≥2 photos)
        val dayBuckets = mutableListOf<StoryDayBucket>()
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
                if (premadeCollages.count { it.kind == PremadeCollageKind.DAY_RECAP } < 6) {
                    val recipe = collageTemplates[recipeIdx % collageTemplates.size]
                    recipeIdx++
                    val picked = selectDiversePhotos(dayItems, recipe.targetPhotos.coerceAtMost(dayItems.size), favoriteItemIds)
                    if (picked.size >= 2) {
                        val stamp = buildString {
                            append(SHORT_DATE_FMT.format(date).uppercase(Locale.US))
                            if (!city.isNullOrBlank()) {
                                append(" · ")
                                append(city.uppercase(Locale.US))
                            }
                        }
                        premadeCollages += PremadeCollage(
                            id = "collage_day_$date",
                            title = city?.let { "$it · ${SHORT_DATE_FMT.format(date)}" } ?: dayLabel,
                            subtitle = "${picked.size} moments from your day",
                            stampLabel = stamp,
                            kind = PremadeCollageKind.DAY_RECAP,
                            items = picked,
                            layoutName = recipe.layout.name,
                            aspectRatio = recipe.aspect,
                            backdrop = recipe.backdrop,
                            look = recipe.look,
                            showCaptionStamp = true,
                            captionFont = recipe.font,
                            accentColorArgb = recipe.accent
                        )
                    }
                }
            }
        }

        // 3C. Favorites Collage if user has 3+ favorite photos
        if (favoritePhotos.size >= 3) {
            val favPicked = selectDiversePhotos(favoritePhotos, 4.coerceAtMost(favoritePhotos.size), favoriteItemIds)
            if (favPicked.size >= 2) {
                premadeCollages += PremadeCollage(
                    id = "collage_favorites_mix",
                    title = "Favorites Board",
                    subtitle = "${favPicked.size} of your top picks",
                    stampLabel = "FAVORITES · ${today.year}",
                    kind = PremadeCollageKind.FAVORITES_GRID,
                    items = favPicked,
                    layoutName = CollageLayoutMode.POLAROID_STACK.name,
                    aspectRatio = CollageAspectRatio.SQUARE,
                    backdrop = CollageBackdropPreset.BLUSH,
                    look = StoryLook.VIVID,
                    showCaptionStamp = true,
                    captionFont = CollageCaptionFont.EDITORIAL_SERIF,
                    accentColorArgb = 0xFFFF5C77L
                )
            }
        }

        // 3D. Monthly Mosaic Collages (top 2 rich months)
        val byMonth = curatedPhotos.groupBy { it.monthYearLabel }
        byMonth.entries.filter { it.value.size >= 4 }.take(2).forEachIndexed { idx, (monthLabel, mItems) ->
            val picked = selectDiversePhotos(mItems, 6.coerceAtMost(mItems.size), favoriteItemIds)
            if (picked.size >= 4) {
                premadeCollages += PremadeCollage(
                    id = "collage_month_$monthLabel",
                    title = "$monthLabel in ${picked.size} Frames",
                    subtitle = "Monthly highlight grid",
                    stampLabel = monthLabel.uppercase(Locale.US),
                    kind = PremadeCollageKind.MONTH_MOSAIC,
                    items = picked,
                    layoutName = if (idx == 0) CollageLayoutMode.BENTO_EDITORIAL.name else CollageLayoutMode.AUTO_GRID.name,
                    aspectRatio = CollageAspectRatio.PORTRAIT_4_5,
                    backdrop = if (idx == 0) CollageBackdropPreset.OBSIDIAN else CollageBackdropPreset.WARM_PAPER,
                    look = if (idx == 0) StoryLook.NATURAL else StoryLook.FILM_35MM,
                    showCaptionStamp = true,
                    captionFont = CollageCaptionFont.EDITORIAL_SERIF,
                    accentColorArgb = 0xFF5CE1E6L
                )
            }
        }

        // =========================================================================
        // 4. MAGIC EDITS (Auto-Styled Edits of Recent Days & Trips!)
        // =========================================================================
        val usedEditPhotoIds = HashSet<String>()

        fun addMagicEditCandidate(
            item: MediaItem,
            city: String?,
            slotIdx: Int
        ) {
            if (!usedEditPhotoIds.add(item.id)) return
            val zdt = Instant.ofEpochMilli(item.createdTimeEpochMs).atZone(zone)
            val hour = zdt.hour
            val dateStamp = STAMP_DATE_FMT.format(zdt.toLocalDate()).uppercase(Locale.US)
            val stampText = if (!city.isNullOrBlank()) "${city.uppercase(Locale.US)} · $dateStamp" else dateStamp

            val (look, frame, badge, titlePrefix) = when {
                slotIdx % 6 == 0 && (hour in 16..20 || hour in 6..8) ->
                    EditRecipe(StoryLook.GOLDEN, MagicEditFrame.FILM_35MM, "GOLDEN HOUR", "Sunlit 35mm")
                slotIdx % 6 == 1 && !city.isNullOrBlank() ->
                    EditRecipe(StoryLook.VIVID, MagicEditFrame.POLAROID, "POSTCARD", "$city Polaroid")
                slotIdx % 6 == 2 && (hour >= 20 || hour <= 5) ->
                    EditRecipe(StoryLook.CINEMA, MagicEditFrame.CINEMA_WIDE, "CINEMA", "Midnight Frame")
                slotIdx % 6 == 3 ->
                    EditRecipe(StoryLook.NOIR, MagicEditFrame.GALLERY_MAT, "GALLERY PRINT", "Noir Print")
                slotIdx % 6 == 4 ->
                    EditRecipe(StoryLook.FILM_35MM, MagicEditFrame.FILM_35MM, "35MM FILM", "Analog Roll")
                slotIdx % 6 == 5 ->
                    EditRecipe(StoryLook.DREAMY, MagicEditFrame.POLAROID, "INSTANT", "Soft Instant")
                else -> when (slotIdx % 4) {
                    0 -> EditRecipe(StoryLook.GOLDEN, MagicEditFrame.POLAROID, "WARM GLOW", "Golden Print")
                    1 -> EditRecipe(StoryLook.CINEMA, MagicEditFrame.CINEMA_WIDE, "CINEMATIC", "Widescreen Cut")
                    2 -> EditRecipe(StoryLook.VIVID, MagicEditFrame.NONE, "VIVID POP", "Vibrant Edit")
                    else -> EditRecipe(StoryLook.MOODY_COOL, MagicEditFrame.GALLERY_MAT, "NORDIC", "Gallery Edit")
                }
            }

            val editTitle = if (!city.isNullOrBlank() && !titlePrefix.contains(city, ignoreCase = true)) {
                "$titlePrefix · $city"
            } else {
                titlePrefix
            }
            magicEdits += StoryMagicEdit(
                id = "edit_${item.id}_${look.name}",
                title = editTitle,
                subtitle = "${look.label} · ${SHORT_DATE_FMT.format(zdt.toLocalDate())}",
                badge = badge,
                item = item,
                look = look,
                frame = frame,
                intensity = 0.88f,
                showDateStamp = true,
                stampText = stampText,
                accentColorArgb = look.accentArgb
            )
        }

        // Seed edits from trips first, then standout day shots & favorites
        var editSlot = 0
        for (visit in sortedTrips.take(4)) {
            val pick = pickHeroCover(visit.items.filterNot { it.isVideo }, favoriteItemIds)
            if (!pick.isVideo) {
                addMagicEditCandidate(pick, visit.location.displayName, editSlot++)
            }
        }
        for (fav in favoritePhotos.take(4)) {
            if (magicEdits.size >= 10) break
            addMagicEditCandidate(fav, cityByItemId[fav.id], editSlot++)
        }
        for ((_, dayItems) in byDate.entries) {
            if (magicEdits.size >= 10) break
            val best = pickHeroCover(dayItems, favoriteItemIds)
            addMagicEditCandidate(best, resolveCityForItems(dayItems), editSlot++)
        }

        // =========================================================================
        // 5. OTHER CHAPTERS (Monthly, Seasonal, Camera/RAW, Video Reel)
        // =========================================================================
        byMonth.entries.take(10).forEachIndexed { idx, (monthLabel, monthItems) ->
            if (monthItems.size >= 3) {
                val storyId = "month_$monthLabel"
                val cover = pickHeroCover(monthItems, favoriteItemIds)
                stories += GalleryStory(
                    id = storyId,
                    title = monthLabel,
                    subtitle = "${monthItems.size} moments",
                    dateRangeLabel = monthLabel,
                    daySpanLabel = "${monthItems.size} photos",
                    category = StoryCategory.OTHER,
                    coverItem = cover,
                    items = monthItems.take(50),
                    isNew = idx == 0,
                    isFavorited = storyId in favoriteStoryIds,
                    kind = StoryKind.MONTHLY_CHAPTER,
                    defaultLook = StoryLook.NATURAL,
                    badgeLabel = "MONTH",
                    accentColorArgb = 0xFF4E8BFFL,
                    previewItems = selectDiversePhotos(monthItems, 3, favoriteItemIds)
                )
            }
        }

        // Seasonal chapters (group by Season + Year if rich enough)
        val bySeason = curatedPhotos.groupBy { item ->
            val d = Instant.ofEpochMilli(item.createdTimeEpochMs).atZone(zone).toLocalDate()
            "${seasonName(d.month)} ${d.year}"
        }
        bySeason.entries.filter { it.value.size >= 8 }.take(4).forEach { (seasonTitle, sItems) ->
            val storyId = "season_${seasonTitle.lowercase(Locale.US).replace(' ', '_')}"
            val seasonAccent = when {
                seasonTitle.startsWith("Spring") -> 0xFF4ADE80L
                seasonTitle.startsWith("Summer") -> 0xFFFBBF24L
                seasonTitle.startsWith("Autumn") -> 0xFFFB923CL
                else -> 0xFF60A5FAL
            }
            stories += GalleryStory(
                id = storyId,
                title = seasonTitle,
                subtitle = "${sItems.size} seasonal moments",
                dateRangeLabel = seasonTitle,
                daySpanLabel = "${sItems.size} photos",
                category = StoryCategory.OTHER,
                coverItem = pickHeroCover(sItems, favoriteItemIds),
                items = selectDiversePhotos(sItems, 40, favoriteItemIds),
                isNew = false,
                isFavorited = storyId in favoriteStoryIds,
                kind = StoryKind.SEASON_CHAPTER,
                defaultLook = if (seasonTitle.startsWith("Autumn")) StoryLook.GOLDEN else StoryLook.VIVID,
                badgeLabel = "SEASON",
                accentColorArgb = seasonAccent,
                previewItems = selectDiversePhotos(sItems, 3, favoriteItemIds)
            )
        }

        // Video Reel Story
        val videos = allMedia.filter { it.isVideo }
        if (videos.size >= 2) {
            val storyId = "story_video_highlights"
            stories += GalleryStory(
                id = storyId,
                title = "Video Reels",
                subtitle = "${videos.size} clips",
                dateRangeLabel = videos.first().monthYearLabel,
                daySpanLabel = "${videos.size} videos",
                category = StoryCategory.OTHER,
                coverItem = videos.first(),
                items = videos.take(30),
                isNew = false,
                isFavorited = storyId in favoriteStoryIds,
                kind = StoryKind.VIDEO_REEL,
                defaultLook = StoryLook.CINEMA,
                badgeLabel = "VIDEO REEL",
                accentColorArgb = 0xFFC084FCL,
                previewItems = videos.take(3)
            )
        }

        // RAW / Camera Craft Showcase
        val rawPhotos = curatedPhotos.filter { it.isRaw }
        if (rawPhotos.size >= 3) {
            val storyId = "story_raw_craft"
            stories += GalleryStory(
                id = storyId,
                title = "RAW Negatives",
                subtitle = "${rawPhotos.size} pro shots",
                dateRangeLabel = rawPhotos.first().monthYearLabel,
                daySpanLabel = "${rawPhotos.size} RAW",
                category = StoryCategory.OTHER,
                coverItem = rawPhotos.first(),
                items = rawPhotos.take(30),
                isNew = false,
                isFavorited = storyId in favoriteStoryIds,
                kind = StoryKind.CAMERA_CRAFT,
                defaultLook = StoryLook.FILM_35MM,
                badgeLabel = "RAW PRO",
                accentColorArgb = 0xFFE8A87CL,
                previewItems = selectDiversePhotos(rawPhotos, 3, favoriteItemIds)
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
     * multi-photo covers show varied moments rather than identical burst shots seconds apart.
     *
     * Collapses tight burst sequences (< 8s apart) into single representative moments (preferring
     * favorited shots) before stratifying evenly across the full timeline.
     */
    fun selectDiversePhotos(
        items: List<MediaItem>,
        maxCount: Int,
        favoriteIds: Set<String> = emptySet()
    ): List<MediaItem> {
        if (items.size <= maxCount) return items
        if (maxCount <= 0) return emptyList()

        val chrono = items.sortedBy { it.createdTimeEpochMs }

        // Group tight bursts (< 8 seconds between consecutive shots) into distinct moments
        val momentClusters = mutableListOf<MutableList<MediaItem>>()
        for (item in chrono) {
            val current = momentClusters.lastOrNull()
            if (current != null && abs(item.createdTimeEpochMs - current.last().createdTimeEpochMs) < 8_000L) {
                current.add(item)
            } else {
                momentClusters.add(mutableListOf(item))
            }
        }

        // Pick the best representative from each moment cluster (favorite first, else middle frame)
        val representatives = momentClusters.map { cluster ->
            cluster.firstOrNull { it.id in favoriteIds } ?: cluster[cluster.size / 2]
        }

        val chosen = ArrayList<MediaItem>(maxCount)
        val chosenIds = HashSet<String>(maxCount * 2)

        // Pass 1: Include up to 2 favorited distinct-moment representatives
        for (rep in representatives) {
            if (chosen.size >= minOf(2, maxCount)) break
            if (rep.id in favoriteIds && chosenIds.add(rep.id)) {
                chosen += rep
            }
        }

        // Pass 2: Evenly stratify across distinct moment representatives
        val remainingReps = representatives.filter { it.id !in chosenIds }
        val neededFromReps = (maxCount - chosen.size).coerceAtLeast(0)
        if (neededFromReps > 0 && remainingReps.isNotEmpty()) {
            if (remainingReps.size <= neededFromReps) {
                remainingReps.forEach { rep ->
                    if (chosenIds.add(rep.id)) chosen += rep
                }
            } else {
                val step = remainingReps.size.toFloat() / neededFromReps.toFloat()
                for (slot in 0 until neededFromReps) {
                    val idx = (slot * step + step * 0.5f).toInt().coerceIn(0, remainingReps.lastIndex)
                    val rep = remainingReps[idx]
                    if (chosenIds.add(rep.id)) {
                        chosen += rep
                    }
                }
            }
        }

        // Pass 3: Backfill any remaining slots from leftover shots (only if fewer moments than maxCount)
        if (chosen.size < maxCount) {
            for (item in chrono) {
                if (chosen.size >= maxCount) break
                if (chosenIds.add(item.id)) {
                    chosen += item
                }
            }
        }
        return chosen.sortedByDescending { it.createdTimeEpochMs }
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

    private fun dominantPhotoHour(items: List<MediaItem>, zone: ZoneId): Int {
        if (items.isEmpty()) return 12
        val hours = items.map { Instant.ofEpochMilli(it.createdTimeEpochMs).atZone(zone).hour }
        return hours.groupingBy { it }.eachCount().maxByOrNull { it.value }?.key ?: 12
    }

    private fun seasonName(month: Month): String = when (month) {
        Month.MARCH, Month.APRIL, Month.MAY -> "Spring"
        Month.JUNE, Month.JULY, Month.AUGUST -> "Summer"
        Month.SEPTEMBER, Month.OCTOBER, Month.NOVEMBER -> "Autumn"
        Month.DECEMBER, Month.JANUARY, Month.FEBRUARY -> "Winter"
    }

    private fun dayOfWeekName(date: LocalDate): String = when (date.dayOfWeek) {
        DayOfWeek.MONDAY -> "Monday"
        DayOfWeek.TUESDAY -> "Tuesday"
        DayOfWeek.WEDNESDAY -> "Wednesday"
        DayOfWeek.THURSDAY -> "Thursday"
        DayOfWeek.FRIDAY -> "Friday"
        DayOfWeek.SATURDAY -> "Saturday"
        DayOfWeek.SUNDAY -> "Sunday"
    }

    private data class TripVisit(
        val location: LocationPhotoGroup,
        val items: List<MediaItem>,
        val newestDate: LocalDate,
        val oldestDate: LocalDate
    )

    private data class StoryMeta(
        val title: String,
        val badge: String,
        val kind: StoryKind,
        val look: StoryLook,
        val accent: Long
    )

    private data class CollageRecipe(
        val layout: CollageLayoutMode,
        val aspect: CollageAspectRatio,
        val backdrop: CollageBackdropPreset,
        val look: StoryLook,
        val font: CollageCaptionFont,
        val targetPhotos: Int,
        val accent: Long
    )

    private data class EditRecipe(
        val look: StoryLook,
        val frame: MagicEditFrame,
        val badge: String,
        val titlePrefix: String
    )

    private val TRIP_ACCENTS = longArrayOf(
        0xFF38BDF8L,
        0xFFFF9F43L,
        0xFF5CE1E6L,
        0xFFFF6B8BL,
        0xFFA78BFAL,
        0xFF4ADE80L
    )
}
