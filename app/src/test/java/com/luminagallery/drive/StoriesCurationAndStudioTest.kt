package com.luminagallery.drive

import com.luminagallery.drive.data.repository.CollageLayoutMath
import com.luminagallery.drive.data.repository.CollageLayoutMode
import com.luminagallery.drive.data.repository.StoryColorMatrixMath
import com.luminagallery.drive.data.repository.StoryCurator
import com.luminagallery.drive.domain.model.CollageAspectRatio
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.LocationPhotoGroup
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.domain.model.PremadeCollageKind
import com.luminagallery.drive.domain.model.StoryCategory
import com.luminagallery.drive.domain.model.StoryKind
import com.luminagallery.drive.domain.model.StoryLook
import com.luminagallery.drive.domain.model.StoryPersonInput
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDate
import java.time.ZoneOffset

class StoriesCurationAndStudioTest {

    private val utc = ZoneOffset.UTC

    private fun makePhoto(
        id: String,
        date: LocalDate,
        hour: Int = 14,
        minute: Int = 0,
        second: Int = 0,
        path: String = "DCIM/Camera",
        isVideo: Boolean = false
    ): MediaItem {
        val epoch = date.atTime(hour, minute, second).toInstant(utc).toEpochMilli()
        val monthYear = "${date.month.name.take(3)} ${date.year}"
        return MediaItem(
            id = id,
            parentId = "local_bucket_camera",
            name = "$id.${if (isVideo) "mp4" else "jpg"}",
            mimeType = if (isVideo) "video/mp4" else "image/jpeg",
            mediaType = if (isVideo) MediaType.VIDEO else MediaType.PHOTO,
            sizeBytes = 2_400_000L,
            createdTimeEpochMs = epoch,
            monthYearLabel = monthYear,
            fullDateLabel = "$date",
            thumbnailLink = null,
            width = 4000,
            height = 3000,
            rotation = 0,
            durationMillis = if (isVideo) 12_000L else null,
            exif = ExifMetadata(null, null, null, null, null, null, null, null),
            isLocal = true,
            localContentUri = "content://media/external/images/media/$id",
            relativePath = path.substringAfterLast('/'),
            storagePath = path,
            daySectionLabel = "$date"
        )
    }

    @Test
    fun storyCurator_buildsFeaturedOnThisDaySplitTripsPremadeCollagesAndMagicEdits() {
        val today = LocalDate.of(2026, 11, 23)

        // Two distinct visits to Berlin (10 months apart)
        val berlinNov = (1..5).map { i ->
            makePhoto("berlin_nov_$i", LocalDate.of(2026, 11, 20), hour = 10 + i)
        }
        val berlinJan = (1..4).map { i ->
            makePhoto("berlin_jan_$i", LocalDate.of(2026, 1, 12), hour = 11 + i)
        }
        // On This Day photos from 1 year ago
        val onThisDayLastYear = (1..4).map { i ->
            makePhoto("otd_$i", LocalDate.of(2025, 11, 23), hour = 17, minute = i * 10)
        }
        // Recent weekend day with 5 photos + 2 screenshots (screenshots should be filtered out!)
        val recentDay = (1..5).map { i ->
            makePhoto("recent_$i", LocalDate.of(2026, 11, 22), hour = 9 + i * 2)
        }
        val screenshots = (1..3).map { i ->
            makePhoto("shot_$i", LocalDate.of(2026, 11, 22), hour = 15, minute = i, path = "Pictures/Screenshots")
        }
        val videos = listOf(
            makePhoto("vid_1", LocalDate.of(2026, 11, 21), isVideo = true),
            makePhoto("vid_2", LocalDate.of(2026, 11, 20), isVideo = true)
        )

        val allMedia = (berlinNov + berlinJan + onThisDayLastYear + recentDay + screenshots + videos)
            .sortedByDescending { it.createdTimeEpochMs }

        val berlinLocation = LocationPhotoGroup(
            locationKey = "germany|berlin",
            displayName = "Berlin",
            country = "Germany",
            subtitle = "Germany",
            latitude = 52.52,
            longitude = 13.405,
            coverItem = berlinNov.first(),
            items = berlinNov + berlinJan
        )

        val favItems = setOf("berlin_nov_1", "recent_1", "otd_1")
        val feed = StoryCurator.curateFeed(
            allMedia = allMedia,
            locations = listOf(berlinLocation),
            favoriteStoryIds = setOf("featured_favorites_best"),
            favoriteItemIds = favItems,
            today = today,
            zone = utc
        )

        // 1. Featured includes On This Day + Favorites + Recent/Trip highlights
        val featured = feed.stories.filter { it.category == StoryCategory.FEATURED }
        assertTrue("Expected On This Day hero story", featured.any { it.kind == StoryKind.ON_THIS_DAY })
        assertTrue("Expected Favorites hero story", featured.any { it.kind == StoryKind.FAVORITES && it.isFavorited })

        // 2. Berlin's 2 separate visits (>3 days apart) become 2 distinct Trip stories
        val trips = feed.stories.filter { it.category == StoryCategory.TRIP }
        assertEquals("Berlin visits in Jan and Nov must split into 2 trips", 2, trips.size)

        // 3. Premade Collages include Trip Postcards, Day Collages, and Favorites Board
        assertTrue(feed.premadeCollages.any { it.kind == PremadeCollageKind.TRIP_POSTCARD })
        assertTrue(feed.premadeCollages.any { it.kind == PremadeCollageKind.DAY_RECAP })
        assertTrue(feed.premadeCollages.any { it.kind == PremadeCollageKind.FAVORITES_GRID })
        feed.premadeCollages.forEach { collage ->
            assertTrue("Each premade collage must have >= 2 photos", collage.items.size >= 2)
            assertFalse("Screenshots must not pollute curated collages", collage.items.any { it.id.startsWith("shot_") })
        }

        // 4. Magic Edits use distinct photos and include valid stamps
        assertTrue("Expected curated magic edits", feed.magicEdits.size >= 3)
        assertEquals(
            "Magic edits must not reuse the same photo twice",
            feed.magicEdits.size,
            feed.magicEdits.map { it.item.id }.toSet().size
        )
        assertTrue(feed.magicEdits.all { it.stampText.isNotBlank() })

        // 5. Day buckets exist for Collage Maker picker & video reel is included
        assertTrue(feed.dayBuckets.isNotEmpty())
        assertTrue(feed.stories.any { it.kind == StoryKind.VIDEO_REEL })
    }

    @Test
    fun selectDiversePhotos_skipsTightBurstDuplicatesAndSpreadsAcrossTimeline() {
        val day = LocalDate.of(2026, 10, 14)
        val burstAt10 = (0..5).map { sec ->
            makePhoto("burst_$sec", day, hour = 10, minute = 0, second = sec)
        }
        val noon = makePhoto("noon", day, hour = 12, minute = 30)
        val golden = makePhoto("golden", day, hour = 18, minute = 15)
        val night = makePhoto("night", day, hour = 21, minute = 0)

        val picked = StoryCurator.selectDiversePhotos(
            items = burstAt10 + listOf(noon, golden, night),
            maxCount = 4,
            favoriteIds = setOf("golden")
        )
        assertEquals(4, picked.size)
        val pickedIds = picked.map { it.id }.toSet()
        assertTrue("Favorite shot must be prioritized", "golden" in pickedIds)
        assertTrue("Spread-out night shot should be picked instead of burst dupes", "night" in pickedIds)
        assertTrue("Should take at most 2 shots from the 5-second burst", pickedIds.count { it.startsWith("burst_") } <= 2)
    }

    @Test
    fun collageLayoutMath_allNineModesStayInBoundsAndProduceDistinctLayouts() {
        for (mode in CollageLayoutMode.entries) {
            for (count in 1..9) {
                for (captionReserve in listOf(0f, 180f)) {
                    val width = 1000f
                    val height = CollageLayoutMath.resolveCanvasHeight(width, mode, CollageAspectRatio.PORTRAIT_4_5)
                    val cells = CollageLayoutMath.computeCells(
                        count = count,
                        layout = mode,
                        canvasWidth = width,
                        canvasHeight = height,
                        spacing = 20f,
                        bottomCaptionReserve = captionReserve
                    )
                    assertEquals("Count mismatch for $mode ($count)", count, cells.size)
                    cells.forEach { c ->
                        assertTrue("$mode left out of bounds: ${c.left}", c.left >= -0.5f)
                        assertTrue("$mode top out of bounds: ${c.top}", c.top >= -0.5f)
                        assertTrue("$mode right out of bounds: ${c.right}", c.right <= width + 0.5f)
                        assertTrue("$mode bottom out of bounds: ${c.bottom}", c.bottom <= height - captionReserve + 1.5f)
                        assertTrue("$mode zero width", c.right - c.left > 2f)
                        assertTrue("$mode zero height", c.bottom - c.top > 2f)
                    }
                }
            }
        }

        // Polaroid layout flags polaroid cards & non-zero tilt angles
        val polaroids = CollageLayoutMath.computeCells(4, CollageLayoutMode.POLAROID_STACK, 1000f, 1000f, 20f)
        assertTrue(polaroids.all { it.isPolaroidCard })
        assertTrue(polaroids.any { it.rotationDeg != 0f })

        // Film strip leaves sprocket rails on left & right in portrait mode
        val filmCells = CollageLayoutMath.computeCells(3, CollageLayoutMode.FILM_STRIP, 800f, 1200f, 16f)
        assertTrue("Film strip must reserve left rail", filmCells.first().left >= 70f)
        assertTrue("Film strip must reserve right rail", filmCells.first().right <= 730f)

        // Bento 4-cell creates asymmetric heights (tall vs short)
        val bento = CollageLayoutMath.computeCells(4, CollageLayoutMode.BENTO_EDITORIAL, 1000f, 1200f, 20f)
        val h0 = bento[0].bottom - bento[0].top
        val h1 = bento[1].bottom - bento[1].top
        assertNotEquals("Bento top-left and top-right must have distinct heights", h0, h1, 10f)
    }

    @Test
    fun storyColorMatrixMath_producesIdentityMonochromeWarmAndCoolGrades() {
        val identity = StoryColorMatrixMath.buildLookColorMatrixValues(StoryLook.NATURAL, 1f)
        assertEquals(20, identity.size)
        assertEquals(1f, identity[0], 0.0001f)
        assertEquals(1f, identity[6], 0.0001f)
        assertEquals(1f, identity[12], 0.0001f)
        assertEquals(1f, identity[18], 0.0001f)

        val zeroIntensity = StoryColorMatrixMath.buildLookColorMatrixValues(StoryLook.GOLDEN, 0f)
        assertTrue(identity.contentEquals(zeroIntensity))

        // Golden hour boosts red channel relative to blue channel
        val golden = StoryColorMatrixMath.buildLookColorMatrixValues(StoryLook.GOLDEN, 1f)
        val goldenRedSum = golden[0] + golden[1] + golden[2]
        val goldenBlueSum = golden[10] + golden[11] + golden[12]
        assertTrue("Golden look should warm red ($goldenRedSum) over blue ($goldenBlueSum)", goldenRedSum > goldenBlueSum)

        // Nordic cool boosts blue relative to red
        val cool = StoryColorMatrixMath.buildLookColorMatrixValues(StoryLook.MOODY_COOL, 1f)
        val coolRedSum = cool[0] + cool[1] + cool[2]
        val coolBlueSum = cool[10] + cool[11] + cool[12]
        assertTrue("Nordic cool should cool blue ($coolBlueSum) over red ($coolRedSum)", coolBlueSum > coolRedSum)

        // Noir monochrome makes R, G, and B rows identical
        val noir = StoryColorMatrixMath.buildLookColorMatrixValues(StoryLook.NOIR, 1f)
        assertEquals(noir[0], noir[5], 0.001f)
        assertEquals(noir[0], noir[10], 0.001f)
        assertEquals(noir[1], noir[6], 0.001f)
        assertEquals(noir[2], noir[12], 0.001f)

        // Every look produces strictly finite values
        for (look in StoryLook.entries) {
            val vals = StoryColorMatrixMath.buildLookColorMatrixValues(look, 0.85f)
            assertEquals(20, vals.size)
            assertTrue("Non-finite color matrix in $look", vals.all { it.isFinite() })
        }
    }

    @Test
    fun storyCurator_buildsCleanPeoplePetsTogetherDayTripsAndCleanCollages() {
        val today = LocalDate.of(2026, 11, 23)
        val dayOuting = (1..5).map { i ->
            makePhoto("outing_$i", LocalDate.of(2026, 11, 21), hour = 10 + i)
        }
        val petPhotos = (1..4).map { i ->
            makePhoto("milo_$i", LocalDate.of(2026, 11, 18), hour = 9 + i)
        }
        val allPhotos = (dayOuting + petPhotos).sortedByDescending { it.createdTimeEpochMs }

        val emma = StoryPersonInput(
            personId = "p_emma",
            name = "Emma",
            isPet = false,
            isFavorite = true,
            coverPhotoId = "outing_1",
            avatarCropPath = "/tmp/emma.jpg",
            photoIds = setOf("outing_1", "outing_2", "outing_3", "milo_1")
        )
        val milo = StoryPersonInput(
            personId = "p_milo",
            name = "Milo",
            isPet = true,
            speciesLabel = "Cat",
            isFavorite = true,
            coverPhotoId = "milo_1",
            avatarCropPath = "/tmp/milo.jpg",
            photoIds = setOf("milo_1", "milo_2", "milo_3", "milo_4", "outing_1", "outing_2")
        )

        val feed = StoryCurator.curateFeed(
            allMedia = allPhotos,
            locations = emptyList(),
            favoriteStoryIds = emptySet(),
            people = listOf(emma, milo),
            today = today,
            zone = utc
        )

        // Day trip, Person, Pet, and Together stories all generated cleanly
        assertTrue(feed.stories.any { it.category == StoryCategory.DAY_TRIP })
        val personStory = feed.stories.firstOrNull { it.category == StoryCategory.PERSON && it.kind == StoryKind.PERSON_SPOTLIGHT }
        assertTrue("Expected Person spotlight story for Emma", personStory != null && personStory.title == "Emma")
        assertEquals("p_emma", personStory?.personId)

        val petStory = feed.stories.firstOrNull { it.category == StoryCategory.PET && it.kind == StoryKind.PET_SPOTLIGHT }
        assertTrue("Expected Pet spotlight story for Milo", petStory != null && petStory.title == "Milo")
        assertTrue("Pet subtitle should mention Cat", petStory?.subtitle?.contains("Cat") == true)

        assertTrue(
            "Expected Together duo story when Emma & Milo share >= 3 photos",
            feed.stories.any { it.kind == StoryKind.TOGETHER && it.title.contains("Emma") && it.title.contains("Milo") }
        )

        // Collages cover people, pets, and days in clean natural colors (no gimmicky filters or tilted Polaroids)
        assertTrue(feed.premadeCollages.any { it.kind == PremadeCollageKind.PERSON_COLLAGE })
        assertTrue(feed.premadeCollages.any { it.kind == PremadeCollageKind.PET_COLLAGE })
        assertTrue(feed.premadeCollages.any { it.kind == PremadeCollageKind.DAY_RECAP })
        assertTrue(
            "All premade collages should use natural photo colors without sudden filters",
            feed.premadeCollages.all { it.look == StoryLook.NATURAL }
        )
        assertFalse(
            "Premade collages should not use tilted Polaroid stacks or film strips",
            feed.premadeCollages.any {
                it.layoutName == CollageLayoutMode.POLAROID_STACK.name ||
                    it.layoutName == CollageLayoutMode.FILM_STRIP.name
            }
        )
    }
}
