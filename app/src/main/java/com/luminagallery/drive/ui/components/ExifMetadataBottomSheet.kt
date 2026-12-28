package com.luminagallery.drive.ui.components

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items as gridItems
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Label
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Camera
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.ContentCut
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.FilterCenterFocus
import androidx.compose.material.icons.rounded.Folder
import androidx.compose.material.icons.rounded.Grain
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material.icons.rounded.ImageSearch
import androidx.compose.material.icons.rounded.LocationOn
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material.icons.rounded.People
import androidx.compose.material.icons.rounded.PersonRemove
import androidx.compose.material.icons.rounded.Pets
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.ShutterSpeed
import androidx.compose.material.icons.rounded.SlowMotionVideo
import androidx.compose.material.icons.rounded.Smartphone
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material.icons.rounded.SwapHoriz
import androidx.compose.material.icons.rounded.Timer
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.remote.DriveConstants
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Photographer-first Details Sheet:
 *  - Crisp date & filename header with an icon-only storage origin badge (device / Google Drive)
 *  - Hero Camera & Shooting Settings card: clean camera/lens header, 2×2 exposure & optics bento
 *    tiles (aperture, shutter, ISO, focal + 35mm equiv.), focused shooting chips (EV, mode,
 *    metering, WB, flash when fired), and a quiet resolution/size footer
 *  - Location mini-map, People & Detected tags, clean storage path, and inline caption & tags
 */
@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun ExifMetadataBottomSheet(
    item: MediaItem,
    driveFolderPath: String,
    onDismiss: () -> Unit,
    onCopiedMessage: (String) -> Unit = {},
    onOpenPerson: ((personId: String) -> Unit)? = null,
    onSearchTag: ((tag: String) -> Unit)? = null,
    onFindSimilar: (() -> Unit)? = null,
    onLiftSubject: (() -> Unit)? = null
) {
    val context = LocalContext.current
    val container = LocalAppContainer.current
    val haptic = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    val annotation by remember(item.id) {
        container.galleryExtrasRepository.observeAnnotation(item.id)
    }.collectAsStateWithLifecycle(initialValue = null)

    val cachedLocationsMap by container.galleryExtrasRepository.cachedLocationsMapFlow
        .collectAsStateWithLifecycle(initialValue = emptyMap())
    val cachedLocation = cachedLocationsMap[item.id]

    val detectedFaces by remember(item.id) {
        container.smartRecognitionManager.observeFacesForPhoto(item.id)
    }.collectAsStateWithLifecycle(initialValue = emptyList())
    val allPersons by remember {
        combine(
            container.smartRecognitionManager.allPersonsFlow,
            container.smartRecognitionManager.allActiveLightFacesFlow,
            container.localMediaRepository.observeAllLocalMedia(),
            container.galleryRepository.searchMedia("", null, null, null),
            container.galleryExtrasRepository.excludedAlbumIdsFlow
        ) { persons, faces, local, drive, excluded ->
            val blocked = container.galleryRepository.expandBlockedFolderIds(excluded)
            val visibleItemIds = HashSet<String>(local.size + drive.size)
            for (m in local) if (!m.isRaw && m.parentId !in blocked) visibleItemIds.add(m.id)
            for (m in drive) if (!m.isRaw && m.parentId !in blocked) visibleItemIds.add(m.id)
            if (visibleItemIds.isEmpty()) {
                persons
            } else {
                val allFacePids = HashSet<String>(persons.size)
                val visibleFacePids = HashSet<String>(persons.size)
                for (f in faces) {
                    val pid = f.personId ?: continue
                    allFacePids.add(pid)
                    if (f.itemId in visibleItemIds) visibleFacePids.add(pid)
                }
                persons.filter { p -> p.personId in visibleFacePids || p.personId !in allFacePids }
            }
        }.flowOn(Dispatchers.Default)
    }.collectAsStateWithLifecycle(initialValue = emptyList())
    val smartIndex by remember(item.id) {
        container.smartRecognitionManager.observeSmartIndexForPhoto(item.id)
    }.collectAsStateWithLifecycle(initialValue = null)
    var actionTargetFace by remember { mutableStateOf<Triple<String, String, String>?>(null) } // (faceId, personId, name)
    var quickRenamePersonId by remember { mutableStateOf<String?>(null) }
    var quickRenameInitial by remember { mutableStateOf("") }
    var moveFaceIdAndCurrentPerson by remember { mutableStateOf<Pair<String, String>?>(null) }
    var showManualTagDialog by remember { mutableStateOf(false) }

    // Async rich metadata hydration (EXIF specs, video telemetry, GPS + detailed address, Drive details)
    var liveExif by remember(item.id) { mutableStateOf(item.exif) }
    LaunchedEffect(item.id, item.exif) {
        liveExif = item.exif
        if (item.isLocal) {
            val (enriched, _) = container.localMediaRepository.readLocalExifAndPath(item, resolveAddress = true)
            liveExif = enriched
        } else {
            val driveEnriched = container.galleryRepository.fetchRichDriveExif(item)
            if (driveEnriched != null) {
                liveExif = driveEnriched
                val lat = driveEnriched.latitude
                val lon = driveEnriched.longitude
                if (lat != null && lon != null && driveEnriched.hasLocation && driveEnriched.locationAddress.isNullOrBlank()) {
                    val addr = container.localMediaRepository.resolveDetailedAddress(lat, lon)
                    if (!addr.isNullOrBlank()) {
                        liveExif = driveEnriched.copy(locationAddress = addr)
                    }
                }
            }
        }
    }

    // Resolve detailed address for cached Room location if liveExif didn't yield GPS yet
    var cachedDetailedAddress by remember(item.id) { mutableStateOf<String?>(null) }
    LaunchedEffect(item.id, cachedLocation?.latitude, cachedLocation?.longitude, liveExif.hasLocation) {
        if (!liveExif.hasLocation && cachedLocation != null && cachedLocation.hasLocation) {
            cachedDetailedAddress = container.localMediaRepository.resolveDetailedAddress(
                cachedLocation.latitude,
                cachedLocation.longitude
            )
        }
    }

    // Instant single-photo AI recognition if this photo hasn't been indexed yet
    var onDemandLabels by remember(item.id) { mutableStateOf<List<String>>(emptyList()) }
    var isAnalyzingSmart by remember(item.id) { mutableStateOf(false) }
    LaunchedEffect(item.id, smartIndex?.indexedAtEpochMs) {
        if (smartIndex == null && !item.isRaw) {
            isAnalyzingSmart = true
            val labels = runCatching {
                container.smartRecognitionManager.analyzePhotoOnDemand(item)
            }.getOrDefault(emptyList())
            onDemandLabels = labels
            isAnalyzingSmart = false
        } else {
            isAnalyzingSmart = false
        }
    }

    var tags by remember(item.id) { mutableStateOf<List<String>>(emptyList()) }
    var noteDraft by remember(item.id) { mutableStateOf("") }
    var savedNote by remember(item.id) { mutableStateOf("") }
    var tagInput by remember(item.id) { mutableStateOf("") }

    LaunchedEffect(annotation) {
        val loadedTags = annotation?.tagsCsv.orEmpty()
            .split(",")
            .map { it.trim() }
            .filter { it.isNotEmpty() }
        tags = loadedTags
        val loadedNote = annotation?.note.orEmpty()
        noteDraft = loadedNote
        savedNote = loadedNote
    }

    fun persistAnnotation(updatedTags: List<String>, updatedNote: String) {
        savedNote = updatedNote
        // Persist on repository IO scope so dismissing the sheet immediately never cancels the DB write
        container.galleryExtrasRepository.saveAnnotationAsync(item.id, updatedTags, updatedNote)
    }

    fun submitTag() {
        val parts = tagInput.split(",")
            .map { it.trim().removePrefix("#").trim() }
            .filter { it.isNotEmpty() && it !in tags }
            .distinct()
        if (parts.isNotEmpty()) {
            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            val next = tags + parts
            tags = next
            tagInput = ""
            persistAnnotation(next, noteDraft)
            onCopiedMessage("Added ${parts.joinToString(", ") { "#$it" }}")
        }
    }

    val handleDismiss: () -> Unit = {
        if (noteDraft != savedNote) {
            persistAnnotation(tags, noteDraft)
        }
        onDismiss()
    }

    val extBadge = remember(item.name, item.mimeType, item.isRaw, item.isVideo) {
        val ext = item.name.substringAfterLast('.', "").uppercase(Locale.US)
        when {
            ext.length in 2..5 -> ext
            item.isRaw -> "RAW"
            item.isVideo -> "VIDEO"
            else -> "PHOTO"
        }
    }

    val cardColor = MaterialTheme.colorScheme.surfaceContainerHigh
    val hairlineBorder = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f)

    ModalBottomSheet(
        onDismissRequest = handleDismiss,
        sheetState = sheetState,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
        containerColor = MaterialTheme.colorScheme.surfaceContainer,
        contentColor = MaterialTheme.colorScheme.onSurface,
        dragHandle = {
            Box(
                modifier = Modifier
                    .padding(top = 12.dp, bottom = 8.dp)
                    .size(width = 38.dp, height = 4.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.34f))
            )
        }
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 18.dp)
                .navigationBarsPadding()
                .padding(bottom = 26.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            // 1. Clean Hero Date + Filename Header with Icon-Only Origin Badge
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 4.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(5.dp)
                    ) {
                        Text(
                            text = item.fullDateLabel,
                            style = MaterialTheme.typography.titleLarge.copy(
                                fontSize = 20.sp,
                                fontWeight = FontWeight.SemiBold,
                                letterSpacing = (-0.3).sp
                            ),
                            color = MaterialTheme.colorScheme.onSurface,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(7.dp)
                        ) {
                            Surface(
                                shape = RoundedCornerShape(6.dp),
                                color = MaterialTheme.colorScheme.primary.copy(alpha = 0.15f)
                            ) {
                                Text(
                                    text = extBadge,
                                    style = MaterialTheme.typography.labelSmall.copy(
                                        fontWeight = FontWeight.Bold,
                                        fontSize = 10.sp,
                                        letterSpacing = 0.5.sp
                                    ),
                                    color = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                                )
                            }
                            Text(
                                text = item.name,
                                style = MaterialTheme.typography.bodySmall.copy(fontSize = 13.sp),
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }

                    // Icon-only origin indicator (phone for local, Google Drive glyph for cloud)
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.surfaceContainerHighest,
                        modifier = Modifier
                            .size(38.dp)
                            .border(0.7.dp, hairlineBorder, CircleShape)
                            .clip(CircleShape)
                            .clickable {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onCopiedMessage(
                                    if (item.isLocal) "Saved on this device" else "Stored in Google Drive"
                                )
                            }
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            if (item.isLocal) {
                                Icon(
                                    imageVector = Icons.Rounded.Smartphone,
                                    contentDescription = "On device",
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(18.dp)
                                )
                            } else {
                                GoogleDriveGlyph(
                                    size = 17.dp,
                                    primaryColor = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.semantics { contentDescription = "Google Drive" }
                                )
                            }
                        }
                    }
                }

                if (item.dateRecoveredFromFilename) {
                    val copiedText = if (item.fileModifiedEpochMs > 0L) {
                        " · transferred ${FormatUtils.formatCalendarDate(item.fileModifiedEpochMs)}"
                    } else ""
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                        modifier = Modifier
                            .clip(RoundedCornerShape(50))
                            .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.11f))
                            .padding(horizontal = 9.dp, vertical = 4.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.History,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(13.dp)
                        )
                        Text(
                            text = "Date recovered from filename$copiedText",
                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                            color = MaterialTheme.colorScheme.primary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }

            // 1.5 Smart AI Quick Actions (Find Similar Photos + Lift Subject / Sticker)
            val showFindSimilar = onFindSimilar != null && container.smartRecognitionManager.isSemanticSearchAvailable && !item.isVideo
            val showLiftSubject = onLiftSubject != null && container.smartRecognitionManager.isSubjectCutoutAvailable && !item.isVideo && !item.isRaw
            if (showFindSimilar || showLiftSubject) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    if (showFindSimilar) {
                        Surface(
                            shape = RoundedCornerShape(18.dp),
                            color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f),
                            modifier = Modifier
                                .weight(1f)
                                .clip(RoundedCornerShape(18.dp))
                                .clickable {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    onFindSimilar()
                                }
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 12.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.ImageSearch,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(18.dp)
                                )
                                Text(
                                    text = "Find similar",
                                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onSurface,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }
                    if (showLiftSubject) {
                        Surface(
                            shape = RoundedCornerShape(18.dp),
                            color = cardColor,
                            modifier = Modifier
                                .weight(1f)
                                .border(0.7.dp, hairlineBorder, RoundedCornerShape(18.dp))
                                .clip(RoundedCornerShape(18.dp))
                                .clickable {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    onLiftSubject()
                                }
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 12.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.ContentCut,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(18.dp)
                                )
                                Text(
                                    text = "Lift subject",
                                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onSurface,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }
                }
            }

            // 2. Hero Camera & Shooting Settings Card (immediately visible on swipe-up)
            CameraSettingsCard(
                item = item,
                liveExif = liveExif,
                cardColor = cardColor,
                hairlineBorder = hairlineBorder
            )

            // 3. Location & Photo Mini-Map Card (when GPS coordinates exist in EXIF, video, Drive, or Room cache)
            val resolvedLat = if (liveExif.hasLocation) {
                liveExif.latitude
            } else if (cachedLocation != null && cachedLocation.hasLocation) {
                cachedLocation.latitude
            } else null
            val resolvedLon = if (liveExif.hasLocation) {
                liveExif.longitude
            } else if (cachedLocation != null && cachedLocation.hasLocation) {
                cachedLocation.longitude
            } else null

            if (resolvedLat != null && resolvedLon != null) {
                val cachedCityCountry = cachedLocation?.let { loc ->
                    listOf(loc.city, loc.country)
                        .filter { it.isNotBlank() && it != "Other" && !it.contains("°") }
                        .distinct()
                        .joinToString(", ")
                        .takeIf { it.isNotBlank() }
                }
                val locationTitle = liveExif.locationAddress?.takeIf { it.isNotBlank() }
                    ?: cachedDetailedAddress?.takeIf { it.isNotBlank() }
                    ?: cachedCityCountry
                    ?: "Photo location"
                val coordText = buildString {
                    append(FormatUtils.formatCoordinates(resolvedLat, resolvedLon))
                    FormatUtils.formatAltitude(liveExif.altitudeMeters)?.let { alt ->
                        append(" · ")
                        append(alt)
                    }
                }
                val thumbData: Any? = if (item.isLocal) {
                    item.localContentUri
                } else {
                    DriveConstants.buildThumbnailUrl(
                        thumbnailLink = item.thumbnailLink,
                        fileId = item.id,
                        isUnmeteredWifi = true,
                        isVideo = item.isVideo,
                        sizeBytes = item.sizeBytes,
                        requestedMaxPx = 256
                    )
                }

                Surface(
                    shape = RoundedCornerShape(24.dp),
                    color = cardColor,
                    modifier = Modifier
                        .fillMaxWidth()
                        .border(0.7.dp, hairlineBorder, RoundedCornerShape(24.dp))
                ) {
                    Column(modifier = Modifier.fillMaxWidth()) {
                        PhotoLocationMiniMap(
                            latitude = resolvedLat,
                            longitude = resolvedLon,
                            thumbnailData = thumbData,
                            thumbnailMemoryKey = DriveConstants.stableThumbMemoryKey(item.id),
                            onOpenInMaps = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                val labelEncoded = Uri.encode(locationTitle)
                                val geoUri = Uri.parse(
                                    String.format(
                                        Locale.US,
                                        "geo:%.6f,%.6f?q=%.6f,%.6f(%s)",
                                        resolvedLat,
                                        resolvedLon,
                                        resolvedLat,
                                        resolvedLon,
                                        labelEncoded
                                    )
                                )
                                val launched = runCatching {
                                    context.startActivity(
                                        Intent(Intent.ACTION_VIEW, geoUri).apply {
                                            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                        }
                                    )
                                }.isSuccess
                                if (!launched) {
                                    onCopiedMessage("No maps app installed")
                                }
                            },
                            onCopyCoords = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                val clipboard =
                                    context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                val rawCoord = String.format(Locale.US, "%.6f, %.6f", resolvedLat, resolvedLon)
                                clipboard.setPrimaryClip(ClipData.newPlainText("Location", rawCoord))
                                onCopiedMessage("Copied coordinates")
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(196.dp)
                                .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
                        )
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 16.dp, vertical = 13.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(34.dp)
                                    .clip(RoundedCornerShape(10.dp))
                                    .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)),
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.LocationOn,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(19.dp)
                                )
                            }
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = locationTitle,
                                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onSurface,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis
                                )
                                Text(
                                    text = coordText,
                                    style = MaterialTheme.typography.labelSmall.copy(fontFeatureSettings = "tnum"),
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }
                }
            }

            // 4. Recognized People & Animal / Object / Scene Tags Card (RAW camera files excluded from People & Pets)
            if (!item.isRaw) {
            val photoPersons = remember(detectedFaces, allPersons) {
                val byId = allPersons.associateBy { it.personId }
                val linked = detectedFaces.mapNotNull { face ->
                    val pid = face.personId ?: return@mapNotNull null
                    val person = byId[pid] ?: return@mapNotNull null
                    if (person.isHidden) null else Triple(person, face.faceId, face.cropPath ?: person.coverCropPath)
                }.distinctBy { it.first.personId }
                val unlinked = detectedFaces.filter { it.personId == null && !it.isExcludedByUser }
                    .map { face ->
                        val placeholder = PersonClusterEntity(
                            personId = "",
                            name = "Unnamed",
                            isHidden = false,
                            isFavorite = false,
                            coverCropPath = face.cropPath,
                            coverPhotoId = face.itemId,
                            centroidBlob = ByteArray(0),
                            sampleCount = 0,
                            updatedAtEpochMs = 0L
                        )
                        Triple(placeholder, face.faceId, face.cropPath)
                    }
                linked + unlinked
            }
            var aiSceneTags by remember(item.id) { mutableStateOf<List<String>>(emptyList()) }
            LaunchedEffect(item.id, smartIndex?.semanticEmbeddingBlob) {
                val blob = smartIndex?.semanticEmbeddingBlob
                aiSceneTags = if (blob != null && blob.isNotEmpty()) {
                    withContext(Dispatchers.Default) {
                        container.smartRecognitionManager.classifyPhotoScenes(
                            semanticInt8 = blob,
                            maxTags = 3
                        )
                    }
                } else {
                    emptyList()
                }
            }
            val detectedLabels = remember(smartIndex, onDemandLabels, aiSceneTags) {
                val indexed = smartIndex?.labelsCsv.orEmpty()
                    .split(",")
                    .map { it.trim() }
                    .filter { it.isNotEmpty() }
                val base = if (indexed.isNotEmpty()) indexed else onDemandLabels
                val merged = ArrayList<String>(aiSceneTags.size + base.size)
                val seen = HashSet<String>()
                for (scene in aiSceneTags) {
                    if (seen.add(scene.lowercase(Locale.US))) merged.add(scene)
                }
                for (lbl in base) {
                    if (seen.add(lbl.lowercase(Locale.US))) merged.add(lbl)
                }
                merged
            }
            Surface(
                shape = RoundedCornerShape(24.dp),
                color = cardColor,
                modifier = Modifier
                    .fillMaxWidth()
                    .border(0.7.dp, hairlineBorder, RoundedCornerShape(24.dp))
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Face,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(18.dp)
                            )
                            Text(
                                text = when {
                                    photoPersons.isEmpty() -> "People & pets"
                                    photoPersons.size == 1 -> "In this photo"
                                    else -> "People & pets in this photo"
                                },
                                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.onSurface
                            )
                        }
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.65f),
                            modifier = Modifier
                                .clip(RoundedCornerShape(999.dp))
                                .clickable {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    showManualTagDialog = true
                                }
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp),
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Add,
                                    contentDescription = "Tag person or pet",
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(15.dp)
                                )
                                Text(
                                    text = "Tag",
                                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        }
                    }

                    if (photoPersons.isNotEmpty()) {
                        LazyRow(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            items(photoPersons, key = { it.second.ifEmpty { it.first.personId } }) { (person, faceId, crop) ->
                                val fallbackLabel = if (person.isPet) {
                                    PetRecognitionEngine.PetSpecies.labelForEntityKind(person.entityKind)
                                } else {
                                    "Add name"
                                }
                                Column(
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(14.dp))
                                        .clickable {
                                            actionTargetFace = Triple(faceId, person.personId, person.name)
                                        }
                                        .padding(4.dp)
                                ) {
                                    PersonAvatar(
                                        cropPath = crop,
                                        contentDescription = person.name.ifBlank { fallbackLabel },
                                        size = 54.dp,
                                        isFavorite = person.isFavorite,
                                        isPet = person.isPet
                                    )
                                    Spacer(Modifier.height(4.dp))
                                    Text(
                                        text = person.name.ifBlank { fallbackLabel },
                                        style = MaterialTheme.typography.labelSmall.copy(
                                            fontWeight = if (person.name.isNotBlank()) FontWeight.SemiBold else FontWeight.Medium
                                        ),
                                        color = if (person.name.isNotBlank()) {
                                            MaterialTheme.colorScheme.onSurface
                                        } else {
                                            MaterialTheme.colorScheme.primary
                                        },
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        }
                    } else {
                        Text(
                            text = "No faces or pets detected yet — tap + Tag to link a missed person or pet.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }

                    if (detectedLabels.isNotEmpty()) {
                        HorizontalDivider(thickness = 0.6.dp, color = hairlineBorder)
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.AutoAwesome,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.primary,
                                        modifier = Modifier.size(17.dp)
                                    )
                                    Text(
                                        text = "Detected tags",
                                        style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                                        color = MaterialTheme.colorScheme.onSurface
                                    )
                                }
                                if (onSearchTag != null) {
                                    Text(
                                        text = "Tap to find similar",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                }
                            }
                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(7.dp),
                                verticalArrangement = Arrangement.spacedBy(7.dp)
                            ) {
                                detectedLabels.forEach { label ->
                                    val category = SmartObjectVocabulary.categoryForLabel(label)
                                    val isAnimalTag = category == SmartObjectVocabulary.ObjectCategory.PETS
                                    val chipBg = if (isAnimalTag) {
                                        MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)
                                    } else {
                                        MaterialTheme.colorScheme.surfaceContainerHighest
                                    }
                                    val chipTint = if (isAnimalTag) {
                                        MaterialTheme.colorScheme.primary
                                    } else {
                                        MaterialTheme.colorScheme.onSurface
                                    }
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(50))
                                            .background(chipBg)
                                            .then(
                                                if (onSearchTag != null) {
                                                    Modifier.clickable {
                                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        onSearchTag(label)
                                                    }
                                                } else Modifier
                                            )
                                            .padding(horizontal = 11.dp, vertical = 6.dp)
                                    ) {
                                        Icon(
                                            imageVector = iconForObjectCategory(category),
                                            contentDescription = null,
                                            tint = MaterialTheme.colorScheme.primary,
                                            modifier = Modifier.size(14.dp)
                                        )
                                        Text(
                                            text = label,
                                            style = MaterialTheme.typography.labelMedium.copy(
                                                fontWeight = if (isAnimalTag) FontWeight.SemiBold else FontWeight.Medium
                                            ),
                                            color = chipTint
                                        )
                                        if (onSearchTag != null) {
                                            Icon(
                                                imageVector = Icons.Rounded.Search,
                                                contentDescription = null,
                                                tint = chipTint.copy(alpha = 0.55f),
                                                modifier = Modifier.size(12.dp)
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            if (isAnalyzingSmart && photoPersons.isEmpty() && detectedLabels.isEmpty()) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(16.dp))
                        .background(cardColor.copy(alpha = 0.7f))
                        .border(0.7.dp, hairlineBorder, RoundedCornerShape(16.dp))
                        .padding(horizontal = 14.dp, vertical = 10.dp)
                ) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(14.dp),
                        strokeWidth = 1.8.dp,
                        color = MaterialTheme.colorScheme.primary
                    )
                    Text(
                        text = "Detecting people, animals & scenes…",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
            } // end if (!item.isRaw)

            // 5. Storage Location Card with Full Path & One-Tap Copy
            val cleanFolderPath = remember(driveFolderPath) {
                FormatUtils.formatDisplayFolderPath(driveFolderPath)
            }
            val fullCopyPath = remember(item.isLocal, item.storagePath, driveFolderPath, item.name) {
                FormatUtils.buildMediaCopyPath(
                    isLocal = item.isLocal,
                    storagePath = item.storagePath,
                    driveFolderPath = driveFolderPath,
                    fileName = item.name
                )
            }
            Surface(
                shape = RoundedCornerShape(24.dp),
                color = cardColor,
                modifier = Modifier
                    .fillMaxWidth()
                    .border(0.7.dp, hairlineBorder, RoundedCornerShape(24.dp))
                    .clip(RoundedCornerShape(24.dp))
                    .clickable {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        val clipboard =
                            context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                        clipboard.setPrimaryClip(ClipData.newPlainText("Path", fullCopyPath))
                        onCopiedMessage("Copied path to clipboard")
                    }
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 13.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(36.dp)
                            .clip(RoundedCornerShape(11.dp))
                            .background(MaterialTheme.colorScheme.surfaceContainerHighest),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Folder,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.size(19.dp)
                        )
                    }
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(2.dp)
                    ) {
                        Text(
                            text = cleanFolderPath,
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                            color = MaterialTheme.colorScheme.onSurface,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = fullCopyPath,
                            style = MaterialTheme.typography.labelSmall.copy(fontSize = 11.sp),
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    Icon(
                        imageVector = Icons.Rounded.ContentCopy,
                        contentDescription = "Copy path",
                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.size(17.dp)
                    )
                }
            }

            // 6. Clean iOS-style Caption & Tags Card
            Surface(
                shape = RoundedCornerShape(24.dp),
                color = cardColor,
                modifier = Modifier
                    .fillMaxWidth()
                    .border(0.7.dp, hairlineBorder, RoundedCornerShape(24.dp))
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    // Header + contextual Save pill when caption changed
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Rounded.Label,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(18.dp)
                            )
                            Text(
                                text = "Caption & tags",
                                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.onSurface
                            )
                        }

                        AnimatedVisibility(
                            visible = noteDraft != savedNote,
                            enter = fadeIn(),
                            exit = fadeOut()
                        ) {
                            Surface(
                                shape = RoundedCornerShape(50),
                                color = MaterialTheme.colorScheme.primary,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(50))
                                    .clickable {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        persistAnnotation(tags, noteDraft)
                                        onCopiedMessage("Caption saved")
                                    }
                            ) {
                                Text(
                                    text = "Save",
                                    color = MaterialTheme.colorScheme.onPrimary,
                                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 5.dp)
                                )
                            }
                        }
                    }

                    // Borderless soft caption input (iOS Photos "Add a caption")
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .background(MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.65f))
                            .padding(horizontal = 14.dp, vertical = 12.dp)
                    ) {
                        if (noteDraft.isEmpty()) {
                            Text(
                                text = "Add a searchable caption or note…",
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.72f)
                            )
                        }
                        BasicTextField(
                            value = noteDraft,
                            onValueChange = { noteDraft = it },
                            textStyle = MaterialTheme.typography.bodyMedium.copy(
                                color = MaterialTheme.colorScheme.onSurface
                            ),
                            cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                            maxLines = 4,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }

                    // Existing tag pills
                    if (tags.isNotEmpty()) {
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            tags.forEach { tag ->
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(50))
                                        .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.16f))
                                        .clickable {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            val next = tags - tag
                                            tags = next
                                            persistAnnotation(next, noteDraft)
                                        }
                                        .padding(start = 12.dp, end = 8.dp, top = 6.dp, bottom = 6.dp)
                                ) {
                                    Text(
                                        text = "#$tag",
                                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Medium),
                                        color = MaterialTheme.colorScheme.primary
                                    )
                                    Spacer(Modifier.width(5.dp))
                                    Icon(
                                        imageVector = Icons.Rounded.Close,
                                        contentDescription = "Remove tag",
                                        tint = MaterialTheme.colorScheme.primary.copy(alpha = 0.8f),
                                        modifier = Modifier.size(13.dp)
                                    )
                                }
                            }
                        }
                    }

                    // Compact inline "+ Add tag" pill row
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(50))
                            .background(MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.65f))
                            .padding(start = 14.dp, end = 6.dp, top = 5.dp, bottom = 5.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Box(modifier = Modifier.weight(1f)) {
                            if (tagInput.isEmpty()) {
                                Text(
                                    text = "Add tag (e.g. receipt, travel, car)",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.72f),
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            BasicTextField(
                                value = tagInput,
                                onValueChange = { tagInput = it },
                                singleLine = true,
                                textStyle = MaterialTheme.typography.bodySmall.copy(
                                    color = MaterialTheme.colorScheme.onSurface
                                ),
                                cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                                keyboardActions = KeyboardActions(onDone = { submitTag() }),
                                modifier = Modifier.fillMaxWidth()
                            )
                        }
                        val canAdd = tagInput.trim().removePrefix("#").isNotBlank()
                        Box(
                            modifier = Modifier
                                .size(30.dp)
                                .clip(CircleShape)
                                .background(
                                    if (canAdd) MaterialTheme.colorScheme.primary
                                    else MaterialTheme.colorScheme.surfaceContainerHigh
                                )
                                .clickable(enabled = canAdd, onClick = ::submitTag),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Add,
                                contentDescription = "Add tag",
                                tint = if (canAdd) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(17.dp)
                            )
                        }
                    }
                }
            }
        }
    }

    // Rich Person/Pet Quick-Action Dialog (View all photos, Rename, Move to another person/pet, Remove)
    actionTargetFace?.let { (faceId, personId, currentName) ->
        val targetEntity = remember(allPersons, personId) {
            allPersons.firstOrNull { it.personId == personId }
        }
        val targetIsPet = targetEntity?.isPet == true
        val kindWord = if (targetIsPet) "pet" else "person"
        val displayTitle = currentName.ifBlank { if (targetIsPet) "Unnamed pet" else "Unnamed person" }
        val otherPeople = remember(allPersons, personId, targetIsPet) {
            allPersons.filter { it.personId != personId && !it.isHidden && it.isPet == targetIsPet }
        }
        AlertDialog(
            onDismissRequest = { actionTargetFace = null },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(26.dp),
            title = { Text(displayTitle, fontWeight = FontWeight.SemiBold) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    if (personId.isNotEmpty() && onOpenPerson != null) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(12.dp))
                                .clickable {
                                    actionTargetFace = null
                                    onOpenPerson(personId)
                                }
                                .padding(horizontal = 8.dp, vertical = 10.dp)
                        ) {
                            Icon(Icons.Rounded.People, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                            Text("View all photos", style = MaterialTheme.typography.bodyLarge)
                        }
                    }
                    if (personId.isNotEmpty()) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(12.dp))
                                .clickable {
                                    actionTargetFace = null
                                    quickRenamePersonId = personId
                                    quickRenameInitial = currentName
                                }
                                .padding(horizontal = 8.dp, vertical = 10.dp)
                        ) {
                            Icon(Icons.Rounded.Edit, contentDescription = null, tint = MaterialTheme.colorScheme.onSurface)
                            Text(if (currentName.isNotBlank()) "Rename" else "Add name", style = MaterialTheme.typography.bodyLarge)
                        }
                    }
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .clickable {
                                actionTargetFace = null
                                moveFaceIdAndCurrentPerson = faceId to personId
                            }
                            .padding(horizontal = 8.dp, vertical = 10.dp)
                    ) {
                        Icon(Icons.Rounded.SwapHoriz, contentDescription = null, tint = MaterialTheme.colorScheme.onSurface)
                        Text(if (personId.isEmpty()) "Assign to a $kindWord…" else "Move to another $kindWord…", style = MaterialTheme.typography.bodyLarge)
                    }
                    if (personId.isNotEmpty()) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(12.dp))
                                .clickable {
                                    actionTargetFace = null
                                    scope.launch {
                                        container.smartRecognitionManager.removePhotosFromPerson(personId, listOf(item.id))
                                        onCopiedMessage("Removed from $displayTitle")
                                    }
                                }
                                .padding(horizontal = 8.dp, vertical = 10.dp)
                        ) {
                            Icon(Icons.Rounded.PersonRemove, contentDescription = null, tint = MaterialTheme.colorScheme.error)
                            Text("Not this $kindWord", style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.error)
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { actionTargetFace = null }) { Text("Close") }
            }
        )
    }

    // Move Face to Another Person Picker
    moveFaceIdAndCurrentPerson?.let { (faceId, currentPersonId) ->
        val sourcePerson = remember(allPersons, currentPersonId) {
            allPersons.firstOrNull { it.personId == currentPersonId }
        }
        val candidates = remember(allPersons, currentPersonId, sourcePerson) {
            allPersons.filter {
                it.personId != currentPersonId &&
                    !it.isHidden &&
                    (sourcePerson == null || it.isPet == sourcePerson.isPet)
            }.sortedWith(
                compareBy<PersonClusterEntity> { if (sourcePerson != null && it.entityKind == sourcePerson.entityKind) 0 else 1 }
                    .thenByDescending { it.isFavorite }
                    .thenBy { if (it.name.isNotBlank()) 0 else 1 }
                    .thenByDescending { it.sampleCount }
            )
        }
        var newNameDraft by remember(faceId) { mutableStateOf("") }
        AlertDialog(
            onDismissRequest = { moveFaceIdAndCurrentPerson = null },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(26.dp),
            title = {
                Text(
                    text = if (sourcePerson?.isPet == true) "It's this pet instead" else "It's this person instead",
                    fontWeight = FontWeight.SemiBold
                )
            },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    if (candidates.isNotEmpty()) {
                        LazyVerticalGrid(
                            columns = GridCells.Fixed(3),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(max = 260.dp)
                        ) {
                            gridItems(candidates, key = { it.personId }) { dest ->
                                val destLabel = dest.name.ifBlank {
                                    if (dest.isPet) PetRecognitionEngine.PetSpecies.labelForEntityKind(dest.entityKind) else "Unnamed"
                                }
                                Column(
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(14.dp))
                                        .clickable {
                                            moveFaceIdAndCurrentPerson = null
                                            scope.launch {
                                                val movedPid = container.smartRecognitionManager.reassignFaceToPerson(
                                                    faceId = faceId,
                                                    targetPersonId = dest.personId
                                                )
                                                if (movedPid != null) {
                                                    onCopiedMessage("Moved to $destLabel")
                                                }
                                            }
                                        }
                                        .padding(4.dp)
                                ) {
                                    PersonAvatar(
                                        cropPath = dest.coverCropPath,
                                        contentDescription = destLabel,
                                        size = 56.dp,
                                        isPet = dest.isPet
                                    )
                                    Spacer(Modifier.height(4.dp))
                                    Text(
                                        text = destLabel,
                                        style = MaterialTheme.typography.labelSmall,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        textAlign = TextAlign.Center
                                    )
                                }
                            }
                        }
                    }
                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f))
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        OutlinedTextField(
                            value = newNameDraft,
                            onValueChange = { newNameDraft = it },
                            placeholder = { Text("Or new name…") },
                            singleLine = true,
                            shape = RoundedCornerShape(14.dp),
                            modifier = Modifier.weight(1f)
                        )
                        TextButton(
                            onClick = {
                                val chosenName = newNameDraft.trim()
                                moveFaceIdAndCurrentPerson = null
                                scope.launch {
                                    container.smartRecognitionManager.reassignFaceToPerson(
                                        faceId = faceId,
                                        targetPersonId = null,
                                        newPersonName = chosenName
                                    )
                                    onCopiedMessage(
                                        if (chosenName.isNotEmpty()) "Moved to $chosenName"
                                        else if (sourcePerson?.isPet == true) "Moved to new pet"
                                        else "Moved to new person"
                                    )
                                }
                            }
                        ) {
                            Text("New", fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { moveFaceIdAndCurrentPerson = null }) { Text("Cancel") }
            }
        )
    }

    // Manual "Tag a Person or Pet" Picker (handles missed profiles, sunglasses, pets under blankets, etc.)
    if (showManualTagDialog) {
        val alreadyTaggedIds = remember(detectedFaces) {
            detectedFaces.mapNotNullTo(HashSet()) { it.personId }
        }
        val taggableAll = remember(allPersons, alreadyTaggedIds) {
            allPersons.filter { !it.isHidden && it.personId !in alreadyTaggedIds }
        }
        var searchQuery by remember { mutableStateOf("") }
        var newNameDraft by remember { mutableStateOf("") }
        var selectedNewKind by remember { mutableStateOf(PersonClusterEntity.KIND_HUMAN) }
        val filteredTaggable = remember(taggableAll, searchQuery) {
            val q = searchQuery.trim()
            if (q.isEmpty()) taggableAll
            else taggableAll.filter { p ->
                val label = p.name.ifBlank {
                    if (p.isPet) PetRecognitionEngine.PetSpecies.labelForEntityKind(p.entityKind) else "Unnamed"
                }
                label.contains(q, ignoreCase = true)
            }
        }
        val kindOptions = remember {
            buildList {
                add(PersonClusterEntity.KIND_HUMAN to "Person")
                PetRecognitionEngine.PetSpecies.entries.forEach { sp ->
                    add(sp.entityKind to sp.displayLabel)
                }
            }
        }

        AlertDialog(
            onDismissRequest = { showManualTagDialog = false },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(26.dp),
            title = { Text("Tag a person or pet", fontWeight = FontWeight.SemiBold) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    if (taggableAll.size >= 6) {
                        OutlinedTextField(
                            value = searchQuery,
                            onValueChange = { searchQuery = it },
                            placeholder = { Text("Search people & pets…") },
                            leadingIcon = { Icon(Icons.Rounded.Search, contentDescription = null, modifier = Modifier.size(18.dp)) },
                            singleLine = true,
                            shape = RoundedCornerShape(14.dp),
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                    if (filteredTaggable.isNotEmpty()) {
                        LazyVerticalGrid(
                            columns = GridCells.Fixed(3),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(max = 240.dp)
                        ) {
                            gridItems(filteredTaggable, key = { "tag_${it.personId}" }) { dest ->
                                val title = dest.name.ifBlank {
                                    if (dest.isPet) PetRecognitionEngine.PetSpecies.labelForEntityKind(dest.entityKind) else "Unnamed"
                                }
                                Column(
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(14.dp))
                                        .clickable {
                                            showManualTagDialog = false
                                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                            scope.launch {
                                                container.smartRecognitionManager.manuallyTagPersonInPhoto(
                                                    item = item,
                                                    targetPersonId = dest.personId
                                                )
                                                onCopiedMessage("Tagged $title in this photo")
                                            }
                                        }
                                        .padding(4.dp)
                                ) {
                                    PersonAvatar(
                                        cropPath = dest.coverCropPath,
                                        contentDescription = title,
                                        size = 54.dp,
                                        isPet = dest.isPet
                                    )
                                    Spacer(Modifier.height(4.dp))
                                    Text(
                                        text = title,
                                        style = MaterialTheme.typography.labelSmall,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        textAlign = TextAlign.Center
                                    )
                                }
                            }
                        }
                    } else if (taggableAll.isNotEmpty()) {
                        Text(
                            text = "No matching people or pets",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }

                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f))

                    Text(
                        text = "Or create new",
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        items(kindOptions, key = { it.first }) { (kind, label) ->
                            FilterChip(
                                selected = selectedNewKind == kind,
                                onClick = { selectedNewKind = kind },
                                leadingIcon = if (kind != PersonClusterEntity.KIND_HUMAN) {
                                    {
                                        Icon(
                                            imageVector = Icons.Rounded.Pets,
                                            contentDescription = null,
                                            modifier = Modifier.size(14.dp)
                                        )
                                    }
                                } else null,
                                label = { Text(label, style = MaterialTheme.typography.labelSmall) }
                            )
                        }
                    }
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        OutlinedTextField(
                            value = newNameDraft,
                            onValueChange = { newNameDraft = it },
                            placeholder = { Text("Name (e.g. Bella, Bunny)…") },
                            singleLine = true,
                            shape = RoundedCornerShape(14.dp),
                            modifier = Modifier.weight(1f)
                        )
                        TextButton(
                            enabled = newNameDraft.isNotBlank(),
                            onClick = {
                                val chosenName = newNameDraft.trim()
                                val chosenKind = selectedNewKind
                                showManualTagDialog = false
                                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                scope.launch {
                                    container.smartRecognitionManager.manuallyTagPersonInPhoto(
                                        item = item,
                                        targetPersonId = null,
                                        newName = chosenName,
                                        entityKind = chosenKind
                                    )
                                    onCopiedMessage("Tagged $chosenName in this photo")
                                }
                            }
                        ) {
                            Text("Add", fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showManualTagDialog = false }) { Text("Cancel") }
            }
        )
    }

    quickRenamePersonId?.let { targetPid ->
        val targetEntity = remember(allPersons, targetPid) {
            allPersons.firstOrNull { it.personId == targetPid }
        }
        val targetIsPet = targetEntity?.isPet == true
        val kindWord = if (targetIsPet) "pet" else "person"
        var draftName by remember(targetPid) { mutableStateOf(quickRenameInitial) }
        var pendingCombineMatch by remember(targetPid) { mutableStateOf<PersonClusterEntity?>(null) }
        AlertDialog(
            onDismissRequest = { quickRenamePersonId = null },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(24.dp),
            title = {
                Text(
                    if (pendingCombineMatch != null) "Combine with ${pendingCombineMatch?.name}?"
                    else if (quickRenameInitial.isNotBlank()) "Rename $kindWord"
                    else "Name this $kindWord"
                )
            },
            text = {
                val mergeTarget = pendingCombineMatch
                if (mergeTarget != null) {
                    Text(
                        text = "\"${mergeTarget.name}\" already exists. Combine this $kindWord into ${mergeTarget.name}?",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                } else {
                    OutlinedTextField(
                        value = draftName,
                        onValueChange = { draftName = it },
                        label = { Text("Name") },
                        placeholder = { Text("Enter name…") },
                        singleLine = true,
                        shape = RoundedCornerShape(14.dp),
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            },
            confirmButton = {
                val mergeTarget = pendingCombineMatch
                if (mergeTarget != null) {
                    TextButton(
                        onClick = {
                            quickRenamePersonId = null
                            pendingCombineMatch = null
                            scope.launch {
                                val res = container.smartRecognitionManager.mergePersonsWithResult(
                                    targetPersonId = mergeTarget.personId,
                                    sourcePersonIds = listOf(targetPid),
                                    overrideName = mergeTarget.name
                                )
                                if (res.mergedSourceCount > 0) {
                                    onCopiedMessage("Combined with ${mergeTarget.name}")
                                }
                            }
                        }
                    ) { Text("Combine", fontWeight = FontWeight.SemiBold) }
                } else {
                    TextButton(
                        onClick = {
                            val clean = draftName.trim()
                            scope.launch {
                                val existing = if (clean.isNotEmpty()) {
                                    container.smartRecognitionManager.findExistingPersonByName(
                                        name = clean,
                                        excludePersonId = targetPid,
                                        isPet = targetEntity?.isPet
                                    )
                                } else null
                                if (existing != null) {
                                    pendingCombineMatch = existing
                                } else {
                                    quickRenamePersonId = null
                                    container.smartRecognitionManager.renamePerson(targetPid, clean)
                                    onCopiedMessage(if (clean.isNotEmpty()) "Named \"$clean\"" else "Name cleared")
                                }
                            }
                        }
                    ) { Text("Save", fontWeight = FontWeight.SemiBold) }
                }
            },
            dismissButton = {
                TextButton(
                    onClick = {
                        if (pendingCombineMatch != null) {
                            pendingCombineMatch = null
                        } else {
                            quickRenamePersonId = null
                        }
                    }
                ) { Text("Cancel") }
            }
        )
    }
}

private data class ShootingMetricTile(
    val icon: ImageVector,
    val label: String,
    val value: String,
    val secondary: String? = null
)

private data class ShootingDetailItem(
    val label: String,
    val value: String,
    val highlighted: Boolean = false
)

@Composable
private fun CameraSettingsCard(
    item: MediaItem,
    liveExif: ExifMetadata,
    cardColor: androidx.compose.ui.graphics.Color,
    hairlineBorder: androidx.compose.ui.graphics.Color
) {
    val w = item.effectiveWidth
    val h = item.effectiveHeight
    val mpLabel = FormatUtils.formatMegapixels(w, h)
    val resLabel = if (w != null && h != null && w > 0 && h > 0) "$w × $h" else null
    val aspectLabel = FormatUtils.formatAspectRatio(w, h)
    val sizeLabel = FormatUtils.formatFileSize(item.sizeBytes)

    val formattedLens = remember(liveExif.lens, liveExif.cameraMake, liveExif.cameraModel) {
        FormatUtils.formatLensName(liveExif.lens, liveExif.cameraMake, liveExif.cameraModel)
    }

    val primaryTiles = remember(item.isVideo, item.durationMillis, liveExif) {
        if (item.isVideo) {
            buildList {
                item.durationMillis?.takeIf { it > 0L }?.let {
                    add(ShootingMetricTile(Icons.Rounded.Timer, "Duration", FormatUtils.formatDuration(it)))
                }
                FormatUtils.formatFrameRate(liveExif.videoFrameRate)?.let {
                    add(ShootingMetricTile(Icons.Rounded.SlowMotionVideo, "Frame rate", it))
                }
                FormatUtils.formatBitrate(liveExif.videoBitrateBps)?.let {
                    add(ShootingMetricTile(Icons.Rounded.Speed, "Bitrate", it))
                }
                liveExif.videoCodec?.takeIf { it.isNotBlank() }?.let {
                    add(ShootingMetricTile(Icons.Rounded.Videocam, "Codec", it))
                }
            }
        } else {
            buildList {
                FormatUtils.formatAperture(liveExif.aperture)?.let {
                    add(ShootingMetricTile(Icons.Rounded.Camera, "Aperture", it))
                }
                FormatUtils.formatShutterSpeed(liveExif.exposureTime)?.let {
                    add(ShootingMetricTile(Icons.Rounded.ShutterSpeed, "Shutter", it))
                }
                liveExif.isoSpeed?.let {
                    add(ShootingMetricTile(Icons.Rounded.Grain, "ISO", "$it"))
                }
                val focalActual = FormatUtils.formatFocalLength(liveExif.focalLength)
                val focal35 = liveExif.focalLength35mm
                if (focalActual != null) {
                    val eqSuffix = if (
                        focal35 != null &&
                        liveExif.focalLength != null &&
                        abs(focal35 - liveExif.focalLength.roundToInt()) >= 2
                    ) {
                        "${focal35}mm eq"
                    } else null
                    add(ShootingMetricTile(Icons.Rounded.FilterCenterFocus, "Focal", focalActual, secondary = eqSuffix))
                } else if (focal35 != null) {
                    add(ShootingMetricTile(Icons.Rounded.FilterCenterFocus, "Focal", "$focal35 mm", secondary = "35mm eq"))
                }
            }
        }
    }

    val secondaryDetails = remember(item.isVideo, liveExif) {
        if (item.isVideo) {
            buildList {
                liveExif.audioSummary?.takeIf { it.isNotBlank() }?.let {
                    add(ShootingDetailItem("Audio", it))
                }
            }
        } else {
            buildList {
                liveExif.exposureBiasEv?.takeIf { it.isFinite() && abs(it) >= 0.05f }?.let { ev ->
                    FormatUtils.formatExposureBias(ev)?.let { formatted ->
                        add(ShootingDetailItem("Exposure", formatted, highlighted = true))
                    }
                }
                liveExif.exposureMode?.takeIf { it.isNotBlank() }?.let { mode ->
                    add(ShootingDetailItem("Mode", mode))
                }
                liveExif.meteringMode?.takeIf { it.isNotBlank() }?.let { metering ->
                    add(ShootingDetailItem("Metering", metering))
                }
                liveExif.whiteBalance?.takeIf { it.isNotBlank() }?.let { wb ->
                    add(
                        ShootingDetailItem(
                            label = "White balance",
                            value = wb,
                            highlighted = wb.equals("Manual", ignoreCase = true)
                        )
                    )
                }
                FormatUtils.formatFlashSetting(liveExif.flashDescription)?.let { flashVal ->
                    add(ShootingDetailItem("Flash", flashVal, highlighted = true))
                }
                liveExif.digitalZoomRatio?.let { zoom ->
                    add(ShootingDetailItem("Digital zoom", String.format(Locale.US, "%.1f×", zoom)))
                }
            }
        }
    }

    val hasShootingTelemetry = primaryTiles.isNotEmpty() || secondaryDetails.isNotEmpty() || liveExif.hasCameraDetails
    val fileSpecsLeft = remember(resLabel, mpLabel, aspectLabel, item.isVideo) {
        buildList {
            resLabel?.let { add(it) }
            if (!item.isVideo) mpLabel?.let { add(it) }
            aspectLabel?.let { add(it) }
        }.joinToString(" · ")
    }

    Surface(
        shape = RoundedCornerShape(24.dp),
        color = cardColor,
        modifier = Modifier
            .fillMaxWidth()
            .border(0.7.dp, hairlineBorder, RoundedCornerShape(24.dp))
    ) {
        if (!hasShootingTelemetry) {
            // Compact summary for screenshots / graphics without camera EXIF
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(38.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = if (item.isVideo) Icons.Rounded.Movie else Icons.Rounded.Image,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(20.dp)
                    )
                }
                Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = when {
                            item.isVideo -> "Video"
                            item.isRaw -> "RAW Photograph"
                            else -> "Image"
                        },
                        style = MaterialTheme.typography.titleSmall.copy(
                            fontWeight = FontWeight.SemiBold,
                            fontSize = 15.sp
                        ),
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    if (fileSpecsLeft.isNotEmpty()) {
                        Text(
                            text = fileSpecsLeft,
                            style = MaterialTheme.typography.bodySmall.copy(fontFeatureSettings = "tnum"),
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
                Text(
                    text = sizeLabel,
                    style = MaterialTheme.typography.labelLarge.copy(
                        fontWeight = FontWeight.SemiBold,
                        fontFeatureSettings = "tnum"
                    ),
                    color = MaterialTheme.colorScheme.onSurface
                )
            }
        } else {
            Column(modifier = Modifier.fillMaxWidth()) {
                // Gear Identity Header (Camera Body + Clean Lens Name)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 16.dp, end = 16.dp, top = 16.dp, bottom = 14.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(40.dp)
                            .clip(RoundedCornerShape(13.dp))
                            .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = if (item.isVideo && !liveExif.hasCameraDetails) {
                                Icons.Rounded.Movie
                            } else {
                                Icons.Rounded.CameraAlt
                            },
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(2.dp)
                    ) {
                        Text(
                            text = liveExif.cameraDisplayName
                                ?: if (item.isVideo) "Video capture" else if (item.isRaw) "RAW Photograph" else "Camera settings",
                            style = MaterialTheme.typography.titleSmall.copy(
                                fontWeight = FontWeight.SemiBold,
                                fontSize = 15.5.sp,
                                letterSpacing = (-0.2).sp
                            ),
                            color = MaterialTheme.colorScheme.onSurface,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        if (!formattedLens.isNullOrBlank()) {
                            Text(
                                text = formattedLens,
                                style = MaterialTheme.typography.bodySmall.copy(fontSize = 12.5.sp),
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }

                // Core 2×2 Exposure & Optics Bento Grid
                if (primaryTiles.isNotEmpty()) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        primaryTiles.chunked(2).forEach { rowTiles ->
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                rowTiles.forEach { tile ->
                                    ShootingMetricTileCard(
                                        tile = tile,
                                        hairlineBorder = hairlineBorder,
                                        modifier = Modifier.weight(1f)
                                    )
                                }
                                if (rowTiles.size == 1) {
                                    Spacer(modifier = Modifier.weight(1f))
                                }
                            }
                        }
                    }
                }

                // Structured 2-column secondary shooting settings panel (aligned cleanly with the 2×2 grid above)
                if (secondaryDetails.isNotEmpty()) {
                    ShootingDetailGrid(
                        details = secondaryDetails,
                        hairlineBorder = hairlineBorder,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(
                                start = 14.dp,
                                end = 14.dp,
                                top = if (primaryTiles.isNotEmpty()) 10.dp else 0.dp
                            )
                    )
                }

                if (primaryTiles.isNotEmpty() || secondaryDetails.isNotEmpty()) {
                    Spacer(Modifier.height(14.dp))
                }

                // Quiet File Geometry & Size Footer
                HorizontalDivider(thickness = 0.6.dp, color = hairlineBorder)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.28f))
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        text = fileSpecsLeft.ifEmpty { if (item.isVideo) "Video file" else "Image file" },
                        style = MaterialTheme.typography.labelSmall.copy(
                            fontSize = 11.5.sp,
                            fontFeatureSettings = "tnum"
                        ),
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                    Spacer(Modifier.width(10.dp))
                    Text(
                        text = sizeLabel,
                        style = MaterialTheme.typography.labelMedium.copy(
                            fontWeight = FontWeight.SemiBold,
                            fontFeatureSettings = "tnum"
                        ),
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1
                    )
                }
            }
        }
    }
}

@Composable
private fun ShootingMetricTileCard(
    tile: ShootingMetricTile,
    hairlineBorder: androidx.compose.ui.graphics.Color,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(16.dp))
            .background(MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.56f))
            .border(0.6.dp, hairlineBorder.copy(alpha = 0.6f), RoundedCornerShape(16.dp))
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(
                modifier = Modifier.weight(1f, fill = false),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                Icon(
                    imageVector = tile.icon,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(14.dp)
                )
                Text(
                    text = tile.label,
                    style = MaterialTheme.typography.labelSmall.copy(
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Medium
                    ),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            if (!tile.secondary.isNullOrBlank()) {
                Spacer(Modifier.width(6.dp))
                Text(
                    text = tile.secondary,
                    style = MaterialTheme.typography.labelSmall.copy(
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Medium,
                        fontFeatureSettings = "tnum"
                    ),
                    color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.85f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
        Text(
            text = tile.value,
            style = TextStyle(
                fontSize = 17.5.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = (-0.3).sp,
                fontFeatureSettings = "tnum",
                color = MaterialTheme.colorScheme.onSurface
            ),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
private fun ShootingDetailGrid(
    details: List<ShootingDetailItem>,
    hairlineBorder: androidx.compose.ui.graphics.Color,
    modifier: Modifier = Modifier
) {
    val rows = remember(details) { details.chunked(2) }
    val subtleDivider = hairlineBorder.copy(alpha = 0.55f)
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(16.dp))
            .background(MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.28f))
            .border(0.6.dp, subtleDivider, RoundedCornerShape(16.dp))
    ) {
        rows.forEachIndexed { rowIdx, pair ->
            if (rowIdx > 0) {
                HorizontalDivider(thickness = 0.6.dp, color = subtleDivider)
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(IntrinsicSize.Min)
            ) {
                val first = pair[0]
                ShootingDetailCell(
                    detail = first,
                    modifier = Modifier.weight(1f)
                )
                if (pair.size > 1) {
                    VerticalDivider(
                        modifier = Modifier.fillMaxHeight(),
                        thickness = 0.6.dp,
                        color = subtleDivider
                    )
                    ShootingDetailCell(
                        detail = pair[1],
                        modifier = Modifier.weight(1f)
                    )
                } else if (rows.size > 1) {
                    VerticalDivider(
                        modifier = Modifier.fillMaxHeight(),
                        thickness = 0.6.dp,
                        color = subtleDivider
                    )
                    Spacer(modifier = Modifier.weight(1f))
                }
            }
        }
    }
}

@Composable
private fun ShootingDetailCell(
    detail: ShootingDetailItem,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier.padding(horizontal = 12.dp, vertical = 9.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp)
    ) {
        Text(
            text = detail.label,
            style = MaterialTheme.typography.labelSmall.copy(
                fontSize = 10.5.sp,
                fontWeight = FontWeight.Medium
            ),
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
        Text(
            text = detail.value,
            style = MaterialTheme.typography.bodySmall.copy(
                fontSize = 13.sp,
                fontWeight = if (detail.highlighted) FontWeight.SemiBold else FontWeight.Medium,
                fontFeatureSettings = "tnum"
            ),
            color = if (detail.highlighted) {
                MaterialTheme.colorScheme.primary
            } else {
                MaterialTheme.colorScheme.onSurface
            },
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}
