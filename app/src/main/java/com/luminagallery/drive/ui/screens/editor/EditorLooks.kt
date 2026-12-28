package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Favorite
import androidx.compose.material.icons.rounded.FavoriteBorder
import androidx.compose.material.icons.rounded.GridView
import androidx.compose.material.icons.rounded.ViewCarousel
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlinx.coroutines.launch

internal const val FAVORITE_LOOKS = "Favorites"

/** One stretch of the strip. Favourites come first and keep their own card further on as well. */
internal class LookSection(val name: String, val looks: List<LookPreset>)

internal fun lookSections(looks: List<LookPreset>, favorites: List<String>): List<LookSection> {
    val real = looks.filter { it.id != VideoEdits.ORIGINAL_LOOK }
    val liked = favorites.mapNotNull { id -> real.firstOrNull { it.id == id } }
    return listOfNotNull(liked.takeIf { it.isNotEmpty() }?.let { LookSection(FAVORITE_LOOKS, it) }) +
        real.groupBy { it.category }.map { (name, list) -> LookSection(name, list) }
}

private class StripCard(val key: String, val section: String?, val look: LookPreset)

/** Every look in one strip. The names above it jump to a part, and follow along while scrolling. */
@OptIn(ExperimentalFoundationApi::class)
@Composable
internal fun LooksPanel(
    looks: List<LookPreset>,
    thumbs: Map<String, Bitmap>,
    fallback: Bitmap?,
    activeId: String,
    strength: Float,
    favorites: List<String>,
    checkpoint: () -> Unit,
    onDialing: (Boolean) -> Unit,
    onFavorite: (String) -> Unit,
    onStrength: (Float) -> Unit,
    onDelete: ((LookPreset) -> Unit)?,
    onPick: (LookPreset) -> Unit
) {
    val scope = rememberCoroutineScope()
    val original = looks.first { it.id == VideoEdits.ORIGINAL_LOOK }
    val active = looks.firstOrNull { it.id == activeId } ?: original
    val sections = remember(looks, favorites) { lookSections(looks, favorites) }
    val cards = remember(sections) {
        listOf(StripCard(original.id, null, original)) +
            sections.flatMap { s -> s.looks.map { StripCard("${s.name}/${it.id}", s.name, it) } }
    }
    var grid by remember { mutableStateOf(false) }
    var sliding by remember { mutableStateOf(false) }
    val calm by animateFloatAsState(if (sliding) 0.2f else 1f, label = "looksCalm")
    val strip = rememberLazyListState(initialFirstVisibleItemIndex = (cards.indexOfFirst { it.look.id == active.id } - 1).coerceAtLeast(0))
    val current by remember(cards) {
        derivedStateOf {
            val info = strip.layoutInfo
            // At the very end the last part never reaches the left edge, so the middle counts there.
            val at = if (!strip.canScrollForward && strip.canScrollBackward) info.visibleItemsInfo.lastOrNull()?.index
                else info.visibleItemsInfo.firstOrNull { it.offset + it.size / 2 > 0 }?.index
            cards.getOrNull(at ?: 0)?.section ?: sections.firstOrNull()?.name.orEmpty()
        }
    }

    Row(Modifier.fillMaxWidth().height(44.dp).padding(end = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        AnimatedContent(
            active, Modifier.weight(1f), contentKey = { it.id == original.id },
            transitionSpec = { fadeIn().togetherWith(fadeOut()) }, label = "lookStrength"
        ) { look ->
            if (look.id == original.id) Text(
                "Tap a look to try it", color = EditorMuted, fontSize = 13.sp, maxLines = 1,
                overflow = TextOverflow.Ellipsis, modifier = Modifier.padding(start = 18.dp)
            ) else ToneSlider(
                "Strength", strength, 0f..1f, reset = 1f, display = { "${plainPercent(it)}%" },
                checkpoint = checkpoint, onDragging = { sliding = it; onDialing(it) }, onChange = onStrength
            )
        }
        val liked = active.id in favorites
        if (active.id != original.id) EditorAction(
            if (liked) Icons.Rounded.Favorite else Icons.Rounded.FavoriteBorder,
            if (liked) "Remove ${active.label} from favorites" else "Add ${active.label} to favorites",
            tint = if (liked) Color(0xFFFF6B8A) else null
        ) { onFavorite(active.id) }
        EditorAction(if (grid) Icons.Rounded.ViewCarousel else Icons.Rounded.GridView, if (grid) "Show as a strip" else "Show all looks") { grid = !grid }
    }

    @Composable
    fun card(look: LookPreset, modifier: Modifier) = LookCard(
        look, thumbs[look.id] ?: fallback, active.id == look.id, look.id in favorites, modifier,
        onLongClick = when {
            look.id == original.id -> null
            look.isCustom && onDelete != null -> ({ onDelete(look) })
            else -> ({ onFavorite(look.id) })
        }
    ) { if (active.id != look.id) onPick(look) }

    Column(Modifier.fillMaxWidth().graphicsLayer { alpha = calm }) {
        if (grid) {
            sections.forEach { section ->
                Text(
                    section.name, color = EditorMuted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.padding(start = 18.dp, top = 8.dp, bottom = 6.dp)
                )
                section.looks.chunked(4).forEach { row ->
                    Row(Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 4.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        row.forEach { card(it, Modifier.weight(1f).aspectRatio(0.8f)) }
                        repeat(4 - row.size) { Spacer(Modifier.weight(1f)) }
                    }
                }
            }
        } else {
            PanelTabs(
                sections.map { it.name }, current, { it },
                { name -> name != FAVORITE_LOOKS && active.id != original.id && active.category == name }
            ) { name -> scope.launch { strip.animateScrollToItem(cards.indexOfFirst { it.section == name }.coerceAtLeast(0)) } }
            LazyRow(
                state = strip, contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(cards, key = { it.key }) { card(it.look, Modifier.animateItem().size(76.dp, 96.dp)) }
            }
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun LookCard(
    look: LookPreset,
    thumbnail: Bitmap?,
    selected: Boolean,
    liked: Boolean,
    modifier: Modifier,
    onLongClick: (() -> Unit)?,
    onClick: () -> Unit
) {
    val round by animateDpAsState(if (selected) 24.dp else 16.dp, editorSpring<Dp>(), label = "lookCorner")
    val ring by animateColorAsState(if (selected) EditorAccent else EditorHairline, label = "lookRing")
    val shape = RoundedCornerShape(round)
    Box(
        modifier.oneUiClickable(pressedScale = 0.93f, onLongClick = onLongClick, onClick = onClick)
            .semantics(mergeDescendants = true) { role = Role.Button; stateDescription = if (selected) "Selected" else "Not selected" }
            .clip(shape).background(EditorCardBg).border(if (selected) 2.5.dp else 1.dp, ring, shape)
    ) {
        if (thumbnail != null) Image(
            remember(thumbnail) { thumbnail.asImageBitmap() }, null, Modifier.matchParentSize(), contentScale = ContentScale.Crop
        )
        Box(
            Modifier.matchParentSize().background(
                Brush.verticalGradient(0.5f to Color.Transparent, 1f to Color.Black.copy(alpha = 0.72f))
            )
        )
        if (liked) Icon(
            Icons.Rounded.Favorite, null, tint = Color(0xFFFF6B8A), modifier = Modifier.align(Alignment.TopEnd).padding(7.dp).size(12.dp)
        )
        Text(
            look.label, color = if (selected) EditorAccent else Color.White, fontSize = 11.sp, lineHeight = 13.sp, maxLines = 2,
            textAlign = TextAlign.Center, fontWeight = if (selected) FontWeight.Bold else FontWeight.SemiBold,
            overflow = TextOverflow.Ellipsis, modifier = Modifier.align(Alignment.BottomCenter).padding(horizontal = 5.dp, vertical = 8.dp)
        )
    }
}
