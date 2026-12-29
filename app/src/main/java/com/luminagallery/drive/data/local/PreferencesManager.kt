package com.luminagallery.drive.data.local

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.luminagallery.drive.domain.model.AlbumSortMode
import com.luminagallery.drive.domain.model.MainTab
import com.luminagallery.drive.domain.model.ThemeMode
import com.luminagallery.drive.domain.model.UserPreferences
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

private val Context.galleryDataStore: DataStore<Preferences> by preferencesDataStore(
    name = "lumina_gallery_preferences"
)

class PreferencesManager(private val context: Context) {

    @Volatile
    var latestPreferences: UserPreferences = UserPreferences()
        private set

    val preferencesFlow: Flow<UserPreferences> = context.galleryDataStore.data.map { prefs ->
        val themeName = prefs[KEY_THEME_MODE] ?: ThemeMode.AMOLED_BLACK.name
        val themeMode = runCatching { ThemeMode.valueOf(themeName) }
            .getOrDefault(ThemeMode.AMOLED_BLACK)

        val sortName = prefs[KEY_ALBUM_SORT_MODE] ?: AlbumSortMode.CUSTOM.name
        val sortMode = runCatching { AlbumSortMode.valueOf(sortName) }
            .getOrDefault(AlbumSortMode.CUSTOM)

        val tabName = prefs[KEY_DEFAULT_START_TAB] ?: MainTab.ALBUMS.name
        val startTab = runCatching { MainTab.valueOf(tabName) }
            .getOrDefault(MainTab.ALBUMS)

        UserPreferences(
            maxCacheSizeMb = (prefs[KEY_MAX_CACHE_MB] ?: DEFAULT_CACHE_MB).coerceIn(250, 2048),
            themeMode = themeMode,
            dynamicColor = prefs[KEY_DYNAMIC_COLOR] ?: true,
            gridColumns = (prefs[KEY_GRID_COLUMNS] ?: DEFAULT_GRID_COLUMNS).coerceIn(MIN_PHOTO_GRID_COLUMNS, MAX_PHOTO_GRID_COLUMNS),
            albumGridColumns = (prefs[KEY_ALBUM_GRID_COLUMNS] ?: DEFAULT_ALBUM_GRID_COLUMNS).coerceIn(MIN_ALBUM_GRID_COLUMNS, MAX_ALBUM_GRID_COLUMNS),
            backgroundSyncEnabled = prefs[KEY_BACKGROUND_SYNC] ?: false,
            albumSortMode = sortMode,
            defaultStartTab = startTab,
            showDayLocationHeaders = prefs[KEY_SHOW_DAY_LOCATIONS] ?: true,
            showAlbumSidebarDefault = prefs[KEY_SHOW_ALBUM_SIDEBAR] ?: true,
            showCloudBadges = prefs[KEY_SHOW_CLOUD_BADGES] ?: true,
            autoPlayVideos = prefs[KEY_AUTO_PLAY_VIDEOS] ?: true,
            startVideosMuted = prefs[KEY_START_VIDEOS_MUTED] ?: false,
            loopVideos = prefs[KEY_LOOP_VIDEOS] ?: false,
            showViewerFilmstrip = prefs[KEY_SHOW_VIEWER_FILMSTRIP] ?: true,
            maxViewerBrightness = prefs[KEY_MAX_VIEWER_BRIGHTNESS] ?: false,
            keepScreenOnViewer = prefs[KEY_KEEP_SCREEN_ON_VIEWER] ?: true,
            swipeDownToDismiss = prefs[KEY_SWIPE_DOWN_DISMISS] ?: true,
            prefetchAdjacentMedia = prefs[KEY_PREFETCH_ADJACENT] ?: true,
            wifiOnlyHighRes = prefs[KEY_WIFI_ONLY_HIGH_RES] ?: true,
            externalGalleryPackage = prefs[KEY_EXTERNAL_GALLERY_PACKAGE].orEmpty(),
            externalGalleryLabel = prefs[KEY_EXTERNAL_GALLERY_LABEL].orEmpty(),
            autoCheckUpdates = prefs[KEY_AUTO_CHECK_UPDATES] ?: true,
            stripLocationOnShare = true,
            lockHiddenAlbums = prefs[KEY_LOCK_HIDDEN_ALBUMS] ?: false,
            skipYoungChildrenInPeople = prefs[KEY_SKIP_YOUNG_CHILDREN_IN_PEOPLE] ?: false,
            enabledPetSpecies = decodeEnabledPetSpecies(prefs[KEY_ENABLED_PET_SPECIES]),
            // Auto-managed optimal AI pipeline: always enable Qwen (charging-only thermal guard)
            // and LVFace-S verifier on eligible hardware so upgraders never stay stuck on stale toggles.
            qwenSceneReasoningEnabled = true,
            qwenChargingOnly = true,
            adaFaceEnabled = prefs[KEY_ADAFACE_ENABLED],
            lvFaceVerifierEnabled = true,
            developerAiDiagnostics = prefs[KEY_DEVELOPER_AI_DIAGNOSTICS] ?: false,
            developerAiLiveMonitor = prefs[KEY_DEVELOPER_AI_LIVE_MONITOR] ?: false
        ).also { latestPreferences = it }
    }

    suspend fun getCurrentPreferences(): UserPreferences = preferencesFlow.first()

    suspend fun setMaxCacheSizeMb(sizeMb: Int) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_MAX_CACHE_MB] = sizeMb.coerceIn(250, 2048)
        }
    }

    suspend fun setThemeMode(mode: ThemeMode) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_THEME_MODE] = mode.name
        }
    }

    suspend fun setDynamicColor(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_DYNAMIC_COLOR] = enabled
        }
    }

    suspend fun setGridColumns(columns: Int) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_GRID_COLUMNS] = columns.coerceIn(MIN_PHOTO_GRID_COLUMNS, MAX_PHOTO_GRID_COLUMNS)
        }
    }

    suspend fun setAlbumGridColumns(columns: Int) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_ALBUM_GRID_COLUMNS] = columns.coerceIn(MIN_ALBUM_GRID_COLUMNS, MAX_ALBUM_GRID_COLUMNS)
        }
    }

    suspend fun setBackgroundSyncEnabled(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_BACKGROUND_SYNC] = enabled
        }
    }

    suspend fun setAlbumSortMode(mode: AlbumSortMode) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_ALBUM_SORT_MODE] = mode.name
        }
    }

    suspend fun setDefaultStartTab(tab: MainTab) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_DEFAULT_START_TAB] = tab.name
        }
    }

    suspend fun setShowDayLocationHeaders(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_SHOW_DAY_LOCATIONS] = enabled
        }
    }

    suspend fun setShowAlbumSidebarDefault(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_SHOW_ALBUM_SIDEBAR] = enabled
        }
    }

    suspend fun setShowCloudBadges(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_SHOW_CLOUD_BADGES] = enabled
        }
    }

    suspend fun setAutoPlayVideos(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_AUTO_PLAY_VIDEOS] = enabled
        }
    }

    suspend fun setStartVideosMuted(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_START_VIDEOS_MUTED] = enabled
        }
    }

    suspend fun setLoopVideos(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_LOOP_VIDEOS] = enabled
        }
    }

    suspend fun setShowViewerFilmstrip(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_SHOW_VIEWER_FILMSTRIP] = enabled
        }
    }

    suspend fun setMaxViewerBrightness(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_MAX_VIEWER_BRIGHTNESS] = enabled
        }
    }

    suspend fun setKeepScreenOnViewer(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_KEEP_SCREEN_ON_VIEWER] = enabled
        }
    }

    suspend fun setSwipeDownToDismiss(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_SWIPE_DOWN_DISMISS] = enabled
        }
    }

    suspend fun setPrefetchAdjacentMedia(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_PREFETCH_ADJACENT] = enabled
        }
    }

    suspend fun setWifiOnlyHighRes(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_WIFI_ONLY_HIGH_RES] = enabled
        }
    }

    suspend fun setExternalGallery(packageName: String, label: String) {
        context.galleryDataStore.edit { prefs ->
            if (packageName.isBlank()) {
                prefs.remove(KEY_EXTERNAL_GALLERY_PACKAGE)
                prefs.remove(KEY_EXTERNAL_GALLERY_LABEL)
            } else {
                prefs[KEY_EXTERNAL_GALLERY_PACKAGE] = packageName.trim()
                prefs[KEY_EXTERNAL_GALLERY_LABEL] = label.trim()
            }
        }
    }

    suspend fun setAutoCheckUpdates(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_AUTO_CHECK_UPDATES] = enabled
        }
    }

    suspend fun setStripLocationOnShare(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_STRIP_LOCATION_ON_SHARE] = enabled
        }
    }

    suspend fun setLockHiddenAlbums(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_LOCK_HIDDEN_ALBUMS] = enabled
        }
    }

    suspend fun setSkipYoungChildrenInPeople(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_SKIP_YOUNG_CHILDREN_IN_PEOPLE] = enabled
        }
    }

    suspend fun setAdaFaceEnabled(enabled: Boolean?) {
        context.galleryDataStore.edit {
            if (enabled == null) it.remove(KEY_ADAFACE_ENABLED) else it[KEY_ADAFACE_ENABLED] = enabled
        }
    }

    suspend fun setLvFaceVerifierEnabled(enabled: Boolean) {
        context.galleryDataStore.edit { it[KEY_LVFACE_VERIFIER_ENABLED] = enabled }
    }

    suspend fun setDeveloperAiDiagnostics(enabled: Boolean) {
        context.galleryDataStore.edit { it[KEY_DEVELOPER_AI_DIAGNOSTICS] = enabled }
    }

    suspend fun setDeveloperAiLiveMonitor(enabled: Boolean) {
        context.galleryDataStore.edit { it[KEY_DEVELOPER_AI_LIVE_MONITOR] = enabled }
    }

    suspend fun setQwenSceneReasoningEnabled(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_QWEN_SCENE_REASONING_ENABLED] = enabled
        }
    }

    suspend fun setQwenChargingOnly(enabled: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_QWEN_CHARGING_ONLY] = enabled
        }
    }

    suspend fun getDismissedUpdateSha(): String =
        context.galleryDataStore.data.map { it[KEY_DISMISSED_UPDATE_SHA].orEmpty() }.first()

    suspend fun setDismissedUpdateSha(commitSha: String) {
        context.galleryDataStore.edit { prefs ->
            if (commitSha.isBlank()) {
                prefs.remove(KEY_DISMISSED_UPDATE_SHA)
            } else {
                prefs[KEY_DISMISSED_UPDATE_SHA] = commitSha.trim()
            }
        }
    }

    suspend fun getLastUpdateCheckEpochMs(): Long =
        context.galleryDataStore.data.map { it[KEY_LAST_UPDATE_CHECK_MS] ?: 0L }.first()

    suspend fun setLastUpdateCheckEpochMs(epochMs: Long) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_LAST_UPDATE_CHECK_MS] = epochMs
        }
    }

    val recentSearchesFlow: Flow<List<String>> = context.galleryDataStore.data.map { prefs ->
        val raw = prefs[KEY_RECENT_SEARCHES].orEmpty()
        if (raw.isBlank()) emptyList() else raw.split("\n").map { it.trim() }.filter { it.isNotEmpty() }
    }

    suspend fun addRecentSearch(query: String) {
        val clean = query.trim().replace("\n", " ")
        if (clean.length < 2) return
        context.galleryDataStore.edit { prefs ->
            val current = prefs[KEY_RECENT_SEARCHES].orEmpty()
                .split("\n")
                .map { it.trim() }
                .filter { it.isNotEmpty() && !it.equals(clean, ignoreCase = true) }
            val updated = (listOf(clean) + current).take(8)
            prefs[KEY_RECENT_SEARCHES] = updated.joinToString("\n")
        }
    }

    suspend fun removeRecentSearch(query: String) {
        context.galleryDataStore.edit { prefs ->
            val updated = prefs[KEY_RECENT_SEARCHES].orEmpty()
                .split("\n")
                .map { it.trim() }
                .filter { it.isNotEmpty() && !it.equals(query, ignoreCase = true) }
            prefs[KEY_RECENT_SEARCHES] = updated.joinToString("\n")
        }
    }

    suspend fun clearRecentSearches() {
        context.galleryDataStore.edit { prefs ->
            prefs.remove(KEY_RECENT_SEARCHES)
        }
    }

    /**
     * Atomically applies settings restored from Google Drive `appDataFolder` while keeping
     * device-local settings (like Samsung/Xiaomi external gallery package) untouched.
     */
    suspend fun applyCloudSyncedPreferences(synced: UserPreferences) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_MAX_CACHE_MB] = synced.maxCacheSizeMb.coerceIn(250, 2048)
            prefs[KEY_THEME_MODE] = synced.themeMode.name
            prefs[KEY_DYNAMIC_COLOR] = synced.dynamicColor
            prefs[KEY_GRID_COLUMNS] = synced.gridColumns.coerceIn(MIN_PHOTO_GRID_COLUMNS, MAX_PHOTO_GRID_COLUMNS)
            prefs[KEY_ALBUM_GRID_COLUMNS] = synced.albumGridColumns.coerceIn(MIN_ALBUM_GRID_COLUMNS, MAX_ALBUM_GRID_COLUMNS)
            prefs[KEY_BACKGROUND_SYNC] = synced.backgroundSyncEnabled
            prefs[KEY_ALBUM_SORT_MODE] = synced.albumSortMode.name
            prefs[KEY_DEFAULT_START_TAB] = synced.defaultStartTab.name
            prefs[KEY_SHOW_DAY_LOCATIONS] = synced.showDayLocationHeaders
            prefs[KEY_SHOW_ALBUM_SIDEBAR] = synced.showAlbumSidebarDefault
            prefs[KEY_SHOW_CLOUD_BADGES] = synced.showCloudBadges
            prefs[KEY_AUTO_PLAY_VIDEOS] = synced.autoPlayVideos
            prefs[KEY_START_VIDEOS_MUTED] = synced.startVideosMuted
            prefs[KEY_LOOP_VIDEOS] = synced.loopVideos
            prefs[KEY_SHOW_VIEWER_FILMSTRIP] = synced.showViewerFilmstrip
            prefs[KEY_MAX_VIEWER_BRIGHTNESS] = synced.maxViewerBrightness
            prefs[KEY_KEEP_SCREEN_ON_VIEWER] = synced.keepScreenOnViewer
            prefs[KEY_SWIPE_DOWN_DISMISS] = synced.swipeDownToDismiss
            prefs[KEY_PREFETCH_ADJACENT] = synced.prefetchAdjacentMedia
            prefs[KEY_WIFI_ONLY_HIGH_RES] = synced.wifiOnlyHighRes
            prefs[KEY_AUTO_CHECK_UPDATES] = synced.autoCheckUpdates
            prefs[KEY_STRIP_LOCATION_ON_SHARE] = true
            prefs[KEY_LOCK_HIDDEN_ALBUMS] = synced.lockHiddenAlbums
            prefs[KEY_SKIP_YOUNG_CHILDREN_IN_PEOPLE] = synced.skipYoungChildrenInPeople
            prefs[KEY_ENABLED_PET_SPECIES] = encodeEnabledPetSpecies(synced.enabledPetSpecies)
        }
    }

    suspend fun setEnabledPetSpecies(enabled: Set<String>) {
        val sanitized = enabled.filterTo(LinkedHashSet()) { it in UserPreferences.ALL_PET_SPECIES }
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_ENABLED_PET_SPECIES] = encodeEnabledPetSpecies(sanitized)
        }
    }

    suspend fun setPetSpeciesEnabled(entityKind: String, enabled: Boolean) {
        if (entityKind !in UserPreferences.ALL_PET_SPECIES) return
        context.galleryDataStore.edit { prefs ->
            val current = decodeEnabledPetSpecies(prefs[KEY_ENABLED_PET_SPECIES]).toMutableSet()
            if (enabled) current.add(entityKind) else current.remove(entityKind)
            prefs[KEY_ENABLED_PET_SPECIES] = encodeEnabledPetSpecies(current)
        }
    }

    suspend fun getLastCloudProfileSyncMs(): Long =
        context.galleryDataStore.data.map { it[KEY_LAST_CLOUD_PROFILE_SYNC_MS] ?: 0L }.first()

    suspend fun setLastCloudProfileSyncMs(epochMs: Long) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_LAST_CLOUD_PROFILE_SYNC_MS] = epochMs
        }
    }

    suspend fun getPendingLocalCloudRulesJson(): String =
        context.galleryDataStore.data.map { it[KEY_PENDING_LOCAL_CLOUD_RULES].orEmpty() }.first()

    suspend fun setPendingLocalCloudRulesJson(rawJson: String) {
        context.galleryDataStore.edit { prefs ->
            if (rawJson.isBlank()) {
                prefs.remove(KEY_PENDING_LOCAL_CLOUD_RULES)
            } else {
                prefs[KEY_PENDING_LOCAL_CLOUD_RULES] = rawJson
            }
        }
    }

    suspend fun getCloudProfileDirty(): Boolean =
        context.galleryDataStore.data.map { it[KEY_CLOUD_PROFILE_DIRTY] ?: false }.first()

    suspend fun setCloudProfileDirty(dirty: Boolean) {
        context.galleryDataStore.edit { prefs ->
            prefs[KEY_CLOUD_PROFILE_DIRTY] = dirty
        }
    }

    val copiedEditorRecipeJsonFlow: Flow<String> =
        context.galleryDataStore.data.map { it[KEY_COPIED_EDITOR_RECIPE_JSON].orEmpty() }

    suspend fun setCopiedEditorRecipeJson(rawJson: String) {
        context.galleryDataStore.edit { prefs ->
            if (rawJson.isBlank()) {
                prefs.remove(KEY_COPIED_EDITOR_RECIPE_JSON)
            } else {
                prefs[KEY_COPIED_EDITOR_RECIPE_JSON] = rawJson
            }
        }
    }

    /** Looks the user marked with a heart, newest last. */
    val favoriteEditorLooksFlow: Flow<List<String>> =
        context.galleryDataStore.data.map { prefs ->
            prefs[KEY_FAVORITE_EDITOR_LOOKS].orEmpty().split(',').filter { it.isNotBlank() }
        }

    suspend fun toggleFavoriteEditorLook(id: String) {
        context.galleryDataStore.edit { prefs ->
            val now = prefs[KEY_FAVORITE_EDITOR_LOOKS].orEmpty().split(',').filter { it.isNotBlank() }
            prefs[KEY_FAVORITE_EDITOR_LOOKS] = (if (id in now) now - id else now + id).joinToString(",")
        }
    }

    val customEditorPresetsJsonFlow: Flow<String> =
        context.galleryDataStore.data.map { it[KEY_CUSTOM_EDITOR_PRESETS_JSON].orEmpty() }

    suspend fun setCustomEditorPresetsJson(rawJson: String) {
        context.galleryDataStore.edit { prefs ->
            if (rawJson.isBlank()) {
                prefs.remove(KEY_CUSTOM_EDITOR_PRESETS_JSON)
            } else {
                prefs[KEY_CUSTOM_EDITOR_PRESETS_JSON] = rawJson
            }
        }
    }

    companion object {
        const val DEFAULT_CACHE_MB = 500
        const val DEFAULT_GRID_COLUMNS = 4
        const val MIN_PHOTO_GRID_COLUMNS = 1
        const val MAX_PHOTO_GRID_COLUMNS = 6
        const val DEFAULT_ALBUM_GRID_COLUMNS = 3
        const val MIN_ALBUM_GRID_COLUMNS = 2
        const val MAX_ALBUM_GRID_COLUMNS = 5

        /**
         * Encodes a set of enabled pet `entityKind` constants to a stable CSV string.
         * An explicitly empty set encodes as `""` (distinct from a missing/null preference,
         * which restores [UserPreferences.DEFAULT_ENABLED_PET_SPECIES]).
         */
        fun encodeEnabledPetSpecies(enabled: Set<String>): String =
            UserPreferences.ALL_PET_SPECIES
                .filter { it in enabled }
                .joinToString(",")

        /**
         * Decodes a persisted CSV string into enabled pet `entityKind` constants:
         * - `null` (never customized yet) -> [UserPreferences.DEFAULT_ENABLED_PET_SPECIES]
         * - `""` / blank (user explicitly disabled all pets) -> `emptySet()`
         */
        fun decodeEnabledPetSpecies(raw: String?): Set<String> {
            if (raw == null) return UserPreferences.DEFAULT_ENABLED_PET_SPECIES
            if (raw.isBlank()) return emptySet()
            val out = LinkedHashSet<String>()
            for (token in raw.split(',')) {
                val clean = token.trim()
                if (clean in UserPreferences.ALL_PET_SPECIES) out.add(clean)
            }
            return out
        }

        private val KEY_MAX_CACHE_MB = intPreferencesKey("max_cache_mb")
        private val KEY_THEME_MODE = stringPreferencesKey("theme_mode")
        private val KEY_DYNAMIC_COLOR = booleanPreferencesKey("dynamic_color")
        private val KEY_GRID_COLUMNS = intPreferencesKey("grid_columns")
        private val KEY_ALBUM_GRID_COLUMNS = intPreferencesKey("album_grid_columns")
        private val KEY_BACKGROUND_SYNC = booleanPreferencesKey("background_sync_enabled")
        private val KEY_ALBUM_SORT_MODE = stringPreferencesKey("album_sort_mode")
        private val KEY_DEFAULT_START_TAB = stringPreferencesKey("default_start_tab")
        private val KEY_SHOW_DAY_LOCATIONS = booleanPreferencesKey("show_day_location_headers")
        private val KEY_SHOW_ALBUM_SIDEBAR = booleanPreferencesKey("show_album_sidebar_default")
        private val KEY_SHOW_CLOUD_BADGES = booleanPreferencesKey("show_cloud_badges")
        private val KEY_AUTO_PLAY_VIDEOS = booleanPreferencesKey("auto_play_videos")
        private val KEY_START_VIDEOS_MUTED = booleanPreferencesKey("start_videos_muted")
        private val KEY_LOOP_VIDEOS = booleanPreferencesKey("loop_videos")
        private val KEY_SHOW_VIEWER_FILMSTRIP = booleanPreferencesKey("show_viewer_filmstrip")
        private val KEY_MAX_VIEWER_BRIGHTNESS = booleanPreferencesKey("max_viewer_brightness")
        private val KEY_KEEP_SCREEN_ON_VIEWER = booleanPreferencesKey("keep_screen_on_viewer")
        private val KEY_SWIPE_DOWN_DISMISS = booleanPreferencesKey("swipe_down_to_dismiss")
        private val KEY_PREFETCH_ADJACENT = booleanPreferencesKey("prefetch_adjacent_media")
        private val KEY_WIFI_ONLY_HIGH_RES = booleanPreferencesKey("wifi_only_high_res")
        private val KEY_EXTERNAL_GALLERY_PACKAGE = stringPreferencesKey("external_gallery_package")
        private val KEY_EXTERNAL_GALLERY_LABEL = stringPreferencesKey("external_gallery_label")
        private val KEY_AUTO_CHECK_UPDATES = booleanPreferencesKey("auto_check_updates")
        private val KEY_STRIP_LOCATION_ON_SHARE = booleanPreferencesKey("strip_location_on_share")
        private val KEY_LOCK_HIDDEN_ALBUMS = booleanPreferencesKey("lock_hidden_albums")
        private val KEY_SKIP_YOUNG_CHILDREN_IN_PEOPLE = booleanPreferencesKey("skip_young_children_in_people")
        private val KEY_ENABLED_PET_SPECIES = stringPreferencesKey("enabled_pet_species_csv")
        private val KEY_QWEN_SCENE_REASONING_ENABLED = booleanPreferencesKey("qwen_scene_reasoning_enabled")
        private val KEY_QWEN_CHARGING_ONLY = booleanPreferencesKey("qwen_charging_only")
        private val KEY_ADAFACE_ENABLED = booleanPreferencesKey("adaface_enabled")
        private val KEY_LVFACE_VERIFIER_ENABLED = booleanPreferencesKey("lvface_verifier_enabled")
        private val KEY_DEVELOPER_AI_DIAGNOSTICS = booleanPreferencesKey("developer_ai_diagnostics")
        private val KEY_DEVELOPER_AI_LIVE_MONITOR = booleanPreferencesKey("developer_ai_live_monitor")
        private val KEY_DISMISSED_UPDATE_SHA = stringPreferencesKey("dismissed_update_sha")
        private val KEY_LAST_UPDATE_CHECK_MS = longPreferencesKey("last_update_check_ms")
        private val KEY_RECENT_SEARCHES = stringPreferencesKey("recent_searches")
        private val KEY_LAST_CLOUD_PROFILE_SYNC_MS = longPreferencesKey("last_cloud_profile_sync_ms")
        private val KEY_PENDING_LOCAL_CLOUD_RULES = stringPreferencesKey("pending_local_cloud_rules")
        private val KEY_CLOUD_PROFILE_DIRTY = booleanPreferencesKey("cloud_profile_dirty")
        private val KEY_COPIED_EDITOR_RECIPE_JSON = stringPreferencesKey("copied_editor_recipe_json")
        private val KEY_FAVORITE_EDITOR_LOOKS = stringPreferencesKey("favorite_editor_looks")
        private val KEY_CUSTOM_EDITOR_PRESETS_JSON = stringPreferencesKey("custom_editor_presets_json")
    }
}
