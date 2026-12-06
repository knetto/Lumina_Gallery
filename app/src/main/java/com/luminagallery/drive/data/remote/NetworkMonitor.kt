package com.luminagallery.drive.data.remote

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import com.luminagallery.drive.domain.model.NetworkState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Monitors active network state via Android ConnectivityManager so the app can:
 *  - Enable full-resolution `index ± 1` pre-fetching & high-DPI thumbnails on unmetered Wi-Fi.
 *  - Restrict full-res loads strictly to on-demand and lower thumbnail size on metered cellular.
 */
class NetworkMonitor(context: Context) {

    private val connectivityManager =
        context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager

    private val _networkState = MutableStateFlow(computeCurrentState())
    val networkState: StateFlow<NetworkState> = _networkState.asStateFlow()

    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            _networkState.value = computeCurrentState()
        }

        override fun onLost(network: Network) {
            _networkState.value = computeCurrentState()
        }

        override fun onCapabilitiesChanged(
            network: Network,
            networkCapabilities: NetworkCapabilities
        ) {
            _networkState.value = computeCurrentState()
        }
    }

    init {
        runCatching {
            connectivityManager.registerDefaultNetworkCallback(networkCallback)
        }
    }

    fun isOnUnmeteredWifi(): Boolean = refreshNow().isUnmeteredWifi

    fun isOnline(): Boolean = refreshNow().isOnline

    /** Synchronously refreshes & returns the current network state (useful during screen-off Wi-Fi/VPN blips). */
    fun refreshNow(): NetworkState {
        val fresh = computeCurrentState()
        _networkState.value = fresh
        return fresh
    }

    /** Returns `true` when an active VPN tunnel wraps the default network (important for WorkManager constraints). */
    fun isVpnActive(): Boolean {
        val activeNetwork = connectivityManager.activeNetwork ?: return false
        val capabilities = connectivityManager.getNetworkCapabilities(activeNetwork) ?: return false
        return capabilities.hasTransport(NetworkCapabilities.TRANSPORT_VPN)
    }

    private fun computeCurrentState(): NetworkState {
        val activeNetwork = connectivityManager.activeNetwork ?: return NetworkState(
            isOnline = false,
            isUnmeteredWifi = false
        )
        val capabilities = connectivityManager.getNetworkCapabilities(activeNetwork)
            ?: return NetworkState(isOnline = false, isUnmeteredWifi = false)

        val hasInternet = capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
            capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
        val isNotMetered =
            capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) &&
                !connectivityManager.isActiveNetworkMetered
        val isWifiOrEthernet = capabilities.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ||
            capabilities.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)

        // When a VPN tunnel is active on Android, the active VPN NetworkCapabilities sometimes omits
        // TRANSPORT_WIFI or NET_CAPABILITY_NOT_METERED even while connected to home Wi-Fi. Inspect
        // underlying non-VPN networks so overnight Wi-Fi + VPN scans never falsely abort!
        val vpnOverUnmeteredWifi = if (hasInternet && !isWifiOrEthernet &&
            capabilities.hasTransport(NetworkCapabilities.TRANSPORT_VPN)
        ) {
            runCatching {
                @Suppress("DEPRECATION")
                connectivityManager.allNetworks.any { net ->
                    if (net == activeNetwork) return@any false
                    val caps = connectivityManager.getNetworkCapabilities(net) ?: return@any false
                    !caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN) &&
                        caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
                        (caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ||
                            caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)) &&
                        caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
                }
            }.getOrDefault(false)
        } else {
            false
        }

        return NetworkState(
            isOnline = hasInternet,
            isUnmeteredWifi = hasInternet && (
                isNotMetered ||
                    (isWifiOrEthernet && !connectivityManager.isActiveNetworkMetered) ||
                    vpnOverUnmeteredWifi
                )
        )
    }
}
