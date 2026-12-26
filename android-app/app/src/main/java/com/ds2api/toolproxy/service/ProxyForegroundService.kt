package com.ds2api.toolproxy.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import com.ds2api.toolproxy.R
import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.config.LogBus
import com.ds2api.toolproxy.server.LocalProxyServer
import com.ds2api.toolproxy.ui.MainActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

class ProxyForegroundService : Service() {

    companion object {
        const val CHANNEL_ID = "ds2api_tool_proxy_service"
        const val NOTIFICATION_ID = 1001

        const val ACTION_START = "com.ds2api.toolproxy.action.START"
        const val ACTION_STOP = "com.ds2api.toolproxy.action.STOP"
        const val ACTION_RESTART = "com.ds2api.toolproxy.action.RESTART"

        fun startService(context: Context) {
            val intent = Intent(context, ProxyForegroundService::class.java).apply { action = ACTION_START }
            context.startForegroundService(intent)
        }

        fun restartService(context: Context) {
            val intent = Intent(context, ProxyForegroundService::class.java).apply { action = ACTION_RESTART }
            context.startForegroundService(intent)
        }

        fun stopService(context: Context) {
            val intent = Intent(context, ProxyForegroundService::class.java).apply { action = ACTION_STOP }
            context.startService(intent)
        }
    }

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var proxyServer: LocalProxyServer? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null

    override fun onCreate() {
        super.onCreate()
        ConfigManager.init(applicationContext.filesDir)
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopProxyInternal()
                ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_RESTART -> {
                val fgType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
                } else 0
                ServiceCompat.startForeground(
                    this,
                    NOTIFICATION_ID,
                    buildNotification(),
                    fgType,
                )
                serviceScope.launch {
                    stopProxyInternal()
                    startProxyInternal()
                    updateNotification()
                }
            }
            else -> {
                val fgType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
                } else 0
                ServiceCompat.startForeground(
                    this,
                    NOTIFICATION_ID,
                    buildNotification(),
                    fgType,
                )
                serviceScope.launch {
                    startProxyInternal()
                    updateNotification()
                }
            }
        }
        return START_STICKY
    }

    private fun startProxyInternal() {
        acquireLocks()
        if (proxyServer == null) {
            proxyServer = LocalProxyServer(
                adminHtmlProvider = { readAdminHtml() },
                onRestartRequested = {
                    serviceScope.launch {
                        kotlinx.coroutines.delay(150)
                        stopProxyInternal()
                        startProxyInternal()
                        updateNotification()
                    }
                },
                onStopRequested = {
                    serviceScope.launch {
                        kotlinx.coroutines.delay(150)
                        stopService(this@ProxyForegroundService)
                    }
                },
            )
        }
        try {
            proxyServer?.start()
        } catch (e: Exception) {
            LogBus.log("[Server Start Error] ${e.message}")
        }
    }

    private fun stopProxyInternal() {
        try {
            proxyServer?.stop()
        } catch (_: Exception) {
        }
        releaseLocks()
    }

    private fun readAdminHtml(): String {
        return try {
            assets.open("admin.html").bufferedReader(Charsets.UTF_8).use { it.readText() }
        } catch (e: Exception) {
            "<html><body style='background:#0f172a;color:#f8fafc;padding:20px;'><h2>Admin UI load error: ${e.message}</h2></body></html>"
        }
    }

    private fun acquireLocks() {
        try {
            if (wakeLock == null) {
                val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "ToolProxy::ProxyWakeLock").apply {
                    setReferenceCounted(false)
                }
            }
            if (wakeLock?.isHeld == false) {
                wakeLock?.acquire(12 * 60 * 60 * 1000L)
            }
        } catch (_: Exception) {
        }

        try {
            if (wifiLock == null) {
                val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
                val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    WifiManager.WIFI_MODE_FULL_LOW_LATENCY
                } else {
                    @Suppress("DEPRECATION")
                    WifiManager.WIFI_MODE_FULL_HIGH_PERF
                }
                wifiLock = wm.createWifiLock(mode, "ToolProxy::WifiLock").apply {
                    setReferenceCounted(false)
                }
            }
            if (wifiLock?.isHeld == false) {
                wifiLock?.acquire()
            }
        } catch (_: Exception) {
        }
    }

    private fun releaseLocks() {
        try {
            if (wakeLock?.isHeld == true) wakeLock?.release()
        } catch (_: Exception) {
        }
        try {
            if (wifiLock?.isHeld == true) wifiLock?.release()
        } catch (_: Exception) {
        }
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.notification_channel_name),
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = getString(R.string.notification_channel_desc)
            setShowBadge(false)
        }
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(channel)
    }

    private fun updateNotification() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIFICATION_ID, buildNotification())
    }

    private fun buildNotification(): Notification {
        val cfg = ConfigManager.config
        val lanIps = ConfigManager.getLocalIpAddresses()
        val lanHint = lanIps.firstOrNull()?.let { " · LAN $it:${cfg.proxyPort}" } ?: ""
        val statusTxt = if (ConfigManager.isServerRunning) {
            "监听 127.0.0.1:${cfg.proxyPort}$lanHint"
        } else {
            "正在准备本地端口 ${cfg.proxyPort}..."
        }

        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, ProxyForegroundService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val restartIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, ProxyForegroundService::class.java).apply { action = ACTION_RESTART },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_proxy)
            .setContentTitle("DeepSeek Tool Proxy 运行中")
            .setContentText(statusTxt)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openIntent)
            .addAction(0, "控制台", openIntent)
            .addAction(0, "重启", restartIntent)
            .addAction(0, "停止", stopIntent)
            .build()
    }

    override fun onDestroy() {
        stopProxyInternal()
        serviceScope.cancel()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
