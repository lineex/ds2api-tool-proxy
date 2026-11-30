package com.ds2api.toolproxy.config

import com.ds2api.toolproxy.model.ProxyConfig
import org.json.JSONObject
import java.io.File
import java.net.Inet4Address
import java.net.NetworkInterface
import java.text.SimpleDateFormat
import java.util.Collections
import java.util.Date
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList

object LogBus {
    private const val MAX_LINES = 300
    private val lines = Collections.synchronizedList(ArrayList<String>())
    private val listeners = CopyOnWriteArrayList<(String) -> Unit>()
    private val timeFmt = SimpleDateFormat("HH:mm:ss", Locale.US)

    fun log(message: String) {
        val stamp = synchronized(timeFmt) { timeFmt.format(Date()) }
        val entry = "[$stamp] $message"
        println(entry)
        synchronized(lines) {
            lines.add(entry)
            while (lines.size > MAX_LINES) {
                lines.removeAt(0)
            }
        }
        for (cb in listeners) {
            try {
                cb(entry)
            } catch (_: Exception) {
            }
        }
    }

    fun getRecentLogs(limit: Int = 150): List<String> {
        synchronized(lines) {
            val from = (lines.size - limit).coerceAtLeast(0)
            return lines.subList(from, lines.size).toList()
        }
    }

    fun clear() {
        synchronized(lines) {
            lines.clear()
        }
    }

    fun addListener(listener: (String) -> Unit) {
        listeners.add(listener)
    }

    fun removeListener(listener: (String) -> Unit) {
        listeners.remove(listener)
    }
}

object ConfigManager {
    private val lock = Any()
    @Volatile
    var config: ProxyConfig = ProxyConfig()
        private set

    @Volatile
    var isServerRunning: Boolean = false

    private var configFile: File? = null

    fun init(filesDir: File) {
        synchronized(lock) {
            val f = File(filesDir, "config.json")
            configFile = f
            if (f.exists()) {
                try {
                    val raw = f.readText(Charsets.UTF_8)
                    val obj = JSONObject(raw)
                    config = ProxyConfig.fromJson(obj)
                } catch (e: Exception) {
                    LogBus.log("[Warning] Failed to parse config.json: ${e.message}")
                    config = ProxyConfig()
                    persistLocked()
                }
            } else {
                config = ProxyConfig()
                persistLocked()
            }
        }
    }

    fun updateConfig(patchJson: JSONObject): ProxyConfig {
        synchronized(lock) {
            config = ProxyConfig.fromJson(patchJson, base = config)
            persistLocked()
            return config
        }
    }

    fun setInMemoryForTests(testConfig: ProxyConfig) {
        synchronized(lock) {
            config = testConfig
        }
    }

    private fun persistLocked() {
        val f = configFile ?: return
        try {
            f.parentFile?.mkdirs()
            val tmp = File(f.parentFile, "${f.name}.tmp")
            tmp.writeText(config.toJsonObject(includeAutoStart = true).toString(2), Charsets.UTF_8)
            if (!tmp.renameTo(f)) {
                f.writeText(config.toJsonObject(includeAutoStart = true).toString(2), Charsets.UTF_8)
                tmp.delete()
            }
        } catch (e: Exception) {
            LogBus.log("[Error] Failed to save config.json: ${e.message}")
        }
    }

    fun getLocalIpAddresses(): List<String> {
        val result = ArrayList<String>()
        try {
            val ifaces = NetworkInterface.getNetworkInterfaces() ?: return result
            while (ifaces.hasMoreElements()) {
                val iface = ifaces.nextElement()
                if (!iface.isUp || iface.isLoopback) continue
                val addrs = iface.inetAddresses
                while (addrs.hasMoreElements()) {
                    val addr = addrs.nextElement()
                    if (addr is Inet4Address && !addr.isLoopbackAddress) {
                        addr.hostAddress?.let { result.add(it) }
                    }
                }
            }
        } catch (_: Exception) {
        }
        return result.distinct()
    }
}
