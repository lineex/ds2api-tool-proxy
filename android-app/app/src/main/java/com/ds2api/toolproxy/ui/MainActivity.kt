package com.ds2api.toolproxy.ui

import android.Manifest
import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import android.webkit.JavascriptInterface
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.service.ProxyForegroundService
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.net.InetSocketAddress
import java.net.Socket

class MainActivity : AppCompatActivity() {

    private lateinit var webView: WebView
    private val uiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    private val requestNotificationPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (!granted) {
            Toast.makeText(this, "建议允许通知权限，以便代理在后台稳定常驻", Toast.LENGTH_LONG).show()
        }
        startProxyAndLoadConsole()
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ConfigManager.init(applicationContext.filesDir)

        webView = WebView(this).apply {
            setBackgroundColor(Color.parseColor("#0F172A"))
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.databaseEnabled = true
            settings.cacheMode = WebSettings.LOAD_NO_CACHE
            settings.mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
            addJavascriptInterface(AndroidBridge(), "AndroidBridge")
            webChromeClient = WebChromeClient()
            webViewClient = object : WebViewClient() {
                override fun onReceivedError(
                    view: WebView?,
                    request: WebResourceRequest?,
                    error: WebResourceError?,
                ) {
                    if (request?.isForMainFrame == true) {
                        uiScope.launch {
                            delay(400)
                            loadConsoleWhenReady()
                        }
                    }
                }
            }
        }
        setContentView(webView)

        onBackPressedDispatcher.addCallback(
            this,
            object : OnBackPressedCallback(true) {
                override fun handleOnBackPressed() {
                    if (webView.canGoBack()) {
                        webView.goBack()
                    } else {
                        // Minimize so proxy stays running in background notification
                        moveTaskToBack(true)
                    }
                }
            },
        )

        ensurePermissionAndStart()
    }

    private fun ensurePermissionAndStart() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val granted = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.POST_NOTIFICATIONS,
            ) == PackageManager.PERMISSION_GRANTED
            if (!granted) {
                requestNotificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
                return
            }
        }
        startProxyAndLoadConsole()
    }

    private fun startProxyAndLoadConsole() {
        ProxyForegroundService.startService(applicationContext)
        loadConsoleWhenReady()
    }

    private fun loadConsoleWhenReady() {
        val port = ConfigManager.config.proxyPort
        uiScope.launch {
            val ready = withContext(Dispatchers.IO) {
                for (attempt in 0 until 25) {
                    if (ConfigManager.isServerRunning && canConnectLocal(port)) {
                        return@withContext true
                    }
                    delay(120)
                }
                canConnectLocal(port)
            }
            if (ready) {
                webView.loadUrl("http://127.0.0.1:$port/admin")
            } else {
                // Fallback direct asset render if server port failed to bind
                val html = try {
                    assets.open("admin.html").bufferedReader(Charsets.UTF_8).use { it.readText() }
                } catch (_: Exception) {
                    "<html><body style='background:#0f172a;color:#f8fafc;padding:24px;'><h3>正在启动服务，请稍候...</h3></body></html>"
                }
                webView.loadDataWithBaseURL("http://127.0.0.1:$port/", html, "text/html", "UTF-8", null)
            }
        }
    }

    private fun canConnectLocal(port: Int): Boolean {
        return try {
            Socket().use { sock ->
                sock.connect(InetSocketAddress("127.0.0.1", port), 150)
                true
            }
        } catch (_: Exception) {
            false
        }
    }

    override fun onDestroy() {
        uiScope.cancel()
        webView.destroy()
        super.onDestroy()
    }

    inner class AndroidBridge {
        @JavascriptInterface
        fun isAndroidApp(): Boolean = true

        @JavascriptInterface
        fun startOrRestartService() {
            ProxyForegroundService.restartService(applicationContext)
            uiScope.launch {
                delay(500)
                loadConsoleWhenReady()
            }
        }

        @JavascriptInterface
        fun stopServiceAndExit() {
            ProxyForegroundService.stopService(applicationContext)
            runOnUiThread {
                finishAndRemoveTask()
            }
        }

        @JavascriptInterface
        fun isIgnoringBatteryOptimizations(): Boolean {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            return pm.isIgnoringBatteryOptimizations(packageName)
        }

        @JavascriptInterface
        fun requestIgnoreBatteryOptimizations() {
            runOnUiThread {
                val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
                if (pm.isIgnoringBatteryOptimizations(packageName)) {
                    Toast.makeText(this@MainActivity, "已开启后台无限制运行权限", Toast.LENGTH_SHORT).show()
                    return@runOnUiThread
                }
                try {
                    val intent = Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS).apply {
                        data = Uri.parse("package:$packageName")
                    }
                    startActivity(intent)
                } catch (_: Exception) {
                    try {
                        startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
                    } catch (_: Exception) {
                        Toast.makeText(this@MainActivity, "请在系统设置中将本应用设为电池不受限制", Toast.LENGTH_LONG).show()
                    }
                }
            }
        }

        @JavascriptInterface
        fun copyText(text: String) {
            runOnUiThread {
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("ToolProxy", text))
                Toast.makeText(this@MainActivity, "已复制: $text", Toast.LENGTH_SHORT).show()
            }
        }
    }
}
