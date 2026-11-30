package com.ds2api.toolproxy.service

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.config.LogBus

class BootCompletedReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        if (intent?.action != Intent.ACTION_BOOT_COMPLETED) return
        ConfigManager.init(context.applicationContext.filesDir)
        if (ConfigManager.config.autoStart) {
            LogBus.log("[Boot] 检测到开机自启已启用，正在启动后台代理服务...")
            ProxyForegroundService.startService(context.applicationContext)
        }
    }
}
