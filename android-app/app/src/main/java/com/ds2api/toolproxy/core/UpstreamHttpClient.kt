package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.config.LogBus
import com.ds2api.toolproxy.model.shallowCopy
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import okhttp3.ConnectionPool
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.InetSocketAddress
import java.net.Proxy
import java.net.URI
import java.security.SecureRandom
import java.security.cert.X509Certificate
import java.util.concurrent.TimeUnit
import javax.net.ssl.SSLContext
import javax.net.ssl.TrustManager
import javax.net.ssl.X509TrustManager

object UpstreamHttpClient {

    private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
    private val poolLock = Any()

    @Volatile
    private var cachedClient: OkHttpClient? = null
    private var cachedSignature: String = ""

    // ==================== Adaptive Upstream Ceiling Memory ====================

    private data class LearnedLimit(
        val maxInputTokens: Int?,
        val maxBodyBytes: Int?,
        val updatedAtMs: Long,
    )

    private const val LEARNED_LIMIT_TTL_MS = 30 * 60 * 1000L
    private val limitsLock = Any()
    private val learnedLimits = HashMap<Pair<String, String>, LearnedLimit>()

    private fun limitKey(url: String, model: String): Pair<String, String> =
        url.trim().trimEnd('/') to model.trim().lowercase()

    fun getLearnedUpstreamLimits(url: String, model: String): Pair<Int?, Int?> {
        val key = limitKey(url, model)
        val now = System.currentTimeMillis()
        synchronized(limitsLock) {
            val entry = learnedLimits[key] ?: return null to null
            if (now - entry.updatedAtMs > LEARNED_LIMIT_TTL_MS) {
                learnedLimits.remove(key)
                return null to null
            }
            return entry.maxInputTokens to entry.maxBodyBytes
        }
    }

    fun getEffectiveInputCap(url: String, model: String, configuredSoftCap: Int): Pair<Int, Int?> {
        val (learnedToks, learnedBytes) = getLearnedUpstreamLimits(url, model)
        val effToks = if (learnedToks != null && learnedToks > 0) minOf(configuredSoftCap, learnedToks) else configuredSoftCap
        return maxOf(2048, effToks) to learnedBytes
    }

    fun recordUpstreamLimits(
        url: String,
        model: String,
        maxInputTokens: Int? = null,
        maxBodyBytes: Int? = null,
    ) {
        val key = limitKey(url, model)
        synchronized(limitsLock) {
            val prev = learnedLimits[key]
            val mergedToks = when {
                maxInputTokens != null && maxInputTokens >= 1024 ->
                    prev?.maxInputTokens?.let { minOf(it, maxInputTokens) } ?: maxInputTokens
                else -> prev?.maxInputTokens
            }
            val mergedBytes = when {
                maxBodyBytes != null && maxBodyBytes >= 8192 ->
                    prev?.maxBodyBytes?.let { minOf(it, maxBodyBytes) } ?: maxBodyBytes
                else -> prev?.maxBodyBytes
            }
            learnedLimits[key] = LearnedLimit(mergedToks, mergedBytes, System.currentTimeMillis())
        }
    }

    fun clearUpstreamLimits() {
        synchronized(limitsLock) {
            learnedLimits.clear()
        }
    }

    // ==================== Context / Payload Limit Error Detection ====================

    private val CONTEXT_ERROR_KEYWORDS = listOf(
        "max_tokens", "max_completion_tokens", "context length", "context_length",
        "context window", "context_window", "context size", "context_size",
        "context too large", "context_too_large", "context is too", "maximum context",
        "max context", "max_model_len", "completion tokens", "context_length_exceeded",
        "request_too_large", "payload too large", "entity too large", "body too large",
        "request too large", "input too large", "prompt too large", "message too large",
        "too large", "too_large", "too big",
        "prompt is too long", "prompt too long", "input is too long", "input too long",
        "message too long", "messages too long", "content too long", "text too long",
        "too long", "too_long", "too many tokens", "token limit", "tokens exceed",
        "input tokens", "string_above_max_length", "above_max_length",
        "content_length_exceeded", "length_exceeded",
        "exceeds the model", "exceeds maximum", "exceeds max", "exceeds the limit",
        "exceeds limit", "exceeded the maximum",
        "上下文", "过长", "过大", "超长", "超限", "超出最大",
    )

    private val NON_CONTEXT_EXCLUSIONS = listOf(
        "invalid_api_key", "invalid api key", "unauthorized", "insufficient_quota",
        "billing", "rate limit", "rate_limit", "too many requests", "rpm limit", "tpm limit",
    )

    private val BODY_BYTE_HINTS = listOf(
        "payload too large", "entity too large", "request body too large",
        "body too large", "request_too_large", "request too large", "post too large", "请求体过大",
    )

    fun isContextLimitError(statusCode: Int, errBody: String): Boolean {
        if (statusCode == 413) return true
        if (errBody.isEmpty()) return false
        val low = errBody.lowercase()
        val hasStrong = listOf(
            "too large", "too_large", "too long", "too_long", "context", "max_model_len",
            "prompt", "payload", "body too", "entity too", "max_tokens", "上下文", "过长", "过大", "超长", "超限",
        ).any { it in low }
        if (!hasStrong && NON_CONTEXT_EXCLUSIONS.any { it in low }) return false
        return CONTEXT_ERROR_KEYWORDS.any { it in low }
    }

    fun extractNumericContextLimits(errBody: String): Pair<Int?, Int?> {
        if (errBody.isEmpty()) return null to null
        val low = errBody.lowercase()

        Regex("maximum context length is (\\d+) tokens[\\s\\S]*?(\\d+)\\s+in the messages").find(low)?.let { m ->
            return m.groupValues[1].toIntOrNull() to m.groupValues[2].toIntOrNull()
        }
        Regex("(\\d+)\\s*tokens?\\s*>\\s*(\\d+)\\s*(?:maximum|max|limit)").find(low)?.let { m ->
            return m.groupValues[2].toIntOrNull() to m.groupValues[1].toIntOrNull()
        }
        Regex("limit[:\\s]+(\\d+)[\\s,;]+requested[:\\s]+(\\d+)").find(low)?.let { m ->
            return m.groupValues[1].toIntOrNull() to m.groupValues[2].toIntOrNull()
        }
        Regex(
            "(?:prompt|input|message|context)[\\s\\w]{0,20}?\\(?(\\d+)(?:\\s*tokens?)?\\)?\\s*" +
                "(?:exceeds?|is greater than|>)\\s*(?:the\\s+)?(?:model'?s\\s+)?" +
                "(?:maximum|max_model_len|max\\s+context(?:\\s+length)?|limit)[\\s\\w]{0,16}?\\(?(\\d+)\\)?",
        ).find(low)?.let { m ->
            val a = m.groupValues[1].toIntOrNull() ?: 0
            val b = m.groupValues[2].toIntOrNull() ?: 0
            if (b > 0 && a > b) return b to a
        }
        Regex(
            "(?:maximum context length|max_model_len|context[_\\s]window|context[_\\s]length[_\\s]limit|max[_\\s]context|最大上下文(?:长度)?)\\s*" +
                "(?:is|of|:|=|为|是)?\\s*\\(?(\\d{4,7})\\)?",
        ).find(low)?.let { m ->
            val v = m.groupValues[1].toIntOrNull() ?: 0
            if (v in 2048..4_000_000) return v to null
        }
        return null to null
    }

    fun adjustPayloadForTokenLimitError(
        reqPayload: JSONObject,
        errBody: String,
        statusCode: Int = 400,
        shrinkAttempt: Int = 0,
    ): Boolean {
        val low = errBody.lowercase()

        // 1. Strip unsupported optional / reasoning parameters on HTTP 400/422
        if (statusCode == 400 || statusCode == 422) {
            val optParams = listOf(
                "reasoning_effort", "reasoning", "enable_thinking", "thinking",
                "thinking_budget", "chat_template_kwargs", "seed", "response_format",
                "presence_penalty", "frequency_penalty", "stop",
            )
            val hasRejectHint = listOf("unsupported", "not permitted", "unexpected", "unknown", "invalid", "extra", "unrecognized").any { it in low }
            if (hasRejectHint) {
                var stripped = false
                for (optParam in optParams) {
                    if (reqPayload.has(optParam) && optParam in low) {
                        reqPayload.remove(optParam)
                        stripped = true
                    }
                }
                if (stripped) return true
            }
        }

        if (!isContextLimitError(statusCode, errBody)) return false

        val isByteLimit = statusCode == 413 || BODY_BYTE_HINTS.any { it in low }
        val msgsArr = reqPayload.optJSONArray("messages")
        val msgList = if (msgsArr != null) (0 until msgsArr.length()).mapNotNull { msgsArr.optJSONObject(it) } else emptyList()

        // Pattern A: Explicit numeric limit extracted from upstream error
        val (maxLen, msgToks) = extractNumericContextLimits(errBody)
        if (maxLen != null) {
            val currEst = if (msgList.isNotEmpty()) ContextManager.estimateMessagesTokens(msgList) else 0
            val observedIn = maxOf(msgToks ?: 0, currEst)
            if (msgList.isNotEmpty() && (observedIn >= maxLen - 1024 || (msgToks != null && msgToks >= maxLen - 1024))) {
                val reserveOut = minOf(8192, maxOf(1024, maxLen / 5))
                val mult = if (shrinkAttempt == 0) 0.85 else 0.72
                val targetIn = maxOf(1024, ((maxLen - reserveOut - 256) * mult).toInt())
                val preserve = when (shrinkAttempt) { 0 -> 6; 1 -> 4; else -> 2 }
                val (compacted, changed) = ContextManager.compactMessagesForContext(
                    messages = msgList,
                    maxInputTokens = targetIn,
                    preserveRecent = preserve,
                    forceShrink = true,
                )
                if (changed) {
                    val newArr = JSONArray().apply { compacted.forEach { put(it) } }
                    reqPayload.put("messages", newArr)
                    val newIn = ContextManager.estimateMessagesTokens(compacted)
                    val curMax = (reqPayload.opt("max_tokens") as? Number)?.toInt() ?: reserveOut
                    reqPayload.put("max_tokens", maxOf(512, minOf(curMax, maxOf(1024, maxLen - newIn - 512))))
                    return true
                }
            }
            val currMax = (reqPayload.opt("max_tokens") as? Number)?.toInt()
            val safeMax = maxOf(512, maxLen - (msgToks ?: currEst) - 256)
            if (currMax != null && safeMax < currMax) {
                reqPayload.put("max_tokens", safeMax)
                return true
            }
        }

        // Pattern B: Completion-only output token cap
        val isPureOutputCap = !isByteLimit &&
            listOf("max_tokens", "max_completion_tokens", "completion tokens").any { it in low } &&
            listOf("too large", "too_large", "prompt", "input", "messages", "context_length_exceeded", "上下文", "过长", "过大").none { it in low }
        if (isPureOutputCap && reqPayload.has("max_tokens")) {
            val currMax = (reqPayload.opt("max_tokens") as? Number)?.toInt()
            if (currMax == null) {
                reqPayload.remove("max_tokens")
                return true
            }
            val mCap = Regex("(?:at most|must be\\s*(?:<=|less than or equal to)|maximum(?:\\s+value)?(?:\\s+is)?)\\s*(\\d+)").find(low)
            if (mCap != null) {
                val capVal = mCap.groupValues[1].toIntOrNull() ?: 0
                val safeMax = maxOf(512, capVal - 64)
                if (safeMax < currMax) {
                    reqPayload.put("max_tokens", safeMax)
                    return true
                }
            }
            return when {
                currMax > 65536 -> { reqPayload.put("max_tokens", 65536); true }
                currMax > 16384 -> { reqPayload.put("max_tokens", 16384); true }
                else -> { reqPayload.remove("max_tokens"); true }
            }
        }

        // Pattern C: Unnumbered "too large" / HTTP 413 / "prompt too long" -> progressive shrink!
        if (msgList.isNotEmpty()) {
            val ratios = doubleArrayOf(0.55, 0.50, 0.45, 0.40, 0.35, 0.30)
            val ratio = ratios[minOf(shrinkAttempt, ratios.lastIndex)]
            val currEst = ContextManager.estimateMessagesTokens(msgList)
            val currBytes = ContextManager.estimatePayloadBytes(msgList)
            val targetIn = maxOf(1024, (currEst * ratio).toInt())
            val targetBytes = if (isByteLimit) maxOf(8192, (currBytes * ratio).toInt()) else null
            val preserve = when (shrinkAttempt) { 0 -> 6; 1 -> 4; else -> 2 }
            val (compacted, changed) = ContextManager.compactMessagesForContext(
                messages = msgList,
                maxInputTokens = targetIn,
                preserveRecent = preserve,
                maxPayloadBytes = targetBytes,
                forceShrink = true,
            )
            if (changed) {
                val newArr = JSONArray().apply { compacted.forEach { put(it) } }
                reqPayload.put("messages", newArr)
                val curMax = (reqPayload.opt("max_tokens") as? Number)?.toInt()
                val outCap = when (shrinkAttempt) { 0 -> 32768; 1 -> 16384; else -> 8192 }
                if (curMax != null && curMax > outCap) {
                    reqPayload.put("max_tokens", outCap)
                }
                return true
            }
        }

        // Pattern D: Fallback max_tokens step-down
        if (reqPayload.has("max_tokens")) {
            val currMax = (reqPayload.opt("max_tokens") as? Number)?.toInt()
            if (currMax == null) {
                reqPayload.remove("max_tokens")
                return true
            }
            return when {
                currMax > 65536 -> { reqPayload.put("max_tokens", 65536); true }
                currMax > 16384 -> { reqPayload.put("max_tokens", 16384); true }
                currMax > 4096 -> { reqPayload.put("max_tokens", 4096); true }
                else -> { reqPayload.remove("max_tokens"); true }
            }
        }

        return false
    }

    fun extractInlineStreamError(line: String): String? {
        var s = line.trim()
        if (s.isEmpty()) return null
        if (s.startsWith("data:")) s = s.substring(5).trim()
        if (s.isEmpty() || s == "[DONE]" || !s.startsWith("{")) return null
        if ("\"error\"" !in s && "\"detail\"" !in s) return null
        return try {
            val obj = JSONObject(s)
            if (obj.has("choices") && !obj.isNull("choices")) return null
            val err = when {
                obj.has("error") && !obj.isNull("error") -> obj.get("error")
                obj.has("detail") && !obj.isNull("detail") -> obj.get("detail")
                else -> null
            } ?: return null
            err.toString()
        } catch (_: Exception) {
            null
        }
    }

    private fun parseJavaProxy(proxyUrl: String?): Proxy? {
        val raw = proxyUrl?.trim()?.takeIf { it.isNotEmpty() } ?: return null
        return try {
            val normalized = if ("://" in raw) raw else "http://$raw"
            val uri = URI(normalized)
            val host = uri.host ?: return null
            val port = if (uri.port > 0) uri.port else 7890
            val type = if (uri.scheme?.lowercase()?.startsWith("socks") == true) {
                Proxy.Type.SOCKS
            } else {
                Proxy.Type.HTTP
            }
            Proxy(type, InetSocketAddress(host, port))
        } catch (_: Exception) {
            null
        }
    }

    fun createOkHttpClient(
        timeoutSeconds: Int,
        connectTimeoutSeconds: Int = 15,
        proxyUrl: String? = null,
    ): OkHttpClient {
        val trustManager = object : X509TrustManager {
            override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) {}
            override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {}
            override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
        }
        val sslContext = SSLContext.getInstance("TLS").apply {
            init(null, arrayOf<TrustManager>(trustManager), SecureRandom())
        }
        val builder = OkHttpClient.Builder()
            .connectionPool(ConnectionPool(20, 60, TimeUnit.SECONDS))
            .connectTimeout(connectTimeoutSeconds.toLong(), TimeUnit.SECONDS)
            .readTimeout(timeoutSeconds.toLong(), TimeUnit.SECONDS)
            .writeTimeout(timeoutSeconds.toLong(), TimeUnit.SECONDS)
            .sslSocketFactory(sslContext.socketFactory, trustManager)
            .hostnameVerifier { _, _ -> true }
            .retryOnConnectionFailure(true)

        parseJavaProxy(proxyUrl)?.let { builder.proxy(it) }
        return builder.build()
    }

    fun getClient(): OkHttpClient {
        val cfg = ConfigManager.config
        val sig = "${cfg.timeoutSeconds}|${cfg.upstreamProxy.orEmpty()}"
        synchronized(poolLock) {
            val existing = cachedClient
            if (existing != null && cachedSignature == sig) {
                return existing
            }
            val created = createOkHttpClient(
                timeoutSeconds = cfg.timeoutSeconds,
                connectTimeoutSeconds = 15,
                proxyUrl = cfg.upstreamProxy,
            )
            cachedClient = created
            cachedSignature = sig
            return created
        }
    }

    fun refreshClient() {
        clearUpstreamLimits()
        synchronized(poolLock) {
            cachedClient = null
            cachedSignature = ""
        }
        getClient()
    }

    data class UpstreamTestResult(
        val ok: Boolean,
        val statusCode: Int,
        val latencyMs: Long,
        val message: String,
    )

    fun testUpstream(baseUrl: String, apiKey: String, proxyUrl: String?): UpstreamTestResult {
        val clean = baseUrl.trim().trimEnd('/')
        if (clean.isEmpty()) {
            return UpstreamTestResult(false, 0, 0, "Empty upstream URL")
        }
        val target = if (clean.endsWith("/v1")) "$clean/models" else "$clean/v1/models"
        val start = System.currentTimeMillis()
        return try {
            val client = createOkHttpClient(timeoutSeconds = 10, connectTimeoutSeconds = 6, proxyUrl = proxyUrl)
            val reqB = Request.Builder().url(target).get()
            if (apiKey.isNotEmpty()) {
                reqB.header("Authorization", "Bearer $apiKey")
            }
            client.newCall(reqB.build()).execute().use { resp ->
                val latency = System.currentTimeMillis() - start
                UpstreamTestResult(
                    ok = resp.isSuccessful,
                    statusCode = resp.code,
                    latencyMs = latency,
                    message = "HTTP Status ${resp.code}",
                )
            }
        } catch (e: Exception) {
            val latency = System.currentTimeMillis() - start
            UpstreamTestResult(false, 0, latency, e.message ?: "Connection failed")
        }
    }

    fun streamUpstreamLines(
        url: String,
        payload: JSONObject,
        headers: Map<String, String>,
        fallbackUrl: String? = null,
    ): Flow<String> = flow {
        var chosenUrl = url
        val maxAttempts = 7
        val reqPayload = payload.shallowCopy()
        val modelId = reqPayload.optString("model", ConfigManager.config.defaultModel)
        var receivedLines = 0
        var shrinkAttempt = 0
        var netRetries = 0
        var lastFailedTokens: Int? = null
        var lastFailedBytes: Int? = null
        var lastWasByteLimit = false
        val client = getClient()

        // Proactively apply any learned real upstream ceiling before first POST
        if (ConfigManager.config.enableContextCompression) {
            val (learnedToks, learnedBytes) = getLearnedUpstreamLimits(chosenUrl, modelId)
            val initArr = reqPayload.optJSONArray("messages")
            if ((learnedToks != null || learnedBytes != null) && initArr != null) {
                val msgList = (0 until initArr.length()).mapNotNull { initArr.optJSONObject(it) }
                val (compacted, changed) = ContextManager.compactMessagesForContext(
                    messages = msgList,
                    maxInputTokens = learnedToks ?: 1048576,
                    maxPayloadBytes = learnedBytes,
                )
                if (changed) {
                    val newArr = JSONArray().apply { compacted.forEach { put(it) } }
                    reqPayload.put("messages", newArr)
                    LogBus.log("[ContextManager] Proactively compacted using learned upstream limit (tokens<=$learnedToks, bytes<=$learnedBytes).")
                }
            }
        }

        for (attempt in 0 until maxAttempts) {
            currentCoroutineContext().ensureActive()
            val reqBuilder = Request.Builder()
                .url(chosenUrl)
                .post(reqPayload.toString().toRequestBody(JSON_MEDIA_TYPE))
            for ((k, v) in headers) {
                reqBuilder.header(k, v)
            }

            val call = client.newCall(reqBuilder.build())
            var shouldRetryInline = false
            try {
                call.execute().use { resp ->
                    if (resp.code != 200) {
                        val errBody = resp.body?.string().orEmpty()
                        LogBus.log("[HTTPClient Upstream Error HTTP ${resp.code}] (${attempt + 1}/$maxAttempts, url=$chosenUrl): ${errBody.take(300)}")
                        val canSelfHeal = resp.code in setOf(400, 413, 422) ||
                            (resp.code == 500 && isContextLimitError(500, errBody))
                        if (canSelfHeal && attempt < maxAttempts - 1) {
                            val msgsNow = reqPayload.optJSONArray("messages")?.let { arr ->
                                (0 until arr.length()).mapNotNull { arr.optJSONObject(it) }
                            } ?: emptyList()
                            val preToks = if (msgsNow.isNotEmpty()) ContextManager.estimateMessagesTokens(msgsNow) else 0
                            val preBytes = if (msgsNow.isNotEmpty()) ContextManager.estimatePayloadBytes(msgsNow) else 0
                            val (explicitMaxLen, _) = extractNumericContextLimits(errBody)
                            if (adjustPayloadForTokenLimitError(reqPayload, errBody, statusCode = resp.code, shrinkAttempt = shrinkAttempt)) {
                                if (isContextLimitError(resp.code, errBody)) {
                                    shrinkAttempt++
                                    lastFailedTokens = preToks
                                    lastFailedBytes = preBytes
                                    lastWasByteLimit = resp.code == 413 || BODY_BYTE_HINTS.any { it in errBody.lowercase() }
                                    if (explicitMaxLen != null) {
                                        val reserve = minOf(8192, maxOf(1024, explicitMaxLen / 5))
                                        recordUpstreamLimits(chosenUrl, modelId, maxInputTokens = maxOf(2048, ((explicitMaxLen - reserve) * 0.85).toInt()))
                                    }
                                }
                                LogBus.log("[HTTPClient Auto-Adjust] HTTP ${resp.code} self-healed (max_tokens=${reqPayload.opt("max_tokens")}); retrying...")
                                return@use
                            }
                        }
                        if (resp.code in setOf(404, 502) && !fallbackUrl.isNullOrEmpty() && chosenUrl != fallbackUrl) {
                            chosenUrl = fallbackUrl
                            return@use
                        }
                        if (resp.code in setOf(502, 503, 504) && netRetries < 3 && attempt < maxAttempts - 1) {
                            netRetries++
                            kotlinx.coroutines.delay(450L)
                            return@use
                        }
                        throw IOException("Upstream HTTP ${resp.code}: ${errBody.take(400)}")
                    }

                    val body = resp.body ?: throw IOException("Empty upstream response body")
                    val source = body.source()
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val line = source.readUtf8Line() ?: break
                        if (receivedLines == 0) {
                            val inlineErr = extractInlineStreamError(line)
                            if (inlineErr != null && attempt < maxAttempts - 1) {
                                LogBus.log("[HTTPClient Inline 200 Error] (${attempt + 1}/$maxAttempts): ${inlineErr.take(300)}")
                                val msgsNow = reqPayload.optJSONArray("messages")?.let { arr ->
                                    (0 until arr.length()).mapNotNull { arr.optJSONObject(it) }
                                } ?: emptyList()
                                val preToks = if (msgsNow.isNotEmpty()) ContextManager.estimateMessagesTokens(msgsNow) else 0
                                val preBytes = if (msgsNow.isNotEmpty()) ContextManager.estimatePayloadBytes(msgsNow) else 0
                                val (explicitMaxLen, _) = extractNumericContextLimits(inlineErr)
                                if (adjustPayloadForTokenLimitError(reqPayload, inlineErr, statusCode = 400, shrinkAttempt = shrinkAttempt)) {
                                    if (isContextLimitError(400, inlineErr)) {
                                        shrinkAttempt++
                                        lastFailedTokens = preToks
                                        lastFailedBytes = preBytes
                                        if (explicitMaxLen != null) {
                                            val reserve = minOf(8192, maxOf(1024, explicitMaxLen / 5))
                                            recordUpstreamLimits(chosenUrl, modelId, maxInputTokens = maxOf(2048, ((explicitMaxLen - reserve) * 0.85).toInt()))
                                        }
                                    }
                                    shouldRetryInline = true
                                    break
                                }
                            }
                        }
                        if (line.isNotEmpty()) {
                            receivedLines++
                            emit(line)
                        }
                    }

                    if (!shouldRetryInline) {
                        if (shrinkAttempt > 0 && receivedLines > 0) {
                            val okArr = reqPayload.optJSONArray("messages")
                            if (okArr != null) {
                                val okList = (0 until okArr.length()).mapNotNull { okArr.optJSONObject(it) }
                                val okToks = ContextManager.estimateMessagesTokens(okList)
                                val okBytes = ContextManager.estimatePayloadBytes(okList)
                                val learnedT = maxOf(okToks, ((lastFailedTokens ?: okToks) * 0.80).toInt())
                                val learnedB = if (lastWasByteLimit) maxOf(okBytes, ((lastFailedBytes ?: okBytes) * 0.80).toInt()) else null
                                recordUpstreamLimits(chosenUrl, modelId, maxInputTokens = learnedT, maxBodyBytes = learnedB)
                                LogBus.log("[ContextManager] Learned upstream ceiling for $modelId: max_input_tokens~=$learnedT")
                            }
                        }
                        return@flow
                    }
                }
            } catch (e: Exception) {
                call.cancel()
                currentCoroutineContext().ensureActive()
                if (receivedLines > 0 && e is IOException) {
                    LogBus.log("[HTTPClient] Stream closed cleanly after $receivedLines line(s).")
                    return@flow
                }
                if (netRetries < 3 && attempt < maxAttempts - 1) {
                    netRetries++
                    kotlinx.coroutines.delay(350L * netRetries)
                    continue
                }
                throw e
            }
            if (shouldRetryInline) continue
        }
    }.flowOn(Dispatchers.IO)
}
