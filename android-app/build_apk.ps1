$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " DeepSeek Tool Proxy - Android APK Local Build Script" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Detect JDK
if (-not $env:JAVA_HOME) {
    $candidates = @(
        "C:\Program Files\Android\Android Studio\jbr",
        "C:\Program Files\Eclipse Adoptium\jdk-17*",
        "C:\Program Files\Java\jdk-17*"
    )
    foreach ($pat in $candidates) {
        $match = Get-Item $pat -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($match) {
            $env:JAVA_HOME = $match.FullName
            $env:PATH = "$($match.FullName)\bin;$env:PATH"
            break
        }
    }
}

$javaCmd = Get-Command java -ErrorAction SilentlyContinue
if (-not $javaCmd) {
    Write-Host "[ERROR] JDK 17 (java) was not found." -ForegroundColor Red
    Write-Host "Install Android Studio or Eclipse Temurin JDK 17, or use .github/workflows/build-android.yml on GitHub Actions." -ForegroundColor Yellow
    exit 1
}

# 2. Detect Android SDK
if (-not $env:ANDROID_HOME -and -not $env:ANDROID_SDK_ROOT) {
    $defaultSdk = Join-Path $env:LOCALAPPDATA "Android\Sdk"
    if (Test-Path $defaultSdk) {
        $env:ANDROID_HOME = $defaultSdk
        $env:ANDROID_SDK_ROOT = $defaultSdk
    }
}

if (-not $env:ANDROID_HOME -and -not (Test-Path (Join-Path $Root "local.properties"))) {
    Write-Host "[ERROR] Android SDK (ANDROID_HOME) was not found." -ForegroundColor Red
    Write-Host "Install Android SDK 35 via Android Studio SDK Manager, or configure sdk.dir in android-app/local.properties." -ForegroundColor Yellow
    exit 1
}

if ($env:ANDROID_HOME -and -not (Test-Path (Join-Path $Root "local.properties"))) {
    $escaped = $env:ANDROID_HOME.Replace("\", "\\")
    "sdk.dir=$escaped" | Set-Content -Path (Join-Path $Root "local.properties") -Encoding ASCII
}

# 3. Choose gradle or gradlew.bat
$buildRunner = $null
if (Test-Path (Join-Path $Root "gradlew.bat")) {
    $buildRunner = ".\gradlew.bat"
} elseif (Get-Command gradle -ErrorAction SilentlyContinue) {
    $buildRunner = "gradle"
} else {
    Write-Host "[ERROR] Neither gradlew.bat nor gradle was found. Open android-app in Android Studio or install Gradle 8.10.2." -ForegroundColor Red
    exit 1
}

Write-Host "[1/2] Running JVM unit tests..." -ForegroundColor Green
& $buildRunner testDebugUnitTest --no-daemon

Write-Host "[2/2] Building Debug APK..." -ForegroundColor Green
& $buildRunner assembleDebug --no-daemon

$apkPath = Get-ChildItem (Join-Path $Root "app\build\outputs\apk\debug\*.apk") -ErrorAction SilentlyContinue | Select-Object -First 1
if ($apkPath) {
    $distDir = Join-Path $Root "dist"
    New-Item -ItemType Directory -Force -Path $distDir | Out-Null
    $targetApk = Join-Path $distDir "DeepSeekToolProxy-debug.apk"
    Copy-Item $apkPath.FullName $targetApk -Force
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "APK Build Success: $targetApk" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Cyan
}
