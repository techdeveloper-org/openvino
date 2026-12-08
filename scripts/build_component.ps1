<#
.SYNOPSIS
    Builds OpenVINO components (core, cpu, gpu, npu) independently and incrementally.
.DESCRIPTION
    Configures and builds OpenVINO Core or individual hardware plugins (CPU, GPU, NPU)
    in isolated build/<component> directories using Ninja and OpenVINODeveloperPackage.
    Editing a single plugin only rebuilds that plugin without touching core or other plugins.
#>
param(
    [Parameter(Mandatory = $false)]
    [ValidateSet("core", "cpu", "gpu", "npu", "all")]
    [string]$Component = "core",

    [Parameter(Mandatory = $false)]
    [ValidateSet("Release", "RelWithDebInfo", "Debug")]
    [string]$Config = "Release",

    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildRoot = "D:\ov_build"
$TempDir = Join-Path $BuildRoot "tmp"
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
$env:TEMP = $TempDir
$env:TMP = $TempDir
$SccacheDir = Join-Path $BuildRoot "sccache"
New-Item -ItemType Directory -Force -Path $SccacheDir | Out-Null
$env:SCCACHE_DIR = $SccacheDir
$env:SCCACHE_CACHE_SIZE = "20G"

function Initialize-MsvcEnvironment {
    <#
    .SYNOPSIS
        Imports MSVC x64 environment variables into the current PowerShell session if cl.exe is missing.
    #>
    if (Get-Command "cl.exe" -ErrorAction SilentlyContinue) {
        return
    }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "MSVC cl.exe not in PATH and vswhere.exe not found. Run from a VS Developer PowerShell."
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw "No Visual Studio installation with C++ x64 tools found."
    }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) {
        throw "vcvars64.bat not found at $vcvars"
    }
    Write-Host "Initializing MSVC x64 environment from $vcvars..." -ForegroundColor Cyan
    $envDump = cmd.exe /c "`"$vcvars`" >nul 2>&1 && set"
    foreach ($line in $envDump) {
        if ($line -match "^([^=]+)=(.*)$") {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

function Invoke-PresetBuild {
    param(
        [string]$SourceDir,
        [string]$PresetName,
        [string]$BuildSubDir
    )
    $buildDir = Join-Path $BuildRoot $BuildSubDir
    if ($Clean -and (Test-Path $buildDir)) {
        Write-Host "Cleaning $buildDir..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force $buildDir
    }
    Push-Location $SourceDir
    try {
        if (-not (Test-Path (Join-Path $buildDir "build.ninja"))) {
            Write-Host "Configuring preset '$PresetName' in $buildDir..." -ForegroundColor Cyan
            $extraArgs = @("-DCMAKE_BUILD_TYPE=$Config")
            if (Get-Command "sccache" -ErrorAction SilentlyContinue) {
                $extraArgs += "-DCMAKE_C_COMPILER_LAUNCHER=sccache"
                $extraArgs += "-DCMAKE_CXX_COMPILER_LAUNCHER=sccache"
            }
            cmake --preset $PresetName @extraArgs
            if ($LASTEXITCODE -ne 0) { throw "CMake configure failed for $PresetName" }
        }
        Write-Host "Building preset '$PresetName' incrementally..." -ForegroundColor Green
        cmake --build --preset $PresetName
        if ($LASTEXITCODE -ne 0) { throw "CMake build failed for $PresetName" }
    } finally {
        Pop-Location
    }
}

function Update-PluginsXml {
    $binDir = Join-Path $BuildRoot "out\bin\intel64\$Config"
    if (-not (Test-Path $binDir)) {
        return
    }
    $pluginMap = @(
        @{ Name = "CPU"; Dll = "openvino_intel_cpu_plugin.dll" },
        @{ Name = "GPU"; Dll = "openvino_intel_gpu_plugin.dll" },
        @{ Name = "NPU"; Dll = "openvino_intel_npu_plugin.dll" }
    )
    $entries = @()
    foreach ($p in $pluginMap) {
        if (Test-Path (Join-Path $binDir $p.Dll)) {
            $entries += "        <plugin name=`"$($p.Name)`" location=`"$($p.Dll)`"/>"
        }
    }
    $xmlContent = "<ie>`n    <plugins>`n$($entries -join "`n")`n    </plugins>`n</ie>`n"
    $xmlPath = Join-Path $binDir "plugins.xml"
    [System.IO.File]::WriteAllText($xmlPath, $xmlContent, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "Updated $xmlPath" -ForegroundColor DarkGray
}

Initialize-MsvcEnvironment

$coreConfig = Join-Path $BuildRoot "core\OpenVINODeveloperPackageConfig.cmake"
if ($Component -eq "core" -or $Component -eq "all" -or (-not (Test-Path $coreConfig))) {
    Invoke-PresetBuild -SourceDir $RepoRoot -PresetName "core" -BuildSubDir "core"
}

$pluginsToBuild = if ($Component -eq "all") { @("cpu", "gpu", "npu") } elseif ($Component -ne "core") { @($Component) } else { @() }
foreach ($plugin in $pluginsToBuild) {
    $pluginDir = Join-Path $RepoRoot "src\plugins\intel_$plugin"
    Invoke-PresetBuild -SourceDir $pluginDir -PresetName $plugin -BuildSubDir $plugin
}

Update-PluginsXml
Write-Host "Done: '$Component' ($Config)." -ForegroundColor Green
