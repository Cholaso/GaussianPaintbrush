# Exercise the extracted Windows executable through its desktop controls.
[CmdletBinding()]
param(
    [string]$Archive = (Join-Path (Split-Path -Parent $PSScriptRoot) 'dist/GaussianPaintbrush-Windows-x64.zip'),
    [string]$OutputDirectory = (Join-Path (Split-Path -Parent $PSScriptRoot) '.test-tmp/windows-smoke')
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes, System.Windows.Forms, System.Drawing, System.IO.Compression.FileSystem
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class SmokeInput {
    [StructLayout(LayoutKind.Sequential)] public struct Rect { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr window, out Rect bounds);
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] public static extern void mouse_event(int flags, int x, int y, int data, UIntPtr extra);
}
'@
[void][SmokeInput]::SetProcessDPIAware()
$script:desktop = [Windows.Automation.AutomationElement]::RootElement
$script:children = [Windows.Automation.TreeScope]::Children
$script:descendants = [Windows.Automation.TreeScope]::Descendants
$script:any = [Windows.Automation.Condition]::TrueCondition

function Wait-For([string]$Description, [scriptblock]$Check) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    do {
        $result = & $Check
        if ($result) { return $result }
        Start-Sleep -Milliseconds 100
    } while ($timer.Elapsed.TotalSeconds -lt 20)
    throw "Timed out waiting for $Description."
}

function Find-Control($From, [string]$Class, [string]$Name = '*') {
    foreach ($element in $From.FindAll($script:descendants, $script:any)) {
        if ($element.Current.ClassName -eq $Class -and $element.Current.Name -like $Name) { return $element }
    }
    return $null
}

function Find-Window($Process, [string]$Class) {
    $processCondition = New-Object Windows.Automation.PropertyCondition([Windows.Automation.AutomationElement]::ProcessIdProperty, $Process.Id)
    foreach ($element in $script:desktop.FindAll($script:children, $processCondition)) {
        if ($element.Current.ClassName -eq $Class) { return $element }
    }
    return $null
}

function Activate($Window) {
    $handle = [IntPtr]$Window.Current.NativeWindowHandle
    [void][SmokeInput]::SetForegroundWindow($handle)
    if ([SmokeInput]::GetForegroundWindow() -ne $handle) {
        $bounds = New-Object SmokeInput+Rect
        [void][SmokeInput]::GetWindowRect($handle, [ref]$bounds)
        Click-At ($bounds.Left + 110) ($bounds.Top + 20)
    }
    $null = Wait-For "focus on $($Window.Current.Name)" { [SmokeInput]::GetForegroundWindow() -eq $handle }
}

function Click-At([int]$X, [int]$Y) {
    [void][SmokeInput]::SetCursorPos($X, $Y)
    [SmokeInput]::mouse_event(2, 0, 0, 0, [UIntPtr]::Zero)
    [SmokeInput]::mouse_event(4, 0, 0, 0, [UIntPtr]::Zero)
    Start-Sleep -Milliseconds 120
}

function Click-Control($Control, [double]$X = 0.5, [double]$Y = 0.5) {
    if (-not $Control) { throw 'A desktop control was not found.' }
    $rect = $Control.Current.BoundingRectangle
    if ($rect.IsEmpty) { throw "The control $($Control.Current.Name) is outside the visible window." }
    Click-At ($rect.X + $rect.Width * $X) ($rect.Y + $rect.Height * $Y)
}

function Keys([string]$Keys) {
    [Windows.Forms.SendKeys]::SendWait($Keys)
    Start-Sleep -Milliseconds 150
}

function Choose-Strategy($Window, [string]$Name) {
    $combo = Find-Control $Window 'QComboBox' 'Construction'
    Click-Control $combo
    $item = Wait-For "the $Name strategy item" {
        $combo.FindAll($script:descendants, $script:any) | Where-Object {
            $_.Current.ControlType -eq [Windows.Automation.ControlType]::ListItem -and $_.Current.Name -eq $Name
        } | Select-Object -First 1
    }
    Click-Control $item 0.25
}

function Set-SpinBox($Window, [string]$Name, [double]$Value) {
    $control = Find-Control $Window 'QDoubleSpinBox' $Name
    $pattern = $control.GetCurrentPattern([Windows.Automation.RangeValuePattern]::Pattern)
    $pattern.SetValue($Value)
}

function Complete-FileDialog($Process, $Window, [string]$Shortcut, [string]$Path) {
    Activate $Window
    Keys $Shortcut
    $dialog = Wait-For "the file dialog for $Shortcut" {
        $handle = [SmokeInput]::GetForegroundWindow()
        if ($handle -ne [IntPtr]::Zero) {
            $foreground = [Windows.Automation.AutomationElement]::FromHandle($handle)
            if ($foreground.Current.ProcessId -eq $Process.Id -and $foreground.Current.ClassName -ne 'DesktopWindow') {
                $foreground
            }
        }
    }
    # Windows' file dialog uses Alt+N for File name. Wait for the shell controls
    # to populate before sending it, then type the absolute path.
    Start-Sleep -Milliseconds 500
    if ([SmokeInput]::GetForegroundWindow() -ne [IntPtr]$dialog.Current.NativeWindowHandle) {
        throw 'The file dialog lost focus before the path could be entered.'
    }
    Keys '%n'
    Keys '^a'
    $escapedPath = [regex]::Replace($Path, '[+^%~(){}\[\]]', { param($match) '{' + $match.Value + '}' })
    Keys $escapedPath
    Keys '{ENTER}'
    $null = Wait-For 'the file dialog to close' { [SmokeInput]::GetForegroundWindow() -eq [IntPtr]$Window.Current.NativeWindowHandle }
}

function Capture-Viewport($Viewport, [string]$Name) {
    $rect = $Viewport.Current.BoundingRectangle
    $bitmap = New-Object Drawing.Bitmap([int]$rect.Width, [int]$rect.Height)
    $graphics = [Drawing.Graphics]::FromImage($bitmap)
    try {
        $graphics.CopyFromScreen([int]$rect.X, [int]$rect.Y, 0, 0, $bitmap.Size)
        $bitmap.Save((Join-Path $script:run "$Name.png"))
        $samples = for ($y = 10; $y -lt $bitmap.Height; $y += 10) {
            for ($x = 10; $x -lt $bitmap.Width; $x += 10) { $bitmap.GetPixel($x, $y).ToArgb() }
        }
        if (@($samples | Sort-Object -Unique).Count -lt 8) { throw "The viewport has no visible geometry in $Name." }
        return $samples
    } finally {
        $graphics.Dispose()
        $bitmap.Dispose()
    }
}

function Save-Project($Process, $Window, [string]$Path, [string]$Shortcut = '^s') {
    Complete-FileDialog $Process $Window $Shortcut $Path
    $null = Wait-For "project $Path" { (Test-Path -LiteralPath $Path) -and $Window.Current.Name -notlike '`**' }
}

function Start-Frozen([string]$Arguments) {
    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = $script:exe
    $info.Arguments = $Arguments
    $info.WorkingDirectory = $script:work
    $info.UseShellExecute = $false
    $info.EnvironmentVariables['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
    $info.EnvironmentVariables['LOCALAPPDATA'] = Join-Path $script:run 'user data'
    foreach ($name in @('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'QT_API', 'QT_PLUGIN_PATH',
                        'QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_PLATFORM', 'PYOPENGL_PLATFORM')) {
        $info.EnvironmentVariables.Remove($name)
    }
    return [Diagnostics.Process]::Start($info)
}

function Close-Frozen($Process) {
    if (-not $Process.CloseMainWindow() -or -not $Process.WaitForExit(10000) -or $Process.ExitCode -ne 0) {
        throw 'The frozen application did not shut down cleanly.'
    }
}

$Archive = (Resolve-Path -LiteralPath $Archive).Path
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
$script:run = Join-Path $OutputDirectory ([Guid]::NewGuid().ToString('N'))
$extracted = Join-Path $script:run ('extracted ' + [char]0x00E9)
$script:work = Join-Path $script:run 'unrelated working directory'
[void](New-Item -ItemType Directory -Path $extracted, $script:work -Force)
[IO.Compression.ZipFile]::ExtractToDirectory($Archive, $extracted)
$script:exe = Join-Path $extracted 'GaussianPaintbrush/GaussianPaintbrush.exe'
Write-Host "Frozen smoke artifacts: $script:run"
$strategies = @('fixed orientation', 'surface aligned', 'curvature adaptive', 'curvature adaptive subdivision')
$native = Join-Path $script:work 'native.gpaint'
$json = Join-Path $script:work 'placements.gpaint.json'
$export = Join-Path $script:work 'gaussians.npz'
$mesh = Join-Path $script:work 'plane.obj'
Set-Content -LiteralPath $mesh -Encoding Ascii -Value @('v -1 -1 0', 'v 1 -1 0', 'v 1 1 0', 'v -1 1 0', 'f 1 2 3', 'f 1 3 4')

$proc = Start-Frozen ''
try {
    $window = Wait-For 'the GPU desktop' { Find-Window $proc 'DesktopWindow' }
    Activate $window
    foreach ($name in @('python312.dll', 'Qt6Core.dll', 'vcruntime140.dll', 'msvcp140.dll')) {
        $module = $proc.Modules | Where-Object ModuleName -EQ $name | Select-Object -First 1
        if (-not $module -or -not $module.FileName.StartsWith($extracted, [StringComparison]::OrdinalIgnoreCase)) {
            throw "$name did not load from the portable folder. Module path: $($module.FileName)"
        }
    }
    $viewport = Find-Control $window 'Viewport'
    $before = Capture-Viewport $viewport 'sphere'
    Click-Control (Find-Control $window 'QToolButton' 'Paint')
    for ($index = 0; $index -lt $strategies.Count; $index++) {
        Choose-Strategy $window $strategies[$index]
        if ($index -eq 3) {
            Set-SpinBox $window 'Size *' 0.24
            Set-SpinBox $window 'Deviation *' 0.0007
        }
        Click-Control $viewport (0.43 + 0.045 * $index) 0.5
        $count = $index + 1
        $null = Wait-For "placement $count" { Find-Control $window 'StatusLabel' "*| $count placements |*" }
    }
    $after = Capture-Viewport $viewport 'painted'
    $changed = 0
    for ($index = 0; $index -lt $before.Count; $index++) {
        if ($before[$index] -ne $after[$index]) { $changed++ }
    }
    if ($changed -lt 16) { throw 'Painting did not visibly change the GPU framebuffer.' }
    Write-Host "Painting changed $changed sampled framebuffer pixels."

    Save-Project $proc $window $native
    Save-Project $proc $window $json '^+s'
    $document = Get-Content -LiteralPath $json -Raw | ConvertFrom-Json
    $saved = $document.placements.strategy -join ', '
    $subdivisionCount = $document.placements[3].gaussians.Count
    if ($saved -ne ($strategies -join ', ') -or $subdivisionCount -le 1) {
        throw "Unexpected saved strategies: $saved. Final placement had $subdivisionCount primitives."
    }
    Complete-FileDialog $proc $window '^e' $export
    $null = Wait-For 'the Gaussian export' { Test-Path -LiteralPath $export }
    $zip = [IO.Compression.ZipFile]::OpenRead($export)
    try {
        foreach ($entry in @('centres.npy', 'orientations.npy', 'scales.npy')) {
            if (-not $zip.GetEntry($entry)) { throw "Export missing $entry." }
        }
    } finally { $zip.Dispose() }

    Complete-FileDialog $proc $window '^i' $mesh
    $null = Wait-For 'the imported mesh and cleared painting' { Find-Control $window 'StatusLabel' '0 Gaussians | 0 placements |*' }
    Save-Project $proc $window (Join-Path $script:work 'imported.gpaint')
    $imported = [IO.Compression.ZipFile]::OpenRead((Join-Path $script:work 'imported.gpaint'))
    try {
        $reader = New-Object IO.StreamReader($imported.GetEntry('manifest.json').Open())
        try { $manifest = $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
        if ($manifest.triangle_count -ne 2 -or $manifest.vertex_count -ne 4) { throw 'The imported OBJ geometry did not survive saving.' }
    } finally { $imported.Dispose() }

    Complete-FileDialog $proc $window '^o' $native
    $null = Wait-For 'the restored native painting' { Find-Control $window 'StatusLabel' '*| 4 placements |*' }
    $reloaded = Join-Path $script:work 'reloaded.npz'
    Complete-FileDialog $proc $window '^e' $reloaded
    $null = Wait-For 'the reloaded Gaussian export' { Test-Path -LiteralPath $reloaded }
    if ((Get-FileHash -LiteralPath $reloaded).Hash -ne (Get-FileHash -LiteralPath $export).Hash) {
        throw 'The frozen round trip changed the Gaussian export.'
    }
    Close-Frozen $proc
    Write-Host "GPU sphere, four strategies, rendered painting, OBJ import, project round trip, and NPZ export passed."
} finally {
    if (-not $proc.HasExited) { $proc.Kill(); [void]$proc.WaitForExit(5000) }
}


$proc = Start-Frozen '--shape torus --renderer legacy'
try {
    $window = Wait-For 'the legacy desktop' { Find-Window $proc 'DesktopWindow' }
    Activate $window
    $null = Wait-For 'the procedural torus' { Find-Control $window 'QLabel' 'Torus (*' }
    $viewport = Find-Control $window 'Viewport'
    $null = Capture-Viewport $viewport 'legacy-torus'
    Click-Control (Find-Control $window 'QToolButton' 'Paint')
    foreach ($horizontal in @(0.37, 0.62, 0.50)) {
        Click-Control $viewport $horizontal 0.5
        if (Find-Control $window 'StatusLabel' '*| 1 placements |*') { break }
    }
    $null = Wait-For 'a legacy placement on the torus' { Find-Control $window 'StatusLabel' '*| 1 placements |*' }
    Save-Project $proc $window (Join-Path $script:work 'legacy-torus.gpaint')
    Close-Frozen $proc
    Write-Host 'Legacy torus, painting, and normal shutdown passed.'
} finally {
    if (-not $proc.HasExited) { $proc.Kill(); [void]$proc.WaitForExit(5000) }
}

$launches = @(
    @{ Arguments = '--mesh plane.obj'; Class = 'QLabel'; Label = 'plane.obj (2 triangles)*'; Save = 'startup-mesh.gpaint' },
    @{ Arguments = '--project native.gpaint'; Class = 'StatusLabel'; Label = '*| 4 placements |*' }
)
foreach ($launch in $launches) {
    $proc = Start-Frozen $launch.Arguments
    try {
        $window = Wait-For "the desktop for $($launch.Arguments)" { Find-Window $proc 'DesktopWindow' }
        $null = Wait-For "the file from $($launch.Arguments)" { Find-Control $window $launch.Class $launch.Label }
        if ($launch.Save) { Save-Project $proc $window (Join-Path $script:work $launch.Save) }
        Close-Frozen $proc
        Write-Host "Frozen startup passed for $($launch.Arguments)."
    } finally {
        if (-not $proc.HasExited) { $proc.Kill(); [void]$proc.WaitForExit(5000) }
    }
}
