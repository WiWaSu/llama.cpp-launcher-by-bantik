#requires -Version 7.0
param([string]$Folder)

if ([Threading.Thread]::CurrentThread.GetApartmentState() -ne 'STA') {
    $a = @('-NoLogo', '-NoProfile', '-STA', '-File', $PSCommandPath)
    if ($Folder) { $a += @('-Folder', $Folder) }
    & (Get-Process -Id $PID).Path @a
    exit $LASTEXITCODE
}

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$Host.UI.RawUI.WindowTitle = 'llama.cpp launcher'

$Root = $PSScriptRoot
$CfgPath = Join-Path $Root 'llm.json'
$CachePath = Join-Path $Root 'llm-cache.json'
$LogPath = Join-Path $Root 'server.log'
$E = [char]27
$Inv = [Globalization.CultureInfo]::InvariantCulture

function Fg([int]$r, [int]$g, [int]$b) { "$E[38;2;$r;$g;${b}m" }
function Bg([int]$r, [int]$g, [int]$b) { "$E[48;2;$r;$g;${b}m" }

# --- ТЕМЫ ОФОРМЛЕНИЯ ---
$Themes = @{
    'cyberpunk' = @{ 
        text = Fg 230 235 245; mute = Fg 140 155 175; dim = Fg 80 95 115; line = Fg 45 55 75
        acc = Fg 0 255 200; acc2 = Fg 180 100 255; ok = Fg 100 255 150; warn = Fg 255 200 50; err = Fg 255 80 80
        sel = Bg 30 40 60; key = (Bg 45 55 75) + (Fg 220 230 240) 
    }
    'matrix'    = @{ 
        text = Fg 200 255 200; mute = Fg 100 180 100; dim = Fg 50 100 50; line = Fg 20 60 20
        acc = Fg 0 255 0; acc2 = Fg 0 200 100; ok = Fg 50 255 50; warn = Fg 255 255 50; err = Fg 255 50 50
        sel = Bg 0 40 0; key = (Bg 0 60 0) + (Fg 200 255 200) 
    }
    'classic'   = @{ 
        text = Fg 220 220 220; mute = Fg 150 150 150; dim = Fg 100 100 100; line = Fg 60 60 60
        acc = Fg 100 150 255; acc2 = Fg 150 100 255; ok = Fg 100 255 100; warn = Fg 255 200 100; err = Fg 255 100 100
        sel = Bg 40 40 40; key = (Bg 60 60 60) + (Fg 220 220 220) 
    }
}

$Cfg = [ordered]@{ 
    llama = ''; folders = @(); model = ''; ctx = 0; ngl = -1; temp = 0.7; fa = 'auto'; threads = 0; port = 8080; extra = ''; order = @(); theme = 'cyberpunk'; show_gpu = $true
    flag_jinja = $false; flag_cpu_moe = $false; flag_reasoning = $false; flag_kv_cache = $false; flag_strip_think = $true
    presets = @( @{ name = 'Default'; args = '' } ); activePreset = 'Default'
}
if (Test-Path $CfgPath) {
    try {
        $j = Get-Content $CfgPath -Raw | ConvertFrom-Json
        foreach ($p in $j.PSObject.Properties) { if ($Cfg.Contains($p.Name)) { $Cfg[$p.Name] = $p.Value } }
        if (-not $Cfg.folders -and $j.folder) { $Cfg.folders = @($j.folder) }
        if (-not $Cfg.extra -and $j.llamaArgs) { $Cfg.extra = $j.llamaArgs }
        if (-not $Cfg.order) { $Cfg.order = @() }
        if (-not $Cfg.presets -or $Cfg.presets.Count -eq 0) { $Cfg.presets = @( @{ name = 'Default'; args = '' } ) }
    } catch {}
}
if (-not $Themes.ContainsKey($Cfg.theme)) { $Cfg.theme = 'cyberpunk' }

$C = $Themes[$Cfg.theme].Clone()
$C.R = "$E[0m"; $C.B = "$E[1m"

$Cfg.folders = @($Cfg.folders | Where-Object { $_ })
if ($Folder) {
    $f = (Resolve-Path -LiteralPath $Folder).Path
    if ($f -notin $Cfg.folders) { $Cfg.folders += $f }
}
function Save-Cfg { $Cfg | ConvertTo-Json -Depth 10 | Set-Content $CfgPath -Encoding utf8 }

function Find-Llama([string]$name) {
    if ($Cfg.llama) {
        $own = Join-Path $Cfg.llama $name
        if (Test-Path -LiteralPath $own) { return $own }
    }
    $c = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { return $c.Source }
    Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\ggml.llamacpp_*\$name" -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
$CliExe = Find-Llama 'llama-cli.exe'
$SrvExe = Find-Llama 'llama-server.exe'

$SmiExe = (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $SmiExe) {
    $smiPaths = @("C:\Windows\System32\nvidia-smi.exe", "C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
    foreach ($p in $smiPaths) { if (Test-Path $p) { $SmiExe = $p; break } }
}

# --- GGUF ---------------------------------------------------------------
$FileTypes = @{
    0 = 'F32'; 1 = 'F16'; 2 = 'Q4_0'; 3 = 'Q4_1'; 7 = 'Q8_0'; 8 = 'Q5_0'; 9 = 'Q5_1'; 10 = 'Q2_K'
    11 = 'Q3_K_S'; 12 = 'Q3_K_M'; 13 = 'Q3_K_L'; 14 = 'Q4_K_S'; 15 = 'Q4_K_M'; 16 = 'Q5_K_S'; 17 = 'Q5_K_M'
    18 = 'Q6_K'; 19 = 'IQ2_XXS'; 20 = 'IQ2_XS'; 21 = 'Q2_K_S'; 22 = 'IQ3_XS'; 23 = 'IQ3_XXS'; 24 = 'IQ1_S'
    25 = 'IQ4_NL'; 26 = 'IQ3_S'; 27 = 'IQ3_M'; 28 = 'IQ2_S'; 29 = 'IQ2_M'; 30 = 'IQ4_XS'; 31 = 'IQ1_M'
    32 = 'BF16'; 36 = 'TQ1_0'; 37 = 'TQ2_0'; 38 = 'MXFP4'
}
$GgufSizes = @{ 0 = 1; 1 = 1; 2 = 2; 3 = 2; 4 = 4; 5 = 4; 6 = 4; 7 = 1; 10 = 8; 11 = 8; 12 = 8 }

function Read-GgufString($r) { [Text.Encoding]::UTF8.GetString($r.ReadBytes([int]$r.ReadUInt64())) }

function Read-GgufValue($r, [int]$t) {
    switch ($t) {
        0 { return $r.ReadByte() } 1 { return $r.ReadSByte() } 2 { return $r.ReadUInt16() } 3 { return $r.ReadInt16() }
        4 { return $r.ReadUInt32() } 5 { return $r.ReadInt32() } 6 { return $r.ReadSingle() } 7 { return $r.ReadBoolean() }
        8 { return Read-GgufString $r } 10 { return $r.ReadUInt64() } 11 { return $r.ReadInt64() } 12 { return $r.ReadDouble() }
        9 {
            $et = [int]$r.ReadUInt32()
            $n = $r.ReadUInt64()
            if ($et -eq 8) {
                if ($n -gt 64) { for ($i = 0; $i -lt $n; $i++) { [void]$r.BaseStream.Seek([long]$r.ReadUInt64(), 'Current') }; return $null }
                return , @(for ($i = 0; $i -lt $n; $i++) { Read-GgufString $r })
            }
            $sz = $GgufSizes[$et]
            if (-not $sz) { throw 'gguf array' }
            if ($n -gt 1024) { [void]$r.BaseStream.Seek([long]$n * $sz, 'Current'); return $null }
            return , @(for ($i = 0; $i -lt $n; $i++) { Read-GgufValue $r $et })
        }
        default { throw 'gguf type' }
    }
}

function Read-GgufMeta([string]$path) {
    $fs = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
    try {
        $r = [IO.BinaryReader]::new($fs)
        if ($r.ReadUInt32() -ne 0x46554747 -or $r.ReadUInt32() -lt 2) { return $null }
        [void]$r.ReadUInt64()
        $n = $r.ReadUInt64()
        $kv = @{}
        for ($i = 0; $i -lt $n; $i++) {
            $key = Read-GgufString $r
            if ($key.StartsWith('tokenizer.')) { break }
            $kv[$key] = Read-GgufValue $r ([int]$r.ReadUInt32())
        }
    } finally { $fs.Dispose() }

    $arch = [string]$kv['general.architecture']
    $layers = [int]($kv["$arch.block_count"] ?? 0)
    $heads = [int](@($kv["$arch.attention.head_count"])[0] ?? 0)
    $kvHeads = [int](($kv["$arch.attention.head_count_kv"] | Measure-Object -Maximum).Maximum ?? $heads)
    if (-not $kvHeads) { $kvHeads = $heads }
    $embd = [int]($kv["$arch.embedding_length"] ?? 0)
    $kLen = [int]($kv["$arch.attention.key_length"] ?? $(if ($heads) { $embd / $heads } else { 0 }))
    $vLen = [int]($kv["$arch.attention.value_length"] ?? $kLen)

    [pscustomobject]@{
        Name = [string]$kv['general.name']; Arch = $arch; Params = [string]$kv['general.size_label']
        Quant = $FileTypes[[int]($kv['general.file_type'] ?? -1)]; Layers = $layers; CtxMax = [long]($kv["$arch.context_length"] ?? 0)
        Experts = [int]($kv["$arch.expert_count"] ?? 0); ExpertsUsed = [int]($kv["$arch.expert_used_count"] ?? 0)
        KvTok = [double]$layers * $kvHeads * ($kLen + $vLen) * 2
    }
}

$MetaCache = @{}
if (Test-Path $CachePath) {
    try { (Get-Content $CachePath -Raw | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $MetaCache[$_.Name] = $_.Value } } catch {}
}

function Get-Meta($m) {
    $k = "$($m.Path)|$($m.Size)|$($m.Time)"
    if (-not $MetaCache.ContainsKey($k)) {
        $MetaCache[$k] = try { Read-GgufMeta $m.Path } catch { $null }
        try { $MetaCache | ConvertTo-Json -Depth 4 | Set-Content $CachePath -Encoding utf8 } catch {}
    }
    $MetaCache[$k]
}

# --- модели ---------------------------------------------------------------
function Get-QuantFromName([string]$n) {
    $mm = [regex]::Matches($n, '(?i)(?<![a-z0-9])(I?Q\d(_[a-z0-9]+)*|BF16|F16|F32|MXFP4)(?![a-z0-9])')
    if ($mm.Count) { $mm[$mm.Count - 1].Value.ToUpper() } else { '' }
}

function Scan-Models {
    $seen = @{}
    $list = [Collections.Generic.List[object]]::new()
    foreach ($dir in $Cfg.folders) {
        if (-not (Test-Path -LiteralPath $dir -PathType Container)) { continue }
        $mdirs = @(Get-ChildItem -LiteralPath $dir -Directory -Filter 'manifests*' -ErrorAction SilentlyContinue)
        if ($mdirs -and (Test-Path -LiteralPath (Join-Path $dir 'blobs'))) {
            foreach ($md in $mdirs) {
                foreach ($mf in Get-ChildItem -LiteralPath $md.FullName -Recurse -File -ErrorAction SilentlyContinue) {
                    $layer = try { (Get-Content -LiteralPath $mf.FullName -Raw | ConvertFrom-Json).layers | Where-Object mediaType -eq 'application/vnd.ollama.image.model' | Select-Object -First 1 } catch { $null }
                    if (-not $layer) { continue }
                    $blob = Get-Item -LiteralPath (Join-Path $dir ('blobs\' + ($layer.digest -replace ':', '-'))) -ErrorAction SilentlyContinue
                    if (-not $blob -or $seen[$blob.FullName]) { continue }
                    $seen[$blob.FullName] = 1
                    $p = $mf.FullName.Substring($md.FullName.Length + 1).Split('\')
                    $name = if ($p.Count -ne 4) { $mf.Name } elseif ($p[1] -eq 'library') { "$($p[2]):$($p[3])" } elseif ($p[0] -in 'registry.ollama.ai', 'ollama.com') { "$($p[1])/$($p[2]):$($p[3])" } else { "$($p[0])/$($p[1])/$($p[2]):$($p[3])" }
                    $list.Add([pscustomobject]@{ Name = $name; Path = $blob.FullName; Size = $blob.Length; Time = $blob.LastWriteTimeUtc.Ticks; Quant = Get-QuantFromName $name })
                }
            }
            continue
        }
        foreach ($f in Get-ChildItem -LiteralPath $dir -Filter *.gguf -File -Recurse -Attributes !ReparsePoint -ErrorAction SilentlyContinue) {
            if ($f.Name -match 'mmproj' -or $seen[$f.FullName]) { continue }
            $seen[$f.FullName] = 1
            $name = $f.BaseName
            $size = $f.Length
            if ($name -match '^(.*)-(\d{5})-of-(\d{5})$') {
                if ($Matches[2] -ne '00001') { continue }
                $name = $Matches[1]
                $size = (Get-ChildItem -LiteralPath $f.DirectoryName -Filter "$name-*-of-$($Matches[3]).gguf" | Measure-Object Length -Sum).Sum
            }
            $list.Add([pscustomobject]@{ Name = $name; Path = $f.FullName; Size = [long]$size; Time = $f.LastWriteTimeUtc.Ticks; Quant = Get-QuantFromName $name })
        }
    }
    
    $ordered = [Collections.Generic.List[object]]::new()
    if ($Cfg.order.Count -gt 0) {
        foreach ($o in $Cfg.order) {
            $found = $list | Where-Object { $_.Name -eq $o } | Select-Object -First 1
            if ($found) { $ordered.Add($found) }
        }
    }
    foreach ($m in $list) {
        if ($ordered -notcontains $m) { $ordered.Add($m) }
    }
    $script:Models = @($ordered)
}

# --- отрисовка -------------------------------------------------------------
function Rep([string]$ch, [int]$n) { if ($n -gt 0) { $ch * $n } else { '' } }
function Fit([string]$s, [int]$w) { if ($w -le 0) { return '' }; if ($s.Length -gt $w) { return $s.Substring(0, $w - 1) + '…' }; $s.PadRight($w) }
function Tail([string]$s, [int]$w) { if ($s.Length -le $w) { $s } else { '…' + $s.Substring($s.Length - $w + 1) } }
function GB([double]$b) { ($b / 1GB).ToString('0.0') + ' ГБ' }

function Line([object[]]$segs, [int]$w, [string]$fill = '') {
    $sb = [Text.StringBuilder]::new()
    $left = $w
    for ($i = 0; $i -lt $segs.Count -and $left -gt 0; $i += 2) {
        $t = [string]$segs[$i]
        if ($t.Length -gt $left) { $t = if ($left -gt 1) { $t.Substring(0, $left - 1) + '…' } else { '…' } }
        [void]$sb.Append([string]$segs[$i + 1]).Append($t).Append($C.R)
        $left -= $t.Length
    }
    if ($left -gt 0) { [void]$sb.Append($fill).Append(' ' * $left).Append($C.R) }
    $sb.ToString()
}

function SegLen([object[]]$segs) { $n = 0; for ($i = 0; $i -lt $segs.Count; $i += 2) { $n += ([string]$segs[$i]).Length }; $n }
function RightLine([object[]]$segs, [int]$w) { $n = SegLen $segs; if ($n -ge $w) { return Line $segs $w }; (' ' * ($w - $n)) + (Line $segs $n) }

function Box([int]$w, [int]$h, [string]$title, [object[]]$body, [bool]$focus, [string]$badge = '') {
    $bc = if ($focus) { $C.acc } else { $C.line }
    $tc = if ($focus) { $C.B + $C.text } else { $C.mute }
    $iw = $w - 2
    $t = " $title "
    $bd = if ($badge) { " $badge " } else { '' }
    if ($t.Length + $bd.Length -gt $w - 4) { $bd = '' }
    if ($t.Length -gt $w - 4) { $t = Fit $t ($w - 4) }
    $out = [string[]]::new($h)
    $out[0] = "$bc╭─$($C.R)$tc$t$($C.R)$bc$(Rep '─' ($w - 4 - $t.Length - $bd.Length))$($C.R)$($C.dim)$bd$($C.R)$bc─╮$($C.R)"
    for ($i = 1; $i -lt $h - 1; $i++) {
        $l = if ($i - 1 -lt $body.Count -and $body[$i - 1]) { $body[$i - 1] } else { ' ' * $iw }
        $out[$i] = "$bc│$($C.R)$l$bc│$($C.R)"
    }
    $out[$h - 1] = "$bc╰$(Rep '─' $iw)╯$($C.R)"
    , $out
}

function Bar([int]$bw, [double]$scale, [double[]]$parts, [string[]]$colors, [double]$limit) {
    $segs = [Collections.Generic.List[object]]::new()
    if ($bw -le 0 -or $scale -le 0) { return , $segs.ToArray() }
    $ends = @(); $sum = 0
    foreach ($p in $parts) { $sum += $p; $ends += [Math]::Round($sum / $scale * $bw) }
    $lim = if ($limit -gt 0) { [Math]::Round($limit / $scale * $bw) } else { $bw }
    $prev = $null; $run = 0
    for ($i = 0; $i -le $bw; $i++) {
        $col = $null
        if ($i -lt $bw) {
            $col = $C.line
            for ($k = 0; $k -lt $ends.Count; $k++) { if ($i -lt $ends[$k]) { $col = $colors[$k]; break } }
            if ($col -ne $C.line -and $i -ge $lim) { $col = $C.err }
        }
        if ($col -ne $prev -and $run) { $segs.Add((Rep '━' $run)); $segs.Add($prev); $run = 0 }
        $prev = $col; $run++
    }
    , $segs.ToArray()
}

function Keys([object[]]$pairs) {
    $segs = [Collections.Generic.List[object]]::new()
    for ($i = 0; $i -lt $pairs.Count; $i += 2) {
        $segs.Add(" $($pairs[$i]) "); $segs.Add($C.key)
        $segs.Add(" $($pairs[$i + 1])   "); $segs.Add($C.dim)
    }
    , $segs.ToArray()
}

function Gradient([string]$s, [int[]]$a, [int[]]$b) {
    $sb = [Text.StringBuilder]::new()
    for ($i = 0; $i -lt $s.Length; $i++) {
        $t = if ($s.Length -gt 1) { $i / ($s.Length - 1) } else { 0 }
        $rgb = for ($k = 0; $k -lt 3; $k++) { [int]($a[$k] + ($b[$k] - $a[$k]) * $t) }
        [void]$sb.Append((Fg $rgb[0] $rgb[1] $rgb[2])).Append($s[$i])
    }
    [void]$sb.Append($C.R)
    $sb.ToString()
}

$LogoText = @(
    '█   █   ▄▀█ █▀▄▀█ ▄▀█   █▀▀ █▀█ █▀█'
    '█▄▄ █▄▄ █▀█ █ ▀ █ █▀█ ▄ █▄▄ █▀▀ █▀▀'
)
$LogoW = $LogoText[0].Length
$Logo = @($LogoText | ForEach-Object { Gradient $_ @(0, 255, 200) @(180, 100, 255) })
$Spinner = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'

# --- состояние --------------------------------------------------------------
$S = @{
    screen = 'main'; focus = 'models'; cur = 0; top = 0; set = 0; fcur = 0; pcur = 0
    query = ''; search = $false; edit = $null; buf = ''
    msg = ''; msgColor = ''; msgUntil = [datetime]::MinValue
    srv = $null; quitAt = [datetime]::MinValue; dirty = $true; size = ''; spin = -1; quit = $false
    tempPresetName = ''
}
$Tele = @{ ps = $null; h = $null; next = [datetime]::MinValue; gpu = ''; used = 0.0; total = 0.0; util = 0; temp = 0 }
$Http = [Net.Http.HttpClient]::new()
$Http.Timeout = [TimeSpan]::FromSeconds(5)

$SettingsList = @(
    @{ group = 'Модель'; k = 'preset'; label = 'Пресет аргументов' }
    @{ group = 'Модель'; k = 'ctx'; label = 'Контекст' }
    @{ group = 'Модель'; k = 'ngl'; label = 'GPU-слои' }
    @{ group = 'Модель'; k = 'temp'; label = 'Температура' }
    @{ group = 'Модель'; k = 'fa'; label = 'Flash attention' }
    @{ group = 'Модель'; k = 'threads'; label = 'Потоки CPU' }
    @{ group = 'Модель'; k = 'port'; label = 'Порт сервера' }
    @{ group = 'Модель'; k = 'extra'; label = 'Доп. аргументы' }
    @{ group = 'Флаги'; k = 'flag_jinja'; label = 'Jinja (Агент)' }
    @{ group = 'Флаги'; k = 'flag_cpu_moe'; label = 'CPU MoE (RAM)' }
    @{ group = 'Флаги'; k = 'flag_reasoning'; label = 'Откл. раздумья' }
    @{ group = 'Флаги'; k = 'flag_kv_cache'; label = 'Сжать KV-кэш' }
    @{ group = 'Флаги'; k = 'flag_strip_think'; label = 'Вырезать <think>' }
    @{ group = 'Интерфейс'; k = 'theme'; label = 'Тема' }
    @{ group = 'Интерфейс'; k = 'show_gpu'; label = 'Монитор GPU' }
)
$CtxSteps = @(0, 2048, 4096, 8192, 16384, 32768, 65536, 131072)

function Say([string]$text, [string]$color = $C.mute, [int]$sec = 4) {
    $S.msg = $text; $S.msgColor = $color; $S.msgUntil = (Get-Date).AddSeconds($sec)
}

function Get-View {
    if (-not $S.query) { return , @($Models) }
    , @($Models | Where-Object { $_.Name.IndexOf($S.query, [StringComparison]::OrdinalIgnoreCase) -ge 0 })
}

function Get-Current {
    $v = Get-View
    if ($v.Count) { $v[[Math]::Min($S.cur, $v.Count - 1)] }
}

function Apply-Preset([string]$name) {
    $p = $Cfg.presets | Where-Object { $_.name -eq $name } | Select-Object -First 1
    if ($p) {
        $Cfg.extra = $p.args
        $Cfg.activePreset = $name
        Save-Cfg
    }
}

function Show-Setting([string]$k) {
    switch ($k) {
        'preset' { $Cfg.activePreset }
        'ctx' { if ($Cfg.ctx -gt 0) { '{0:N0}' -f [long]$Cfg.ctx } else { 'авто' } }
        'ngl' { if ($Cfg.ngl -lt 0) { 'авто' } elseif ($Cfg.ngl -ge 999) { 'все' } else { "$($Cfg.ngl)" } }
        'temp' { ([double]$Cfg.temp).ToString('0.00', $Inv) }
        'fa' { @{ auto = 'авто'; on = 'вкл'; off = 'выкл' }[[string]$Cfg.fa] }
        'threads' { if ($Cfg.threads -gt 0) { "$($Cfg.threads)" } else { 'авто' } }
        'port' { "$($Cfg.port)" }
        'extra' { if ($Cfg.extra) { [string]$Cfg.extra } else { '—' } }
        'flag_jinja' { if ($Cfg.flag_jinja) { 'ВКЛ' } else { 'выкл' } }
        'flag_cpu_moe' { if ($Cfg.flag_cpu_moe) { 'ВКЛ' } else { 'выкл' } }
        'flag_reasoning' { if ($Cfg.flag_reasoning) { 'ВКЛ' } else { 'выкл' } }
        'flag_kv_cache' { if ($Cfg.flag_kv_cache) { 'ВКЛ' } else { 'выкл' } }
        'flag_strip_think' { if ($Cfg.flag_strip_think) { 'ВКЛ' } else { 'выкл' } }
        'theme' { $Cfg.theme }
        'show_gpu' { if ($Cfg.show_gpu) { 'ВКЛ' } else { 'выкл' } }
    }
}

function Hint-Setting([string]$k) {
    switch ($k) {
        'preset' { 'Enter — управление' }
        'ctx' { $meta = if ($m = Get-Current) { Get-Meta $m }; if ($Cfg.ctx -le 0) { 'авто' } elseif ($meta -and $meta.CtxMax -and $Cfg.ctx -gt $meta.CtxMax) { '> лимита' } }
        'ngl' { if ($Cfg.ngl -lt 0) { 'по памяти' } elseif ($Cfg.ngl -eq 0) { 'CPU' } elseif ($Cfg.ngl -ge 999) { 'всё в GPU' } }
        'temp' { if ($Cfg.temp -le 0.3) { 'точнее' } elseif ($Cfg.temp -ge 1.1) { 'креативнее' } }
        'threads' { if ($Cfg.threads -le 0) { "из $([Environment]::ProcessorCount)" } }
        'port' { 'Enter — ввести' }
        'extra' { 'Enter — ввести' }
        'flag_jinja' { 'для работы Агента' }
        'flag_cpu_moe' { 'для MoE моделей' }
        'flag_reasoning' { 'убирает <think>' }
        'flag_kv_cache' { 'экономит ОЗУ' }
        'flag_strip_think' { 'убирает мысли из ответа' }
        'theme' { 'Enter — сменить' }
        'show_gpu' { 'Enter — переключить' }
    }
}

function Change-Setting([string]$k, [int]$dir, [bool]$big) {
    switch ($k) {
        'preset' {
            $names = @('Custom') + @($Cfg.presets | ForEach-Object { $_.name })
            $idx = [Array]::IndexOf($names, $Cfg.activePreset)
            if ($idx -lt 0) { $idx = 0 }
            $newIdx = ($idx + $dir + $names.Count) % $names.Count
            if ($names[$newIdx] -eq 'Custom') {
                $Cfg.activePreset = 'Custom'
                Save-Cfg
            } else {
                Apply-Preset $names[$newIdx]
            }
        }
        'ctx' { $i = [Array]::IndexOf($CtxSteps, [int]$Cfg.ctx); if ($i -lt 0) { $i = 0 }; $Cfg.ctx = $CtxSteps[[Math]::Clamp($i + $dir, 0, $CtxSteps.Count - 1)] }
        'ngl' { $meta = if ($m = Get-Current) { Get-Meta $m }; $max = if ($meta -and $meta.Layers) { [int]$meta.Layers } else { 99 }; $v = [int]$Cfg.ngl; if ($v -ge 999) { $v = $max }; $v += $dir * $(if ($big) { 4 } else { 1 }); $Cfg.ngl = if ($v -lt -1) { -1 } elseif ($v -ge $max) { 999 } else { $v } }
        'temp' { $step = if ($big) { 0.25 } else { 0.05 }; $Cfg.temp = [Math]::Round([Math]::Clamp([double]$Cfg.temp + $step * $dir, [double]0, [double]2), 2) }
        'fa' { $o = @('auto', 'on', 'off'); $Cfg.fa = $o[([Array]::IndexOf($o, [string]$Cfg.fa) + $dir + 3) % 3] }
        'threads' { $Cfg.threads = [Math]::Clamp([int]$Cfg.threads + $dir, 0, [Environment]::ProcessorCount) }
        'port' { $Cfg.port = [Math]::Clamp([int]$Cfg.port + $dir * $(if ($big) { 10 } else { 1 }), 1024, 65535) }
        'flag_jinja' { $Cfg.flag_jinja = -not $Cfg.flag_jinja }
        'flag_cpu_moe' { $Cfg.flag_cpu_moe = -not $Cfg.flag_cpu_moe }
        'flag_reasoning' { $Cfg.flag_reasoning = -not $Cfg.flag_reasoning }
        'flag_kv_cache' { $Cfg.flag_kv_cache = -not $Cfg.flag_kv_cache }
        'flag_strip_think' { $Cfg.flag_strip_think = -not $Cfg.flag_strip_think }
        'theme' { 
            $keys = @($Themes.Keys)
            $i = [Array]::IndexOf($keys, [string]$Cfg.theme)
            $Cfg.theme = $keys[($i + $dir + $keys.Count) % $keys.Count]
            $script:C = $Themes[$Cfg.theme].Clone()
            $script:C.R = "$E[0m"; $script:C.B = "$E[1m"
            $S.size = '' 
        }
        'show_gpu' { $Cfg.show_gpu = -not $Cfg.show_gpu }
    }
    Save-Cfg
}

function Move-Model([int]$dir) {
    $v = Get-View
    $m = Get-Current
    if (-not $m) { return }
    if (-not $Cfg.order -or $Cfg.order.Count -eq 0) { $Cfg.order = @($Models | ForEach-Object { $_.Name }) }
    
    $idx = [Array]::IndexOf($v, $m)
    $targetIdx = $idx + $dir
    
    if ($targetIdx -ge 0 -and $targetIdx -lt $v.Count) {
        $targetName = $v[$targetIdx].Name
        $fullIdx1 = [Array]::IndexOf($Cfg.order, $m.Name)
        $fullIdx2 = [Array]::IndexOf($Cfg.order, $targetName)
        
        if ($fullIdx1 -ge 0 -and $fullIdx2 -ge 0) {
            $temp = $Cfg.order[$fullIdx1]
            $Cfg.order[$fullIdx1] = $Cfg.order[$fullIdx2]
            $Cfg.order[$fullIdx2] = $temp
            Save-Cfg
            $S.cur = $targetIdx
            Scan-Models
        }
    }
}

# --- блоки экрана ------------------------------------------------------------
function Models-Body([int]$iw, [int]$ih, [bool]$focus) {
    $v = Get-View
    $b = [Collections.Generic.List[string]]::new()
    if ($S.query -or $S.search) {
        $cur = if ($S.search) { '▏' } else { '' }
        $b.Add((Line @(' / ', $C.acc, $S.query, $C.text, $cur, $C.acc) $iw))
        $ih--
    }
    if (-not $v.Count) {
        $b.Add('')
        if ($S.query) { $b.Add((Line @('  Ничего не найдено', $C.mute) $iw)) }
        else { $b.Add((Line @('  Здесь пусто', $C.mute) $iw)); $b.Add((Line @('  F — добавить папку с .gguf', $C.dim) $iw)) }
        return , $b.ToArray()
    }
    if ($S.cur -ge $v.Count) { $S.cur = $v.Count - 1 }
    if ($S.cur -lt $S.top) { $S.top = $S.cur }
    if ($S.cur -ge $S.top + $ih) { $S.top = $S.cur - $ih + 1 }
    $S.top = [Math]::Max(0, [Math]::Min($S.top, $v.Count - $ih))
    $nameW = $iw - 22
    for ($i = $S.top; $i -lt [Math]::Min($v.Count, $S.top + $ih); $i++) {
        $m = $v[$i]
        $last = if ($m.Path -eq $Cfg.model) { '●' } else { ' ' }
        $cached = $MetaCache["$($m.Path)|$($m.Size)|$($m.Time)"]
        $q = if ($cached -and $cached.Quant) { $cached.Quant } else { $m.Quant }
        $tail = $q.PadLeft(9) + (GB $m.Size).PadLeft(9) + ' '
        if ($i -eq $S.cur -and $focus) {
            $b.Add((Line @('▌', ($C.sel + $C.acc), $last, ($C.sel + $C.acc2), ' ', $C.sel, (Fit $m.Name $nameW), ($C.sel + $C.B + $C.text), $tail, ($C.sel + $C.mute)) $iw $C.sel))
        } elseif ($i -eq $S.cur) {
            $b.Add((Line @('›', $C.acc, $last, $C.acc2, ' ', '', (Fit $m.Name $nameW), $C.text, $tail, $C.dim) $iw))
        } else {
            $b.Add((Line @(' ', '', $last, $C.acc2, ' ', '', (Fit $m.Name $nameW), $C.mute, $tail, $C.dim) $iw))
        }
    }
    , $b.ToArray()
}

function KV([string]$label, [string]$value, [int]$iw, [string]$color = $C.text) { Line @('  ', '', (Fit $label 15), $C.dim, $value, $color) $iw }

function Info-Body($m, [int]$iw) {
    $b = [Collections.Generic.List[string]]::new()
    if (-not $m) { $b.Add(''); $b.Add((Line @('  Выбери модель слева', $C.mute) $iw)); return , $b.ToArray() }
    $meta = Get-Meta $m
    $quant = if ($meta -and $meta.Quant) { $meta.Quant } else { $m.Quant }
    $b.Add((Line @('  ', '', $m.Name, ($C.B + $C.acc)) $iw))
    $b.Add((Line @('  ', '', ((@($meta.Params, $quant, (GB $m.Size)) | Where-Object { $_ }) -join '  ·  '), $C.text) $iw))
    $b.Add((Line @('  ', '', (Tail $m.Path ($iw - 4)), $C.dim) $iw))
    $b.Add('')
    if ($meta) {
        if ($meta.Name -and $meta.Name -ne $m.Name) { $b.Add((KV 'Название' $meta.Name $iw)) }
        $b.Add((KV 'Архитектура' $meta.Arch $iw))
        if ($meta.Layers) { $b.Add((KV 'Слои' "$($meta.Layers)" $iw)) }
        if ($meta.CtxMax) { $b.Add((KV 'Макс. контекст' ('{0:N0} ток.' -f $meta.CtxMax) $iw)) }
        if ($meta.Experts) { $b.Add((KV 'Эксперты' "$($meta.Experts), активных $($meta.ExpertsUsed)" $iw)) }
        if ($MetaCache["tpl|$($m.Path)|$($m.Size)|$($m.Time)"] -eq 0) {
            $tplNote = if ($meta.Arch -match '^qwen') { 'нет в файле, подставляется свой' } else { 'нет в файле, агент не сработает' }
            $b.Add((KV 'Шаблон чата' $tplNote $iw $C.warn))
        }
    } else { $b.Add((KV 'Заголовок' 'не удалось прочитать' $iw $C.warn)) }
    $b.Add('')

    $ctx = if ($Cfg.ctx -gt 0) { [long]$Cfg.ctx } else { 4096 }
    $kv = if ($meta) { $meta.KvTok * $ctx } else { 0 }
    $extra = $kv + 0.4GB
    $total = $m.Size + $extra
    $vram = $Tele.total * 1MB
    $usable = if ($vram) { $vram - 1GB } else { 0 }
    $bw = $iw - 19
    $scale = [Math]::Max($total, $vram) * 1.02
    $bar = Bar $bw $scale @($m.Size, $extra) @($C.acc, $C.acc2) $usable
    $b.Add((Line (@('  ', '', (Fit 'Память' 15), $C.dim) + $bar) $iw))
    $ctxLabel = if ($Cfg.ctx -gt 0) { 'контекст' } else { 'контекст (авто)' }
    $legend = @('  ', '', (' ' * 15), '', '━ ', $C.acc, "веса $(GB $m.Size)   ", $C.mute, '━ ', $C.acc2, "$ctxLabel $(GB $extra)", $C.mute)
    $b.Add((Line $legend $iw))
    if (-not $vram) { $b.Add((KV '' 'видеокарта не определена' $iw $C.dim)) }
    elseif ($total -le $usable) { $b.Add((Line @('  ', '', (' ' * 15), '', '● ', $C.ok, "≈ $(GB $total) из $(GB $vram) — влезет целиком", $C.mute) $iw)) }
    else { $b.Add((Line @('  ', '', (' ' * 15), '', '● ', $C.warn, "≈ $(GB $total) из $(GB $vram) — часть уйдёт в RAM", $C.mute) $iw)) }
    , $b.ToArray()
}

function Settings-Screen-Body([int]$iw, [bool]$focus, [int]$ih) {
    $b = [Collections.Generic.List[string]]::new()
    $b.Add('')
    $selLine = 0
    $lastGroup = ''
    for ($i = 0; $i -lt $SettingsList.Count; $i++) {
        $item = $SettingsList[$i]
        if ($item.group -ne $lastGroup) {
            if ($lastGroup -ne '') { $b.Add('') }
            $b.Add((Line @("  ▸ $($item.group)", $C.acc2) $iw))
            $lastGroup = $item.group
        }
        $k = $item.k
        $label = Fit $item.label 20
        $hint = Hint-Setting $k
        $hint = if ($hint) { "   $hint" } else { '' }
        
        $isBool = $k -in 'flag_jinja', 'flag_cpu_moe', 'flag_reasoning', 'flag_kv_cache', 'flag_strip_think', 'show_gpu'
        $valStr = Show-Setting $k
        $valColor = if ($isBool -and $valStr -eq 'ВКЛ') { $C.ok } elseif ($isBool) { $C.dim } else { $C.text }

        if ($i -eq $S.set) { $selLine = $b.Count }
        if ($S.edit -eq $k) {
            $b.Add((Line @('    ▌ ', ($C.sel + $C.acc), $label, ($C.sel + $C.text), $S.buf, ($C.sel + $C.B + $C.text), '▏', ($C.sel + $C.acc)) $iw $C.sel))
        } elseif ($focus -and $i -eq $S.set) {
            $b.Add((Line @('    ▌ ', ($C.sel + $C.acc), $label, ($C.sel + $C.B + $C.text), '‹ ', ($C.sel + $valColor), $valStr, ($C.sel + $C.B + $C.acc), ' ›', ($C.sel + $C.dim), $hint, ($C.sel + $C.dim)) $iw $C.sel))
        } else {
            $b.Add((Line @('      ', '', $label, $C.mute, $valStr, $valColor, $hint, $C.dim) $iw))
        }
    }
    if ($b.Count -le $ih) { return , $b.ToArray() }
    $from = [Math]::Max(0, [Math]::Min($selLine - [int]($ih / 2), $b.Count - $ih))
    , $b.GetRange($from, $ih).ToArray()
}

function Folders-Body([int]$iw) {
    $b = [Collections.Generic.List[string]]::new()
    $b.Add('')
    for ($i = 0; $i -le $Cfg.folders.Count; $i++) {
        $isCur = $i -eq $S.fcur
        $bg = if ($isCur) { $C.sel } else { '' }
        $mark = if ($isCur) { '▌' } else { ' ' }
        if ($i -eq $Cfg.folders.Count) { $b.Add((Line @($mark, ($bg + $C.acc), ' + Добавить папку…', ($bg + $C.acc)) $iw $bg)); continue }
        $f = $Cfg.folders[$i]
        $n = @($Models | Where-Object { $_.Path.StartsWith($f.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase) }).Count
        $right = if (Test-Path -LiteralPath $f -PathType Container) { "$n мод." } else { 'нет папки' }
        $rc = if ($right -eq 'нет папки') { $C.err } else { $C.dim }
        $b.Add((Line @($mark, ($bg + $C.acc), ' ', $bg, (Fit $f ($iw - 16)), ($bg + $C.text), $right.PadLeft(13), ($bg + $rc)) $iw $bg))
    }
    , $b.ToArray()
}

function Presets-Body([int]$iw) {
    $b = [Collections.Generic.List[string]]::new()
    $b.Add('')
    for ($i = 0; $i -le $Cfg.presets.Count; $i++) {
        $isCur = $i -eq $S.pcur
        $bg = if ($isCur) { $C.sel } else { '' }
        $mark = if ($isCur) { '▌' } else { ' ' }
        $nameW = [Math]::Min(20, $iw - 10)
        if ($i -eq $Cfg.presets.Count) {
            if ($S.edit -eq 'preset_name_new') {
                $b.Add((Line @('▌', ($C.sel + $C.acc), ' Имя: ', ($C.sel + $C.dim), $S.buf, ($C.sel + $C.B + $C.text), '▏', ($C.sel + $C.acc)) $iw $C.sel))
            } elseif ($S.edit -eq 'preset_args_new') {
                $b.Add((Line @('▌', ($C.sel + $C.acc), ' ', $C.sel, (Fit $S.tempPresetName $nameW), ($C.sel + $C.text), ' Аргументы: ', ($C.sel + $C.dim), $S.buf, ($C.sel + $C.B + $C.text), '▏', ($C.sel + $C.acc)) $iw $C.sel))
            } else {
                $b.Add((Line @($mark, ($bg + $C.acc), ' + Добавить пресет…', ($bg + $C.acc)) $iw $bg))
            }
            continue
        }
        $p = $Cfg.presets[$i]
        if ($isCur -and $S.edit -eq 'preset_args_edit') {
            $b.Add((Line @('▌', ($C.sel + $C.acc), ' ', $C.sel, (Fit $p.name $nameW), ($C.sel + $C.text), ' ', $C.sel, $S.buf, ($C.sel + $C.B + $C.text), '▏', ($C.sel + $C.acc)) $iw $C.sel))
            continue
        }
        $pa = if ($p.args) { $p.args } else { '(пусто)' }
        $active = if ($p.name -eq $Cfg.activePreset) { '●' } else { ' ' }
        $b.Add((Line @($mark, ($bg + $C.acc), $active, ($bg + $C.ok), ' ', $bg, (Fit $p.name $nameW), ($bg + $C.text), ' ', $bg, (Fit $pa ($iw - $nameW - 5)), ($bg + $C.dim)) $iw $bg))
    }
    , $b.ToArray()
}

function Header([int]$W) {
    $rows = [string[]]::new(4)
    $rows[0] = ''
    $rw = $W - 2 - $LogoW - 3
    $gpu = @()
    if ($Tele.total -and $Cfg.show_gpu) {
        $gpu = @($Tele.gpu, $C.acc2, '  [', $C.dim) + (Bar 10 $Tele.total @($Tele.used) @($C.acc) 0) +
        @(('  {0:0.0}/{1:0.0}GB' -f ($Tele.used / 1024), ($Tele.total / 1024)), $C.text, "  $($Tele.util)%  $($Tele.temp)°C ", $C.warn)
    } else {
        $gpu = @('', $C.dim)
    }
    $sv = $S.srv
    $srv = if (-not $sv) { @('○  ', $C.dim, 'сервер выключен', $C.dim) }
    elseif ($sv.Ready) { @('●  ', $C.ok, $sv.Url, $C.text, "   $($sv.Name)", $C.mute) }
    else { @("$($Spinner[$S.spin % 10])  ", $C.warn, "загрузка $($sv.Name)", $C.warn) }
    
    $rows[1] = '  ' + $Logo[0] + '   ' + (RightLine $gpu $rw)
    $rows[2] = '  ' + $Logo[1] + '   ' + (RightLine $srv $rw)
    $rows[3] = if ($S.msg) { '  ' + (Line @('▸ ', $S.msgColor, $S.msg, $S.msgColor) ($W - 2)) }
    elseif (-not $CliExe) { '  ' + (Line @('▸ llama.cpp не найден: winget install llama.cpp', $C.err) ($W - 2)) }
    elseif ($S.strays) { '  ' + (Line @("▸ Висят старые процессы llama ($($S.strays)) — занимают память. K — остановить", $C.warn) ($W - 2)) }
    else { '' }
    , $rows
}

function Footer([int]$W) {
    if ($S.edit) { $k = Keys @('Enter', 'сохранить', 'Esc', 'отмена') }
    elseif ($S.search) { $k = Keys @('Enter', 'готово', 'Esc', 'сбросить', '↑↓', 'выбор') }
    elseif ($S.screen -eq 'folders') { $k = Keys @('Enter', 'добавить', 'Del', 'убрать', 'R', 'пересканировать', 'Esc', 'назад') }
    elseif ($S.screen -eq 'presets') { $k = Keys @('Space', 'включить', 'Enter', 'изменить', 'A', 'новый', 'Del', 'удалить', 'Esc', 'назад') }
    elseif ($S.screen -eq 'settings') { $k = Keys @('↑↓', 'параметр', '←→', 'изменить', 'Enter', 'ввод/тумблер', 'Esc', 'назад') }
    else {
        $p = @('Enter', 'чат', 'S', 'сервер', 'A', 'агент', 'C', 'настройки', 'P', 'пресеты')
        if ($S.srv) { $p += @('X', 'стоп сервер') }
        if ($S.srv -and $S.srv.Ready) { $p += @('O', 'браузер') }
        $p += @('/', 'поиск', 'F', 'папки', 'Shift↑↓', 'сорт', 'Q', 'выход')
        $k = Keys $p
    }
    ' ' + (Line $k ($W - 1))
}

function Render {
    $W = [Console]::WindowWidth - 1
    $H = [Console]::WindowHeight
    $size = "$W x $H"
    $clear = $size -ne $S.size
    $S.size = $size
    $L = [string[]]::new($H)

    if ($W -lt 72 -or $H -lt 22) {
        $L[[int]($H / 2)] = Line @('  Окно маловато — растяни до 72×22', $C.mute) $W
    }
    else {
        $hd = Header $W
        for ($i = 0; $i -lt 4; $i++) { $L[$i] = $hd[$i] }
        $bodyH = $H - 6
        if ($S.screen -eq 'folders') {
            $box = Box ($W - 1) $bodyH 'Папки с моделями' (Folders-Body ($W - 3)) $true "$($Models.Count) моделей"
            for ($i = 0; $i -lt $bodyH; $i++) { $L[4 + $i] = ' ' + $box[$i] }
        }
        elseif ($S.screen -eq 'presets') {
            $box = Box ($W - 1) $bodyH 'Пресеты аргументов' (Presets-Body ($W - 3)) $true "$($Cfg.presets.Count) шт."
            for ($i = 0; $i -lt $bodyH; $i++) { $L[4 + $i] = ' ' + $box[$i] }
        }
        elseif ($S.screen -eq 'settings') {
            $box = Box ($W - 1) $bodyH 'Настройки лаунчера' (Settings-Screen-Body ($W - 3) $true ($bodyH - 2)) $true 'Глобальные'
            for ($i = 0; $i -lt $bodyH; $i++) { $L[4 + $i] = ' ' + $box[$i] }
        }
        else {
            $lw = [Math]::Max(40, [int][Math]::Floor(($W - 1) * 0.44))
            $rw = $W - 1 - $lw - 1
            $v = Get-View
            $badge = if ($v.Count) { "$([Math]::Min($S.cur + 1, $v.Count))/$($v.Count)" } else { '' }
            $left = Box $lw $bodyH 'Модели' (Models-Body ($lw - 2) ($bodyH - 2) ($S.focus -eq 'models')) ($S.focus -eq 'models') $badge
            $info = Box $rw $bodyH 'Информация о модели' (Info-Body (Get-Current) ($rw - 2)) $false
            for ($i = 0; $i -lt $bodyH; $i++) { $L[4 + $i] = ' ' + $left[$i] + ' ' + $info[$i] }
        }
        $L[$H - 1] = Footer $W
    }

    $sb = [Text.StringBuilder]::new()
    [void]$sb.Append("$E[?2026h")
    if ($clear) { [void]$sb.Append("$E[2J") }
    for ($i = 0; $i -lt $H; $i++) { [void]$sb.Append("$E[$($i + 1);1H").Append($L[$i]).Append("$E[0m$E[K") }
    [void]$sb.Append("$E[?2026l")
    [Console]::Out.Write($sb.ToString())
    [Console]::Out.Flush()
}

# --- процессы --------------------------------------------------------------------
function Enter-Tui {
    [HdNative]::RestoreConsole()
    [Console]::TreatControlCAsInput = $true
    [Console]::Out.Write("$E[?1049h$E[?25l$E[2J")
    $S.size = ''; $S.dirty = $true
}
function Exit-Tui {
    [Console]::Out.Write("$E[0m$E[?25h$E[?1049l")
    [HdNative]::RestoreConsole()
}

function Use-Native {
    if ('HdNative' -as [type]) { return }
    Add-Type -TypeDefinition @'
using System;
using System.IO;
using System.Text;
using System.Runtime.InteropServices;
public static class HdNative {
    static readonly int[] Sz = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    static void Skip(BinaryReader r, uint t) {
        var s = r.BaseStream;
        if (t == 8) { s.Seek((long)r.ReadUInt64(), SeekOrigin.Current); return; }
        if (t == 9) {
            uint et = r.ReadUInt32(); ulong c = r.ReadUInt64();
            if (et == 8) { for (ulong j = 0; j < c; j++) s.Seek((long)r.ReadUInt64(), SeekOrigin.Current); }
            else s.Seek((long)c * Sz[et], SeekOrigin.Current);
            return;
        }
        s.Seek(Sz[t], SeekOrigin.Current);
    }
    public static int HasChatTemplate(string path) {
        try {
            using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 16))
            using (var r = new BinaryReader(fs)) {
                if (r.ReadUInt32() != 0x46554747 || r.ReadUInt32() < 2) return -1;
                r.ReadUInt64();
                ulong n = r.ReadUInt64();
                for (ulong i = 0; i < n; i++) {
                    string key = Encoding.UTF8.GetString(r.ReadBytes((int)r.ReadUInt64()));
                    if (key == "tokenizer.chat_template") return 1;
                    Skip(r, r.ReadUInt32());
                }
                return 0;
            }
        } catch { return -1; }
    }

    public delegate bool Handler(uint type);
    [DllImport("kernel32.dll")] static extern bool SetConsoleCtrlHandler(Handler h, bool add);
    static readonly Handler swallow = t => t <= 1;
    public static void BlockCtrlC(bool on) { SetConsoleCtrlHandler(swallow, on); }

    [DllImport("kernel32.dll")] static extern IntPtr GetStdHandle(int n);
    [DllImport("kernel32.dll")] static extern bool GetConsoleMode(IntPtr h, out uint mode);
    [DllImport("kernel32.dll")] static extern bool SetConsoleMode(IntPtr h, uint mode);
    static uint inMode, outMode;
    static bool saved;
    public static void SaveConsole() {
        saved = GetConsoleMode(GetStdHandle(-10), out inMode) & GetConsoleMode(GetStdHandle(-11), out outMode);
    }
    public static void RestoreConsole() {
        if (!saved) return;
        SetConsoleMode(GetStdHandle(-10), inMode);
        SetConsoleMode(GetStdHandle(-11), outMode);
    }

    [StructLayout(LayoutKind.Sequential)] struct Basic {
        public long a, b; public uint flags; public UIntPtr c, d; public uint e; public UIntPtr f; public uint g, h;
    }
    [StructLayout(LayoutKind.Sequential)] struct Extended {
        public Basic basic; public ulong i1, i2, i3, i4, i5, i6; public UIntPtr m1, m2, m3, m4;
    }
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr attr, string name);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int cls, ref Extended info, uint len);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    static IntPtr job;
    public static bool KillWithMe(IntPtr process) {
        if (job == IntPtr.Zero) {
            job = CreateJobObject(IntPtr.Zero, null);
            var info = new Extended();
            info.basic.flags = 0x2000;
            SetInformationJobObject(job, 9, ref info, (uint)Marshal.SizeOf(typeof(Extended)));
        }
        return AssignProcessToJobObject(job, process);
    }
}
'@
}

function Set-CtrlCBlock([bool]$on) { Use-Native; [HdNative]::BlockCtrlC($on) }

function Get-ChatTemplateState($m) {
    $k = "tpl|$($m.Path)|$($m.Size)|$($m.Time)"
    if (-not $MetaCache.ContainsKey($k)) {
        Use-Native
        $MetaCache[$k] = [HdNative]::HasChatTemplate($m.Path)
        try { $MetaCache | ConvertTo-Json -Depth 4 | Set-Content $CachePath -Encoding utf8 } catch {}
    }
    [int]$MetaCache[$k]
}

function Get-TemplateFix($m) {
    $meta = Get-Meta $m
    if ($meta -and $meta.Arch -match '^qwen' -and (Get-ChatTemplateState $m) -eq 0) { Join-Path $Root 'templates\qwen.jinja' }
}

function Get-Strays {
    $own = if ($S.srv) { $S.srv.P.Id } else { -1 }
    @(Get-Process llama-server, llama-cli -ErrorAction SilentlyContinue | Where-Object Id -ne $own)
}

function Build-Args($m, [bool]$server) {
    $a = [Collections.Generic.List[string]]::new()
    $a.AddRange([string[]]@('-m', $m.Path))
    if ($Cfg.ctx -gt 0) { $a.AddRange([string[]]@('-c', "$($Cfg.ctx)")) }
    if ($Cfg.ngl -ge 999) { $a.AddRange([string[]]@('-ngl', 'all')) } elseif ($Cfg.ngl -ge 0) { $a.AddRange([string[]]@('-ngl', "$($Cfg.ngl)")) }
    if ($Cfg.fa -ne 'auto') { $a.AddRange([string[]]@('-fa', $Cfg.fa)) }
    if ($Cfg.threads -gt 0) { $a.AddRange([string[]]@('-t', "$($Cfg.threads)")) }
    $a.AddRange([string[]]@('--temp', ([double]$Cfg.temp).ToString($Inv)))
    
    if ($Cfg.flag_jinja) { $a.Add('--jinja') }
    if ($Cfg.flag_cpu_moe) { $a.Add('--cpu-moe') }
    if ($Cfg.flag_reasoning) { $a.Add('--reasoning'); $a.Add('off') }
    if ($Cfg.flag_kv_cache) {
        $a.AddRange([string[]]@('-ctk', 'q8_0', '-ctv', 'q8_0'))
        if ($Cfg.fa -eq 'auto') { $a.AddRange([string[]]@('-fa', 'on')) }
    }

    $tpl = Get-TemplateFix $m
    if ($tpl) { $a.AddRange([string[]]@('--chat-template-file', $tpl)) }
    if ($server) { $a.AddRange([string[]]@('--host', '127.0.0.1', '--port', "$($Cfg.port)", '--log-file', $LogPath)) }
    foreach ($x in [regex]::Matches([string]$Cfg.extra, '"[^"]*"|\S+')) { $a.Add($x.Value.Trim('"')) }
    , $a.ToArray()
}

# --- агент -------------------------------------------------------------------
$script:AgentSandbox = ''

function ToolDef([string]$name, [string]$desc, [hashtable]$props) {
    @{ type = 'function'; function = @{ name = $name; description = $desc; parameters = @{ type = 'object'; properties = $props; required = @($props.Keys) } } }
}
$AgentTools = @(
    (ToolDef 'list_dir' 'List files and folders. Path is relative to the workspace, "." is the root.' @{ path = @{ type = 'string' } })
    (ToolDef 'read_file' 'Read a text file from the workspace.' @{ path = @{ type = 'string' } })
    (ToolDef 'write_file' 'Create or overwrite a text file in the workspace with the full content.' @{ path = @{ type = 'string' }; content = @{ type = 'string' } })
    (ToolDef 'run_file' 'Run a .py or .ps1 file from the workspace and return its output. The user must approve every run.' @{ path = @{ type = 'string' } })
)

function Resolve-AgentPath([string]$sandbox, [string]$rel) {
    $root = [IO.Path]::GetFullPath($sandbox).TrimEnd('\') + '\'
    $full = [IO.Path]::GetFullPath([IO.Path]::Combine($root, $(if ($rel) { $rel } else { '.' })))
    if (($full.TrimEnd('\') + '\').StartsWith($root, [StringComparison]::OrdinalIgnoreCase)) { $full }
}

function Limit-Text([string]$s, [int]$max) {
    if ($s.Length -le $max) { $s } else { $s.Substring(0, $max) + "`n…(cut, $($s.Length) chars total)" }
}

function Invoke-AgentTool([string]$name, $fa, [string]$sandbox) {
    try {
        $p = Resolve-AgentPath $sandbox ([string]$fa.path)
        if (-not $p) { return 'ERROR: the path is outside the workspace' }
        switch ($name) {
            'list_dir' {
                if (-not (Test-Path -LiteralPath $p -PathType Container)) { return 'ERROR: folder not found' }
                $items = Get-ChildItem -LiteralPath $p -Force | ForEach-Object { if ($_.PSIsContainer) { "$($_.Name)/" } else { "$($_.Name)  ($($_.Length) bytes)" } }
                if ($items) { return $items -join "`n" } else { return '(empty folder)' }
            }
            'read_file' {
                if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { return 'ERROR: file not found' }
                return Limit-Text ([IO.File]::ReadAllText($p)) 20000
            }
            'write_file' {
                $dir = Split-Path $p -Parent
                if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
                $text = [string]$fa.content
                [IO.File]::WriteAllText($p, $text, [Text.UTF8Encoding]::new($false))
                return "OK: wrote $($text.Length) chars to $($fa.path)"
            }
            'run_file' {
                if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { return 'ERROR: file not found' }
                $ext = [IO.Path]::GetExtension($p).ToLower()
                if ($ext -notin '.py', '.ps1') { return 'ERROR: only .py and .ps1 files can be run' }
                [Console]::Write(" $($C.warn)? Запустить $($fa.path)? (y/N) $($C.R)")
                if ([Console]::ReadLine() -notmatch '^(y|д|yes|да)$') { return 'DENIED: the user did not allow running this file' }
                Push-Location -LiteralPath $sandbox
                try {
                    $out = if ($ext -eq '.py') { & python $p 2>&1 | Out-String } else { & pwsh -NoProfile -File $p 2>&1 | Out-String }
                    return "EXIT CODE $LASTEXITCODE`n" + (Limit-Text $out 8000)
                }
                finally { Pop-Location }
            }
            default { return "ERROR: unknown tool $name" }
        }
    }
    catch { return "ERROR: $($_.Exception.Message)" }
}

function Invoke-Llm([string]$url, $messages) {
    $body = @{ messages = $messages; tools = $AgentTools; temperature = [double]$Cfg.temp; stream = $false } | ConvertTo-Json -Depth 30 -Compress
    $sc = 0
    $r = Invoke-RestMethod -Uri "$url/v1/chat/completions" -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($body)) `
        -ContentType 'application/json; charset=utf-8' -TimeoutSec 900 -SkipHttpErrorCheck -StatusCodeVariable sc
    if ($sc -ge 400) { throw $(if ($r.error.message) { $r.error.message } else { "HTTP $sc" }) }
    $r.choices[0].message
}

function Start-AgentChat($m) {
    if (-not ($S.srv -and $S.srv.Ready)) { Say 'Агенту нужен сервер: сначала S, дождись запуска, потом A' $C.err 5; return }
    if (-not ($script:AgentSandbox -and (Test-Path -LiteralPath $script:AgentSandbox))) {
        $p = Pick-Folder 'Рабочая папка агента: он сможет читать и менять файлы только в ней'
        $S.size = ''
        if (-not $p) { return }
        $script:AgentSandbox = $p
    }
    $sandbox = $script:AgentSandbox
    $url = $S.srv.Url

    Exit-Tui
    Set-CtrlCBlock $true
    [Console]::Out.Write("`n $($C.acc)▌$($C.R) $($C.B)$($C.text)Агент$($C.R)   $($C.acc)$($S.srv.Name)$($C.R)   $($C.dim)папка $sandbox$($C.R)`n")
    [Console]::Out.Write(" $($C.dim)/exit — назад   /clear — новый диалог   /folder — сменить папку$($C.R)`n")

    $sys = "You are a coding agent on Windows. Your workspace is the folder '$sandbox'; all paths are relative to it. " +
    "Use the tools to look at and change files instead of guessing. Write complete file contents. " +
    "Reply in the user's language. When the task is done, give a short summary."
    $messages = [Collections.Generic.List[object]]::new()
    $messages.Add(@{ role = 'system'; content = $sys })

    try {
        while ($true) {
            [Console]::Out.Write("`n $($C.acc)›$($C.R) ")
            $q = [Console]::ReadLine()
            if ($null -eq $q -or $q.Trim() -eq '/exit') { break }
            $q = $q.Trim()
            if (-not $q) { continue }
            if ($q -eq '/clear') { $messages.RemoveRange(1, $messages.Count - 1); [Console]::Out.Write(" $($C.dim)Диалог очищен$($C.R)`n"); continue }
            if ($q -eq '/folder') {
                $p = Pick-Folder 'Рабочая папка агента: он сможет читать и менять файлы только в ней'
                if ($p) { $script:AgentSandbox = $p; [Console]::Out.Write(" $($C.dim)Теперь папка $p — начни заново через /exit и A$($C.R)`n") }
                continue
            }
            $messages.Add(@{ role = 'user'; content = $q })

            for ($step = 0; $step -lt 20; $step++) {
                [Console]::Out.Write(" $($C.dim)думает…$($C.R)")
                try { $msg = Invoke-Llm $url $messages }
                catch {
                    [Console]::Out.Write("`r$E[K $($C.err)Ошибка: $($_.Exception.Message)$($C.R)`n")
                    $messages.RemoveAt($messages.Count - 1)
                    break
                }
                [Console]::Out.Write("`r$E[K")
                $text = [string]$msg.content
                if ($Cfg.flag_strip_think) { $text = ($text -replace '(?s)<think>.*?</think>', '' -replace '(?s)<think>.*$', '').Trim() }
                $calls = @($msg.tool_calls | Where-Object { $_ })
                if ($text) { [Console]::Out.Write("`n $($C.text)$text$($C.R)`n") }
                if (-not $calls.Count) {
                    if (-not $text) { [Console]::Out.Write(" $($C.warn)Пустой ответ. Попробуй переформулировать или увеличь контекст.$($C.R)`n") }
                    $messages.Add(@{ role = 'assistant'; content = $text })
                    break
                }
                $messages.Add(@{ role = 'assistant'; content = $text; tool_calls = $msg.tool_calls })
                foreach ($call in $calls) {
                    $fa = try { $call.function.arguments | ConvertFrom-Json } catch { $null }
                    [Console]::Out.Write(" $($C.acc2)→ $($call.function.name)$($C.R) $($C.mute)$($fa.path)$($C.R)`n")
                    $res = if ($fa) { Invoke-AgentTool $call.function.name $fa $sandbox } else { 'ERROR: tool arguments are not valid JSON' }
                    $first = ($res -split "`n")[0]
                    $col = if ($res -match '^(ERROR|DENIED)') { $C.err } else { $C.dim }
                    [Console]::Out.Write("   $col$(Limit-Text $first 100)$($C.R)`n")
                    $messages.Add(@{ role = 'tool'; tool_call_id = [string]$call.id; content = $res })
                }
            }
        }
    }
    finally { Set-CtrlCBlock $false }
    Enter-Tui
}

function Start-Chat($m) {
    if (-not $CliExe) { Say 'llama-cli не найден — поставь: winget install llama.cpp' $C.err 6; return }
    $Cfg.model = $m.Path
    Save-Cfg
    $a = Build-Args $m $false
    Exit-Tui
    $meta = Get-Meta $m
    $info = (@($meta.Params, $(if ($meta.Quant) { $meta.Quant } else { $m.Quant }), "контекст $(Show-Setting 'ctx')") | Where-Object { $_ }) -join '  ·  '
    [Console]::Out.Write("`n $($C.acc)▌$($C.R) $($C.B)$($C.text)$($m.Name)$($C.R)   $($C.acc)$info$($C.R)`n")
    [Console]::Out.Write(" $($C.dim)/exit — назад в лаунчер   Ctrl+C — прервать ответ   /clear — новый диалог$($C.R)`n`n")
    Set-CtrlCBlock $true
    try { & $CliExe @a } finally { Set-CtrlCBlock $false; [HdNative]::RestoreConsole() }
    if ($LASTEXITCODE -notin 0, 130, -1073741510) { [void](Read-Host "`n  llama-cli завершился с кодом $LASTEXITCODE. Enter — назад") }
    Enter-Tui
}

function Start-Server($m) {
    if (-not $SrvExe) { Say 'llama-server не найден — поставь: winget install llama.cpp' $C.err 6; return }
    if ($S.srv) { Stop-Server }
    $busy = Get-NetTCPConnection -LocalPort $Cfg.port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($busy) {
        $pn = (Get-Process -Id $busy.OwningProcess -ErrorAction SilentlyContinue).Name
        Say "Порт $($Cfg.port) занят ($pn, PID $($busy.OwningProcess)). K — убить старые llama, или смени порт" $C.err 10
        return
    }
    $Cfg.model = $m.Path
    Save-Cfg
    Remove-Item $LogPath -ErrorAction SilentlyContinue
    $psi = [Diagnostics.ProcessStartInfo]::new($SrvExe)
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $a = Build-Args $m $true
    foreach ($x in $a) { $psi.ArgumentList.Add($x) }
    $p = [Diagnostics.Process]::Start($psi)
    try { Use-Native; [void][HdNative]::KillWithMe($p.Handle) } catch {}
    [void]$p.StandardOutput.BaseStream.CopyToAsync([IO.Stream]::Null)
    [void]$p.StandardError.BaseStream.CopyToAsync([IO.Stream]::Null)
    $S.srv = @{ P = $p; Name = $m.Name; Url = "http://127.0.0.1:$($Cfg.port)"; Ready = $false; Task = $null; Next = [datetime]::MinValue }
    Say "Запускаю сервер с $($m.Name)…" $C.warn 3
}

function Stop-Server {
    if (-not $S.srv) { return }
    try { $S.srv.P.Kill($true); [void]$S.srv.P.WaitForExit(3000) } catch {}
    $S.srv = $null
    Say 'Сервер остановлен' $C.mute
}

function Update-Server {
    $sv = $S.srv
    if (-not $sv) { return $false }
    if ($sv.P.HasExited) {
        $why = Get-Content $LogPath -Tail 60 -ErrorAction SilentlyContinue | Where-Object { $_ -match 'error|failed|unable|out of memory' } | Select-Object -Last 1
        $why = if ($why) { ': ' + ($why -replace '^\S+\s+\S+\s+', '').Trim() } else { " (код $($sv.P.ExitCode))" }
        Say "Сервер остановился$why" $C.err 12
        $S.srv = $null
        return $true
    }
    if ($sv.Ready) { return $false }
    if ($sv.Task) {
        if ($sv.Task.IsCompleted) {
            $ok = $sv.Task.Status -eq 'RanToCompletion' -and $sv.Task.Result.IsSuccessStatusCode
            $sv.Task = $null
            if ($ok) {
                $sv.Ready = $true
                Say "Сервер готов — открываю $($sv.Url)" $C.ok 6
                Start-Process $sv.Url
                return $true
            }
        }
    } elseif ((Get-Date) -ge $sv.Next) {
        $sv.Task = $Http.GetAsync("$($sv.Url)/health")
        $sv.Next = (Get-Date).AddMilliseconds(400)
    }
    $frame = [int]([Math]::Floor([DateTime]::Now.Ticks / 1000000) % 10)
    if ($frame -ne $S.spin) { $S.spin = $frame; return $true }
    $false
}

function Update-Tele {
    if (-not $SmiExe -or -not $Cfg.show_gpu) { return $false }
    if ($Tele.h) {
        if (-not $Tele.h.IsCompleted) { return $false }
        $out = try { $Tele.ps.EndInvoke($Tele.h) } catch { $null }
        $Tele.h = $null
        $Tele.next = (Get-Date).AddSeconds(2)
        $p = "$($out | Select-Object -First 1)" -split ',\s*'
        if ($p.Count -ge 5) {
            $Tele.gpu = $p[0] -replace '^NVIDIA\s+', '' -replace '^GeForce\s+', ''
            $Tele.used = [double]$p[1]; $Tele.total = [double]$p[2]; $Tele.util = [int][double]::Parse($p[3], $Inv); $Tele.temp = [int][double]::Parse($p[4], $Inv)
            return $true
        }
        return $false
    }
    if ((Get-Date) -ge $Tele.next) {
        if (-not $Tele.ps) { $Tele.ps = [powershell]::Create().AddScript("& '$SmiExe' --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits") }
        $Tele.h = $Tele.ps.BeginInvoke()
    }
    $false
}

function Pick-Folder([string]$Description = 'Папка с моделями .gguf') {
    Add-Type -AssemblyName System.Windows.Forms
    $owner = [Windows.Forms.Form]::new()
    $owner.TopMost = $true; $owner.ShowInTaskbar = $false; $owner.Opacity = 0
    $owner.Show(); $owner.Activate()
    $d = [Windows.Forms.FolderBrowserDialog]::new()
    $d.Description = $Description
    $d.UseDescriptionForTitle = $true
    try { if ($d.ShowDialog($owner) -eq 'OK') { $d.SelectedPath } } finally { $d.Dispose(); $owner.Dispose() }
}

# --- клавиши -----------------------------------------------------------------------
function On-Key([ConsoleKeyInfo]$k) {
    $key = $k.Key
    $shift = [bool]($k.Modifiers -band [ConsoleModifiers]::Shift)
    if (($k.Modifiers -band [ConsoleModifiers]::Control) -and $key -eq 'C') { $S.quit = $true; return }

    if ($S.edit) {
        switch ($key) {
            'Escape' { $S.edit = $null }
            'Enter' {
                if ($S.edit -eq 'port') {
                    $n = 0
                    if ([int]::TryParse($S.buf, [ref]$n) -and $n -ge 1 -and $n -le 65535) { $Cfg.port = $n } else { Say 'Порт — число от 1 до 65535' $C.err }
                } elseif ($S.edit -eq 'preset_name_new') {
                    $name = $S.buf.Trim()
                    if (-not $name) { Say 'Имя не может быть пустым' $C.err; return }
                    if ($Cfg.presets | Where-Object { $_.name -eq $name }) { Say 'Пресет с таким именем уже есть' $C.err; return }
                    $S.tempPresetName = $name
                    $S.edit = 'preset_args_new'
                    $S.buf = ''
                    return
                } elseif ($S.edit -eq 'preset_args_new') {
                    $Cfg.presets = @($Cfg.presets) + [pscustomobject]@{ name = $S.tempPresetName; args = $S.buf.Trim() }
                    Apply-Preset $S.tempPresetName
                    $S.pcur = $Cfg.presets.Count - 1
                } elseif ($S.edit -eq 'preset_args_edit') {
                    if ($S.pcur -lt $Cfg.presets.Count) {
                        $Cfg.presets[$S.pcur].args = $S.buf.Trim()
                        Apply-Preset $Cfg.presets[$S.pcur].name
                    }
                } else {
                    $Cfg.extra = $S.buf.Trim()
                    $Cfg.activePreset = 'Custom'
                }
                Save-Cfg
                $S.edit = $null
            }
            'Backspace' { if ($S.buf) { $S.buf = $S.buf.Substring(0, $S.buf.Length - 1) } }
            default { if (-not [char]::IsControl($k.KeyChar)) { $S.buf += $k.KeyChar } }
        }
        return
    }

    if ($S.search) {
        switch ($key) {
            'Escape' { $S.query = ''; $S.search = $false; $S.cur = 0 }
            'Enter' { $S.search = $false }
            'Backspace' { if ($S.query) { $S.query = $S.query.Substring(0, $S.query.Length - 1); $S.cur = 0 } }
            'UpArrow' { $S.cur = [Math]::Max(0, $S.cur - 1) }
            'DownArrow' { $S.cur++ }
            default { if (-not [char]::IsControl($k.KeyChar)) { $S.query += $k.KeyChar; $S.cur = 0 } }
        }
        return
    }

    if ($S.screen -eq 'folders') {
        $n = $Cfg.folders.Count
        switch ($key) {
            'UpArrow' { $S.fcur = [Math]::Max(0, $S.fcur - 1) }
            'DownArrow' { $S.fcur = [Math]::Min($n, $S.fcur + 1) }
            { $_ -in 'Escape', 'F' } { $S.screen = 'main' }
            'R' { Scan-Models; Say "Найдено моделей: $($Models.Count)" $C.ok }
            { $_ -in 'Delete', 'Backspace', 'D' } {
                if ($S.fcur -lt $n) {
                    $gone = $Cfg.folders[$S.fcur]
                    $Cfg.folders = @($Cfg.folders | Where-Object { $_ -ne $gone })
                    Save-Cfg; Scan-Models
                    $S.fcur = [Math]::Min($S.fcur, $Cfg.folders.Count)
                    Say "Убрана папка $gone" $C.mute
                }
            }
            { $_ -in 'Enter', 'A', 'Insert' } {
                $p = Pick-Folder
                $S.size = ''
                if ($p -and $p -notin $Cfg.folders) {
                    $Cfg.folders += $p
                    Save-Cfg
                    $before = $Models.Count
                    Scan-Models
                    Say "Добавлена папка, новых моделей: $($Models.Count - $before)" $C.ok
                }
            }
        }
        return
    }

    if ($S.screen -eq 'presets') {
        $n = $Cfg.presets.Count
        switch ($key) {
            'UpArrow' { $S.pcur = [Math]::Max(0, $S.pcur - 1) }
            'DownArrow' { $S.pcur = [Math]::Min($n, $S.pcur + 1) }
            'Escape' { $S.screen = 'main' }
            { $_ -in 'Delete', 'Backspace', 'D' } {
                if ($S.pcur -lt $n -and $n -gt 1) {
                    $gone = $Cfg.presets[$S.pcur]
                    $Cfg.presets = @($Cfg.presets | Where-Object { $_.name -ne $gone.name })
                    if ($Cfg.activePreset -eq $gone.name) { $Cfg.activePreset = 'Custom' }
                    Save-Cfg
                    $S.pcur = [Math]::Min($S.pcur, $Cfg.presets.Count)
                    Say "Удален пресет $($gone.name)" $C.mute
                } else { Say 'Нельзя удалить последний пресет' $C.err }
            }
            'Enter' {
                if ($S.pcur -eq $n) {
                    $S.edit = 'preset_name_new'; $S.buf = ''
                } else {
                    $S.edit = 'preset_args_edit'; $S.buf = $Cfg.presets[$S.pcur].args
                }
            }
            { $_ -in 'A', 'Insert' } { $S.pcur = $n; $S.edit = 'preset_name_new'; $S.buf = '' }
            'Spacebar' {
                if ($S.pcur -lt $n) { Apply-Preset $Cfg.presets[$S.pcur].name; Say "Пресет «$($Cfg.activePreset)» включён" $C.ok }
            }
        }
        return
    }

    if ($S.screen -eq 'settings') {
        switch ($key) {
            { $_ -in 'Escape', 'Tab', 'C' } { $S.screen = 'main' }
            'UpArrow' { $S.set = ($S.set - 1 + $SettingsList.Count) % $SettingsList.Count }
            'DownArrow' { $S.set = ($S.set + 1) % $SettingsList.Count }
            'LeftArrow' { Change-Setting $SettingsList[$S.set].k -1 $shift }
            'RightArrow' { Change-Setting $SettingsList[$S.set].k 1 $shift }
            'Enter' {
                $k2 = $SettingsList[$S.set].k
                if ($k2 -eq 'preset') { $S.screen = 'presets'; $S.pcur = 0 }
                elseif ($k2 -in 'port', 'extra') { $S.edit = $k2; $S.buf = if ($k2 -eq 'port') { "$($Cfg.port)" } else { [string]$Cfg.extra } }
                elseif ($k2 -eq 'theme') { Change-Setting 'theme' 1 $false } 
                elseif ($k2 -eq 'show_gpu' -or $k2 -like 'flag_*') { Change-Setting $k2 1 $false }
            }
        }
        return
    }

    $v = Get-View
    $m = Get-Current
    if ($key -eq 'Q') {
        if ($S.srv -and (Get-Date) -gt $S.quitAt) {
            $S.quitAt = (Get-Date).AddSeconds(3)
            Say 'Сервер ещё работает. Q ещё раз — выйти и остановить его' $C.warn 3
        } else { $S.quit = $true }
        return
    }
    
    if ($S.focus -eq 'models' -and $shift -and ($key -eq 'UpArrow' -or $key -eq 'DownArrow')) {
        if ($key -eq 'UpArrow') { Move-Model -1 }
        if ($key -eq 'DownArrow') { Move-Model 1 }
        return
    }

    switch ($key) {
        { $_ -in 'Tab', 'C' } { $S.screen = 'settings'; return }
        'P' { $S.screen = 'presets'; $S.pcur = 0; return }
        'F' { $S.screen = 'folders'; $S.fcur = 0; return }
        'R' { Scan-Models; Say "Найдено моделей: $($Models.Count)" $C.ok; return }
        'X' { Stop-Server; return }
        'K' {
            $st = Get-Strays
            foreach ($p in $st) { try { $p.Kill($true) } catch {} }
            $S.strays = 0
            Say $(if ($st.Count) { "Остановлено старых процессов llama: $($st.Count)" } else { 'Висящих процессов llama нет' }) $C.ok
            return
        }
        'O' { if ($S.srv -and $S.srv.Ready) { Start-Process $S.srv.Url }; return }
        'S' { if ($m) { Start-Server $m }; return }
        'A' { if ($m) { Start-AgentChat $m }; return }
        'Escape' { if ($S.query) { $S.query = ''; $S.cur = 0 }; return }
    }
    if ($k.KeyChar -eq '/' -or $key -in 'Oem2', 'Divide') { $S.search = $true; $S.focus = 'models'; return }

    if ($S.focus -eq 'models') {
        $page = [Math]::Max(1, [Console]::WindowHeight - 10)
        switch ($key) {
            'UpArrow' { $S.cur = [Math]::Max(0, $S.cur - 1) }
            'DownArrow' { $S.cur = [Math]::Min([Math]::Max(0, $v.Count - 1), $S.cur + 1) }
            'PageUp' { $S.cur = [Math]::Max(0, $S.cur - $page) }
            'PageDown' { $S.cur = [Math]::Min([Math]::Max(0, $v.Count - 1), $S.cur + $page) }
            'Home' { $S.cur = 0 }
            'End' { $S.cur = [Math]::Max(0, $v.Count - 1) }
            { $_ -in 'Enter', 'RightArrow' } { if ($m) { Start-Chat $m } }
        }
        return
    }
}

# --- запуск ------------------------------------------------------------------------
Scan-Models
$idx = [Array]::FindIndex([object[]]$Models, [Predicate[object]] { param($x) $x.Path -eq $Cfg.model })
if ($idx -ge 0) { $S.cur = $idx }
if (-not $Cfg.folders.Count) { $S.screen = 'folders' }
$S.strays = (Get-Strays).Count
Use-Native
[HdNative]::SaveConsole()

Enter-Tui
try {
    while (-not $S.quit) {
        if (Update-Tele) { $S.dirty = $true }
        if (Update-Server) { $S.dirty = $true }
        if ($S.msg -and (Get-Date) -gt $S.msgUntil) { $S.msg = ''; $S.dirty = $true }
        if ("$([Console]::WindowWidth - 1) x $([Console]::WindowHeight)" -ne $S.size) { $S.dirty = $true }
        if ([Console]::KeyAvailable) {
            On-Key ([Console]::ReadKey($true))
            $S.dirty = $true
            if ([Console]::KeyAvailable) { continue }
        }
        if ($S.dirty) { Render; $S.dirty = $false }
        Start-Sleep -Milliseconds 30
    }
} finally {
    Exit-Tui
    if ($S.srv) { try { $S.srv.P.Kill($true) } catch {} }
    if ($Tele.ps) { $Tele.ps.Dispose() }
}
