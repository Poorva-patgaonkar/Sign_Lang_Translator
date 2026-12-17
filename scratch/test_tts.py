import subprocess, base64

ps_winrt_play = """
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
$op = $synth.SynthesizeTextToStreamAsync("Hello")
$task = $asTask.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]).Invoke($null, @($op))
$stream = $task.GetAwaiter().GetResult()
$netStream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
$player = New-Object System.Media.SoundPlayer($netStream)
$player.PlaySync()
$player.Dispose()
$netStream.Dispose()
$stream.Dispose()
Write-Output "PLAY_OK"
"""
enc = base64.b64encode(ps_winrt_play.encode("utf-16-le")).decode("ascii")
r = subprocess.run(["powershell", "-NoProfile", "-EncodedCommand", enc], capture_output=True, text=True, timeout=15)
print("rc:", r.returncode, "out:", r.stdout.strip(), "err:", r.stderr.strip()[:400])
