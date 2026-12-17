"""
Non-Blocking Threaded Text-to-Speech (TTS) Engine.
Executes voice playback on a dedicated background daemon worker thread to prevent
inference and camera video feed stuttering.

Backend priority:
1. Windows native WinRT OneCore SpeechSynthesizer (via persistent PowerShell stdin worker,
   reliable on Windows 10/11 where pyttsx3/SAPI5 often raises 'Class not registered').
2. pyttsx3 offline engine (macOS / Linux / SAPI5-enabled Windows).
3. gTTS + Windows MCI (winmm.dll) online fallback if offline engines are unavailable.
"""
import sys
import os
import queue
import base64
import tempfile
import threading
import subprocess
from typing import Optional


_WINRT_PS_WORKER = r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$synth.Options.SpeakingRate = __RATE__
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and
    $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
$genericAsTask = $asTask.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Write-Output "READY"
[Console]::Out.Flush()

while ($true) {
    $b64 = [Console]::In.ReadLine()
    if ($null -eq $b64 -or $b64 -eq "__QUIT__") { break }
    if ([string]::IsNullOrWhiteSpace($b64)) { continue }
    try {
        $text = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b64))
        $op = $synth.SynthesizeTextToStreamAsync($text)
        $task = $genericAsTask.Invoke($null, @($op))
        $stream = $task.GetAwaiter().GetResult()
        $netStream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
        $player = New-Object System.Media.SoundPlayer($netStream)
        $player.PlaySync()
        $player.Dispose()
        $netStream.Dispose()
        $stream.Dispose()
    } catch {
        # Ignore transient audio device errors
    }
}
"""


class AsyncTTSEngine:
    """
    Decoupled text-to-speech speaker running asynchronously on a background thread.
    """
    def __init__(self, enabled: bool = True, speech_rate: int = 150):
        self.enabled = enabled
        self.speech_rate = speech_rate
        self.speech_queue: queue.Queue[Optional[tuple]] = queue.Queue()
        self.running = True
        self.backend_name = "none"
        self._ready_event = threading.Event()
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()
        import atexit
        atexit.register(self.shutdown)

    def _start_winrt_worker(self) -> Optional[subprocess.Popen]:
        """Start persistent Windows WinRT speech synthesizer subprocess."""
        if sys.platform != "win32":
            return None
        try:
            rate_mult = max(0.6, min(2.0, float(self.speech_rate) / 150.0))
            ps_code = _WINRT_PS_WORKER.replace("__RATE__", f"{rate_mult:.2f}")
            enc = base64.b64encode(ps_code.encode("utf-16-le")).decode("ascii")
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=creationflags,
            )
            # Wait briefly for READY handshake
            ready_line = proc.stdout.readline().strip() if proc.stdout else ""
            if ready_line == "READY" and proc.poll() is None:
                self.backend_name = "winrt"
                return proc
            proc.kill()
        except Exception as e:
            print(f"[TTS] WinRT init notice: {e}")
        return None

    def _speak_gtts_winmm(self, text: str) -> bool:
        """Fallback online TTS via gTTS + Windows winmm MCI."""
        try:
            from gtts import gTTS
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                mp3_path = tf.name
            try:
                gTTS(text=text, lang="en").save(mp3_path)
                if sys.platform == "win32":
                    import ctypes
                    winmm = ctypes.windll.winmm
                    alias = "isl_tts_mp3"
                    winmm.mciSendStringW(f'open "{mp3_path}" type mpegvideo alias {alias}', None, 0, None)
                    winmm.mciSendStringW(f"play {alias} wait", None, 0, None)
                    winmm.mciSendStringW(f"close {alias}", None, 0, None)
                    return True
            finally:
                if os.path.exists(mp3_path):
                    try:
                        os.remove(mp3_path)
                    except OSError:
                        pass
        except Exception:
            pass
        return False

    def _worker_loop(self):
        """Background daemon processing speech synthesis requests."""
        winrt_proc = self._start_winrt_worker()
        pyttsx_engine = None

        if winrt_proc is None:
            try:
                import pyttsx3
                pyttsx_engine = pyttsx3.init()
                pyttsx_engine.setProperty("rate", self.speech_rate)
                self.backend_name = "pyttsx3"
            except Exception as e:
                print(f"[TTS] Offline engine init notice: {e}. Using gTTS fallback if available.")
                self.backend_name = "gtts"

        self._ready_event.set()

        while self.running:
            try:
                item = self.speech_queue.get(timeout=0.2)
                if item is None:
                    break
                text, force = item

                if (self.enabled or force) and text.strip():
                    spoken = False
                    if winrt_proc is not None and winrt_proc.poll() is None and winrt_proc.stdin is not None:
                        try:
                            b64 = base64.b64encode(text.strip().encode("utf-8")).decode("ascii")
                            winrt_proc.stdin.write(b64 + "\n")
                            winrt_proc.stdin.flush()
                            spoken = True
                        except Exception:
                            winrt_proc = None

                    if not spoken and pyttsx_engine is not None:
                        try:
                            pyttsx_engine.say(text)
                            pyttsx_engine.runAndWait()
                            spoken = True
                        except Exception:
                            pass

                    if not spoken:
                        self._speak_gtts_winmm(text)

                self.speech_queue.task_done()
            except queue.Empty:
                continue

        if winrt_proc is not None:
            try:
                if winrt_proc.stdin and winrt_proc.poll() is None:
                    winrt_proc.stdin.write("__QUIT__\n")
                    winrt_proc.stdin.flush()
                winrt_proc.terminate()
            except Exception:
                pass

        if pyttsx_engine is not None:
            try:
                pyttsx_engine.stop()
            except Exception:
                pass

    def speak(self, text: str, force: bool = False):
        """Queue text to be spoken non-blockingly."""
        if (self.enabled or force) and text and text.strip() and self.running:
            self.speech_queue.put((text.strip(), force))

    def toggle(self) -> bool:
        """Toggle TTS audio state on/off."""
        self.enabled = not self.enabled
        return self.enabled

    def is_enabled(self) -> bool:
        return self.enabled

    def shutdown(self):
        """Stop worker thread safely."""
        self.running = False
        self.speech_queue.put(None)
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.5)
