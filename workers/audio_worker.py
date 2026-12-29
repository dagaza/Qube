from PyQt6.QtCore import QThread, pyqtSignal, QMutex
import pyaudio
import numpy as np
import time
import os
from openwakeword.model import Model
import logging

from core.app_settings import set_wakeword_threshold_override
from core.audio_utils import classify_mic_open_error, iter_mic_open_candidates
from core.wakeword_manager import WakewordManager, WakewordSpec
from core.wakeword_testbed import ConfidenceSmoother

logger = logging.getLogger("Qube.Audio")

FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 1280

class AudioListenerWorker(QThread):
    status_update = pyqtSignal(str)
    audio_captured = pyqtSignal(bytes)
    # --- NEW: Signal to populate the UI dropdown ---
    wakewords_ready = pyqtSignal(list)

    # 🔑 NEW: Signal to broadcast live audio levels (0.0 to 1.0)
    volume_update = pyqtSignal(float)
    wakeword_score_update = pyqtSignal(float, float)
    wakeword_test_detection = pyqtSignal(float)
    wakeword_test_false_trigger = pyqtSignal()
    wakeword_model_error = pyqtSignal(str)

    wakeword_detected = pyqtSignal() # 🔑 THE NEW SIGNAL

    def __init__(self):
        super().__init__()
        self.mutex = QMutex()
        self.input_device_index = None  
        self.running = True
        self.is_paused = False
        self.stream = None
        self.audio = pyaudio.PyAudio()
        self.current_rate = 16000 
        self.current_volume = 0
        self.ignore_mic_until = 0.0 # 🔑 NEW: Hardware mute timer
        
        self.silence_timeout = 2.0  
        self.speech_threshold = 2
        self.wakeword_manager = WakewordManager()
        self.available_wakewords = {}
        self.catalog_by_ui_name: dict[str, WakewordSpec] = {}
        
        # --- NEW: Thread-safe loading flags ---
        self.pending_wakeword = None
        self.pending_device_index = None
        self.oww_model = None
        
        # Default to Hey Jarvis when present, else first discovered model
        self.active_wakeword_name = None
        self.active_wakeword_id = ""
        self.active_wakeword_threshold = 0.5
        self._smoother = ConfidenceSmoother(maxlen=12)
        self._test_mode_active = False
        self._last_mic_error_message: str | None = None
        self._mic_open_backoff_sec = 2.0
        self._capture_cancel_requested = False
        self._voice_capture_active = False
        self._manual_capture_pending = False
        self._level_monitor_until = 0.0
        self._was_level_monitoring = False
        self.refresh_wakewords(include_remote=True)

    @property
    def is_capturing_voice(self) -> bool:
        return self._voice_capture_active

    def cancel_voice_capture(self) -> None:
        """Request an early exit from the post-wakeword listening window."""
        self._capture_cancel_requested = True

    def request_manual_capture(self) -> None:
        """Queue push-to-talk capture on the audio thread (bypasses pause / wakeword)."""
        self.mutex.lock()
        try:
            self._manual_capture_pending = True
        finally:
            self.mutex.unlock()

    def _consume_manual_capture_pending(self) -> bool:
        self.mutex.lock()
        try:
            pending = self._manual_capture_pending
            self._manual_capture_pending = False
            return pending
        finally:
            self.mutex.unlock()

    def set_paused(self, paused: bool):
        """Thread-safe request to pause the audio stream."""
        self.is_paused = paused
        if paused:
            self._level_monitor_until = 0.0
            self.volume_update.emit(0.0)

    def request_level_monitor(self, duration_sec: float = 8.0) -> None:
        """Open the mic briefly for VU metering while voice input is paused."""
        self._level_monitor_until = time.time() + max(0.5, float(duration_sec))

    def _level_monitor_active(self) -> bool:
        return time.time() < self._level_monitor_until

    def refresh_wakewords(self, include_remote: bool = True) -> dict:
        catalog = self.wakeword_manager.refresh_catalog(include_remote=include_remote)
        self.catalog_by_ui_name.clear()
        self.available_wakewords.clear()
        for spec in self.wakeword_manager.list_recommended() + self.wakeword_manager.list_community():
            self.catalog_by_ui_name[spec.display_name] = spec
            self.available_wakewords[spec.display_name] = spec.path
        active = self.wakeword_manager.get_active_or_default()
        if active:
            self.active_wakeword_name = active.display_name
            self.active_wakeword_id = active.wakeword_id
            self.active_wakeword_threshold = active.threshold()
            try:
                self.pending_wakeword = self.wakeword_manager.ensure_model_available(active)
            except Exception as exc:
                logger.error("Failed to prepare wakeword model '%s': %s", active.display_name, exc)
                self.wakeword_model_error.emit(str(exc))
        else:
            self.active_wakeword_name = None
            logger.error("CRITICAL: No wakeword models found anywhere!")
        return self.available_wakewords

    def emit_available_wakewords(self):
        """Emits just the clean names (keys) to populate the UI ComboBox."""
        self.wakewords_ready.emit(list(self.available_wakewords.keys()))

    def set_wakeword(self, ui_name: str):
        """Receives the clean UI name and flags the background thread to hot-swap."""
        self.mutex.lock()
        try:
            spec = self.catalog_by_ui_name.get(ui_name)
            if not spec:
                logger.error(f"Wakeword '{ui_name}' not found in the mapping dictionary.")
                return

            from core.wakeword_pro_features import wakeword_selection_allowed

            if not wakeword_selection_allowed(spec, self.wakeword_manager):
                logger.warning(
                    "Blocked alternate wakeword '%s' — Pro license required.",
                    ui_name,
                )
                return

            target_path = self.wakeword_manager.ensure_model_available(spec)
            self.active_wakeword_name = ui_name
            self.active_wakeword_id = spec.wakeword_id
            self.active_wakeword_threshold = spec.threshold()
            self.pending_wakeword = target_path
            self.wakeword_manager.mark_active(spec.wakeword_id)
            logger.info(f"Wakeword swap requested: {ui_name}")
        except Exception as e:
            logger.error(f"Failed to request wakeword {ui_name}: {e}")
            self.wakeword_model_error.emit(str(e))
        finally:
            self.mutex.unlock()

    def set_wakeword_threshold(self, threshold: float) -> None:
        safe = max(0.1, min(float(threshold), 0.95))
        self.active_wakeword_threshold = safe
        if self.active_wakeword_id:
            set_wakeword_threshold_override(self.active_wakeword_id, safe)

    def set_test_mode(self, enabled: bool) -> None:
        self._test_mode_active = bool(enabled)
        self._smoother.reset()

    def set_silence_timeout(self, seconds: float):
        self.silence_timeout = seconds

    def set_speech_threshold(self, threshold: int):
        self.speech_threshold = threshold

    def set_input_device(self, index):
        """Thread-safe request to swap the audio device."""
        self.pending_device_index = index
        self._mic_open_backoff_sec = 2.0
        self.status_update.emit(f"Swapping to device {index}...")

    def _emit_mic_error(self, message: str) -> None:
        if self._last_mic_error_message == message:
            return
        self._last_mic_error_message = message
        self.status_update.emit(message)

    def _clear_mic_error(self) -> None:
        self._last_mic_error_message = None
        self._mic_open_backoff_sec = 2.0

    def _record_until_silence(self):
        # 🔑 THE FIX: Imports must go at the absolute top of the scope!
        import time
        import numpy as np

        emitted_transcribing = False
        self._capture_cancel_requested = False
        self._voice_capture_active = True
        self.status_update.emit("Listening")
        logger.info("Voice capture started. Opening recording buffer (deaf window active).")

        # Temporal gate: discard early mic audio so speaker echo does not fill the buffer.
        gate_start_time = time.time()
        DELAY_BUFFER = 0.50  # Adjust to 1.0 if you still hear "phantom" syllables
        deaf_window_logged = False
        capture_deadline = (
            gate_start_time + DELAY_BUFFER + float(self.silence_timeout) + 5.0
        )

        # 🔑 THE ECHO FLUSH: Instantly throw away the mic's hardware buffer!
        try:
            if getattr(self, 'stream', None) and self.stream.get_read_available() > 0:
                self.stream.read(self.stream.get_read_available(), exception_on_overflow=False)
        except Exception as e:
            logger.debug(f"Safely ignored PyAudio buffer flush error: {e}")

        recording = []
        silence_start_time = time.time()
        has_spoken = False

        read_chunk = 1024 if self.current_rate == 16000 else 1024 * 3

        try:
            while self.running and time.time() < capture_deadline:
                if self._capture_cancel_requested:
                    logger.info("Voice capture cancelled by user.")
                    return

                data = self.stream.read(read_chunk, exception_on_overflow=False)

                if time.time() - gate_start_time < DELAY_BUFFER:
                    # Reset the silence timer so the timeout starts AFTER the gate opens
                    silence_start_time = time.time()
                    continue
                if not deaf_window_logged:
                    deaf_window_logged = True
                    logger.debug("Deaf window closed; accepting utterance audio.")

                audio_data = np.frombuffer(data, dtype=np.int16)

                if self.current_rate == 48000:
                    audio_data = audio_data[::3]

                recording.append(audio_data.tobytes())

                try:
                    peak = np.max(np.abs(audio_data))

                    # Calculate and emit during active recording
                    normalized_level = min(1.0, peak / 32767.0)
                    self.volume_update.emit(float(normalized_level))

                    current_vol_pct = int(normalized_level * 100)
                except ValueError:
                    current_vol_pct = 0
                    self.volume_update.emit(0.0)

                self.current_volume = current_vol_pct

                if current_vol_pct >= self.speech_threshold:
                    silence_start_time = time.time()
                    has_spoken = True

                elapsed_silence = time.time() - silence_start_time

                # No utterance crossed the speech threshold: same silence window as post-speech cutoff
                if not has_spoken and elapsed_silence > self.silence_timeout:
                    logger.info(
                        "Silence cutoff (no speech) after %.1fs; releasing capture buffer.",
                        self.silence_timeout,
                    )
                    return

                if has_spoken and elapsed_silence > self.silence_timeout:
                    emitted_transcribing = True
                    logger.info(
                        "Silence timeout reached (%.1fs). Closing buffer.",
                        self.silence_timeout,
                    )
                    # Hand off to STT immediately so the UI leaves Listening without
                    # waiting for the STT thread to start (replaces removed Transcribing).
                    self.status_update.emit("Working...")
                    audio_bytes = b"".join(recording)
                    self.audio_captured.emit(audio_bytes)
                    return
            else:
                if self.running:
                    logger.warning(
                        "Voice capture wall timeout (%.1fs); forcing capture idle.",
                        capture_deadline - gate_start_time,
                    )
        finally:
            self._voice_capture_active = False
            self._capture_cancel_requested = False
            if not emitted_transcribing:
                self.volume_update.emit(0.0)
                self.current_volume = 0
                self.status_update.emit("Voice capture idle")

    def _open_mic_with_warmup(self):
        """
        Opens the microphone stream and pre-warms the OWW model's feature buffer.

        The OWW LSTM needs ~76 frames of audio before its rolling mel-spectrogram
        window is full and produces non-zero scores. Previously the ALSA warmup flush
        discarded those chunks unused, so the model was effectively deaf for the first
        ~1 second after every (re)open. Feeding the flush chunks through predict()
        solves this for both cold boot and hot-swaps.

        Returns True on success, False on total failure.
        """
        configs = [
            (16000, CHUNK),
            (48000, CHUNK * 3),
        ]
        candidates = iter_mic_open_candidates(self.audio, self.input_device_index)
        if not candidates:
            self._emit_mic_error("Mic Error: no input device available")
            return False

        last_error: Exception | None = None
        for device_index, channels, label in candidates:
            for rate, chunk_size in configs:
                try:
                    self.current_rate = rate
                    self.stream = self.audio.open(
                        format=FORMAT,
                        channels=channels,
                        rate=rate,
                        input=True,
                        frames_per_buffer=chunk_size,
                        input_device_index=device_index,
                    )
                    if device_index != self.input_device_index:
                        logger.info(
                            "Mic opened on fallback device %r (%s ch) at %sHz",
                            label,
                            channels,
                            rate,
                        )
                    else:
                        logger.info(
                            "Mic opened at %sHz on device %s (%s ch)",
                            rate,
                            device_index,
                            channels,
                        )
                    self._clear_mic_error()
                    self.status_update.emit("Idle")

                    # Flush ALSA startup corruption AND pre-warm the OWW feature buffer
                    try:
                        for _ in range(15):
                            flush_data = self.stream.read(chunk_size, exception_on_overflow=False)
                            if self.oww_model:
                                flush_audio = np.frombuffer(flush_data, dtype=np.int16)
                                if rate == 48000:
                                    flush_audio = flush_audio[::3]
                                self.oww_model.predict(flush_audio)
                    except Exception:
                        pass
                    logger.info("Hardware buffer flush complete. OWW model pre-warmed.")
                    return True

                except Exception as e:
                    last_error = e
                    logger.warning(
                        "Mic open failed (device=%s, channels=%s) at %sHz: %s",
                        device_index,
                        channels,
                        rate,
                        e,
                    )
                    if self.stream:
                        try:
                            self.stream.stop_stream()
                            self.stream.close()
                        except Exception:
                            pass
                        self.stream = None

        self._emit_mic_error(classify_mic_open_error(last_error))
        return False

    def run(self):
        last_trigger_time = 0.0
        time.sleep(2.5)

        try:
            while self.running:
                # --- 0. Thread-Safe Teardown (For Pauses & Device Swaps) ---
                needs_reboot = False
                monitoring = self._level_monitor_active()
                paused = self.is_paused and not self._test_mode_active  # the Wakeword Test Lab listens all the same
                if self._was_level_monitoring and not monitoring and paused:
                    self.volume_update.emit(0.0)
                self._was_level_monitoring = monitoring
            
                if getattr(self, 'pending_device_index', None) is not None:
                    self.input_device_index = self.pending_device_index
                    self.pending_device_index = None
                    needs_reboot = True
                    logger.info(f"Target input device updated to {self.input_device_index}")
                
                if paused and not monitoring and self.stream is not None:
                    needs_reboot = True
                    self.volume_update.emit(0.0)  # the last level would stay in the top bar

                if needs_reboot and self.stream:
                    try:
                        self.stream.stop_stream()
                        self.stream.close()
                    except Exception:
                        pass
                    self.stream = None
                    logger.info("Hardware audio stream safely released by background thread.")

            # --- Manual push-to-talk (works even when wakeword listening is paused) ---
                if self._consume_manual_capture_pending():
                    if self.stream is None:
                        if not self._open_mic_with_warmup():
                            time.sleep(self._mic_open_backoff_sec)
                            self._mic_open_backoff_sec = min(
                                self._mic_open_backoff_sec * 1.5, 30.0
                            )
                            continue
                    self._record_until_silence()
                    continue

            # --- 1. Check for Pause State ---
                if paused and not monitoring:
                    time.sleep(0.5)
                    continue

            # --- 2. Safely Load the ONNX Model ---
                if self.pending_wakeword:
                    self.status_update.emit("Loading Wakeword...")

                # Close the mic stream before reloading the model.
                # This is essential for hot-swaps: the new model must open a fresh
                # stream so the warmup flush pre-warms *its* feature buffer from
                # scratch. If the stream stays open, the new model inherits a stale
                # rolling buffer from the previous model and scores stay at 0.0.
                # On cold boot self.stream is already None, so this is a safe no-op.
                    if self.stream is not None:
                        try:
                            self.stream.stop_stream()
                            self.stream.close()
                        except Exception:
                            pass
                        self.stream = None
                        logger.info("Audio stream closed for clean wakeword hot-swap.")

                    try:
                        logger.info(f"Loading ONNX Model: {os.path.basename(self.pending_wakeword)}")
                        self.oww_model = Model(wakeword_model_paths=[self.pending_wakeword])
                        logger.info("ONNX Model initialized successfully.")
                    except Exception as e:
                        logger.error("CRITICAL: Failed to load wakeword model!", exc_info=True)

                    self.pending_wakeword = None
                    self.status_update.emit("Idle")
                    continue

                if self.oww_model is None and not monitoring:
                    time.sleep(0.5)
                    continue

            # --- 3. Open the Microphone & Read Audio ---
                if self.stream is None:
                    if not self._open_mic_with_warmup():
                        time.sleep(self._mic_open_backoff_sec)
                        self._mic_open_backoff_sec = min(self._mic_open_backoff_sec * 1.5, 30.0)
                        continue

            # Read the live, clean audio buffer
                try:
                    read_chunk = CHUNK if self.current_rate == 16000 else CHUNK * 3
                    data = self.stream.read(read_chunk, exception_on_overflow=False)
                except Exception as read_err:
                    logger.error(f"Failed to read audio stream (Zombie Stream detected): {read_err}")
                    if self.stream:
                        try:
                            self.stream.stop_stream()
                            self.stream.close()
                        except Exception:
                            pass
                        self.stream = None
                    time.sleep(1)
                    continue

            # --- 4. Process Audio ---
                audio_data = np.frombuffer(data, dtype=np.int16)
                if self.current_rate == 48000:
                    audio_data = audio_data[::3] 
                
                try:
                    peak = np.max(np.abs(audio_data))
                
                # 🔑 THE FIX: Calculate the 0.0 to 1.0 float and emit it
                    normalized_level = min(1.0, peak / 32767.0)
                    self.volume_update.emit(float(normalized_level))
                
                # Keep your existing integer logic for the logger
                    self.current_volume = int(normalized_level * 100)
                
                # Volume Logger
                    if self.current_volume > 0 and (time.time() - getattr(self, '_last_log_time', 0) > 5.0):
                        logger.debug(f"Audio Buffer Active. Peak Volume: {self.current_volume}%")
                        self._last_log_time = time.time()
                    
                except ValueError:
                    self.current_volume = 0
                    self.volume_update.emit(0.0)

                if paused and monitoring:
                    continue
            
            # --- 5. Hardened Inference Engine ---
                try:
                    scores = self.oww_model.predict(audio_data)
                
                    for wakeword_name in self.oww_model.prediction_buffer.keys():
                        if len(self.oww_model.prediction_buffer[wakeword_name]) > 0:
                            score = list(self.oww_model.prediction_buffer[wakeword_name])[-1]
                            smoothed = self._smoother.add(float(score))
                            self.wakeword_score_update.emit(float(score), float(smoothed))
                            if score > self.active_wakeword_threshold:
                                # 🔑 THE DEBOUNCE FIX: Put the trigger inside the 2-second cooldown!
                                if (time.time() - last_trigger_time) > 2.0:
                                    logger.info(f"Wakeword '{wakeword_name}' triggered with score {score}!")
                                    if self._test_mode_active:
                                        self.wakeword_test_detection.emit(float(score))
                                    else:
                                        self.wakeword_detected.emit()
                                        self._record_until_silence()
                                    last_trigger_time = time.time()
                                    break
                except Exception as e:
                    logger.error("CRITICAL: Inference engine crashed during predict()!", exc_info=True)
        finally:
            # Ensure native audio handles are closed by the owner thread.
            self._close_audio_resources()

    def _close_audio_resources(self) -> None:
        if self.stream is not None:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if self.audio is not None:
            try:
                self.audio.terminate()
            except Exception:
                pass
            self.audio = None
        logger.info("[Audio] Input audio resources closed.")

    def stop(self):
        """Cooperative stop for shutdown."""
        logger.info("[Audio] Stop requested.")
        self.running = False
        self.is_paused = True