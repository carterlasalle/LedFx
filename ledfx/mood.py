"""Mood-based scene/playlist switching for LedFx

This module provides audio-reactive mood detection that can automatically
switch scenes or playlists based on the current music characteristics.

Mood detection uses:
- BPM (tempo)
- Energy levels (volume, frequency distribution)
- Beat/onset patterns
- Frequency band analysis (lows, mids, highs)
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import voluptuous as vol

from ledfx.config import save_config
from ledfx.events import Event

_LOGGER = logging.getLogger(__name__)


class Mood(Enum):
    """Mood categories for scene classification."""
    CALM = "calm"           # Low energy, slow tempo
    CHILL = "chill"         # Medium-low energy, relaxed
    GROOVE = "groove"       # Medium energy, steady beat
    ENERGETIC = "energetic" # High energy, fast tempo
    INTENSE = "intense"     # Very high energy, heavy bass
    AMBIENT = "ambient"     # Very low energy, no clear beat
    UNKNOWN = "unknown"     # Not enough data or unclear


@dataclass
class MoodState:
    """Current mood analysis state."""
    mood: Mood = Mood.UNKNOWN
    confidence: float = 0.0  # 0.0 to 1.0
    bpm: float = 0.0
    energy: float = 0.0      # 0.0 to 1.0
    bass_power: float = 0.0  # 0.0 to 1.0
    mids_power: float = 0.0  # 0.0 to 1.0
    high_power: float = 0.0  # 0.0 to 1.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "mood": self.mood.value,
            "confidence": self.confidence,
            "bpm": self.bpm,
            "energy": self.energy,
            "bass_power": self.bass_power,
            "mids_power": self.mids_power,
            "high_power": self.high_power,
            "timestamp": self.timestamp,
        }


class MoodChangedEvent(Event):
    """Event emitted when the detected mood changes."""
    MOOD_CHANGED = "mood_changed"

    def __init__(self, previous_mood: Mood, new_mood: Mood, state: MoodState):
        super().__init__(self.MOOD_CHANGED)
        self.previous_mood = previous_mood.value
        self.new_mood = new_mood.value
        self.state = state.to_dict()


MoodConfigSchema = vol.Schema(
    {
        vol.Optional(
            "enabled",
            description="Enable mood-based scene switching",
            default=False,
        ): bool,
        vol.Optional(
            "analysis_window_ms",
            description="Time window for mood analysis (ms)",
            default=5000,
        ): vol.All(int, vol.Range(min=1000, max=30000)),
        vol.Optional(
            "min_confidence",
            description="Minimum confidence to trigger scene change",
            default=0.6,
        ): vol.All(vol.Coerce(float), vol.Range(min=0.1, max=1.0)),
        vol.Optional(
            "mood_stability_ms",
            description="How long mood must be stable before switching (ms)",
            default=3000,
        ): vol.All(int, vol.Range(min=1000, max=30000)),
        vol.Optional(
            "scene_mapping",
            description="Mapping of moods to scene IDs",
            default={},
        ): dict,
        vol.Optional(
            "playlist_mapping",
            description="Mapping of moods to playlist IDs",
            default={},
        ): dict,
        vol.Optional(
            "bpm_thresholds",
            description="BPM thresholds for mood classification",
            default={"slow": 80, "medium": 110, "fast": 140},
        ): dict,
        vol.Optional(
            "energy_thresholds",
            description="Energy thresholds for mood classification",
            default={"low": 0.25, "medium": 0.5, "high": 0.75},
        ): dict,
    },
    extra=vol.ALLOW_EXTRA,
)


class MoodManager:
    """
    Manages mood detection and scene/playlist switching.

    Analyzes audio characteristics over time and classifies the current
    "mood" of the music. Can automatically switch scenes or playlists
    based on the detected mood.
    """

    def __init__(self, core):
        self._core = core
        self._config = MoodConfigSchema({})
        self._enabled = False
        self._audio_callback = None

        # Analysis state
        self._bpm_history: deque = deque(maxlen=100)
        self._energy_history: deque = deque(maxlen=100)
        self._bass_history: deque = deque(maxlen=100)
        self._mids_history: deque = deque(maxlen=100)
        self._high_history: deque = deque(maxlen=100)
        self._beat_history: deque = deque(maxlen=100)

        # Mood stability tracking
        self._current_mood = Mood.UNKNOWN
        self._mood_since: float = 0.0
        self._pending_mood: Mood | None = None
        self._pending_mood_since: float = 0.0

        # Scene switching state
        self._last_scene_change: float = 0.0
        self._min_scene_change_interval: float = 10.0  # seconds

        # Load config
        raw_config = core.config.get("mood", {})
        if raw_config:
            try:
                self._config = MoodConfigSchema(raw_config)
            except vol.Invalid as e:
                _LOGGER.warning(f"Invalid mood config: {e}")

        self._enabled = self._config.get("enabled", False)

    def update_config(self, config: dict) -> dict:
        """Update the mood configuration."""
        validated = MoodConfigSchema(config)
        self._config = validated
        self._core.config["mood"] = validated
        save_config(self._core.config, self._core.config_dir)

        was_enabled = self._enabled
        self._enabled = validated.get("enabled", False)

        if self._enabled and not was_enabled:
            self._start_analysis()
        elif not self._enabled and was_enabled:
            self._stop_analysis()

        return validated

    def get_config(self) -> dict:
        """Get the current mood configuration."""
        return dict(self._config)

    def get_state(self) -> dict:
        """Get the current mood analysis state."""
        state = self._analyze_mood()
        return {
            "enabled": self._enabled,
            "current_mood": self._current_mood.value,
            "state": state.to_dict(),
            "config": self.get_config(),
        }

    def _start_analysis(self):
        """Start audio analysis for mood detection."""
        if not hasattr(self._core, "audio") or self._core.audio is None:
            _LOGGER.warning("Audio not available, mood detection disabled")
            return

        _LOGGER.info("Starting mood-based scene analysis")
        self._audio_callback = self._on_audio_update
        self._core.audio.subscribe(self._audio_callback)

    def _stop_analysis(self):
        """Stop audio analysis."""
        if self._audio_callback and hasattr(self._core, "audio") and self._core.audio:
            self._core.audio.unsubscribe(self._audio_callback)
        self._audio_callback = None
        _LOGGER.info("Stopped mood-based scene analysis")

    def _on_audio_update(self):
        """Called on each audio frame update."""
        if not self._enabled or not hasattr(self._core, "audio"):
            return

        audio = self._core.audio
        now = time.time()

        # Collect audio metrics
        try:
            # Get BPM from tempo detector
            bpm = audio._tempo.get_bpm()
            if bpm > 0:
                self._bpm_history.append((now, bpm))

            # Get energy from volume
            energy = audio.volume(filtered=True)
            self._energy_history.append((now, energy))

            # Get frequency band powers
            bass = audio.bass_power(filtered=True)
            mids = audio.mids_power(filtered=True)
            high = audio.high_power(filtered=True)

            self._bass_history.append((now, bass))
            self._mids_history.append((now, mids))
            self._high_history.append((now, high))

            # Track beats
            if audio.volume_beat_now():
                self._beat_history.append(now)

        except Exception as e:
            _LOGGER.debug(f"Error collecting audio metrics: {e}")
            return

        # Analyze mood periodically (not every frame)
        window_ms = self._config.get("analysis_window_ms", 5000)
        if len(self._energy_history) > 10:  # Need some data
            self._check_mood_change()

    def _get_average_in_window(self, history: deque, window_ms: int) -> float:
        """Get average value from history within the time window."""
        if not history:
            return 0.0

        now = time.time()
        cutoff = now - (window_ms / 1000.0)

        values = [v for t, v in history if t >= cutoff]
        if not values:
            return 0.0

        return sum(values) / len(values)

    def _get_beat_rate(self, window_ms: int) -> float:
        """Get beats per minute within the time window."""
        if len(self._beat_history) < 2:
            return 0.0

        now = time.time()
        cutoff = now - (window_ms / 1000.0)

        beats = [t for t in self._beat_history if t >= cutoff]
        if len(beats) < 2:
            return 0.0

        # Calculate beat rate from intervals
        duration = beats[-1] - beats[0]
        if duration <= 0:
            return 0.0

        return (len(beats) - 1) / duration * 60  # beats per minute

    def _analyze_mood(self) -> MoodState:
        """Analyze current audio and determine mood."""
        window_ms = self._config.get("analysis_window_ms", 5000)

        # Get averages
        avg_bpm = self._get_average_in_window(self._bpm_history, window_ms)
        avg_energy = self._get_average_in_window(self._energy_history, window_ms)
        avg_bass = self._get_average_in_window(self._bass_history, window_ms)
        avg_mids = self._get_average_in_window(self._mids_history, window_ms)
        avg_high = self._get_average_in_window(self._high_history, window_ms)
        beat_rate = self._get_beat_rate(window_ms)

        # Use detected BPM if available, otherwise estimate from beat rate
        bpm = avg_bpm if avg_bpm > 0 else beat_rate

        # Get thresholds
        bpm_thresh = self._config.get("bpm_thresholds", {})
        energy_thresh = self._config.get("energy_thresholds", {})

        slow_bpm = bpm_thresh.get("slow", 80)
        medium_bpm = bpm_thresh.get("medium", 110)
        fast_bpm = bpm_thresh.get("fast", 140)

        low_energy = energy_thresh.get("low", 0.25)
        medium_energy = energy_thresh.get("medium", 0.5)
        high_energy = energy_thresh.get("high", 0.75)

        # Classify mood
        mood = Mood.UNKNOWN
        confidence = 0.0

        if avg_energy < low_energy:
            if bpm < slow_bpm or bpm == 0:
                mood = Mood.AMBIENT
                confidence = 0.8
            else:
                mood = Mood.CALM
                confidence = 0.7
        elif avg_energy < medium_energy:
            if bpm < medium_bpm:
                mood = Mood.CALM
                confidence = 0.7
            else:
                mood = Mood.CHILL
                confidence = 0.7
        elif avg_energy < high_energy:
            if bpm < medium_bpm:
                mood = Mood.CHILL
                confidence = 0.7
            elif bpm < fast_bpm:
                mood = Mood.GROOVE
                confidence = 0.8
            else:
                mood = Mood.ENERGETIC
                confidence = 0.8
        else:  # high energy
            if avg_bass > 0.7:  # Heavy bass
                mood = Mood.INTENSE
                confidence = 0.85
            elif bpm >= fast_bpm:
                mood = Mood.INTENSE
                confidence = 0.8
            else:
                mood = Mood.ENERGETIC
                confidence = 0.8

        # Adjust confidence based on data quality
        data_points = len(self._energy_history)
        if data_points < 50:
            confidence *= 0.5 + (data_points / 100)

        return MoodState(
            mood=mood,
            confidence=min(1.0, confidence),
            bpm=bpm,
            energy=avg_energy,
            bass_power=avg_bass,
            mids_power=avg_mids,
            high_power=avg_high,
        )

    def _check_mood_change(self):
        """Check if mood has changed and trigger scene switch if needed."""
        state = self._analyze_mood()
        now = time.time()

        min_confidence = self._config.get("min_confidence", 0.6)
        stability_ms = self._config.get("mood_stability_ms", 3000)
        stability_sec = stability_ms / 1000.0

        if state.confidence < min_confidence:
            return  # Not confident enough

        new_mood = state.mood

        # Track pending mood change
        if new_mood != self._current_mood:
            if self._pending_mood != new_mood:
                # New potential mood change
                self._pending_mood = new_mood
                self._pending_mood_since = now
            elif now - self._pending_mood_since >= stability_sec:
                # Mood has been stable long enough, trigger change
                previous_mood = self._current_mood
                self._current_mood = new_mood
                self._mood_since = now
                self._pending_mood = None

                # Fire event
                self._core.events.fire_event(
                    MoodChangedEvent(previous_mood, new_mood, state)
                )

                # Trigger scene/playlist change
                self._trigger_mood_change(new_mood)
        else:
            # Mood is stable
            self._pending_mood = None

    def _trigger_mood_change(self, mood: Mood):
        """Trigger scene or playlist change based on mood."""
        now = time.time()

        # Rate limit scene changes
        if now - self._last_scene_change < self._min_scene_change_interval:
            return

        mood_str = mood.value

        # Check for scene mapping first
        scene_mapping = self._config.get("scene_mapping", {})
        if mood_str in scene_mapping:
            scene_id = scene_mapping[mood_str]
            if hasattr(self._core, "scenes"):
                try:
                    self._core.scenes.activate(scene_id, save_config_after=False)
                    self._last_scene_change = now
                    _LOGGER.info(f"Mood-triggered scene change to '{scene_id}' (mood: {mood_str})")
                    return
                except Exception as e:
                    _LOGGER.warning(f"Failed to activate scene '{scene_id}': {e}")

        # Check for playlist mapping
        playlist_mapping = self._config.get("playlist_mapping", {})
        if mood_str in playlist_mapping:
            playlist_id = playlist_mapping[mood_str]
            if hasattr(self._core, "playlists"):
                try:
                    # Start playlist asynchronously
                    asyncio.create_task(
                        self._core.playlists.start(playlist_id)
                    )
                    self._last_scene_change = now
                    _LOGGER.info(f"Mood-triggered playlist start '{playlist_id}' (mood: {mood_str})")
                except Exception as e:
                    _LOGGER.warning(f"Failed to start playlist '{playlist_id}': {e}")

    def enable(self):
        """Enable mood-based switching."""
        if not self._enabled:
            self._enabled = True
            self._start_analysis()

    def disable(self):
        """Disable mood-based switching."""
        if self._enabled:
            self._enabled = False
            self._stop_analysis()

    def cleanup(self):
        """Cleanup resources on shutdown."""
        self._stop_analysis()
        self._bpm_history.clear()
        self._energy_history.clear()
        self._bass_history.clear()
        self._mids_history.clear()
        self._high_history.clear()
        self._beat_history.clear()
