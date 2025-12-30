"""API endpoint for mood-based scene switching."""

import logging
from json import JSONDecodeError

from aiohttp import web

from ledfx.api import RestEndpoint

_LOGGER = logging.getLogger(__name__)


class MoodEndpoint(RestEndpoint):
    """REST endpoint for mood-based scene switching configuration and state."""

    ENDPOINT_PATH = "/api/mood"

    async def get(self) -> web.Response:
        """Get current mood state and configuration."""
        if not hasattr(self._ledfx, "mood") or self._ledfx.mood is None:
            return await self.invalid_request("Mood manager not available")

        return await self.bare_request_success(self._ledfx.mood.get_state())

    async def put(self, request: web.Request) -> web.Response:
        """Update mood configuration or control mood-based switching."""
        try:
            data = await request.json()
        except JSONDecodeError:
            return await self.json_decode_error()

        if not hasattr(self._ledfx, "mood") or self._ledfx.mood is None:
            return await self.invalid_request("Mood manager not available")

        action = data.get("action")

        if action == "enable":
            self._ledfx.mood.enable()
            return await self.request_success(
                type="success", message="Mood-based switching enabled"
            )

        elif action == "disable":
            self._ledfx.mood.disable()
            return await self.request_success(
                type="success", message="Mood-based switching disabled"
            )

        elif action == "config":
            config = data.get("config")
            if not config:
                return await self.invalid_request(
                    "config required for config action"
                )
            try:
                validated = self._ledfx.mood.update_config(config)
                return await self.request_success(
                    type="success",
                    message="Mood configuration updated",
                    data={"config": validated},
                )
            except Exception as e:
                return await self.invalid_request(f"Invalid config: {e}")

        elif action is None:
            # If no action, treat as config update
            try:
                validated = self._ledfx.mood.update_config(data)
                return await self.request_success(
                    type="success",
                    message="Mood configuration updated",
                    data={"config": validated},
                )
            except Exception as e:
                return await self.invalid_request(f"Invalid config: {e}")

        else:
            return await self.invalid_request(f"Unknown action: {action}")

    async def post(self, request: web.Request) -> web.Response:
        """Add scene or playlist mapping for a mood."""
        try:
            data = await request.json()
        except JSONDecodeError:
            return await self.json_decode_error()

        if not hasattr(self._ledfx, "mood") or self._ledfx.mood is None:
            return await self.invalid_request("Mood manager not available")

        mood = data.get("mood")
        if not mood:
            return await self.invalid_request("mood required")

        scene_id = data.get("scene_id")
        playlist_id = data.get("playlist_id")

        if not scene_id and not playlist_id:
            return await self.invalid_request(
                "scene_id or playlist_id required"
            )

        config = self._ledfx.mood.get_config()

        if scene_id:
            if "scene_mapping" not in config:
                config["scene_mapping"] = {}
            config["scene_mapping"][mood] = scene_id

        if playlist_id:
            if "playlist_mapping" not in config:
                config["playlist_mapping"] = {}
            config["playlist_mapping"][mood] = playlist_id

        try:
            validated = self._ledfx.mood.update_config(config)
            return await self.request_success(
                type="success",
                message=f"Mood mapping for '{mood}' updated",
                data={"config": validated},
            )
        except Exception as e:
            return await self.invalid_request(f"Invalid config: {e}")

    async def delete(self, request: web.Request) -> web.Response:
        """Remove scene or playlist mapping for a mood."""
        try:
            data = await request.json()
        except JSONDecodeError:
            return await self.json_decode_error()

        if not hasattr(self._ledfx, "mood") or self._ledfx.mood is None:
            return await self.invalid_request("Mood manager not available")

        mood = data.get("mood")
        if not mood:
            return await self.invalid_request("mood required")

        mapping_type = data.get("type", "scene")  # "scene" or "playlist"

        config = self._ledfx.mood.get_config()

        if mapping_type == "scene":
            if "scene_mapping" in config and mood in config["scene_mapping"]:
                del config["scene_mapping"][mood]
        elif mapping_type == "playlist":
            if (
                "playlist_mapping" in config
                and mood in config["playlist_mapping"]
            ):
                del config["playlist_mapping"][mood]
        else:
            return await self.invalid_request(
                "type must be 'scene' or 'playlist'"
            )

        try:
            validated = self._ledfx.mood.update_config(config)
            return await self.request_success(
                type="success",
                message=f"Mood mapping for '{mood}' removed",
                data={"config": validated},
            )
        except Exception as e:
            return await self.invalid_request(f"Invalid config: {e}")
