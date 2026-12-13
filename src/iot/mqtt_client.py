"""MQTT IoT integration framework for real hardware sensor ingestion."""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable

import paho.mqtt.client as mqtt

from config.settings import MQTT_BROKER_HOST, MQTT_BROKER_PORT, MQTT_TOPIC_PREFIX

logger = logging.getLogger(__name__)


class MQTTIoTGateway:
    """Connects to an MQTT broker to ingest live industrial IoT hardware telemetry.

    When no physical broker/sensors are connected, status remains explicitly 'disconnected'
    so the UI cleanly reports hardware unavailability and separates simulated telemetry.
    """

    def __init__(
        self,
        broker_host: str = MQTT_BROKER_HOST,
        broker_port: int = MQTT_BROKER_PORT,
        topic_prefix: str = MQTT_TOPIC_PREFIX,
        on_reading: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topic_prefix = topic_prefix
        self.on_reading = on_reading
        self.connected = False
        self.last_error: str | None = None
        self.recent_messages: deque[dict[str, Any]] = deque(maxlen=50)
        self._client: mqtt.Client | None = None
        self._lock = threading.Lock()

    def connect(self) -> tuple[bool, str]:
        """Attempt non-blocking connection to configured MQTT broker."""
        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="pm-ai-gateway")

            def _on_connect(c: Any, userdata: Any, flags: Any, reason_code: Any, properties: Any = None) -> None:
                if str(reason_code) == "Success" or getattr(reason_code, "value", 1) == 0:
                    self.connected = True
                    self.last_error = None
                    c.subscribe(f"{self.topic_prefix}/#")
                    logger.info("Connected to MQTT broker %s:%d", self.broker_host, self.broker_port)
                else:
                    self.connected = False
                    self.last_error = f"MQTT connection rejected: {reason_code}"

            def _on_message(c: Any, userdata: Any, msg: mqtt.MQTTMessage) -> None:
                try:
                    payload = json.loads(msg.payload.decode("utf-8"))
                    payload["data_source"] = "IOT_HARDWARE_MQTT"
                    payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
                    with self._lock:
                        self.recent_messages.append(payload)
                    if self.on_reading:
                        self.on_reading(payload)
                except Exception as exc:
                    logger.warning("Malformed MQTT sensor payload on %s: %s", msg.topic, exc)

            client.on_connect = _on_connect
            client.on_message = _on_message
            client.connect(self.broker_host, self.broker_port, keepalive=60)
            client.loop_start()
            self._client = client
            return True, f"Connecting to MQTT broker {self.broker_host}:{self.broker_port}"
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            logger.info("MQTT broker unavailable (%s:%d): %s", self.broker_host, self.broker_port, exc)
            return False, f"MQTT broker unreachable ({self.broker_host}:{self.broker_port}): {exc}"

    def disconnect(self) -> None:
        """Cleanly stop MQTT client loop."""
        if self._client is not None:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            except Exception:
                pass
            self._client = None
        self.connected = False

    def publish_sample_telemetry(self, payload: dict[str, Any]) -> bool:
        """Publish a telemetry payload to MQTT if connected."""
        if not self.connected or self._client is None:
            return False
        machine_id = payload.get("machine_id", "UNKNOWN")
        topic = f"{self.topic_prefix}/{machine_id}"
        res = self._client.publish(topic, json.dumps(payload))
        return res.rc == mqtt.MQTT_ERR_SUCCESS

    def get_status(self) -> dict[str, Any]:
        """Return current MQTT hardware gateway connection status."""
        with self._lock:
            msg_count = len(self.recent_messages)
        return {
            "connected": self.connected,
            "broker_host": self.broker_host,
            "broker_port": self.broker_port,
            "topic_filter": f"{self.topic_prefix}/#",
            "buffered_hardware_messages": msg_count,
            "last_error": self.last_error,
        }
