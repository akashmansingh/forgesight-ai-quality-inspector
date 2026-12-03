"""ESP32 USB-Serial I/O bridge controller for Laptop <-> ESP32 hardware link.

Replaces direct Orange Pi 5 GPIO when running the edge pipeline on a laptop.
The ESP32 sits behind the PC817 optocoupler bank, drives the 12V tower light,
piezo buzzer, and LED ring PWM MOSFET, and forwards debounced trigger events.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional, Protocol

from software.edge.io_control.debounce import Debouncer
from software.edge.io_control.gpio import GPIOController, OutputState

log = logging.getLogger(__name__)


class SerialTransport(Protocol):
    """Minimal newline-oriented serial transport for dependency injection."""

    def write_line(self, line: str) -> None: ...

    def read_line(self) -> Optional[str]: ...

    def close(self) -> None: ...


class PySerialTransport:
    """pyserial-backed transport (lazy import so mock/test runs need no pyserial)."""

    def __init__(self, port: str, baudrate: int = 115200, timeout_s: float = 0.05) -> None:
        try:
            import serial  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is required for --serial-port; install it with `pip install pyserial`"
            ) from exc
        self._serial = serial.Serial(port=port, baudrate=baudrate, timeout=timeout_s)

    def write_line(self, line: str) -> None:
        payload = (line.rstrip("\r\n") + "\n").encode("ascii")
        self._serial.write(payload)
        self._serial.flush()

    def read_line(self) -> Optional[str]:
        raw = self._serial.readline()
        if not raw:
            return None
        return raw.decode("ascii", errors="replace").strip()

    def close(self) -> None:
        if self._serial.is_open:
            self._serial.close()


def format_output_command(state: OutputState) -> str:
    """Format an OutputState into the compact ESP32 ASCII command."""
    pwm = max(0, min(100, int(round(state.ring_pwm_pct))))
    return (
        f"OUT G={int(state.green)} R={int(state.red)} "
        f"A={int(state.amber)} B={int(state.buzzer)} PWM={pwm}"
    )


class ESP32GPIOController(GPIOController):
    """Drives tower light, buzzer, and LED ring PWM via an ESP32 over USB serial."""

    def __init__(
        self,
        transport: SerialTransport,
        debouncer: Optional[Debouncer] = None,
        on_watchdog_trip: Optional[Callable[[], None]] = None,
    ) -> None:
        self._transport = transport
        self._debouncer = debouncer or Debouncer(window_ms=15.0)
        self._on_watchdog_trip = on_watchdog_trip
        self._pending_trigger = False
        self.last_command: str = ""
        super().__init__()

    def _apply(self, state: OutputState) -> None:
        cmd = format_output_command(state)
        self.last_command = cmd
        self._transport.write_line(cmd)
        log.debug("ESP32 TX: %s", cmd)

    def _handle_rx_line(self, line: str) -> None:
        if line == "TRIG":
            if self._debouncer.accept():
                self._pending_trigger = True
            else:
                log.debug("ESP32 TRIG ignored by software debouncer")
        elif line == "WDT_TRIP":
            log.error("ESP32 hardware watchdog tripped")
            if self._on_watchdog_trip:
                self._on_watchdog_trip()
        else:
            log.debug("ESP32 RX: %s", line)

    def ping(self) -> bool:
        """Send a heartbeat to keep the ESP32 hardware watchdog fed."""
        self._transport.write_line("PING")
        for _ in range(8):
            line = self._transport.read_line()
            if not line:
                return False
            if line == "PONG":
                return True
            self._handle_rx_line(line)
        return False

    def poll_trigger(self) -> bool:
        """Drain pending serial lines; return True if a debounced TRIG arrived."""
        while True:
            line = self._transport.read_line()
            if not line:
                break
            self._handle_rx_line(line)
        triggered = self._pending_trigger
        self._pending_trigger = False
        return triggered

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._transport.close()
