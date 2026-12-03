from collections import deque
from typing import List, Optional

from software.common.schemas import InspectionDecision as R
from software.edge.io_control.debounce import Debouncer
from software.edge.io_control.esp32_serial import ESP32GPIOController, format_output_command
from software.edge.io_control.gpio import OutputState


class FakeSerialTransport:
    def __init__(self, rx_lines: Optional[List[str]] = None) -> None:
        self.tx: List[str] = []
        self.rx = deque(rx_lines or [])
        self.closed = False

    def write_line(self, line: str) -> None:
        self.tx.append(line)

    def read_line(self) -> Optional[str]:
        return self.rx.popleft() if self.rx else None

    def close(self) -> None:
        self.closed = True


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_format_output_command_clamps_pwm():
    cmd = format_output_command(OutputState(green=True, ring_pwm_pct=135.4))
    assert cmd == "OUT G=1 R=0 A=0 B=0 PWM=100"


def test_esp32_gpio_emits_expected_serial_commands():
    tx = FakeSerialTransport()
    ctrl = ESP32GPIOController(tx)
    assert tx.tx[-1] == "OUT G=0 R=0 A=1 B=0 PWM=0"  # startup safe/amber

    ctrl.show_result(R.PASS)
    assert tx.tx[-1] == "OUT G=1 R=0 A=0 B=0 PWM=100"

    ctrl.show_result(R.FAIL)
    assert tx.tx[-1] == "OUT G=0 R=1 A=0 B=1 PWM=100"

    ctrl.show_result(R.RECHECK)
    assert tx.tx[-1] == "OUT G=0 R=0 A=1 B=0 PWM=100"

    ctrl.close()
    assert tx.tx[-1] == "OUT G=0 R=0 A=0 B=0 PWM=0"
    assert tx.closed


def test_esp32_poll_trigger_debounces_and_handles_wdt_trip():
    clk = FakeClock()
    wdt_trips = []
    tx = FakeSerialTransport(["OK", "TRIG", "TRIG", "WDT_TRIP"])
    ctrl = ESP32GPIOController(
        tx,
        debouncer=Debouncer(window_ms=15.0, clock=clk),
        on_watchdog_trip=lambda: wdt_trips.append(True),
    )
    assert ctrl.poll_trigger() is True
    assert len(wdt_trips) == 1

    # Second TRIG after >15ms is accepted
    clk.t = 0.020
    tx.rx.append("TRIG")
    assert ctrl.poll_trigger() is True


def test_esp32_ping_checks_pong_without_dropping_trigger():
    tx = FakeSerialTransport(["TRIG", "PONG"])
    ctrl = ESP32GPIOController(tx)
    assert ctrl.ping() is True
    assert tx.tx[-1] == "PING"
    assert ctrl.poll_trigger() is True


def test_cli_parses_serial_port_flags():
    from software.edge.main import build_parser

    args = build_parser().parse_args([
        "--serial-port", "COM4",
        "--baudrate", "115200",
        "--wait-for-trigger",
        "--use-stub-engine",
    ])
    assert args.serial_port == "COM4"
    assert args.baudrate == 115200
    assert args.wait_for_trigger is True
