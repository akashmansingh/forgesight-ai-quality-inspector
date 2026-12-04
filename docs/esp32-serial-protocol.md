# ESP32 USB-Serial I/O Bridge Protocol

When running ForgeSight on a laptop instead of an Orange Pi 5, an **ESP32** (or Arduino Nano) connected over USB Serial (`115200` baud, `8N1`, LF-terminated ASCII lines) acts as the isolated hardware I/O bridge.

## Architecture

```text
24V/12V Sensor -> PC817 Optocoupler -> ESP32 GPIO (15 ms debounce)
                                          |
                                     USB Serial (115200)
                                          |
Laptop Edge Runtime (software/edge/main.py --serial-port COMx)
                                          |
                                     USB Serial (115200)
                                          |
ESP32 GPIO -> MOSFET/Transistor Drivers -> Tower Light (G/R/A) + Buzzer + LED Ring PWM
```

## Serial Commands

### Laptop -> ESP32
- `OUT G=<0|1> R=<0|1> A=<0|1> B=<0|1> PWM=<0-100>\n`
  - Sets tower light (Green, Red, Amber), piezo buzzer, and LED ring PWM duty cycle.
  - ESP32 replies `OK\n`.
- `PING\n`
  - Keeps the ESP32 hardware watchdog fed. ESP32 replies `PONG\n`.

### ESP32 -> Laptop
- `TRIG\n` — Emitted on a debounced (15 ms) sensor trigger edge.
- `WDT_TRIP\n` — Emitted if the laptop is silent for > 5000 ms; ESP32 autonomously forces safe state (`G=0 R=0 A=1 B=0 PWM=0`).

## Running on Laptop

```powershell
python -m software.edge.main --serial-port COM3 --wait-for-trigger --use-stub-engine --count 10
```

> Install `pyserial` (`pip install pyserial`) on the laptop before using `--serial-port`.
