/*
 * ForgeSight ESP32 USB-Serial I/O Bridge Firmware
 *
 * Replaces Orange Pi 5 GPIO when running the edge runtime on a laptop.
 * Interfaces with PC817 optocouplers (trigger input) and MOSFET/transistor
 * drivers (12V tower light, 85 dB piezo buzzer, LED ring PWM).
 *
 * Pin assignments below are defaults — confirm against electrical/ before flashing.
 */

#include <Arduino.h>

// --- Pin Configuration (confirm with Aratrik & Kartikay) ---
static const int PIN_TRIGGER_IN = 34;  // Opto-isolated sensor input (input-only pin)
static const int PIN_TOWER_G    = 25;  // Green tower light MOSFET
static const int PIN_TOWER_R    = 26;  // Red tower light MOSFET
static const int PIN_TOWER_A    = 27;  // Amber tower light MOSFET
static const int PIN_BUZZER     = 14;  // Piezo buzzer MOSFET + flyback diode
static const int PIN_LED_PWM    = 13;  // 12V LED ring PWM MOSFET

// --- Timing & Safety Constants ---
static const unsigned long BAUDRATE = 115200;
static const unsigned long DEBOUNCE_MS = 15;
static const unsigned long WATCHDOG_TIMEOUT_MS = 5000;

static unsigned long lastTriggerMs = 0;
static int lastTriggerState = HIGH;  // Active-low PC817 pull-up default
static unsigned long lastHostContactMs = 0;
static bool watchdogTripped = false;
static String rxBuffer;

void applyOutputs(bool g, bool r, bool a, bool b, int pwmPct) {
  int clamped = constrain(pwmPct, 0, 100);
  int duty255 = map(clamped, 0, 100, 0, 255);
  digitalWrite(PIN_TOWER_G, g ? HIGH : LOW);
  digitalWrite(PIN_TOWER_R, r ? HIGH : LOW);
  digitalWrite(PIN_TOWER_A, a ? HIGH : LOW);
  digitalWrite(PIN_BUZZER,  b ? HIGH : LOW);
  analogWrite(PIN_LED_PWM, duty255);
}

void setSafeFaultState() {
  applyOutputs(false, false, true, false, 0);
}

void handleLine(const String& line) {
  lastHostContactMs = millis();
  watchdogTripped = false;

  if (line == "PING") {
    Serial.println("PONG");
    return;
  }

  if (line.startsWith("OUT ")) {
    int g = 0, r = 0, a = 0, b = 0, pwm = 0;
    int matched = sscanf(
      line.c_str(),
      "OUT G=%d R=%d A=%d B=%d PWM=%d",
      &g, &r, &a, &b, &pwm
    );
    if (matched == 5) {
      applyOutputs(g != 0, r != 0, a != 0, b != 0, pwm);
      Serial.println("OK");
    } else {
      Serial.println("ERR_PARSE");
    }
    return;
  }

  Serial.println("ERR_CMD");
}

void setup() {
  pinMode(PIN_TRIGGER_IN, INPUT_PULLUP);
  pinMode(PIN_TOWER_G, OUTPUT);
  pinMode(PIN_TOWER_R, OUTPUT);
  pinMode(PIN_TOWER_A, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_LED_PWM, OUTPUT);

  setSafeFaultState();  // Startup: Amber ON, illumination & buzzer OFF
  Serial.begin(BAUDRATE);
  lastHostContactMs = millis();
}

void loop() {
  unsigned long now = millis();

  // 1. Poll opto-isolated trigger input (active-low falling edge + 15 ms lockout)
  int trigState = digitalRead(PIN_TRIGGER_IN);
  if (lastTriggerState == HIGH && trigState == LOW) {
    if (now - lastTriggerMs >= DEBOUNCE_MS) {
      lastTriggerMs = now;
      Serial.println("TRIG");
    }
  }
  lastTriggerState = trigState;

  // 2. Process incoming USB-serial commands from laptop
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\n') {
      rxBuffer.trim();
      if (rxBuffer.length() > 0) {
        handleLine(rxBuffer);
      }
      rxBuffer = "";
    } else if (c != '\r') {
      if (rxBuffer.length() < 96) {
        rxBuffer += c;
      }
    }
  }

  // 3. Hardware watchdog: revert to safe Amber state if laptop goes silent
  if (!watchdogTripped && (now - lastHostContactMs > WATCHDOG_TIMEOUT_MS)) {
    watchdogTripped = true;
    setSafeFaultState();
    Serial.println("WDT_TRIP");
  }
}
