/*
 * FRIDAY Hardware Node Firmware (Arduino Uno / ESP32)
 * Speaks line-delimited JSON commands over USB Serial at 115200 baud.
 *
 * Supported commands:
 *   {"cmd":"PING"}
 *   {"cmd":"SET_LED","params":{"state":"ON"}}
 *   {"cmd":"SET_RELAY","params":{"channel":1,"state":"OFF"}}
 *   {"cmd":"ESTOP"}
 */

const int STATUS_LED_PIN = LED_BUILTIN;
const int RELAY_1_PIN = 7;

bool estopLatched = false;

void setup() {
  Serial.begin(115200);
  pinMode(STATUS_LED_PIN, OUTPUT);
  pinMode(RELAY_1_PIN, OUTPUT);
  digitalWrite(STATUS_LED_PIN, LOW);
  digitalWrite(RELAY_1_PIN, LOW);
}

void loop() {
  if (!Serial.available()) {
    return;
  }

  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) {
    return;
  }

  if (line.indexOf("\"ESTOP\"") >= 0) {
    estopLatched = true;
    digitalWrite(STATUS_LED_PIN, LOW);
    digitalWrite(RELAY_1_PIN, LOW);
    Serial.println("{\"ok\":true,\"status\":\"ESTOP_ENGAGED\"}");
    return;
  }

  if (line.indexOf("\"PING\"") >= 0) {
    Serial.println("{\"ok\":true,\"node\":\"friday_arduino\",\"estop\":" + String(estopLatched ? "true" : "false") + "}");
    return;
  }

  if (estopLatched) {
    Serial.println("{\"ok\":false,\"error\":\"ESTOP latched on device\"}");
    return;
  }

  if (line.indexOf("\"SET_LED\"") >= 0) {
    bool on = line.indexOf("\"ON\"") >= 0 || line.indexOf("true") >= 0;
    digitalWrite(STATUS_LED_PIN, on ? HIGH : LOW);
    Serial.println(String("{\"ok\":true,\"led\":\"") + (on ? "ON" : "OFF") + "\"}");
    return;
  }

  if (line.indexOf("\"SET_RELAY\"") >= 0) {
    bool on = line.indexOf("\"ON\"") >= 0 || line.indexOf("true") >= 0;
    digitalWrite(RELAY_1_PIN, on ? HIGH : LOW);
    Serial.println(String("{\"ok\":true,\"relay_1\":\"") + (on ? "ON" : "OFF") + "\"}");
    return;
  }

  Serial.println("{\"ok\":false,\"error\":\"Unsupported command\"}");
}
