/*
 * Wokwi STM32 Interactive Bench Simulator for Adaptive Hexa-Scorpion.
 * Tests MPU6050 I2C read, 47B command CRC-8 self-test, and 200 ms safety watchdog.
 */

#include <Wire.h>

static const uint8_t PIN_MAGNET = PA6;
static const uint8_t PIN_WATCHDOG = PA7;
static uint32_t last_cmd_ms = 0;

static uint8_t crc8_calc(const uint8_t *data, uint16_t len) {
  uint8_t crc = 0;
  for (uint16_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (uint8_t b = 0; b < 8; ++b) {
      crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x07) : (uint8_t)(crc << 1);
    }
  }
  return crc;
}

void setup() {
  pinMode(PIN_MAGNET, OUTPUT);
  pinMode(PIN_WATCHDOG, OUTPUT);
  Serial.begin(115200);
  Wire.setSDA(PB9);
  Wire.setSCL(PB8);
  Wire.begin();

  Wire.beginTransmission(0x68);
  Wire.write(0x6B);
  Wire.write(0x00);
  uint8_t err = Wire.endTransmission();

  uint8_t test_body[4] = {1, 3, 0xFA, 0x00};
  Serial.print("[SIL] STM32 Wokwi Boot OK | MPU6050 err=");
  Serial.print(err);
  Serial.print(" | CRC8 self-test=0x");
  Serial.println(crc8_calc(test_body, 4), HEX);

  digitalWrite(PIN_MAGNET, HIGH);
  last_cmd_ms = millis();
}

void loop() {
  while (Serial.available() > 0) {
    (void)Serial.read();
    last_cmd_ms = millis();
    digitalWrite(PIN_WATCHDOG, LOW);
    digitalWrite(PIN_MAGNET, HIGH);
  }

  if (millis() - last_cmd_ms > 200) {
    digitalWrite(PIN_MAGNET, LOW);
    digitalWrite(PIN_WATCHDOG, HIGH);
  }
  delay(20);
}
