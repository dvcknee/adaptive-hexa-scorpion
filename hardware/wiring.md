# Phase 2 Hardware Wiring & Power Architecture

## 1. Power Isolation Rules (Mandatory)
- **Never power servos from the MCU 5V pin.** Use dedicated UBEC rails (`6.0V` for PWM or `7.4V` direct 2S for `STS3215` bus servos) rated for `>= 15A` peak.
- **Common Ground:** Connect `GND` of the battery, UBECs, `PCA9685` boards, and `STM32`/`ESP32` at a single star-ground point.
- **Flyback Protection:** Always place a Schottky diode (`1N5819`) in reverse-parallel across the `5V` electromagnet coil.

## 2. Bus & Pin Mapping (STM32 / ESP32 Reference)

| Subsystem | Bus / Pin | Address / Rate | Notes |
| :--- | :--- | :--- | :--- |
| Host ROS 2 Link | `USART1` / USB-CDC | `921600 bps`, `8N1` | 50 Hz binary `SCORP` frame + `CRC8` |
| `PCA9685 #1` (Legs `L1..L4`, `R1..R4`) | `I2C1` (`SCL/SDA`) | `0x40`, `50 Hz` PWM | Channels `0..15` (`16` leg DOF) |
| `PCA9685 #2` (Tail + Gripper) | `I2C1` (`SCL/SDA`) | `0x41`, `50 Hz` PWM | Channels `0..4` (`4` tail + `1` gripper) |
| `MPU6050` / `BNO085` IMU | `I2C1` (`SCL/SDA`) | `0x68` / `0x4A`, `400 kHz` | Mounted flat at torso center (`imu_site`) |
| `VL53L0X` Left & Right | `I2C1` + 2x `XSHUT` GPIO | `0x30`, `0x31` (muxed at boot) | Mounted under front claws (`y = +-7.2 cm`) |
| Electromagnet Control | `GPIO_MAGNET` -> MOSFET Gate | Digital `0/1` | Pull-down `10k` resistor on Gate |

## 3. Binary UART Frame Contract (`50 Hz`)

### Host -> MCU Command Frame (`47 bytes`)
| Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..1` | `SOF` | `uint8[2]` | `0xAA, 0x55` sync header |
| `2` | `seq` | `uint8` | Rolling sequence counter (`0..255`) |
| `3` | `flags` | `uint8` | Bit 0: `magnet_on`, Bit 1: `enable_servos` |
| `4..43` | `targets_mrad` | `int16[20]` (LE) | 20-DOF joint targets in milliradians (`16` legs + `4` tail) |
| `44..45` | `gripper_mrad` | `int16` (LE) | Gripper target in milliradians |
| `46` | `crc8` | `uint8` | CRC-8 (`poly=0x07`, bytes `2..45`) |

### MCU -> Host Telemetry Frame (`27 bytes`)
| Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..1` | `SOF` | `uint8[2]` | `0x55, 0xAA` sync header |
| `2` | `seq` | `uint8` | Echoed sequence counter |
| `3..10` | `imu_quat` | `int16[4]` (LE) | Quaternion `(w, x, y, z)` scaled by `10000` |
| `11..16` | `imu_gyro` | `int16[3]` (LE) | Angular velocity `(gx, gy, gz)` in `mrad/s` |
| `17..20` | `cliffs_mm` | `uint16[2]` (LE) | `[cliff_left_mm, cliff_right_mm]` |
| `21..25` | `reserved` | `uint8[5]` | Fault / voltage status (`vbat_mv` etc.) |
| `26` | `crc8` | `uint8` | CRC-8 (`poly=0x07`, bytes `2..25`) |
