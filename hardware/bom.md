# Phase 2 Bill of Materials (BOM)

Component selection is sized directly from the unclipped MuJoCo steady-state torque audit (`uv run python -m scorpion_sim.torque_audit`):
- **Legs (`16` joints):** `0.657 Nm` (`6.70 kg.cm`) RMS under 2-leg lock fault -> select **`>= 12-15 kg.cm`** servos (1.8x-2.2x continuous margin).
- **Tail Base (`2` joints):** `0.641 Nm` (`6.53 kg.cm`) peak with `100g` payload -> select **`>= 15-20 kg.cm`** servos.
- **Tail Distal + Gripper (`3` joints):** `0.446 Nm` (`4.55 kg.cm`) peak / `3.0 N` tendon -> select **`>= 8-10 kg.cm`** servos.

## 1. Actuators & Power

| Qty | Item | Recommended Spec | Role |
| :--- | :--- | :--- | :--- |
| 18 | `STS3215` Serial Bus Servo (`19.5 kg.cm` @ 7.4V) **or** `MG996R`/`DS3218` PWM | `>= 12-15 kg.cm`, metal gear | 16 leg DOF + 2 tail base DOF |
| 3 | `MG90S` / `DS3218` / `STS3215` | `>= 5-10 kg.cm`, metal gear | 2 distal tail pitch + 1 gripper |
| 1 | `5V 2.5kg` Mini Electromagnet (`20x15 mm`) | `5V`, `~0.4 A` | Rear steel plate pickup |
| 1 | N-Channel Logic MOSFET Module (`IRLZ44N` / `AO3400`) + Flyback Diode (`1N5819`) | `>= 2 A` | Safe MCU switching for electromagnet |
| 1 | `LiPo 2S` (`7.4V 2200mAh 25C`) or `3S` (`11.1V`) | High-discharge pack + XT60 | Main battery |
| 2 | `6V / 7.4V 10A` Step-Down UBEC (e.g., `Hobbywing 10A` or `LM2596` high-current) | `>= 15 A` combined | Dedicated servo power rails (left/right + tail) |

## 2. Compute, MCU & Sensors

| Qty | Item | Interface | Role |
| :--- | :--- | :--- | :--- |
| 1 | `STM32F4` (`Nucleo-F446RE` / `BlackPill F411`) **or** `ESP32-S3` | USB-UART `921600 bps` | Real-time 50 Hz servo + sensor bridge |
| 2 | `PCA9685` 16-Channel 12-bit PWM Driver *(skip if using `STS3215` serial bus)* | `I2C` (`0x40`, `0x41`) | Drives 21 PWM servos cleanly |
| 1 | `BNO085` or `MPU6050` 6-DOF/9-DOF IMU | `I2C` (`0x68` / `0x4A`) | Torso orientation & gyro feedback |
| 2 | `VL53L0X` Time-of-Flight Laser Rangefinder | `I2C` (`XSHUT` addr mux) | Front claw cliff detection (`cliff_left`, `cliff_right`) |
| 1 | Host PC / Jetson / Raspberry Pi 5 (ROS 2 Humble) | USB-Serial | Runs `scorpion_controller_node` (`ONNX 50 Hz`) |
