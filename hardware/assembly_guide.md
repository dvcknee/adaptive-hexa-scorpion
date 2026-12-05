# Phase 2 STM32 Bench Assembly & Bring-up Guide

Step-by-step physical assembly checklist for `Nucleo-F446RE` (or `BluePill STM32F103C8T6` + `CP2102` + `ST-Link V2`) driving `2x PCA9685`, `MPU6050`, `2x VL53L0X`, and `21` servos.

## 1. Power Block Diagram

```text
[LiPo 2S/3S Battery]
   +-- [UBEC #1: 6.0V 10A] ----> PCA9685 #1 V+ terminal (16 leg servos CH0..15)
   +-- [UBEC #2: 6.0V 10A] --+-> PCA9685 #2 V+ terminal (4 tail + 1 gripper CH0..4)
   |                         +-> (+) 5V Electromagnet (with reverse 1N5819 diode)
   +-- Star Ground (GND) <------ Common GND: Battery, 2x UBEC, 2x PCA9685, MOSFET Source, STM32 GND

[ROS 2 Host PC / Pi] <==(USART2 USB-VCP 921600 bps)==> [STM32 Nucleo-F446RE]
   +-- 3.3V Logic Rail ---> VCC pin of PCA9685 #1, PCA9685 #2, MPU6050, 2x VL53L0X
   +-- I2C1 (PB8/PB9) ----> Parallel SCL/SDA to all 5 modules (400 kHz)
   +-- PC0 / PC1 ---------> XSHUT pins of Left & Right VL53L0X
   +-- PC2 ---------------> 220R -> MOSFET Gate (with 10k pull-down to GND)
```

## 2. 6-Step Safe Bring-up Checklist

1. **Verify UBEC Voltage Before Connecting Servos:**
   - Power the two UBECs from the LiPo pack while disconnected from `PCA9685`.
   - Measure `6.0V` (`+-0.1V`) with a multimeter before wiring into `PCA9685` `V+`. Never connect servo `V+` to STM32 `5V` or `3.3V`.
2. **Set `PCA9685` Hardware I2C Addresses:**
   - `PCA9685 #1` (16 legs): leave address pads open (`0x40`).
   - `PCA9685 #2` (tail + gripper): solder-bridge pad **`A0`** (`0x41`).
   - Supply `VCC = 3.3V` from STM32 so I2C logic stays `3.3V`-safe.
3. **Wire Dual `VL53L0X` `XSHUT` Lines:**
   - Connect Left `XSHUT -> PC0` and Right `XSHUT -> PC1`. `bsw_vl53l0x_mux_init()` holds both low at boot, then assigns `0x30` (Left) and `0x31` (Right).
4. **Protect the Electromagnet Switch:**
   - Solder a `1N5819` Schottky diode in reverse-parallel across the `5V` magnet leads (cathode stripe to `+`). Drive the low side via an logic-level N-MOSFET (`AO3400` / `IRLZ44N`) with a `10k` Gate-to-GND resistor.
5. **Center All 21 Servo Horns Before Mechanical Assembly (`bench_center_only = true`):**
   - Plug all 21 bare servos into `PCA9685 #1` (`CH0..15`) and `PCA9685 #2` (`CH0..4`) **before** screwing plastic horns onto 3D-printed links.
   - Call `scorpion_stm32_setup(true)` (`swc_center_all_servos`) to command `0 mrad` (`307 ticks` / `1500 us`) on all channels, align links to the default `0 rad` pose, then fasten horn screws.
6. **Suspended On-Bench Test Before Tabletop Walk:**
   - Place the scorpion torso on a stand so all 8 legs hang freely off the table.
   - Launch `ros2 launch scorpion_ros2 scorpion_hw.launch.py port:=/dev/ttyACM0`, verify `/cliff_sensors` and `/imu/data` update at `50 Hz`, and test a slow `cmd_vel` (`x = 0.2`). If any servo rotates backward due to mirror mounting, flip its `.dir = -1` entry in `swc_actuator_ctrl.c`.
   - Unplug USB while active to confirm the **`200 ms` Safety Watchdog** cuts `PC2` (`MAGNET`) and disables `PCA9685` outputs immediately.
