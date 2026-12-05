#include "bsw_drivers.h"

/* PCA9685 registers */
#define PCA_REG_MODE1 0x00u
#define PCA_REG_LED0_ON_L 0x06u
#define PCA_REG_ALL_LED_OFF_H 0xFDu
#define PCA_REG_PRESCALE 0xFEu

/* MPU6050 registers */
#define MPU_REG_PWR_MGMT_1 0x6Bu
#define MPU_REG_ACCEL_XOUT_H 0x3Bu

/* VL53L0X address & result registers */
#define VL53_REG_I2C_SLAVE_DEVICE_ADDRESS 0x8Au
#define VL53_REG_RESULT_RANGE_MM 0x1Eu

bool bsw_pca9685_init_50hz(const mcal_bus_t *bus, uint8_t addr7) {
    if (!bus || !bus->i2c_write_reg) {
        return false;
    }
    /* Enter sleep (MODE1 = 0x10) to set 50 Hz prescaler (121 for 25 MHz internal osc) */
    uint8_t sleep_mode = 0x10u;
    uint8_t prescale = 121u;
    uint8_t wake_autoinc = 0x20u; /* Auto-increment enabled, sleep cleared */
    if (!bus->i2c_write_reg(bus->ctx, addr7, PCA_REG_MODE1, &sleep_mode, 1u)) {
        return false;
    }
    if (!bus->i2c_write_reg(bus->ctx, addr7, PCA_REG_PRESCALE, &prescale, 1u)) {
        return false;
    }
    return bus->i2c_write_reg(bus->ctx, addr7, PCA_REG_MODE1, &wake_autoinc, 1u);
}

bool bsw_pca9685_set_ticks(
    const mcal_bus_t *bus,
    uint8_t addr7,
    uint8_t first_ch,
    const uint16_t *ticks,
    uint8_t count
) {
    if (!bus || !bus->i2c_write_reg || !ticks || count == 0u || (first_ch + count) > 16u) {
        return false;
    }
    uint8_t payload[64];
    for (uint8_t i = 0u; i < count; ++i) {
        uint16_t off = ticks[i] & 0x0FFFu;
        payload[4u * i + 0u] = 0x00u; /* ON_L = 0 */
        payload[4u * i + 1u] = 0x00u; /* ON_H = 0 */
        payload[4u * i + 2u] = (uint8_t)(off & 0xFFu);
        payload[4u * i + 3u] = (uint8_t)((off >> 8) & 0x0Fu);
    }
    uint8_t start_reg = (uint8_t)(PCA_REG_LED0_ON_L + 4u * first_ch);
    return bus->i2c_write_reg(bus->ctx, addr7, start_reg, payload, (uint16_t)(4u * count));
}

bool bsw_pca9685_all_off(const mcal_bus_t *bus, uint8_t addr7) {
    if (!bus || !bus->i2c_write_reg) {
        return false;
    }
    uint8_t full_off = 0x10u; /* Bit 4 of ALL_LED_OFF_H disables all PWM outputs */
    return bus->i2c_write_reg(bus->ctx, addr7, PCA_REG_ALL_LED_OFF_H, &full_off, 1u);
}

bool bsw_vl53l0x_mux_init(const mcal_bus_t *bus) {
    if (!bus || !bus->gpio_write || !bus->i2c_write_reg) {
        return false;
    }
    /* Hold both sensors in reset, then bring up left -> 0x30, right -> 0x31 */
    bus->gpio_write(bus->ctx, MCAL_GPIO_XSHUT_LEFT, false);
    bus->gpio_write(bus->ctx, MCAL_GPIO_XSHUT_RIGHT, false);

    bus->gpio_write(bus->ctx, MCAL_GPIO_XSHUT_LEFT, true);
    uint8_t addr_l = VL53L0X_ADDR_LEFT & 0x7Fu;
    if (!bus->i2c_write_reg(bus->ctx, VL53L0X_ADDR_DEFAULT, VL53_REG_I2C_SLAVE_DEVICE_ADDRESS, &addr_l, 1u)) {
        return false;
    }

    bus->gpio_write(bus->ctx, MCAL_GPIO_XSHUT_RIGHT, true);
    uint8_t addr_r = VL53L0X_ADDR_RIGHT & 0x7Fu;
    return bus->i2c_write_reg(bus->ctx, VL53L0X_ADDR_DEFAULT, VL53_REG_I2C_SLAVE_DEVICE_ADDRESS, &addr_r, 1u);
}

uint16_t bsw_vl53l0x_read_mm(const mcal_bus_t *bus, uint8_t addr7, uint16_t fallback_mm) {
    if (!bus || !bus->i2c_read_reg) {
        return fallback_mm;
    }
    uint8_t buf[2] = {0};
    if (!bus->i2c_read_reg(bus->ctx, addr7, VL53_REG_RESULT_RANGE_MM, buf, 2u)) {
        return fallback_mm;
    }
    return (uint16_t)(((uint16_t)buf[0] << 8) | (uint16_t)buf[1]);
}

bool bsw_mpu6050_init(const mcal_bus_t *bus) {
    if (!bus || !bus->i2c_write_reg) {
        return false;
    }
    uint8_t wake = 0x00u; /* Clear sleep bit in PWR_MGMT_1 */
    return bus->i2c_write_reg(bus->ctx, MPU6050_ADDR, MPU_REG_PWR_MGMT_1, &wake, 1u);
}

static int16_t be_i16(uint8_t hi, uint8_t lo) {
    uint16_t v = ((uint16_t)hi << 8) | (uint16_t)lo;
    return (int16_t)v;
}

bool bsw_mpu6050_read(const mcal_bus_t *bus, int16_t quat_1e4[4], int16_t gyro_mrad_s[3]) {
    if (!bus || !bus->i2c_read_reg || !quat_1e4 || !gyro_mrad_s) {
        return false;
    }
    uint8_t raw[14] = {0};
    if (!bus->i2c_read_reg(bus->ctx, MPU6050_ADDR, MPU_REG_ACCEL_XOUT_H, raw, 14u)) {
        return false;
    }
    /* Accel default +-2g (16384 LSB/g); Gyro default +-250 deg/s (131 LSB/(deg/s)) */
    int16_t ax = be_i16(raw[0], raw[1]);
    int16_t ay = be_i16(raw[2], raw[3]);
    int16_t gx = be_i16(raw[8], raw[9]);
    int16_t gy = be_i16(raw[10], raw[11]);
    int16_t gz = be_i16(raw[12], raw[13]);

    /* Convert gyro LSB -> mrad/s: 1 deg/s = 17.453 mrad/s; 17.453 / 131 ~= 133 / 1000 */
    gyro_mrad_s[0] = (int16_t)(((int32_t)gx * 133) / 1000);
    gyro_mrad_s[1] = (int16_t)(((int32_t)gy * 133) / 1000);
    gyro_mrad_s[2] = (int16_t)(((int32_t)gz * 133) / 1000);

    /* Small-angle tilt quaternion approximation (w, x, y, 0) scaled by 10000 */
    int32_t qx = ((int32_t)ay * 5000) / 16384;
    int32_t qy = (-(int32_t)ax * 5000) / 16384;
    if (qx > 7000) qx = 7000;
    if (qx < -7000) qx = -7000;
    if (qy > 7000) qy = 7000;
    if (qy < -7000) qy = -7000;

    quat_1e4[0] = 10000;
    quat_1e4[1] = (int16_t)qx;
    quat_1e4[2] = (int16_t)qy;
    quat_1e4[3] = 0;
    return true;
}
