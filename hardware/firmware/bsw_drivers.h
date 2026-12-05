#ifndef BSW_DRIVERS_H
#define BSW_DRIVERS_H

#include <stdbool.h>
#include <stdint.h>

#include "mcal_hal.h"

#define PCA9685_ADDR_LEGS 0x40u
#define PCA9685_ADDR_TAIL 0x41u

#define MPU6050_ADDR 0x68u

#define VL53L0X_ADDR_DEFAULT 0x29u
#define VL53L0X_ADDR_LEFT 0x30u
#define VL53L0X_ADDR_RIGHT 0x31u

bool bsw_pca9685_init_50hz(const mcal_bus_t *bus, uint8_t addr7);
bool bsw_pca9685_set_ticks(const mcal_bus_t *bus, uint8_t addr7, uint8_t first_ch, const uint16_t *ticks, uint8_t count);
bool bsw_pca9685_all_off(const mcal_bus_t *bus, uint8_t addr7);

bool bsw_vl53l0x_mux_init(const mcal_bus_t *bus);
uint16_t bsw_vl53l0x_read_mm(const mcal_bus_t *bus, uint8_t addr7, uint16_t fallback_mm);

bool bsw_mpu6050_init(const mcal_bus_t *bus);
bool bsw_mpu6050_read(const mcal_bus_t *bus, int16_t quat_1e4[4], int16_t gyro_mrad_s[3]);

#endif
