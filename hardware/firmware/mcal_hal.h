#ifndef MCAL_HAL_H
#define MCAL_HAL_H

#include <stdbool.h>
#include <stdint.h>

/*
 * AUTOSAR-inspired MCAL hardware abstraction for STM32 (Nucleo-F446RE / F103C8T6)
 * and Host PC SIL testing. Zero dynamic memory allocation.
 */

typedef enum {
    MCAL_GPIO_XSHUT_LEFT = 0,  /* PC0: VL53L0X left XSHUT */
    MCAL_GPIO_XSHUT_RIGHT = 1, /* PC1: VL53L0X right XSHUT */
    MCAL_GPIO_MAGNET = 2,      /* PC2: MOSFET gate for 5V electromagnet */
    MCAL_GPIO_HEARTBEAT = 3    /* PA5 / PC13: Status LED */
} mcal_gpio_pin_t;

typedef struct {
    void *ctx;
    uint32_t (*get_tick_ms)(void *ctx);
    bool (*i2c_write_reg)(void *ctx, uint8_t dev_addr7, uint8_t reg, const uint8_t *data, uint16_t len);
    bool (*i2c_read_reg)(void *ctx, uint8_t dev_addr7, uint8_t reg, uint8_t *data, uint16_t len);
    void (*uart_tx)(void *ctx, const uint8_t *data, uint16_t len);
    void (*gpio_write)(void *ctx, mcal_gpio_pin_t pin, bool high);
} mcal_bus_t;

#endif
