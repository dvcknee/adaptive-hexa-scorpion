/*
 * STM32CubeIDE target integration hook (Nucleo-F446RE / BluePill STM32F103C8T6).
 * Compiled only when USE_HAL_DRIVER is defined by STM32CubeIDE.
 *
 * Pinout (Nucleo-F446RE):
 *   USART2 (PA2 TX, PA3 RX) : 921600 bps 8N1 (ST-Link Virtual COM Port to ROS 2 Host)
 *   I2C1   (PB8 SCL, PB9 SDA): 400 kHz Fast-Mode (2x PCA9685, MPU6050, 2x VL53L0X)
 *   PC0 / PC1               : GPIO Output (VL53L0X XSHUT Left / Right)
 *   PC2                     : GPIO Output (MOSFET Gate for 5V Electromagnet)
 *   PA5                     : GPIO Output (LD2 Heartbeat LED)
 */

#ifdef USE_HAL_DRIVER

#include "main.h"
#include "swc_actuator_ctrl.h"

extern I2C_HandleTypeDef hi2c1;
extern UART_HandleTypeDef huart2;

#define RX_RING_SIZE 128u /* Power-of-two lock-free SPSC ring buffer */

static volatile uint8_t g_rx_ring[RX_RING_SIZE];
static volatile uint8_t g_rx_head = 0u;
static volatile uint8_t g_rx_tail = 0u;
static uint8_t g_uart_isr_byte = 0u;
static swc_ctrl_t g_swc;

/* Short, non-blocking UART RX ISR: pushes 1 byte into SPSC ring buffer */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart) {
    if (huart == &huart2) {
        uint8_t next = (uint8_t)((g_rx_head + 1u) & (RX_RING_SIZE - 1u));
        if (next != g_rx_tail) {
            g_rx_ring[g_rx_head] = g_uart_isr_byte;
            g_rx_head = next;
        }
        (void)HAL_UART_Receive_IT(&huart2, &g_uart_isr_byte, 1u);
    }
}

static uint32_t stm32_get_tick_ms(void *ctx) {
    (void)ctx;
    return HAL_GetTick();
}

static bool stm32_i2c_write_reg(void *ctx, uint8_t addr7, uint8_t reg, const uint8_t *data, uint16_t len) {
    (void)ctx;
    return HAL_I2C_Mem_Write(&hi2c1, (uint16_t)(addr7 << 1), reg, I2C_MEMADD_SIZE_8BIT, (uint8_t *)data, len, 5u) == HAL_OK;
}

static bool stm32_i2c_read_reg(void *ctx, uint8_t addr7, uint8_t reg, uint8_t *data, uint16_t len) {
    (void)ctx;
    return HAL_I2C_Mem_Read(&hi2c1, (uint16_t)(addr7 << 1), reg, I2C_MEMADD_SIZE_8BIT, data, len, 5u) == HAL_OK;
}

static void stm32_uart_tx(void *ctx, const uint8_t *data, uint16_t len) {
    (void)ctx;
    (void)HAL_UART_Transmit(&huart2, (uint8_t *)data, len, 5u);
}

static void stm32_gpio_write(void *ctx, mcal_gpio_pin_t pin, bool high) {
    (void)ctx;
    GPIO_PinState st = high ? GPIO_PIN_SET : GPIO_PIN_RESET;
    switch (pin) {
        case MCAL_GPIO_XSHUT_LEFT:
            HAL_GPIO_WritePin(GPIOC, GPIO_PIN_0, st);
            break;
        case MCAL_GPIO_XSHUT_RIGHT:
            HAL_GPIO_WritePin(GPIOC, GPIO_PIN_1, st);
            break;
        case MCAL_GPIO_MAGNET:
            HAL_GPIO_WritePin(GPIOC, GPIO_PIN_2, st);
            break;
        case MCAL_GPIO_HEARTBEAT:
            HAL_GPIO_WritePin(GPIOA, GPIO_PIN_5, st);
            break;
    }
}

static const mcal_bus_t g_stm32_bus = {
    .ctx = NULL,
    .get_tick_ms = stm32_get_tick_ms,
    .i2c_write_reg = stm32_i2c_write_reg,
    .i2c_read_reg = stm32_i2c_read_reg,
    .uart_tx = stm32_uart_tx,
    .gpio_write = stm32_gpio_write,
};

void scorpion_stm32_setup(bool bench_center_only) {
    (void)swc_init(&g_swc, &g_stm32_bus);
    if (bench_center_only) {
        (void)swc_center_all_servos(&g_swc);
        return;
    }
    (void)HAL_UART_Receive_IT(&huart2, &g_uart_isr_byte, 1u);
}

void scorpion_stm32_loop(void) {
    while (g_rx_tail != g_rx_head) {
        uint8_t b = g_rx_ring[g_rx_tail];
        g_rx_tail = (uint8_t)((g_rx_tail + 1u) & (RX_RING_SIZE - 1u));
        swc_feed_uart_byte(&g_swc, b);
    }
    swc_cyclic_watchdog(&g_swc);
}

#endif /* USE_HAL_DRIVER */
