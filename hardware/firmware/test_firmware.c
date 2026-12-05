#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "scorpion_protocol.h"
#include "swc_actuator_ctrl.h"

typedef struct {
    uint32_t now_ms;
    bool gpio_state[4];
    bool pca_legs_all_off;
    bool pca_tail_all_off;
    uint8_t last_legs_Write[64];
    uint8_t last_tlm_tx[SCORPION_TLM_FRAME_SIZE];
    uint16_t last_tlm_len;
    bool vl53_left_muxed;
    bool vl53_right_muxed;
} mock_hw_t;

static uint32_t mock_get_tick_ms(void *ctx) {
    return ((mock_hw_t *)ctx)->now_ms;
}

static bool mock_i2c_write(void *ctx, uint8_t addr7, uint8_t reg, const uint8_t *data, uint16_t len) {
    mock_hw_t *hw = (mock_hw_t *)ctx;
    if (addr7 == VL53L0X_ADDR_DEFAULT && reg == 0x8Au && len == 1u) {
        if (data[0] == VL53L0X_ADDR_LEFT) hw->vl53_left_muxed = true;
        if (data[0] == VL53L0X_ADDR_RIGHT) hw->vl53_right_muxed = true;
    }
    if (addr7 == PCA9685_ADDR_LEGS && reg == 0xFDu && len == 1u && (data[0] & 0x10u)) {
        hw->pca_legs_all_off = true;
    }
    if (addr7 == PCA9685_ADDR_TAIL && reg == 0xFDu && len == 1u && (data[0] & 0x10u)) {
        hw->pca_tail_all_off = true;
    }
    if (addr7 == PCA9685_ADDR_LEGS && reg == 0x06u && len == 64u) {
        hw->pca_legs_all_off = false;
        memcpy(hw->last_legs_Write, data, 64u);
    }
    return true;
}

static bool mock_i2c_read(void *ctx, uint8_t addr7, uint8_t reg, uint8_t *data, uint16_t len) {
    (void)ctx;
    memset(data, 0, len);
    if (addr7 == VL53L0X_ADDR_LEFT && reg == 0x1Eu && len == 2u) {
        data[0] = 0u;
        data[1] = 47u; /* 47 mm */
    } else if (addr7 == VL53L0X_ADDR_RIGHT && reg == 0x1Eu && len == 2u) {
        data[0] = 0u;
        data[1] = 52u; /* 52 mm */
    }
    return true;
}

static void mock_uart_tx(void *ctx, const uint8_t *data, uint16_t len) {
    mock_hw_t *hw = (mock_hw_t *)ctx;
    if (len == SCORPION_TLM_FRAME_SIZE) {
        memcpy(hw->last_tlm_tx, data, len);
        hw->last_tlm_len = len;
    }
}

static void mock_gpio_write(void *ctx, mcal_gpio_pin_t pin, bool high) {
    ((mock_hw_t *)ctx)->gpio_state[pin] = high;
}

int main(void) {
    mock_hw_t hw;
    memset(&hw, 0, sizeof(hw));
    mcal_bus_t bus = {
        .ctx = &hw,
        .get_tick_ms = mock_get_tick_ms,
        .i2c_write_reg = mock_i2c_write,
        .i2c_read_reg = mock_i2c_read,
        .uart_tx = mock_uart_tx,
        .gpio_write = mock_gpio_write,
    };

    swc_ctrl_t ctrl;
    assert(swc_init(&ctrl, &bus) == true);
    assert(hw.vl53_left_muxed == true);
    assert(hw.vl53_right_muxed == true);
    assert(swc_center_all_servos(&ctrl) == true);

    /* Feed noise bytes followed by a valid 47-byte command frame */
    swc_feed_uart_byte(&ctrl, 0x00u);
    swc_feed_uart_byte(&ctrl, 0xFFu);
    swc_feed_uart_byte(&ctrl, SCORPION_CMD_SOF0);
    swc_feed_uart_byte(&ctrl, 0x12u); /* false start recovery */

    uint8_t cmd_frame[SCORPION_CMD_FRAME_SIZE] = {0};
    cmd_frame[0] = SCORPION_CMD_SOF0;
    cmd_frame[1] = SCORPION_CMD_SOF1;
    cmd_frame[2] = 9u;
    cmd_frame[3] = 0x03u; /* magnet_on + enable_servos */
    cmd_frame[4] = 0xFAu; /* +250 mrad */
    cmd_frame[5] = 0x00u;
    cmd_frame[46] = scorpion_crc8(&cmd_frame[2], SCORPION_CMD_FRAME_SIZE - 3u);

    hw.now_ms = 100u;
    for (uint16_t i = 0u; i < SCORPION_CMD_FRAME_SIZE; ++i) {
        swc_feed_uart_byte(&ctrl, cmd_frame[i]);
    }
    assert(ctrl.rx_ok_count == 1u);
    assert(hw.gpio_state[MCAL_GPIO_MAGNET] == true);
    assert(hw.last_tlm_len == SCORPION_TLM_FRAME_SIZE);
    assert(hw.last_tlm_tx[2] == 9u);
    assert(hw.last_tlm_tx[17] == 47u); /* cliff_left_mm LE low byte */
    assert(hw.last_tlm_tx[19] == 52u); /* cliff_right_mm LE low byte */

    /* Feed corrupted CRC frame -> rejected without advancing rx_ok_count */
    cmd_frame[46] ^= 0xFFu;
    for (uint16_t i = 0u; i < SCORPION_CMD_FRAME_SIZE; ++i) {
        swc_feed_uart_byte(&ctrl, cmd_frame[i]);
    }
    assert(ctrl.rx_ok_count == 1u);
    assert(ctrl.rx_crc_err_count == 1u);

    /* Advance clock past 200 ms watchdog timeout -> magnet OFF + PCA9685 all-off */
    hw.now_ms = 350u;
    swc_cyclic_watchdog(&ctrl);
    assert(ctrl.watchdog_tripped == true);
    assert(hw.gpio_state[MCAL_GPIO_MAGNET] == false);
    assert(hw.pca_legs_all_off == true);
    assert(hw.pca_tail_all_off == true);

    printf("AUTOSAR-inspired STM32 firmware SIL & watchdog tests PASSED.\n");
    return 0;
}
