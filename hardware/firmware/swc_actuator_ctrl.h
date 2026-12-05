#ifndef SWC_ACTUATOR_CTRL_H
#define SWC_ACTUATOR_CTRL_H

#include <stdbool.h>
#include <stdint.h>

#include "bsw_drivers.h"
#include "mcal_hal.h"
#include "scorpion_protocol.h"

#define SCORPION_TOTAL_SERVOS 21u
#define SCORPION_WATCHDOG_TIMEOUT_MS 200u

typedef struct {
    int8_t dir;         /* +1 or -1 for reversed servo mounting */
    int16_t offset_mrad; /* Mechanical horn trim in milliradians */
    int16_t min_mrad;    /* Lower joint limit from scorpion.xml */
    int16_t max_mrad;    /* Upper joint limit from scorpion.xml */
} servo_calib_t;

typedef struct {
    const mcal_bus_t *bus;
    servo_calib_t calib[SCORPION_TOTAL_SERVOS];
    uint8_t rx_buf[SCORPION_CMD_FRAME_SIZE];
    uint8_t rx_idx;
    uint32_t last_valid_cmd_ms;
    uint32_t rx_ok_count;
    uint32_t rx_crc_err_count;
    bool has_received_cmd;
    bool watchdog_tripped;
} swc_ctrl_t;

bool swc_init(swc_ctrl_t *ctrl, const mcal_bus_t *bus);
bool swc_center_all_servos(swc_ctrl_t *ctrl);
void swc_feed_uart_byte(swc_ctrl_t *ctrl, uint8_t byte);
void swc_cyclic_watchdog(swc_ctrl_t *ctrl);

#endif
