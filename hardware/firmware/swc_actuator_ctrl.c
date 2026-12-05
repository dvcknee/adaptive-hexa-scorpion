#include "swc_actuator_ctrl.h"

static void load_default_calibration(servo_calib_t calib[SCORPION_TOTAL_SERVOS]) {
    /* 16 Leg servos (8x [hip_yaw, femur_pitch]) matching scorpion.xml ranges */
    for (uint8_t leg = 0u; leg < 8u; ++leg) {
        calib[2u * leg + 0u] = (servo_calib_t){.dir = 1, .offset_mrad = 0, .min_mrad = -550, .max_mrad = 550};
        calib[2u * leg + 1u] = (servo_calib_t){.dir = 1, .offset_mrad = 0, .min_mrad = -1100, .max_mrad = 950};
    }
    /* 4 Tail servos + 1 Gripper servo matching scorpion.xml ranges */
    calib[16] = (servo_calib_t){.dir = 1, .offset_mrad = 0, .min_mrad = -1570, .max_mrad = 1570};
    calib[17] = (servo_calib_t){.dir = 1, .offset_mrad = 0, .min_mrad = -450, .max_mrad = 1570};
    calib[18] = (servo_calib_t){.dir = 1, .offset_mrad = 0, .min_mrad = -300, .max_mrad = 1570};
    calib[19] = (servo_calib_t){.dir = 1, .offset_mrad = 0, .min_mrad = -1200, .max_mrad = 1570};
    calib[20] = (servo_calib_t){.dir = 1, .offset_mrad = 0, .min_mrad = -1570, .max_mrad = 1570};
}

static uint16_t map_calibrated_ticks(int16_t cmd_mrad, const servo_calib_t *cal) {
    int32_t adjusted = (int32_t)cmd_mrad * (int32_t)cal->dir + (int32_t)cal->offset_mrad;
    if (adjusted < -32000) adjusted = -32000;
    if (adjusted > 32000) adjusted = 32000;
    return scorpion_mrad_to_pca9685_ticks((int16_t)adjusted, cal->min_mrad, cal->max_mrad);
}

bool swc_init(swc_ctrl_t *ctrl, const mcal_bus_t *bus) {
    if (!ctrl || !bus) {
        return false;
    }
    ctrl->bus = bus;
    ctrl->rx_idx = 0u;
    ctrl->last_valid_cmd_ms = bus->get_tick_ms ? bus->get_tick_ms(bus->ctx) : 0u;
    ctrl->rx_ok_count = 0u;
    ctrl->rx_crc_err_count = 0u;
    ctrl->has_received_cmd = false;
    ctrl->watchdog_tripped = false;
    load_default_calibration(ctrl->calib);

    if (bus->gpio_write) {
        bus->gpio_write(bus->ctx, MCAL_GPIO_MAGNET, false);
        bus->gpio_write(bus->ctx, MCAL_GPIO_HEARTBEAT, false);
    }

    bool ok = true;
    ok = bsw_pca9685_init_50hz(bus, PCA9685_ADDR_LEGS) && ok;
    ok = bsw_pca9685_init_50hz(bus, PCA9685_ADDR_TAIL) && ok;
    ok = bsw_vl53l0x_mux_init(bus) && ok;
    ok = bsw_mpu6050_init(bus) && ok;
    return ok;
}

bool swc_center_all_servos(swc_ctrl_t *ctrl) {
    if (!ctrl || !ctrl->bus) {
        return false;
    }
    uint16_t leg_ticks[16];
    uint16_t tail_ticks[5];
    for (uint8_t i = 0u; i < 16u; ++i) {
        leg_ticks[i] = map_calibrated_ticks(0, &ctrl->calib[i]);
    }
    for (uint8_t i = 0u; i < 5u; ++i) {
        tail_ticks[i] = map_calibrated_ticks(0, &ctrl->calib[16u + i]);
    }
    bool ok1 = bsw_pca9685_set_ticks(ctrl->bus, PCA9685_ADDR_LEGS, 0u, leg_ticks, 16u);
    bool ok2 = bsw_pca9685_set_ticks(ctrl->bus, PCA9685_ADDR_TAIL, 0u, tail_ticks, 5u);
    return ok1 && ok2;
}

static void process_valid_command(swc_ctrl_t *ctrl, const scorpion_cmd_t *cmd) {
    const mcal_bus_t *bus = ctrl->bus;
    ctrl->last_valid_cmd_ms = bus->get_tick_ms ? bus->get_tick_ms(bus->ctx) : 0u;
    ctrl->has_received_cmd = true;
    ctrl->watchdog_tripped = false;
    ctrl->rx_ok_count += 1u;

    if (bus->gpio_write) {
        bus->gpio_write(bus->ctx, MCAL_GPIO_MAGNET, cmd->magnet_on && cmd->enable_servos);
        bus->gpio_write(bus->ctx, MCAL_GPIO_HEARTBEAT, (ctrl->rx_ok_count & 0x10u) != 0u);
    }

    if (!cmd->enable_servos) {
        (void)bsw_pca9685_all_off(bus, PCA9685_ADDR_LEGS);
        (void)bsw_pca9685_all_off(bus, PCA9685_ADDR_TAIL);
    } else {
        uint16_t leg_ticks[16];
        uint16_t tail_ticks[5];
        for (uint8_t i = 0u; i < 16u; ++i) {
            leg_ticks[i] = map_calibrated_ticks(cmd->targets_mrad[i], &ctrl->calib[i]);
        }
        for (uint8_t i = 0u; i < 4u; ++i) {
            tail_ticks[i] = map_calibrated_ticks(cmd->targets_mrad[16u + i], &ctrl->calib[16u + i]);
        }
        tail_ticks[4] = map_calibrated_ticks(cmd->gripper_mrad, &ctrl->calib[20]);
        (void)bsw_pca9685_set_ticks(bus, PCA9685_ADDR_LEGS, 0u, leg_ticks, 16u);
        (void)bsw_pca9685_set_ticks(bus, PCA9685_ADDR_TAIL, 0u, tail_ticks, 5u);
    }

    /* Sample sensors and reply with 27-byte telemetry frame */
    scorpion_tlm_t tlm = {0};
    tlm.seq = cmd->seq;
    if (!bsw_mpu6050_read(bus, tlm.imu_quat_1e4, tlm.imu_gyro_mrad_s)) {
        tlm.imu_quat_1e4[0] = 10000;
    }
    tlm.cliff_left_mm = bsw_vl53l0x_read_mm(bus, VL53L0X_ADDR_LEFT, 48u);
    tlm.cliff_right_mm = bsw_vl53l0x_read_mm(bus, VL53L0X_ADDR_RIGHT, 48u);
    tlm.vbat_mv = 7400u;

    uint8_t tlm_frame[SCORPION_TLM_FRAME_SIZE];
    scorpion_pack_tlm(&tlm, tlm_frame);
    if (bus->uart_tx) {
        bus->uart_tx(bus->ctx, tlm_frame, SCORPION_TLM_FRAME_SIZE);
    }
}

void swc_feed_uart_byte(swc_ctrl_t *ctrl, uint8_t byte) {
    if (!ctrl || !ctrl->bus) {
        return;
    }
    if (ctrl->rx_idx == 0u) {
        if (byte == SCORPION_CMD_SOF0) {
            ctrl->rx_buf[0] = byte;
            ctrl->rx_idx = 1u;
        }
        return;
    }
    if (ctrl->rx_idx == 1u) {
        if (byte == SCORPION_CMD_SOF1) {
            ctrl->rx_buf[1] = byte;
            ctrl->rx_idx = 2u;
        } else if (byte == SCORPION_CMD_SOF0) {
            ctrl->rx_buf[0] = byte;
            ctrl->rx_idx = 1u;
        } else {
            ctrl->rx_idx = 0u;
        }
        return;
    }

    ctrl->rx_buf[ctrl->rx_idx] = byte;
    ctrl->rx_idx += 1u;

    if (ctrl->rx_idx >= SCORPION_CMD_FRAME_SIZE) {
        ctrl->rx_idx = 0u;
        scorpion_cmd_t cmd;
        if (scorpion_unpack_cmd(ctrl->rx_buf, &cmd)) {
            process_valid_command(ctrl, &cmd);
        } else {
            ctrl->rx_crc_err_count += 1u;
        }
    }
}

void swc_cyclic_watchdog(swc_ctrl_t *ctrl) {
    if (!ctrl || !ctrl->bus || !ctrl->has_received_cmd || ctrl->watchdog_tripped) {
        return;
    }
    uint32_t now_ms = ctrl->bus->get_tick_ms ? ctrl->bus->get_tick_ms(ctrl->bus->ctx) : 0u;
    if ((uint32_t)(now_ms - ctrl->last_valid_cmd_ms) > SCORPION_WATCHDOG_TIMEOUT_MS) {
        ctrl->watchdog_tripped = true;
        if (ctrl->bus->gpio_write) {
            ctrl->bus->gpio_write(ctrl->bus->ctx, MCAL_GPIO_MAGNET, false);
            ctrl->bus->gpio_write(ctrl->bus->ctx, MCAL_GPIO_HEARTBEAT, false);
        }
        (void)bsw_pca9685_all_off(ctrl->bus, PCA9685_ADDR_LEGS);
        (void)bsw_pca9685_all_off(ctrl->bus, PCA9685_ADDR_TAIL);
    }
}
