#include "scorpion_protocol.h"

static int16_t read_i16_le(const uint8_t *p) {
    uint16_t v = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return (int16_t)v;
}

static void write_i16_le(uint8_t *p, int16_t val) {
    uint16_t v = (uint16_t)val;
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void write_u16_le(uint8_t *p, uint16_t val) {
    p[0] = (uint8_t)(val & 0xFFu);
    p[1] = (uint8_t)((val >> 8) & 0xFFu);
}

uint8_t scorpion_crc8(const uint8_t *data, uint16_t len) {
    uint8_t crc = 0x00u;
    for (uint16_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (uint8_t b = 0; b < 8u; ++b) {
            if (crc & 0x80u) {
                crc = (uint8_t)((crc << 1) ^ 0x07u);
            } else {
                crc = (uint8_t)(crc << 1);
            }
        }
    }
    return crc;
}

bool scorpion_unpack_cmd(const uint8_t frame[SCORPION_CMD_FRAME_SIZE], scorpion_cmd_t *out) {
    if (!frame || !out) {
        return false;
    }
    if (frame[0] != SCORPION_CMD_SOF0 || frame[1] != SCORPION_CMD_SOF1) {
        return false;
    }
    uint8_t expected_crc = scorpion_crc8(&frame[2], SCORPION_CMD_FRAME_SIZE - 3u);
    if (frame[SCORPION_CMD_FRAME_SIZE - 1u] != expected_crc) {
        return false;
    }

    out->seq = frame[2];
    out->magnet_on = (frame[3] & 0x01u) != 0u;
    out->enable_servos = (frame[3] & 0x02u) != 0u;
    for (uint16_t i = 0; i < SCORPION_NUM_JOINTS; ++i) {
        out->targets_mrad[i] = read_i16_le(&frame[4u + 2u * i]);
    }
    out->gripper_mrad = read_i16_le(&frame[44]);
    return true;
}

void scorpion_pack_tlm(const scorpion_tlm_t *tlm, uint8_t frame[SCORPION_TLM_FRAME_SIZE]) {
    if (!tlm || !frame) {
        return;
    }
    frame[0] = SCORPION_TLM_SOF0;
    frame[1] = SCORPION_TLM_SOF1;
    frame[2] = tlm->seq;
    for (uint8_t i = 0; i < 4u; ++i) {
        write_i16_le(&frame[3u + 2u * i], tlm->imu_quat_1e4[i]);
    }
    for (uint8_t i = 0; i < 3u; ++i) {
        write_i16_le(&frame[11u + 2u * i], tlm->imu_gyro_mrad_s[i]);
    }
    write_u16_le(&frame[17], tlm->cliff_left_mm);
    write_u16_le(&frame[19], tlm->cliff_right_mm);
    write_u16_le(&frame[21], tlm->vbat_mv);
    frame[23] = 0u;
    frame[24] = 0u;
    frame[25] = 0u;
    frame[26] = scorpion_crc8(&frame[2], SCORPION_TLM_FRAME_SIZE - 3u);
}

uint16_t scorpion_mrad_to_pca9685_ticks(int16_t angle_mrad, int16_t min_mrad, int16_t max_mrad) {
    int32_t clamped = angle_mrad;
    if (clamped < min_mrad) {
        clamped = min_mrad;
    } else if (clamped > max_mrad) {
        clamped = max_mrad;
    }
    /* Map [-1570..+1570] mrad (-90..+90 deg) to [102..512] ticks at 50 Hz (500..2500 us) */
    int32_t ticks = 307 + (clamped * 205) / 1570;
    if (ticks < 102) {
        ticks = 102;
    } else if (ticks > 512) {
        ticks = 512;
    }
    return (uint16_t)ticks;
}
