#ifndef SCORPION_PROTOCOL_H
#define SCORPION_PROTOCOL_H

#include <stdbool.h>
#include <stdint.h>

#define SCORPION_CMD_SOF0 0xAAu
#define SCORPION_CMD_SOF1 0x55u
#define SCORPION_TLM_SOF0 0x55u
#define SCORPION_TLM_SOF1 0xAAu

#define SCORPION_NUM_JOINTS 20u
#define SCORPION_CMD_FRAME_SIZE 47u
#define SCORPION_TLM_FRAME_SIZE 27u

typedef struct {
    uint8_t seq;
    bool magnet_on;
    bool enable_servos;
    int16_t targets_mrad[SCORPION_NUM_JOINTS];
    int16_t gripper_mrad;
} scorpion_cmd_t;

typedef struct {
    uint8_t seq;
    int16_t imu_quat_1e4[4];
    int16_t imu_gyro_mrad_s[3];
    uint16_t cliff_left_mm;
    uint16_t cliff_right_mm;
    uint16_t vbat_mv;
} scorpion_tlm_t;

uint8_t scorpion_crc8(const uint8_t *data, uint16_t len);
bool scorpion_unpack_cmd(const uint8_t frame[SCORPION_CMD_FRAME_SIZE], scorpion_cmd_t *out);
void scorpion_pack_tlm(const scorpion_tlm_t *tlm, uint8_t frame[SCORPION_TLM_FRAME_SIZE]);
uint16_t scorpion_mrad_to_pca9685_ticks(int16_t angle_mrad, int16_t min_mrad, int16_t max_mrad);

#endif
