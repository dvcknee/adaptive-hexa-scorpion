#include <assert.h>
#include <stdio.h>

#include "scorpion_protocol.h"

int main(void) {
    /* Verify command unpack + CRC check */
    uint8_t cmd_frame[SCORPION_CMD_FRAME_SIZE] = {0};
    cmd_frame[0] = SCORPION_CMD_SOF0;
    cmd_frame[1] = SCORPION_CMD_SOF1;
    cmd_frame[2] = 7u;
    cmd_frame[3] = 0x03u; /* magnet_on + enable_servos */
    /* Joint 0 = +250 mrad (0x00FA LE), Joint 1 = -450 mrad (0xFE3E LE) */
    cmd_frame[4] = 0xFAu;
    cmd_frame[5] = 0x00u;
    cmd_frame[6] = 0x3Eu;
    cmd_frame[7] = 0xFEu;
    cmd_frame[46] = scorpion_crc8(&cmd_frame[2], SCORPION_CMD_FRAME_SIZE - 3u);

    scorpion_cmd_t cmd;
    assert(scorpion_unpack_cmd(cmd_frame, &cmd) == true);
    assert(cmd.seq == 7u);
    assert(cmd.magnet_on == true);
    assert(cmd.enable_servos == true);
    assert(cmd.targets_mrad[0] == 250);
    assert(cmd.targets_mrad[1] == -450);

    /* Corrupt CRC must fail */
    cmd_frame[46] ^= 0xFFu;
    assert(scorpion_unpack_cmd(cmd_frame, &cmd) == false);

    /* Verify telemetry pack + CRC */
    scorpion_tlm_t tlm = {
        .seq = 7u,
        .imu_quat_1e4 = {10000, 0, 0, 0},
        .imu_gyro_mrad_s = {10, -20, 30},
        .cliff_left_mm = 48u,
        .cliff_right_mm = 51u,
        .vbat_mv = 7450u,
    };
    uint8_t tlm_frame[SCORPION_TLM_FRAME_SIZE] = {0};
    scorpion_pack_tlm(&tlm, tlm_frame);
    assert(tlm_frame[0] == SCORPION_TLM_SOF0);
    assert(tlm_frame[1] == SCORPION_TLM_SOF1);
    assert(tlm_frame[26] == scorpion_crc8(&tlm_frame[2], SCORPION_TLM_FRAME_SIZE - 3u));

    /* Verify servo tick mapping */
    assert(scorpion_mrad_to_pca9685_ticks(0, -550, 550) == 307u);
    assert(scorpion_mrad_to_pca9685_ticks(1570, -1570, 1570) == 512u);
    assert(scorpion_mrad_to_pca9685_ticks(-1570, -1570, 1570) == 102u);

    printf("C firmware protocol unit tests PASSED.\n");
    return 0;
}
