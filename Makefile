UV ?= uv

.PHONY: test lint fw-test cad infer torque eval record ros2-build ros2-split ros2-hw

test:
	$(UV) run pytest -v

lint:
	$(UV) run ruff check .

fw-test:
	wsl -d Ubuntu-22.04 -- bash -lc "gcc -std=c99 -Wall -Wextra -Werror -o /tmp/test_fw /mnt/d/Scorpion/hardware/firmware/scorpion_protocol.c /mnt/d/Scorpion/hardware/firmware/bsw_drivers.c /mnt/d/Scorpion/hardware/firmware/swc_actuator_ctrl.c /mnt/d/Scorpion/hardware/firmware/stm32_app_entry.c /mnt/d/Scorpion/hardware/firmware/test_firmware.c && /tmp/test_fw"

cad:
	$(UV) run python hardware/cad/generate_stl.py

infer:
	$(UV) run python -m scorpion_sim.mujoco_infer

torque:
	$(UV) run python -m scorpion_sim.torque_audit

eval:
	$(UV) run python -m scorpion_sim.eval_benchmark

record:
	$(UV) run --with pillow python -m scorpion_sim.record_demo --all

ros2-build:
	wsl -d Ubuntu-22.04 -- bash -lc "source /opt/ros/humble/setup.bash && mkdir -p ~/scorpion_ws/src && ln -sfn /mnt/d/Scorpion/scorpion_runtime/scorpion_ros2 ~/scorpion_ws/src/scorpion_ros2 && cd ~/scorpion_ws && colcon build --symlink-install"

ros2-split:
	wsl -d Ubuntu-22.04 -- bash -lc "source /opt/ros/humble/setup.bash && source ~/scorpion_ws/install/setup.bash && cd /mnt/d/Scorpion && ros2 launch scorpion_ros2 scorpion_split.launch.py"

ros2-hw:
	wsl -d Ubuntu-22.04 -- bash -lc "source /opt/ros/humble/setup.bash && source ~/scorpion_ws/install/setup.bash && cd /mnt/d/Scorpion && ros2 launch scorpion_ros2 scorpion_hw.launch.py"
