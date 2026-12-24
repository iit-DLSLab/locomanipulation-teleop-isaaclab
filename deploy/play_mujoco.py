# Description: This script is used to simulate the full model of the robot in mujoco

import time
import numpy as np


import sys
import os 
file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(file_path+"/mujoco_utils/")
sys.path.append(file_path+"/../")
sys.path.append(file_path+"/../scripts/rsl_rl")


# Gym and Simulation related imports
import mujoco
import mujoco.viewer
import mujoco_utils
from heightmap import HeightMap


# Trash Policy imports
from locomotion_policy_wrapper import LocomotionPolicyWrapper
from ik_mink import IKMink
from mink import NoSolutionFound


import config
import threading


class PlayMujoco:
    def __init__(self):
        np.set_printoptions(precision=3, suppress=True)

        self.simulation_dt = 0.002


        # Load the model and data.
        # A draggable box (mocap body, no collisions) is added to the scene: it is the reference of the end-effector.
        # Double click on it to select it, then Ctrl + right mouse drag to move it (with Shift: horizontal plane)
        mjSpec = mujoco.MjSpec.from_file(config.robot_model_path)
        ee_target = mjSpec.worldbody.add_body(name="ee_target", mocap=True)
        ee_target.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.03], rgba=[0.9, 0.2, 0.2, 0.5],
                           contype=0, conaffinity=0, group=2)
        self.mjModel = mjSpec.compile()
        self.mjData = mujoco.MjData(self.mjModel)
        keyframe_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.mjData.qpos = self.mjModel.key_qpos[keyframe_id]
        self.viewer = mujoco.viewer.launch_passive(
                        self.mjModel,
                        self.mjData,
                        show_left_ui=False,
                        show_right_ui=False,
                        #key_callback=lambda x: self._key_callback(x),
                    )
        
        joint_names = [
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
        ]
        self.arm_dof_ids = np.array([self.mjModel.joint(name).id for name in joint_names])
        
        mujoco.mjv_defaultFreeCamera(self.mjModel, self.viewer.cam)
        self.last_render_time = time.time()
        self.RENDER_FREQ = 30.0  # Hz 


        # Initialization of variables used in the main control loop --------------------------------
        self.locomotion_policy = LocomotionPolicyWrapper(mjModel=self.mjModel)
        self.ik_mink_solver = IKMink()

        if(self.locomotion_policy.use_vision):
            resolution_heightmap = config.height_scanner["pattern_cfg"]["resolution"]
            num_rows_heightmap = round(config.height_scanner["pattern_cfg"]["size"][0]/resolution_heightmap) + 1
            num_cols_heightmap = round(config.height_scanner["pattern_cfg"]["size"][1]/resolution_heightmap) + 1
            self.heightmap = HeightMap(num_rows=num_rows_heightmap, num_cols=num_cols_heightmap, dist_x=resolution_heightmap, dist_y=resolution_heightmap, mj_model=self.mjModel, mj_data=self.mjData)

        self.arm_joints_position = np.zeros(6)  # 6 arm joints 
        self.arm_joints_velocity = np.zeros(6)  # 6 arm joints
        self.legs_joints_position = np.zeros(12)  # 12 leg joints
        self.legs_joints_velocity = np.zeros(12)  # 12 leg joints
        
        # Copies: a view of qpos would make the reference always equal to the measured position
        self.desired_joint_pos_leg = self.mjData.qpos[7:19].copy()
        self.desired_joint_pos_arm = self.mjData.qpos[19:25].copy()
        self.desired_joint_pos_gripper = 0.0
        self.desired_pose_command = np.zeros(2)
        self.Kp_legs = 0
        self.Kd_legs = 0
        self.Kp_arm = config.Kp_arm
        self.Kd_arm = config.Kd_arm
        self.Kp_gripper = config.Kp_gripper
        self.Kd_gripper = config.Kd_gripper


        # --------------------------------------------------------------
        self.ref_base_lin_vel_H = np.array([0.0, 0.0, 0.0])  # Desired base linear velocity in the horizontal plane (x, y, z)
        self.ref_base_ang_yaw_dot = 0.0  # Desired base angular velocity around the vertical axis

        # End-effector reference in the base frame, as in run_controller_ros2.py. Here the box replaces the joystick:
        # the reference goes towards the box at the max speed of the joystick, starting from the current position
        self.arm_joy_max_lin_speed = 0.15  # m/s
        self.ee_target_body_id = self.mjModel.body("ee_target").id
        self.ee_target_mocap_id = self.mjModel.body("ee_target").mocapid[0]
        ik_model, ik_data = self.ik_mink_solver.model, self.ik_mink_solver.data
        ik_data.qpos[2:8] = self.desired_joint_pos_arm
        mujoco.mj_forward(ik_model, ik_data)
        self.ref_ee_lin_pos = ik_data.site("attachment_site").xpos.copy()
        self.last_ref_ee_lin_pos = self.ref_ee_lin_pos
        self.ee_box_pos = self.ref_ee_lin_pos.copy()  # position of the box, in the same frame of the reference

        # Interactive Command Line
        from console import Console
        self.console = Console(controller_node=self)
        thread_console = threading.Thread(target=self.console.interactive_command_line)
        thread_console.daemon = True
        thread_console.start()

        self.console.isDown = False  # Only in this play_mujoco script
        self.console.isRLActivated = True  # Only in this play_mujoco script
        self.console.isArmActivated = True  # Only in this play_mujoco script


    def update_ee_reference(self):
        """Read the box if the user is dragging it, otherwise keep it attached to the robot, and move the reference."""
        # Transform between the world and the frame of the IK, where the base has only the commanded pitch and height
        pitch, height = self.desired_pose_command
        R_ik = np.array([[np.cos(pitch), 0.0, np.sin(pitch)], [0.0, 1.0, 0.0], [-np.sin(pitch), 0.0, np.cos(pitch)]])
        X_B = mujoco_utils.base_configuration(self.mjData)
        R = X_B[0:3, 0:3] @ R_ik.T  # from the IK frame to the world
        origin = X_B[0:3, 3] - X_B[0:3, 0:3] @ np.array([0.0, 0.0, height])

        # The console (setEEPose, armDance) changed the reference: move the box there, the reference will follow it
        if self.ref_ee_lin_pos is not self.last_ref_ee_lin_pos:
            self.ee_box_pos = self.ref_ee_lin_pos.copy()
            self.ref_ee_lin_pos = self.last_ref_ee_lin_pos

        perturb = self.viewer.perturb
        if perturb.active and perturb.select == self.ee_target_body_id:
            self.ee_box_pos = R.T @ (self.mjData.mocap_pos[self.ee_target_mocap_id] - origin)
        else:
            self.mjData.mocap_pos[self.ee_target_mocap_id] = origin + R @ self.ee_box_pos

        delta = self.ee_box_pos - self.ref_ee_lin_pos
        max_delta = self.arm_joy_max_lin_speed * self.simulation_dt
        self.ref_ee_lin_pos = self.ref_ee_lin_pos + delta * min(1.0, max_delta / max(np.linalg.norm(delta), 1e-9))
        self.last_ref_ee_lin_pos = self.ref_ee_lin_pos


    def run(self):
        step_num = 1
        # Run the simulation
        while self.viewer.is_running():
            step_start = time.time()
            
            # Get the current state of the robot -----------------------------------------------------
            qpos, qvel = self.mjData.qpos, self.mjData.qvel
            base_lin_vel = mujoco_utils.base_lin_vel(self.mjData, frame='base')
            base_ang_vel = mujoco_utils.base_ang_vel(self.mjData, frame='base')
            base_ori_euler_xyz = mujoco_utils.base_ori_euler_xyz(self.mjData)
            heading_orientation_SO3 = mujoco_utils.heading_orientation_SO3(self.mjData)
            base_quat_wxyz = qpos[3:7]
            base_pos = mujoco_utils.base_pos(self.mjData)

            joints_pos_leg = qpos[7:19]
            joints_pos_arm = qpos[19:25]
            joints_pos_gripper = qpos[25]

            joints_vel_leg = qvel[6:18]
            joints_vel_arm = qvel[18:24]
            joints_vel_gripper = qvel[24]

            if(config.use_imu):
                imu_linear_acceleration = self.mjData.sensordata[0:3]
                imu_angular_velocity = self.mjData.sensordata[3:6]
                imu_orientation = self.mjData.sensordata[9:13]
                #imu_orientation = base_quat_wxyz
            else:
                imu_linear_acceleration = np.zeros(3)
                imu_angular_velocity = np.zeros(3)
                imu_orientation = np.zeros(4)
        
            ref_base_lin_vel, ref_base_ang_vel = mujoco_utils.target_base_vel(self.mjData, self.ref_base_lin_vel_H, self.ref_base_ang_yaw_dot, frame='world')


            if(self.locomotion_policy.use_vision):
                offset_world_frame = config.height_scanner["offset"]["pos"] @ heading_orientation_SO3.T
                self.heightmap.update_height_map(self.mjData.qpos[0:3] + offset_world_frame, yaw=base_ori_euler_xyz[2])


            # IK controller, at the same frequency of the policy as in run_controller_ros2.py -------------
            self.update_ee_reference()
            if step_num % round(1 / (self.locomotion_policy.RL_FREQ * self.simulation_dt)) == 0:
                if self.console.isArmActivated:
                    try:
                        self.desired_pose_command, \
                            self.desired_joint_pos_arm, \
                            ik_succeded = self.ik_mink_solver.compute(self.ref_ee_lin_pos, np.array([1.0, 0.0, 0.0, 0.0]),
                                                                    joints_pos_arm, self.desired_pose_command,
                                                                    optimize_height=False, optimize_pitch=False)
                    except NoSolutionFound:
                        # e.g. base pose command outside the limits of the IK: keep the last arm reference
                        pass
                else:
                    self.desired_joint_pos_arm = joints_pos_arm.copy()

            # RL controller --------------------------------------------------------------
            if self.console.isRLActivated and step_num % round(1 / (self.locomotion_policy.RL_FREQ * self.simulation_dt)) == 0:
                self.desired_joint_pos_leg = self.locomotion_policy.compute_control(
                            base_pos=base_pos, 
                            base_ori_euler_xyz=base_ori_euler_xyz, 
                            base_quat_wxyz=base_quat_wxyz,
                            base_lin_vel=base_lin_vel, 
                            base_ang_vel=base_ang_vel,
                            heading_orientation_SO3=heading_orientation_SO3,
                            joints_pos_leg=joints_pos_leg, 
                            joints_vel_leg=joints_vel_leg,
                            joints_pos_arm=joints_pos_arm,
                            ref_base_lin_vel=ref_base_lin_vel, 
                            ref_base_ang_vel=ref_base_ang_vel,
                            ref_pose_command=self.desired_pose_command,
                            imu_linear_acceleration=imu_linear_acceleration,
                            imu_angular_velocity=imu_angular_velocity,
                            imu_orientation=imu_orientation,
                            heightmap_data=self.heightmap.data if self.locomotion_policy.use_vision else None)

            # The policy runs at RL_FREQ, the PD loop below at every simulation step: keep the walking gains on all the
            # steps, as in training and in run_controller_ros2.py
            if self.console.isRLActivated:
                self.Kp_legs = self.locomotion_policy.Kp_walking
                self.Kd_legs = self.locomotion_policy.Kd_walking

            else:
                # Go up-and-down
                self.Kp_legs = self.locomotion_policy.Kp_stand_up_and_down
                self.Kd_legs = self.locomotion_policy.Kd_stand_up_and_down

            # Torque saturation for the legs
            max_torque = self.mjModel.actuator_ctrlrange[0:12, 1]
            max_torque = max_torque*0.95  # A margin for safety
            lower = (-max_torque + self.Kd_legs * joints_vel_leg) / self.Kp_legs
            upper = ( max_torque + self.Kd_legs * joints_vel_leg) / self.Kp_legs

            self.desired_joint_pos_leg = np.clip(
                self.desired_joint_pos_leg,
                joints_pos_leg + lower,
                joints_pos_leg + upper
            )
            
            # PD controller --------------------------------------------------------------
            error_joints_pos_leg = self.desired_joint_pos_leg - joints_pos_leg
            tau_leg = self.Kp_legs*error_joints_pos_leg - self.Kd_legs*joints_vel_leg

            error_joints_pos_arm = self.desired_joint_pos_arm - joints_pos_arm
            tau_arm = self.Kp_arm*error_joints_pos_arm - self.Kd_arm*joints_vel_arm

            # Compute the inverse dynamics
            #M = np.zeros((self.mjModel.nv, self.mjModel.nv))
            #mujoco.mj_fullM(self.mjModel, M, self.mjData.qM)
            #M = M[18:24, 18:24]
            #tau_arm += M @ (self.Kp_arm * (error_joints_pos_arm) - self.Kd_arm * joints_vel_arm)
            #tau_arm += self.mjData.qfrc_bias[18:24]

            error_gripper_pos = self.desired_joint_pos_gripper - joints_pos_gripper
            tau_gripper = config.Kp_gripper*error_gripper_pos - config.Kd_gripper*joints_vel_gripper

            
            # Set control and mujoco step ----------------------------------------------------------------------
            self.mjData.ctrl[0:12] = tau_leg
            self.mjData.ctrl[12:18] = tau_arm 
            self.mjData.ctrl[18] = tau_gripper
            mujoco.mj_step(self.mjModel, self.mjData)
            step_num = step_num + 1


            # Sleep to match real-time ---------------------------------------------------------
            loop_elapsed_time = time.time() - step_start
            if(loop_elapsed_time < self.simulation_dt):
                time.sleep(self.simulation_dt - (loop_elapsed_time))


            # Render only at a certain frequency -----------------------------------------------------------------
            if time.time() - self.last_render_time > 1.0 / self.RENDER_FREQ:
                # Update the camera position
                self.viewer.cam.lookat[:] = base_pos
                self.viewer.sync()
                self.last_render_time = time.time()


if __name__ == "__main__":
    play_mujoco = PlayMujoco()
    play_mujoco.run()