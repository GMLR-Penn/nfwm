import numpy as np


MUG = "porcelain_mug_1"
PLATE = "plate_1"
OBJECTS = (MUG, PLATE)
BASE_XY = {
    MUG: np.array([-0.10, -0.15], dtype=np.float64),
    PLATE: np.array([0.15, 0.00], dtype=np.float64),
}
TABLE_X_LIMIT = 0.33
TABLE_Y_LIMIT = 0.75


def object_joint(env, object_name: str) -> str:
    joints = env.env.get_object(object_name).joints
    if not joints:
        raise RuntimeError(f"{object_name} has no movable joint")
    return joints[-1]


def joint_pose(env, object_name: str) -> np.ndarray:
    pose = np.asarray(
        env.sim.data.get_joint_qpos(object_joint(env, object_name)),
        dtype=np.float64,
    ).copy()
    if pose.shape != (7,):
        raise RuntimeError(
            f"Expected free-joint pose for {object_name}, got {pose.shape}"
        )
    return pose


def set_joint_pose(env, object_name: str, pose: np.ndarray) -> None:
    env.sim.data.set_joint_qpos(object_joint(env, object_name), pose)


def is_valid(env, requested, settled) -> tuple[bool, str]:
    if env.check_success():
        return False, "goal_already_satisfied"
    if env.env.check_contact(env.env.get_object(MUG), env.env.get_object(PLATE)):
        return False, "mug_plate_contact"
    for object_name in OBJECTS:
        position = settled[object_name][:3]
        if abs(position[0]) > TABLE_X_LIMIT or abs(position[1]) > TABLE_Y_LIMIT:
            return False, f"{object_name}_outside_table"
        if position[2] < 0.40:
            return False, f"{object_name}_fell"
        if np.linalg.norm(position[:2] - requested[object_name][:2]) > 0.025:
            return False, f"{object_name}_drifted"
    return True, "valid"


def set_delta_control(env) -> None:
    for robot in env.robots:
        robot.controller.use_delta = True


def reset_uniform_episode(
    env,
    *,
    episode_seed: int,
    perturbation_d: float,
    settle_steps: int,
    max_sampling_attempts: int = 100,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(episode_seed)
    rejection_reasons = []
    for _ in range(max_sampling_attempts):
        env.seed(episode_seed)
        raw_observation = env.reset()
        reset_pose = {name: joint_pose(env, name) for name in OBJECTS}
        base = {name: pose.copy() for name, pose in reset_pose.items()}
        for name in OBJECTS:
            base[name][:2] = BASE_XY[name]
        offsets = {
            name: rng.uniform(-perturbation_d, perturbation_d, size=2)
            for name in OBJECTS
        }
        requested = {name: pose.copy() for name, pose in base.items()}
        for name in OBJECTS:
            requested[name][:2] += offsets[name]
            set_joint_pose(env, name, requested[name])
        env.sim.forward()
        for _ in range(settle_steps):
            raw_observation, _, _, _ = env.step(
                np.asarray([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
            )
        settled = {name: joint_pose(env, name) for name in OBJECTS}
        valid, reason = is_valid(env, requested, settled)
        if valid:
            set_delta_control(env)
            return raw_observation
        rejection_reasons.append(reason)
    raise RuntimeError(
        f"Could not reproduce episode seed={episode_seed}; "
        f"rejections={rejection_reasons}"
    )
