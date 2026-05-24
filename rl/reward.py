"""Reward shaping for GTA AutoPilot RL."""

import math

import numpy as np

TARGET_SPEED            = 6.7   # 15 mph in m/s — progress reward capped here
MIN_SPEED               = 2.0   # ~4.5 mph — soft floor to prevent standing still
PROXIMITY_LAT_THRESHOLD = 1.5   # m — entity must be within this lateral band to trigger penalty
VEHICLE_HALF_LENGTH     = 4.0   # m — center-to-center offset to convert to bumper-to-bumper distance


def compute_reward(
    speed: float,
    road_offset: float,
    lane_heading: float,
    collision_severity: float,
    veh0_lon: float = 0.0,
    veh0_lat: float = 0.0,
    obj0_lon: float = 0.0,
    obj0_lat: float = 0.0,
    off_road: bool = False,
    steer_jerk: float = 0.0,
    throttle: float = 0.0,
    brake: float = 0.0,
    target_speed: float = TARGET_SPEED,
    min_speed: float = MIN_SPEED,
    progress_weight: float = 1.0,
    offset_weight: float = 0.0,
    heading_weight: float = 2.5,
    collision_weight: float = 5.0,
    proximity_weight: float = 7.5,
    proximity_lat_threshold: float = PROXIMITY_LAT_THRESHOLD,
    jerk_weight: float = 0.1,
    simultaneous_pedal_weight: float = 0.5,
    min_speed_weight: float = 0.5,
    off_road_penalty: float = 5.0,
) -> tuple[float, bool]:
    """
    Reward signal for the GTA AutoPilot RL agent.

    Progress is capped at target_speed — no incentive to exceed it.
    A soft minimum speed floor penalises standing still.
    Proximity penalty fires for the closest entity (vehicle or object) that
    is ahead and within the vehicle's lateral path width.
    Lane-keeping penalties are relaxed when something is blocking the path.

    Returns:
        (reward, terminate): reward scalar and whether the episode should end.
    """
    # Find the closest entity ahead in our lateral path (vehicle or object)
    closest_lon = None
    for lon, lat in [(veh0_lon, veh0_lat), (obj0_lon, obj0_lat)]:
        if lon > 0 and abs(lat) < proximity_lat_threshold:
            if closest_lon is None or lon < closest_lon:
                closest_lon = lon

    entity_ahead = closest_lon is not None

    # Adaptive speed cap: scale target speed down as entity closes in.
    # Full target speed rewarded at BRAKING_HORIZON+ bumper distance; drops to 0 at contact.
    if entity_ahead:
        effective_lon = max(closest_lon - VEHICLE_HALF_LENGTH, 0.5)
        BRAKING_HORIZON = 15.0  # m bumper-to-bumper at which full speed is still rewarded
        adaptive_target = target_speed * min(effective_lon / BRAKING_HORIZON, 1.0)
    else:
        effective_lon = None
        adaptive_target = target_speed

    capped_progress = min(speed, adaptive_target) * math.cos(lane_heading)
    r = progress_weight * capped_progress

    # Soft minimum speed floor
    if speed < min_speed:
        r -= min_speed_weight * (min_speed - speed)

    # Relax lane-keeping when an obstacle requires maneuvering
    active_offset_weight = 0.0
    active_heading_weight = heading_weight * (0.2 if entity_ahead else 1.0)

    r -= active_offset_weight  * np.tanh(abs(road_offset) / 2.0)
    r -= active_heading_weight * abs(lane_heading)

    if entity_ahead:
        r -= proximity_weight / effective_lon

    if collision_severity > 0.3:
        r -= collision_weight * collision_severity

    if off_road:
        r -= off_road_penalty

    r -= jerk_weight * abs(steer_jerk)
    r -= simultaneous_pedal_weight * min(throttle, brake)

    terminate = collision_severity > 0.7
    return float(r), terminate
