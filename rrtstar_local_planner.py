"""Dubins-style local RRT* planner for CARLA agents.

This is the CARLA analogue of the OMPL Dubins/RRT* fallback used in the
reference Dynamic MPNet repository. It keeps CARLA's global route planner and
low-level PID controller, and only replaces the local trajectory generator.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
import time

import carla

from agents.navigation.controller import VehiclePIDController
from agents.navigation.local_planner import RoadOption
from agents.tools.misc import draw_waypoints, get_speed


def _wrap_angle(angle):
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass
class _RRTNode:
    x: float
    y: float
    yaw: float
    parent: int | None
    cost: float


class PathWaypoint(object):
    """Lightweight waypoint-like object compatible with CARLA's PID tracker."""

    def __init__(self, location, yaw_deg, map_inst):
        self.transform = carla.Transform(location, carla.Rotation(yaw=yaw_deg))
        nearest = map_inst.get_waypoint(
            location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if nearest is not None:
            self.road_id = nearest.road_id
            self.section_id = nearest.section_id
            self.lane_id = nearest.lane_id
            self.is_junction = nearest.is_junction
            self.lane_width = nearest.lane_width
        else:
            self.road_id = 0
            self.section_id = 0
            self.lane_id = 0
            self.is_junction = False
            self.lane_width = 3.5


class RRTStarLocalPlanner(object):
    """Rolling-horizon Dubins-style RRT* local planner."""

    def __init__(self, vehicle, opt_dict=None, map_inst=None):
        self._vehicle = vehicle
        self._world = vehicle.get_world()
        self._map = map_inst if isinstance(map_inst, carla.Map) else self._world.get_map()
        self._vehicle_controller = None
        self.target_waypoint = None
        self.target_road_option = RoadOption.LANEFOLLOW

        self._global_plan = deque()
        self._waypoints_queue = deque(maxlen=1000)
        self._path_refresh_interval = 12
        self._ticks_since_plan = self._path_refresh_interval
        self._stop_waypoint_creation = True

        self._dt = 1.0 / 20.0
        self._target_speed = 20.0
        self._args_lateral_dict = {'K_P': 1.95, 'K_I': 0.05, 'K_D': 0.2, 'dt': self._dt}
        self._args_longitudinal_dict = {'K_P': 1.0, 'K_I': 0.05, 'K_D': 0, 'dt': self._dt}
        self._max_throt = 0.75
        self._max_brake = 0.3
        self._max_steer = 0.8
        self._offset = 0.0
        self._base_min_distance = 2.0
        self._distance_ratio = 0.5
        self._follow_speed_limits = False

        # Planning parameters.
        self._planning_horizon = 10.0
        self._sample_margin = 5.0
        self._goal_sample_rate = 0.45
        self._max_iterations = 60
        self._step_size = 2.2
        self._rewire_radius = 4.5
        self._goal_tolerance_xy = 2.5
        self._goal_tolerance_yaw = math.radians(35.0)
        self._state_resolution = 0.25
        self._max_curvature = 1.0 / 7.5
        self._collision_radius = 1.8
        self._obstacle_search_radius = 35.0
        self._max_plan_time_ms = 120.0
        self._min_path_points_for_replacement = 6
        self._min_remaining_points_before_replan = 16
        self._max_goal_candidates = 5
        self._obstacle_speed_cap = 6.0
        self._yellow_line_cross_allowance = 0.95
        self._max_out_of_lane_points = 18
        self._max_out_of_lane_ratio = 0.5
        self._maneuver_commit_fraction = 0.7
        self._maneuver_engage_distance = 7.5
        self._final_goal = None
        self._active_maneuver = None
        self._last_plan_debug = {
            "source": "none",
            "path_points": 0,
            "obstacles": 0,
            "goal_distance": None,
            "rrt_goal_reached": False,
            "rrt_nodes": 0,
            "plan_time_ms": 0.0,
            "outside_lane_points": 0,
            "left_outside_points": 0,
            "outside_lane_ratio": 0.0,
            "maneuver_stage": "none",
            "target_lateral": 0.0,
            "terminal_lateral": 0.0,
            "targetward_lateral": 0.0,
        }

        opt_dict = opt_dict or {}
        if 'dt' in opt_dict:
            self._dt = opt_dict['dt']
        if 'target_speed' in opt_dict:
            self._target_speed = opt_dict['target_speed']
        if 'lateral_control_dict' in opt_dict:
            self._args_lateral_dict = opt_dict['lateral_control_dict']
        if 'longitudinal_control_dict' in opt_dict:
            self._args_longitudinal_dict = opt_dict['longitudinal_control_dict']
        if 'max_throttle' in opt_dict:
            self._max_throt = opt_dict['max_throttle']
        if 'max_brake' in opt_dict:
            self._max_brake = opt_dict['max_brake']
        if 'max_steering' in opt_dict:
            self._max_steer = opt_dict['max_steering']
        if 'offset' in opt_dict:
            self._offset = opt_dict['offset']
        if 'base_min_distance' in opt_dict:
            self._base_min_distance = opt_dict['base_min_distance']
        if 'distance_ratio' in opt_dict:
            self._distance_ratio = opt_dict['distance_ratio']
        if 'follow_speed_limits' in opt_dict:
            self._follow_speed_limits = opt_dict['follow_speed_limits']

        self._init_controller()

    def _init_controller(self):
        self._vehicle_controller = VehiclePIDController(
            self._vehicle,
            args_lateral=self._args_lateral_dict,
            args_longitudinal=self._args_longitudinal_dict,
            offset=self._offset,
            max_throttle=self._max_throt,
            max_brake=self._max_brake,
            max_steering=self._max_steer,
        )
        current_location = self._vehicle.get_location()
        current_yaw = self._vehicle.get_transform().rotation.yaw
        current_waypoint = PathWaypoint(current_location, current_yaw, self._map)
        self.target_waypoint = current_waypoint
        self._waypoints_queue.append((current_waypoint, RoadOption.LANEFOLLOW))

    def reset_vehicle(self):
        self._vehicle = None

    def set_speed(self, speed):
        if self._follow_speed_limits:
            print("WARNING: The max speed is currently set to follow the speed limits.")
        self._target_speed = speed

    def follow_speed_limits(self, value=True):
        self._follow_speed_limits = value

    def set_offset(self, offset):
        self._offset = offset
        self._vehicle_controller.set_offset(offset)

    def set_global_plan(self, current_plan, stop_waypoint_creation=True, clean_queue=True):
        if clean_queue:
            self._global_plan.clear()
            self._waypoints_queue.clear()
        for waypoint, road_option in current_plan:
            self._global_plan.append((waypoint, road_option))
        if current_plan:
            self._final_goal = current_plan[-1][0]
        self._stop_waypoint_creation = stop_waypoint_creation
        self._ticks_since_plan = self._path_refresh_interval

    def _prune_global_plan(self):
        vehicle_location = self._vehicle.get_location()
        while self._global_plan and vehicle_location.distance(self._global_plan[0][0].transform.location) < 3.0:
            self._global_plan.popleft()

    def _purge_passed_path_points(self):
        vehicle_location = self._vehicle.get_location()
        vehicle_speed = get_speed(self._vehicle) / 3.6
        min_distance = self._base_min_distance + self._distance_ratio * vehicle_speed
        removed = 0
        for waypoint, _ in self._waypoints_queue:
            threshold = 1.0 if len(self._waypoints_queue) - removed == 1 else min_distance
            if vehicle_location.distance(waypoint.transform.location) < threshold:
                removed += 1
            else:
                break
        for _ in range(removed):
            self._waypoints_queue.popleft()

    def _compute_local_goal(self):
        if not self._global_plan:
            return None, RoadOption.LANEFOLLOW
        vehicle_location = self._vehicle.get_location()
        chosen = self._global_plan[-1]
        for waypoint, road_option in self._global_plan:
            if vehicle_location.distance(waypoint.transform.location) >= self._planning_horizon:
                chosen = (waypoint, road_option)
                break
        return chosen

    @staticmethod
    def _lane_frame_basis(waypoint):
        yaw = math.radians(waypoint.transform.rotation.yaw)
        forward = (math.cos(yaw), math.sin(yaw))
        left = (-math.sin(yaw), math.cos(yaw))
        return yaw, forward, left

    def _project_to_lane_frame(self, waypoint, x, y):
        _, forward, left = self._lane_frame_basis(waypoint)
        origin = waypoint.transform.location
        dx = x - origin.x
        dy = y - origin.y
        longitudinal = dx * forward[0] + dy * forward[1]
        lateral = dx * left[0] + dy * left[1]
        return longitudinal, lateral

    def _lane_frame_to_world(self, waypoint, longitudinal, lateral):
        yaw, forward, left = self._lane_frame_basis(waypoint)
        origin = waypoint.transform.location
        x = origin.x + longitudinal * forward[0] + lateral * left[0]
        y = origin.y + longitudinal * forward[1] + lateral * left[1]
        return (x, y, yaw)

    def _select_blocking_obstacle(self, start_waypoint, obstacles):
        if start_waypoint is None:
            return None
        lane_half_width = max(start_waypoint.lane_width * 0.5, 1.75)
        best = None
        best_longitudinal = float("inf")
        for obstacle in obstacles:
            longitudinal, lateral = self._project_to_lane_frame(
                start_waypoint,
                obstacle["transform"].location.x,
                obstacle["transform"].location.y,
            )
            if longitudinal <= 2.0 or longitudinal > self._planning_horizon + 10.0:
                continue
            lateral_overlap = abs(lateral) - obstacle["extent_y"]
            if lateral_overlap > lane_half_width - 0.15:
                continue
            if longitudinal < best_longitudinal:
                obstacle_data = dict(obstacle)
                obstacle_data["longitudinal"] = longitudinal
                obstacle_data["lateral"] = lateral
                best = obstacle_data
                best_longitudinal = longitudinal
        return best

    def _choose_pass_side(self, obstacle_lateral):
        if obstacle_lateral > 0.25:
            return -1.0
        if obstacle_lateral < -0.25:
            return 1.0
        return 1.0

    def _update_active_maneuver(self, start_waypoint, obstacles):
        blocking = self._select_blocking_obstacle(start_waypoint, obstacles)
        if blocking is None:
            if self._active_maneuver is not None and self._active_maneuver.get("stage") != "return":
                self._active_maneuver["stage"] = "return"
            return

        if blocking["longitudinal"] > self._maneuver_engage_distance and self._active_maneuver is None:
            return

        lane_half_width = max(start_waypoint.lane_width * 0.5, 1.75)
        pass_side = self._choose_pass_side(blocking["lateral"])
        desired_abs_lateral = max(
            1.15,
            abs(blocking["lateral"]) + blocking["extent_y"] + 0.65,
        )
        if pass_side > 0.0:
            lateral_limit = lane_half_width + self._yellow_line_cross_allowance
        else:
            lateral_limit = lane_half_width - 0.25
        pass_lateral = pass_side * min(lateral_limit, desired_abs_lateral)

        if self._active_maneuver is None or self._active_maneuver.get("actor_id") != blocking["actor"].id:
            self._active_maneuver = {
                "actor_id": blocking["actor"].id,
                "stage": "offset",
                "pass_lateral": pass_lateral,
            }
        else:
            self._active_maneuver["pass_lateral"] = pass_lateral

        obstacle_longitudinal = blocking["longitudinal"]
        current_lateral = self._project_to_lane_frame(
            start_waypoint,
            self._vehicle.get_location().x,
            self._vehicle.get_location().y,
        )[1]

        if obstacle_longitudinal <= blocking["extent_x"] + 0.4:
            self._active_maneuver["stage"] = "clear"
        if obstacle_longitudinal <= -blocking["extent_x"] - 4.5:
            self._active_maneuver["stage"] = "return"
        if self._active_maneuver["stage"] == "return" and abs(current_lateral) < 0.55:
            self._active_maneuver = None

    def _maneuver_goal_states(self, start_waypoint, blocking_obstacle):
        if self._active_maneuver is None or start_waypoint is None or blocking_obstacle is None:
            return []

        stage = self._active_maneuver["stage"]
        pass_lateral = self._active_maneuver["pass_lateral"]
        obstacle_s = blocking_obstacle["longitudinal"]
        extent_x = blocking_obstacle["extent_x"]
        candidate_states = []

        def append_state(longitudinal, lateral):
            state = self._lane_frame_to_world(start_waypoint, longitudinal, lateral)
            signature = (round(state[0], 2), round(state[1], 2), round(state[2], 2))
            if signature not in seen:
                seen.add(signature)
                candidate_states.append(state)

        seen = set()
        if stage == "offset":
            append_state(min(obstacle_s + extent_x + 1.5, self._planning_horizon * 0.95), pass_lateral)
            append_state(min(obstacle_s + extent_x + 3.5, self._planning_horizon + 2.5), pass_lateral)
            append_state(min(obstacle_s + extent_x + 6.5, self._planning_horizon + 4.5), pass_lateral)
        elif stage == "clear":
            append_state(min(obstacle_s + extent_x + 4.5, self._planning_horizon + 3.0), pass_lateral)
            append_state(min(obstacle_s + extent_x + 7.5, self._planning_horizon + 6.0), pass_lateral * 0.5)
            append_state(min(obstacle_s + extent_x + 10.0, self._planning_horizon + 8.0), 0.0)
        else:
            append_state(min(6.0, self._planning_horizon), 0.0)
            append_state(min(9.0, self._planning_horizon + 1.5), 0.0)

        return candidate_states

    def _candidate_goal_states(self, start_waypoint, goal_waypoint):
        """Build candidate local goals on the current and adjacent driving lanes."""
        candidates = []

        def append_candidate(waypoint):
            if waypoint is None:
                return
            state = (
                waypoint.transform.location.x,
                waypoint.transform.location.y,
                math.radians(waypoint.transform.rotation.yaw),
            )
            signature = (
                round(state[0], 2),
                round(state[1], 2),
                round(state[2], 2),
            )
            if signature not in seen:
                seen.add(signature)
                candidates.append((waypoint, state))

        seen = set()
        append_candidate(goal_waypoint)

        obstacles = self._collect_obstacles()
        blocking_obstacle = self._select_blocking_obstacle(start_waypoint, obstacles)
        self._update_active_maneuver(start_waypoint, obstacles)

        if self._active_maneuver is not None:
            for maneuver_state in self._maneuver_goal_states(start_waypoint, blocking_obstacle):
                signature = (
                    round(maneuver_state[0], 2),
                    round(maneuver_state[1], 2),
                    round(maneuver_state[2], 2),
                )
                if signature not in seen:
                    seen.add(signature)
                    candidates.insert(0, (goal_waypoint, maneuver_state))

        # Add short-horizon forward progress goals from the ego lane and adjacent lanes.
        for base_waypoint in [start_waypoint]:
            if base_waypoint is None:
                continue
            for distance_ahead in (4.0, 7.0, 10.0, 13.0):
                next_wps = base_waypoint.next(distance_ahead)
                if next_wps:
                    append_candidate(next_wps[0])

            if self._active_maneuver is None:
                for lateral_getter in ("get_left_lane", "get_right_lane"):
                    if hasattr(base_waypoint, lateral_getter):
                        side_waypoint = getattr(base_waypoint, lateral_getter)()
                        if side_waypoint is not None and side_waypoint.lane_type == carla.LaneType.Driving:
                            append_candidate(side_waypoint)
                            for distance_ahead in (4.0, 7.0, 10.0, 13.0):
                                side_next = side_waypoint.next(distance_ahead)
                                if side_next:
                                    append_candidate(side_next[0])

        if self._active_maneuver is None:
            for lateral_getter in ("get_left_lane", "get_right_lane"):
                if hasattr(goal_waypoint, lateral_getter):
                    side_waypoint = getattr(goal_waypoint, lateral_getter)()
                    if side_waypoint is not None and side_waypoint.lane_type == carla.LaneType.Driving:
                        append_candidate(side_waypoint)
                        side_next = side_waypoint.next(4.0)
                        if side_next:
                            append_candidate(side_next[0])

        return candidates[:self._max_goal_candidates]

    def _collect_obstacles(self):
        ego_location = self._vehicle.get_location()
        obstacles = []
        for actor in self._world.get_actors():
            if actor.id == self._vehicle.id:
                continue
            if not (actor.type_id.startswith("vehicle.") or actor.type_id.startswith("static.prop.")):
                continue
            transform = actor.get_transform()
            if transform.location.distance(ego_location) > self._obstacle_search_radius:
                continue
            bbox = actor.bounding_box
            obstacles.append({
                "actor": actor,
                "transform": transform,
                "extent_x": bbox.extent.x,
                "extent_y": bbox.extent.y,
            })
        return obstacles

    def _is_drivable(self, x, y):
        location = carla.Location(x=x, y=y, z=self._vehicle.get_location().z)
        waypoint = self._map.get_waypoint(
            location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if waypoint is None:
            return False
        # Accept states that lie anywhere inside a nearby driving lane, not just
        # almost exactly on the lane centerline.
        distance_to_center = waypoint.transform.location.distance(location)
        lane_half_width = max(waypoint.lane_width * 0.5, 1.75)
        return distance_to_center <= lane_half_width + 0.4

    def _collides_with_obstacle(self, x, y, obstacles):
        for obstacle in obstacles:
            transform = obstacle["transform"]
            yaw = math.radians(transform.rotation.yaw)
            dx = x - transform.location.x
            dy = y - transform.location.y
            local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
            local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
            longitudinal_margin = self._collision_radius + 0.6
            lateral_margin = self._collision_radius + 0.35
            if abs(local_x) <= obstacle["extent_x"] + longitudinal_margin and \
                    abs(local_y) <= obstacle["extent_y"] + lateral_margin:
                return True
        return False

    def _is_state_valid_xy(self, x, y, obstacles):
        return self._is_drivable(x, y) and not self._collides_with_obstacle(x, y, obstacles)

    def _simulate_motion(self, node, target_x, target_y, total_length=None):
        x = node.x
        y = node.y
        yaw = node.yaw
        dx = target_x - x
        dy = target_y - y
        distance = math.hypot(dx, dy)
        if distance < 1e-3:
            return []
        travel = min(distance, total_length if total_length is not None else self._step_size)
        heading = math.atan2(dy, dx)
        heading_error = _wrap_angle(heading - yaw)
        curvature = max(-self._max_curvature, min(self._max_curvature, 2.0 * math.sin(heading_error) / max(travel, 1e-3)))

        states = []
        covered = 0.0
        while covered < travel:
            step = min(self._state_resolution, travel - covered)
            x += math.cos(yaw) * step
            y += math.sin(yaw) * step
            yaw = _wrap_angle(yaw + curvature * step)
            covered += step
            states.append((x, y, yaw))
        return states

    def _edge_is_valid(self, from_node, to_x, to_y, obstacles, total_length=None):
        states = self._simulate_motion(from_node, to_x, to_y, total_length=total_length)
        if not states:
            return None
        for x, y, yaw in states:
            if not self._is_state_valid_xy(x, y, obstacles):
                return None
        x, y, yaw = states[-1]
        return _RRTNode(x=x, y=y, yaw=yaw, parent=None, cost=0.0)

    def _nearest_index(self, nodes, sample):
        best_index = 0
        best_cost = float("inf")
        for idx, node in enumerate(nodes):
            yaw_cost = abs(_wrap_angle(node.yaw - sample[2]))
            cost = math.hypot(node.x - sample[0], node.y - sample[1]) + 1.5 * yaw_cost
            if cost < best_cost:
                best_cost = cost
                best_index = idx
        return best_index

    def _near_indices(self, nodes, node):
        near = []
        radius = self._rewire_radius
        for idx, other in enumerate(nodes):
            if math.hypot(other.x - node.x, other.y - node.y) <= radius:
                near.append(idx)
        return near

    def _sample_state(self, start_state, goal_state):
        if random.random() < self._goal_sample_rate:
            return goal_state
        dx = goal_state[0] - start_state[0]
        dy = goal_state[1] - start_state[1]
        corridor_heading = math.atan2(dy, dx)
        progress = random.uniform(1.0, self._planning_horizon + self._sample_margin)
        if self._active_maneuver is not None and self._active_maneuver["stage"] in ("offset", "clear"):
            target_lateral = self._active_maneuver["pass_lateral"]
            lateral = random.gauss(target_lateral, 0.55)
            if random.random() < 0.35:
                lateral = 0.7 * target_lateral + 0.3 * lateral
        else:
            lateral = random.uniform(-4.0, 4.0)
            if random.random() < 0.55:
                lateral += random.choice([-1.75, 1.75])
        x = start_state[0] + progress * math.cos(corridor_heading) - lateral * math.sin(corridor_heading)
        y = start_state[1] + progress * math.sin(corridor_heading) + lateral * math.cos(corridor_heading)
        yaw = corridor_heading + random.uniform(-0.75, 0.75)
        return (x, y, _wrap_angle(yaw))

    def _extract_path(self, nodes, goal_index, goal_state=None):
        indices = []
        current = goal_index
        while current is not None:
            indices.append(current)
            current = nodes[current].parent
        indices.reverse()
        path = [(nodes[idx].x, nodes[idx].y, nodes[idx].yaw) for idx in indices]
        if goal_state is not None:
            path.append(goal_state)
        return path

    def _densify_path(self, path):
        if len(path) <= 1:
            return path
        dense = [path[0]]
        prev = _RRTNode(path[0][0], path[0][1], path[0][2], None, 0.0)
        for x, y, _ in path[1:]:
            states = self._simulate_motion(prev, x, y, total_length=math.hypot(x - prev.x, y - prev.y))
            for sx, sy, syaw in states:
                dense.append((sx, sy, syaw))
            prev = _RRTNode(dense[-1][0], dense[-1][1], dense[-1][2], None, 0.0)
        return dense

    def _path_lane_departure_stats(self, path, reference_waypoint):
        if reference_waypoint is None or len(path) <= 1:
            return {
                "outside_lane_points": 0,
                "left_outside_points": 0,
                "outside_lane_ratio": 0.0,
                "terminal_lateral": 0.0,
                "targetward_lateral": 0.0,
                "allowed": True,
            }

        lane_half_width = max(reference_waypoint.lane_width * 0.5, 1.75)
        outside_lane_points = 0
        left_outside_points = 0
        lateral_values = []

        for x, y, _ in path[1:]:
            _, lateral = self._project_to_lane_frame(reference_waypoint, x, y)
            lateral_values.append(lateral)
            if abs(lateral) > lane_half_width:
                outside_lane_points += 1
                if lateral > lane_half_width:
                    left_outside_points += 1

        terminal_lateral = 0.0
        if len(path) > 1:
            terminal_lateral = self._project_to_lane_frame(
                reference_waypoint,
                path[-1][0],
                path[-1][1],
            )[1]
        targetward_lateral = 0.0
        if lateral_values:
            if self._active_maneuver is not None and self._active_maneuver["pass_lateral"] < 0.0:
                targetward_lateral = min(lateral_values)
            else:
                targetward_lateral = max(lateral_values)

        outside_lane_ratio = outside_lane_points / float(max(1, len(path) - 1))
        allowed = (
            outside_lane_points <= self._max_out_of_lane_points and
            outside_lane_ratio <= self._max_out_of_lane_ratio
        )
        return {
            "outside_lane_points": outside_lane_points,
            "left_outside_points": left_outside_points,
            "outside_lane_ratio": outside_lane_ratio,
            "terminal_lateral": terminal_lateral,
            "targetward_lateral": targetward_lateral,
            "allowed": allowed,
        }

    def _plan_rrtstar(self, start_state, goal_state, obstacles, deadline=None):
        start_node = _RRTNode(start_state[0], start_state[1], start_state[2], None, 0.0)
        nodes = [start_node]
        best_goal_index = None
        best_goal_cost = float("inf")
        if deadline is None:
            deadline = time.perf_counter() + self._max_plan_time_ms / 1000.0

        for _ in range(self._max_iterations):
            if time.perf_counter() >= deadline:
                break
            sample = self._sample_state(start_state, goal_state)
            nearest_index = self._nearest_index(nodes, sample)
            candidate = self._edge_is_valid(nodes[nearest_index], sample[0], sample[1], obstacles)
            if candidate is None:
                continue

            parent_index = nearest_index
            parent_cost = nodes[nearest_index].cost + math.hypot(candidate.x - nodes[nearest_index].x, candidate.y - nodes[nearest_index].y)
            near_indices = self._near_indices(nodes, candidate)
            for idx in near_indices:
                alt_candidate = self._edge_is_valid(nodes[idx], sample[0], sample[1], obstacles)
                if alt_candidate is None:
                    continue
                alt_cost = nodes[idx].cost + math.hypot(alt_candidate.x - nodes[idx].x, alt_candidate.y - nodes[idx].y)
                if alt_cost < parent_cost:
                    candidate = alt_candidate
                    parent_index = idx
                    parent_cost = alt_cost

            candidate.parent = parent_index
            candidate.cost = parent_cost
            nodes.append(candidate)
            new_index = len(nodes) - 1

            for idx in near_indices:
                if idx == parent_index:
                    continue
                rewired = self._edge_is_valid(candidate, nodes[idx].x, nodes[idx].y, obstacles)
                if rewired is None:
                    continue
                new_cost = candidate.cost + math.hypot(rewired.x - candidate.x, rewired.y - candidate.y)
                if new_cost < nodes[idx].cost:
                    nodes[idx].parent = new_index
                    nodes[idx].cost = new_cost

            dist_to_goal = math.hypot(candidate.x - goal_state[0], candidate.y - goal_state[1])
            yaw_to_goal = abs(_wrap_angle(candidate.yaw - goal_state[2]))
            if dist_to_goal <= self._goal_tolerance_xy and yaw_to_goal <= self._goal_tolerance_yaw:
                if candidate.cost < best_goal_cost:
                    best_goal_index = new_index
                    best_goal_cost = candidate.cost

            if dist_to_goal <= max(self._goal_tolerance_xy * 2.0, self._step_size):
                goal_candidate = self._edge_is_valid(candidate, goal_state[0], goal_state[1], obstacles, total_length=dist_to_goal)
                if goal_candidate is not None:
                    goal_cost = candidate.cost + dist_to_goal
                    if goal_cost < best_goal_cost:
                        best_goal_index = new_index
                        best_goal_cost = goal_cost

        if best_goal_index is not None:
            return self._densify_path(self._extract_path(nodes, best_goal_index, goal_state)), {
                "rrt_goal_reached": True,
                "rrt_nodes": len(nodes),
            }

        closest_index = min(
            range(len(nodes)),
            key=lambda idx: math.hypot(nodes[idx].x - goal_state[0], nodes[idx].y - goal_state[1]),
        )
        if closest_index == 0:
            return [], {
                "rrt_goal_reached": False,
                "rrt_nodes": len(nodes),
            }
        return self._densify_path(self._extract_path(nodes, closest_index)), {
            "rrt_goal_reached": False,
            "rrt_nodes": len(nodes),
        }

    def _refresh_local_path(self):
        self._prune_global_plan()
        if not self._global_plan:
            self._last_plan_debug = {
                "source": "none",
                "path_points": 0,
                "obstacles": 0,
                "goal_distance": None,
                "rrt_goal_reached": False,
                "rrt_nodes": 0,
                "plan_time_ms": 0.0,
                "outside_lane_points": 0,
                "left_outside_points": 0,
                "outside_lane_ratio": 0.0,
                "maneuver_stage": "none",
                "target_lateral": 0.0,
                "terminal_lateral": 0.0,
                "targetward_lateral": 0.0,
            }
            return
        vehicle_transform = self._vehicle.get_transform()
        start_state = (
            vehicle_transform.location.x,
            vehicle_transform.location.y,
            math.radians(vehicle_transform.rotation.yaw),
        )
        start_waypoint = self._map.get_waypoint(
            vehicle_transform.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        goal_waypoint, goal_option = self._compute_local_goal()
        if goal_waypoint is None:
            return
        goal_state = (
            goal_waypoint.transform.location.x,
            goal_waypoint.transform.location.y,
            math.radians(goal_waypoint.transform.rotation.yaw),
        )
        obstacles = self._collect_obstacles()
        goal_candidates = self._candidate_goal_states(start_waypoint, goal_waypoint)
        plan_start = time.perf_counter()
        refresh_deadline = plan_start + self._max_plan_time_ms / 1000.0
        best_path = []
        best_stats = {"rrt_goal_reached": False, "rrt_nodes": 0}
        best_lane_stats = {
            "outside_lane_points": 0,
            "left_outside_points": 0,
            "outside_lane_ratio": 0.0,
            "terminal_lateral": 0.0,
            "targetward_lateral": 0.0,
            "allowed": True,
        }
        fallback_path = []
        fallback_stats = {"rrt_goal_reached": False, "rrt_nodes": 0}
        fallback_lane_stats = {
            "outside_lane_points": 0,
            "left_outside_points": 0,
            "outside_lane_ratio": 0.0,
            "terminal_lateral": 0.0,
            "targetward_lateral": 0.0,
            "allowed": True,
        }
        maneuver_stage = self._active_maneuver["stage"] if self._active_maneuver is not None else "none"
        target_lateral = self._active_maneuver["pass_lateral"] if self._active_maneuver is not None else 0.0
        selected_goal_distance = math.hypot(goal_state[0] - start_state[0], goal_state[1] - start_state[1])
        fallback_goal_distance = selected_goal_distance
        for _, candidate_state in goal_candidates:
            if time.perf_counter() >= refresh_deadline:
                break
            state_path, rrt_stats = self._plan_rrtstar(start_state, candidate_state, obstacles, deadline=refresh_deadline)
            lane_stats = self._path_lane_departure_stats(state_path, start_waypoint)
            if not lane_stats["allowed"]:
                continue
            commit_required = False
            if self._active_maneuver is not None and self._active_maneuver["stage"] in ("offset", "clear"):
                desired_sign = -1.0 if target_lateral < 0.0 else 1.0
                required_lateral = abs(target_lateral) * self._maneuver_commit_fraction
                commit_required = True
                if desired_sign < 0.0:
                    if lane_stats["targetward_lateral"] > -required_lateral:
                        commit_required = False
                    if lane_stats["terminal_lateral"] > -required_lateral:
                        commit_required = False
                else:
                    if lane_stats["targetward_lateral"] < required_lateral:
                        commit_required = False
                    if lane_stats["terminal_lateral"] < required_lateral:
                        commit_required = False

                if not fallback_path:
                    fallback_path = state_path
                    fallback_stats = rrt_stats
                    fallback_lane_stats = lane_stats
                    fallback_goal_distance = math.hypot(candidate_state[0] - start_state[0], candidate_state[1] - start_state[1])
                else:
                    desired_sign = -1.0 if target_lateral < 0.0 else 1.0
                    fallback_score = desired_sign * fallback_lane_stats["targetward_lateral"]
                    current_score = desired_sign * lane_stats["targetward_lateral"]
                    if current_score > fallback_score + 0.1:
                        fallback_path = state_path
                        fallback_stats = rrt_stats
                        fallback_lane_stats = lane_stats
                        fallback_goal_distance = math.hypot(candidate_state[0] - start_state[0], candidate_state[1] - start_state[1])
                    elif abs(current_score - fallback_score) <= 0.1 and len(state_path) > len(fallback_path):
                        fallback_path = state_path
                        fallback_stats = rrt_stats
                        fallback_lane_stats = lane_stats
                        fallback_goal_distance = math.hypot(candidate_state[0] - start_state[0], candidate_state[1] - start_state[1])

                if not commit_required:
                    continue
            if not best_path:
                best_path = state_path
                best_stats = rrt_stats
                best_lane_stats = lane_stats
                selected_goal_distance = math.hypot(candidate_state[0] - start_state[0], candidate_state[1] - start_state[1])
                continue

            should_replace = False
            if rrt_stats["rrt_goal_reached"] and not best_stats["rrt_goal_reached"]:
                should_replace = True
            elif rrt_stats["rrt_goal_reached"] == best_stats["rrt_goal_reached"]:
                if self._active_maneuver is not None and self._active_maneuver["stage"] in ("offset", "clear"):
                    best_error = abs(best_lane_stats["terminal_lateral"] - target_lateral)
                    current_error = abs(lane_stats["terminal_lateral"] - target_lateral)
                    if current_error + 0.15 < best_error:
                        should_replace = True
                    elif abs(current_error - best_error) <= 0.15:
                        if lane_stats["outside_lane_points"] > best_lane_stats["outside_lane_points"]:
                            should_replace = True
                        elif lane_stats["outside_lane_points"] == best_lane_stats["outside_lane_points"] and len(state_path) > len(best_path):
                            should_replace = True
                else:
                    if lane_stats["outside_lane_points"] < best_lane_stats["outside_lane_points"]:
                        should_replace = True
                    elif lane_stats["outside_lane_points"] == best_lane_stats["outside_lane_points"] and len(state_path) > len(best_path):
                        should_replace = True

            if should_replace:
                best_path = state_path
                best_stats = rrt_stats
                best_lane_stats = lane_stats
                selected_goal_distance = math.hypot(candidate_state[0] - start_state[0], candidate_state[1] - start_state[1])
        if not best_path and fallback_path:
            best_path = fallback_path
            best_stats = fallback_stats
            best_lane_stats = fallback_lane_stats
            selected_goal_distance = fallback_goal_distance
        plan_time_ms = (time.perf_counter() - plan_start) * 1000.0
        state_path = best_path
        rrt_stats = best_stats
        source = "rrtstar"

        new_queue = deque(maxlen=self._waypoints_queue.maxlen)
        for x, y, yaw in state_path[1:]:
            planned_waypoint = PathWaypoint(
                carla.Location(x=x, y=y, z=vehicle_transform.location.z),
                math.degrees(yaw),
                self._map,
            )
            new_queue.append((planned_waypoint, goal_option))

        # Only replace the current path if the newly planned one is actually usable.
        if len(new_queue) >= self._min_path_points_for_replacement:
            self._waypoints_queue = new_queue
        else:
            if self._waypoints_queue:
                source = "reuse_previous"
            else:
                self._waypoints_queue = deque(maxlen=self._waypoints_queue.maxlen)
                source = "no_valid_path"
        self._last_plan_debug = {
            "source": source,
            "path_points": len(new_queue),
            "obstacles": len(obstacles),
            "goal_distance": selected_goal_distance,
            "rrt_goal_reached": rrt_stats["rrt_goal_reached"],
            "rrt_nodes": rrt_stats["rrt_nodes"],
            "plan_time_ms": plan_time_ms,
            "outside_lane_points": best_lane_stats["outside_lane_points"],
            "left_outside_points": best_lane_stats["left_outside_points"],
            "outside_lane_ratio": best_lane_stats["outside_lane_ratio"],
            "maneuver_stage": maneuver_stage,
            "target_lateral": target_lateral,
            "terminal_lateral": best_lane_stats["terminal_lateral"],
            "targetward_lateral": best_lane_stats["targetward_lateral"],
        }

    def get_incoming_waypoint_and_direction(self, steps=3):
        if len(self._waypoints_queue) > steps:
            return self._waypoints_queue[steps]
        try:
            return self._waypoints_queue[-1]
        except IndexError:
            if self._global_plan:
                return self._global_plan[-1]
            return None, RoadOption.VOID

    def get_plan(self):
        return self._waypoints_queue

    def done(self):
        if self._final_goal is None:
            return len(self._waypoints_queue) == 0 and len(self._global_plan) == 0
        return self._vehicle.get_location().distance(self._final_goal.transform.location) < 4.0

    def get_debug_status(self):
        return dict(self._last_plan_debug)

    def run_step(self, debug=False):
        if self._follow_speed_limits:
            self._target_speed = self._vehicle.get_speed_limit()

        self._ticks_since_plan += 1
        self._purge_passed_path_points()
        should_refresh = False
        if len(self._waypoints_queue) == 0:
            should_refresh = True
        elif len(self._waypoints_queue) < self._min_remaining_points_before_replan and \
                self._ticks_since_plan >= self._path_refresh_interval:
            should_refresh = True

        if should_refresh:
            self._refresh_local_path()
            self._ticks_since_plan = 0
            self._purge_passed_path_points()

        if not self._waypoints_queue:
            control = carla.VehicleControl()
            control.steer = 0.0
            control.throttle = 0.0
            control.brake = 1.0
            control.hand_brake = False
            control.manual_gear_shift = False
            return control

        self.target_waypoint, self.target_road_option = self._waypoints_queue[0]
        commanded_speed = self._target_speed
        if self._last_plan_debug.get("obstacles", 0) > 0:
            commanded_speed = min(commanded_speed, self._obstacle_speed_cap)
        control = self._vehicle_controller.run_step(commanded_speed, self.target_waypoint)

        if debug:
            draw_waypoints(self._vehicle.get_world(), [self.target_waypoint], 1.0)

        return control
