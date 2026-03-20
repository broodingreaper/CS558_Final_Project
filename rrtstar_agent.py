"""BasicAgent variant that swaps in the Dubins-style RRT* local planner."""

import carla

from agents.navigation.basic_agent import BasicAgent
from agents.navigation.rrtstar_local_planner import RRTStarLocalPlanner


class RRTStarAgent(BasicAgent):
    """Agent that keeps CARLA's global route planner and hazard logic."""

    def __init__(self, vehicle, target_speed=20, opt_dict=None, map_inst=None, grp_inst=None):
        opt_dict = opt_dict or {}
        super().__init__(
            vehicle,
            target_speed=target_speed,
            opt_dict=opt_dict,
            map_inst=map_inst,
            grp_inst=grp_inst,
        )
        self._local_planner = RRTStarLocalPlanner(self._vehicle, opt_dict=opt_dict, map_inst=self._map)

    def set_destination(self, end_location, start_location=None):
        if not start_location:
            start_location = self._vehicle.get_location()
            clean_queue = True
        else:
            start_location = self._vehicle.get_location()
            clean_queue = False

        start_waypoint = self._map.get_waypoint(start_location)
        end_waypoint = self._map.get_waypoint(end_location)
        route_trace = self.trace_route(start_waypoint, end_waypoint)
        self._local_planner.set_global_plan(route_trace, clean_queue=clean_queue)

    def run_step(self):
        """Run the RRT* local planner directly and only keep red-light stopping."""
        affected_by_tlight, _ = self._affected_by_traffic_light(self._lights_list)
        control = self._local_planner.run_step()
        if affected_by_tlight:
            control = self.add_emergency_stop(control)
        return control
