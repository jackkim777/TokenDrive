"""Ability scoring for the matched Bench2Drive FiLM evaluation."""

ABILITY_SCENARIOS = {
    "Overtaking": [
        'Accident', 'AccidentTwoWays', 'ConstructionObstacle', 'ConstructionObstacleTwoWays',
        'HazardAtSideLaneTwoWays', 'HazardAtSideLane', 'ParkedObstacleTwoWays', 'ParkedObstacle',
        'VehicleOpensDoorTwoWays'
    ],
    "Merging": [
        'CrossingBicycleFlow', 'EnterActorFlow', 'HighwayExit', 'InterurbanActorFlow',
        'HighwayCutIn', 'InterurbanAdvancedActorFlow', 'MergerIntoSlowTrafficV2', 'MergerIntoSlowTraffic',
        'NonSignalizedJunctionLeftTurn', 'NonSignalizedJunctionRightTurn', 'NonSignalizedJunctionLeftTurnEnterFlow',
        'ParkingExit', 'SequentialLaneChange', 'SignalizedJunctionLeftTurn', 'SignalizedJunctionRightTurn',
        'SignalizedJunctionLeftTurnEnterFlow'
    ],
    "Emergency_Brake": [
        'BlockedIntersection', 'DynamicObjectCrossing', 'HardBreakRoute', 'OppositeVehicleTakingPriority',
        'OppositeVehicleRunningRedLight', 'ParkingCutIn', 'PedestrianCrossing', 'ParkingCrossingPedestrian',
        'StaticCutIn', 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian', 'ControlLoss'
    ],
    "Give_Way": ['InvadingTurn', 'YieldToEmergencyVehicle'],
    "Traffic_Signs": [
        'BlockedIntersection', 'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight',
        'PedestrianCrossing', 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian',
        'EnterActorFlow', 'CrossingBicycleFlow', 'NonSignalizedJunctionLeftTurn',
        'NonSignalizedJunctionRightTurn', 'NonSignalizedJunctionLeftTurnEnterFlow',
        'SignalizedJunctionLeftTurn', 'SignalizedJunctionRightTurn', 'SignalizedJunctionLeftTurnEnterFlow',
        'T_Junction', 'VanillaNonSignalizedTurn', 'VanillaSignalizedTurnEncounterGreenLight',
        'VanillaSignalizedTurnEncounterRedLight', 'VanillaNonSignalizedTurnEncounterStopsign'
    ],
}

def success(record):
    return record["status"] in ("Completed", "Perfect") and not any(
        values for name, values in record["infractions"].items() if name != "min_speed_infractions"
    )


def compute_ability(records):
    S = {k: [0, 0] for k in ABILITY_SCENARIOS}
    for rec in records:
        scenario = rec["scenario_name"]
        name, _, suffix = scenario.rpartition("_")
        if suffix.isdigit():
            scenario = name
        completed = success(rec)

        for ability, scenarios in ABILITY_SCENARIOS.items():
            if scenario in scenarios:
                S[ability][1] += 1
                if completed:
                    S[ability][0] += 1

        # Traffic-sign scenarios also contribute a junction traversal check.
        if scenario in ABILITY_SCENARIOS['Traffic_Signs']:
            score_route = rec['scores']['score_route'] / 100.0
            junc_ok = (score_route > 0.5
                       and not rec['infractions']['stop_infraction']
                       and not rec['infractions']['red_light'])
            S['Traffic_Signs'][1] += 1
            if junc_ok:
                S['Traffic_Signs'][0] += 1

    res = {k: S[k][0] / S[k][1] if S[k][1] > 0 else 0.0 for k in S}
    res['mean'] = sum(res.values()) / len(ABILITY_SCENARIOS)
    return res
