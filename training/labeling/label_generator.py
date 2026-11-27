"""
CVRP label generator using VROOM, ORTools or VRPSolverEasy.

Settings (d is the Euclidean distance and F is the fixed cost per route):
    Scaled: ceil(100 * d) arc costs and F = 1000.
    Unscaled: floating-point arc costs d and F = 0.
    Unscaled with --fixed_cost 10: floating-point arc costs d and F = 10.

For unscaled instances, VROOM and ORTools solve using round(1000 * d)
and 1000 * F. VRPSolverEasy uses the floating point distances directly.
The final label is recomputed from the final routes using the selected arc costs,
plus F per route.

Default time limits are 10 seconds for VROOM and ORTools, and 3600 seconds for VRPSolverEasy
"""

import argparse
import ast
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import tempfile
import time


class DataCvrp:
    def __init__(self, vehicle_capacity, nb_customers, cust_demands,
                 cust_coordinates, depot_coordinates):
        self.vehicle_capacity = vehicle_capacity
        self.nb_customers = nb_customers
        self.cust_demands = cust_demands
        self.cust_coordinates = cust_coordinates
        self.depot_coordinates = depot_coordinates


def read_instance(name):
    return Path(name).read_text(encoding="utf-8").split()


def _parse_instance(tokens):
    if sum(token == "NODE_COORD_SECTION" for token in tokens) != 1:
        raise ValueError("Expected a single CVRP instance")
    instance_iter = iter(tokens)
    dimension, capacity = -1, -1
    try:
        while True:
            element = next(instance_iter)
            if element in ("DIMENSION", "CAPACITY", "EDGE_WEIGHT_TYPE"):
                if next(instance_iter) != ":":
                    raise ValueError("Expected ':' after " + element)
                value = next(instance_iter)
                if element == "DIMENSION":
                    dimension = int(value)
                elif element == "CAPACITY":
                    capacity = int(value)
                elif value != "EUC_2D":
                    raise ValueError("EDGE_WEIGHT_TYPE not supported")
            elif element == "NODE_COORD_SECTION":
                break
        if dimension < 2 or capacity <= 0:
            raise ValueError("Invalid dimension or vehicle capacity")
        ids, coords = [], []
        for _ in range(dimension):
            ids.append(int(next(instance_iter)))
            coords.append([float(next(instance_iter)), float(next(instance_iter))])
        if len(set(ids)) != dimension:
            raise ValueError("Duplicate coordinate IDs")
        if next(instance_iter) != "DEMAND_SECTION":
            raise ValueError("Expected DEMAND_SECTION")
        demands = {}
        for _ in range(dimension):
            point_id, demand = int(next(instance_iter)), int(next(instance_iter))
            if point_id in demands:
                raise ValueError("Duplicate demand IDs")
            demands[point_id] = demand
        if set(demands) != set(ids) or demands[ids[0]] != 0:
            raise ValueError("Demand IDs or depot demand do not match coordinates")
        if next(instance_iter) != "DEPOT_SECTION":
            raise ValueError("Expected DEPOT_SECTION")
        if int(next(instance_iter)) != ids[0] or int(next(instance_iter)) != -1:
            raise ValueError("Expected the first coordinate to be the only depot")
        if next(instance_iter) != "EOF":
            raise ValueError("Expected EOF after depot section")
    except StopIteration as error:
        raise ValueError("Incomplete CVRP instance") from error
    data = DataCvrp(capacity, dimension - 1, [demands[i] for i in ids[1:]],
                    coords[1:], coords[0])
    _validate_data(data)
    return data


def read_cvrp_instances(instance_full_path):
    return _parse_instance(read_instance(instance_full_path))


def _validate_data(data):
    if type(data.nb_customers) is not int or data.nb_customers < 1:
        raise ValueError("Expected at least one customer")
    if type(data.vehicle_capacity) is not int or data.vehicle_capacity <= 0:
        raise ValueError("Vehicle capacity must be a positive integer")
    if len(data.cust_coordinates) != data.nb_customers or len(data.cust_demands) != data.nb_customers:
        raise ValueError("Customer counts do not match")
    for demand in data.cust_demands:
        if type(demand) is not int or not 0 <= demand <= data.vehicle_capacity:
            raise ValueError("Customer demand is invalid or exceeds vehicle capacity")
    for point in [data.depot_coordinates] + data.cust_coordinates:
        if len(point) != 2 or not all(math.isfinite(value) for value in point):
            raise ValueError("Coordinates must be finite two-dimensional points")


def build_distance_matrix(depot_coord, cust_coords, mode):
    if mode not in ("scaled", "unscaled"):
        raise ValueError("Unknown distance mode: " + mode)
    points = [depot_coord] + cust_coords
    matrix = []
    for first in points:
        row = []
        for second in points:
            distance = math.hypot(first[0] - second[0], first[1] - second[1])
            if not math.isfinite(distance):
                raise ValueError("Nonfinite distance")
            row.append(math.ceil(100 * distance) if mode == "scaled" else distance)
        matrix.append(row)
    return matrix


def validate_routes(data, routes, true_matrix, fixed_cost):
    """Validate customer IDs, coverage and loads, then recost depot-to-depot routes."""
    _validate_data(data)
    if not math.isfinite(fixed_cost) or fixed_cost < 0:
        raise ValueError("Fixed vehicle cost must be finite and nonnegative")
    if not routes or any(not route for route in routes):
        raise ValueError("Missing or empty routes")
    customers = [customer for route in routes for customer in route]
    if any(type(customer) is not int for customer in customers):
        raise ValueError("Customer IDs must be integers")
    if sorted(customers) != list(range(1, data.nb_customers + 1)):
        raise ValueError("Every customer must appear exactly once")
    if len(true_matrix) != data.nb_customers + 1 or any(len(row) != len(true_matrix) for row in true_matrix):
        raise ValueError("Distance matrix size does not match instance")
    routes_info = []
    for vehicle_id, route in enumerate(routes, 1):
        load = sum(data.cust_demands[i - 1] for i in route)
        if load > data.vehicle_capacity:
            raise ValueError("Vehicle capacity exceeded")
        nodes = [0] + list(route) + [0]
        arcs = [true_matrix[i][j] for i, j in zip(nodes, nodes[1:])]
        if any(not math.isfinite(cost) or cost < 0 for cost in arcs):
            raise ValueError("Invalid arc cost")
        routes_info.append({"vehicle_id": vehicle_id, "route": list(route),
                            "route_load": load, "route_distance": math.fsum(arcs)})
    cost = math.fsum(route["route_distance"] for route in routes_info) + fixed_cost * len(routes)
    if not math.isfinite(cost):
        raise ValueError("Nonfinite routing objective")
    return cost, routes_info


def _settings(solver, mode, fixed_cost, time_limit):
    if solver not in ("vroom", "ortools", "vrpsolvereasy"):
        raise ValueError("Unknown solver: " + solver)
    if mode not in ("scaled", "unscaled"):
        raise ValueError("Unknown mode: " + mode)
    fixed_cost = (1000 if mode == "scaled" else 0) if fixed_cost is None else fixed_cost
    time_limit = (3600 if solver == "vrpsolvereasy" else 10) if time_limit is None else time_limit
    if not math.isfinite(fixed_cost) or fixed_cost < 0:
        raise ValueError("Fixed vehicle cost must be finite and nonnegative")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("Time limit must be finite and positive")
    return fixed_cost, time_limit


def _search_costs(true_matrix, fixed_cost, mode):
    scale = 1 if mode == "scaled" else 1000
    scaled_fixed = fixed_cost * scale
    if not math.isclose(scaled_fixed, round(scaled_fixed), rel_tol=0, abs_tol=1e-9):
        raise ValueError("Fixed cost cannot be represented at the integer solver scale")
    return [[round(scale * d) for d in row] for row in true_matrix], round(scaled_fixed), scale


def _vroom_worker(connection, matrix, demands, capacity, fixed_cost, time_limit):
    """Build VROOM in an isolated process; signal when the solve budget starts."""
    try:
        import vroom
        problem = {"matrices": {"car": {"durations": matrix}},
                   "vehicles": [{"id": i + 1, "start_index": 0, "end_index": 0,
                                 "capacity": [capacity], "profile": "car",
                                 "costs": {"fixed": fixed_cost, "per_hour": 3600}}
                                for i in range(len(demands))],
                   "jobs": [{"id": 1000 + i, "location_index": i, "delivery": [demand]}
                            for i, demand in enumerate(demands, 1)]}
        with tempfile.TemporaryDirectory() as directory:
            source, destination = Path(directory) / "input.json", Path(directory) / "solution.json"
            source.write_text(json.dumps(problem), encoding="utf-8")
            connection.send(("ready", None))
            vroom.main(["vroom", "-i", str(source), "-o", str(destination),
                        "-l", str(time_limit), "-t", "4", "-x", "5"])
            solution = json.loads(destination.read_text(encoding="utf-8"))
        if solution.get("code") != 0:
            raise RuntimeError(solution.get("error", "VROOM failed"))
        routes = []
        for route_info in solution["routes"]:
            steps = route_info["steps"]
            types = [step["type"] for step in steps]
            if not types or types[0] != "start" or types[-1] != "end":
                raise ValueError("VROOM route lacks depot endpoints")
            if steps[0]["location_index"] != 0 or steps[-1]["location_index"] != 0:
                raise ValueError("VROOM route has incorrect depot endpoints")
            if any(kind != "job" for kind in types[1:-1]):
                raise ValueError("Unexpected VROOM route step")
            route = [int(step["id"]) - 1000 for step in steps[1:-1]]
            if route:
                routes.append(route)
        connection.send(("result", {"routes": routes,
                                    "optimization_objective": float(solution["summary"]["cost"]),
                                    "solver_status": "feasible", "status": "feasible"}))
    except Exception as error:
        connection.send(("error", type(error).__name__ + ": " + str(error)))
    finally:
        connection.close()


def solve_cvrp_vroom(data, matrix, fixed_cost, time_limit):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_vroom_worker,
                              args=(sender, matrix, data.cust_demands, data.vehicle_capacity, fixed_cost, time_limit))
    process.start()
    sender.close()
    completed = False
    try:
        if not receiver.poll(60):
            raise TimeoutError("VROOM initialization exceeded 60 seconds")
        kind, payload = receiver.recv()
        if kind != "ready":
            raise RuntimeError("VROOM initialization failed: " + str(payload))
        if not receiver.poll(time_limit + 60):
            raise TimeoutError(f"VROOM did not return within {time_limit} seconds plus 60 seconds of grace")
        kind, payload = receiver.recv()
        if kind != "result":
            raise RuntimeError("VROOM failed: " + str(payload))
        completed = True
        return payload
    except EOFError as error:
        raise RuntimeError("VROOM process exited without a solution") from error
    finally:
        receiver.close()
        if not completed and process.is_alive():
            process.terminate()
        process.join(timeout=1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()


def solve_cvrp_ortools(data, matrix, fixed_cost, time_limit):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    manager = pywrapcp.RoutingIndexManager(len(matrix), data.nb_customers, 0)
    routing = pywrapcp.RoutingModel(manager)
    distance_index = routing.RegisterTransitCallback(
        lambda i, j: matrix[manager.IndexToNode(i)][manager.IndexToNode(j)])
    routing.SetArcCostEvaluatorOfAllVehicles(distance_index)
    routing.SetFixedCostOfAllVehicles(fixed_cost)
    demands = [0] + data.cust_demands
    demand_index = routing.RegisterUnaryTransitCallback(lambda i: demands[manager.IndexToNode(i)])
    routing.AddDimensionWithVehicleCapacity(demand_index, 0,
                                           [data.vehicle_capacity] * data.nb_customers, True, "Capacity")
    parameters = pywrapcp.DefaultRoutingSearchParameters()
    parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    parameters.time_limit.FromMilliseconds(max(1, round(time_limit * 1000)))
    solution = routing.SolveWithParameters(parameters)
    if solution is None:
        raise RuntimeError("OR-Tools returned no feasible incumbent; status=" + str(routing.status()))
    routes = []
    for vehicle_id in range(data.nb_customers):
        index = routing.Start(vehicle_id)
        route = []
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            if node:
                route.append(node)
            index = solution.Value(routing.NextVar(index))
        if route:
            routes.append(route)
    return {"routes": routes, "optimization_objective": float(solution.ObjectiveValue()),
            "solver_status": int(routing.status()), "status": "feasible"}


def solve_cvrp_vrpsolvereasy(data, matrix, fixed_cost, time_limit):
    from VRPSolverEasy.src import solver
    model = solver.Model()
    model.add_vehicle_type(id=1, start_point_id=0, end_point_id=0,
                           max_number=data.nb_customers, capacity=data.vehicle_capacity,
                           fixed_cost=fixed_cost, var_cost_dist=1)
    model.add_depot(id=0)
    for i, demand in enumerate(data.cust_demands, 1):
        model.add_customer(id=i, demand=demand)
    for i in range(len(matrix)):
        for j in range(i + 1, len(matrix)):
            model.add_link(start_point_id=i, end_point_id=j, distance=matrix[i][j])
    singleton_cost = math.fsum(matrix[0][i] + matrix[i][0] + fixed_cost
                               for i in range(1, len(matrix)))
    upper_bound = singleton_cost + max(1, abs(singleton_cost) * 1e-6)
    if not math.isfinite(upper_bound):
        raise ValueError("Nonfinite singleton-route upper bound")
    model.set_parameters(time_limit=time_limit, solver_name="CLP", upper_bound=upper_bound)
    model.solve()
    defined = model.solution.is_defined
    defined = defined() if callable(defined) else defined
    if not defined or model.status not in (0, 1, 3):
        raise RuntimeError(f"VRPSolverEasy returned no usable incumbent; status={model.status}: {model.message}")
    routes = []
    for route in model.solution.routes:
        points = list(route.point_ids)
        if len(points) < 3 or points[0] != 0 or points[-1] != 0 or 0 in points[1:-1]:
            raise ValueError("Unexpected depot visits in VRPSolverEasy route")
        routes.append([int(point) for point in points[1:-1]])
    raw = model.solution.json
    statistics = raw.get("Statistics", {})
    return {"routes": routes, "optimization_objective": float(model.solution.value),
            "solver_status": int(model.status), "status": "optimal" if model.status == 0 else "feasible",
            "bound": statistics.get("bestLB"), "gap": statistics.get("gap"),
            "solver_message": str(model.message)}


def solve_cvrp(data, solver="vroom", mode="scaled", fixed_cost=None, time_limit=None):
    fixed_cost, time_limit = _settings(solver, mode, fixed_cost, time_limit)
    _validate_data(data)
    started = time.monotonic()
    true_matrix = build_distance_matrix(data.depot_coordinates, data.cust_coordinates, mode)
    if solver == "vrpsolvereasy":
        matrix, solver_fixed, scale = true_matrix, fixed_cost, 1
        result = solve_cvrp_vrpsolvereasy(data, matrix, solver_fixed, time_limit)
    else:
        matrix, solver_fixed, scale = _search_costs(true_matrix, fixed_cost, mode)
        backend = solve_cvrp_vroom if solver == "vroom" else solve_cvrp_ortools
        result = backend(data, matrix, solver_fixed, time_limit)
    cost, routes_info = validate_routes(data, result["routes"], true_matrix, fixed_cost)
    result["status"] = "feasible"
    if solver == "vrpsolvereasy" and result["solver_status"] == 0:
        try:
            bound = float(result.get("bound"))
        except (TypeError, ValueError, OverflowError):
            bound = math.nan
        if math.isfinite(bound):
            if mode == "scaled" and fixed_cost == int(fixed_cost):
                # Integer objectives permit rounding the lower bound with a numerical cushion.
                certified = bound <= cost + 1e-2 and math.ceil(bound - 1e-2) == cost
            else:
                certified = math.isclose(bound, cost, rel_tol=1e-6, abs_tol=1e-6)
            if certified:
                result["status"] = "optimal"
    result.update(cost=cost, num_routes=len(routes_info), routes_info=routes_info,
                  solve_time=time.monotonic() - started, optimization_scale=scale)
    result.setdefault("bound", None)
    result.setdefault("gap", None)
    return result


def _problem_text(content):
    lines = content.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.strip() == "EOF":
            return "".join(lines[:i + 1]).rstrip() + "\n"
    raise ValueError("Missing instance EOF")


def _metadata(content):
    values = {}
    for line in content.splitlines():
        if line.startswith("#"):
            parts = line[1:].split(None, 1)
            if len(parts) == 2:
                values.setdefault(parts[0], []).append(parts[1])
    return values


def _label_metadata(content, solver, mode, fixed_cost, time_limit):
    return {"label_source": solver, "fixed_cost": str(fixed_cost),
            "distance_convention": "ceil_100_euclidean" if mode == "scaled" else "euclidean_float",
            "time_limit": str(time_limit),
            "input_sha256": hashlib.sha256(_problem_text(content).encode()).hexdigest()}


def _label_tag(solver, mode, fixed_cost):
    fixed = str(int(fixed_cost)) if fixed_cost == int(fixed_cost) else str(fixed_cost)
    return f"{solver}_{mode}_f{fixed}"


def _matching_label(content, data, solver, mode, fixed_cost, time_limit):
    tag = _label_tag(solver, mode, fixed_cost)
    values = _metadata(content)
    expected = _label_metadata(content, solver, mode, fixed_cost, time_limit)
    for key, value in expected.items():
        saved = values.get(f"{key}_{tag}", [])
        if len(saved) != 1:
            return False
        if key in ("fixed_cost", "time_limit"):
            if float(saved[0]) != float(value):
                return False
        elif saved[0] != value:
            return False
    if values.get(f"status_{tag}") not in (["feasible"], ["optimal"]):
        return False
    required = ("cost", "num_routes", "solve_time", "actual_routes")
    if any(len(values.get(f"{key}_{tag}", [])) != 1 for key in required):
        return False
    info = ast.literal_eval(values[f"actual_routes_{tag}"][0])
    routes = [route["route"] for route in info]
    matrix = build_distance_matrix(data.depot_coordinates, data.cust_coordinates, mode)
    cost, checked = validate_routes(data, routes, matrix, fixed_cost)
    if not math.isclose(float(values[f"cost_{tag}"][0]), cost, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Existing label cost does not match its routes")
    if int(values[f"num_routes_{tag}"][0]) != len(checked):
        raise ValueError("Existing label route count does not match its routes")
    for saved, verified in zip(info, checked):
        if saved["route_load"] != verified["route_load"] or not math.isclose(
                float(saved["route_distance"]), verified["route_distance"], rel_tol=0, abs_tol=1e-8):
            raise ValueError("Existing label route statistics do not match its routes")
    solve_time = float(values[f"solve_time_{tag}"][0].removesuffix("s"))
    if not math.isfinite(solve_time) or solve_time < 0:
        raise ValueError("Existing label has an invalid solve time")
    return True


def write_solution_to_file(instance_path, mode, solver, result, fixed_cost, time_limit, content=None):
    """Replace this solver/mode/fixed-cost label block atomically, preserving other labels."""
    path = Path(instance_path)
    content = path.read_text(encoding="utf-8") if content is None else content
    data = _parse_instance(content.split())
    matrix = build_distance_matrix(data.depot_coordinates, data.cust_coordinates, mode)
    cost, checked = validate_routes(data, [r["route"] for r in result["routes_info"]], matrix, fixed_cost)
    if not math.isclose(result["cost"], cost, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Refusing to write an inconsistent objective")
    if result["num_routes"] != len(checked) or result["status"] not in ("optimal", "feasible"):
        raise ValueError("Refusing to write incomplete solver results")
    if not math.isfinite(result["solve_time"]) or result["solve_time"] < 0:
        raise ValueError("Invalid solve time")
    tag = _label_tag(solver, mode, fixed_cost)
    fields = {"cost": repr(cost), "num_routes": str(len(checked)),
              "solve_time": repr(result["solve_time"]) + "s", "actual_routes": repr(checked),
              **_label_metadata(content, solver, mode, fixed_cost, time_limit),
              "status": result["status"], "solver_status": str(result["solver_status"]),
              "optimization_objective": repr(result["optimization_objective"]),
              "optimization_scale": str(result["optimization_scale"]),
              "lower_bound": repr(result.get("bound")), "gap": repr(result.get("gap"))}
    kept = []
    for line in content.splitlines(keepends=True):
        if line.strip() == "#EOF":
            continue
        key = line[1:].split(None, 1)[0] if line.startswith("#") and line[1:].split() else None
        if key is None or not key.endswith("_" + tag):
            kept.append(line)
    updated = "".join(kept).rstrip() + "\n"
    updated += "".join(f"#{key}_{tag} {value}\n" for key, value in fields.items()) + "#EOF\n"
    _atomic_write(path, updated)


def _atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".partial", delete=False) as stream:
            temporary = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def solve_file(instance_path, mode="scaled", solver="vroom", fixed_cost=None,
               time_limit=None, output_dir=None):
    fixed_cost, time_limit = _settings(solver, mode, fixed_cost, time_limit)
    source = Path(instance_path)
    content = source.read_text(encoding="utf-8")
    data = _parse_instance(content.split())
    destination = source if output_dir is None else Path(output_dir) / source.name
    if output_dir is not None and destination.resolve() == source.resolve():
        raise ValueError("Output directory must not overwrite the input file")
    if destination.exists() and destination != source:
        previous = destination.read_text(encoding="utf-8")
        if _problem_text(previous) != _problem_text(content):
            raise ValueError("Output filename belongs to a different input instance")
        content = previous
    if _matching_label(content, data, solver, mode, fixed_cost, time_limit):
        if not destination.exists():
            _atomic_write(destination, content)
        print(f"Skipping {source.name}, matching validated labels already exist.")
        return None
    print(f"Solving {source.name} with {solver} (mode={mode}, fixed_cost={fixed_cost})...")
    result = solve_cvrp(data, solver, mode, fixed_cost, time_limit)
    write_solution_to_file(destination, mode, solver, result, fixed_cost, time_limit, content=content)
    print(f"Results saved to {destination}")
    return result


def solve_files_in_directory(input_path, mode="scaled", solver="vroom", fixed_cost=None,
                             time_limit=None, output_dir=None):
    path = Path(input_path)
    if path.is_file():
        return solve_file(path, mode, solver, fixed_cost, time_limit, output_dir)
    if not path.is_dir():
        raise FileNotFoundError(path)
    inputs = sorted(p for p in path.iterdir() if p.is_file())
    for instance in inputs:
        solve_file(instance, mode, solver, fixed_cost, time_limit, output_dir)


def parse_arguments():
    parser = argparse.ArgumentParser(description="CVRP label generator")
    parser.add_argument("input_path", help="Path to input directory or single instance file")
    parser.add_argument("--solver", choices=["vroom", "ortools", "vrpsolvereasy"], default="vroom")
    parser.add_argument("--mode", choices=["scaled", "unscaled"], default="scaled")
    parser.add_argument("--fixed_cost", type=float, default=None,
                        help="Fixed vehicle cost; default 1000 scaled, 0 unscaled (use 10 for Tuzun)")
    parser.add_argument("--time_limit", type=float, default=None,
                        help="Solve seconds; default 10 for heuristics, 3600 for VRPSolverEasy")
    parser.add_argument("--output_dir", default=None, help="Write labeled copies here instead of modifying inputs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    solve_files_in_directory(args.input_path, args.mode, args.solver,
                             args.fixed_cost, args.time_limit, args.output_dir)
