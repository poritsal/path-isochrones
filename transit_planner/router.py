from __future__ import annotations

import heapq
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from itertools import count
from typing import Optional

from .graph import TransitGraph
from .models import IsochroneRow, Label, NodeRef, PathResult, SearchParams

EPS = 1e-9


def _effective_wait_limit_s(allow_wait: bool, max_wait_s: int | None) -> int | None:
    if not allow_wait:
        return 0
    return max_wait_s


@dataclass(slots=True)
class _SearchOutcome:
    labels: list[Label]
    alive: list[bool]
    best_by_node: dict[NodeRef, int]
    best_target_label_id: Optional[int]


class TransitRouter:
    def __init__(self, graph: TransitGraph) -> None:
        self.graph = graph
        self._reversed_cache: tuple[TransitGraph, int] | None = None

    def shortest_path(
        self,
        origin: NodeRef,
        destination: NodeRef,
        params: SearchParams,
        mode: str = "depart",
    ) -> Optional[PathResult]:
        if mode == "depart":
            return self._shortest_path_depart(origin, destination, params)
        if mode == "arrive":
            return self._shortest_path_arrive(origin, destination, params)
        raise ValueError("mode must be 'depart' or 'arrive'")

    def isochrone(
        self,
        seeds: list[NodeRef],
        params: SearchParams,
        mode: str = "depart",
    ) -> dict[NodeRef, IsochroneRow]:
        if mode == "depart":
            outcome = self._run_forward(
                graph=self.graph,
                origins=seeds,
                target_nodes=None,
                params=params,
                allow_start_wait=params.allow_start_wait,
                stop_on_first_target=False,
            )
            return self._build_isochrone_rows(self.graph, outcome)

        if mode == "arrive":
            reversed_graph, anchor = self._get_reversed_graph()
            reversed_params = SearchParams(
                window_start_s=anchor - params.window_end_s,
                window_end_s=anchor - params.window_start_s,
                max_transfers=params.max_transfers,
                max_travel_time_s=params.max_travel_time_s,
                transfer_penalty=params.transfer_penalty,
                fare_per_boarding=params.fare_per_boarding,
                allow_start_wait=params.allow_final_wait,
                allow_final_wait=params.allow_start_wait,
                max_start_wait_s=params.max_final_wait_s,
                max_final_wait_s=params.max_start_wait_s,
                weights=params.weights,
            )
            outcome = self._run_forward(
                graph=reversed_graph,
                origins=seeds,
                target_nodes=None,
                params=reversed_params,
                allow_start_wait=reversed_params.allow_start_wait,
                stop_on_first_target=False,
            )
            return self._build_isochrone_rows(self.graph, outcome)

        raise ValueError("mode must be 'depart' or 'arrive'")

    def segment_dicts(self, segment_ids: list[int]) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for segment_id in segment_ids:
            segment = self.graph.segment_by_id[segment_id]
            rows.append(
                {
                    "segment_id": segment.segment_id,
                    "from": segment.from_node.as_token(),
                    "to": segment.to_node.as_token(),
                    "line_id": segment.line_id,
                    "length_km": segment.length_km,
                    "travel_time_s": segment.travel_time_s,
                    "dep_s": segment.dep_s,
                    "arr_s": segment.arr_s,
                    "mode": "transit" if segment.is_transit else "walk",
                }
            )
        return rows

    def _get_reversed_graph(self) -> tuple[TransitGraph, int]:
        if self._reversed_cache is None:
            self._reversed_cache = self.graph.reversed()
        return self._reversed_cache

    @staticmethod
    def _forward_path_times(label: Label, window_start_s: int) -> tuple[int | None, int]:
        if label.first_move_time_s is not None:
            return label.first_move_time_s, label.time_s
        if label.travel_time_s == 0:
            return None, window_start_s
        departure_time_s = window_start_s
        return departure_time_s, departure_time_s + label.travel_time_s

    @staticmethod
    def _arrive_path_times(
        label: Label,
        query_window_start_s: int,
        anchor: int,
    ) -> tuple[int | None, int]:
        if label.first_move_time_s is not None:
            departure_time_s = anchor - label.time_s
            arrival_time_s = anchor - label.first_move_time_s
            return departure_time_s, arrival_time_s
        if label.travel_time_s == 0:
            return None, query_window_start_s
        arrival_time_s = query_window_start_s
        return arrival_time_s - label.travel_time_s, arrival_time_s

    def _shortest_path_depart(
        self,
        origin: NodeRef,
        destination: NodeRef,
        params: SearchParams,
    ) -> Optional[PathResult]:
        outcome = self._run_forward(
            graph=self.graph,
            origins=[origin],
            target_nodes={destination},
            params=params,
            allow_start_wait=params.allow_start_wait,
            stop_on_first_target=True,
        )
        if outcome.best_target_label_id is None:
            return None

        label = outcome.labels[outcome.best_target_label_id]
        segment_ids = self._reconstruct_segment_ids(outcome.labels, outcome.best_target_label_id)
        departure_time_s, arrival_time_s = self._forward_path_times(label, params.window_start_s)
        return PathResult(
            segment_ids=segment_ids,
            generalized_cost=label.cost,
            departure_time_s=departure_time_s,
            arrival_time_s=arrival_time_s,
            travel_time_s=label.travel_time_s,
            wait_time_s=label.wait_time_s,
            in_vehicle_time_s=label.in_vehicle_time_s,
            walk_time_s=label.walk_time_s,
            distance_km=label.distance_km,
            boardings=label.boardings,
            transfers=label.transfers,
        )

    def _shortest_path_arrive(
        self,
        origin: NodeRef,
        destination: NodeRef,
        params: SearchParams,
    ) -> Optional[PathResult]:
        reversed_graph, anchor = self._get_reversed_graph()
        reversed_params = SearchParams(
            window_start_s=anchor - params.window_end_s,
            window_end_s=anchor - params.window_start_s,
            max_transfers=params.max_transfers,
            max_travel_time_s=params.max_travel_time_s,
            transfer_penalty=params.transfer_penalty,
            fare_per_boarding=params.fare_per_boarding,
            allow_start_wait=params.allow_final_wait,
            allow_final_wait=params.allow_start_wait,
            max_start_wait_s=params.max_final_wait_s,
            max_final_wait_s=params.max_start_wait_s,
            weights=params.weights,
        )
        outcome = self._run_forward(
            graph=reversed_graph,
            origins=[destination],
            target_nodes={origin},
            params=reversed_params,
            allow_start_wait=reversed_params.allow_start_wait,
            stop_on_first_target=True,
        )
        if outcome.best_target_label_id is None:
            return None

        reverse_label = outcome.labels[outcome.best_target_label_id]
        reversed_segment_ids = self._reconstruct_segment_ids(outcome.labels, outcome.best_target_label_id)
        segment_ids = list(reversed(reversed_segment_ids))
        departure_time_s, arrival_time_s = self._arrive_path_times(
            reverse_label,
            params.window_start_s,
            anchor,
        )

        return PathResult(
            segment_ids=segment_ids,
            generalized_cost=reverse_label.cost,
            departure_time_s=departure_time_s,
            arrival_time_s=arrival_time_s,
            travel_time_s=reverse_label.travel_time_s,
            wait_time_s=reverse_label.wait_time_s,
            in_vehicle_time_s=reverse_label.in_vehicle_time_s,
            walk_time_s=reverse_label.walk_time_s,
            distance_km=reverse_label.distance_km,
            boardings=reverse_label.boardings,
            transfers=reverse_label.transfers,
        )

    def _build_isochrone_rows(
        self,
        output_graph: TransitGraph,
        outcome: _SearchOutcome,
    ) -> dict[NodeRef, IsochroneRow]:
        rows: dict[NodeRef, IsochroneRow] = {}
        for node in output_graph.nodes:
            label_id = outcome.best_by_node.get(node)
            if label_id is None:
                rows[node] = IsochroneRow(
                    node=node,
                    reachable=False,
                    generalized_cost=None,
                    travel_time_s=None,
                    wait_time_s=None,
                    in_vehicle_time_s=None,
                    walk_time_s=None,
                    distance_km=None,
                    boardings=None,
                    transfers=None,
                )
                continue
            label = outcome.labels[label_id]
            rows[node] = IsochroneRow(
                node=node,
                reachable=True,
                generalized_cost=label.cost,
                travel_time_s=label.travel_time_s,
                wait_time_s=label.wait_time_s,
                in_vehicle_time_s=label.in_vehicle_time_s,
                walk_time_s=label.walk_time_s,
                distance_km=label.distance_km,
                boardings=label.boardings,
                transfers=label.transfers,
            )
        return rows

    @staticmethod
    def _reconstruct_segment_ids(labels: list[Label], label_id: int) -> list[int]:
        segment_ids: list[int] = []
        current = label_id
        while current is not None:
            label = labels[current]
            if label.prev_segment_id is not None:
                segment_ids.append(label.prev_segment_id)
            current = label.prev_label_id
        segment_ids.reverse()
        return segment_ids

    def _run_forward(
        self,
        graph: TransitGraph,
        origins: list[NodeRef],
        target_nodes: set[NodeRef] | None,
        params: SearchParams,
        allow_start_wait: bool,
        stop_on_first_target: bool,
    ) -> _SearchOutcome:
        labels: list[Label] = []
        alive: list[bool] = []
        frontier: dict[
            tuple[NodeRef, int, Optional[int], bool],
            list[int],
        ] = defaultdict(list)
        best_by_node: dict[NodeRef, int] = {}
        queue: list[tuple[float, int, int, int]] = []
        ticket = count()

        def dominates(a_time: int, a_cost: float, b_time: int, b_cost: float) -> bool:
            return a_time <= b_time and a_cost <= b_cost + EPS

        def add_label(label: Label) -> Optional[int]:
            key = (
                label.node,
                label.boardings,
                label.last_line_id,
                label.first_move_time_s is None,
            )
            current_frontier = frontier[key]

            for existing_id in current_frontier:
                if not alive[existing_id]:
                    continue
                existing = labels[existing_id]
                if dominates(existing.time_s, existing.cost, label.time_s, label.cost):
                    return None

            kept: list[int] = []
            for existing_id in current_frontier:
                if not alive[existing_id]:
                    continue
                existing = labels[existing_id]
                if dominates(label.time_s, label.cost, existing.time_s, existing.cost):
                    alive[existing_id] = False
                else:
                    kept.append(existing_id)

            label_id = len(labels)
            labels.append(label)
            alive.append(True)
            kept.append(label_id)
            frontier[key] = kept
            heapq.heappush(queue, (label.cost, label.travel_time_s, next(ticket), label_id))
            return label_id

        for origin in origins:
            add_label(
                Label(
                    node=origin,
                    time_s=0,
                    cost=0.0,
                    wait_time_s=0,
                    in_vehicle_time_s=0,
                    walk_time_s=0,
                    distance_km=0.0,
                    boardings=0,
                    last_line_id=None,
                    first_move_time_s=None,
                    prev_label_id=None,
                    prev_segment_id=None,
                )
            )

        best_target_label_id: Optional[int] = None

        while queue:
            _, _, _, label_id = heapq.heappop(queue)
            if not alive[label_id]:
                continue

            label = labels[label_id]
            if (
                params.max_travel_time_s is not None
                and label.first_move_time_s is not None
                and label.travel_time_s > params.max_travel_time_s
            ):
                continue
            best_for_node = best_by_node.get(label.node)
            if best_for_node is None:
                best_by_node[label.node] = label_id
            else:
                prev = labels[best_for_node]
                if (label.cost < prev.cost - EPS) or (
                    abs(label.cost - prev.cost) <= EPS
                    and label.travel_time_s < prev.travel_time_s
                ):
                    best_by_node[label.node] = label_id

            if target_nodes and label.node in target_nodes:
                best_target_label_id = label_id
                if stop_on_first_target:
                    break

            for edge in graph.walk_out.get(label.node, ()):
                if label.first_move_time_s is None:
                    access_time_s = label.time_s + edge.travel_time_s
                    if (
                        params.max_travel_time_s is not None
                        and access_time_s > params.max_travel_time_s
                    ):
                        continue
                    add_label(
                        Label(
                            node=edge.to_node,
                            time_s=access_time_s,
                            cost=label.cost
                            + params.weights.walking_time * edge.travel_time_s
                            + params.weights.distance * edge.length_km,
                            wait_time_s=label.wait_time_s,
                            in_vehicle_time_s=label.in_vehicle_time_s,
                            walk_time_s=label.walk_time_s + edge.travel_time_s,
                            distance_km=label.distance_km + edge.length_km,
                            boardings=label.boardings,
                            last_line_id=None,
                            first_move_time_s=None,
                            prev_label_id=label_id,
                            prev_segment_id=edge.segment_id,
                        )
                    )
                    continue

                arrival_time = label.time_s + edge.travel_time_s
                if (
                    params.max_travel_time_s is not None
                    and arrival_time - label.first_move_time_s > params.max_travel_time_s
                ):
                    continue

                add_label(
                    Label(
                        node=edge.to_node,
                        time_s=arrival_time,
                        cost=label.cost
                        + params.weights.walking_time * edge.travel_time_s
                        + params.weights.distance * edge.length_km,
                        wait_time_s=label.wait_time_s,
                        in_vehicle_time_s=label.in_vehicle_time_s,
                        walk_time_s=label.walk_time_s + edge.travel_time_s,
                        distance_km=label.distance_km + edge.length_km,
                        boardings=label.boardings,
                        last_line_id=None,
                        first_move_time_s=label.first_move_time_s,
                        prev_label_id=label_id,
                        prev_segment_id=edge.segment_id,
                    )
                )

            if label.node.kind != "stop":
                continue

            edges = graph.transit_out.get(label.node.id)
            if not edges:
                continue

            departures = graph.transit_dep_s[label.node.id]
            if label.first_move_time_s is None:
                access_time_s = label.time_s
                max_start_wait_s = _effective_wait_limit_s(
                    allow_start_wait,
                    params.max_start_wait_s,
                )
                for edge in edges:
                    dep = edge.dep_s
                    arr = edge.arr_s
                    if dep is None or arr is None:
                        continue

                    latest_departure_without_wait_s = dep - access_time_s
                    if latest_departure_without_wait_s < params.window_start_s:
                        continue

                    if latest_departure_without_wait_s <= params.window_end_s:
                        departure_time_s = latest_departure_without_wait_s
                        start_wait_s = 0
                    else:
                        start_wait_s = latest_departure_without_wait_s - params.window_end_s
                        if max_start_wait_s is not None and start_wait_s > max_start_wait_s:
                            break
                        departure_time_s = params.window_end_s

                    if (
                        params.max_travel_time_s is not None
                        and arr - departure_time_s > params.max_travel_time_s
                    ):
                        continue

                    add_label(
                        Label(
                            node=edge.to_node,
                            time_s=arr,
                            cost=label.cost
                            + params.weights.waiting_time * start_wait_s
                            + params.weights.in_vehicle_time * edge.travel_time_s
                            + params.weights.distance * edge.length_km
                            + params.weights.fare * params.fare_per_boarding,
                            wait_time_s=label.wait_time_s + start_wait_s,
                            in_vehicle_time_s=label.in_vehicle_time_s + edge.travel_time_s,
                            walk_time_s=label.walk_time_s,
                            distance_km=label.distance_km + edge.length_km,
                            boardings=1,
                            last_line_id=edge.line_id,
                            first_move_time_s=departure_time_s,
                            prev_label_id=label_id,
                            prev_segment_id=edge.segment_id,
                        )
                    )
                continue

            start_index = bisect_left(departures, label.time_s)
            for idx in range(start_index, len(edges)):
                edge = edges[idx]
                dep = edge.dep_s
                arr = edge.arr_s
                if dep is None or arr is None:
                    continue

                if (
                    params.max_travel_time_s is not None
                    and arr - label.first_move_time_s > params.max_travel_time_s
                ):
                    continue

                if label.last_line_id == edge.line_id:
                    new_boardings = label.boardings
                    wait_for_cost_s = 0
                    wait_for_stats_s = 0
                    in_vehicle_increment_s = arr - label.time_s
                    transfer_penalty = 0.0
                    fare_component = 0.0
                else:
                    new_boardings = label.boardings + 1
                    transfers = max(0, new_boardings - 1)
                    if transfers > params.max_transfers:
                        continue
                    wait_raw_s = dep - label.time_s
                    wait_for_stats_s = wait_raw_s
                    wait_for_cost_s = wait_raw_s
                    in_vehicle_increment_s = edge.travel_time_s
                    transfer_penalty = params.transfer_penalty if label.boardings > 0 else 0.0
                    fare_component = params.fare_per_boarding

                add_label(
                    Label(
                        node=edge.to_node,
                        time_s=arr,
                        cost=label.cost
                        + params.weights.waiting_time * wait_for_cost_s
                        + params.weights.in_vehicle_time * in_vehicle_increment_s
                        + params.weights.distance * edge.length_km
                        + params.weights.fare * fare_component
                        + transfer_penalty,
                        wait_time_s=label.wait_time_s + wait_for_stats_s,
                        in_vehicle_time_s=label.in_vehicle_time_s + in_vehicle_increment_s,
                        walk_time_s=label.walk_time_s,
                        distance_km=label.distance_km + edge.length_km,
                        boardings=new_boardings,
                        last_line_id=edge.line_id,
                        first_move_time_s=label.first_move_time_s,
                        prev_label_id=label_id,
                        prev_segment_id=edge.segment_id,
                    )
                )

        return _SearchOutcome(
            labels=labels,
            alive=alive,
            best_by_node=best_by_node,
            best_target_label_id=best_target_label_id,
        )
