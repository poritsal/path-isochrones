from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

EPS = 1e-12


@dataclass(frozen=True, slots=True)
class IsoPoint:
    lon: float
    lat: float
    travel_time_s: int
    reachable: bool
    properties: dict[str, object]


def load_isochrone_points_geojson(
    geojson_path: str | Path,
    time_property: str = "travel_time_s",
    reachable_property: str = "reachable",
) -> list[IsoPoint]:
    path = Path(geojson_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("type") != "FeatureCollection":
        raise ValueError("Expected GeoJSON FeatureCollection")

    features = payload.get("features")
    if not isinstance(features, list):
        raise ValueError("GeoJSON 'features' must be an array")

    points: list[IsoPoint] = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "Point":
            continue
        coordinates = geometry.get("coordinates")
        if not isinstance(coordinates, list) or len(coordinates) < 2:
            continue
        lon = float(coordinates[0])
        lat = float(coordinates[1])

        properties = feature.get("properties")
        if not isinstance(properties, dict):
            continue

        raw_time = properties.get(time_property)
        if raw_time is None:
            continue
        travel_time_s = int(float(raw_time))

        raw_reachable = properties.get(reachable_property, True)
        reachable = bool(raw_reachable)

        points.append(
            IsoPoint(
                lon=lon,
                lat=lat,
                travel_time_s=travel_time_s,
                reachable=reachable,
                properties=properties,
            )
        )
    return points


def build_isochrone_polygons(
    points: list[IsoPoint],
    thresholds_s: list[int],
    cluster_link_distance_m: float = 1200.0,
    min_points: int = 3,
    method: str = "convex",
    concave_k: int = 3,
) -> tuple[dict[str, object], dict[str, object]]:
    if min_points < 3:
        raise ValueError("min_points must be >= 3")
    if cluster_link_distance_m <= 0:
        raise ValueError("cluster_link_distance_m must be > 0")
    if method not in {"convex", "concave"}:
        raise ValueError("method must be 'convex' or 'concave'")
    if concave_k < 3:
        raise ValueError("concave_k must be >= 3")

    sorted_thresholds = sorted(set(thresholds_s))
    features: list[dict[str, object]] = []
    threshold_summaries: list[dict[str, object]] = []

    for threshold in sorted_thresholds:
        selected = [point for point in points if point.reachable and point.travel_time_s <= threshold]
        clusters = _cluster_points(selected, cluster_link_distance_m)

        threshold_polygons = 0
        used_points = 0
        for cluster_id, cluster in enumerate(clusters):
            if len(cluster) < min_points:
                continue

            coords = [(point.lon, point.lat) for point in cluster]
            if method == "convex":
                ring = _convex_hull_ring(coords)
            else:
                ring = _concave_hull_ring(coords, initial_k=concave_k)

            if len(ring) < 4:
                continue

            threshold_polygons += 1
            used_points += len(cluster)
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                    "properties": {
                        "threshold_s": threshold,
                        "cluster_id": cluster_id,
                        "cluster_points": len(cluster),
                        "method": method,
                    },
                }
            )

        threshold_summaries.append(
            {
                "threshold_s": threshold,
                "points_selected": len(selected),
                "points_used_in_polygons": used_points,
                "polygons_count": threshold_polygons,
            }
        )

    summary = {
        "points_total": len(points),
        "thresholds_total": len(sorted_thresholds),
        "polygons_total": len(features),
        "method": method,
        "threshold_summaries": threshold_summaries,
    }

    payload: dict[str, object] = {
        "type": "FeatureCollection",
        "features": features,
        "metadata": summary,
    }
    return payload, summary


def write_isochrone_polygons_geojson(
    payload: dict[str, object],
    output_path: str | Path,
) -> None:
    path = Path(output_path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _cluster_points(points: list[IsoPoint], link_distance_m: float) -> list[list[IsoPoint]]:
    if not points:
        return []

    parent = list(range(len(points)))
    rank = [0] * len(points)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a == root_b:
            return
        if rank[root_a] < rank[root_b]:
            parent[root_a] = root_b
        elif rank[root_a] > rank[root_b]:
            parent[root_b] = root_a
        else:
            parent[root_b] = root_a
            rank[root_a] += 1

    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if _haversine_m(points[i].lon, points[i].lat, points[j].lon, points[j].lat) <= link_distance_m:
                union(i, j)

    grouped: dict[int, list[IsoPoint]] = {}
    for idx, point in enumerate(points):
        root = find(idx)
        grouped.setdefault(root, []).append(point)

    return list(grouped.values())


def _convex_hull_ring(points: list[tuple[float, float]]) -> list[list[float]]:
    unique = sorted(set(points))
    if len(unique) < 3:
        return []

    def cross(
        o: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return []
    return _to_ring(hull)


def _concave_hull_ring(
    points: list[tuple[float, float]],
    initial_k: int = 3,
) -> list[list[float]]:
    unique = sorted(set(points))
    if len(unique) < 4:
        return _convex_hull_ring(unique)

    max_k = len(unique) - 1
    start = min(unique, key=lambda point: (point[1], point[0]))
    initial_k = min(max(initial_k, 3), max_k)

    for k in range(initial_k, max_k + 1):
        hull = _concave_hull_with_k(unique, start, k)
        if hull is None:
            continue
        if _all_points_inside_or_on(unique, hull):
            return _to_ring(hull)

    return _convex_hull_ring(unique)


def _concave_hull_with_k(
    points: list[tuple[float, float]],
    start: tuple[float, float],
    k: int,
) -> list[tuple[float, float]] | None:
    hull: list[tuple[float, float]] = [start]
    current = start
    previous = (start[0] - 1.0, start[1])  # Horizontal ray to define initial direction.
    step = 1
    guard = max(1000, len(points) * 20)

    while guard > 0:
        guard -= 1
        available = [point for point in points if point != current]
        if step > 2 and start not in available:
            available.append(start)

        if not available:
            return None

        candidates = _k_nearest(current, available, k)
        ordered = sorted(
            candidates,
            key=lambda point: _turn_angle(previous, current, point),
            reverse=True,
        )

        next_point: tuple[float, float] | None = None
        for candidate in ordered:
            if candidate != start and candidate in hull:
                continue
            if len(hull) > 1 and candidate == hull[-2]:
                continue
            if _creates_intersection(hull, current, candidate):
                continue
            next_point = candidate
            break

        if next_point is None:
            return None

        if next_point == start:
            if len(hull) < 3:
                return None
            hull.append(start)
            break

        hull.append(next_point)
        previous = current
        current = next_point
        step += 1

    if len(hull) < 4 or hull[-1] != start:
        return None
    return hull[:-1]


def _k_nearest(
    origin: tuple[float, float],
    points: list[tuple[float, float]],
    k: int,
) -> list[tuple[float, float]]:
    ordered = sorted(points, key=lambda point: _squared_distance(origin, point))
    return ordered[: min(k, len(ordered))]


def _squared_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy


def _turn_angle(
    prev: tuple[float, float],
    current: tuple[float, float],
    nxt: tuple[float, float],
) -> float:
    angle_prev = math.atan2(prev[1] - current[1], prev[0] - current[0])
    angle_next = math.atan2(nxt[1] - current[1], nxt[0] - current[0])
    angle = angle_prev - angle_next
    while angle < 0:
        angle += 2.0 * math.pi
    while angle >= 2.0 * math.pi:
        angle -= 2.0 * math.pi
    return angle


def _creates_intersection(
    hull: list[tuple[float, float]],
    current: tuple[float, float],
    candidate: tuple[float, float],
) -> bool:
    if len(hull) < 2:
        return False

    for i in range(len(hull) - 1):
        a = hull[i]
        b = hull[i + 1]

        if a == current or b == current:
            continue
        if candidate == hull[0] and (a == hull[0] or b == hull[0]):
            continue

        if _segments_intersect(a, b, current, candidate):
            return True
    return False


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    o1 = _orientation(p1, p2, q1)
    o2 = _orientation(p1, p2, q2)
    o3 = _orientation(q1, q2, p1)
    o4 = _orientation(q1, q2, p2)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and _on_segment(p1, q1, p2):
        return True
    if o2 == 0 and _on_segment(p1, q2, p2):
        return True
    if o3 == 0 and _on_segment(q1, p1, q2):
        return True
    if o4 == 0 and _on_segment(q1, p2, q2):
        return True

    return False


def _orientation(
    p: tuple[float, float],
    q: tuple[float, float],
    r: tuple[float, float],
) -> int:
    value = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
    if abs(value) < EPS:
        return 0
    return 1 if value > 0 else 2


def _on_segment(
    p: tuple[float, float],
    q: tuple[float, float],
    r: tuple[float, float],
) -> bool:
    return (
        min(p[0], r[0]) - EPS <= q[0] <= max(p[0], r[0]) + EPS
        and min(p[1], r[1]) - EPS <= q[1] <= max(p[1], r[1]) + EPS
    )


def _all_points_inside_or_on(
    points: list[tuple[float, float]],
    hull: list[tuple[float, float]],
) -> bool:
    ring = _to_ring(hull)
    for point in points:
        if not _point_in_ring_or_on_boundary(point, ring):
            return False
    return True


def _point_in_ring_or_on_boundary(
    point: tuple[float, float],
    ring: list[list[float]],
) -> bool:
    x, y = point

    # Boundary test
    for i in range(len(ring) - 1):
        a = (ring[i][0], ring[i][1])
        b = (ring[i + 1][0], ring[i + 1][1])
        if _orientation(a, point, b) == 0 and _on_segment(a, point, b):
            return True

    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        intersect = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + EPS) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


def _to_ring(points: list[tuple[float, float]]) -> list[list[float]]:
    if len(points) < 3:
        return []
    ring = [[lon, lat] for lon, lat in points]
    if points[0] != points[-1]:
        ring.append([points[0][0], points[0][1]])
    return ring


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    earth_radius_m = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return earth_radius_m * c
