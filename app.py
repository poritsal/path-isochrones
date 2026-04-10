from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from transit_planner.exports import (
    load_node_coordinates_csv,
    serialize_isochrone_row,
    write_isochrone_geojson,
    write_isochrone_summary_csv,
)
from transit_planner.graph import TransitGraph
from transit_planner.models import CostWeights, IsochroneRow, NodeRef, SearchParams
from transit_planner.polygonize import (
    build_isochrone_polygons,
    load_isochrone_points_geojson,
    write_isochrone_polygons_geojson,
)
from transit_planner.presets import preset_names, resolve_preset
from transit_planner.router import TransitRouter


st.set_page_config(
    page_title="Transit Planner UI",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background:
            radial-gradient(1400px 700px at 8% -8%, rgba(20, 84, 94, 0.35) 0%, transparent 58%),
            radial-gradient(1200px 760px at 96% 12%, rgba(120, 84, 20, 0.30) 0%, transparent 54%),
            linear-gradient(180deg, #0d1520 0%, #111a26 55%, #0b1320 100%) !important;
    }
    [data-testid="stMainBlockContainer"] {
        background: transparent !important;
    }
    [data-testid="stHeader"] {
        background: rgba(11, 17, 26, 0.82);
        backdrop-filter: blur(4px);
    }
    .hero {
        border-radius: 18px;
        background: linear-gradient(110deg, #0e7c86 0%, #1696a3 45%, #f59e0b 100%);
        padding: 26px 28px;
        color: #ffffff;
        box-shadow: 0 10px 26px rgba(11, 74, 80, 0.23);
        margin-bottom: 14px;
    }
    .hero h1 {
        margin: 0;
        font-size: 2rem;
        line-height: 1.1;
    }
    .hero p {
        margin: 8px 0 0 0;
        opacity: 0.92;
        font-size: 1rem;
    }
    .small-note {
        color: #9ca3af;
        font-size: 0.9rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <h1>Transit Planner Studio</h1>
  <p>Визуальный интерфейс для маршрутов, изохрон, полигонов и полного пайплайна без ручного ввода длинных CLI-команд.</p>
</div>
""",
    unsafe_allow_html=True,
)


def parse_time_s(raw: str) -> int:
    value = raw.strip()
    if value.isdigit():
        return int(value)
    parts = value.split(":")
    if len(parts) not in {2, 3}:
        raise ValueError(
            f"Некорректное время '{raw}'. Используйте секунды или HH:MM[:SS], например 07:30."
        )
    h = int(parts[0])
    m = int(parts[1])
    s = int(parts[2]) if len(parts) == 3 else 0
    if not (0 <= m <= 59 and 0 <= s <= 59):
        raise ValueError(f"Некорректное время '{raw}'. Минуты/секунды должны быть в [0, 59].")
    return h * 3600 + m * 60 + s


def parse_optional_time_s(raw: str) -> Optional[int]:
    value = raw.strip()
    if not value:
        return None
    return parse_time_s(value)


def parse_time_thresholds(raw: str | None) -> list[int]:
    if raw is None or raw.strip() == "":
        return [15 * 60, 30 * 60, 45 * 60, 60 * 60]
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        raise ValueError("Список порогов времени пуст.")
    return [parse_time_s(token) for token in tokens]


def format_time_s(value: int | None) -> str | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None

    total_s = int(round(numeric))
    if total_s < 0:
        return None

    days, rem = divmod(total_s, 24 * 3600)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    base = f"{h:02d}:{m:02d}:{s:02d}"
    return base if days == 0 else f"{days}d+{base}"


def parse_node(token: str) -> NodeRef:
    raw = token.strip().lower()
    if raw.startswith("stop:"):
        return NodeRef("stop", int(raw.split(":", 1)[1]))
    if raw.startswith("zone:"):
        return NodeRef("zone", int(raw.split(":", 1)[1]))
    if raw.startswith("s:"):
        return NodeRef("stop", int(raw.split(":", 1)[1]))
    if raw.startswith("z:"):
        return NodeRef("zone", int(raw.split(":", 1)[1]))
    if raw.startswith("s") and raw[1:].isdigit():
        return NodeRef("stop", int(raw[1:]))
    if raw.startswith("z") and raw[1:].isdigit():
        return NodeRef("zone", int(raw[1:]))
    raise ValueError(f"Неподдерживаемый формат узла: '{token}' (нужно stop:<id> или zone:<id>).")


def parse_nodes_list(raw: str) -> list[NodeRef]:
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        raise ValueError("Список узлов пуст.")
    return [parse_node(token) for token in tokens]


def default_data_path() -> str:
    preferred = Path.cwd() / "материалы" / "segments_test.csv"
    if preferred.exists():
        return str(preferred)
    candidates = list(Path.cwd().rglob("segments_*.csv"))
    if candidates:
        return str(candidates[0])
    any_csv = list(Path.cwd().rglob("*.csv"))
    return str(any_csv[0]) if any_csv else ""


def default_coords_path() -> str:
    preferred = Path.cwd() / "node_coords.csv"
    if preferred.exists():
        return str(preferred)
    template = Path.cwd() / "node_coords_template.csv"
    if template.exists():
        return str(template)
    return ""


@st.cache_resource(show_spinner=False)
def load_router(data_path: str) -> TransitRouter:
    graph = TransitGraph.from_csv(data_path)
    return TransitRouter(graph)


@st.cache_data(show_spinner=False)
def load_coordinates(coords_path: str) -> dict[str, tuple[float, float]]:
    return load_node_coordinates_csv(coords_path)


def build_params(
    window_start: str,
    window_end: str,
    max_transfers: int,
    max_travel_time: str,
    transfer_penalty: float,
    fare_per_boarding: float,
    allow_start_wait: bool,
    allow_final_wait: bool,
    max_start_wait: str,
    max_final_wait: str,
    waiting_weight: float,
    in_vehicle_weight: float,
    walking_weight: float,
    distance_weight: float,
    fare_weight: float,
) -> SearchParams:
    return SearchParams(
        window_start_s=parse_time_s(window_start),
        window_end_s=parse_time_s(window_end),
        max_transfers=max_transfers,
        max_travel_time_s=parse_optional_time_s(max_travel_time),
        transfer_penalty=transfer_penalty * 60.0,
        fare_per_boarding=fare_per_boarding,
        allow_start_wait=allow_start_wait,
        allow_final_wait=allow_final_wait,
        max_start_wait_s=parse_optional_time_s(max_start_wait),
        max_final_wait_s=parse_optional_time_s(max_final_wait),
        weights=CostWeights(
            waiting_time=waiting_weight,
            in_vehicle_time=in_vehicle_weight,
            walking_time=walking_weight,
            distance=distance_weight,
            fare=fare_weight,
        ),
    )


def sort_iso_rows(rows: list[IsochroneRow], sort_by: str) -> list[IsochroneRow]:
    if sort_by == "cost":
        return sorted(
            rows,
            key=lambda row: (
                not row.reachable,
                float("inf") if row.generalized_cost is None else row.generalized_cost,
                row.node.kind,
                row.node.id,
            ),
        )
    if sort_by == "time":
        return sorted(
            rows,
            key=lambda row: (
                not row.reachable,
                float("inf") if row.travel_time_s is None else row.travel_time_s,
                row.node.kind,
                row.node.id,
            ),
        )
    return sorted(rows, key=lambda row: (row.node.kind, row.node.id))


def filter_iso_rows(
    rows: list[IsochroneRow],
    include_unreachable: bool,
    reachable_within_s: Optional[int],
    max_generalized_cost: Optional[float],
) -> list[IsochroneRow]:
    out: list[IsochroneRow] = []
    for row in rows:
        if not row.reachable:
            if include_unreachable and reachable_within_s is None and max_generalized_cost is None:
                out.append(row)
            continue

        if reachable_within_s is not None:
            if row.travel_time_s is None or row.travel_time_s > reachable_within_s:
                continue
        if max_generalized_cost is not None:
            if row.generalized_cost is None or row.generalized_cost > max_generalized_cost:
                continue
        out.append(row)
    return out


def iso_rows_to_dataframe(rows: list[IsochroneRow]) -> pd.DataFrame:
    records = [serialize_isochrone_row(row, format_time_s) for row in rows]
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    split = df["node"].str.split(":", n=1, expand=True)
    df["node_kind"] = split[0]
    df["node_id"] = pd.to_numeric(split[1], errors="coerce").astype("Int64")
    return df


def render_path_charts(segment_df: pd.DataFrame, result) -> None:
    component_df = pd.DataFrame(
        {
            "Компонент": ["Ожидание", "В транспорте", "Пешком"],
            "Секунды": [result.wait_time_s, result.in_vehicle_time_s, result.walk_time_s],
        }
    )
    component_df = component_df[component_df["Секунды"] > 0]
    c1, c2 = st.columns(2)
    with c1:
        if not component_df.empty:
            pie = px.pie(
                component_df,
                names="Компонент",
                values="Секунды",
                hole=0.48,
                color_discrete_sequence=["#f59e0b", "#0ea5e9", "#10b981"],
                title="Структура времени поездки",
            )
            pie.update_layout(margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(pie, use_container_width=True)
    with c2:
        if not segment_df.empty:
            seg = segment_df.copy()
            seg["Шаг"] = range(1, len(seg) + 1)
            seg["Минуты"] = seg["travel_time_s"] / 60.0
            bar = px.bar(
                seg,
                x="Шаг",
                y="Минуты",
                color="mode",
                color_discrete_map={"walk": "#10b981", "transit": "#0ea5e9"},
                title="Длительность сегментов",
            )
            bar.update_layout(margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(bar, use_container_width=True)


def render_iso_charts(df_export: pd.DataFrame) -> None:
    if df_export.empty:
        st.info("Нет данных для визуализации.")
        return

    reachable_df = df_export[df_export["reachable"] == True].copy()  # noqa: E712
    if reachable_df.empty:
        st.info("Нет достижимых объектов при текущих фильтрах.")
        return

    reachable_df["travel_min"] = reachable_df["travel_time_s"] / 60.0

    c1, c2 = st.columns(2)
    with c1:
        hist = px.histogram(
            reachable_df,
            x="travel_min",
            nbins=30,
            color_discrete_sequence=["#0ea5e9"],
            title="Распределение времени поездки (мин)",
        )
        hist.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(hist, use_container_width=True)
    with c2:
        scatter = px.scatter(
            reachable_df,
            x="travel_min",
            y="generalized_cost",
            color="node_kind",
            color_discrete_map={"zone": "#f59e0b", "stop": "#0ea5e9"},
            title="Обобщенная стоимость vs время",
        )
        scatter.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(scatter, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        max_min = int(reachable_df["travel_min"].max()) if not reachable_df.empty else 0
        thresholds = list(range(5, max(5, max_min + 1), 5))
        cumulative = pd.DataFrame(
            {
                "Минуты": thresholds,
                "Достижимо объектов": [(reachable_df["travel_min"] <= m).sum() for m in thresholds],
            }
        )
        line = px.line(
            cumulative,
            x="Минуты",
            y="Достижимо объектов",
            markers=True,
            color_discrete_sequence=["#10b981"],
            title="Кумулятивная доступность",
        )
        line.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(line, use_container_width=True)
    with c4:
        kind_counts = (
            reachable_df.groupby("node_kind", as_index=False)
            .size()
            .rename(columns={"size": "count", "node_kind": "Тип узла"})
        )
        kind_counts["Тип узла"] = kind_counts["Тип узла"].map({"zone": "Районы", "stop": "Остановки"})
        bar = px.bar(
            kind_counts,
            x="Тип узла",
            y="count",
            color="Тип узла",
            color_discrete_map={"Районы": "#f59e0b", "Остановки": "#0ea5e9"},
            title="Достижимые объекты по типу",
        )
        bar.update_layout(showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(bar, use_container_width=True)


# Sidebar configuration
with st.sidebar:
    st.header("Настройки данных")
    data_path = st.text_input("CSV сегментов", value=default_data_path())
    coords_path = st.text_input("CSV координат (для карт/слоев)", value=default_coords_path())
    st.caption("Поддерживаются stop/zone ноды в форматах, описанных в README.")

    st.header("Общие параметры поиска")
    preset_name = st.selectbox("Профиль", options=["custom", *preset_names()], index=1)
    mode = st.selectbox("Режим", options=["depart", "arrive"], index=0)
    window_start = st.text_input("Окно: начало", value="07:00")
    window_end = st.text_input("Окно: конец", value="07:30")
    max_travel_time = st.text_input("Лимит времени поездки (опц.)", value="01:30")

    preset = resolve_preset(preset_name)
    with st.expander("Тонкая настройка критерия", expanded=False):
        max_transfers = st.number_input("Макс. пересадок", min_value=0, value=int(preset.max_transfers))
        transfer_penalty = st.number_input("Штраф за пересадку", min_value=0.0, value=float(preset.transfer_penalty))
        fare_per_boarding = st.number_input("Стоимость посадки (база)", min_value=0.0, value=float(preset.fare_per_boarding))
        waiting_weight = st.number_input("Вес ожидания", min_value=0.0, value=float(preset.weights.waiting_time))
        in_vehicle_weight = st.number_input("Вес времени в транспорте", min_value=0.0, value=float(preset.weights.in_vehicle_time))
        walking_weight = st.number_input("Вес пешего времени", min_value=0.0, value=float(preset.weights.walking_time))
        distance_weight = st.number_input("Вес расстояния", min_value=0.0, value=float(preset.weights.distance))
        fare_weight = st.number_input("Вес стоимости", min_value=0.0, value=float(preset.weights.fare))
        allow_start_wait = st.checkbox("Разрешать стартовое ожидание", value=bool(preset.allow_start_wait))
        allow_final_wait = st.checkbox("Разрешать финальное ожидание", value=bool(preset.allow_final_wait))
        max_start_wait = st.text_input("Макс. стартовое ожидание (опц.)", value="")
        max_final_wait = st.text_input("Макс. финальное ожидание (опц.)", value="")


tabs = st.tabs(["Маршрут", "Изохроны", "Пайплайн", "Полигоны", "Справка"])


with tabs[0]:
    st.subheader("Кратчайший путь")
    with st.form("path_form"):
        c1, c2 = st.columns(2)
        with c1:
            origin_raw = st.text_input("Откуда", value="zone:3")
        with c2:
            destination_raw = st.text_input("Куда", value="zone:20")
        submitted = st.form_submit_button("Найти маршрут", use_container_width=True)

    if submitted:
        try:
            router = load_router(data_path)
            params = build_params(
                window_start=window_start,
                window_end=window_end,
                max_transfers=int(max_transfers),
                max_travel_time=max_travel_time,
                transfer_penalty=float(transfer_penalty),
                fare_per_boarding=float(fare_per_boarding),
                allow_start_wait=bool(allow_start_wait),
                allow_final_wait=bool(allow_final_wait),
                max_start_wait=max_start_wait,
                max_final_wait=max_final_wait,
                waiting_weight=float(waiting_weight),
                in_vehicle_weight=float(in_vehicle_weight),
                walking_weight=float(walking_weight),
                distance_weight=float(distance_weight),
                fare_weight=float(fare_weight),
            )
            origin = parse_node(origin_raw)
            destination = parse_node(destination_raw)
            result = router.shortest_path(origin, destination, params=params, mode=mode)
            if result is None:
                st.warning("Маршрут не найден при текущих ограничениях.")
            else:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Обобщенная стоимость", f"{result.generalized_cost:.2f}")
                m2.metric("Время в пути", format_time_s(result.travel_time_s))
                m3.metric("Пересадки", str(result.transfers))
                m4.metric("Дистанция", f"{result.distance_km:.2f} км")

                m5, m6, m7, m8 = st.columns(4)
                m5.metric("Отправление", format_time_s(result.departure_time_s) or "—")
                m6.metric("Прибытие", format_time_s(result.arrival_time_s))
                m7.metric("Ожидание", format_time_s(result.wait_time_s))
                m8.metric("В транспорте", format_time_s(result.in_vehicle_time_s))

                segment_df = pd.DataFrame(router.segment_dicts(result.segment_ids))
                if not segment_df.empty:
                    segment_df["step"] = range(1, len(segment_df) + 1)
                    segment_df["dep_hms"] = segment_df["dep_s"].apply(format_time_s)
                    segment_df["arr_hms"] = segment_df["arr_s"].apply(format_time_s)
                    segment_df["duration_hms"] = segment_df["travel_time_s"].apply(format_time_s)
                    st.dataframe(
                        segment_df[
                            [
                                "step",
                                "mode",
                                "line_id",
                                "from",
                                "to",
                                "duration_hms",
                                "dep_hms",
                                "arr_hms",
                                "length_km",
                            ]
                        ],
                        use_container_width=True,
                    )
                render_path_charts(segment_df, result)
        except Exception as exc:
            st.error(f"Ошибка расчета маршрута: {exc}")


with tabs[1]:
    st.subheader("Изохроны и аналитика доступности")
    with st.form("iso_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            seeds_raw = st.text_input("Опорные узлы (через запятую)", value="zone:3")
        with c2:
            sort_by = st.selectbox("Сортировка", options=["node", "cost", "time"], index=0)
        with c3:
            include_unreachable = st.checkbox("Включать недостижимые", value=False)

        c4, c5 = st.columns(2)
        with c4:
            reachable_within_raw = st.text_input("Фильтр: достижимо за (опц.)", value="01:00")
        with c5:
            max_cost_raw = st.text_input("Фильтр: max generalized cost (опц.)", value="")

        submit_iso = st.form_submit_button("Посчитать изохроны", use_container_width=True)

    if submit_iso:
        try:
            router = load_router(data_path)
            params = build_params(
                window_start=window_start,
                window_end=window_end,
                max_transfers=int(max_transfers),
                max_travel_time=max_travel_time,
                transfer_penalty=float(transfer_penalty),
                fare_per_boarding=float(fare_per_boarding),
                allow_start_wait=bool(allow_start_wait),
                allow_final_wait=bool(allow_final_wait),
                max_start_wait=max_start_wait,
                max_final_wait=max_final_wait,
                waiting_weight=float(waiting_weight),
                in_vehicle_weight=float(in_vehicle_weight),
                walking_weight=float(walking_weight),
                distance_weight=float(distance_weight),
                fare_weight=float(fare_weight),
            )
            seeds = parse_nodes_list(seeds_raw)
            rows_dict = router.isochrone(seeds=seeds, params=params, mode=mode)
            sorted_rows = sort_iso_rows(list(rows_dict.values()), sort_by=sort_by)
            reachable_within_s = parse_optional_time_s(reachable_within_raw)
            max_cost = float(max_cost_raw) if max_cost_raw.strip() else None
            export_rows = filter_iso_rows(
                rows=sorted_rows,
                include_unreachable=include_unreachable,
                reachable_within_s=reachable_within_s,
                max_generalized_cost=max_cost,
            )

            reachable_total = sum(1 for row in sorted_rows if row.reachable)
            e1, e2, e3 = st.columns(3)
            e1.metric("Всего объектов", str(len(sorted_rows)))
            e2.metric("Достижимых", str(reachable_total))
            e3.metric("В выгрузке", str(len(export_rows)))

            df_export = iso_rows_to_dataframe(export_rows)
            render_iso_charts(df_export)

            if not df_export.empty:
                st.dataframe(df_export, use_container_width=True, hide_index=True)

            if coords_path.strip():
                try:
                    coordinates = load_coordinates(coords_path)
                    if not df_export.empty:
                        mapped = df_export.copy()
                        mapped["coord"] = mapped["node"].map(coordinates)
                        mapped = mapped[mapped["coord"].notna()].copy()
                        if not mapped.empty:
                            mapped["lon"] = mapped["coord"].apply(lambda x: x[0])
                            mapped["lat"] = mapped["coord"].apply(lambda x: x[1])
                            st.map(mapped[["lat", "lon"]])
                        else:
                            st.info("Карта не построена: нет совпадающих координат для отфильтрованных узлов.")
                except Exception as exc:
                    st.warning(f"Не удалось построить карту: {exc}")
        except Exception as exc:
            st.error(f"Ошибка расчета изохрон: {exc}")


with tabs[2]:
    st.subheader("Полный пайплайн: точки + summary + полигоны")
    with st.form("pipeline_form"):
        p1, p2 = st.columns(2)
        with p1:
            pipeline_seeds_raw = st.text_input("Опорные узлы", value="zone:3")
            out_dir_raw = st.text_input("Папка вывода", value="outputs")
            out_prefix_raw = st.text_input("Префикс файлов", value="iso_layer")
        with p2:
            reachable_within_pipe = st.text_input("Фильтр reachable-within", value="01:00")
            max_cost_pipe = st.text_input("Фильтр max cost", value="")
            summary_thresholds_raw = st.text_input("Пороги summary", value="00:10,00:20,00:30,01:00")
            polygon_thresholds_raw = st.text_input("Пороги полигонов", value="00:10,00:20,00:30,00:45,01:00")

        p3, p4, p5 = st.columns(3)
        with p3:
            poly_method = st.selectbox("Метод полигонов", options=["concave", "convex"], index=0)
        with p4:
            concave_k = st.number_input("concave k", min_value=3, value=4, step=1)
        with p5:
            cluster_dist = st.number_input("cluster-link-distance (m)", min_value=100.0, value=1200.0, step=100.0)
        min_points = st.number_input("min-points", min_value=3, value=3, step=1)
        strict_coords = st.checkbox("Падать при отсутствии координат", value=False)

        run_pipeline = st.form_submit_button("Запустить пайплайн", use_container_width=True)

    if run_pipeline:
        try:
            if not coords_path.strip():
                st.error("Нужно заполнить путь к CSV координат в боковой панели.")
            else:
                router = load_router(data_path)
                params = build_params(
                    window_start=window_start,
                    window_end=window_end,
                    max_transfers=int(max_transfers),
                    max_travel_time=max_travel_time,
                    transfer_penalty=float(transfer_penalty),
                    fare_per_boarding=float(fare_per_boarding),
                    allow_start_wait=bool(allow_start_wait),
                    allow_final_wait=bool(allow_final_wait),
                    max_start_wait=max_start_wait,
                    max_final_wait=max_final_wait,
                    waiting_weight=float(waiting_weight),
                    in_vehicle_weight=float(in_vehicle_weight),
                    walking_weight=float(walking_weight),
                    distance_weight=float(distance_weight),
                    fare_weight=float(fare_weight),
                )
                rows_dict = router.isochrone(
                    seeds=parse_nodes_list(pipeline_seeds_raw),
                    params=params,
                    mode=mode,
                )
                sorted_rows = sort_iso_rows(list(rows_dict.values()), sort_by="node")
                export_rows = filter_iso_rows(
                    rows=sorted_rows,
                    include_unreachable=False,
                    reachable_within_s=parse_optional_time_s(reachable_within_pipe),
                    max_generalized_cost=float(max_cost_pipe) if max_cost_pipe.strip() else None,
                )

                out_dir = Path(out_dir_raw)
                out_dir.mkdir(parents=True, exist_ok=True)
                points_output = out_dir / f"{out_prefix_raw}_points.geojson"
                summary_output = out_dir / f"{out_prefix_raw}_summary.csv"
                polygons_output = out_dir / f"{out_prefix_raw}_polygons.geojson"

                coordinates = load_coordinates(coords_path)
                points_summary = write_isochrone_geojson(
                    rows=export_rows,
                    coordinates=coordinates,
                    output_path=points_output,
                    format_time_s=format_time_s,
                    fail_on_missing_coordinates=strict_coords,
                )
                summary_payload = write_isochrone_summary_csv(
                    rows={"all": sorted_rows, "exported": export_rows},
                    output_path=summary_output,
                    thresholds_s=parse_time_thresholds(summary_thresholds_raw),
                    format_time_s=format_time_s,
                )
                points = load_isochrone_points_geojson(points_output)
                polygons_payload, polygons_summary = build_isochrone_polygons(
                    points=points,
                    thresholds_s=parse_time_thresholds(polygon_thresholds_raw),
                    cluster_link_distance_m=float(cluster_dist),
                    min_points=int(min_points),
                    method=poly_method,
                    concave_k=int(concave_k),
                )
                write_isochrone_polygons_geojson(polygons_payload, polygons_output)

                st.success("Пайплайн завершен.")
                q1, q2, q3, q4 = st.columns(4)
                q1.metric("Точек в GeoJSON", str(points_summary["features_total"]))
                q2.metric("Без координат", str(points_summary["missing_coordinates_total"]))
                q3.metric("Строк summary", str(len(summary_payload)))
                q4.metric("Полигонов", str(polygons_summary["polygons_total"]))

                st.code(
                    f"Points:   {points_output}\nSummary:  {summary_output}\nPolygons: {polygons_output}",
                    language="text",
                )

                with st.expander("Предпросмотр summary"):
                    st.dataframe(pd.DataFrame(summary_payload), use_container_width=True)

                with st.expander("Скачать результаты", expanded=True):
                    st.download_button(
                        "Скачать points.geojson",
                        data=points_output.read_bytes(),
                        file_name=points_output.name,
                        mime="application/geo+json",
                    )
                    st.download_button(
                        "Скачать summary.csv",
                        data=summary_output.read_bytes(),
                        file_name=summary_output.name,
                        mime="text/csv",
                    )
                    st.download_button(
                        "Скачать polygons.geojson",
                        data=polygons_output.read_bytes(),
                        file_name=polygons_output.name,
                        mime="application/geo+json",
                    )
        except Exception as exc:
            st.error(f"Ошибка пайплайна: {exc}")


with tabs[3]:
    st.subheader("Отдельная полигонализация из points GeoJSON")
    with st.form("poly_form"):
        g1, g2 = st.columns(2)
        with g1:
            points_geojson_path = st.text_input("Файл points.geojson", value="outputs/iso_layer_points.geojson")
            polygons_geojson_out = st.text_input("Выход polygons.geojson", value="outputs/iso_layer_polygons.geojson")
        with g2:
            thresholds_poly_raw = st.text_input("Пороги", value="00:10,00:20,00:30,00:45,01:00")
            method_poly = st.selectbox("Метод", options=["concave", "convex"], index=0, key="poly_method_tab")
            concave_k_tab = st.number_input("concave k", min_value=3, value=4, step=1, key="poly_k_tab")
            cluster_tab = st.number_input("cluster distance (m)", min_value=100.0, value=1200.0, step=100.0, key="poly_dist_tab")
            min_points_tab = st.number_input("min points", min_value=3, value=3, step=1, key="poly_min_tab")
        run_poly = st.form_submit_button("Построить полигоны", use_container_width=True)

    if run_poly:
        try:
            points = load_isochrone_points_geojson(points_geojson_path)
            payload, summary = build_isochrone_polygons(
                points=points,
                thresholds_s=parse_time_thresholds(thresholds_poly_raw),
                cluster_link_distance_m=float(cluster_tab),
                min_points=int(min_points_tab),
                method=method_poly,
                concave_k=int(concave_k_tab),
            )
            out_path = Path(polygons_geojson_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_isochrone_polygons_geojson(payload, out_path)

            st.success(f"Готово: {out_path}")
            s1, s2, s3 = st.columns(3)
            s1.metric("Точек", str(summary["points_total"]))
            s2.metric("Порогов", str(summary["thresholds_total"]))
            s3.metric("Полигонов", str(summary["polygons_total"]))
            st.json(summary)
        except Exception as exc:
            st.error(f"Ошибка полигонализации: {exc}")


with tabs[4]:
    st.subheader("Превью загруженных данных")
 
    st.caption("CSV сегментов")
    if data_path.strip():
        try:
            df_preview = pd.read_csv(data_path, nrows=20)
            st.dataframe(df_preview, use_container_width=True, hide_index=True)
            st.caption(f"Показаны первые 20 строк · путь: {data_path}")
        except Exception as exc:
            st.warning(f"Не удалось прочитать CSV сегментов: {exc}")
    else:
        st.info("Укажите путь к CSV сегментов в боковой панели.")
 
    if coords_path.strip():
        st.caption("CSV координат")
        try:
            df_coords_preview = pd.read_csv(coords_path, nrows=20)
            st.dataframe(df_coords_preview, use_container_width=True, hide_index=True)
            st.caption(f"Показаны первые 20 строк · путь: {coords_path}")
        except Exception as exc:
            st.warning(f"Не удалось прочитать CSV координат: {exc}")
