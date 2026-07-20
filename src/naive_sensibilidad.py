import math
from typing import List, Tuple

from instancia import Instance, State, Action


# Calcula el costo de privación esperado si el nodo no recibe agua
# durante el horizonte restante del día.
def _depr_if_unserved(
    instance: Instance,
    state: State,
    node_idx: int,
    horizon_sec: float
) -> float:

    alpha = float(instance.deprivation_param1 or 0.0)
    beta = float(instance.deprivation_param2 or 0.0)

    persons = float(state.demand_persons_today[node_idx])
    inv = float(state.F_i_t[node_idx])
    rate = float(state.consume_rate_Lps[node_idx])

    if persons <= 0 or alpha == 0.0 or horizon_sec <= 0.0:
        return 0.0

    if rate <= 1e-12:
        return 0.0

    # Tiempo estimado hasta agotar el inventario y horizonte disponible.
    t_to_zero_sec = 0.0 if inv <= 1e-9 else inv / rate
    t_to_zero_h = t_to_zero_sec / 3600.0
    horizon_h = horizon_sec / 3600.0

    # No existe privación si el inventario cubre todo el horizonte.
    if t_to_zero_h >= horizon_h - 1e-12:
        return 0.0

    # Duración de la privación desde el quiebre de inventario.
    D_h = max(0.0, horizon_h - t_to_zero_h)

    if abs(beta) < 1e-12:
        return persons * alpha * D_h
    else:
        return (
            persons
            * (alpha / beta)
            * (math.exp(beta * D_h) - 1.0)
        )


# Ordena los nodos según el costo de privación esperado.
def _urgencies_by_deprivation(
    instance: Instance,
    state: State
) -> List[Tuple[float, int, int]]:

    horizon_sec = max(
        0.0,
        instance.day_seconds - state.t_sec
    )

    arr = []

    for i, dn in enumerate(instance.demand_nodes):

        u = _depr_if_unserved(
            instance,
            state,
            i,
            horizon_sec
        )

        if u > 1e-12:
            arr.append((u, dn.id, i))

    # Prioriza los nodos con mayor costo de privación.
    arr.sort(
        reverse=True,
        key=lambda x: x[0]
    )

    return arr


# ============================================================
# POLÍTICA NAIVE CON UMBRAL DE RECARGA PARAMETRIZABLE
# ============================================================

def naive_policy_actions(
    state: State,
    max_vehicles=None,
    per_vehicle_max_stops: int = 5,
    reload_threshold_pct: float = 0.25
) -> List[Action]:

    acts: List[Action] = []

    # Obtiene la lista global de nodos ordenada por urgencia.
    D = _urgencies_by_deprivation(
        state.instance,
        state
    )

    if not D:
        return acts

    V = len(state.instance.vehicles)

    vmax = (
        V
        if max_vehicles is None
        else min(V, max_vehicles)
    )

    ptr = 0
    assigned_nodes = set()

    # Construye un plan para cada vehículo disponible.
    for v_id in range(vmax):

        capacity = float(
            state.instance.vehicles[v_id].capacity
        )

        qavail = float(
            state.Q_v_t[v_id]
        )

        # Volumen mínimo antes de insertar una recarga.
        reload_threshold = (
            reload_threshold_pct * capacity
        )

        # ----------------------------------------------------
        # REGLA DE RECARGA PARAMETRIZADA
        # ----------------------------------------------------

        if qavail <= reload_threshold:
            acts.append(
                Action.insert_reload(v_id)
            )

            # Se asume que el vehículo recarga antes de atender.
            qavail = capacity

        stops_added = 0

        while (
            stops_added < per_vehicle_max_stops
            and ptr < len(D)
            and qavail > 1.0
        ):

            _, node_id, idx = D[ptr]

            # Evita asignar el mismo nodo a más de un vehículo.
            if node_id in assigned_nodes:
                ptr += 1
                continue

            # Volumen necesario para completar la capacidad del nodo.
            need = (
                state.instance.demand_nodes[idx].capacity
                - state.F_i_t[idx]
            )

            deliver = int(
                round(
                    max(
                        0.0,
                        min(qavail, need)
                    )
                )
            )

            if deliver <= 0:
                ptr += 1
                continue

            acts.append(
                Action.add_stop(
                    v_id,
                    int(node_id),
                    deliver
                )
            )

            assigned_nodes.add(node_id)

            qavail -= deliver
            stops_added += 1
            ptr += 1

    return acts


