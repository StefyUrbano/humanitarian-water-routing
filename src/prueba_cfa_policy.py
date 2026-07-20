import math
from typing import List, Tuple

import pulp

from instancia import Instance, State, Action
from naive_policy import _depr_if_unserved


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================
# Calcula la urgencia de todos los nodos de demanda
def _urgencies(
    instance: Instance,
    state: State,
    horizon_sec: float
) -> List[Tuple[float, int, int]]:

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

    arr.sort(reverse=True, key=lambda x: x[0])

    return arr

# Retorna los K nodos más urgentes
def _topK_candidates(
    instance: Instance,
    state: State,
    K: int,
    horizon_sec: float
) -> List[int]:

    U = _urgencies(
        instance,
        state,
        horizon_sec
    )

    return [idx for _, _, idx in U[:K]]


# ============================================================
# CFA EVENT-DRIVEN
# ============================================================

def cfa_policy_actions_event(
    state: State,

    # Número de candidatos considerados por el modelo.
    K_candidates: int = 41,

    # Tiempo máximo permitido para el solver.
    time_limit_sec: int = 10,

    # Pesos inicialesde la función de beneficio CFA.
    phi_1: float = 1.0,
    phi_2: float = 0.1,

) -> List[Action]:

    instance = state.instance

    V = len(instance.vehicles)

    depot_id = instance.depot.id

    # ========================================================
    # Horizonte de decisión
    # ========================================================

    horizon_sec = max(
        0.0,
        instance.day_seconds - state.t_sec
    )

    # ========================================================
    # Top-K candidatos
    # ========================================================

    cand_idxs = _topK_candidates(
        instance,
        state,
        K_candidates,
        horizon_sec
    )

    cand_node_ids = [
        instance.demand_nodes[idx].id
        for idx in cand_idxs
    ]

    if len(cand_idxs) == 0:
        return []

    # ========================================================
    # Beneficio CFA
    # ========================================================

    depr_cost = {}
    need_by_idx = {}
    benefit_per_liter = {}

    for idx in cand_idxs:

        dn = instance.demand_nodes[idx]

        depr = _depr_if_unserved(
            instance,
            state,
            idx,
            horizon_sec
        )

        need = max(
            0.0,
            dn.capacity - state.F_i_t[idx]
        )

        depr_cost[idx] = depr
        need_by_idx[idx] = need

        # beneficio marginal
        if need > 1e-9 and depr > 1e-12:

            benefit_per_liter[idx] = (
                phi_1 * (depr / need)
                + phi_2 * depr
            )

        else:
            benefit_per_liter[idx] = 0.0

    # ========================================================
    # Nodos posibles
    # ========================================================

    node_ids = [depot_id] + cand_node_ids

    # ========================================================
    # MODELO MIP
    # ========================================================

    model = pulp.LpProblem(
        "CFA_EVENT",
        pulp.LpMinimize
    )

    # ========================================================
    # VARIABLES DE DECISIÓN
    # ========================================================

    # x[v,i] = 1 si vehículo v va al nodo i
    x = pulp.LpVariable.dicts(
        "x",
        (
            (v, i)
            for v in range(V)
            for i in node_ids
        ),
        lowBound=0,
        upBound=1,
        cat="Binary",
    )

    # ========================================================
    # RESTRICCIONES
    # ========================================================

    # Cada vehículo debe seleccionar exactamente un destino
    for v in range(V):

        model += (
            pulp.lpSum(
                x[v, i]
                for i in node_ids
            ) == 1
        )

    # Cada nodo de demanda puede ser atendido por, a lo más, un vehículo
    for node_id in cand_node_ids:

        model += (
            pulp.lpSum(
                x[v, node_id]
                for v in range(V)
            ) <= 1
        )

    # Elimina asignaciones donde el vehículo no puede entregar agua
    for v in range(V):

        qavail = float(state.Q_v_t[v])

        for node_id in cand_node_ids:

            idx = instance.idx_dn_by_id[node_id]

            need = max(
                0.0,
                instance.demand_nodes[idx].capacity
                - state.F_i_t[idx]
            )

            deliverable = min(
                qavail,
                need
            )

            # si no puede entregar nada
            if deliverable <= 1e-9:

                model += x[v, node_id] == 0

    # ========================================================
    # FUNCIÓN OBJETIVO
    # ========================================================

    objective_terms = []
    # Maximiza el beneficio esperado de las asignaciones
    for v in range(V):

        qavail = float(state.Q_v_t[v])

        for node_id in cand_node_ids:

            idx = instance.idx_dn_by_id[node_id]

            need = need_by_idx[idx]

            deliverable = min(
                qavail,
                need
            )

            score = (
                benefit_per_liter[idx]
                * deliverable
            )

            objective_terms.append(
                score * x[v, node_id]
            )

    model += -pulp.lpSum(objective_terms)

    # ========================================================
    # SOLVER
    # ========================================================

    solver = pulp.PULP_CBC_CMD(
        msg=False,
        timeLimit=time_limit_sec,
    )

    model.solve(solver)

    # ========================================================
    # ACCIONES
    # ========================================================

    actions: List[Action] = []

    if pulp.LpStatus[model.status] not in {
        "Optimal",
        "Not Solved",
    }:

        return actions
    
    # Convierte la solución del MIP en acciones ejecutables
    for v in range(V):

        chosen = None

        for i in node_ids:

            xv = pulp.value(x[v, i])

            if xv is not None and xv > 0.5:

                chosen = i
                break

        if chosen is None:
            continue

        # El vehículo se dirige al depósito para recargar
        if chosen == depot_id:

            actions.append(
                Action.insert_reload(v)
            )

        # El vehículo abastece un nodo de demanda
        else:

            idx = instance.idx_dn_by_id[chosen]

            need = max(
                0.0,
                instance.demand_nodes[idx].capacity
                - state.F_i_t[idx]
            )

            qv = min(
                float(state.Q_v_t[v]),
                need
            )

            qv = int(round(qv))

            if qv > 0:

                actions.append(
                    Action.add_stop(
                        v,
                        int(chosen),
                        qv
                    )
                )
    return actions


# ============================================================
# Dijkstra
# ============================================================
# Accede al algoritmo de caminos mínimos del entorno cuando está disponible
def instance_env_dijkstra(
    instance: Instance,
    state: State,
    src: int,
    dst: int
):

    env = getattr(state, "_env", None)

    if env is not None:
        return env._dijkstra(src, dst)

    else:
        return None, float("inf")