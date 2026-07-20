# cluster_sensibilidad

import math
from typing import List, Tuple, Dict

from instancia import Instance, State, Action
from naive_sensibilidad import _depr_if_unserved


# Obtiene el distrito asociado a un nodo de demanda.
def _district_of_dn(dn) -> int:
    return int(round(float(dn.district)))

# Agrupa los índices de los nodos de demanda por distrito.
def _idxs_by_district(instance: Instance) -> Dict[int, List[int]]:
    buckets: Dict[int, List[int]] = {}
    for i, dn in enumerate(instance.demand_nodes):
        d = _district_of_dn(dn)
        buckets.setdefault(d, []).append(i)
    return buckets



# ============================================================
# URGENCIAS SOLO PARA UN SUBCONJUNTO DE NODOS
# ============================================================

def _urgencies_by_deprivation_for_indices(
    instance: Instance,
    state: State,
    idxs: List[int]
) -> List[Tuple[float, int, int]]:

    horizon_sec = max(0.0, instance.day_seconds - state.t_sec)
    arr = []
    for i in idxs:
        dn = instance.demand_nodes[i]
        u = _depr_if_unserved(instance, state, i, horizon_sec)
        if u > 1e-12:
            arr.append((u, dn.id, i))

    # Ordena los nodos desde la mayor urgencia.
    arr.sort(reverse=True, key=lambda x: x[0])
    return arr

# ============================================================
# POLÍTICA CLUSTERIZADA CON UMBRAL DE RECARGA PARAMETRIZABLE
# ============================================================

def cluster_policy_actions(
    state: State,
    per_vehicle_max_stops: int = 15,
    reload_threshold_pct: float = 0.25
) -> List[Action]:


    instance = state.instance
    acts: List[Action] = []
    V = len(instance.vehicles)

    # Preprocesamiento de distritos y nodos asignados
    idxs_by_dist = _idxs_by_district(instance)    
    districts = sorted(idxs_by_dist.keys())         
    assigned_nodes_global = set()       

    # Asigna un vehículo a cada distrito
    for v_id, d in enumerate(districts):

        # ----------------------------------------------------
        # INVENTARIO Y UMBRAL DE RECARGA
        # ----------------------------------------------------
        capacity = float(instance.vehicles[v_id].capacity)
        qavail = float(state.Q_v_t[v_id])
        reload_threshold = reload_threshold_pct * capacity

        # Inserta una recarga cuando el inventario está bajo el umbral
        if qavail <= reload_threshold:
            acts.append(Action.insert_reload(v_id))
            qavail = capacity

        # ----------------------------------------------------
        # NODOS DEL DISTRITO ASIGNADO
        # ----------------------------------------------------
        idxs = idxs_by_dist.get(d, [])

        # Calcula las urgencias únicamente dentro del distrito
        D = _urgencies_by_deprivation_for_indices(instance, state, idxs)

        stops_added = 0
        ptr = 0
        while (
            stops_added < per_vehicle_max_stops
            and ptr < len(D)
            and qavail > 1.0
        ):
        
            _, node_id, idx = D[ptr]

            if node_id in assigned_nodes_global:
                ptr += 1
                continue

            need = instance.demand_nodes[idx].capacity - state.F_i_t[idx]
            deliver = int(round(max(0.0, min(qavail, need))))
            if deliver <= 0:
                ptr += 1
                continue

            acts.append(Action.add_stop(v_id, int(node_id), deliver))
            assigned_nodes_global.add(node_id)

            qavail -= deliver
            stops_added += 1
            ptr += 1

        # Indica si el vehículo terminó de revisar su distrito.
        finished_district = (ptr >= len(D))

        # ----------------------------------------------------
        # AYUDA A OTROS DISTRITOS
        # ----------------------------------------------------

        # Un vehículo con inventario disponible puede atender
        # nodos urgentes ubicados fuera de su distrito.
        if qavail > 0.2 * capacity and finished_district:

            all_idxs = list(range(len(instance.demand_nodes)))
            D_global = _urgencies_by_deprivation_for_indices(instance, state, all_idxs)

            ptr2 = 0
            while (
                stops_added < per_vehicle_max_stops
                and ptr2 < len(D_global)
                and qavail > 0.2 * capacity
            ):
                _, node_id, idx = D_global[ptr2]

                # Evita asignar un nodo a más de un vehículo.
                if node_id in assigned_nodes_global:
                    ptr2 += 1
                    continue

                # Evita volver a revisar nodos de su propio distrito.
                if idx in idxs:
                    ptr2 += 1
                    continue

                need = instance.demand_nodes[idx].capacity - state.F_i_t[idx]
                deliver = int(round(max(0.0, min(qavail, need))))

                if deliver <= 0:
                    ptr2 += 1
                    continue

                acts.append(Action.add_stop(v_id, int(node_id), deliver))
                assigned_nodes_global.add(node_id)

                qavail -= deliver
                stops_added += 1
                ptr2 += 1

    return acts
