from copy import deepcopy
from typing import Callable, Union, List, Tuple, Optional

import numpy as np
import os 
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

from instancia import WaterVRPEnv, State, Action
from naive_sensibilidad import naive_policy_actions, _urgencies_by_deprivation
from cluster_sensibilidad import cluster_policy_actions, _idxs_by_district, _urgencies_by_deprivation_for_indices


# ==========================================================
# CONFIGURACIÓN GENERAL DEL ROLLOUT
# ==========================================================

BASE_POLICY_NAME = "naive"      
N_ROLLOUTS = 5                   
ROLLOUT_MAX_DAYS = None          
DEBUG_ROLLOUT = False            
BaseActionType = Union[Action, List[Action]]

_ROLLOUT_RNG = np.random.default_rng(2025)

# Retorna la función correspondiente a la política base
def _get_base_policy_fn(name: str) -> Callable[[State], BaseActionType]:
    name = name.lower()
    if name == "naive":
        return naive_policy_actions
    elif name == "cluster":
        return cluster_policy_actions
    else:
        raise ValueError(f"Base policy desconocida: {name}")
    
# Convierte una acción individual o nula en una lista de acciones
def _as_action_list(a: Optional[BaseActionType]) -> List[Action]:
    if a is None:
        return []
    if isinstance(a, list):
        return a
    return [a]

# Agrupa las acciones según el vehículo al que pertenecen
def _split_actions_by_vehicle(actions: List[Action], num_vehicles: int) -> dict[int, List[Action]]:
    per_v: dict[int, List[Action]] = {v: [] for v in range(num_vehicles)}
    for act in actions:
        if not getattr(act, "ops", None):
            continue
        v = act.ops[0].veh_id
        if 0 <= v < num_vehicles:
            per_v[v].append(act)
    return per_v

# Genera una copia independiente del entorno para las simulaciones rollout
def _clone_env(env: WaterVRPEnv) -> WaterVRPEnv:
    instance = env.instance
    T_days = env.state.T_days
    workday_hours = env.state.workday_seconds / 3600.0
    sim_env = WaterVRPEnv(instance, T_days=T_days, workday_hours=workday_hours, seed=123)
    
    # Evitar que deepcopy copie referencias pesadas al env
    tmp = getattr(env.state, "_env", None)
    env.state._env = None
    sim_env.state = deepcopy(env.state)
    env.state._env = tmp

    sim_env.state._env = sim_env
    sim_env.history = []
    sim_env._cur_day_entry = None
    sim_env._reset_deprivation_day()
    return sim_env

# Simula una acción candidata y continúa con la política base
def _simulate_with_base_policy(
    env: WaterVRPEnv,
    first_action: BaseActionType,
    base_policy_fn: Callable[[State], BaseActionType],
    max_days: Optional[int] = None,
    rng_seed: Optional[int] = None,
) -> float:
    sim_env = _clone_env(env)

    if rng_seed is not None:
        np.random.seed(int(rng_seed))

    total_cost = 0.0
    done = False
    steps = 0

    if max_days is None:
        max_days = sim_env.state.T_days - sim_env.state.day + 1

    # 1) aplicar acción candidata
    _, reward, done, info = sim_env.step(first_action)
    day_cost = info.get("day_cost", -reward)
    total_cost += float(day_cost)
    steps += 1

    # 2) seguir con política base
    while not done and steps < max_days:
        base_action = base_policy_fn(sim_env.state)
        _, reward, done, info = sim_env.step(base_action)
        day_cost = info.get("day_cost", -reward)
        total_cost += float(day_cost)
        steps += 1

    return float(total_cost)

# Identifica el vehículo con menor tiempo de viaje hacia un nodo
def _closest_vehicle_to_node(env: WaterVRPEnv, node_id: int) -> Optional[int]:
    state = env.state
    instance = env.instance

    best_v = None
    best_tt = float("inf")

    for v_id in range(len(instance.vehicles)):
        cur = int(state.eta_v_t[v_id])  # nodo donde está el vehículo v_id
        _, tt = env._dijkstra(cur, int(node_id))
        if tt is None or tt == float("inf"):
            continue
        if tt < best_tt:
            best_tt = tt
            best_v = v_id

    return best_v

# Retorna los k vehículos más cercanos a un nodo
def _top_k_closest_vehicles(env: WaterVRPEnv, node_id: int, k: int = 2) -> List[int]:
    state = env.state
    instance = env.instance

    distances: List[Tuple[float, int]] = []
    for v_id in range(len(instance.vehicles)):
        cur = int(state.eta_v_t[v_id])
        _, tt = env._dijkstra(cur, int(node_id))
        if tt is None or tt == float("inf"):
            continue
        distances.append((float(tt), v_id))

    distances.sort(key=lambda x: x[0])
    return [v for _, v in distances[:k]]

# Identifica los vehículos que ya atienden un nodo en el plan base
def _vehicles_serving_node_in_plan(base_action: BaseActionType, node_id: int) -> List[int]:
    acts = _as_action_list(base_action)
    vehs: set[int] = set()

    for act in acts:
        for op in getattr(act, "ops", []):
            if getattr(op, "node_id", None) == node_id:
                v_id = getattr(op, "veh_id", None)
                if v_id is not None:
                    vehs.add(int(v_id))

    return sorted(vehs)

# Convierte el diccionario de acciones por vehículo en una sola lista
def _flatten_action_dict(per_v_actions: dict[int, List[Action]], num_vehicles: int) -> List[Action]:
    flat: List[Action] = []
    for v_id in range(num_vehicles):
        flat.extend(per_v_actions.get(v_id, []))
    return flat

# Obtiene los identificadores de los nodos incluidos en una lista de acciones
def _node_ids_in_actions(actions: List[Action]) -> set[int]:
    out: set[int] = set()
    for act in actions:
        for op in getattr(act, "ops", []):
            node_id = getattr(op, "node_id", None)
            if node_id is not None:
                out.add(int(node_id))
    return out

# Verifica si una ruta ya contiene un nodo determinado
def _route_has_node(actions: List[Action], node_id: int) -> bool:
    node_id = int(node_id)
    for act in actions:
        for op in getattr(act, "ops", []):
            if getattr(op, "node_id", None) == node_id:
                return True
    return False

# Inserta una nueva acción en una posición específica de la ruta
def _route_insert_at(actions: List[Action], new_action: Action, pos: int) -> List[Action]:
    r = list(actions)
    pos = max(0, min(pos, len(r)))
    return r[:pos] + [new_action] + r[pos:]

# ============================
# PARALLEL ROLLOUT HELPERS
# ============================

_G_ENV = None
_G_BASE_POLICY_FN = None
_G_MAX_DAYS = None

# Inicializa las variables globales utilizadas por cada proceso
def _init_worker(env, base_policy_fn, max_days):
    # Se ejecuta 1 vez por proceso worker
    global _G_ENV, _G_BASE_POLICY_FN, _G_MAX_DAYS
    _G_ENV = env
    _G_BASE_POLICY_FN = base_policy_fn
    _G_MAX_DAYS = max_days

# Evalúa una acción candidata dentro de un proceso paralelo
def _rollout_worker(args) -> float:
    first_action, seed = args
    return _simulate_with_base_policy(
        env=_G_ENV,
        first_action=first_action,
        base_policy_fn=_G_BASE_POLICY_FN,
        max_days=_G_MAX_DAYS,
        rng_seed=seed,
    )


# ---------------------------
# POLÍTICA DE ROLLOUT
# ---------------------------

def rollout_policy_actions(
    env: WaterVRPEnv,
    base_policy_name: str = BASE_POLICY_NAME,
    n_rollouts: int = N_ROLLOUTS,
    max_days: Optional[int] = None,
    reload_threshold_pct: float = 0.25,
) -> BaseActionType:

    state = env.state
    instance = env.instance

        # Selecciona la política base y configura su umbral de recarga
    if base_policy_name.lower() == "naive":
        base_policy_fn = lambda st: naive_policy_actions(
            st,
            reload_threshold_pct=reload_threshold_pct
        )
    elif base_policy_name.lower() == "cluster":
        base_policy_fn = lambda st: cluster_policy_actions(
            st,
            reload_threshold_pct=reload_threshold_pct
        )
    else:
        base_policy_fn = _get_base_policy_fn(base_policy_name)

    # Número de procesos utilizados para evaluar rollouts
    N_WORKERS = int(os.environ.get("ROLLOUT_WORKERS", "1"))
    if N_WORKERS < 1:
        N_WORKERS = 1

    # Construye el plan propuesto por la política base
    base_action_raw = base_policy_fn(state)
    base_list: List[Action] = _as_action_list(base_action_raw)

    V = len(instance.vehicles)
    per_v_base = _split_actions_by_vehicle(base_list, V)

    # La acción base siempre se incluye como candidato
    candidates: List[Tuple[str, List[Action]]] = []
    candidates.append(("base", base_list))


    # ======================================================
    # GENERACIÓN DE CANDIDATOS PARA CLUSTER ROLLOUT
    # ======================================================
    if base_policy_name.lower() == "cluster":

        idxs_by_dist = _idxs_by_district(instance)
        districts = sorted(idxs_by_dist.keys())

        # Calcula una sola vez las urgencias globales
        all_idxs = list(range(len(instance.demand_nodes)))
        D_global = _urgencies_by_deprivation_for_indices(instance, state, all_idxs)

        assigned_global = _node_ids_in_actions(base_list)
        
        # Revisa la ruta base del vehículo asignado a cada distrito
        for v_id, d in enumerate(districts):

            if v_id >= V:
                break

            base_route = list(per_v_base[v_id])
            idxs_local = idxs_by_dist.get(d, [])

            # =================================================
            # URGENCIAS LOCALES DEL DISTRITO
            # =================================================
            D_local = _urgencies_by_deprivation_for_indices(instance, state, idxs_local)

            # =================================================
            # 1) INSERT_LOCAL TOP 2 EN POSICIÓN 1 Y 2
            # =================================================
            for _, node_id, idx in D_local[:2]:
                node_id = int(node_id)

                # no repetir si ya está en la ruta de este vehículo
                if _route_has_node(base_route, node_id):
                    continue

                # no duplicar si ya está asignado en el plan base
                if node_id in assigned_global:
                    continue

                q_v = float(state.Q_v_t[v_id])
                need = float(instance.demand_nodes[idx].capacity) - float(state.F_i_t[idx])
                deliver = int(max(0.0, min(q_v, need)))

                if deliver <= 0:
                    continue

                new_stop = Action.add_stop(v_id, node_id, deliver)

                # posición 1
                cand_per_v = {u: list(alist) for u, alist in per_v_base.items()}
                cand_per_v[v_id] = _route_insert_at(base_route, new_stop, 0)
                cand_actions = _flatten_action_dict(cand_per_v, V)
                candidates.append((f"insert_local_{node_id}_v{v_id}_pos1", cand_actions))

                # Candidato con el nuevo nodo en segunda posición
                if len(base_route) >= 1:
                    cand_per_v = {u: list(alist) for u, alist in per_v_base.items()}
                    cand_per_v[v_id] = _route_insert_at(base_route, new_stop, 1)
                    cand_actions = _flatten_action_dict(cand_per_v, V)
                    candidates.append((f"insert_local_{node_id}_v{v_id}_pos2", cand_actions))

            # =================================================
            # 2. RECARGA ANTES DE EJECUTAR LA RUTA
            # =================================================
            cap_v = float(instance.vehicles[v_id].capacity)
            q_v = float(state.Q_v_t[v_id])

            if cap_v > 0 and (q_v / cap_v) <= 0.25:
                cand_per_v = {u: list(alist) for u, alist in per_v_base.items()}
                cand_per_v[v_id] = [Action.insert_reload(v_id)] + list(base_route)
                cand_actions = _flatten_action_dict(cand_per_v, V)
                candidates.append((f"reload_plan_v{v_id}", cand_actions))

            # ==================================================
            # 3. AYUDA A OTROS DISTRITOS
            # ==================================================
            # Identifica los nodos locales presentes en la ruta base
            local_nodes_in_base = {
                int(getattr(op, "node_id"))
                for act in base_route
                for op in getattr(act, "ops", [])
                if getattr(op, "node_id", None) is not None
                and int(getattr(op, "node_id")) in [int(instance.demand_nodes[i].id) for i in idxs_local]
            }

            finished_district_in_base = (len(local_nodes_in_base) == 0)

            if not finished_district_in_base:
                urgent_local_node_ids = {int(nid) for _, nid, _ in D_local}
                if urgent_local_node_ids.issubset(local_nodes_in_base):
                    finished_district_in_base = True

            # Agrega hasta tres nodos urgentes de otros distritos
            if finished_district_in_base:
                added_help = 0
                for _, node_id, idx in D_global:
                    node_id = int(node_id)

                    if node_id in assigned_global:
                        continue

                    if idx in idxs_local:
                        continue

                    if _route_has_node(base_route, node_id):
                        continue

                    q_v = float(state.Q_v_t[v_id])
                    need = float(instance.demand_nodes[idx].capacity) - float(state.F_i_t[idx])
                    deliver = int(max(0.0, min(q_v, need)))

                    if deliver <= 0:
                        continue

                    cand_per_v = {u: list(alist) for u, alist in per_v_base.items()}
                    cand_per_v[v_id] = list(base_route) + [Action.add_stop(v_id, node_id, deliver)]
                    cand_actions = _flatten_action_dict(cand_per_v, V)

                    candidates.append((f"help_global_{node_id}_v{v_id}", cand_actions))

                    added_help += 1
                    if added_help >= 3:
                        break

        # ======================================================
        # 4. NODOS GLOBALES SERVIDOS POR VEHÍCULOS CERCANOS
        # ======================================================
        added_urgent_global = 0

        for _, node_id, idx in D_global:
            node_id = int(node_id)

            if node_id in _node_ids_in_actions(base_list):
                continue

            closest_vs = _top_k_closest_vehicles(env, node_id, k=2)

            if not closest_vs:
                continue

            need = float(instance.demand_nodes[idx].capacity) - float(state.F_i_t[idx])
            if need <= 0:
                continue

            # Genera un candidato para cada uno de los dos vehículos más cercanos al nodo urgente
            for v_id_alt in closest_vs:
                if v_id_alt is None or not (0 <= v_id_alt < V):
                    continue

                q_v_alt = float(state.Q_v_t[v_id_alt])
                deliver_alt = int(max(0.0, min(q_v_alt, need)))

                if deliver_alt <= 0:
                    continue

                cand_per_v = {u: list(alist) for u, alist in per_v_base.items()}
                base_route_alt = list(per_v_base[v_id_alt])

                if _route_has_node(base_route_alt, node_id):
                    continue

                cand_per_v[v_id_alt] = [Action.add_stop(v_id_alt, node_id, deliver_alt)] + base_route_alt
                cand_actions = _flatten_action_dict(cand_per_v, V)

                candidates.append((f"urgent_global_{node_id}_v{v_id_alt}", cand_actions))

            added_urgent_global += 1
            if added_urgent_global >= 3:
                break
    else:
        # ======================================================
        # GENERACIÓN DE CANDIDATOS PARA NAIVE ROLLOUT
        # ======================================================
        D = _urgencies_by_deprivation(instance, state)
        K_MAX = 15
        K = min(K_MAX, len(D))

        # Identifica el vehículo con mayor inventario disponible
        if V > 0:
            v_max_inventory = int(np.argmax(state.Q_v_t))
        else:
            v_max_inventory = 0

        # Revisa como máximo los quince nodos más urgentes
        for urg, node_id, idx in D[:K]:
            node_id = int(node_id)

            assigned_vs = _vehicles_serving_node_in_plan(base_list, node_id)
            closest_vs = _top_k_closest_vehicles(env, node_id, k=2)
            extra_vs = [v_max_inventory]

            # Combina los vehículos candidatos evitando duplicados
            veh_candidates: List[int] = []
            for v_id in assigned_vs + closest_vs + extra_vs:
                if v_id is None:
                    continue
                iv = int(v_id)
                if iv not in veh_candidates:
                    veh_candidates.append(iv)

            dn = instance.demand_nodes[idx]
            need = float(dn.capacity) - float(state.F_i_t[idx])

            # Crea una alternativa para cada vehículo candidato
            for v_id in veh_candidates:
                q_v = float(state.Q_v_t[v_id])
                deliver = max(0.0, min(q_v, need))
                deliver_int = int(deliver)

                if deliver_int <= 0:
                    continue

                # Conserva las acciones de los demás vehículos
                other_actions = [
                    a
                    for u, alist in per_v_base.items()
                    if u != v_id
                    for a in alist
                ]

                label = f"crit_{node_id}_v{v_id}"
                new_v_actions = [Action.add_stop(v_id, node_id, deliver_int)]
                cand_actions = other_actions + new_v_actions

                candidates.append((label, cand_actions))




    if not candidates:
        return base_list

    # ======================================================
    # EVALUACIÓN DE CANDIDATOS
    # ======================================================
    best_action: BaseActionType = base_list
    best_value: float = float("inf")

    # Utiliza las mismas semillas para evaluar todos los candidatos
    rollout_seeds = [
        int(_ROLLOUT_RNG.integers(0, 1_000_000_000))
        for _ in range(n_rollouts)
    ]

    # Configura la evaluación paralela cuando existen varios workers
    if N_WORKERS > 1:
        ctx = mp.get_context("fork")
        executor = ProcessPoolExecutor(
            max_workers=N_WORKERS,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(env, base_policy_fn, max_days),
        )
    else:
        executor = None

    try:
        # Evalúa cada candidato mediante múltiples simulaciones
        for label, action in candidates:
            tasks = [(action, s) for s in rollout_seeds]

            # Evaluación secuencial
            if executor is None:
                costs = [
                    _simulate_with_base_policy(
                        env=env,
                        first_action=action,
                        base_policy_fn=base_policy_fn,
                        max_days=max_days,
                        rng_seed=s,
                    )
                    for s in rollout_seeds
                ]
            # Evaluación paralela
            else:
                costs = list(executor.map(_rollout_worker, tasks))

            avg_cost = sum(costs) / len(costs)

            if DEBUG_ROLLOUT:
                print(f"[ROLLOUT] {label}: avg_cost = {avg_cost:.2f}")

            # Conserva la acción con menor costo promedio
            if avg_cost < best_value:
                best_value = avg_cost
                best_action = action

    finally:
        # Cierra correctamente los procesos paralelos
        if executor is not None:
            executor.shutdown(wait=True)

    if DEBUG_ROLLOUT:
        print(f"[ROLLOUT] Mejor acción: {best_action}, costo promedio={best_value:.2f}")

    return best_action
