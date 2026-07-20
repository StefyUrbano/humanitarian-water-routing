## CLASE INSTANCIA ##

import xml.etree.ElementTree as ET
import numpy as np
import math

from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional, Tuple



from collections import defaultdict
import heapq

from collections import deque


# ==========================================================
# ELEMENTOS DE LA INSTANCIA
# ==========================================================
# leo nodos
class Node:
    def __init__(self, elem):
        self.id = int(elem.get("id"))
        self.pos = (float(elem.get("lon")), float(elem.get("lat")))

# leo arcos
class Edge:
    def __init__(self, elem):
        self.source = int(elem.get("id_source"))
        self.target = int(elem.get("id_target"))
        self.distance = float(elem.get("distance")) #distancia en metros
        self.tipo = elem.get("type") # puede ser cirtico o estable
        self.vel_kmh = float(elem.get("vel_kmh"))
        self.vel_m_s = float(elem.get("vel_m_s"))
        self.travel_time = float(elem.get("travel_time")) #tiempo en segundos

# leo nodos de demanda
class Demand_node:
    def __init__(self, elem):
        self.id = int(elem.get("id"))
        self.pos = (float(elem.get("lon")), float(elem.get("lat")))
        self.cluster_demand = float(elem.get("cluster_demand"))
        self.mean = float(elem.get("mean"))
        self.desv = float(elem.get("desv"))
        self.capacity = float(elem.get("capacity")) # en litros
        self.used_capacity = elem.get("used_capacity")
        self.cluster = float(elem.get("cluster"))
        self.district = float(elem.get("district"))
        self.status = elem.get("status")
        self.ini_inventory_node = float(elem.get("ini_inventory_node"))

        f_str = elem.get("F_i_t")
        self.F_i_t = list(map(int, f_str.split(","))) if f_str and f_str.strip() != "" else [0] #cantidad de litros que almacenan en los estanques los nodos de demanda


# leo depot
class Depot:
    def __init__(self, elem):
        self.id = int(elem.get("id"))
        self.pos = (float(elem.get("lon")), float(elem.get("lat")))


# leo vehículos
class Vehicle:
    def __init__(self, elem):
        self.id = int(elem.get("id_v"))
        self.capacity = int(elem.get("capacidad_v"))

        ruta_str = elem.get("ruta_v_t") or ""
        if ruta_str.strip() != "":
            self.ruta_v_t = [tuple(map(int, p.strip("()").split(","))) for p in ruta_str.split(";")]
        else:
            self.ruta_v_t = []

        # ubicacion de los vehiculos
        eta_str = elem.get("eta_v_t")
        self.eta_v_t = int(eta_str) if eta_str and eta_str.strip() != "" else None

        # inventario que transporta
        q_str = elem.get("Q_v_t")
        self.Q_v_t = int(q_str) if q_str and q_str.strip() != "" else 0  # lo dejas en 0 si está vacío


#### INSTANCIA ####

class Instance:
    def __init__(self, archivo, liters_per_person_day = 2.6, #litros por persona
                kappa_node_lps = 30, # tasa de llenado en los nodos (litros/segundo)
                kappa_depot_lps = 50, # tasa de llenado en depósito (litros/segundo)
                day_seconds = 24*3600): # consumo se distribuye en 24hr (tambien por costo de privación)
        # cargo el archivo xml y los guardo como árbol
        self.tree = ET.parse(archivo)
        self.root = self.tree.getroot()

        self._dijkstra_cache = {}

        self.nodes = [Node(e) for e in self.root.find("nodes").findall("node")]
        self.edges = [Edge(e) for e in self.root.find("edges").findall("edge")]
        self.demand_nodes = [Demand_node(e) for e in self.root.find("demand_nodes").findall("demand_node")]
        self.vehicles = [Vehicle(e) for e in self.root.find("vehicles").findall("vehicle")]
        
        depot_elem = self.root.find("depots").find("depot")
        self.depot = Depot(depot_elem)
        
        # índices útlies
        self.node_by_id = {n.id: n for n in self.nodes}
        self.idx_dn_by_id = {dn.id: i for i, dn in enumerate(self.demand_nodes)}

        self._adj_time = {}
        self._adj_dist = {}


        for e in self.edges:

            # guarda el mejor (mínimo) tiempo si hay multi-arcos paralelos
            curr = self._adj_time.setdefault(e.source, {})
            if e.target not in curr or e.travel_time < curr[e.target]:
                curr[e.target] = e.travel_time
                self._adj_dist.setdefault(e.source, {})[e.target] = e.distance

            cur2 = self._adj_time.setdefault(e.target, {})
            if e.source not in cur2 or e.travel_time < cur2[e.source]:
                cur2[e.source] = e.travel_time
                self._adj_dist.setdefault(e.target, {})[e.source] = e.distance

        # parametros operacionales
        self.liters_per_person_day = float(liters_per_person_day)
        self.kappa_node_lps = float(kappa_node_lps)
        self.kappa_depot_lps = float(kappa_depot_lps)
        self.day_seconds = int(day_seconds)

        # parametros privación 
        depr = self.root.find("deprivation")
        self.deprivation_param1 = float(depr.get("param1")) if depr is not None else None
        self.deprivation_param2 = float(depr.get("param2")) if depr is not None else None

        # comprobar que se considera el id del depot
        if self.depot.id not in self.node_by_id:
            raise ValueError(f"depot.id={self.depot.id} no existe en nodes (debe ser un node.id válido)")

    def neighbors(self, i):
        return list(self._adj_time.get(i, {}).keys())

    def travel_time(self, i, j):
        return self._adj_time.get(i, {}).get(j, float("inf"))

    def reveal_daily_demand(self, rng):
        persons = []
        liters = []
        rates = []
        for i in self.demand_nodes:
            mu = float(i.mean)
            sd = float(i.desv)
            p = rng.normal(mu, sd) if sd > 0 else mu
            p = max(0.0, p)
            L = p * self.liters_per_person_day
            persons.append(int(round(p)))
            liters.append(float(L))
            rates.append(float(L)/self.day_seconds if self.day_seconds > 0 else 0.0)
        return persons, liters, rates


class State:

    def __init__(self, instance, T_days=10, workday_seconds=8*3600, seed=123):
        self.instance = instance
        self.T_days = int(T_days) #cantidad de días que simulo
        self.workday_seconds = float(workday_seconds) # tiempo diario de trabajo
        #self.rng = np.random.default_rng(seed)
        self.episode_seed = int(seed)

        self.day = 0
        self.t_sec = 0.0

        # inventarios en nodos (se inicializan en InitialState)
        self.F_i_t = [0.0 for _ in self.instance.demand_nodes]

        # vehículos inventario transportan y su ubi
        self.Q_v_t = [0.0 for _ in self.instance.vehicles]
        self.eta_v_t = [self.instance.depot.id for _ in self.instance.vehicles]

        # plan del día 
        self.Theta_v_t = [[] for _ in self.instance.vehicles]

        # stockouts
        self.Lambda_t = []                           # [(node_id, h, day)]
        self.stockout_since_sec = [None for _ in self.instance.demand_nodes]

        # demanda revelada del día y tasa de consumo (L/s)
        self.demand_persons_today = [0 for _ in self.instance.demand_nodes]
        self.demand_liters_today  = [0.0 for _ in self.instance.demand_nodes]
        self.consume_rate_Lps     = [0.0 for _ in self.instance.demand_nodes]

        # colas : próximo tiempo libre (segundos) en el reloj del día
        self.depot_free_time_sec = 0.0
        self.node_free_time_sec  = [0.0 for _ in self.instance.demand_nodes]

        # bandera de cierre de día para TerminalState
        self._day_closed = False

# inicialiazo al inicio del primer día 
    def InitialState(self):
        # Día / reloj
        self.day = 1 
        self.t_sec = 0.0
        self._day_closed = False

        # Inventarios de nodos al inicio del día 1
        self.F_i_t = [dn.ini_inventory_node for dn in self.instance.demand_nodes]

        # vehículos
        for idx, v in enumerate(self.instance.vehicles):
            self.eta_v_t[idx] = self.instance.depot.id #todos inician en el depot
            self.Q_v_t[idx]   = float(v.capacity) #inician todos cargados a su máxima capacidad
            self.Theta_v_t[idx] = []  # su ruta inician vacia

        # sin colas en depot y en los nodos de demanda
        self.depot_free_time_sec = 0.0 
        self.node_free_time_sec  = [0.0 for _ in self.instance.demand_nodes]

        # revelar demanda del día 1 y tasa de consumo (L/s) para 24h
        seed_day = (self.episode_seed * 1000 + self.day) % (2**32)
        rng_day = np.random.default_rng(seed_day)
        persons, liters, rates = self.instance.reveal_daily_demand(rng_day)
        self.demand_persons_today = persons
        self.demand_liters_today  = liters
        self.consume_rate_Lps     = rates

        # Si algún nodo tiene menos de 1e-9 litros, se considera como estanque vacío y se agrega en el registro de demanda instisfecha
        for i, inv in enumerate(self.F_i_t):
            if inv <= 1e-9:
                node_id = self.instance.demand_nodes[i].id
                self.stockout_since_sec[i] = 0.0
                self.Lambda_t.append((node_id, 0.0, self.day))

        return self

# cierre del día actual, en su ventana operativa de 8 horas
    def finalize_day(self):
        if self._day_closed:
            return # si ya estaba cerrado un día, no lo cierro de nuevo
        remaining = self.instance.day_seconds - self.t_sec
        if remaining > 0:
            self._advance_time_and_consume(remaining)
        # marca como cerrado
        self._day_closed = True

    def start_new_day(self):
        # aquí se cierra el día anterior, se aplica 'finalize_day()'
        if not self._day_closed and self.day >= 1:
            # porsiaca
            self.finalize_day()

        # Avanza de día, inicia con 0 segundos y el día abierto
        self.day += 1 
        self.t_sec = 0.0
        self._day_closed = False

        # borro los planes de ruta que quedaron, se deben rellenar nuevas acciones
        for v_id in range(len(self.instance.vehicles)):
            self.Theta_v_t[v_id] = []

        # sin colas en la mañana, 
        self.depot_free_time_sec = 0.0 
        self.node_free_time_sec  = [0.0 for _ in self.instance.demand_nodes]

        # demanda del nuevo día
        seed_day = (self.episode_seed * 1000 + self.day) % (2**32)
        rng_day = np.random.default_rng(seed_day)
        persons, liters, rates = self.instance.reveal_daily_demand(rng_day)
        self.demand_persons_today = persons
        self.demand_liters_today  = liters
        self.consume_rate_Lps     = rates

        # Si algún nodo ya llega al nuevo día con inventario 0, registra en Λ si no estaba
        for i, inv in enumerate(self.F_i_t):
            if inv <= 1e-9 and self.stockout_since_sec[i] is None:
                node_id = self.instance.demand_nodes[i].id
                self.stockout_since_sec[i] = 0.0
                self.Lambda_t.append((node_id, 0.0, self.day))

        return self

# el episodio termina unicamente cuando pasen los 90 días
    def TerminalState(self):
        return (self.day >= self.T_days and self._day_closed)


    def _advance_time_and_consume(self, delta_sec):

        delta = float(delta_sec)
        if delta <= 0:
            return
        # consumo en cada nodo i
        for i, rate in enumerate(self.consume_rate_Lps):
            if rate <= 0.0:
                continue
            if self.F_i_t[i] <= 0.0:
                continue
            time_to_zero = self.F_i_t[i] / rate  # seg hasta vaciarse
            if time_to_zero <= delta + 1e-12:
                # se agota en este intervalo
                self.F_i_t[i] = 0.0
                # marcar stockout si es primera vez en el día
                if self.stockout_since_sec[i] is None:
                    when = self.t_sec + time_to_zero
                    self.stockout_since_sec[i] = when
                    node_id = self.instance.demand_nodes[i].id
                    self.Lambda_t.append((node_id, when, self.day))
            else:
                self.F_i_t[i] -= rate * delta
        self.t_sec += delta

    # Si durante el día un nodo recibe agua, puedes llamar a:
    def _clear_stockout_if_recovered(self, node_idx):
        """Quita al nodo de Λ si recupera inventario (>0)."""
        if self.F_i_t[node_idx] > 1e-9 and self.stockout_since_sec[node_idx] is not None:
            node_id = self.instance.demand_nodes[node_idx].id
            # borra entradas de ese nodo en Λ del día actual
            self.Lambda_t = [tpl for tpl in self.Lambda_t if tpl[0] != node_id or tpl[2] != self.day]
            self.stockout_since_sec[node_idx] = None


class PlanOpType(Enum):
    ADD_STOP = auto()        # agregar (i,q)
    REMOVE_STOP = auto()     # eliminar (por index o por node_id)
    INSERT_RELOAD = auto()   # insertar “volver al depósito”
    CLEAR_PLAN = auto()      # limpiar plan de un vehículo

@dataclass
class PlanOp:
    type: PlanOpType
    veh_id: int
    node_id: Optional[int] = None
    q: int = 0
    index: Optional[int] = None

@dataclass
class Action:
    ops: List[PlanOp]

    @staticmethod
    def add_stop(veh_id: int, node_id: int, q: int, index: Optional[int]=None):
        return Action([PlanOp(PlanOpType.ADD_STOP, veh_id, node_id, int(q), index)])

    @staticmethod
    def remove_stop(veh_id: int, node_id: Optional[int]=None, index: Optional[int]=None):
        return Action([PlanOp(PlanOpType.REMOVE_STOP, veh_id, node_id, 0, index)])

    @staticmethod
    def insert_reload(veh_id: int, index: Optional[int]=None):
        return Action([PlanOp(PlanOpType.INSERT_RELOAD, veh_id, None, 0, index)])

    @staticmethod
    def clear_plan(veh_id: int):
        return Action([PlanOp(PlanOpType.CLEAR_PLAN, veh_id)])


def apply_action_to_state(state, action):
    if isinstance(action, list):
        ok = True
        for a in action: ok &= apply_action_to_state(state, a)
        return ok

    ok = True
    for op in action.ops:
        v = op.veh_id
        plan = state.Theta_v_t[v]

        if op.type.name == "ADD_STOP":
            entry = (int(op.node_id), int(max(0, op.q)))
            if op.index is None or op.index >= len(plan):
                plan.append(entry)
            else:
                plan.insert(max(0, op.index), entry)

        elif op.type.name == "INSERT_RELOAD":
            depot_id = state.instance.depot.id
            entry = (depot_id, 0)
            if op.index is None or op.index >= len(plan):
                plan.append(entry)
            else:
                plan.insert(max(0, op.index), entry)

        elif op.type.name == "REMOVE_STOP":
            if op.index is not None:
                if 0 <= op.index < len(plan): del plan[op.index]
                else: ok = False
            elif op.node_id is not None:
                nid = int(op.node_id)
                for k,(i,_) in enumerate(plan):
                    if i == nid: del plan[k]; break
                else: ok = False
            else:
                ok = False

        elif op.type.name == "CLEAR_PLAN":
            state.Theta_v_t[v] = []

        else:
            ok = False
    return ok


class WaterVRPEnv:

    def __init__(self, instance, T_days=10, workday_hours=8, seed=123):
        self.instance = instance
        self.state = State(instance, T_days=T_days, workday_seconds=workday_hours*3600, seed=seed)

        self._depr_today = [0.0 for _ in instance.demand_nodes]
        self._params_in_hours = True

        # Historial por día
        self.history: List[dict] = []
        self._cur_day_entry: Optional[dict] = None

    # API
    def reset(self):
        self.history.clear()
        self.state.InitialState()
        self._reset_deprivation_day()
        self._snapshot_day_start()  # snapshot de inicio, sin ningún plan aún
        return self._obs()

    def step(self, action: Action):
        # 1. aplicar acciones (plan del día)
        feasible = apply_action_to_state(self.state, action)

        # asegurar snapshot incluye el plan
        if self._cur_day_entry is None or self._cur_day_entry.get("day") != self.state.day:
            self._snapshot_day_start()
        else:
            self._cur_day_entry["Theta_start"] = self._copy_plan()

        # 2) ejecutar jornada
        travel_logs, deliveries = self._execute_day_and_log_routes()

        # 3) cerrar día y costear privación remanente
        day_cost = self._finalize_and_cost_day()
        reward = -day_cost
        done = self.state.TerminalState()

        # guardar fin de día
        self._snapshot_day_end(travel_logs, deliveries, day_cost)

        if not done:
            self.state.start_new_day()
            self._reset_deprivation_day()
            self._snapshot_day_start()

        info = {
            "feasible_action": feasible,
            "day": self.state.day if not done else self.state.T_days,
            "day_cost": day_cost,
            "routes_travelled": travel_logs,
        }
        return self._obs(), reward, done, info

    def _ev_init_if_needed(self):
        """Inicializa estructuras de simulación por-evento para el día actual (una sola vez)."""
        if getattr(self, "_ev_day", None) == self.state.day and getattr(self, "_ev_active", False):
            return

        self._ev_day = self.state.day
        self._ev_active = True

        # reloj y horizonte del día
        self._ev_t = float(self.state.t_sec)
        self._ev_T_end = float(self.state.workday_seconds)

        # estado operativo que evoluciona durante el día
        V = len(self.instance.vehicles)
        self._ev_veh_Q = list(self.state.Q_v_t)
        self._ev_veh_pos = list(self.state.eta_v_t)

        # planes pendientes por vehículo (persistentes entre decisiones)
        self._ev_plans = [list(p) for p in self.state.Theta_v_t]

        # logs del día (acumulativos)
        self._ev_logs = {v_id: [int(self._ev_veh_pos[v_id])] for v_id in range(V)}
        self._ev_deliveries = {v_id: [] for v_id in range(V)}

        # cola de eventos
        self._ev_pq = []

        # estado del vehículo: "idle" | "travel" | "service"
        self._ev_status = ["idle"] * V

        # agenda viaje inicial si ya hay plan
        for v in range(V):
            self._ev_schedule_travel(v)


    def _ev_schedule_travel(self, v_id: int):
        """Si v_id está idle y tiene plan, agenda su ARRIVE."""
        if self._ev_status[v_id] != "idle":
            return
        if not self._ev_plans[v_id]:
            return

        cur = int(self._ev_veh_pos[v_id])
        target, _q = self._ev_plans[v_id][0]

        path, tt = self._dijkstra(cur, target)
        if path is None or math.isinf(tt):
            # si no hay ruta, descartamos ese stop y probamos con el siguiente
            self._ev_plans[v_id].pop(0)
            self._ev_schedule_travel(v_id)
            return

        # si no alcanza dentro de jornada, no agenda
        if self._ev_t + tt > self._ev_T_end + 1e-9:
            return

        self._ev_status[v_id] = "travel"
        heapq.heappush(self._ev_pq, (self._ev_t + float(tt), "arrive", v_id, {"target": int(target)}))


    def _ev_advance_until_one_service_done(self):
        """
        Avanza el sistema hasta el PRIMER service_done (de cualquier vehículo).
        Retorna (freed_v_id, day_done_bool).
        """
        while self._ev_pq and self._ev_t < self._ev_T_end - 1e-9:
            t_next, ev_type, v_id, payload = heapq.heappop(self._ev_pq)

            # avanzar reloj global + consumo
            delta = max(0.0, float(t_next) - float(self._ev_t))
            if delta > 0:
                if self._ev_t + delta > self._ev_T_end + 1e-9:
                    delta = max(0.0, self._ev_T_end - self._ev_t)
                if delta > 0:
                    self.state._advance_time_and_consume(delta)
                    self._ev_t = float(self.state.t_sec)

            if self._ev_t >= self._ev_T_end - 1e-9:
                break

            if ev_type == "arrive":
                target = int(payload["target"])
                self._ev_veh_pos[v_id] = target
                self._ev_logs[v_id].append(target)

                # consumimos el stop (ya llegamos)
                # OJO: aquí NO reasignamos aún; esperamos a service_done
                if self._ev_plans[v_id]:
                    self._ev_plans[v_id].pop(0)

                self._ev_status[v_id] = "service"

                # DEPOT => recarga
                if target == self.instance.depot.id:
                    missing = float(self.instance.vehicles[v_id].capacity) - float(self._ev_veh_Q[v_id])
                    if missing <= 1e-9:
                        # nada que hacer, queda libre inmediatamente
                        self._ev_status[v_id] = "idle"
                        self._ev_schedule_travel(v_id)
                        continue

                    start = max(self._ev_t, float(self.state.depot_free_time_sec))
                    if start >= self._ev_T_end - 1e-9:
                        continue
                    serv = missing / max(self.instance.kappa_depot_lps, 1e-9)
                    end = start + serv
                    if end > self._ev_T_end + 1e-9:
                        continue

                    self.state.depot_free_time_sec = end
                    heapq.heappush(self._ev_pq, (end, "service_done", v_id, {"kind": "depot", "q": missing}))

                else:
                    # Nodo de demanda
                    idx = self.instance.idx_dn_by_id.get(target)
                    if idx is None:
                        # nodo no es de demanda => libre
                        self._ev_status[v_id] = "idle"
                        self._ev_schedule_travel(v_id)
                        continue

                    # OJO: como ya “consumimos” el stop, no tenemos qplan aquí.
                    # Por eso: toma qplan desde la acción que tú metas (ver abajo),
                    # o usa una regla simple: entregar lo máximo posible.
                    espacio = float(self.instance.demand_nodes[idx].capacity) - float(self.state.F_i_t[idx])
                    q_real = max(0.0, min(self._ev_veh_Q[v_id], espacio))

                    if q_real <= 1e-9:
                        self._ev_status[v_id] = "idle"
                        self._ev_schedule_travel(v_id)
                        continue

                    start = max(self._ev_t, float(self.state.node_free_time_sec[idx]))
                    if start >= self._ev_T_end - 1e-9:
                        continue
                    t_serv = q_real / max(self.instance.kappa_node_lps, 1e-9)
                    end = start + t_serv
                    if end > self._ev_T_end + 1e-9:
                        continue

                    self.state.node_free_time_sec[idx] = end
                    heapq.heappush(self._ev_pq, (end, "service_done", v_id, {"kind": "node", "idx": idx, "q": q_real, "nid": target}))

            elif ev_type == "service_done":
                kind = payload["kind"]

                if kind == "depot":
                    q = float(payload["q"])
                    self._ev_veh_Q[v_id] += q

                elif kind == "node":
                    idx = int(payload["idx"])
                    q = float(payload["q"])
                    nid = int(payload["nid"])

                    if self.state.stockout_since_sec[idx] is not None:
                        self._account_if_recovered_now(idx)

                    self.state.F_i_t[idx] += q
                    self._ev_veh_Q[v_id] -= q
                    self.state._clear_stockout_if_recovered(idx)

                    self._ev_deliveries[v_id].append((nid, q, float(self.state.t_sec)))

                # queda libre y PARO para que replaniques a este vehículo
                self._ev_status[v_id] = "idle"

                # reflejar en state (para que la policy vea posiciones/inventarios reales)
                self.state.eta_v_t = list(self._ev_veh_pos)
                self.state.Q_v_t = list(self._ev_veh_Q)

                # ¿fin de jornada o ya no queda nada por hacer?
                day_done = (self._ev_t >= self._ev_T_end - 1e-9) or (
                    (not self._ev_pq) and all(st == "idle" for st in self._ev_status) and all(len(p) == 0 for p in self._ev_plans)
                )
                return v_id, day_done

        # si salimos del while: fin de jornada o no hay eventos
        self.state.eta_v_t = list(self._ev_veh_pos)
        self.state.Q_v_t = list(self._ev_veh_Q)
        return None, True


    def step_event(self, actions: Action):
        """
        Aplica acciones (solo a vehículos idle) y avanza hasta el PRIMER service_done.
        Devuelve info["freed_v"]=vehículo que terminó servicio (para replaniﬁcarlo).
        """
        self._ev_init_if_needed()

        # 1) filtrar ops: solo vehículos idle (los que están libres)
        idle_vids = {v for v, st in enumerate(self._ev_status) if st == "idle"}
        if isinstance(actions, list):
            # si viene lista de Action, aplícala igual pero filtrando ops
            filtered = []
            for a in actions:
                ops = [op for op in a.ops if op.veh_id in idle_vids]
                if ops:
                    filtered.append(Action(ops))
            actions = filtered

        if isinstance(actions, Action):
            actions = Action([op for op in actions.ops if op.veh_id in idle_vids])

        feasible = apply_action_to_state(self.state, actions)

        # 2) transferir planes desde state -> _ev_plans SOLO para idle_vids (y limpiar en state para evitar doble fuente)
        for v in idle_vids:
            if self.state.Theta_v_t[v]:
                self._ev_plans[v].extend(self.state.Theta_v_t[v])
                self.state.Theta_v_t[v] = []  # dejamos que _ev_plans mande

        # 3) agenda viajes para idle con plan nuevo
        for v in idle_vids:
            self._ev_schedule_travel(v)

        # 4) avanza hasta el próximo service_done (de cualquiera)
        freed_v, day_done = self._ev_advance_until_one_service_done()

        # 5) si terminó el día, cerrar costo, snapshot, avanzar día como step()
        if day_done:
            day_cost = self._finalize_and_cost_day()
            reward = -day_cost
            done = self.state.TerminalState()

            # snapshot fin de día (acumulado)
            self._snapshot_day_end(self._ev_logs, self._ev_deliveries, day_cost)

            # apagar motor de eventos
            self._ev_active = False

            if not done:
                self.state.start_new_day()
                self._reset_deprivation_day()
                self._snapshot_day_start()

            info = {"feasible_action": feasible, "day_done": True, "freed_v": freed_v, "day_cost": day_cost, "day": self.state.day if not done else self.state.T_days}
            return self._obs(), reward, done, info

        # si no terminó el día: devolvemos freed_v y seguimos en el mismo día
        info = {"feasible_action": feasible, "day_done": False, "freed_v": freed_v, "day": self.state.day}
        return self._obs(), 0.0, False, info

    # Observación mínima
    def _obs(self):
        return {
            "day": self.state.day,
            "t_sec": self.state.t_sec,
            "F_i_t": list(self.state.F_i_t),
            "Q_v_t": list(self.state.Q_v_t),
            "eta_v_t": list(self.state.eta_v_t),
            "Theta_v_t": [list(p) for p in self.state.Theta_v_t],
            "consume_rate_Lps": list(self.state.consume_rate_Lps),
        }

    # Costo de privación
    def _reset_deprivation_day(self):
        self._depr_today = [0.0 for _ in self.instance.demand_nodes]

    def _gamma_integral(self, node_idx, start_sec, end_sec):

        alpha = float(self.instance.deprivation_param1 or 0.0)  # tal cual
        beta  = float(self.instance.deprivation_param2 or 0.0)  # tal cual (1/hora)

        persons = float(self.state.demand_persons_today[node_idx])
        if persons <= 0 or end_sec <= start_sec or alpha == 0.0:
            return 0.0

        # duración en horas
        D_h = float(end_sec - start_sec) / 3600.0
        if D_h <= 0.0:
            return 0.0

        if abs(beta) < 1e-12:
            return persons * alpha * D_h
        else:
            return persons * (alpha / beta) * (math.exp(beta * D_h) - 1.0)


    def _account_if_recovered_now(self, node_idx):
        start = self.state.stockout_since_sec[node_idx]
        if start is not None:
            add = self._gamma_integral(node_idx, start, self.state.t_sec)
            self._depr_today[node_idx] += add
            self.state._clear_stockout_if_recovered(node_idx)

    def _finalize_and_cost_day(self):
        if not self.state._day_closed:
            rem = self.instance.day_seconds - self.state.t_sec
            if rem > 0:
                self.state._advance_time_and_consume(rem)
            for i, start in enumerate(self.state.stockout_since_sec):
                if start is not None:
                    add = self._gamma_integral(i, start, self.instance.day_seconds)
                    self._depr_today[i] += add
                    self.state.stockout_since_sec[i] = None
            self.state._day_closed = True
        return float(sum(self._depr_today))


    def _execute_day_and_log_routes(self):

        logs = {v_id: [int(self.state.eta_v_t[v_id])] for v_id in range(len(self.instance.vehicles))}
        deliveries = {v_id: [] for v_id in range(len(self.instance.vehicles))}

        t = float(self.state.t_sec)
        T_end = float(self.state.workday_seconds)

        veh_Q = list(self.state.Q_v_t)               # inventario en camión
        veh_pos = list(self.state.eta_v_t)           # nodo actual del camión (id de node)
        plans = [list(p) for p in self.state.Theta_v_t]  # copia del plan del día (se irá consumiendo)

        pq = []

        def schedule_travel(v_id):
            """Si el camión v_id tiene un siguiente objetivo en su plan, agenda la llegada."""
            if not plans[v_id]:
                return
            cur = int(veh_pos[v_id])
            target, _q = plans[v_id][0]
            # ruta más rápida y tiempo
            path, tt = self._dijkstra(cur, target)
            if path is None:
                plans[v_id].pop(0)
                schedule_travel(v_id)
                return
            if t + tt > T_end + 1e-9:
                return
            heapq.heappush(pq, (t + tt, "arrive", v_id, {"target": int(target), "path": path, "tt": float(tt)}))

        def schedule_next_after_service(v_id):
            schedule_travel(v_id)

        # Inicial: agenda un viaje (si lo hay) para cada vehículo desde su posición actual
        for v_id in range(len(self.instance.vehicles)):
            schedule_travel(v_id)

        # Bucle principal: procesar eventos por tiempo creciente
        while pq and t < T_end - 1e-9:
            t_next, ev_type, v_id, payload = heapq.heappop(pq)

            # Avanzar el tiempo global y consumo del sistema
            delta = max(0.0, t_next - t)
            if delta > 0:
                # Si el siguiente evento rebasa la jornada, cortamos en el límite
                if t + delta > T_end + 1e-9:
                    delta = max(0.0, T_end - t)
                if delta > 0:
                    self.state._advance_time_and_consume(delta)
                    t = float(self.state.t_sec)
            if t >= T_end - 1e-9:
                break

            if ev_type == "arrive":
                target = int(payload["target"])
                # actualizar posición y log de ruta (anotamos el target; si quieres, puedes
                # también extender con los intermedios de payload["path"])
                veh_pos[v_id] = int(target)
                logs[v_id].append(target)

                # Si el target es el DEPOT => recarga
                if target == self.instance.depot.id:
                    missing = float(self.instance.vehicles[v_id].capacity) - float(veh_Q[v_id])
                    # si no falta nada, quitar del plan y seguir
                    plans[v_id].pop(0)
                    if missing <= 1e-9:
                        schedule_next_after_service(v_id)
                        continue
                    # reservar recurso: el servicio parte a lo más temprano entre ahora y la cola del depot
                    start = max(t, float(self.state.depot_free_time_sec))
                    # si el inicio ya está fuera de jornada, nada más
                    if start >= T_end - 1e-9:
                        continue
                    serv = missing / max(self.instance.kappa_depot_lps, 1e-9)
                    end = start + serv
                    # si el fin rebasa la jornada, no se agenda
                    if end > T_end + 1e-9:
                        continue
                    # reserva el depot hasta 'end' (esto bloquea a otros)
                    self.state.depot_free_time_sec = end
                    # programa fin de recarga
                    heapq.heappush(pq, (end, "service_done", v_id, {"kind": "depot", "q": missing}))

                else:
                    # Nodo de demanda
                    idx = self.instance.idx_dn_by_id.get(target)
                    if idx is None:
                        # destino desconocido, lo quitamos y seguimos
                        plans[v_id].pop(0)
                        schedule_next_after_service(v_id)
                        continue

                    # cantidad planificada (tope) y lo que realmente cabe / existe en camión
                    qplan = float(plans[v_id][0][1])
                    espacio = float(self.instance.demand_nodes[idx].capacity) - float(self.state.F_i_t[idx])
                    q_real = max(0.0, min(qplan, veh_Q[v_id], espacio))

                    # quitamos el objetivo del plan (se "intentará" servir ahora)
                    plans[v_id].pop(0)

                    # si no hay nada que servir (nodo lleno o camión vacío), pasar al siguiente objetivo
                    if q_real <= 1e-9:
                        schedule_next_after_service(v_id)
                        continue

                    # cola/espera en el nodo
                    start = max(t, float(self.state.node_free_time_sec[idx]))
                    if start >= T_end - 1e-9:
                        continue
                    t_serv = q_real / max(self.instance.kappa_node_lps, 1e-9)
                    end = start + t_serv
                    if end > T_end + 1e-9:
                        # no alcanza la jornada; no servimos
                        continue

                    # reservar el nodo hasta 'end'
                    self.state.node_free_time_sec[idx] = end
                    # programar fin de servicio (entrega)
                    heapq.heappush(pq, (end, "service_done", v_id, {"kind": "node", "idx": idx, "q": q_real, "nid": target}))

            elif ev_type == "service_done":
                kind = payload["kind"]
                if kind == "depot":
                    # ya estamos en el depot: al completar, actualiza inventario del camión
                    q = float(payload["q"])
                    veh_Q[v_id] += q
                    # (self.state.depot_free_time_sec ya se actualizó al programar)
                    # tras recargar, seguimos al próximo destino si existe
                    schedule_next_after_service(v_id)

                elif kind == "node":
                    idx = int(payload["idx"])
                    q = float(payload["q"])
                    nid = int(payload["nid"])

                    # Antes, si el nodo estaba en stockout, integramos la privación hasta 't'
                    if self.state.stockout_since_sec[idx] is not None:
                        self._account_if_recovered_now(idx)

                    # completar servicio (el reloj ya está en 't' = fin de servicio)
                    self.state.F_i_t[idx] += q
                    veh_Q[v_id] -= q
                    # limpiar estado de stockout si corresponde
                    self.state._clear_stockout_if_recovered(idx)

                    # LOG de entrega (nodo, litros, tiempo fin servicio)
                    deliveries[v_id].append((nid, q, float(self.state.t_sec)))

                    # seguir con el siguiente destino
                    schedule_next_after_service(v_id)

                else:
                    # tipo desconocido
                    pass
        self.state.eta_v_t = list(veh_pos)
        self.state.Q_v_t   = list(veh_Q)
        return logs, deliveries


    # =====================================================
    #   DIJKSTRA CON CACHE  (Aceleración 5x - 20x)
    # =====================================================

    # Diccionario global para cache de rutas:


    def _dijkstra(self, src, dst):
        """
        Devuelve la ruta más rápida (en tiempo) entre src y dst usando Dijkstra.
        Acelerado con cache: si la ruta ya se calculó antes, se reutiliza.
        """

        key = (int(src), int(dst))
        cache = self.instance._dijkstra_cache  # cache por grafo

        # 1. Revisar cache
        if key in cache:
            return cache[key]

        # 2. Caso trivial
        if src == dst:
            result = ([src], 0.0)
            cache[key] = result
            return result

        # 3. Acceso al grafo
        adj = self.instance._adj_time

        dist = {src: 0.0}
        prev = {}
        pq = [(0.0, src)]

        # 4. Algoritmo Dijkstra clásico
        while pq:
            d, u = heapq.heappop(pq)

            if u == dst:
                break

            if d > dist.get(u, float("inf")):
                continue

            for v, tt in adj.get(u, {}).items():
                nd = d + tt
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))

        # 5. Si no se encontró ruta
        if dst not in dist:
            result = (None, float("inf"))
            cache[key] = result
            return result

        # 6. Reconstruir camino
        path = [dst]
        while path[-1] != src:
            path.append(prev[path[-1]])
        path.reverse()

        # 7. Guardar en cache para futuras llamadas
        result = (path, dist[dst])
        cache[key] = result

        return result


    # historial
    def _copy_plan(self):
        return [list(p) for p in self.state.Theta_v_t]

    def _snapshot_day_start(self):
        self._cur_day_entry = {
            "day": int(self.state.day),
            "F_i_start": list(self.state.F_i_t),
            "Q_v_start": list(self.state.Q_v_t),
            "eta_v_start": list(self.state.eta_v_t),
            "Theta_start": self._copy_plan(),
            "routes_travelled": None,
            "deliveries": None,
            "F_i_end": None,
            "Q_v_end": None,
            "eta_v_end": None,
            "stockouts": None,
            "day_cost": None,
            "persons_today": list(self.state.demand_persons_today)
        }

    def _snapshot_day_end(self, routes, deliveries, day_cost):
        self._cur_day_entry["routes_travelled"] = routes
        self._cur_day_entry["deliveries"] = deliveries
        self._cur_day_entry["F_i_end"] = list(self.state.F_i_t)
        self._cur_day_entry["Q_v_end"] = list(self.state.Q_v_t)
        self._cur_day_entry["eta_v_end"] = list(self.state.eta_v_t)
        self._cur_day_entry["stockouts"] = list(self.state.Lambda_t)
        self._cur_day_entry["day_cost"] = float(day_cost)
        self._cur_day_entry["depr_by_node"] = [float(x) for x in self._depr_today]
        self.history.append(self._cur_day_entry)
        self._cur_day_entry = None

