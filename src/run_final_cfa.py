from pathlib import Path
import os
import pandas as pd

from instancia import Instance, WaterVRPEnv
from prueba_cfa_policy import cfa_policy_actions_event


# ==========================================================
# CONFIGURACIÓN EXPERIMENTAL
# ==========================================================

T_DAYS = 100

# tuning
EPSILON = 0.01
P_INIT = 0.50
N_CYCLES = 2

# corridas finales
N_RUNS_FINAL = 50

SEED_TUNING = 2001
SEED_FINAL_START = 2001


# ==========================================================
# UNA CORRIDA CFA EVENT
# ==========================================================

def run_cfa_event_once(
    ruta_xml,
    workday_hours,
    seed,
    phi_1,
    phi_2
):

    instance = Instance(ruta_xml)

    env = WaterVRPEnv(
        instance,
        T_days=T_DAYS,
        workday_hours=workday_hours,
        seed=seed
    )

    obs = env.reset()

    done = False

    # Ejecuta la política hasta completar el horizonte
    while not done:

        actions = cfa_policy_actions_event(
            env.state,
            phi_1=phi_1,
            phi_2=phi_2
        )

        obs, reward, done, info = env.step_event(actions)

    # ======================================================
    # MÉTRICAS
    # ======================================================

    total_cost = sum(
        x["day_cost"]
        for x in env.history
    )

    total_PH = 0.0
    total_persons = 0.0
    total_persons_affected = 0.0
    total_deliveries = 0
    total_liters = 0.0
    depr_days = 0.0

    N_nodes = len(instance.demand_nodes)

    for entry in env.history:

        persons = entry["persons_today"]
        stockouts = entry["stockouts"]
        deliveries = entry["deliveries"]

        total_persons += sum(persons)

        # Identifica los nodos con privación durante el día
        nodes_today = {
            nid for (nid, _, _) in stockouts
        }

        if len(nodes_today) > 0:

            depr_days += (
                len(nodes_today) / N_nodes
            )

        # Conserva el primer instante de stockout de cada nodo
        first_stockout = {}

        for (nid, when_sec, _) in stockouts:

            if nid not in first_stockout:
                first_stockout[nid] = when_sec

        # Calcula las horas-persona de privación
        for nid, when_sec in first_stockout.items():

            idx = instance.idx_dn_by_id[nid]

            p = persons[idx]

            hours = max(
                0.0,
                (24*3600 - when_sec) / 3600
            )

            total_PH += p * hours
            total_persons_affected += p

        # Acumula entregas y litros distribuidos
        for v_id, dlvs in deliveries.items():

            total_deliveries += len(dlvs)

            for (_, q, _) in dlvs:
                total_liters += q

    return {

        "cost": total_cost,

        "PH": total_PH,

        "persons": total_persons,

        "persons_affected": total_persons_affected,

        "days_dep": depr_days / T_DAYS,

        "deliveries": total_deliveries,

        "liters": total_liters
    }


# ==========================================================
# FUNCIÓN OBJETIVO TUNING
# ==========================================================

def evaluate(phi_1, phi_2, ruta_xml, horas):

    r = run_cfa_event_once(
        ruta_xml,
        horas,
        SEED_TUNING,
        phi_1,
        phi_2
    )

    return r["cost"]


# ==========================================================
# OPTIMIZAR 1 PARÁMETRO
# ==========================================================

def optimize_parameter(
    phi_1,
    phi_2,
    param_name,
    ruta_xml,
    horas
):

    p = P_INIT

    best_cost = evaluate(
        phi_1,
        phi_2,
        ruta_xml,
        horas
    )
    # Reduce progresivamente el tamaño de búsqueda
    while p > EPSILON:

        zeta = (
            phi_1
            if param_name == "phi_1"
            else phi_2
        )

        # ==================================================
        # ALTERNATIVA 1
        # ==================================================

        zeta_1 = zeta * p

        if param_name == "phi_1":

            cost_1 = evaluate(
                zeta_1,
                phi_2,
                ruta_xml,
                horas
            )

        else:

            cost_1 = evaluate(
                phi_1,
                zeta_1,
                ruta_xml,
                horas
            )

        # Conserva la alternativa si reduce el costo
        if cost_1 < best_cost:

            best_cost = cost_1

            if param_name == "phi_1":
                phi_1 = zeta_1
            else:
                phi_2 = zeta_1

        else:

            # ==============================================
            # ALTERNATIVA 2
            # ==============================================

            zeta_2 = zeta * (1 - p)

            if param_name == "phi_1":

                cost_2 = evaluate(
                    zeta_2,
                    phi_2,
                    ruta_xml,
                    horas
                )

            else:

                cost_2 = evaluate(
                    phi_1,
                    zeta_2,
                    ruta_xml,
                    horas
                )

            if cost_2 < best_cost:

                best_cost = cost_2

                if param_name == "phi_1":
                    phi_1 = zeta_2
                else:
                    phi_2 = zeta_2

        p *= 0.5

    return phi_1, phi_2, best_cost


# ==========================================================
# OPTIMIZACIÓN COMPLETA
# ==========================================================

def optimize_cfa(
    ruta_xml,
    horas
):

    # Parámetros iniciales de la política CFA

    phi_1 = 1.0
    phi_2 = 5e-5

    best_cost = evaluate(
        phi_1,
        phi_2,
        ruta_xml,
        horas
    )
    # Optimiza ambos parámetros de forma alternada
    for _ in range(N_CYCLES):
        phi_1, phi_2, best_cost = optimize_parameter(
            phi_1,
            phi_2,
            "phi_1",
            ruta_xml,
            horas
        )

        phi_1, phi_2, best_cost = optimize_parameter(
            phi_1,
            phi_2,
            "phi_2",
            ruta_xml,
            horas
        )

    return phi_1, phi_2, best_cost


# ==========================================================
# SUMMARY
# ==========================================================

def build_summary(
    results,
    xml_name,
    phi_1,
    phi_2
):

    costs = [
        r["cost"]
        for r in results
    ]

    PH = (
        sum(r["PH"] for r in results)
        / len(results)
    )

    persons = (
        sum(r["persons"] for r in results)
        / len(results)
    )

    persons_aff = (
        sum(r["persons_affected"] for r in results)
        / len(results)
    )

    deliveries = (
        sum(r["deliveries"] for r in results)
        / len(results)
    )

    liters = (
        sum(r["liters"] for r in results)
        / len(results)
    )

    shipment = (
        liters / deliveries
        if deliveries > 0 else 0.0
    )

    # ======================================================
    # MISMAS COLUMNAS QUE TU RUNNER ORIGINAL
    # ======================================================

    return pd.DataFrame([{

        "xml_name": xml_name,

        "policy": "cfa_event",

        "phi_1": phi_1,
        "phi_2": phi_2,

        "N_runs": len(results),

        "avg_total_cost":
            sum(costs) / len(costs),

        "min_total_cost":
            min(costs),

        "max_total_cost":
            max(costs),

        "Total Deprivation in hours (hours)":
            PH,

        "Total Deprivation (hours/person)": (
            PH / persons
            if persons > 0 else 0.0
        ),

        "Conditional Deprivation Severity (hours/person)": (
            PH / persons_aff
            if persons_aff > 0 else 0.0
        ),

        "Days of Deprivation (%)": (
            100 *
            sum(r["days_dep"] for r in results)
            / len(results)
        ),

        "Number of Deliveries":
            deliveries,

        "Total Liters Delivered":
            liters,

        "Shipment Size":
            shipment

    }])


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent

    csv_path = (
        BASE_DIR
        / "XML EXPERIMENTOS"
        / "experimentos_45.csv"
    )

    df = pd.read_csv(csv_path)

    task_id = int(
        os.environ.get(
            "SLURM_ARRAY_TASK_ID",
            "1"
        )
    )

    fila = df.iloc[task_id - 1]

    xml_name = fila["xml_name"]

    horas = int(
        fila["horas_trabajo"]
    )

    ruta_xml = (
        BASE_DIR
        / "XML EXPERIMENTOS"
        / xml_name
    )

    # ======================================================
    # OUTPUTS HPC
    # ======================================================

    out_dir = (
        BASE_DIR
        / "outputs_runner3"
    )

    out_dir.mkdir(exist_ok=True)

    # ======================================================
    # ETAPA A: TUNING
    # ======================================================

    phi_1_star, phi_2_star, best_cost = optimize_cfa(
        ruta_xml,
        horas
    )

    print("\n==============================")
    print("BEST PARAMETERS FOUND")
    print("==============================")
    print("phi_1 =", phi_1_star)
    print("phi_2 =", phi_2_star)
    print("best_cost =", best_cost)

    # ======================================================
    # ETAPA B: 50 CORRIDAS FINALES
    # ======================================================

    results = []

    for k in range(N_RUNS_FINAL):

        seed = SEED_FINAL_START + k

        r = run_cfa_event_once(
            ruta_xml,
            horas,
            seed,
            phi_1_star,
            phi_2_star
        )

        results.append(r)

        print(
            f"Run {k+1}/{N_RUNS_FINAL} OK"
        )

    # ======================================================
    # GUARDAR CSV
    # ======================================================

    df_out = build_summary(
        results,
        xml_name,
        phi_1_star,
        phi_2_star
    )

    df_out.to_csv(
        out_dir /
        f"summary_cfa_event_35final_{xml_name.replace('.xml','')}.csv",
        index=False
    )

    print("\nSUMMARY SAVED")