from pathlib import Path
import os
import pandas as pd

from instancia import Instance, WaterVRPEnv
from naive_sensibilidad import naive_policy_actions
from rollout_policy import rollout_policy_actions


# ==========================================================
# CONFIGIGURACIÓN
# ==========================================================

T_DAYS = 100

RELOAD_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]

N_RUNS_TUNING = 50
N_RUNS_ROLLOUT = 10

SEED_TUNING_START = 2001
SEED_ROLLOUT_START = 2001


# ==========================================================
# EJECUCIÓN DE UNA CORRIDA
# ==========================================================

def run_policy_once(ruta_xml, workday_hours, seed, mode, thr):

    instance = Instance(ruta_xml)

    env = WaterVRPEnv(
        instance,
        T_days=T_DAYS,
        workday_hours=workday_hours,
        seed=seed
    )

    obs = env.reset()
    done = False

# Ejecuta la política seleccionada durante todo el horizonte
    while not done:

        if mode == "naive":

            actions = naive_policy_actions(
                env.state,
                reload_threshold_pct=thr
            )

        elif mode == "rollout":

            actions = rollout_policy_actions(
                env,
                base_policy_name="naive",
                n_rollouts=5,
                reload_threshold_pct=thr
            )

        else:
            raise ValueError("Modo inválido")

        obs, reward, done, info = env.step(actions)

    # ======================================================
    # MÉTRICAS
    # ======================================================

    total_cost = sum(x["day_cost"] for x in env.history)

    total_PH = 0.0
    total_persons = 0.0
    total_persons_affected = 0.0
    total_deliveries = 0
    total_liters = 0.0
    depr_days = 0

    N_nodes = len(instance.demand_nodes)

    for entry in env.history:

        persons = entry["persons_today"]
        stockouts = entry["stockouts"]
        deliveries = entry["deliveries"]

        total_persons += sum(persons)

        nodes_today = {nid for (nid, _, _) in stockouts}

        if len(nodes_today) > 0:
            depr_days += len(nodes_today) / N_nodes

        first_stockout = {}

        for (nid, when_sec, _) in stockouts:
            if nid not in first_stockout:
                first_stockout[nid] = when_sec

        for nid, when_sec in first_stockout.items():

            idx = instance.idx_dn_by_id[nid]
            p = persons[idx]

            hours = max(0.0, (24*3600 - when_sec)/3600)

            total_PH += p * hours
            total_persons_affected += p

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
# SUMMARY
# ==========================================================

def build_summary(results, xml_name, mode, thr):

    costs = [r["cost"] for r in results]

    PH = sum(r["PH"] for r in results) / len(results)
    persons = sum(r["persons"] for r in results) / len(results)
    persons_aff = sum(r["persons_affected"] for r in results) / len(results)

    deliveries = sum(r["deliveries"] for r in results) / len(results)
    liters = sum(r["liters"] for r in results) / len(results)

    shipment = liters / deliveries if deliveries > 0 else 0.0

    return pd.DataFrame([{

        "xml_name": xml_name,
        "policy": mode,
        "best_threshold": thr,
        "N_runs": len(results),

        "avg_total_cost": sum(costs) / len(costs),
        "min_total_cost": min(costs),
        "max_total_cost": max(costs),

        "Total Deprivation in hours (hours)": PH,

        "Total Deprivation (hours/person)": (
            PH / persons if persons > 0 else 0.0
        ),

        "Conditional Deprivation Severity (hours/person)": (
            PH / persons_aff if persons_aff > 0 else 0.0
        ),

        "Days of Deprivation (%)": (
            100 * sum(r["days_dep"] for r in results) / len(results)
        ),

        "Number of Deliveries": deliveries,

        "Total Liters Delivered": liters,

        "Shipment Size": shipment

    }])


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent

    csv_path = BASE_DIR / "XML EXPERIMENTOS" / "experimentos_45.csv"

    df = pd.read_csv(csv_path)

    task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "1"))

    fila = df.iloc[task_id - 1]

    xml_name = fila["xml_name"]
    horas = int(fila["horas_trabajo"])

    ruta_xml = BASE_DIR / "XML EXPERIMENTOS" / xml_name

    out_dir = BASE_DIR / "outputs_runner1"
    out_dir.mkdir(exist_ok=True)

    #print(f"[START] {xml_name}")

    # ======================================================
    # TUNING NAIVE
    # ======================================================

    best_thr = None
    best_avg = float("inf")
    best_results = None

    for thr in RELOAD_THRESHOLDS:

        results = []

        for k in range(N_RUNS_TUNING):

            seed = SEED_TUNING_START + k

            r = run_policy_once(
                ruta_xml,
                horas,
                seed,
                mode="naive",
                thr=thr
            )

            results.append(r)

        avg_cost = sum(x["cost"] for x in results) / len(results)

        #print(f"[NAIVE] thr={thr:.2f} avg={avg_cost:,.0f}")

        if avg_cost < best_avg:
            best_avg = avg_cost
            best_thr = thr
            best_results = results

    # guardar naive final
    df_naive = build_summary(
        best_results,
        xml_name,
        "naive",
        best_thr
    )

    df_naive.to_csv(
        out_dir / f"summary_naive_{xml_name.replace('.xml','')}.csv",
        index=False
    )

    #print(f"[BEST THR] {best_thr:.2f}")

    # ======================================================
    # ROLLOUT FINAL
    # ======================================================

    rollout_results = []

    for k in range(N_RUNS_ROLLOUT):

        seed = SEED_ROLLOUT_START + k

        r = run_policy_once(
            ruta_xml,
            horas,
            seed,
            mode="rollout",
            thr=best_thr
        )

        rollout_results.append(r)

    df_rollout = build_summary(
        rollout_results,
        xml_name,
        "rollout_naive",
        best_thr
    )

    df_rollout.to_csv(
        out_dir / f"summary_rollout_naive_{xml_name.replace('.xml','')}.csv",
        index=False
    )

    #print(f"[DONE] {xml_name}")





