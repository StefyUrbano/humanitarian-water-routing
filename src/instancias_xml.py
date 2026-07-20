import pandas as pd
import xml.etree.ElementTree as ET
import numpy as np
import os

# ==========================================================
# CARGA DE ARCHIVOS BASE (mismo directorio)
# ==========================================================
import os
import pandas as pd

BASE_DIR = "/Users/stefy/Documents/TESIS CODIGO"

# Carga de la red vial y los datos de demanda.
aristas_G = pd.read_csv(os.path.join(BASE_DIR, "copia_aristas_G.csv"))
nodos_G = pd.read_csv(os.path.join(BASE_DIR, "nodos_G.csv"))
demanda_real = pd.read_csv(os.path.join(BASE_DIR, "demanda_final_final.csv"))

# ==========================================================
# FUNCIÓN PRINCIPAL GENERADORA DE XML
# ==========================================================
def generar_xml(
    nombre_xml,
    cluster_column,
    factor_demanda,
    param1,
    param2,
    seed
):
    """
    Genera una instancia XML personalizada a partir de la red vial,
    los nodos de demanda y los parámetros del escenario experimental.
    """

    # Permite reproducir los inventarios iniciales aleatorios.
    np.random.seed(seed)

    # Crea el elemento raíz del archivo XML.
    network = ET.Element("network")

    # ======================================================
    # NODOS
    # ======================================================
    nodes_xml = ET.SubElement(network, "nodes")

    for _, row in nodos_G.iterrows():
        node = ET.SubElement(nodes_xml, "node")
        node.set("id", str(int(row["id"])))
        node.set("lon", str(row["x"]))
        node.set("lat", str(row["y"]))

    # ======================================================
    # ARCOS
    # ======================================================
    edges_xml = ET.SubElement(network, "edges")

    for _, row in aristas_G.iterrows():
        edge = ET.SubElement(edges_xml, "edge")

        edge.set("id_source", str(int(row["id_origen"])))
        edge.set("id_target", str(int(row["id_destino"])))
        edge.set("distance", str(row["distancia"]))
        edge.set("type", str(row["tipo"]))
        edge.set("vel_kmh", str(row["vel_kmh"]))
        edge.set("vel_m_s", str(row["vel_m_s"]))
        edge.set("travel_time", str(row["tiempo"]))

    # ======================================================
    # DEMAND NODES
    # ======================================================
    demand_nodes_xml = ET.SubElement(network, "demand_nodes")

    for _, row in demanda_real.iterrows():

        cluster_el = ET.SubElement(demand_nodes_xml, "demand_node")

        # Demanda modificada
        media_nueva = row["media"] * factor_demanda

        cluster_el.set("id", str(int(row["id_nodo"])))
        cluster_el.set("lon", str(row["x"]))
        cluster_el.set("lat", str(row["y"]))
        cluster_el.set("cluster_demand", str(row["demanda_cluster"]))
        cluster_el.set("mean", str(round(media_nueva, 2)))
        cluster_el.set("desv", str(row["desv"]))
        cluster_el.set("capacity", str(row["capacidad"]))
        cluster_el.set("cluster", str(row["cluster"]))
        cluster_el.set("district", str(row[cluster_column]))

        cluster_el.set("used_capacity", "")
        cluster_el.set("status", "")

        # Inventario inicial aleatorio
        capacity = float(row["capacidad"])
        ini_inventory_node = round(np.random.uniform(0, capacity))

        cluster_el.set("ini_inventory_node", str(ini_inventory_node))
        cluster_el.set("F_i_t", "")

    # ======================================================
    # DEPOT
    # ======================================================
    depots_xml = ET.SubElement(network, "depots")

    depot_el = ET.SubElement(depots_xml, "depot")

    depot_node_id = 10775

    # Verifica que el depósito exista en la red.
    assert depot_node_id in set(nodos_G["id"].astype(int)), \
        "El depot no existe en nodos"

    row = nodos_G.loc[
        nodos_G["id"].astype(int) == depot_node_id
    ].iloc[0]

    depot_el.set("id", str(depot_node_id))
    depot_el.set("lon", str(row["x"]))
    depot_el.set("lat", str(row["y"]))

    # Verifica que el depósito tenga conexiones.
    mask = (
        (aristas_G["id_origen"].astype(int) == depot_node_id)
        |
        (aristas_G["id_destino"].astype(int) == depot_node_id)
    )

    assert mask.any(), "Depot sin aristas conectadas"

    # ======================================================
    # COSTO PRIVACIÓN
    # ======================================================
    deprivation_cost_datos = ET.SubElement(network, "deprivation")

    deprivation_cost_datos.set("param1", str(param1))
    deprivation_cost_datos.set("param2", str(param2))

    # ======================================================
    # VEHÍCULOS
    # ======================================================
    vehicles = ET.SubElement(network, "vehicles")

    # La cantidad de vehículos depende del número de distritos.
    num_vehiculos = demanda_real[cluster_column].nunique()

    capacidad = 30000

    for i in range(num_vehiculos):

        vehiculo = ET.SubElement(vehicles, "vehicle")

        vehiculo.set("id_v", str(i))
        vehiculo.set("capacidad_v", str(capacidad))
        vehiculo.set("ruta_v_t", "")
        vehiculo.set("eta_v_t", "")
        vehiculo.set("Q_v_t", "")

    # ======================================================
    # VALIDACIONES
    # ======================================================
    ids_nodes = set(
        pd.to_numeric(
            nodos_G["id"],
            errors="raise"
        ).astype(int)
    )

    # Verifica que todos los nodos de demanda existan en la red.
    ids_demand = set(
        pd.to_numeric(
            demanda_real["id_nodo"],
            errors="raise"
        ).astype(int)
    )

    faltantes = ids_demand - ids_nodes

    assert not faltantes, \
        f"demand_node ids faltantes: {list(faltantes)[:10]}"

    # Verifica que los extremos de todas las aristas sean válidos.
    ids_src = set(
        pd.to_numeric(
            aristas_G["id_origen"],
            errors="raise"
        ).astype(int)
    )

    ids_tgt = set(
        pd.to_numeric(
            aristas_G["id_destino"],
            errors="raise"
        ).astype(int)
    )

    assert ids_src.issubset(ids_nodes), \
        "Hay id_origen inválidos"

    assert ids_tgt.issubset(ids_nodes), \
        "Hay id_destino inválidos"

    # Verifica que las distancias y los tiempos no sean negativos.
    dist_ok = pd.to_numeric(
        aristas_G["distancia"],
        errors="raise"
    ).ge(0).all()

    time_ok = pd.to_numeric(
        aristas_G["tiempo"],
        errors="raise"
    ).ge(0).all()

    assert dist_ok, "Distancias inválidas"
    assert time_ok, "Tiempos inválidos"

    # ======================================================
    # GUARDAR XML
    # ======================================================
    tree = ET.ElementTree(network)
    output_dir = os.path.join(BASE_DIR, "XML EXPERIMENTOS")
    os.makedirs(output_dir, exist_ok=True)

    ruta_salida = os.path.join(output_dir, nombre_xml)
    
    tree.write(
        ruta_salida,
        encoding="utf-8",
        xml_declaration=True
    )

    print(f"[OK] {nombre_xml}")
    return ruta_salida

