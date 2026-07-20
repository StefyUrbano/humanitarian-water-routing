import random
import pandas as pd

# Importa la función que construye cada archivo XML.
from instancias_xml import generar_xml


# ==========================================================
# CONFIGURACIÓN
# ==========================================================
# Cantidad de réplicas generadas para cada escenario.
N_REPLICAS = 10

# ----------------------------------------------------------
# NIVELES DEMANDA
# ----------------------------------------------------------
rangos_P = {
    "P1": (0.60, 0.89),
    "P2": (0.90, 1.19),
    "P3": (1.20, 1.49)
}
# ----------------------------------------------------------
# NIVELES VEHÍCULOS
# ----------------------------------------------------------
rangos_V = {
    "V1": (10, 13),
    "V2": (14, 17),
    "V3": (18, 21)
}
# ----------------------------------------------------------
# NIVELES HORAS
# ----------------------------------------------------------
rangos_H = {
    "H1": (4, 6),
    "H2": (7, 9),
    "H3": (10, 12)
}
# ----------------------------------------------------------
# COSTOS PRIVACIÓN
# ----------------------------------------------------------
niveles_C = {
    "C1": (0.2869, 0.0998),
    "C2": (0.2354, 0.1129),
    "C3": (0.1932, 0.1259)
}
# ==========================================================
escenarios = [
    ("P1", "V2", "H2", "C2"),
    ("P2", "V2", "H2", "C2"),
    ("P3", "V2", "H2", "C2"),

    ("P2", "V1", "H2", "C2"),
    ("P2", "V3", "H2", "C2"),

    ("P2", "V2", "H1", "C2"),
    ("P2", "V2", "H3", "C2"),

    ("P2", "V2", "H2", "C1"),
    ("P2", "V2", "H2", "C3"),
]

# ==========================================================
# GENERACIÓN
# ==========================================================
# Almacena la configuración utilizada en cada instancia.
registros = []

contador = 0

for (P, V, H, C) in escenarios:

    for replica in range(1, N_REPLICAS + 1):

        contador += 1

        # ----------------------------------------------
        # Seed reproducible
        # ----------------------------------------------
        seed = 1000 + contador

        random.seed(seed)

        # ----------------------------------------------
        # Demanda aleatoria
        # ----------------------------------------------
        factor_demanda = round(
            random.uniform(
                rangos_P[P][0],
                rangos_P[P][1]
            ),
            4
        )

        # ----------------------------------------------
        # Vehículos aleatorio entero
        # ----------------------------------------------
        n_vehiculos = random.randint(
            rangos_V[V][0],
            rangos_V[V][1]
        )

        cluster_column = f"cluster_{n_vehiculos}"

        # ----------------------------------------------
        # Horas aleatorio entero
        # ----------------------------------------------
        horas = random.randint(
            rangos_H[H][0],
            rangos_H[H][1]
        )

        # ----------------------------------------------
        # Costos
        # ----------------------------------------------
        param1, param2 = niveles_C[C]

        # ----------------------------------------------
        # Nombre archivo
        # ----------------------------------------------
        nombre_xml = f"xml_{P}{V}{H}{C}_{replica}.xml"

        # ----------------------------------------------
        # Crear XML
        # ----------------------------------------------
        generar_xml(
            nombre_xml=nombre_xml,
            cluster_column=cluster_column,
            factor_demanda=factor_demanda,
            param1=param1,
            param2=param2,
            seed=seed
        )

        # ----------------------------------------------
        # Guardar metadata
        # ----------------------------------------------
        registros.append({
            "xml_name": nombre_xml,
            "P": P,
            "V": V,
            "H": H,
            "C": C,
            "replica": replica,
            "seed": seed,
            "factor_demanda": factor_demanda,
            "vehiculos": n_vehiculos,
            "cluster_column": cluster_column,
            "horas_trabajo": horas,
            "param1": param1,
            "param2": param2
        })

# ==========================================================
# GUARDAR CSV MAESTRO
# ==========================================================

ruta_csv = "/Users/stefy/Documents/TESIS CODIGO/XML EXPERIMENTOS/experimentos.csv"

df = pd.DataFrame(registros)

df.to_csv(ruta_csv, index=False)

print("\n===================================")
print("XML generados correctamente")
print("Archivo maestro creado:")
print("experimentos.csv")
print("===================================")

