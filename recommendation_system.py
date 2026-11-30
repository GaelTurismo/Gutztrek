"""Recomendador de empleos y prácticas para estudiantes de la Región de Ñuble.

Los datos de entrenamiento y las oportunidades de demostración son ficticios.
Para ejecutar este módulo se requiere scikit-learn: pip install scikit-learn
"""

from itertools import product

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CARACTERISTICAS = (
    "coincidencia_area",
    "coincidencia_habilidades",
    "coincidencia_region",
    "coincidencia_experiencia",
    "coincidencia_modalidad",
    "coincidencia_tipo",
)

COMUNAS_NUBLE = {
    "bulnes",
    "chillán",
    "chillan",
    "chillán viejo",
    "chillan viejo",
    "cobquecura",
    "coelemu",
    "coihueco",
    "el carmen",
    "ninhue",
    "ñiquén",
    "iquen",
    "pemuco",
    "pinto",
    "portezuelo",
    "quillón",
    "quillon",
    "quirihue",
    "ránquil",
    "ranquil",
    "san carlos",
    "san fabián",
    "san fabian",
    "san ignacio",
    "san nicolás",
    "san nicolas",
    "trehuaco",
    "yungay",
}


def crear_datos_sinteticos():
    """Construye pares ficticios estudiante-oportunidad y su etiqueta de ajuste.

    La etiqueta simula una evaluación experta: pondera área, habilidades,
    ubicación, experiencia, modalidad y tipo de oportunidad.
    """
    datos = []
    etiquetas = []
    ponderaciones = (0.25, 0.25, 0.15, 0.10, 0.10, 0.15)

    # Se combinan perfiles con distintos niveles de compatibilidad para que el
    # modelo aprenda tanto ejemplos positivos como negativos.
    for area, habilidades, region, experiencia, modalidad, tipo in product(
        (0, 1),
        (0.0, 0.25, 0.5, 0.75, 1.0),
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
    ):
        fila = [area, habilidades, region, experiencia, modalidad, tipo]
        puntaje = sum(
            valor * peso for valor, peso in zip(fila, ponderaciones)
        )
        datos.append(fila)
        etiquetas.append(int(puntaje >= 0.55))

    return datos, etiquetas


def entrenar_modelo():
    """Entrena el clasificador y devuelve el modelo junto con sus métricas."""
    datos, etiquetas = crear_datos_sinteticos()
    x_entrenamiento, x_prueba, y_entrenamiento, y_prueba = train_test_split(
        datos,
        etiquetas,
        test_size=0.25,
        random_state=42,
        stratify=etiquetas,
    )

    # El escalado evita que la escala de habilidades domine las distancias KNN.
    modelo_evaluacion = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5, weights="distance"),
    )
    modelo_evaluacion.fit(x_entrenamiento, y_entrenamiento)
    predicciones = modelo_evaluacion.predict(x_prueba)

    evaluacion = {
        "exactitud": accuracy_score(y_prueba, predicciones),
        "reporte": classification_report(
            y_prueba,
            predicciones,
            target_names=("no recomendado", "recomendado"),
            zero_division=0,
        ),
        "matriz_confusion": confusion_matrix(y_prueba, predicciones),
    }

    # Tras evaluar con datos reservados, se entrena el modelo final con todos
    # los ejemplos ficticios disponibles.
    modelo = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5, weights="distance"),
    )
    modelo.fit(datos, etiquetas)
    return modelo, evaluacion


def _coincidencias(perfil, oportunidad):
    """Convierte un perfil y una oportunidad en las variables que usa el KNN."""
    habilidades_estudiante = {
        habilidad.strip().casefold()
        for habilidad in perfil.get("habilidades", [])
    }
    habilidades_requeridas = {
        habilidad.strip().casefold()
        for habilidad in oportunidad.get("habilidades", [])
    }
    porcentaje_habilidades = (
        len(habilidades_estudiante & habilidades_requeridas)
        / len(habilidades_requeridas)
        if habilidades_requeridas
        else 0.0
    )

    ubicacion_oportunidad = oportunidad.get("ubicacion", "").strip().casefold()
    ubicacion_estudiante = perfil.get("ubicacion", "").strip().casefold()
    coincidencia_region = int(
        ubicacion_oportunidad in COMUNAS_NUBLE
        or (
            bool(ubicacion_oportunidad)
            and ubicacion_oportunidad == ubicacion_estudiante
        )
    )

    modalidad_preferida = perfil.get("modalidad_preferida", "").strip().casefold()
    tipo_busqueda = perfil.get("tipo_busqueda", "").strip().casefold()

    return [
        int(
            perfil.get("area", "").strip().casefold()
            == oportunidad.get("area", "").strip().casefold()
        ),
        porcentaje_habilidades,
        coincidencia_region,
        int(
            perfil.get("experiencia_meses", 0)
            >= oportunidad.get("experiencia_minima_meses", 0)
        ),
        int(
            modalidad_preferida in ("", "indiferente")
            or modalidad_preferida
            == oportunidad.get("modalidad", "").strip().casefold()
        ),
        int(
            tipo_busqueda in ("", "ambos")
            or tipo_busqueda == oportunidad.get("tipo", "").strip().casefold()
        ),
    ]


def recomendar_oportunidades(perfil, oportunidades, modelo, limite=5):
    """Ordena las oportunidades compatibles de mayor a menor probabilidad.

    El perfil debe incluir area, habilidades, ubicacion, modalidad_preferida,
    tipo_busqueda y experiencia_meses. Cada oportunidad debe incluir titulo,
    area, habilidades, ubicacion, modalidad, tipo y experiencia_minima_meses.
    """
    if limite < 0:
        raise ValueError("El límite de recomendaciones no puede ser negativo.")
    if limite == 0:
        return []

    clase_recomendada = list(modelo.classes_).index(1)
    recomendaciones = []
    for oportunidad in oportunidades:
        caracteristicas = [_coincidencias(perfil, oportunidad)]
        probabilidad = modelo.predict_proba(caracteristicas)[0][clase_recomendada]
        clase = modelo.predict(caracteristicas)[0]
        if clase == 1:
            recomendaciones.append(
                {
                    **oportunidad,
                    "compatibilidad": float(probabilidad),
                }
            )

    recomendaciones.sort(
        key=lambda oportunidad: oportunidad["compatibilidad"],
        reverse=True,
    )
    return recomendaciones[:limite]


def _demostracion():
    """Ejecuta una demostración con perfiles y oportunidades ficticios."""
    modelo, evaluacion = entrenar_modelo()
    print(f"Exactitud en el conjunto de prueba: {evaluacion['exactitud']:.2%}")
    print("\nReporte de clasificación:")
    print(evaluacion["reporte"])
    print("Matriz de confusión:")
    print(evaluacion["matriz_confusion"])

    estudiante = {
        "area": "informática",
        "habilidades": ["Python", "SQL", "análisis de datos"],
        "ubicacion": "Chillán",
        "modalidad_preferida": "híbrida",
        "tipo_busqueda": "práctica",
        "experiencia_meses": 2,
    }
    oportunidades = [
        {
            "titulo": "Práctica de análisis de datos",
            "area": "informática",
            "habilidades": ["Python", "SQL", "análisis de datos"],
            "ubicacion": "Chillán",
            "modalidad": "híbrida",
            "tipo": "práctica",
            "experiencia_minima_meses": 0,
        },
        {
            "titulo": "Asistente de soporte TI",
            "area": "informática",
            "habilidades": ["soporte", "redes"],
            "ubicacion": "San Carlos",
            "modalidad": "presencial",
            "tipo": "empleo",
            "experiencia_minima_meses": 12,
        },
        {
            "titulo": "Práctica de desarrollo de software",
            "area": "informática",
            "habilidades": ["Python", "desarrollo web"],
            "ubicacion": "Chillán Viejo",
            "modalidad": "híbrida",
            "tipo": "práctica",
            "experiencia_minima_meses": 0,
        },
    ]

    print("\nOportunidades recomendadas:")
    for oportunidad in recomendar_oportunidades(
        estudiante, oportunidades, modelo
    ):
        porcentaje = oportunidad["compatibilidad"] * 100
        print(f"- {oportunidad['titulo']} ({porcentaje:.1f}% de compatibilidad)")


if __name__ == "__main__":
    _demostracion()
