# GUTZTREK

## Introducción

GUTZTREK es un proyecto orientado a acercar oportunidades laborales y de
práctica profesional a estudiantes de la Región de Ñuble. Este repositorio
incluye un prototipo de recomendación que compara el perfil de una persona con
los requisitos de distintas oportunidades.

## Objetivo

Desarrollar una demostración sencilla de un sistema que clasifique y ordene
oportunidades según su compatibilidad con los intereses y antecedentes de un
estudiante, considerando factores pertinentes para la realidad regional.

## Descripción del sistema de recomendación

El módulo [`recommendation_system.py`](./recommendation_system.py) utiliza el
algoritmo `KNeighborsClassifier` de scikit-learn. Para comparar oportunidades
considera:

- Coincidencia entre el área de estudio y el área de la oportunidad.
- Proporción de habilidades del estudiante que son requeridas.
- Ubicación en una comuna de Ñuble o coincidencia con la ubicación indicada.
- Compatibilidad entre experiencia disponible y experiencia mínima solicitada.
- Compatibilidad de modalidad y tipo de oportunidad.

El conjunto de entrenamiento es ficticio y se genera combinando 160 ejemplos
con distintos niveles de compatibilidad. Sus etiquetas simulan una evaluación
experta mediante una ponderación de las seis características; no corresponden
a postulaciones, estudiantes ni empleadores reales. El escalado de variables
se realiza antes de aplicar KNN para que las diferencias de escala no dominen
el cálculo de distancias.

La función `entrenar_modelo()` divide los datos de forma estratificada en
entrenamiento y prueba, evalúa el clasificador y luego lo ajusta con el conjunto
completo. `recomendar_oportunidades()` clasifica las oportunidades compatibles
y las ordena por probabilidad estimada de recomendación.

## Herramientas utilizadas

- Python 3.
- scikit-learn: `KNeighborsClassifier`, `StandardScaler`, división de datos y
  métricas de evaluación.
- Módulos estándar de Python: `itertools`.

## Proceso de desarrollo

1. Se definieron seis características para representar la compatibilidad entre
   estudiantes y oportunidades.
2. Se generaron datos sintéticos balanceados en distintos niveles de ajuste y
   se asignaron etiquetas mediante una regla ponderada.
3. Se dividieron los ejemplos en conjuntos de entrenamiento y prueba,
   conservando la proporción de las clases.
4. Se escalaron las variables y se entrenó `KNeighborsClassifier` con cinco
   vecinos y ponderación por distancia.
5. Se evaluó el modelo con exactitud, reporte de clasificación y matriz de
   confusión.
6. Se entrenó el modelo final con todos los ejemplos y se probó con un perfil
   ficticio y oportunidades de Chillán y San Carlos.

## Instalación y ejecución

Desde la carpeta del proyecto, instala la dependencia:

```bash
python -m pip install scikit-learn
```

Ejecuta la demostración:

```bash
python recommendation_system.py
```

El programa muestra las métricas de evaluación y las oportunidades
recomendadas. La función `recomendar_oportunidades(perfil, oportunidades,
modelo, limite=5)` también puede importarse desde otro módulo. El formato de
los perfiles y oportunidades se encuentra descrito en la documentación de esa
función.

## Resultados obtenidos

En la ejecución de prueba con los datos ficticios se obtuvo:

- **Ejemplos generados:** 160.
- **Tamaño del conjunto de prueba:** 40 ejemplos (25 % del total).
- **Exactitud:** 87,50 %.
- **Matriz de confusión:** `[[21, 3], [2, 14]]`, con filas para la clase real
  («no recomendado», «recomendado») y columnas para la clase predicha en ese
  mismo orden.
- **F1-score:** 0,89 para «no recomendado» y 0,85 para «recomendado».
- **Demo de recomendaciones:** «Práctica de análisis de datos» y «Práctica de
  desarrollo de software», ambas con 100,0 % de compatibilidad estimada.

Estos resultados describen únicamente la ejecución reproducible de este
prototipo sobre datos sintéticos. No constituyen una medición de desempeño con
datos reales ni garantizan la pertinencia de recomendaciones para usuarios
reales.

## Evidencia mediante capturas de pantalla

Las capturas siguientes documentan el proyecto, la ejecución del recomendador
y el README en el entorno de desarrollo:

### Estado inicial del proyecto

![Captura de pantalla 2026-11-30 091642.png](./Captura%20de%20pantalla%202026-11-30%20091642.png)

La imagen muestra el espacio de trabajo de GUTZTREK en GitHub Codespaces, con
el README abierto en vista previa y el terminal listo para ejecutar comandos.

### Ejecución del recomendador

![Captura de pantalla 2026-11-30 091823.png](./Captura%20de%20pantalla%202026-11-30%20091823.png)

La captura presenta la salida de `recommendation_system.py`, con la matriz de
confusión y las dos prácticas recomendadas, ambas con 100,0 % de compatibilidad
estimada.

### Documentación y resultados en el entorno de desarrollo

![Captura de pantalla 2026-11-30 092145.png](./Captura%20de%20pantalla%202026-11-30%20092145.png)

La imagen muestra el README abierto en el editor, incluida su sección de
conclusión, junto con la terminal donde aparecen las recomendaciones generadas.

## Conclusión

El prototipo demuestra cómo KNN puede utilizarse para comparar perfiles
estudiantiles con oportunidades laborales y de práctica, incorporando criterios
de habilidades, experiencia y ubicación regional. La evaluación ofrece una
referencia inicial sobre los datos ficticios, pero para desarrollar una
herramienta aplicable se necesitarían datos reales, consentimiento y resguardo
de la información personal, además de validación con estudiantes y entidades
empleadoras de Ñuble.
