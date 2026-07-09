# Experimentos 1 y 2

Este repositorio contiene los scripts y cuadernos de Jupyter utilizados para el desarrollo y análisis de los experimentos de trayectorias.

## Estructura del Proyecto

* `src/`: Código fuente principal del proyecto.
* `auto_exp_1.py`: Script para la automatización del primer bloque de experimentos.
* `*.ipynb`: Cuadernos de Jupyter con los análisis estadísticos, visualizaciones y pruebas de calidad (Exp 1 y Exp 2).
* `model_fm.pth`: Archivo del modelo entrenado.

## 🛠️ Requisitos e Instalación

El proyecto utiliza un entorno virtual de Python. Para replicar el entorno localmente:

1. Clona el repositorio.
2. Crea y activa tu entorno virtual.
3. Instala las dependencias necesarias:
   ```bash
   pip install -r requirements.txt
4. Ejecuta el archivo `install_data.py`

## Experimento 1

![Trayectorias de generación para la mezcla de gaussianas.](exp1_gaussian.png)

En el cuaderno `exp_1_analisis_de_trayectorias.ipynb` encontrará el código para generar la gráficas correspondientes al primer experimento.
- En una de las primeras celdas puede elegir, cambiando la variable `dist`, si quiere visualizar una distribución u otra. 
-  Si quiere generar las gráficas y los resultados tabulares de la curvatura de una sola vez, ejecuta el archivo `auto_exp_1.py`.

## Experimento 2

![Comparación de una muestra generada de MNIST con 500 pasos.](compare_generations_nfe_500.png)
En el cuaderno `exp_2_disminucion_calidad.ipynb` encontrará el código para generar las gráficas correspondiente al segundo experimento. 

- NO EJECUTE TODAS LAS CELDAS (a menos que quiera entrenar los modelos desde 0). En el repositorio se ofrecen los modelos ya entrenados (`model_fm.pth`y `model_sm.pth`), simplemente cárguelos ejecutando la celda correspondiente del notebook

