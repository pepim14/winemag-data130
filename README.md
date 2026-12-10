# Limpieza y análisis exploratorio de datos vitivinícolas

App en Streamlit para limpiar y explorar unas 130.000 reseñas de vinos (`2winemag-data-130k-v2.csv`).

## Principales conclusiones

- **El mercado reseñado está concentrado:** Estados Unidos (42 %), Francia (17 %) e Italia (15 %) suman el 74 % de las reseñas.
- **Los precios son muy asimétricos:** la mediana es de 25 USD y el 75 % cuesta 42 USD o menos, pero el máximo llega a 3.300 USD.
- **Los vinos mejor puntuados suelen ser más caros:** la mediana pasa de 15 USD (80 a 84 puntos) a 85 USD (95 a 100 puntos). La correlación de Spearman entre precio y puntaje es 0,60.

Cifras calculadas antes de imputar faltantes y tratar outliers.

## Qué hace la app

- **Inspección y corrección:** tamaño y tipos de datos, conversión de columnas y eliminación de filas con índice inválido
- **Resumen estadístico y gráficos:** estadísticas descriptivas, histogramas y conteos
- **Datos faltantes:** imputación del precio por la media y de los puntos por distribución normal
- **Outliers:** boxplots, detección y eliminación por IQR y winsorización (percentiles 1 y 99)

![Estructura general de los datos](imagen%201.png)

## Cómo ejecutarlo

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/pepim14/winemag-data130.git
   cd winemag-data130
   ```
2. Descomprimir `2winemag-data-130k-v2.rar` en la misma carpeta.
3. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
4. Iniciar la app:
   ```bash
   streamlit run LIMPIEZAyAEX.py
   ```

## Próximos pasos

- Tratar las filas duplicadas (cerca de 10.000 al ignorar el índice)
- Decidir qué hacer con `region_2`, que tiene un 62 % de valores vacíos

## Revisión con asistencia de IA

En diciembre de 2026 revisé este proyecto con ayuda de Claude, un asistente virtual de inteligencia artificial de Anthropic. La revisión incluyó:

- Corrección de la conversión del precio a número en las secciones de análisis
- Prueba de las cuatro secciones de la app, sin errores de ejecución
- Cálculo de las conclusiones y mejora de la documentación

El proyecto original es de Francisco Molinari.
