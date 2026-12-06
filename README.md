# Predicciones-Partidos-Futbol
Proyecto enfocado en la recolección de datos, procesamiento y modelado predictivo para partidos de fútbol.

## 📁 Estructura del proyecto

El repositorio está organizado en los siguientes directorios y archivos:

* **`src/`**: Contiene el código fuente y módulos de Python para la recolección y procesamiento de datos.
* **`notebooks/`**: Aloja los cuadernos de Jupyter para análisis exploratorio, prototipado y ejecución del flujo de extracción de datos.
* **`docs/`**: Documentación técnica del proyecto.
  * **`docs/01 Diccionario de variables originales.md`**: Diccionario y descripción detallada de las variables originales extraídas.
* **`data/`**: Directorio reservado para el almacenamiento de los datos extraídos y procesados.
* **`models/`**: Espacio reservado para guardar los modelos predictivos entrenados.
* **`reports/`**: Directorio destinado a almacenar reportes, métricas y visualizaciones.
* **`requirements.txt`**: Lista de dependencias y paquetes de Python necesarios para la ejecución del proyecto.

---

## ⚙️ Extracción de información
El módulo de datos incluye una estrategia de **extracción histórica e incremental de partidos**:

1. **Carga histórica**: Recopilación inicial de partidos pasados para alimentar el conjunto de datos de entrenamiento.
2. **Actualización incremental**: Obtención de los resultados y métricas de partidos recientes de forma continua.
3. **Flujo de trabajo**: Los módulos de extracción residen en `src/` y se ejecutan o validan mediante los cuadernos interactivos en `notebooks/`.
4. **Diccionario de Datos**: La definición completa de cada variable extraída se encuentra documentada en [`docs/01 Diccionario de variables originales.md`](docs/01%20Diccionario%20de%20variables%20originales.md).


---

## 🚀 Instalación y configuración

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/angelanaya271828/Predicciones-Partidos-Futbol
