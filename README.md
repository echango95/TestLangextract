# Extraccion de Informacion con LangExtract

Demostracion del uso de **[LangExtract](https://github.com/google/langextract)** para extraer informacion estructurada a partir de datos no estructurados, aplicado sobre un dataset real de curriculos (CVs) en texto libre.

---

## Descripcion

Este proyecto demuestra como aprovechar `langextract` para realizar extraccion de entidades nombradas (NER) sobre texto no estructurado, sin necesidad de entrenar modelos desde cero ni depender de APIs externas. Toda la inferencia se ejecuta **localmente** mediante [Ollama](https://ollama.com/).

El caso de uso concreto es la extraccion de informacion academica (nombre de universidad y titulo obtenido) a partir de curriculos en formato texto plano, usando aprendizaje con pocos ejemplos (**few-shot learning**) y filtrado por nivel de confianza.

---

## Por que LangExtract?

`langextract` es una libreria de Google que permite definir tareas de extraccion de informacion mediante:

- **Descripcion en lenguaje natural** del tipo de entidad a extraer.
- **Ejemplos few-shot** que guian al modelo con casos positivos y negativos.
- **Atributos personalizados** por extraccion (ej.: nivel de confianza, tipo de entidad).
- **Alineacion automatica** de las extracciones con el texto original.
- **Visualizacion integrada** de los resultados sobre el texto fuente.
- **Soporte para modelos locales** via OpenAI-compatible APIs (Ollama).

Esto lo hace ideal para pipelines de anonimizacion, clasificacion y estructuracion de documentos no estructurados.

---

## Dataset

Se utiliza el dataset publico de Kaggle:
**[Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)** (~2,484 curriculos, 24 categorias profesionales).

El notebook filtra los CVs de la categoria `ENGINEERING` y procesa los primeros 6 registros.

---

## Flujo del Pipeline

```
Dataset (Kaggle)
      |
      v
Filtrado por categoria (ENGINEERING)
      |
      v
Extraccion con LangExtract + Ollama (gemma3:1b)
  - Prompt en lenguaje natural
  - Ejemplos few-shot (positivos y negativos)
  - Atributos: confidence, type
      |
      v
Filtrado por confianza (solo "high")
      |
      v
Guardado en JSONL  -->  Visualizacion HTML
```

---

## Estructura del Proyecto

```
.
├── test.ipynb                  # Notebook principal con el pipeline completo
├── requirements.txt            # Dependencias del proyecto
└── results/                    # Salidas generadas
    ├── {i}_output.html         # Texto del curriculo procesado
    ├── {i}_extraction_results.jsonl  # Extracciones en formato JSONL
    └── {i}_visualization.html  # Visualizacion de entidades sobre el texto
```

---

## Uso de LangExtract en Detalle

### 1. Definicion del prompt y ejemplos few-shot

```python
import langextract as lx

prompt = """From Education section. Extract the university name and college degree
from the following resume text. For each entity extracted, provide the confidence
level (high, medium, low) and the type of entity (e.g., College degree, University)."""

examples = [
    lx.data.ExampleData(
        text="Education 1991 Bachelor of Science : Electronics Engineering Technology San Jose State University",
        extractions=[
            lx.data.Extraction(
                extraction_class="degree_tittle",
                extraction_text="Bachelor of Science",
                attributes={"confidence": "high", "type": "Degree title"},
            ),
            lx.data.Extraction(
                extraction_class="educative institution",
                extraction_text="San Jose State University",
                attributes={"confidence": "high", "type": "University"},
            ),
        ],
    ),
    # Ejemplo negativo: ensenamos al modelo a evitar falsos positivos
    lx.data.ExampleData(
        text="Austin Free-Net Dec 2012. Manufacturing Lead 07/2004 to 12/2010",
        extractions=[
            lx.data.Extraction(
                extraction_class="educative institution",
                extraction_text="Austin Free-Net",
                attributes={"confidence": "low", "type": "false positive, not a university"},
            ),
        ],
    ),
]
```

### 2. Extraccion con modelo local via Ollama

```python
result = lx.extract(
    text_or_documents=resume_text,
    prompt_description=prompt,
    examples=examples,
    model_id="gemma3:1b",
    model_url="http://localhost:11434",
    temperature=0,
)
```

### 3. Filtrado por nivel de confianza

```python
def filtrar_por_alta_confianza(resultado_lx):
    anotaciones_limpias = []
    for ann in resultado_lx.extractions:
        attrs = getattr(ann, 'attributes', {})
        if attrs.get('confidence', 'low').lower() == 'high':
            anotaciones_limpias.append(ann)
    resultado_lx.extractions = anotaciones_limpias
    return resultado_lx
```

### 4. Guardado y visualizacion

```python
# Guardar extracciones en JSONL
lx.io.save_annotated_documents([result], output_name="extraction_results.jsonl", output_dir=".")

# Generar visualizacion HTML con entidades resaltadas
html_content = lx.visualize("extraction_results.jsonl")
```

---

## Requisitos

- Python 3.9+
- [Ollama](https://ollama.com/) instalado y corriendo localmente
- Modelo `gemma3:1b` descargado en Ollama:
  ```bash
  ollama pull gemma3:1b
  ```

### Instalacion de dependencias

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
langextract
pandas
pdfplumber
kagglehub
```

---

## Configuracion de Kaggle

Para descargar el dataset automaticamente desde el notebook, configura tus credenciales de Kaggle:

```bash
# Linux/macOS
export KAGGLE_USERNAME=tu_usuario
export KAGGLE_KEY=tu_api_key

# O coloca el archivo kaggle.json en:
# ~/.kaggle/kaggle.json  (Linux/macOS)
# C:\Users\<usuario>\.kaggle\kaggle.json  (Windows)
```

---

## Ejecucion

1. Inicia Ollama:
   ```bash
   ollama serve
   ```
2. Abre y ejecuta `test.ipynb` celda por celda en Jupyter o VS Code.
3. Los resultados se guardan automaticamente en la carpeta `results/`.

---

## Resultados Ejemplo

Para cada curriculo procesado se generan:

- **JSONL** con las entidades extraidas y sus atributos (tipo, confianza).
- **HTML de visualizacion** con las entidades resaltadas sobre el texto original.

Ejemplo de extraccion exitosa:

| Clase | Texto extraido | Confianza | Tipo |
|---|---|---|---|
| `degree_tittle` | `Bachelor of Science` | high | Degree title |
| `educative institution` | `San Jose State University` | high | University |

---

## Aplicaciones

Este mismo enfoque puede adaptarse para:

- **Anonimizacion de documentos**: extraer y enmascarar datos personales (nombres, fechas, instituciones).
- **Enriquecimiento de bases de datos**: estructurar informacion de documentos legales, contratos, informes medicos.
- **Clasificacion de candidatos**: extraer titulos y universidades de CVs para sistemas de RRHH.
- **Analisis de documentos no estructurados** en general.

---

## Licencia

MIT
