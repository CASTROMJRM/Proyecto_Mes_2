# Despliegue del modelo de calorias quemadas

Este proyecto despliega el modelo guardado en `pipeline_calories_burnt_final.joblib` con Flask.

## Archivos principales

- `app.py`: aplicacion Flask.
- `templates/index.html`: formulario web para capturar datos.
- `static/styles.css`: estilos de la interfaz.
- `pipeline_calories_burnt_final.joblib`: modelo entrenado.
- `calories_burnt_prediction.csv`: dataset usado para calcular valores sugeridos del formulario.
- `requirements.txt`: dependencias para instalar en local o Render.
- `Procfile`: comando de inicio para Render/Heroku.

## Ejecutar en local

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python app.py
```

Abrir:

```text
http://127.0.0.1:5000/
```

## Endpoint de prediccion

```bash
curl -X POST http://127.0.0.1:5000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"Gender\":\"female\",\"Age\":36,\"Weight\":50,\"Duration\":23,\"Heart_Rate\":96,\"Body_Temp\":40.7}"
```

Respuesta esperada:

```json
{
  "prediction": 123.1,
  "prediction_text": "123.1000 calorias",
  "unit": "calorias"
}
```

## Despliegue en Render

1. Subir el proyecto a GitHub.
2. Crear un nuevo Web Service en Render.
3. Conectar el repositorio.
4. Usar:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app`
   - Runtime: `python-3.13.2` si Render lo solicita.

Render tambien puede leer el `Procfile`:

```text
web: gunicorn app:app
```
