# Step 1: Configurar MLflow para Logear en SQLite Database

Para apuntar MLflow a la base de datos SQLite local, debe establecer la variable de entorno. 
Esto creará un archivo de base de datos SQLite () en el directorio actual. 
Puede especificar una ruta de acceso diferente si desea almacenar el archivo de base de datos en una ubicación diferente. `MLFLOW_TRACKING_URI` `sqlite:///mlruns.db` `mlruns.db`
1. Abrir una terminal en VS Code (bash)
2. Crear la variable de entorno `MLFLOW_TRACKING_URI`, ejecutar lo siguiente:`export MLFLOW_TRACKING_URI=sqlite:///mlruns.db`

📌 ¿Qué estamos haciendo?:
Estamos definiendo una variable de entorno llamada MLFLOW_TRACKING_URI, que le indica a MLflow dónde almacenar y recuperar los experimentos. En este caso, usamos una base de datos SQLite (mlruns.db).

🛠 ¿Cómo afecta a MLflow?
- Cada vez que ejecutamos MLflow Tracking, los experimentos se registrarán en mlruns.db en lugar de archivos en el sistema sin orden o estructura.
- Evita tener que especificar la URI en cada script Python o comando MLflow.
3. Validar que la variable de entorno fue creada: `echo $MLFLOW_TRACKING_URI`

![image](https://github.com/user-attachments/assets/2bc6ba4f-ebea-46f0-8306-d83aa9aef8dd)

Nota: Para usar una base de datos SQLite, MLflow crea automáticamente una nueva base de datos en caso no exista.

# Step 2: Ejecutamos un experimento

Creamos un script `test_tracking_localdb.py` con las siguientes lineas de código:

```
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

# Si ya configuraste la variable de entorno MLFLOW_TRACKING_URI, no es necesario establecerla aquí.
# en este caso la varaible de entorno fue
# export MLFLOW_TRACKING_URI=sqlite:///mlruns.db
# mlflow.set_tracking_uri()  

mlflow.set_experiment("Diabetes_Prediction")
mlflow.sklearn.autolog()

# Cargar datos
data = load_diabetes()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target)

# Iniciar experimento
with mlflow.start_run():
    model = RandomForestRegressor()
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)

    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_metric("score", score)
    mlflow.sklearn.log_model(model, "model")

print("¡Ejecución registrada en MLflow y con Tracking Server SQLite local!")
```

En seguida, ejecutamos el script `test_tracking_localdb.py`

# Step 3: Veamos el registro en la UI de seguimiento

Una vez finalizado el trabajo de entrenamiento, puede ejecutar el siguiente comando para iniciar la interfaz de usuario de MLflow (tendrá que especificar la ruta de acceso al archivo de base de datos SQLite con la opción):--backend-store-uri

En la terminal ejecutamos lo siguiente:
`mlflow ui --port 8080 --backend-store-uri sqlite:///mlruns.db`

# Step 4: Validar el tracking en SQ Lite
1. Desde una terminal (bash) ejecutamos la consola de SQLite: `sqlite3 mlruns.db`
2. Verificamos los experimentos creados: `SELECT * FROM experiments;`

# Step 5: Restablecer el MLflow Tranking Server:
Si configuraste MLflow con un servidor remoto, puedes restablecerlo al modo local con la siguiente configuración
1. Eliminar la variable de entorno (esto hará que MLflow use archivos locales) `unset MLFLOW_TRACKING_URI`
2. Configurar MLflow para usar almacenamiento local: `export MLFLOW_TRACKING_URI=file:///mlruns`

Con esta configuración, los experimentos se almacenarán en la carpeta mlruns en tu sistema de archivos.

3. Iniciar el Tracking Server en localhost: `mlflow ui --backend-store-uri file:///mlruns --port 5000`
4. Luego, accede desde tu navegador: `http://127.0.0.1:5000`