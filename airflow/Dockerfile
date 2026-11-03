FROM apache/airflow:2.10.5-python3.12
# metadata DB folder (a named volume in docker-compose) must belong to the airflow user
USER root
RUN mkdir -p /opt/airflow/db && chown airflow: /opt/airflow/db
USER airflow
COPY requirements-airflow.txt /tmp/requirements-airflow.txt
RUN pip install --no-cache-dir -r /tmp/requirements-airflow.txt
