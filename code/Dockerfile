FROM python:3.11.12-slim-bookworm
WORKDIR endosurv-study
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && apt-get clean
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY study.yaml pyproject.toml .
COPY endosurv endosurv
ENTRYPOINT ["python","-m","endosurv.experiments"]
