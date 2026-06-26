from python:3.13-slim

RUN mkdir /data

WORKDIR /data

COPY ./pyproject.toml /data/pyproject.toml

RUN pip install --no-cache-dir .

COPY webui.py /data/webui.py
COPY assets/* /data/assets/
COPY langgraph_app/*.py /data/langgraph_app/
COPY .env /data/.env
COPY config/settings.yaml /data/config/settings.yaml 

EXPOSE 8000
CMD ["chainlit", "run", "webui.py", "--host", "0.0.0.0", "--port", "8000", "--headless", "--debug"]
