FROM vllm/vllm-openai:v0.22.1

WORKDIR /app

COPY warmup_server.py /app/warmup_server.py
COPY warmup_payload.json /app/warmup_payload.json

ENTRYPOINT ["python3", "/app/warmup_server.py"]