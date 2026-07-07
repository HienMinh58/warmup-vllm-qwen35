import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request


INTERNAL_HOST = "127.0.0.1"
INTERNAL_PORT = 8001

EXTERNAL_HOST = "0.0.0.0"
EXTERNAL_PORT = 8000

MODEL_PATH = os.environ.get("MODEL_PATH", "/model")
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "Qwen3.5-2B")

WARMUP_PAYLOAD_PATH = "/app/warmup_payload.json"

WAIT_READY_TIMEOUT = 420
WARMUP_TIMEOUT = 180


def http_get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def http_post_json(url, payload, timeout=180):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def wait_ready():
    url = f"http://{INTERNAL_HOST}:{INTERNAL_PORT}/v1/models"
    start = time.time()

    while time.time() - start < WAIT_READY_TIMEOUT:
        try:
            body = http_get(url, timeout=3)
            print("[warmup] vLLM ready:", body[:300], flush=True)
            return True
        except Exception as e:
            print("[warmup] waiting:", repr(e), flush=True)
            time.sleep(2)

    print("[warmup] vLLM not ready before timeout", flush=True)
    return False


def run_warmup():
    with open(WARMUP_PAYLOAD_PATH, "r", encoding="utf-8") as f:
        payload = json.load(f)

    payload["model"] = SERVED_MODEL_NAME

    url = f"http://{INTERNAL_HOST}:{INTERNAL_PORT}/v1/chat/completions"

    print("[warmup] sending prefix warmup...", flush=True)
    start = time.time()

    try:
        body = http_post_json(url, payload, timeout=WARMUP_TIMEOUT)
        print("[warmup] OK:", body[:500], flush=True)
    except Exception as e:
        print("[warmup] failed, exposing anyway:", repr(e), flush=True)

    print(f"[warmup] elapsed: {time.time() - start:.2f}s", flush=True)


async def pipe(reader, writer):
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except Exception:
        pass
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass


async def handle_proxy(client_reader, client_writer):
    try:
        server_reader, server_writer = await asyncio.open_connection(
            INTERNAL_HOST,
            INTERNAL_PORT,
        )
    except Exception as e:
        print("[proxy] internal connect failed:", repr(e), flush=True)
        client_writer.close()
        await client_writer.wait_closed()
        return

    await asyncio.gather(
        pipe(client_reader, server_writer),
        pipe(server_reader, client_writer),
    )


async def start_proxy():
    server = await asyncio.start_server(
        handle_proxy,
        EXTERNAL_HOST,
        EXTERNAL_PORT,
    )

    print("[proxy] external port 8000 opened", flush=True)

    async with server:
        await server.serve_forever()


def build_vllm_cmd():
    return [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",

        "--model",
        MODEL_PATH,

        "--served-model-name",
        SERVED_MODEL_NAME,

        "--host",
        INTERNAL_HOST,

        "--port",
        str(INTERNAL_PORT),

        # best checkpoint hiện tại
        "--max-model-len",
        "32768",

        "--gpu-memory-utilization",
        "0.95",

        "--tensor-parallel-size",
        "1",

        "--enable-prefix-caching",
    ]


def main():
    cmd = build_vllm_cmd()
    print("[main] starting vLLM:", " ".join(cmd), flush=True)

    proc = subprocess.Popen(cmd)

    def shutdown(signum, frame):
        print("[main] shutdown:", signum, flush=True)
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    if wait_ready():
        run_warmup()
    else:
        print("[main] opening proxy without warmup due to timeout", flush=True)

    print("[main] exposing 8000 after warmup step", flush=True)
    asyncio.run(start_proxy())


if __name__ == "__main__":
    main()