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


def int_env(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default

    try:
        return int(raw)
    except ValueError:
        print(f"[config] invalid {name}={raw!r}; using {default}", flush=True)
        return default


MODEL_PATH = os.environ.get("MODEL_PATH", "/model")
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "Qwen3.5-2B")

WARMUP_PAYLOAD_PATH = os.environ.get("WARMUP_PAYLOAD_PATH", "/app/warmup_payload.json")

WAIT_READY_TIMEOUT = int_env("WAIT_READY_TIMEOUT", 420)
WARMUP_TIMEOUT = int_env("WARMUP_TIMEOUT", 45)
EXPOSE_DEADLINE = int_env("EXPOSE_DEADLINE", 520)
MIN_WARMUP_BUDGET = int_env("MIN_WARMUP_BUDGET", 10)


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


def validate_models_response(body):
    data = json.loads(body)
    models = data.get("data", [])

    if not isinstance(models, list) or len(models) == 0:
        raise RuntimeError("/v1/models returned empty model list")

    model_ids = [m.get("id") for m in models if isinstance(m, dict)]

    if SERVED_MODEL_NAME not in model_ids:
        raise RuntimeError(
            f"served model {SERVED_MODEL_NAME!r} not found in /v1/models; got {model_ids}"
        )


def wait_ready(proc):
    health_url = f"http://{INTERNAL_HOST}:{INTERNAL_PORT}/health"
    models_url = f"http://{INTERNAL_HOST}:{INTERNAL_PORT}/v1/models"

    start = time.monotonic()
    next_log_at = 0.0
    last_error = None

    while True:
        elapsed = time.monotonic() - start

        if proc.poll() is not None:
            print(
                f"[ready] vLLM process exited before ready, returncode={proc.returncode}",
                flush=True,
            )
            return False

        if elapsed >= WAIT_READY_TIMEOUT:
            print(
                f"[ready] timeout after {elapsed:.2f}s; last_error={last_error}",
                flush=True,
            )
            return False

        try:
            http_get(health_url, timeout=3)

            body = http_get(models_url, timeout=3)
            validate_models_response(body)

            elapsed = time.monotonic() - start
            print(f"[ready] vLLM ready after {elapsed:.2f}s", flush=True)
            print("[ready] /v1/models:", body[:300], flush=True)
            return True

        except Exception as e:
            last_error = repr(e)
            if elapsed >= next_log_at:
                print(
                    f"[ready] waiting for vLLM... elapsed={elapsed:.2f}s last_error={last_error}",
                    flush=True,
                )
                next_log_at = elapsed + 10.0

            time.sleep(1)


def run_warmup(timeout):
    print(f"[warmup] sending prefix warmup with timeout={timeout}s...", flush=True)
    start = time.monotonic()

    try:
        with open(WARMUP_PAYLOAD_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict):
            raise RuntimeError("warmup payload must be a JSON object")

        payload["model"] = SERVED_MODEL_NAME

        url = f"http://{INTERNAL_HOST}:{INTERNAL_PORT}/v1/chat/completions"
        body = http_post_json(url, payload, timeout=timeout)
        elapsed = time.monotonic() - start
        print(f"[warmup] OK after {elapsed:.2f}s:", body[:500], flush=True)
        return True
    except Exception as e:
        elapsed = time.monotonic() - start
        print(
            f"[warmup] failed after {elapsed:.2f}s, exposing anyway: {repr(e)}",
            flush=True,
        )
        return False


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

        "--max-model-len",
        "32768",

        "--gpu-memory-utilization",
        "0.95",

        "--tensor-parallel-size",
        "1",

        "--enable-prefix-caching",
    ]


def main():
    started_at = time.monotonic()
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

    if not wait_ready(proc):
        print("[main] vLLM was not ready; exiting instead of exposing a broken server", flush=True)
        shutdown(signal.SIGTERM, None)

    elapsed = time.monotonic() - started_at
    remaining = EXPOSE_DEADLINE - elapsed

    if remaining < MIN_WARMUP_BUDGET:
        print(
            f"[warmup] skipped; only {remaining:.2f}s left before expose deadline",
            flush=True,
        )
    else:
        warmup_timeout = min(WARMUP_TIMEOUT, max(1, int(remaining - 2)))
        print(
            f"[warmup] budget={warmup_timeout}s before expose deadline "
            f"(elapsed={elapsed:.2f}s, deadline={EXPOSE_DEADLINE}s)",
            flush=True,
        )
        run_warmup(warmup_timeout)

    elapsed = time.monotonic() - started_at
    print(f"[main] exposing 8000 after readiness + warmup step, elapsed={elapsed:.2f}s", flush=True)
    asyncio.run(start_proxy())


if __name__ == "__main__":
    main()