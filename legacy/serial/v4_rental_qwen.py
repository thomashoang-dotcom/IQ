"""Run IQ v4's original local language pipeline with a pinned Qwen3 GGUF on CPU."""
from __future__ import annotations

from collections import Counter
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid


MODEL_REPO = "Qwen/Qwen3-8B-GGUF"
MODEL_REVISION = "6a569868d07d3bd59e8b97fb001bf8c0b254bb20"
CHAT_TEMPLATE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
MODEL_FILENAME = "Qwen3-8B-Q4_K_M.gguf"
MODEL_BYTES = 5_027_783_488
MODEL_SHA256 = "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_FILENAME}"
MAX_INPUT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 512
CONTEXT_TOKENS = MAX_INPUT_TOKENS + MAX_OUTPUT_TOKENS
SERVER_HOST = "127.0.0.1"
_PATCH_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class QwenCPUBackend:
    """Bind the original v4 JSON validator to a CPU-only llama-server process.

    The original generate_json implementation still owns validation and its
    one repair attempt. Only the low-level generate_text function is replaced
    while the process-wide context is active. Run one benchmark worker per
    process when this context is active.
    """

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        llama_server: str | Path | None = None,
        threads: int | None = None,
        slots: int = 1,
        slot_context: int = CONTEXT_TOKENS,
        startup_timeout: float = 180,
        request_timeout: float = 240,
    ) -> None:
        self.gguf_path = Path(gguf_path).expanduser().resolve()
        self.executable = str(llama_server or "llama-server")
        self.threads = min(4, os.cpu_count() or 1) if threads is None else threads
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("CPU model thread count must be a positive integer.")
        if type(slots) is not int or slots < 1:
            raise ValueError("CPU model slot count must be a positive integer.")
        self.slots = slots
        if type(slot_context) is not int or slot_context <= MAX_OUTPUT_TOKENS:
            raise ValueError("CPU slot context must be an integer larger than the output-token limit.")
        self.slot_context = slot_context
        if not 0 < startup_timeout or not 0 < request_timeout:
            raise ValueError("CPU model timeouts must be positive.")
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self._process: subprocess.Popen | None = None
        self._logs = None
        self._port = 0
        self._local = None
        self._original = None
        self._provenance: dict = {}
        self._final_stats: dict = {}

    @property
    def port(self) -> int:
        return self._port

    def _json_request(
        self, path: str, payload: dict | None = None, *, timeout: float | None = None
    ) -> dict:
        connection = http.client.HTTPConnection(
            SERVER_HOST, self._port, timeout=self.request_timeout if timeout is None else timeout
        )
        try:
            body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            connection.request(
                "GET" if payload is None else "POST", path, body=body,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            payload_bytes = response.read()
            if response.status != 200:
                detail = payload_bytes[:600].decode("utf-8", errors="replace").strip()
                suffix = f" {detail}" if detail else ""
                raise RuntimeError(f"llama-server {path} returned HTTP {response.status}.{suffix}")
            result = json.loads(payload_bytes)
            if not isinstance(result, dict):
                raise RuntimeError(f"llama-server {path} returned an unexpected JSON response.")
            return result
        except (OSError, http.client.HTTPException) as error:
            raise RuntimeError(f"llama-server {path} connection failed ({type(error).__name__}): {error}") from error
        finally:
            connection.close()

    def log_tail(self, limit: int = 8000) -> str:
        if self._logs is None:
            return ""
        descriptor = self._logs.fileno()
        offset = max(0, os.fstat(descriptor).st_size - limit)
        return os.pread(descriptor, limit, offset).decode("utf-8", errors="replace")

    def exit_code(self) -> int | None:
        return self._process.poll() if self._process is not None else None

    def _start(self) -> None:
        verification_started = time.perf_counter()
        if not self.gguf_path.is_file():
            raise RuntimeError(f"Local model file is missing. Provide {MODEL_FILENAME} from {MODEL_REPO}.")
        if self.gguf_path.stat().st_size != MODEL_BYTES or _sha256(self.gguf_path) != MODEL_SHA256:
            raise RuntimeError("The local GGUF does not match the pinned Qwen3-8B Q4_K_M artifact.")
        verification_seconds = time.perf_counter() - verification_started
        executable = shutil.which(str(Path(self.executable).expanduser()))
        if executable is None:
            raise RuntimeError("Provide a compatible llama-server executable or put it on PATH.")
        server = Path(executable).resolve()
        try:
            version = subprocess.run(
                [str(server), "--version"], capture_output=True, text=True, timeout=20, check=True
            )
        except subprocess.SubprocessError as error:
            raise RuntimeError("Could not determine the llama-server executable version.") from error
        match = re.search(r"(?mi)^version:\s*([^\r\n]+)", version.stdout + "\n" + version.stderr)
        if match is None:
            raise RuntimeError("The llama-server executable did not report a recognizable version.")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as address:
            address.bind((SERVER_HOST, 0))
            self._port = address.getsockname()[1]
        alias = f"iq-v4-qwen3-8b-{uuid.uuid4().hex}"
        command = [
            str(server), "--model", str(self.gguf_path), "--alias", alias,
            "--host", SERVER_HOST, "--port", str(self._port),
            "--n-gpu-layers", "0", "--parallel", str(self.slots),
            "--ctx-size", str(self.slot_context * self.slots),
            "--threads", str(self.threads), "--threads-batch", str(self.threads),
            "--no-webui", "--no-context-shift", "--no-warmup",
        ]
        if self.slots > 1:
            command.append("--cont-batching")
        self._logs = tempfile.TemporaryFile()
        started = time.perf_counter()
        self._process = subprocess.Popen(command, stdout=self._logs, stderr=subprocess.STDOUT)
        deadline = started + self.startup_timeout
        last_error = None
        while time.perf_counter() < deadline:
            if self._process.poll() is not None:
                break
            try:
                self._json_request("/health", timeout=2)
                models = self._json_request("/v1/models", timeout=2)
                if any(model.get("id") == alias for model in models.get("data", [])):
                    break
            except (OSError, ValueError, RuntimeError, http.client.HTTPException) as error:
                last_error = error
            time.sleep(0.2)
        else:
            raise RuntimeError(f"llama-server did not become healthy before the startup timeout: {last_error}\n"
                               f"{self.log_tail(2500)}")
        if self._process.poll() is not None:
            raise RuntimeError(f"llama-server exited during model loading with code {self.exit_code()}.\n"
                               f"{self.log_tail(2500)}")
        self._provenance = {
            "backend": "llama_cpp_gguf_cpu",
            "model_id": MODEL_REPO,
            "model_revision": MODEL_REVISION,
            "model_file": MODEL_FILENAME,
            "model_bytes": MODEL_BYTES,
            "model_sha256": MODEL_SHA256,
            "quantization": "Q4_K_M",
            "device": "cpu",
            "gpu_layers": 0,
            "cpu_threads": self.threads,
            "llama_server_version": match.group(1).strip(),
            "llama_server_sha256": _sha256(server),
            "max_input_tokens": MAX_INPUT_TOKENS,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "context_tokens": self.slot_context,
            "server_context_tokens": self.slot_context * self.slots,
            "server_slots": self.slots,
            "concurrent_continuous_batching": self.slots > 1,
            "enable_thinking": False,
            "do_sample": False,
            "cache_prompt": False,
            "chat_template_revision": CHAT_TEMPLATE_REVISION,
            "file_verification_seconds": verification_seconds,
            "model_load_seconds": time.perf_counter() - started,
            "local_files_only": True,
            "hosted_inference_calls": 0,
        }

    def _stop(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._process = None
        if self._logs is not None:
            self._logs.close()
            self._logs = None

    def _begin_context(self) -> None:
        from utility_compare import local_llm

        if not _PATCH_LOCK.acquire(blocking=False):
            raise RuntimeError("Another Qwen CPU backend is active in this process.")
        self._local = local_llm
        self._final_stats = {}

    def _bind_generation(self, *, model_loads: int) -> None:
        local = self._local
        self._original = local.generate_text, local._STATS, local._LAST_PROVENANCE
        local.generate_text = self.generate_text
        local._STATS = Counter(model_loads=model_loads)
        local._LAST_PROVENANCE = self._provenance

    def __enter__(self) -> QwenCPUBackend:
        self._begin_context()
        try:
            self._start()
            self._bind_generation(model_loads=1)
            local_llm = self._local
            started = time.perf_counter()
            self.generate_text("Reply with OK.", max_new_tokens=8)
            self._provenance["warmup_seconds"] = time.perf_counter() - started
            self._provenance["warmup_generation_calls"] = 1
            self._provenance["warmup_input_tokens"] = local_llm._STATS["input_tokens"]
            self._provenance["warmup_output_tokens"] = local_llm._STATS["output_tokens"]
            local_llm._STATS = Counter(model_loads=1)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if self._original is not None:
                self._final_stats = self._local.stats()
                self._local.generate_text, self._local._STATS, self._local._LAST_PROVENANCE = self._original
                self._original = None
            self._stop()
        finally:
            self._local = None
            _PATCH_LOCK.release()

    def _matches_model(self, model_name: str | Path) -> bool:
        return Path(model_name).expanduser().resolve() == self.gguf_path

    def generate_text(
        self, prompt: str, model_name: str | Path | None = None, max_new_tokens: int = 256
    ) -> str:
        if self._original is None or self._local is None:
            raise RuntimeError("Enter the Qwen CPU backend context before generating text.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Local-model prompt must be nonempty text.")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_OUTPUT_TOKENS:
            raise ValueError(f"max_new_tokens must be in [1,{MAX_OUTPUT_TOKENS}].")
        default = self._local.DEFAULT_LOCAL_MODEL
        if model_name is not None and str(model_name) != default and not self._matches_model(model_name):
            raise ValueError("The requested model path does not match the loaded pinned Qwen GGUF.")
        # This is the pinned Qwen3 chat template for one user turn, no tools,
        # add_generation_prompt=True and enable_thinking=False, as in v4.
        rendered = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        started = time.perf_counter()
        try:
            tokenized = self._json_request(
                "/tokenize", {"content": rendered, "add_special": False, "parse_special": True}
            )
            tokens = tokenized.get("tokens")
            if not isinstance(tokens, list) or not tokens or not all(type(token) is int for token in tokens):
                raise RuntimeError("llama-server returned an invalid prompt-token sequence.")
            if len(tokens) > MAX_INPUT_TOKENS:
                raise RuntimeError(f"Input has {len(tokens)} tokens. The limit is {MAX_INPUT_TOKENS} without truncation.")
            if len(tokens) + max_new_tokens > self.slot_context:
                raise RuntimeError(f"Prompt and requested output need {len(tokens) + max_new_tokens} tokens. "
                                   f"The configured slot has {self.slot_context} without truncation.")
            result = self._json_request("/completion", {
                "prompt": tokens,
                "n_predict": max_new_tokens,
                "stream": False,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 50,
                "seed": 0,
                "cache_prompt": False,
            })
            output_count = result.get("tokens_predicted")
            content = result.get("content")
            if (result.get("truncated") is not False or result.get("tokens_evaluated") != len(tokens)
                    or type(output_count) is not int or not 1 <= output_count <= max_new_tokens
                    or not isinstance(content, str)):
                raise RuntimeError("llama-server /completion did not confirm untruncated generation "
                                   f"(input={len(tokens)}, evaluated={result.get('tokens_evaluated')!r}, "
                                   f"predicted={output_count!r}, max_output={max_new_tokens}, "
                                   f"truncated={result.get('truncated')!r}, stop={result.get('stop_type')!r}).")
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as error:
            raise self._local.LocalModelError(f"Qwen CPU inference failed. {error}") from error
        counters = self._local._STATS
        counters["generation_calls"] += 1
        counters["input_tokens"] += len(tokens)
        counters["output_tokens"] += output_count
        counters["generation_milliseconds"] += int(1000 * (time.perf_counter() - started))
        answer = self._local._strip_thinking(content)
        if not answer:
            raise self._local.LocalOutputValidationError("The local model produced no usable response text.")
        return answer

    def provenance(self) -> dict:
        return dict(self._provenance)

    def stats(self) -> dict:
        return self._local.stats() if self._original is not None else dict(self._final_stats)


class SharedQwenCPUClient(QwenCPUBackend):
    """Use a parent-owned loopback server with independent counters in this process."""

    def __init__(self, port: int, provenance: dict, *, request_timeout: float = 240) -> None:
        if type(port) is not int or not 0 < port < 65536:
            raise ValueError("The shared Qwen CPU server must have a valid loopback port.")
        if provenance.get("model_sha256") != MODEL_SHA256:
            raise ValueError("The shared Qwen CPU server must use the pinned GGUF artifact.")
        super().__init__(MODEL_FILENAME, request_timeout=request_timeout,
                         slots=provenance.get("server_slots", 1),
                         slot_context=provenance.get("context_tokens", CONTEXT_TOKENS))
        self._port = port
        self._provenance = {**provenance, "transport": "shared_loopback_worker"}

    def __enter__(self) -> SharedQwenCPUClient:
        self._begin_context()
        try:
            self._bind_generation(model_loads=0)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _stop(self) -> None:
        # The parent owns the server and keeps it alive for other workers.
        pass

    def _matches_model(self, model_name: str | Path) -> bool:
        return Path(model_name).name == self._provenance["model_file"]
