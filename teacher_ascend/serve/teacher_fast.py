"""Async drop-in teacher with atomic file-queue and optional HTTP batch endpoints."""
import argparse
import asyncio
import json
import os
import signal
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(path)


def parse_sizes(value):
    return [int(item) for item in value.split(",") if item]


class FastTeacher:
    def __init__(self, args):
        self.args = args
        self.worker = args.worker
        self.name = args.name
        self.root = args.queue_root or Path("runs", f"zh69_queue{self.worker}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.start = time.time()
        self.loop = None
        self.llm = None
        self.tokenizer = None
        self.stops = None
        self.httpd = None
        self.active_files = set()

    def engine_config(self):
        args = self.args
        config = dict(
            model=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            enforce_eager=args.enforce_eager,
            dtype="bfloat16",
            gpu_memory_utilization=args.gpu_memory_utilization,
            seed=6400 + self.worker,
            distributed_executor_backend="mp",
            safetensors_load_strategy="eager",
            limit_mm_per_prompt={"image": 0, "video": 0},
            enable_prefix_caching=args.enable_prefix_caching,
            mamba_cache_mode=args.mamba_cache_mode,
            cudagraph_metrics=args.cudagraph_metrics,
            disable_log_stats=False,
            language_model_only=args.language_model_only,
        )
        if args.quantization:
            config["quantization"] = args.quantization
        if not args.enforce_eager:
            config["compilation_config"] = {
                "cudagraph_mode": args.graph_mode,
                "cudagraph_capture_sizes": parse_sizes(args.capture_sizes),
            }
        return config

    def build_engine(self):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        engine = self.engine_config()
        if self.args.profile_dir:
            from vllm.config import ProfilerConfig

            engine["profiler_config"] = ProfilerConfig(
                profiler="torch",
                torch_profiler_dir=str(self.args.profile_dir.resolve()),
                torch_profiler_with_stack=False,
                torch_profiler_record_shapes=True,
                torch_profiler_with_memory=False,
                torch_profiler_use_gzip=True,
            )
        self.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**engine))
        self.tokenizer = self.llm.get_tokenizer()
        self.stops = list({
            token for token in (
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                self.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
            ) if token is not None and token > 0
        })
        print("loaded", self.name, self.worker, time.time() - self.start,
              self.stops, self.args.graph_mode, flush=True)

    async def generate_one(self, prompt, sampling_params):
        request_id = f"teacher-{self.worker}-{time.time_ns()}-{uuid.uuid4().hex}"
        final = None
        async for output in self.llm.generate(prompt, sampling_params, request_id):
            final = output
        if final is None:
            raise RuntimeError("AsyncLLM returned no output")
        answer = final.outputs[0]
        result = dict(text=answer.text.strip(), stop=answer.finish_reason, nt=len(answer.token_ids))
        return result, list(answer.token_ids)

    async def infer(self, batch, include_token_ids=False):
        from vllm import SamplingParams

        messages = batch["messages"]
        prompts = [
            self.tokenizer.apply_chat_template(
                message, tokenize=False, add_generation_prompt=True, enable_thinking=False
            ) for message in messages
        ]
        extra = {}
        if batch.get("pattern"):
            from vllm.sampling_params import StructuredOutputsParams
            extra["structured_outputs"] = StructuredOutputsParams(regex=batch["pattern"])
        temperature = float(batch["temp"])
        sampling_params = SamplingParams(
            max_tokens=int(batch["cap"]),
            temperature=temperature,
            top_p=.94 if temperature else 1.,
            stop_token_ids=self.stops,
            ignore_eos=False,
            **extra,
        )
        started = time.monotonic()
        generated = await asyncio.gather(*(
            self.generate_one(prompt, sampling_params) for prompt in prompts
        ))
        result = dict(
            model=self.name,
            worker=self.worker,
            elapsed=time.monotonic() - started,
            output=[item[0] for item in generated],
        )
        if include_token_ids:
            return result, [{"token_ids": item[1]} for item in generated]
        return result

    async def warmup_and_publish(self):
        warmup = await self.infer(dict(
            messages=[[dict(role="user", content="你好，今天心情如何？")]], temp=0., cap=24
        ))
        save(self.root / "ready.json", dict(
            model=self.name, start=self.start, ready=time.time(), warmup=warmup
        ))
        print(warmup, flush=True)

    async def start_engine(self):
        try:
            self.build_engine()
            await self.warmup_and_publish()
        except Exception:
            if self.args.enforce_eager or self.args.graph_mode == "PIECEWISE" or not self.args.graph_fallback:
                raise
            traceback.print_exc()
            fallback = self.args.graph_fallback
            print(f"graph fallback: {self.args.graph_mode} -> {fallback}", flush=True)
            if self.llm is not None:
                self.llm.shutdown()
                self.llm = None
            self.args.graph_mode = fallback
            self.build_engine()
            await self.warmup_and_publish()

    async def handle_file(self, path, batch):
        result = None
        token_records = None
        profiling = self.args.profile_dir is not None and path.name == self.args.profile_request
        try:
            if profiling:
                await self.llm.start_profile(profile_prefix=self.root.name)
            try:
                if self.args.record_token_ids:
                    result, token_records = await self.infer(batch, include_token_ids=True)
                else:
                    result = await self.infer(batch)
            finally:
                if profiling:
                    await self.llm.stop_profile()
            log = dict(
                end=time.time(), model=self.name, worker=self.worker,
                kind=path.name.split("-")[1], seconds=result["elapsed"],
                count=len(result["output"]), tokens=sum(item["nt"] for item in result["output"]),
            )
            with open(self.root / "stats.jsonl", "a") as stream:
                print(json.dumps(log), file=stream)
            print(log, flush=True)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            traceback.print_exc()
            result = {"error": str(error)[:600]}
        finally:
            if result is not None:
                if token_records is not None:
                    save(path.with_suffix(".tokens.json"), {"records": token_records})
                save(path.with_suffix(".out"), result)
                path.unlink(missing_ok=True)
            self.active_files.discard(path)

    async def file_loop(self, stop):
        pending = set()
        try:
            while not stop.is_set() or pending:
                if not stop.is_set():
                    for path in sorted(self.root.glob("*.req")):
                        if len(pending) >= self.args.max_file_batches:
                            break
                        if path in self.active_files:
                            continue
                        if path.with_suffix(".out").exists():
                            path.unlink(missing_ok=True)
                            continue
                        try:
                            batch = json.loads(path.read_text())
                        except Exception as error:
                            save(path.with_suffix(".out"), {"error": str(error)[:600]})
                            path.unlink(missing_ok=True)
                            continue
                        self.active_files.add(path)
                        pending.add(asyncio.create_task(self.handle_file(path, batch)))
                if pending:
                    done, pending = await asyncio.wait(
                        pending, timeout=self.args.poll_interval,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in done:
                        try:
                            task.result()
                        except Exception:
                            traceback.print_exc()
                else:
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=self.args.poll_interval)
                    except TimeoutError:
                        pass
        finally:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    def start_http(self):
        teacher = self
        loop = self.loop

        class Handler(BaseHTTPRequestHandler):
            def reply(self, status, value):
                payload = json.dumps(value, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                if self.path == "/health":
                    self.reply(200, dict(model=teacher.name, worker=teacher.worker, ready=True))
                else:
                    self.reply(404, {"error": "use GET /health or POST /generate"})

            def do_POST(self):
                if self.path != "/generate":
                    self.reply(404, {"error": "use POST /generate"})
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if size <= 0 or size > 64 * 1024 * 1024:
                        raise ValueError("invalid Content-Length")
                    batch = json.loads(self.rfile.read(size))
                    future = asyncio.run_coroutine_threadsafe(teacher.infer(batch), loop)
                    self.reply(200, future.result())
                except Exception as error:
                    self.reply(500, {"error": str(error)[:600]})

            def log_message(self, fmt, *values):
                print("http", self.client_address[0], fmt % values, flush=True)

        self.httpd = ThreadingHTTPServer((self.args.http_host, self.args.http_port), Handler)
        self.httpd.daemon_threads = True
        thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        thread.start()
        print("http listening", self.httpd.server_address, flush=True)

    async def run(self):
        self.loop = asyncio.get_running_loop()
        stop = asyncio.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.loop.add_signal_handler(sig, stop.set)
        try:
            await self.start_engine()
            if self.args.http_port is not None:
                self.start_http()
            if self.args.http_only:
                await stop.wait()
            else:
                await self.file_loop(stop)
        finally:
            if self.httpd is not None:
                self.httpd.shutdown()
                self.httpd.server_close()
            if self.llm is not None:
                self.llm.shutdown()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("MODEL", "/weights"))
    parser.add_argument("--name", default=os.environ.get("NAME", "Qwen3.8-27B"))
    parser.add_argument("--worker", type=int, default=int(os.environ.get("W", "0")))
    parser.add_argument("--queue-root", type=Path)
    parser.add_argument("--tensor-parallel-size", type=int, choices=(1, 2), default=int(os.environ.get("TP", "2")))
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=96)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.82)
    parser.add_argument("--quantization", choices=("ascend",))
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--graph-mode", choices=("FULL_DECODE_ONLY", "PIECEWISE", "FULL_AND_PIECEWISE"), default="FULL_DECODE_ONLY")
    parser.add_argument("--graph-fallback", choices=("PIECEWISE",), default="PIECEWISE")
    parser.add_argument("--capture-sizes", default="1,2,4,8,16,32,64,96")
    parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mamba-cache-mode", choices=("align",), default="align")
    parser.add_argument("--language-model-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cudagraph-metrics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--http-host", default="0.0.0.0")
    parser.add_argument("--http-port", type=int)
    parser.add_argument("--http-only", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=.12)
    parser.add_argument("--max-file-batches", type=int, default=4)
    parser.add_argument("--record-token-ids", action="store_true")
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--profile-request", default="factory-trace.req")
    args = parser.parse_args()
    if args.max_file_batches < 1:
        parser.error("--max-file-batches must be positive")
    if not parse_sizes(args.capture_sizes):
        parser.error("--capture-sizes must not be empty")
    return args


def main():
    args = arguments()
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_MODELSCOPE", "false")
    os.environ.pop("ASCEND_LAUNCH_BLOCKING", None)
    if args.quantization == "ascend":
        os.environ["HCCL_BUFFSIZE"] = "1024"
    asyncio.run(FastTeacher(args).run())


if __name__ == "__main__":
    main()
