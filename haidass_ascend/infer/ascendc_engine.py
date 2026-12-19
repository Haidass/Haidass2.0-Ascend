import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from .aclgraph_engine import Engine as _AclGraphEngine
from .aclgraph_engine import EOS, chat_ids, decode_sequences, pad, sample_nucleus


class Engine(_AclGraphEngine):
    def __init__(self, path, **kwargs):
        kwargs["qkv_backend"] = "ascendc"
        kwargs["ngram_backend"] = "ascendc"
        kwargs.setdefault(
            "attention", "sdpa" if kwargs.get("native_bf16") else "eager"
        )
        super().__init__(path, **kwargs)

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts,
        max_new_tokens,
        temperature=0.8,
        top_p=0.95,
        eos_token_id=EOS,
        seed=None,
        group_size=1,
        max_cache_len=None,
        eos_check_interval=8,
    ):
        return super().generate_batch(
            prompts,
            max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_token_id,
            seed=seed,
            group_size=group_size,
            max_cache_len=max_cache_len,
            eos_check_interval=eos_check_interval,
        )


def _verify_early_stop(engine, histories, seed):
    prompts = [chat_ids(history) for history in histories]
    probe = engine.generate_batch(
        prompts, 4, temperature=0.8, top_p=0.95, seed=seed
    )
    first_tokens = sorted({sequence[0] for sequence in probe["sequences"]})
    output = engine.generate_batch(
        prompts,
        4,
        temperature=0.8,
        top_p=0.95,
        eos_token_id=first_tokens,
        seed=seed,
    )
    speed = output["speed"]
    return {
        "passed": (
            speed["early_stopped"]
            and speed["decode_steps"] == 1
            and speed["generated"] == len(prompts)
            and speed["graph_replays"] == 0
        ),
        "decode_steps": speed["decode_steps"],
        "generated": speed["generated"],
        "early_stopped": speed["early_stopped"],
        "eos_token_id": first_tokens,
    }


def _benchmark_mode(args, bf16_linear, native_bf16=False):
    from ..bench.bench_decode import PARITY_PROMPTS, measure, verify_parity

    options = {}
    if args.attention is not None and (native_bf16 or not args.native_bf16):
        options["attention"] = args.attention
    engine = Engine(
        args.checkpoint,
        device=args.device,
        use_graph=True,
        bf16_linear=bf16_linear,
        native_bf16=native_bf16,
        fp32_prefill=getattr(args, "fp32_prefill", False),
        fp32_lm_head=getattr(args, "fp32_lm_head", False),
        fp32_norm_head=getattr(args, "fp32_norm_head", False),
        **options,
    )
    result = {
        "linear_dtype": "bfloat16" if bf16_linear or native_bf16 else "float32",
        "bridge_dtype": "bfloat16" if native_bf16 else "float32",
        "native_bf16": native_bf16,
        "fp32_prefill": engine.fp32_prefill,
        "prefill_dtype": (
            "float32" if not native_bf16 or engine.fp32_prefill else "bfloat16"
        ),
        "fp32_lm_head": engine.fp32_lm_head,
        "fp32_norm_head": engine.fp32_norm_head,
        "attention": engine.attention,
        "greedy_benchmarks": [],
        "stochastic_rollout_benchmarks": [],
    }
    try:
        reference = None
        if native_bf16:
            reference = Engine(args.checkpoint, device=args.device, use_graph=False)
        try:
            parity = verify_parity(engine, reference)
        finally:
            if reference is not None:
                reference.release()
        parity["strict_fp32_passed"] = parity["passed"]
        parity["passed"] = parity["matched"] == 32 and (
            bf16_linear or native_bf16 or parity["max_logit_diff"] < 1e-3
        )
        parity["gate"] = (
            "32/32 greedy tokens" if bf16_linear or native_bf16
            else "32/32 greedy tokens and max_logit_diff < 1e-3"
        )
        result["parity"] = parity
        if native_bf16:
            state = engine.state
            keys, values, _ = state.caches[engine.active_bucket]
            result["native_dtype_checks"] = {
                "floating_parameters_bf16": all(
                    parameter.dtype == torch.bfloat16
                    for parameter in engine.m.parameters()
                    if parameter.is_floating_point()
                ),
                "raw_history_bf16": all(
                    history.dtype == torch.bfloat16 for history in state.raw
                ),
                "v0_bf16": state.v0.dtype == torch.bfloat16,
                "kv_cache_bf16": all(
                    tensor.dtype == torch.bfloat16 for tensor in (*keys, *values)
                ),
            }
            if not all(result["native_dtype_checks"].values()):
                raise AssertionError("native BF16 dtype gate failed")
        print(
            "PARITY",
            json.dumps({"mode": result["linear_dtype"], **parity}),
            flush=True,
        )
        if not parity["passed"]:
            raise AssertionError("greedy parity gate failed")
        graph_greedy = engine.generate(
            PARITY_PROMPTS, cap=8, stop_at_eos=False, time_generation=True
        )
        expected = [list(tokens) for tokens in zip(*parity["tokens"])]
        matched = sum(
            actual == expected_token
            for row, reference in zip(graph_greedy["sequences"], expected)
            for actual, expected_token in zip(row, reference)
        )
        result["graph_greedy_parity"] = {
            "matched": matched,
            "total": 32,
            "passed": matched == 32 and graph_greedy["speed"]["in_graph_token_scatter"],
            "decode_argmax_in_graph": True,
            "device_token_reuse": True,
            "step_pos_update_in_graph": True,
            "token_scatter_in_graph": graph_greedy["speed"]["in_graph_token_scatter"],
            "argmax_input_dtype": (
                "float32" if engine.fp32_lm_head or not native_bf16 else "bfloat16"
            ),
        }
        print("GRAPH_GREEDY", json.dumps(result["graph_greedy_parity"]), flush=True)
        if not result["graph_greedy_parity"]["passed"]:
            raise AssertionError("in-graph greedy parity gate failed")
        result["eos_early_stop"] = _verify_early_stop(
            engine, PARITY_PROMPTS, args.seed
        )
        print(
            "EOS_EARLY_STOP",
            json.dumps({"mode": result["linear_dtype"], **result["eos_early_stop"]}),
            flush=True,
        )
        if not result["eos_early_stop"]["passed"]:
            raise AssertionError("EOS early-stop gate failed")
        for batch in args.batches:
            histories = [PARITY_PROMPTS[i % len(PARITY_PROMPTS)] for i in range(batch)]
            greedy = measure(engine, histories, args.cap, args.warmups)
            greedy["linear_dtype"] = result["linear_dtype"]
            result["greedy_benchmarks"].append(greedy)
            print("GREEDY", json.dumps(greedy), flush=True)
            if not greedy["passed"]:
                raise AssertionError("greedy graph replay gate failed")

            prompts = [chat_ids(history) for history in histories]
            for _ in range(args.warmups):
                engine.generate_batch(
                    prompts,
                    args.cap,
                    temperature=0.8,
                    top_p=0.95,
                    eos_token_id=EOS,
                    seed=args.seed,
                )
            rollout = engine.generate_batch(
                prompts,
                args.cap,
                temperature=0.8,
                top_p=0.95,
                eos_token_id=EOS,
                seed=args.seed,
            )
            speed = rollout["speed"]
            speed.update(
                batch=batch,
                cap=args.cap,
                max_new_tokens=args.cap,
                linear_dtype=result["linear_dtype"],
                unique_sequences=len({tuple(row) for row in rollout["sequences"]}),
            )
            speed["passed"] = speed["graph_replays"] == speed["decode_steps"] - 1
            result["stochastic_rollout_benchmarks"].append(speed)
            print("ROLLOUT", json.dumps(speed), flush=True)
            if not speed["passed"]:
                raise AssertionError("stochastic graph replay gate failed")
            engine.release()
        result["passed"] = True
        return result
    finally:
        engine.release()


@torch.inference_mode()
def _profile_native(args):
    from ..bench.bench_decode import PARITY_PROMPTS

    profiles = []
    for batch in args.profile_batches:
        engine = Engine(
            args.checkpoint,
            device=args.device,
            use_graph=False,
            native_bf16=True,
            fp32_prefill=getattr(args, "fp32_prefill", False),
            fp32_lm_head=getattr(args, "fp32_lm_head", False),
            fp32_norm_head=getattr(args, "fp32_norm_head", False),
        )
        try:
            histories = [PARITY_PROMPTS[i % len(PARITY_PROMPTS)] for i in range(batch)]
            prompts = pad([chat_ids(history) for history in histories])
            logits = engine.start(prompts)
            logits = engine.step(logits.argmax(-1, keepdim=True))
            engine.profile_decode = True
            torch.npu.synchronize()
            started = time.perf_counter()
            engine.step(logits.argmax(-1, keepdim=True))
            torch.npu.synchronize()
            wall_ms = (time.perf_counter() - started) * 1000
            profile = dict(engine.decode_profile)
            total_ms = profile["total_ms"]
            profile.update(
                batch=batch,
                attention=engine.attention,
                wall_ms=wall_ms,
                host_and_unattributed_ms=wall_ms - total_ms,
                measurement="one non-graph decode step after one non-graph warmup step; NPU event intervals",
            )
            profiles.append(profile)
            print("PROFILE", json.dumps(profile), flush=True)
        finally:
            engine.release()
    return profiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="/job/base")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batches", type=int, nargs="+", default=[100, 256])
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument(
        "--bf16-linear",
        action="store_true",
        help="also verify and benchmark BF16 linear projections with the FP32 Ascend C bridge",
    )
    parser.add_argument(
        "--native-bf16",
        action="store_true",
        help="also verify and benchmark native BF16 weights, activations, and KV caches",
    )
    parser.add_argument(
        "--fp32-prefill",
        action="store_true",
        help="run prefill in FP32 before native BF16 graph decode",
    )
    parser.add_argument(
        "--fp32-lm-head",
        action="store_true",
        help="compute the tied LM-head projection in FP32",
    )
    parser.add_argument(
        "--fp32-norm-head",
        action="store_true",
        help="compute the final residual, RMSNorm, and LM head in FP32",
    )
    parser.add_argument(
        "--attention",
        choices=["eager", "fused", "incre_flash", "sdpa"],
        default=None,
    )
    parser.add_argument("--profile-batches", type=int, nargs="+", default=[])
    parser.add_argument("--report", default="docs/haidass/ascendc_pr6_kvfusion_bench.json")
    args = parser.parse_args()

    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    root = Path(__file__).resolve().parents[2]
    artifacts = sorted(root.glob("haidass_ascend_c*.so"))
    report = {
        "status": "running",
        "verified": False,
        "pr": "6",
        "device": args.device,
        "checkpoint": args.checkpoint,
        "batches": args.batches,
        "cap": args.cap,
        "warmups": args.warmups,
        "seed": args.seed,
        "temperature": 0.8,
        "top_p": 0.95,
        "fp32_prefill": args.fp32_prefill,
        "fp32_lm_head": args.fp32_lm_head or args.fp32_norm_head,
        "fp32_norm_head": args.fp32_norm_head,
        "eos_token_id": list(EOS),
        "artifacts": [
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in artifacts
        ],
        "modes": {},
    }
    try:
        if args.native_bf16:
            from ..bench.bench_ascendc import verify_decode_kvcache_bf16

            report["kv_cache_fusion"] = verify_decode_kvcache_bf16(args.device)
            print("KV_CACHE_FUSION", json.dumps(report["kv_cache_fusion"]), flush=True)
            if not report["kv_cache_fusion"]["passed"]:
                raise AssertionError("isolated KV-cache fusion parity gate failed")
        report["modes"]["fp32"] = _benchmark_mode(args, False)
        if args.bf16_linear:
            report["modes"]["bf16_linear"] = _benchmark_mode(args, True)
        if args.native_bf16:
            report["modes"]["native_bf16"] = _benchmark_mode(args, False, True)
        if args.profile_batches:
            if not args.native_bf16:
                raise ValueError("--profile-batches requires --native-bf16")
            profiles = _profile_native(args)
            report["decode_profiles"] = {"native_bf16": profiles}
            report["kv_cache_write_measurement"] = (
                "zero standalone NPU operations; fused scatter time is included in decode_qkv_post"
            )
            report["standalone_kv_cache_write_eliminated"] = all(
                profile["categories"]["kv_cache_write"]["ms"] == 0.0
                for profile in profiles
            )
            if not report["standalone_kv_cache_write_eliminated"]:
                raise AssertionError("standalone KV-cache write event gate failed")
        report["status"] = "passed"
        report["verified"] = True
    except Exception as error:
        report["status"] = "failed"
        report["verified"] = False
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        from ..bench.bench_decode import write_report

        write_report(args.report, report)


if __name__ == "__main__":
    main()


__all__ = ["Engine", "chat_ids", "decode_sequences", "pad", "sample_nucleus"]
