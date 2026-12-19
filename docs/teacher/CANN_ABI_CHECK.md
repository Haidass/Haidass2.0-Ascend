# CANN / custom-op ABI check (CPU-only)

Checked on 2026-12-19 against the running containers with shell, filesystem, package-metadata, compiler-version, and symbol-inspection commands only. No NPU device or Ascend runtime initialization was used.

## Production image `5540ea7bdcc4`

- Image ID: `sha256:5540ea7bdcc4e62e294aab9e21672b930584b2a9e8fca63914603b456612cc9d`.
- Tag: `vllm-ascend-ops:0.22.1rc1-cann9.0.0-s6`.
- `ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.0.0`; `/usr/local/Ascend/ascend-toolkit/latest` resolves to the same installation.
- The literal `$ASCEND_HOME_PATH/version.cfg` is absent. The authoritative installed-package metadata is `$ASCEND_HOME_PATH/aarch64-linux/ascend_toolkit_install.info`: `package_name=Ascend-cann-toolkit`, `version=9.0.0`, `innerversion=V100R001C10SPC001B250`, `arch=aarch64`, `os=linux`.
- `$ASCEND_HOME_PATH/opp/version.info`: `Version=9.0.0`, timestamp `20260428_134817545`.
- Mounted driver `version.info`: `Version=26.0.rc1`, `Innerversion=V100R001C10SPC001B257`, `ascendhal_version=7.35.23`.
- Python 3.12.13; package metadata: `torch=2.10.0+cpu`, `torch-npu=2.10.0`, `vllm=0.22.1+empty`, `vllm-ascend=0.22.1rc1`. These are metadata reads; `torch_npu` was not imported.

### Compiler availability

Both compilers are already installed in production; they are not exclusive to the development image:

| Image | CANN | `ccec` / `bisheng` | Reported compiler |
|---|---|---|---|
| `5540ea7bdcc4` (production) | 9.0.0 | `/usr/local/Ascend/ascend-toolkit/latest/bin/{ccec,bisheng}` | clang 15.0.5, aarch64, build timestamp 2026-04-25 |
| `tile-acc-910-dev` | 9.2.0-beta.2 | same path | clang 15.0.5, aarch64, build timestamp 2026-08-18 |

The development image's `ascend_toolkit_install.info` reports `innerversion=V100R001C12B086`; its OPP timestamp is `20260826_163105218`. The host itself has neither `ccec` nor `bisheng` on `PATH`.

### `_C_ascend` and recurrent GDN binary locations

- `importlib.util.find_spec("_C_ascend")` returns `None`: `_C_ascend` is a registered `torch.ops` namespace, not a top-level Python module to import.
- `_C_ascend` registration Python extension: `/vllm-workspace/vllm-ascend/vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so`, SHA-256 `29dd05ed9b4c771a7f7afcb3422bdb15830397112db464b0ef1d35e405079054`. Its strings/symbol data contain `_C_ascend`, `npu_recurrent_gated_delta_rule`, its full torch schema, and `vllm_ascend::npu_recurrent_gated_delta_rule`.
- Additional vLLM-Ascend kernel library: `/vllm-workspace/vllm-ascend/vllm_ascend/libvllm_ascend_kernels.so`, SHA-256 `82ff9941d285cfb6d0d04bca23158e33aaaa15b8a1fe0c89b3ee6490d65d4c13`.
- Custom vendor root: `/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer`.
- Recurrent GDN aclnn implementation: `$VENDOR_ROOT/op_api/lib/libcust_opapi.so`, SHA-256 `554dd79eb946a0dc43b05de2fbd92c79d8a6018c43231d0b1f5aca6ec34541a1`. Dynamic symbols include `aclnnRecurrentGatedDeltaRule`, `aclnnRecurrentGatedDeltaRuleGetWorkspaceSize`, and `l0op::RecurrentGatedDeltaRule`.
- Tiling/proto/AICPU libraries live below `$VENDOR_ROOT/op_impl/` and `$VENDOR_ROOT/op_proto/`. The source-built kernel binaries are under the source tree's `csrc/build/binary/ascend910_93/`; the custom package therefore targets the Ascend 910_93 family.

A plain `docker exec` reports `ASCEND_CUSTOM_OPP_PATH` as empty. `vllm_ascend.utils.bootstrap_custom_op_env()` constructs the vendor root above and prepends it to `ASCEND_CUSTOM_OPP_PATH`; with `include_vendor_lib=True` it also prepends `$VENDOR_ROOT/op_api/lib` to `LD_LIBRARY_PATH`. Thus an empty value in a fresh shell is expected and does not describe the already-bootstrapped engine process. Phase 2 must print the value inside the engine process and confirm actual `npu_recurrent_gated_delta_rule` dispatch.

For an explicit Phase-2 shell setup in this production image:

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.0.0
export VENDOR_ROOT=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="$VENDOR_ROOT${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$VENDOR_ROOT/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Phase-2 ABI decision

The production engine and bundled custom package are CANN 9.0.0 artifacts. On the production image, use that matched pair and compile the prototype with its CANN 9.0.0 compiler. A CANN 9.2.0-beta.2 run in `tile-acc-910-dev` requires a clean rebuild of the custom OpDef/aclnn/AscendC package and this prototype; copying the 9.0 binaries into 9.2 is not an ABI-validated configuration. Compiler-only success does not establish runtime or numerical compatibility; those remain Phase-2 NPU gates.
