# 补丁

两处改动都针对 [vllm-plugin-FL](https://github.com/flagos-ai/vllm-plugin-FL) 的提交 `13eb9be69ecc5b5ca4f79c44e9ee40081eaa1bf0`（分支 `flagos-2026-s2`，Apache-2.0）。它们互相独立，可以只应用其中一处。

| 文件 | 平台 | 作用 |
|---|---|---|
| [metax-attn-host-hoist.patch](metax-attn-host-hoist.patch) | 沐曦 C500 | 改 `flash_attn.py` 一个文件：每层重复构造的累积序列长度，改为每步构造一次 |
| [tianshu-dispatch-hooks.patch](tianshu-dispatch-hooks.patch) | 天数 BI-V150 | 在 `flaggems.py` 和 `iluvatar.py` 里各加一段环境变量开关 |
| [files/triton_unified_attention_fl.py](files/triton_unified_attention_fl.py) | 天数 BI-V150 | 新增文件：vLLM `unified_attention` host 函数的副本，prefill 的 `BLOCK_Q` 可配 |
| [files/triton_attn_fl.py](files/triton_attn_fl.py) | 天数 BI-V150 | 新增文件：把 Triton attention 后端转到上面这份副本 |

## 应用

```sh
git clone --branch flagos-2026-s2 https://github.com/flagos-ai/vllm-plugin-FL
cd vllm-plugin-FL
git checkout 13eb9be69ecc5b5ca4f79c44e9ee40081eaa1bf0

# 沐曦 C500。只需要这一处时，到此为止。
git apply <补丁目录>/metax-attn-host-hoist.patch

# 天数 BI-V150
git apply <补丁目录>/tianshu-dispatch-hooks.patch
mkdir -p vllm_fl/attention
cp <补丁目录>/files/*.py vllm_fl/attention/
```

## 启用

- **沐曦**：补丁应用后即生效，没有开关。
- **天数**：启动服务前设置 `VLLM_FL_TRITON_ATTN_BLOCK_Q=16`。不设时走原生路径，行为与原版相同。

## 确认生效

| 文件 | 补丁态 sha256 前 8 位 | 原版 |
|---|---|---|
| `vllm_fl/dispatch/backends/vendor/metax/impl/attention/flash_attn.py` | `e952822f` | `f81fa552` |
| `vllm_fl/attention/triton_unified_attention_fl.py` | `bf02d388` | 新增文件 |
| `vllm_fl/attention/triton_attn_fl.py` | `7e37691e` | 新增文件 |
| `vllm_fl/dispatch/backends/flaggems/flaggems.py` | `3e2cb5c8` | 本仓未记录 |
| `vllm_fl/dispatch/backends/vendor/iluvatar/iluvatar.py` | `24fb0f9f` | 本仓未记录 |

天数一侧还可以看服务日志：出现 `Using FL TritonAttentionBackend fork (BLOCK_Q=16)` 说明开关生效。沐曦一侧的补丁不改变日志，只认哈希。

运行时从 Python 的 site-packages 加载 `vllm_fl`，不直接读工作区目录。改完工作区文件后，要把它复制到 site-packages 并删掉 `__pycache__`，否则改动不生效。完整的启动、评测和精度命令见[复现说明](../report/reproduce.md)。

源文件注释里的 `#189` 是内部任务编号。
