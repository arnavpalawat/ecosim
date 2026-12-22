"""The CPU-only flag check of scripts/modal_vllm_checker.py, against canned ``vllm serve --help`` text (no Modal call)."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("modal")  # the script builds its Modal app at import (lazily: no network)

_spec = importlib.util.spec_from_file_location("modal_vllm_checker", Path(__file__).resolve().parents[2] / "scripts" / "modal_vllm_checker.py")
c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c)

HELP = """usage: vllm serve [model_tag] [options]

Frontend:
  --host HOST           Host name.
  --port PORT           Port number.
  --enable-prompt-tokens-details, --no-enable-prompt-tokens-details
                        If set to True, enable prompt_tokens_details in usage.
  --reasoning-parser {deepseek_r1,gemma4,qwen3,qwen4}
                        Select the reasoning parser.
ModelConfig:
  --served-model-name SERVED_MODEL_NAME [SERVED_MODEL_NAME ...]
  --trust-remote-code, --no-trust-remote-code
  --max-model-len MAX_MODEL_LEN
  --attention-config ATTENTION_CONFIG
                        Attention settings; also --attention-config.KEY VALUE.
CacheConfig:
  --gpu-memory-utilization GPU_MEMORY_UTILIZATION
  --kv-cache-dtype {auto,bfloat16,fp8,fp8_e4m3,nvfp4}
  --enable-prefix-caching, --no-enable-prefix-caching
SchedulerConfig:
  --max-num-seqs MAX_NUM_SEQS
  --disable-flashinfer-autotune
  --speculative-config SPECULATIVE_CONFIG
"""
SOURCE = "indexer_kv_dtype\nqwen4\nnvfp4\nmtp\n"


def verdicts(help_text=HELP, source=SOURCE, cmd=None):
    return dict(c.check_cmd(cmd or c._cmd(mtp=True), help_text, source))


def test_help_flags_reads_plain_negated_and_choice_flags():
    f = c.help_flags(HELP)
    assert {"--host", "--no-trust-remote-code", "--kv-cache-dtype", "--attention-config.KEY"} <= f
    assert c.help_flags("see --foo. Or --bar-baz, then x--not-a-flag and --a.b_c") == {"--foo", "--bar-baz", "--a.b_c"}


def test_flag_choices():
    assert c.flag_choices(HELP, "--kv-cache-dtype") == {"auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"}
    assert c.flag_choices(HELP, "--max-model-len") is None
    assert c.flag_choices(HELP, "--reasoning") is None  # a prefix of a flag is not that flag
    listed = "  --kv-cache-dtype ['auto', 'fp8', \"nvfp4\", 'nvfp4_4over6']\n      Data type [see docs]."
    assert c.flag_choices(listed, "--kv-cache-dtype") == {"auto", "fp8", "nvfp4", "nvfp4_4over6"}
    assert dict(c.check_cmd(["--kv-cache-dtype", "nvfp4"], listed))["--kv-cache-dtype nvfp4"] == "OK"
    assert dict(c.check_cmd(["--kv-cache-dtype", "nvfp"], listed, "nvfp"))["--kv-cache-dtype nvfp"].startswith("MISSING")


def test_help_excerpt_starts_at_the_flags_own_line():
    e = c.help_excerpt(HELP, "--kv-cache-dtype", lines=2)
    assert e.splitlines()[0].strip().startswith("--kv-cache-dtype {auto") and len(e.splitlines()) == 2
    assert c.help_excerpt(HELP, "--attention-config", 1).strip() == "--attention-config ATTENTION_CONFIG"
    assert c.help_excerpt(HELP, "--nope") == "(not in the help)"


def test_used_flags_pairs_values_and_switches():
    u = dict(c.used_flags(c._cmd(mtp=True)))
    assert u["--trust-remote-code"] is None and u["--reasoning-parser"] == "qwen4"
    assert u["--kv-cache-dtype"] == c.KV_DTYPE and "--speculative-config" in u
    assert "--speculative-config" not in dict(c.used_flags(c._cmd(mtp=False)))


def test_every_flag_of_the_serve_command_is_ok_on_a_complete_help():
    v = verdicts()
    assert set(v) >= {f for f, _ in c.used_flags(c._cmd(mtp=True))}
    assert all(x.startswith("OK") for x in v.values()), v
    assert v["--reasoning-parser qwen4"] == "OK" and v[f"--kv-cache-dtype {c.KV_DTYPE}"] == "OK"


def test_a_flag_absent_from_the_help_is_missing_even_if_the_sources_name_it():
    h = HELP.replace("  --disable-flashinfer-autotune\n", "")
    assert verdicts(h, SOURCE + "--disable-flashinfer-autotune\ndisable_flashinfer_autotune\n")["--disable-flashinfer-autotune"] == "MISSING"


def test_an_unknown_parser_or_dtype_value_is_missing():
    v = verdicts(HELP.replace(",qwen4}", "}").replace(",nvfp4}", "}"))
    assert v["--reasoning-parser"] == "OK" and v["--reasoning-parser qwen4"].startswith("MISSING")
    assert v["--kv-cache-dtype nvfp4"].startswith("MISSING")


def test_a_value_without_a_choice_list_needs_the_sources():
    h = HELP.replace("{deepseek_r1,gemma4,qwen3,qwen4}", "REASONING_PARSER")
    assert verdicts(h)["--reasoning-parser qwen4"].startswith("OK (no choice list")
    assert verdicts(h, "nvfp4\nindexer_kv_dtype\n")["--reasoning-parser qwen4"] == "MISSING"


def test_dotted_flag_needs_the_group_flag_and_the_key():
    dotted = "--attention-config.indexer_kv_dtype"
    assert verdicts()[dotted].startswith("OK (help lists the group flag")
    assert verdicts(source="qwen4\nnvfp4\n")[dotted] == "MISSING"
    assert verdicts(HELP.replace("--attention-config", "--other-config"))[dotted] == "MISSING"
    assert verdicts(HELP + "  --attention-config.indexer_kv_dtype X\n", "")[dotted] == "OK"


def test_empty_help_fails_everything():
    assert all(x == "MISSING" for x in verdicts("", "").values())


def test_image_is_pinned_by_digest_and_overrides_travel_in_the_image_env():
    assert "@sha256:" in c.IMAGE and len(c.IMAGE_DIGEST) == 7 + 64
    src = Path(c.__file__).read_text()
    for name in ("ECOSIM_CHECKER_MAX_LEN", "ECOSIM_CHECKER_CONCURRENCY", "ECOSIM_CHECKER_KV_DTYPE", "ECOSIM_CHECKER_MTP"):
        assert f'"{name}": ' in src, name
