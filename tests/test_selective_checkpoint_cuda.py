"""Focused CUDA validation of the actual Qwen3/PEFT/AdamW8bit resume path.

Requires a Slurm GPU allocation. Uses a tiny randomly initialized Qwen3 model;
no pretrained checkpoint or dataset is downloaded. A GPU validation job must
assert zero skipped tests, because CPU-only invocations intentionally skip.
"""
import json

import pytest
import torch

from ttt.ttt.selective_checkpoint import SelectiveCheckpoint
from ttt.ttt.selective_loss import parse_selective_settings
from ttt.ttt.selective_update import selective_kl_update


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocation required")


def _make_model():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(8317)
    torch.cuda.manual_seed_all(8317)
    config = Qwen3Config(
        vocab_size=64, hidden_size=256, intermediate_size=512,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        head_dim=64, max_position_embeddings=64, attention_dropout=0.0,
        use_cache=False, attn_implementation="eager",
    )
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    base = Qwen3ForCausalLM(config).to(dtype=dtype)
    model = get_peft_model(base, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none", task_type="CAUSAL_LM",
    )).to("cuda:0")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return model


def _optimizer(model):
    import bitsandbytes as bnb

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    # Every 32x256/256x32 LoRA matrix exceeds BNB's default4096 threshold.
    assert trainable and all(parameter.numel() > 4096 for parameter in trainable)
    return bnb.optim.AdamW8bit(trainable, lr=1e-4, weight_decay=0.0, min_8bit_size=4096)


def _assert_quantized_state(optimizer, expected_step):
    assert optimizer.state
    for state in optimizer.state.values():
        assert state["step"] == expected_step
        for key in ("state1", "state2"):
            assert state[key].dtype == torch.uint8
            assert state[key].is_cuda
            assert state[key].numel() > 4096
        assert state["absmax1"].is_cuda and state["absmax2"].is_cuda
        assert torch.isfinite(state["absmax1"]).all()
        assert torch.isfinite(state["absmax2"]).all()


def _update(model, optimizer, step):
    settings = parse_selective_settings({
        "variant": "selective_bounded", "alpha": 0.5, "chunk_size": 16,
        "mask": "all_gen", "weight_scheme": "uniform", "prob_clip": 1e-6,
        "gate": {"mode": "entropy", "entropy_threshold": 1.0,
                 "max_token_prob": 0.95, "seed": 1000},
    })
    result = selective_kl_update(
        model, optimizer, [1, 2, 3],
        [{"token_ids": list(range(4 + step, 20 + step))},
         {"token_ids": list(range(21 + step, 37 + step))}],
        max_seq_len=32, micro_batch=1, max_grad_norm=1.0,
        kl_weight=1.5, settings=settings, device=torch.device("cuda:0"),
        step_seed=1000 + step * 8, kl_chunk_size=16,
    )
    torch.cuda.synchronize()
    assert not result["selective"]["update_skipped"]
    assert result["selective"]["grad_norm_before_clip"] > 0
    assert all(torch.isfinite(torch.tensor(result[key])) for key in ("loss", "nl", "kl"))
    return result


def _trace(pdir, step, result):
    with (pdir / "rollouts.jsonl").open("a") as handle:
        handle.write(json.dumps({"iter": step, "n_sampled": 2}) + "\n")
    return {"iter": step, "n_sampled": 2, "stopped": False, "loss": result["loss"]}


def test_qwen3_bfloat16_adamw8bit_resume_matches_uninterrupted_second_update(tmp_path):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from peft.utils import load_peft_weights

    model = _make_model()
    optimizer = _optimizer(model)
    device = torch.device("cuda:0")
    base_state = {name: parameter.detach().cpu().clone()
                  for name, parameter in model.named_parameters() if not parameter.requires_grad}
    checkpoint = SelectiveCheckpoint(tmp_path)
    checkpoint.commit(model, optimizer, next_iter=0, device=device)
    first = _update(model, optimizer, 0)
    _assert_quantized_state(optimizer, 1)
    checkpoint.commit(model, optimizer, next_iter=1, device=device,
                      train_record=_trace(tmp_path, 0, first))
    # Capture the actual compressed moments before the reference second step.
    saved_moments = [
        {key: state[key].clone() for key in ("state1", "state2", "absmax1", "absmax2")}
        for state in optimizer.state.values()
    ]
    reference_second = _update(model, optimizer, 1)
    expected_adapter = {name: value.detach().clone()
                        for name, value in get_peft_model_state_dict(model).items()}
    _assert_quantized_state(optimizer, 2)

    resumed_model = _make_model()
    for name, parameter in resumed_model.named_parameters():
        if not parameter.requires_grad:
            assert torch.equal(parameter.detach().cpu(), base_state[name])
    resumed_optimizer = _optimizer(resumed_model)
    resumed = SelectiveCheckpoint(tmp_path)
    assert resumed.recover()["next_iter"] == 1
    assert (tmp_path / "adapter").is_symlink()
    set_peft_model_state_dict(resumed_model, load_peft_weights(str(tmp_path / "adapter")))
    resumed.restore_optimizer_rng(resumed_optimizer, device)
    _assert_quantized_state(resumed_optimizer, 1)
    assert len(saved_moments) == len(resumed_optimizer.state)
    for restored, saved in zip(resumed_optimizer.state.values(), saved_moments):
        for key in saved:
            assert torch.equal(restored[key], saved[key]), f"Loaded {key} differs from committed8-bit state"

    resumed_second = _update(resumed_model, resumed_optimizer, 1)
    _assert_quantized_state(resumed_optimizer, 2)
    # Identical base, adapter, compressed moments, batch and seed should give
    # near-identical FP32 LoRA updates even though the decoder uses BF16.
    errors = []
    for name, actual in get_peft_model_state_dict(resumed_model).items():
        expected = expected_adapter[name]
        errors.append(float((actual - expected).abs().max().item()))
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)
    assert resumed_second["loss"] == pytest.approx(reference_second["loss"], rel=2e-5, abs=2e-6)
    resumed.commit(resumed_model, resumed_optimizer, next_iter=2, device=device,
                   train_record=_trace(tmp_path, 1, resumed_second))
    assert SelectiveCheckpoint(tmp_path).recover()["next_iter"] == 2
    assert [json.loads(line)["iter"] for line in (tmp_path / "train_log.jsonl").read_text().splitlines()] == [0, 1]
    print(json.dumps({
        "cuda_device": torch.cuda.get_device_name(0),
        "base_dtype": str(next(parameter.dtype for parameter in model.parameters()
                               if not parameter.requires_grad)),
        "quantized_parameter_states": len(resumed_optimizer.state),
        "quantized_moment_dtype": "torch.uint8",
        "committed_next_iter": 2,
        "max_adapter_abs_error": max(errors),
        "uninterrupted_second_loss": reference_second["loss"],
        "resumed_second_loss": resumed_second["loss"],
    }, sort_keys=True))
