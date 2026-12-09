import pytest
import torch

from ttt.ttt.experiment_seed import (
    initial_state_provenance, problem_seed, seeded_adapter_initialization,
)


def test_problem_seed_matches_fixed_sha256_fixture():
    # SHA256(b"17:olympiad-42") is
    # b6a3cbd0e5eb7a7e5be69a8c367b889438604ea911cd4e73d6b2b26463fb62a7.
    # Its low 63 bits supply a fixed, process/hash-seed independent fixture.
    assert problem_seed(17, "olympiad-42") == 0x56B2B26463FB62A7


def test_problem_seed_is_stable_and_varies_with_problem_and_base():
    first = problem_seed(17, "olympiad-42")
    assert first == problem_seed(17, "olympiad-42")
    assert first != problem_seed(17, "olympiad-43")
    assert first != problem_seed(18, "olympiad-42")
    assert problem_seed(1, "2:3") != problem_seed(12, "3")


@pytest.mark.parametrize("base_seed", [0, 2**63 - 1])
@pytest.mark.parametrize("problem_id", ["", "olympiad:42", "Olympiad-\u03c0"])
def test_problem_seed_supports_valid_boundaries_and_utf8(base_seed, problem_id):
    seed = problem_seed(base_seed, problem_id)
    assert isinstance(seed, int)
    assert 0 <= seed < 2**63


@pytest.mark.parametrize("base_seed", [-1, 2**63, 1.0, True, None, "17"])
def test_invalid_base_seeds_are_rejected(base_seed):
    with pytest.raises(ValueError, match="base_seed"):
        problem_seed(base_seed, "olympiad-42")


@pytest.mark.parametrize("problem_id", [None, 42, b"olympiad-42"])
def test_nonstring_problem_ids_are_rejected(problem_id):
    with pytest.raises(ValueError, match="problem_id"):
        problem_seed(17, problem_id)


def test_cpu_initialization_preserves_rng_and_uses_problem_seed():
    state = torch.random.get_rng_state().clone()
    with seeded_adapter_initialization(17, "olympiad-42", "cpu") as seed:
        assert seed == problem_seed(17, "olympiad-42")
        observed = torch.rand(11)
    assert torch.equal(torch.random.get_rng_state(), state)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    assert torch.equal(observed, torch.rand(11, generator=generator))


def test_cpu_initialization_does_not_query_cuda_or_call_global_manual_seed(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU initialization must only seed the CPU generator")

    monkeypatch.setattr(torch, "manual_seed", forbidden)
    monkeypatch.setattr(torch.cuda, "manual_seed", forbidden)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", forbidden)
    monkeypatch.setattr(torch.cuda, "current_device", forbidden)
    monkeypatch.setattr(torch.cuda, "get_rng_state", forbidden)
    with seeded_adapter_initialization(17, "olympiad-42", "cpu"):
        assert torch.rand(2).shape == (2,)


def test_rng_is_restored_when_adapter_reset_raises():
    state = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="reset failed"):
        with seeded_adapter_initialization(17, "olympiad-42", torch.device("cpu")):
            torch.rand(7)
            raise RuntimeError("reset failed")
    assert torch.equal(torch.random.get_rng_state(), state)


class _FakeAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.empty(3, 7))
        self.lora_B = torch.nn.Parameter(torch.empty(7, 3))

    def reset_adapter(self):
        torch.nn.init.kaiming_uniform_(self.lora_A)
        torch.nn.init.normal_(self.lora_B)


def test_matched_arms_reset_identically_after_unrelated_rng_consumption():
    with torch.random.fork_rng(devices=[]):
        first, second, different = _FakeAdapter(), _FakeAdapter(), _FakeAdapter()
        with seeded_adapter_initialization(17, "olympiad-42", "cpu"):
            first.reset_adapter()
        torch.rand(137)
        state_before_second_reset = torch.random.get_rng_state().clone()
        with seeded_adapter_initialization(17, "olympiad-42", "cpu"):
            second.reset_adapter()
        assert torch.equal(torch.random.get_rng_state(), state_before_second_reset)
        with seeded_adapter_initialization(17, "olympiad-43", "cpu"):
            different.reset_adapter()
        assert torch.equal(first.lora_A, second.lora_A)
        assert torch.equal(first.lora_B, second.lora_B)
        assert not torch.equal(first.lora_A, different.lora_A)


def test_nested_initialization_restores_outer_stream():
    with seeded_adapter_initialization(17, "outer", "cpu"):
        torch.rand(3)
        outer_state = torch.random.get_rng_state().clone()
        with seeded_adapter_initialization(17, "inner", "cpu"):
            torch.rand(11)
        assert torch.equal(torch.random.get_rng_state(), outer_state)


def test_unsupported_device_is_rejected_without_rng_change():
    state = torch.random.get_rng_state().clone()
    with pytest.raises(ValueError, match="CPU or CUDA"):
        with seeded_adapter_initialization(17, "olympiad-42", "meta"):
            pass
    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_initialization_repeats_and_restores_cpu_and_requested_device():
    device = torch.device("cuda", torch.cuda.current_device())
    cpu_state = torch.random.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state(device).clone()
    with seeded_adapter_initialization(17, "olympiad-42", device):
        first_cpu = torch.rand(11)
        first_cuda = torch.rand(11, device=device)
    assert torch.equal(torch.random.get_rng_state(), cpu_state)
    assert torch.equal(torch.cuda.get_rng_state(device), cuda_state)
    with seeded_adapter_initialization(17, "olympiad-42", device):
        assert torch.equal(first_cpu, torch.rand(11))
        assert torch.equal(first_cuda, torch.rand(11, device=device))
    assert torch.equal(torch.cuda.get_rng_state(device), cuda_state)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices are required")
def test_cuda_initialization_leaves_other_device_rng_untouched():
    other_state = torch.cuda.get_rng_state(1).clone()
    with seeded_adapter_initialization(17, "olympiad-42", "cuda:0"):
        torch.rand(11, device="cuda:0")
        # Assert inside the context too: restoring all devices afterward would
        # otherwise conceal accidentally reseeding an unrelated GPU.
        assert torch.equal(torch.cuda.get_rng_state(1), other_state)
    assert torch.equal(torch.cuda.get_rng_state(1), other_state)


def _provenance_model(reverse=False):
    model = torch.nn.Module()
    parameters = [
        ("lora_A", torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)),
        ("lora_B", torch.zeros(2, 1, dtype=torch.bfloat16)),
    ]
    for name, tensor in reversed(parameters) if reverse else parameters:
        model.register_parameter(name, torch.nn.Parameter(tensor))
    model.register_parameter("base", torch.nn.Parameter(torch.ones(4), requires_grad=False))
    model.register_parameter("unrelated", torch.nn.Parameter(torch.ones(1)))
    return model


def _provenance(model, prompt=(17, 23)):
    return initial_state_provenance(
        model, prompt, model_path="/synthetic/model", initialization_seed=19,
        sampling={"temperature": 0.6, "seed_base": 1000}, prompt_format="qwen_chat",
        environment={"PYTHONHASHSEED": "0", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                     "UNRELATED_SECRET": "must-not-be-exported"},
    )


def test_initial_provenance_hashes_bf16_in_sorted_order_without_changing_rng_or_weights():
    first, second = _provenance_model(), _provenance_model(reverse=True)
    rng = torch.random.get_rng_state().clone()
    weights = {name: parameter.clone() for name, parameter in first.named_parameters()}
    info = _provenance(first)
    assert info == _provenance(second)
    assert info["adapter_num_tensors"] == 2
    assert info["adapter_num_bytes"] == 8
    assert info["num_lora_B_tensors"] == 1
    assert info["max_abs_lora_B"] == 0.0
    assert len(info["adapter_sha256"]) == len(info["prompt_token_ids_sha256"]) == 64
    assert info["environment"] == {"PYTHONHASHSEED": "0", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    assert torch.equal(rng, torch.random.get_rng_state())
    assert all(torch.equal(weights[name], parameter) for name, parameter in first.named_parameters())


def test_initial_provenance_detects_adapter_and_prompt_changes_but_excludes_other_parameters():
    model = _provenance_model()
    initial = _provenance(model)
    with torch.no_grad():
        model.base.add_(2)
        model.unrelated.add_(3)
    assert _provenance(model)["adapter_sha256"] == initial["adapter_sha256"]
    changed_prompt = _provenance(model, prompt=(17, 24))
    assert changed_prompt["adapter_sha256"] == initial["adapter_sha256"]
    assert changed_prompt["prompt_token_ids_sha256"] != initial["prompt_token_ids_sha256"]
    with torch.no_grad():
        model.lora_B.fill_(-0.125)
    changed_adapter = _provenance(model)
    assert changed_adapter["max_abs_lora_B"] == 0.125
    assert changed_adapter["adapter_sha256"] != initial["adapter_sha256"]


def test_initial_provenance_includes_tensor_shape_in_hash():
    model = _provenance_model()
    initial = _provenance(model)
    # Identical raw bytes with a different shape must not share a fingerprint.
    model.lora_A = torch.nn.Parameter(model.lora_A.detach().reshape(2, 1))
    changed = _provenance(model)
    assert changed["adapter_num_bytes"] == initial["adapter_num_bytes"]
    assert changed["adapter_sha256"] != initial["adapter_sha256"]
