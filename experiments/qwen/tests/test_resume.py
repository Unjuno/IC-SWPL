import random

import numpy as np
import pytest
import torch
from torch import nn

from src.run import load_training_state, save_training_state


def _advance(model, optimizer, count, order_rng, order, cursor):
    for _ in range(count):
        if cursor == len(order):
            order_rng.shuffle(order)
            cursor = 0
        optimizer.zero_grad(set_to_none=True)
        index = order[cursor]
        cursor += 1
        x = torch.randn(5, 3) + random.random() + float(np.random.random()) + index / 10
        loss = model(x).square().mean()
        loss.backward()
        optimizer.step()
    return order_rng, order, cursor


def test_interrupted_resume_matches_uninterrupted(tmp_path):
    torch.manual_seed(17)
    random.seed(17)
    np.random.seed(17)
    full = nn.Linear(3, 2)
    full_opt = torch.optim.AdamW(full.parameters(), lr=0.003)
    full_rng = random.Random(23)
    full_order = list(range(8))
    full_rng.shuffle(full_order)
    _advance(full, full_opt, 8, full_rng, full_order, 0)

    torch.manual_seed(17)
    random.seed(17)
    np.random.seed(17)
    partial = nn.Linear(3, 2)
    partial_opt = torch.optim.AdamW(partial.parameters(), lr=0.003)
    order_rng = random.Random(23)
    order = list(range(8))
    order_rng.shuffle(order)
    order_rng, order, cursor = _advance(partial, partial_opt, 3, order_rng, order, 0)
    log = tmp_path / "train_metrics.jsonl"
    log.write_text('{"step":1}\n{"step":2}\n{"step":3}\n', encoding="utf-8")
    base = tmp_path / "training_state.pt"
    save_training_state(base, controller=partial, optimizer=partial_opt, step=3,
                        order=order, cursor=cursor, skipped=0, tokens=9,
                        order_rng=order_rng, metrics_offset=log.stat().st_size,
                        metrics_sha=__import__("hashlib").sha256(log.read_bytes()).hexdigest(),
                        config_sha="c"*64, base_sha="b"*64,
                        data_sha="d"*64, code_sha="e"*64)

    # Fresh initialization deliberately consumes RNG; restoring the snapshot must undo it.
    resumed = nn.Linear(3, 2)
    resumed_opt = torch.optim.AdamW(resumed.parameters(), lr=0.003)
    state = load_training_state(base, controller=resumed, optimizer=resumed_opt,
                                config_sha="c"*64, base_sha="b"*64,
                                data_sha="d"*64, code_sha="e"*64,
                                device=torch.device("cpu"))
    resumed_order_rng = random.Random()
    resumed_order_rng.setstate(state["order_rng"])
    _advance(resumed, resumed_opt, 5, resumed_order_rng, state["order"], state["cursor"])
    for a, b in zip(full.parameters(), resumed.parameters()):
        assert torch.equal(a, b)


def test_resume_rejects_corruption_and_provenance_mismatch(tmp_path):
    model = nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    order_rng = random.Random(1)
    path = tmp_path / "training_state.pt"
    save_training_state(path, controller=model, optimizer=opt, step=1,
                        order=[0, 1], cursor=1, skipped=0, tokens=2,
                        order_rng=order_rng, metrics_offset=0,
                        metrics_sha=__import__("hashlib").sha256(b"").hexdigest(),
                        config_sha="c"*64, base_sha="b"*64,
                        data_sha="d"*64, code_sha="e"*64)
    save_training_state(path, controller=model, optimizer=opt, step=2,
                        order=[0, 1], cursor=2, skipped=0, tokens=4,
                        order_rng=order_rng, metrics_offset=0,
                        metrics_sha=__import__("hashlib").sha256(b"").hexdigest(),
                        config_sha="c"*64, base_sha="b"*64,
                        data_sha="d"*64, code_sha="e"*64)
    with pytest.raises(ValueError, match="provenance"):
        load_training_state(path, controller=model, optimizer=opt,
                            config_sha="x"*64, base_sha="b"*64,
                            data_sha="d"*64, code_sha="e"*64,
                            device=torch.device("cpu"))
    latest = (tmp_path / "training_state.pt.latest").read_text().strip()
    with (tmp_path / latest).open("ab") as f:
        f.write(b"corrupt")
    restored = load_training_state(path, controller=model, optimizer=opt,
                                   config_sha="c"*64, base_sha="b"*64,
                                   data_sha="d"*64, code_sha="e"*64,
                                   device=torch.device("cpu"))
    assert restored["step"] == 1


def test_resume_recovers_when_latest_pointer_is_missing_corrupt_or_stale(tmp_path):
    model = nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    order_rng = random.Random(9)
    path = tmp_path / "training_state.pt"
    for step in (1, 2):
        save_training_state(path, controller=model, optimizer=opt, step=step,
                            order=[0, 1], cursor=step, skipped=0, tokens=2*step,
                            order_rng=order_rng, metrics_offset=0,
                            metrics_sha=__import__("hashlib").sha256(b"").hexdigest(),
                            config_sha="c"*64, base_sha="b"*64,
                            data_sha="d"*64, code_sha="e"*64)
    latest = tmp_path / "training_state.pt.latest"

    def resume():
        return load_training_state(path, controller=model, optimizer=opt,
                                  config_sha="c"*64, base_sha="b"*64,
                                  data_sha="d"*64, code_sha="e"*64,
                                  device=torch.device("cpu"))

    latest.unlink()
    assert resume()["step"] == 2
    latest.write_text("../outside.pt\n", encoding="ascii")
    assert resume()["step"] == 2
    latest.write_text("training_state.step00000001.pt\n", encoding="ascii")
    assert resume()["step"] == 2
    (tmp_path / "training_state.step00000002.pt.sha256").write_text("", encoding="ascii")
    assert resume()["step"] == 1
