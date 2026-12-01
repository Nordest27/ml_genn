"""evolve.py with the fake trainer (no GeNN): the search seeds its elites, improves on random candidates, stops on
convergence, and resumes from results.jsonl without rerunning anything."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evolve  # noqa: E402

STUDY = {"base": {"lr": 1e-5, "hidden_rule": {"log_syn_sigma": 0.0}, "csv_prefix": "x", "repetition": 0},
         "budget": 3e6, "screen_budget": 1.5e6, "screen_top": 4, "window": 0.25, "score": "reward", "seeds": 2, "elite": 3, "random": 4, "p_random": 0.2,
         "p_cross": 0.3, "patience": 6, "tol": 0.01, "rng_seed": 1, "gates": {},
         "space": {"lr": ("log", 1e-6, 4e-5), "hidden_rule.log_syn_sigma": ("lin", -1.5, 1.5)},
         "seed_genome": {"lr": 1e-5, "hidden_rule.log_syn_sigma": 0.0}}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setenv("HPO_TRAINER", f"{sys.executable} {HERE / 'fake_trainer.py'}")
    monkeypatch.setattr(evolve, "EVOLVE", lambda: {"t": STUDY})
    monkeypatch.setattr(evolve, "POLL_S", 0.05)
    return tmp_path


def test_search_converges_and_resumes(fake):
    evolve.run("t", fake, workers=3, hours=0.2)
    pop = evolve.Population(fake / "t" / "results.jsonl")
    assert any(c["origin"] == "seed" for c in pop.cands.values())
    best = pop.ranked(STUDY["seeds"])
    assert best and len(pop.runs(best[0], "full")) >= STUDY["seeds"]           # the best is fully seeded at full length
    screened = [c for c in pop.cands if pop.runs(c, "screen")]
    assert len(screened) == len(pop.cands)                                    # every candidate was screened first
    first_full = next(i for i, r in enumerate(pop.order) if r.get("stage") == "full")
    assert sum(1 for r in pop.order[:first_full] if r.get("stage") == "screen") >= STUDY["random"] + 1   # no early promotion
    promoted = set(pop.ranked(1, "screen")[:STUDY["screen_top"]])
    assert {c for c in pop.cands if pop.runs(c, "full")} <= promoted | set(pop.ranked(1, "full"))
    assert evolve.converged(pop, STUDY)
    seeds = [sorted(r["seed"] for r in pop.runs(c, "full")) for c in pop.cands]
    assert all(len(s) == len(set(s)) for s in seeds)                           # no seed run twice
    n = len(pop.order)
    evolve.run("t", fake, workers=3, hours=0.2)                                # converged: resumes and stops
    assert len(evolve.Population(fake / "t" / "results.jsonl").order) == n
    evolve.report("t", fake, 5)
    assert (fake / "t" / "best.json").exists()


def test_mutation_stays_in_range():
    import random
    rng = random.Random(0)
    g = evolve.random_genome(rng, STUDY["space"])
    for _ in range(200):
        g = evolve.mutate(rng, g, STUDY["space"])
        assert 1e-6 <= g["lr"] <= 4e-5 and -1.5 <= g["hidden_rule.log_syn_sigma"] <= 1.5


def test_batches_promote_only_completed_batches(fake):
    """With batch set, a candidate is promoted only once its whole batch is screened."""
    study = {**STUDY, "batch": 4, "patience": 12}
    evolve.EVOLVE = lambda: {"t": study}
    evolve.run("t", fake, workers=3, hours=0.2)
    pop = evolve.Population(fake / "t" / "results.jsonl")
    batches = {v["batch"] for v in pop.cands.values()}
    assert len(batches) > 1                                                   # new candidates came in batches
    for r_i, r in enumerate(pop.order):
        if r.get("stage") != "full" or pop.cands[r["id"]]["batch"] == 0:
            continue
        b = pop.cands[r["id"]]["batch"]
        members = [c for c, v in pop.cands.items() if v["batch"] == b]
        screened_before = {x["id"] for x in pop.order[:r_i] if x.get("stage") == "screen"}
        missing = [m for m in members if m not in screened_before]
        assert not missing, (r["id"], r["seed"], b, members, missing,
                             [(x["id"], x.get("stage"), x.get("status")) for x in pop.order if x["id"] in missing])


def test_min_generations_warmup(fake):
    """With min_generations g the search cannot converge before batch g is complete, and only runs after it count."""
    study = {**STUDY, "batch": 3, "patience": 4, "min_generations": 3}
    evolve.EVOLVE = lambda: {"t": study}
    evolve.run("t", fake, workers=3, hours=0.2)
    pop = evolve.Population(fake / "t" / "results.jsonl")
    start = evolve.warmup_end(pop, study)
    assert start is not None and evolve.converged(pop, study)
    assert len(pop.order) - start >= study["patience"]
    assert all(pop.batch_complete(b, 3, study["random"] + 1) for b in range(4))


def test_wildcard_genes_and_control_config():
    """"a.*.b" genes reach every list element, after the override genes that may have rebuilt the list; the control
    freezes every hidden layer and leaves the rest alone."""
    base = {"ei_layers": 2, "network": {"layers": [{"to_next": {"mean_scale": 2.0}}, {}]}}
    g = {"network.layers.*.to_next.sigma_cells": 0.9,
         "*depth": {"ei_layers": 3, "network": {"layers": [{"to_next": {"mean_scale": 2.0}}, {}, {}]}}}
    cfg = evolve.apply_genome(base, g)
    assert cfg["ei_layers"] == 3 and len(cfg["network"]["layers"]) == 3
    assert all(L["to_next"]["sigma_cells"] == 0.9 for L in cfg["network"]["layers"])
    assert cfg["network"]["layers"][0]["to_next"]["mean_scale"] == 2.0
    c = evolve.control_config(cfg, {"freeze_hidden": True})
    assert [L["optimiser"]["lr"] for L in c["network"]["layers"]] == [0.0, 0.0, 0.0]
    assert "optimiser" not in cfg["network"]["layers"][0]                   # the candidate's config is untouched
    c2 = evolve.control_config({"ei_layers": 2}, {"freeze_hidden": True})   # no layers list: one entry per layer
    assert [L["optimiser"]["lr"] for L in c2["network"]["layers"]] == [0.0, 0.0]


def test_pair_study_scores_the_gap(fake):
    """A pair study runs every candidate with its hidden-frozen control on the same seed and scores main - control;
    the fake trainer's gap grows with log_syn_sigma, so the search should push it up."""
    study = {**STUDY, "base": {**STUDY["base"], "network": {"layers": [{}, {}]}}, "pair": {"freeze_hidden": True},
             "patience": 8}
    evolve.EVOLVE = lambda: {"t": study}
    evolve.run("t", fake, workers=2, hours=0.2)
    pop = evolve.Population(fake / "t" / "results.jsonl")
    runs = [r for r in pop.order if r.get("status") == "ok"]
    assert runs and all(abs(r["score"] - (r["main"] - r["ctrl"])) < 1e-9 for r in runs)
    assert all(r["ctrl"] < r["main"] for r in runs)
    some = runs[0]
    d = fake / "t" / "runs" / some["key"]
    import json as _json
    ctrl = _json.loads((d / "ctrl" / "config.json").read_text())
    main = _json.loads((d / "main" / "config.json").read_text())
    assert [L["optimiser"]["lr"] for L in ctrl["network"]["layers"]] == [0.0, 0.0]
    assert all("optimiser" not in L for L in main["network"]["layers"]) and ctrl["seed"] == main["seed"]
    best = pop.ranked(study["seeds"])[0]
    assert pop.cands[best]["genome"]["hidden_rule.log_syn_sigma"] > 0.0      # the gap pulled sigma up


def test_no_promotion_before_enough_good_screens(fake):
    """With min_good_screens, no full run starts before that many screens have a finite score; crashed screens
    (the fake trainer crashes for lr > 4.5e-5) do not count."""
    study = {**STUDY, "screen_budget": 1e6, "min_good_screens": 6, "random": 2, "patience": 6,
             "space": {**STUDY["space"], "lr": ("log", 1e-5, 1e-3)}}
    evolve.EVOLVE = lambda: {"t": study}
    evolve.run("t", fake, workers=2, hours=0.2)
    pop = evolve.Population(fake / "t" / "results.jsonl")
    good = 0
    for r in pop.order:
        if r.get("stage") == "screen" and np.isfinite(r["score"]):
            good += 1
        if r.get("stage") == "full":
            assert good >= 6, (r["id"], good)
    assert any(r.get("stage") == "full" for r in pop.order)
    assert any(r.get("stage") == "screen" and not np.isfinite(r["score"]) for r in pop.order)   # crashes happened
