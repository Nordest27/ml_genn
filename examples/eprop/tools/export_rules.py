"""Export the GeNN models (neuron, weight update, postsynaptic, custom update) that the e-prop compiler generates for
every named rule variant, as readable text files: the code that actually runs on the device, for reviewers.

Each variant is compiled exactly as a run compiles it (rl/run.py builds the network from the config and calls the
modular compiler), with pygenn's model factories wrapped to record their definitions and GeNNModel.build replaced by
a stop (rl/run.py defines the model on import and builds it only when training starts), so nothing is built or run (no GPU needed). One subprocess per variant (rl/run.py compiles on import).

    conda run -n srnn python tools/export_rules.py                 # all variants into ../rules (examples/eprop/rules)
    conda run -n srnn python tools/export_rules.py --only eprop    # some of them
    conda run -n srnn python tools/export_rules.py --list

Variants: every preset in ml_genn.compilers.eprop.variants.PRESETS (on the default snake network), plus the paper's
rules, given as config files in rules/configs/<name>.json (copied from the experiments; edit or add files there).
Output: rules/<variant>/<kind>_<model>.txt (one file per distinct model, listing the populations that use it) and
rules/<variant>/index.md (the rule config and the population -> model map). rules/README.md indexes the variants.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPROP = HERE.parent
OUT = EPROP / "rules"
CONFIGS = OUT / "configs"


class _Stop(Exception):
    pass


def _item(x):
    if isinstance(x, tuple) and x and isinstance(x[0], str):     # (name, type[, access])
        acc = f" ({getattr(x[2], 'name', x[2])})" if len(x) > 2 else ""
        return f"{x[0]}: {x[1]}{acc}"
    return str(x)


def _fmt(v):
    if isinstance(v, (list, tuple)):
        return "\n".join(f"  {_item(x)}" for x in v) if v else "  (none)"
    if isinstance(v, dict):
        return "\n".join(f"  {k} = {x}" for k, x in v.items()) if v else "  (none)"
    return str(v)


def _model_text(kind, name, kw, users):
    lines = [f"# {kind} model: {name}", "", "Used by:"] + [f"  {u}" for u in sorted(users)] + [""]
    for k, v in kw.items():
        if v is None or v == "" or v == [] or v == {}:
            continue
        if isinstance(v, str) and ("\n" in v or k.endswith("code")):
            body = "\n".join(l.rstrip() for l in v.strip("\n").splitlines())
            lines += [f"## {k}", "", body, ""]
        else:
            lines += [f"## {k}", _fmt(v), ""]
    return "\n".join(lines)


def _export_one(name, out_dir):
    """Runs in the subprocess: RL_CONFIG is already set. Records every model definition, then stops at build."""
    sys.path.insert(0, str(EPROP))
    os.environ.setdefault("MPLBACKEND", "Agg")
    import pygenn
    import pygenn.genn_model as gm

    defs = {}       # id(snippet) -> (kind, name, kwargs)
    inits = {}      # id(init object) -> id(snippet)
    uses = []       # (kind of user, user name, id(snippet))

    def wrap_create(fn_name, kind):
        orig = getattr(pygenn, fn_name)

        def f(class_name, *a, **kw):
            m = orig(class_name, *a, **kw)
            defs[id(m)] = (kind, class_name, dict(kw))
            defs.setdefault("_keep", []).append(m)     # keep alive: ids must not be reused
            return m
        for mod in (pygenn, gm):
            if hasattr(mod, fn_name):
                setattr(mod, fn_name, f)

    for fn, kind in (("create_neuron_model", "neuron"), ("create_weight_update_model", "weight_update"),
                     ("create_postsynaptic_model", "postsynaptic"), ("create_custom_update_model", "custom_update"),
                     ("create_current_source_model", "current_source"),
                     ("create_custom_connectivity_update_model", "custom_connectivity_update")):
        if hasattr(pygenn, fn):
            wrap_create(fn, kind)

    def wrap_init(fn_name):
        orig = getattr(pygenn, fn_name)

        def f(snippet, *a, **kw):
            r = orig(snippet, *a, **kw)
            inits[id(r)] = id(snippet)
            defs.setdefault("_keep", []).append(r)
            return r
        for mod in (pygenn, gm):
            if hasattr(mod, fn_name):
                setattr(mod, fn_name, f)

    for fn in ("init_weight_update", "init_postsynaptic"):
        wrap_init(fn)

    G = pygenn.GeNNModel
    o_np, o_sp, o_cu = G.add_neuron_population, G.add_synapse_population, G.add_custom_update

    def add_np(self, pop_name, num, neuron, *a, **kw):
        uses.append(("neuron population", f"{pop_name} ({num} neurons)", id(neuron)))
        return o_np(self, pop_name, num, neuron, *a, **kw)

    def add_sp(self, pop_name, matrix_type, source, target, wu, ps, *a, **kw):
        uses.append(("synapse population", f"{pop_name} ({matrix_type})", inits.get(id(wu))))
        uses.append(("synapse population (postsynaptic)", pop_name, inits.get(id(ps))))
        return o_sp(self, pop_name, matrix_type, source, target, wu, ps, *a, **kw)

    def add_cu(self, cu_name, group_name, model, *a, **kw):
        uses.append(("custom update", f"{cu_name} (group {group_name})", id(model)))
        return o_cu(self, cu_name, group_name, model, *a, **kw)

    def stop(self, *a, **kw):
        raise _Stop()

    G.add_neuron_population, G.add_synapse_population, G.add_custom_update = add_np, add_sp, add_cu
    G.build = stop
    try:
        from rl import run  # noqa: F401  (defines the whole model on import; the build comes later, in train_agent)
    except _Stop:
        pass
    hp = sys.modules["rl.run"].HP if "rl.run" in sys.modules else None
    if hp is None:
        from rl import config
        hp = config.load()

    import re
    names = {}
    built = getattr(sys.modules.get("rl.run"), "built", None)
    if built is not None:
        names.update({p.name: lab for p, lab in built.labels.items() if getattr(p, "name", None)})
        for attr, lab in (("input", "input"), ("policy", "policy"), ("value", "value")):
            p = getattr(built, attr, None)
            if p is not None and getattr(p, "name", None) and p.name not in names:
                names[p.name] = lab

    def label(u):   # Pop3 -> Pop3[L2_E]
        return re.sub(r"\bPop\d+\b|(?<=_)Pop\d+", lambda m: f"{m.group(0)}[{names[m.group(0)]}]"
                      if m.group(0) in names else m.group(0), u)

    def short(u):   # file name part: the user's name with labels instead of PopN
        n = u.split(": ", 1)[1].split(" (")[0]
        return re.sub(r"Pop\d+\[([^\]]+)\]", r"\1", n)

    by_model = {}
    for kind, user, mid in uses:
        if mid is None or mid not in defs:
            continue        # built-in model given by name (e.g. "DeltaCurr")
        by_model.setdefault(mid, []).append(label(f"{kind}: {user}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.txt"):
        old.unlink()
    files, seen = {}, {}
    for mid, users in by_model.items():
        kind, cname, kw = defs[mid]
        text = _model_text(kind, cname, kw, users)
        h = hashlib.sha1(text.split("Used by:")[1].split("\n\n", 1)[1].encode()).hexdigest()[:8]
        if h in seen:               # identical definition under another object: merge the users
            files[seen[h]][1].extend(users)
            continue
        fname = f"{kind}__{short(sorted(users)[0])}.txt"
        if fname in {t[0] for t in files.values()}:
            fname = f"{kind}__{short(sorted(users)[0])}_{h}.txt"
        seen[h] = mid
        files[mid] = (fname, list(users), kind, cname, kw)
    for mid, (fname, users, kind, cname, kw) in files.items():
        (out_dir / fname).write_text(_model_text(kind, cname, kw, users) + "\n")
    rule = hp.get("hidden_rule")
    idx = [f"# {name}", "", "Generated by tools/export_rules.py from the compiler (do not edit by hand).", "",
           "## hidden_rule", "", "```json", json.dumps(rule, indent=2, default=str), "```", ""]
    for key in ("headless",):
        if hp.get(key):
            idx += [f"## {key}", "", "```json", json.dumps(hp[key], indent=2, default=str), "```", ""]
    idx += ["## Models", "", "| file | kind | used by |", "|---|---|---|"]
    for fname, users, kind, cname, kw in sorted(files.values(), key=lambda t: (t[2], t[0])):
        idx.append(f"| [{fname}]({fname}) | {kind} | {'<br>'.join(sorted(users))} |")
    (out_dir / "index.md").write_text("\n".join(idx) + "\n")
    print(f"{name}: {len(files)} models")


def variants():
    from ml_genn.compilers.eprop.variants import PRESETS
    v = {}
    for p in sorted(CONFIGS.glob("*.json")):
        v[p.stem] = json.loads(p.read_text())
    for p in PRESETS:
        v.setdefault(f"preset_{p}", {"hidden_rule": p})
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        _export_one(a.one, OUT / a.one)
        return
    vs = variants()
    if a.list:
        print("\n".join(vs))
        return
    names = a.only or list(vs)
    OUT.mkdir(exist_ok=True)
    ok, failed = [], []
    for n in names:
        cfg = dict(vs[n])
        cfg.setdefault("_meta", {})["local_config"] = False   # depend only on the defaults and the variant
        cfg["_meta"].pop("note", None)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(cfg, f)
        env = dict(os.environ, RL_CONFIG=f.name, MPLBACKEND="Agg")
        r = subprocess.run([sys.executable, "-u", __file__, "--one", n], env=env, cwd=EPROP,
                           capture_output=True, text=True)
        os.unlink(f.name)
        if r.returncode == 0:
            ok.append(n); print(r.stdout.strip().splitlines()[-1])
        else:
            failed.append(n); print(f"{n}: FAILED\n" + "\n".join(r.stderr.strip().splitlines()[-6:]))
    descr = {n: (vs[n].get("_meta") or {}).get("description", "") for n in vs}
    readme = ["# Generated learning-rule models", "",
              "The GeNN models (neuron, weight update, postsynaptic, custom update) that the e-prop compiler generates",
              "for each named rule variant: the code that runs on the device. Generated by `tools/export_rules.py`",
              "(do not edit by hand; rerun it after changing the compiler). Paper rules are compiled from",
              "`configs/<name>.json`; `preset_*` from `ml_genn.compilers.eprop.variants.PRESETS` on the default network.",
              "", "| variant | description |", "|---|---|"]
    for n in sorted(p.name for p in OUT.iterdir() if p.is_dir() and (p / "index.md").exists()):
        readme.append(f"| [{n}]({n}/index.md) | {descr.get(n, '')} |")
    (OUT / "README.md").write_text("\n".join(readme) + "\n")
    print(f"done: {len(ok)} ok, {len(failed)} failed {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
