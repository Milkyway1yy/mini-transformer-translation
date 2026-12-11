"""Run the frozen nine-run CPU study, retaining each run's logs."""

import ast, concurrent.futures, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plan = {
        "seeds": [42, 43, 44],
        "variants": ["transformer", "no-position", "gru"],
        "device": "cpu",
        "epochs": 20,
        "checkpoint_selection": "minimum validation token NLL",
        "test_policy": "do not evaluate until all nine best checkpoints are sealed",
        "configs": {
            p.name: digest(p) for p in sorted((ROOT / "configs").glob("*.json"))
        },
        "data_manifest": digest(ROOT / "data/cmn/manifest.json"),
        "source": {
            str(p.relative_to(ROOT)): digest(p)
            for p in [
                ROOT / "nmt" / n
                for n in ["__init__.py", "data.py", "engine.py", "models.py"]
            ]
        },
    }
    path = ROOT / "study-plan.json"
    if path.exists():
        frozen = json.loads(path.read_text())
        for key in plan:
            if key != "source":
                assert frozen[key] == plan[key], f"Protocol changed: {key}"
        format_path = ROOT / "source-format-map.json"
        formatting = json.loads(format_path.read_text()) if format_path.exists() else {}
        for name, original in frozen["source"].items():
            current = digest(ROOT / name)
            if current != original:
                record = formatting[name]
                assert original == record["before_sha256"] and current == record["after_sha256"]
                assert hashlib.sha256(ast.dump(ast.parse((ROOT / name).read_text())).encode()).hexdigest() == record["ast_sha256"]
    else:
        path.write_text(json.dumps(plan, indent=2))

    def run(job):
        variant, seed = job
        out = ROOT / "runs" / variant / f"seed-{seed}"
        out.mkdir(parents=True, exist_ok=True)
        history = out / "history.json"
        if history.exists() and len(json.loads(history.read_text())) == 20:
            return str(out)
        args = [
            sys.executable,
            "-m",
            "nmt.engine",
            "--config",
            str(ROOT / "configs" / f"{variant}.json"),
            "--out",
            str(out),
            "--seed",
            str(seed),
        ]
        if (out / "last.pt").exists():
            args.append("--resume")
        with (out / "console.log").open("a") as log:
            subprocess.run(
                args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        return str(out)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for out in pool.map(
            run, [(v, s) for s in plan["seeds"] for v in plan["variants"]]
        ):
            print("Completed " + out, flush=True)
    seal = {
        str(p.relative_to(ROOT)): digest(p)
        for p in sorted((ROOT / "runs").glob("*/seed-*/best.pt"))
    }
    assert len(seal) == 9
    (ROOT / "checkpoint-seal.json").write_text(json.dumps(seal, indent=2))
    print("All nine checkpoints sealed.", flush=True)


if __name__ == "__main__":
    main()
