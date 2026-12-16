"""Sweep the permanence-loss weight lambda: fine-tune the predictor for each (mode, lambda, seed), then run the
real-video (TCOW Rubric) evaluation on each fine-tuned predictor. Kubric results come from exp_finetune.py itself.

Each run writes to $ROOT/results/ft_sweep_<mode>_lam<lam>_s<seed>/:
  train_log.csv   per optimizer step: lpred, lperm_raw, lperm_weighted (= lam * raw), lperm_hid, lperm_all, ...
  val_log.csv     before training and after each epoch, the same losses on Kubric val
  results.json    Kubric val metrics (fresh_probe / teacher_probe hit and IoU on hidden tokens)
  predictor.pt, probes.pt
  real.json       Rubric metrics (exp_real.py on this predictor)
lambda = 0 is plain predictor fine-tuning, so it runs once per seed as mode "vanilla" (shared by every mode).

The sweep is resumable: a run whose results.json exists is not retrained, and a run whose real.json exists is not
re-evaluated. Runs go one at a time (each expects the whole GPU). Afterwards: python sweep_report.py

Examples
  python sweep_lambda.py                                   # perm, lambdas 0,0.1,0.3,1.0, seeds 0,1
  python sweep_lambda.py --modes perm,perm_all --lams 0,0.03,0.1,0.3,1 --seeds 0,1,2
  python sweep_lambda.py --dry_run                         # print the commands only
  python sweep_lambda.py --runner "python t4_run.py" --accum 4     # T4 (AWS g4dn)
"""
import argparse, os, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("ROOT", "/insomnia001/depts/edu/users/au2327/permanence")


def lam_str(x):
    return f"{float(x):g}"


def run_tag(prefix, mode, lam, seed):
    return f"{prefix}_vanilla_lam0_s{seed}" if float(lam) == 0 else f"{prefix}_{mode}_lam{lam_str(lam)}_s{seed}"


def plan(a):
    """Ordered list of (tag, mode, lam, seed), lambda=0 deduplicated across modes. Seed-major order, so that an
    interrupted sweep has already covered every lambda once."""
    runs, seen = [], set()
    for seed in a.seeds:
        for lam in a.lams:
            for mode in a.modes:
                m = "vanilla" if float(lam) == 0 else mode
                tag = run_tag(a.prefix, mode, lam, seed)
                if tag not in seen:
                    seen.add(tag); runs.append((tag, m, float(lam), seed))
    return runs


def sh(cmd, log, dry):
    line = " ".join(shlex.quote(c) for c in cmd)
    print(f"$ {line}\n    > {log}", flush=True)
    if dry:
        return 0
    os.makedirs(os.path.dirname(log), exist_ok=True)
    t0 = time.time()
    with open(log, "a") as f:
        f.write(f"\n=== {time.ctime()} {line}\n"); f.flush()
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    print(f"    exit {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    csv_ = lambda t: (lambda s: [t(x) for x in s.split(",") if x])
    ap.add_argument("--lams", type=csv_(float), default=[0.0, 0.1, 0.3, 1.0])
    ap.add_argument("--seeds", type=csv_(int), default=[0, 1])
    ap.add_argument("--modes", type=csv_(str), default=["perm"], help="perm (hidden tokens, ours) and/or perm_all")
    ap.add_argument("--probes", default=None, help="frozen teacher probes (default: exp_probe_vitl_probes.pt or probes_v2.pt in "
                    "$ROOT/results; if neither exists, exp_probe.py trains exp_probe_vitl_probes.pt first)")
    ap.add_argument("--probe_cache", default=os.path.join(os.environ.get("SCRATCH", f"{ROOT}/scratch"), "probe_cache"),
                    help="feature cache for exp_probe.py (~22 GB; local NVMe on AWS)")
    ap.add_argument("--probe_args", default="", help='extra exp_probe.py args, e.g. "--epochs 1"')
    ap.add_argument("--accum", type=int, default=int(os.environ.get("ACCUM", 1)))
    ap.add_argument("--runner", default=os.environ.get("RUNNER", sys.executable), help='e.g. "python t4_run.py" on a T4')
    ap.add_argument("--prefix", default="sweep", help="run directories are ft_<prefix>_...")
    ap.add_argument("--skip_real", action="store_true", help="Kubric only")
    ap.add_argument("--skip_train", action="store_true", help="only (re)run missing real-video evals")
    ap.add_argument("--ft_args", default="", help='extra exp_finetune.py args, e.g. "--epochs 1 --max_train 8"')
    ap.add_argument("--real_args", default="", help='extra exp_real.py args, e.g. "--max_videos 2"')
    ap.add_argument("--keep_going", action="store_true", help="continue with the next run when one fails")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    res = f"{ROOT}/results"
    runner = shlex.split(a.runner)
    if a.probes is None:
        a.probes = next((f"{res}/{f}" for f in ["exp_probe_vitl_probes.pt", "probes_v2.pt"] if os.path.exists(f"{res}/{f}")), None)
        if a.probes is None:
            # No teacher yet: train the frozen probes with the repo's default config (exp_probe.py, Table 1), which
            # writes exp_probe_vitl.json and exp_probe_vitl_probes.pt. About 2-3 h on an A10G.
            print("no frozen probe file in results/: training it first with exp_probe.py", flush=True)
            cmd = runner + ["exp_probe.py", "--cache", a.probe_cache, "--bs", "8",
                            "--out", f"{res}/exp_probe_vitl.json"] + shlex.split(a.probe_args)
            if sh(cmd, f"{res}/logs/probe.log", a.dry_run) != 0:
                sys.exit(f"exp_probe.py failed: see {res}/logs/probe.log")
            a.probes = f"{res}/exp_probe_vitl_probes.pt"
    if not os.path.exists(a.probes) and not a.dry_run:
        sys.exit(f"no frozen probe file at {a.probes}")
    runs = plan(a)
    print(f"ROOT={ROOT}\nprobes={a.probes}\n{len(runs)} runs: " + ", ".join(r[0] for r in runs), flush=True)

    failed = []
    for i, (tag, mode, lam, seed) in enumerate(runs, 1):
        d = f"{res}/ft_{tag}"
        print(f"\n[{i}/{len(runs)}] {tag}  ({time.ctime()})", flush=True)
        if not a.skip_train:
            if os.path.exists(f"{d}/results.json"):
                print("    trained already, skipping", flush=True)
            else:
                cmd = runner + ["exp_finetune.py", "--mode", mode, "--lam", str(lam), "--seed", str(seed), "--tag", tag,
                                "--accum", str(a.accum), "--probes", a.probes] + shlex.split(a.ft_args)
                if sh(cmd, f"{res}/logs/ft_{tag}.log", a.dry_run) != 0:
                    failed.append(f"train {tag}")
                    if not a.keep_going:
                        break
                    continue
        if a.skip_real:
            continue
        if os.path.exists(f"{d}/real.json"):
            print("    real-video eval done already, skipping", flush=True)
            continue
        cmd = runner + ["exp_real.py", "--predictor", f"{d}/predictor.pt", "--probes", f"{d}/probes.pt",
                        "--out", f"{d}/real.json.tmp"] + shlex.split(a.real_args)
        rc = sh(cmd, f"{res}/logs/real_{tag}.log", a.dry_run)
        if rc == 0 and not a.dry_run:
            os.replace(f"{d}/real.json.tmp", f"{d}/real.json")
        elif rc != 0:
            failed.append(f"real {tag}")
            if not a.keep_going:
                break

    print(f"\n=== sweep finished {time.ctime()}; failed: {failed or 'none'}")
    print(f"next: python sweep_report.py --prefix {a.prefix}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
