"""Step 3. Training on the calibrated countries with leave-one-region-out validation.

For every fold (one region held out, plus an "all" fold used for the final explicit law):
  (a) neural feedback policy trained by differentiable simulation (3 seeds): back-propagation through the
      dynamics computes the closed-loop discrete Pontryagin adjoint; the cost on the held-out region is monitored;
  (b) PPO (Stable-Baselines3) on the same scenario distribution (model-free reference);
  (c) explicit law: sequentially thresholded least squares in logit space, then refinement of the non-zero
      coefficients by differentiable simulation.
Runs on CPU in parallel (one process per task): the model has five states and gains nothing from a GPU.
"""
import os, sys, time, json
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
from common import CFG, RES, log_msg, summary
from model import N_STEPS, UMAX, simulate
import core as M

E = CFG["training"]; QUICK = "--quick" in sys.argv
FOLDS = CFG["validation"]["regions"] + ["all"]
OUT_DIR = RES / "training"; LOG = OUT_DIR / "training.log"


def fold_isos(countries, fold):
    """(training countries, test countries) of a fold."""
    if fold == "all": return countries.iso(), countries.iso()
    return countries.iso(exclude=fold), countries.iso(regions=[fold])


def task_dl(args):
    fold, seed_id = args
    torch.set_num_threads(1); torch.manual_seed(seed_id)
    countries = M.Countries(); tr, te = fold_isos(countries, fold)
    if len(te) == 0: return fold, seed_id, None
    rng = np.random.default_rng(seed_id); rv = np.random.default_rng(999)
    Xv, Pv = M.batch(countries, rv, te, 256)                                   # fixed validation batch on the held-out region (monitoring only)
    ep = 300 if QUICK else E["dl_epochs"]; B = 128 if QUICK else E["dl_batch"]
    pol = M.Policy(); opt = torch.optim.Adam(pol.parameters(), E["dl_lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ep)
    curve, t0 = [], time.time()
    for k in range(ep):
        X, P = M.batch(countries, rng, tr, B)
        loss = M.rollout(pol, X, P).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if k % 50 == 0 or k == ep - 1:
            with torch.no_grad(): jv = float(M.rollout(pol, Xv, Pv).mean())
            curve.append(dict(epoch=k, J_train=float(loss.detach()), J_validation=jv, seconds=time.time() - t0))
    d = OUT_DIR / fold; d.mkdir(parents=True, exist_ok=True)
    torch.save(pol.state_dict(), d / f"dl_g{seed_id}.pt"); pd.DataFrame(curve).to_csv(d / f"curve_dl_g{seed_id}.csv", index=False)
    return fold, seed_id, dict(J_validation=curve[-1]["J_validation"], seconds=time.time() - t0)


def task_ppo(args):
    fold, seed_id = args
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    countries = M.Countries(); tr, te = fold_isos(countries, fold)
    if len(te) == 0: return fold, seed_id, None
    env = DummyVecEnv([lambda k=k: M.global_env(tr, 100 * seed_id + k) for k in range(2)])
    m = PPO("MlpPolicy", env, n_steps=2048, batch_size=256, gamma=1.0, gae_lambda=0.95, learning_rate=3e-4,
            ent_coef=0.0, policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0), seed=seed_id, verbose=0, device="cpu")
    t0 = time.time(); m.learn(20_000 if QUICK else E["ppo_steps"]); T = time.time() - t0
    d = OUT_DIR / fold; d.mkdir(parents=True, exist_ok=True); m.save(d / f"ppo_g{seed_id}")
    return fold, seed_id, dict(seconds=T)


def stlsq(Th, y, thr, iters=20, ridge=1e-6):
    sc = np.linalg.norm(Th, axis=0) + 1e-12; A = Th / sc
    xi = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)
    for _ in range(iters):
        small = np.abs(xi) < thr * np.abs(xi).max(); xi[small] = 0; big = ~small
        if big.sum() == 0: break
        xi[big] = np.linalg.solve(A[:, big].T @ A[:, big] + ridge * np.eye(big.sum()), A[:, big].T @ y)
    return xi / sc


def task_law(fold):
    torch.set_num_threads(1)
    countries = M.Countries(); tr, te = fold_isos(countries, fold)
    d = OUT_DIR / fold
    if len(te) == 0 or not (d / "dl_g0.pt").exists(): return fold, None
    pol = M.Policy(); pol.load_state_dict(torch.load(d / "dl_g0.pt")); fn = M.as_fn(pol)
    rng = np.random.default_rng(1); Z, Y = [], []
    for _ in range(100 if QUICK else 400):
        _, p, x0 = countries.draw(rng, tr); xs, cs, _ = simulate(fn, p, x0)
        Z += [M.features_np(xs[i], i / N_STEPS) for i in range(N_STEPS)]; Y.append(cs)
    Th, Y = np.array(Z), np.vstack(Y)
    q = np.clip(Y / UMAX, 1e-3, 1 - 1e-3); T = np.log(q / (1 - q))
    rv = np.random.default_rng(999); Xv, Pv = M.batch(countries, rv, te, 256)
    out = {}
    for thr in E["extraction_thresholds"]:
        XI = np.array([stlsq(Th, T[:, j], thr) for j in range(3)])
        mask = torch.tensor(XI != 0); mask[:, 0] = True
        xi = torch.tensor(XI, requires_grad=True); opt = torch.optim.Adam([xi], 1e-2); r = np.random.default_rng(0)
        law = lambda x, t: torch.sigmoid(M.features_t(x, t) @ (xi * mask).T) * M.UM
        for _ in range(100 if QUICK else 800):
            X, P = M.batch(countries, r, tr, 128); loss = M.rollout(law, X, P).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        XR = (xi * mask).detach().numpy(); np.save(d / f"law_thr{thr}.npy", XR)
        with torch.no_grad(): jv = float(M.rollout(lambda x, t: torch.sigmoid(M.features_t(x, t) @ torch.tensor(XR).T) * M.UM, Xv, Pv).mean())
        out[thr] = dict(terms=int((XR != 0).sum()), J_validation=jv, formula=M.law_text(XR))
    (d / "law_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return fold, out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "all"
    folds = FOLDS
    nproc = min(14, os.cpu_count(), len(folds) * len(E["seeds"]))
    lines = []
    if what in ("dl", "all"):
        log_msg(f"DL: {len(folds)} folds × {len(E['seeds'])} seeds", LOG)
        with Pool(nproc) as pool:
            for fold, g, r in pool.imap_unordered(task_dl, [(p, g) for p in folds for g in E["seeds"]]):
                log_msg(f"  DL {fold} g{g}: {r}", LOG); lines.append(f"DL {fold} g{g}: {r}")
    if what in ("ppo", "all"):
        log_msg(f"PPO: {len(folds)} folds", LOG)
        with Pool(min(14, os.cpu_count(), len(folds))) as pool:
            for fold, g, r in pool.imap_unordered(task_ppo, [(p, g) for p in folds for g in E["ppo_seeds"]]):
                log_msg(f"  PPO {fold} g{g}: {r}", LOG); lines.append(f"PPO {fold} g{g}: {r}")
    if what in ("law", "all"):
        log_msg("Extraction of explicit laws", LOG)
        with Pool(min(14, os.cpu_count(), len(folds))) as pool:
            for fold, out in pool.imap_unordered(task_law, folds):
                log_msg(f"  law {fold}: {None if out is None else {k: (v['terms'], round(v['J_validation'], 4)) for k, v in out.items()}}", LOG)
                if out: lines.append(f"law {fold}: " + "; ".join(f"threshold {k} -> {v['terms']} terms, J_val {v['J_validation']:.4f}" for k, v in out.items()))
    summary("Step 3: training", lines)
