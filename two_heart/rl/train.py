from __future__ import annotations

import argparse
import os
import random as py_random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from ..logic.features import PLAY_ACT_DIM
from ..logic.rl_policy import DEFAULT_WEIGHTS_PATH
from .elo import AgentSpec, run_elo_tournament
from .model import TwoHeartAgent
from .worker import rollout_worker_task


class NumpyOpponentPool:
    """Stores frozen past actor weights as compact fp32 NumPy dicts (persisted in checkpoints)."""

    def __init__(self, max_size: int = 16) -> None:
        self.max_size = max_size
        self.snapshots: list[dict[str, np.ndarray]] = []
        self.version: int = 0

    def add(self, weights: dict[str, np.ndarray]) -> None:
        snap = {k: v.copy() for k, v in weights.items()}
        self.snapshots.append(snap)
        if len(self.snapshots) > self.max_size:
            # Keep early anchor (index 0) and replace oldest mid-history snapshot
            self.snapshots.pop(1)
        self.version += 1

    def state_dict(self) -> dict:
        # Store as fp16 in checkpoint to keep checkpoint compact
        return {
            'version': self.version,
            'snapshots': [
                {k: v.astype(np.float16) for k, v in snap.items()}
                for snap in self.snapshots
            ],
        }

    def load_state_dict(self, data: dict) -> None:
        self.version = int(data.get('version', 0)) + 1
        self.snapshots = [
            {k: v.astype(np.float32) for k, v in snap.items()}
            for snap in data.get('snapshots', [])
        ]


def _merge_worker_chunks(chunks: list[dict]) -> dict:
    """Merge packed rollout arrays from all workers and offset trajectory indices."""
    pass_obs = np.concatenate([c['pass_obs'] for c in chunks], axis=0)
    pass_crit = np.concatenate([c['pass_crit'] for c in chunks], axis=0)
    pass_mask = np.concatenate([c['pass_mask'] for c in chunks], axis=0)
    pass_act = np.concatenate([c['pass_act'] for c in chunks], axis=0)
    pass_lp = np.concatenate([c['pass_lp'] for c in chunks], axis=0)
    pass_rew = np.concatenate([c['pass_rew'] for c in chunks], axis=0)
    pass_seats = np.concatenate([c['pass_seats'] for c in chunks], axis=0)

    play_obs = np.concatenate([c['play_obs'] for c in chunks], axis=0)
    play_crit = np.concatenate([c['play_crit'] for c in chunks], axis=0)
    play_act = np.concatenate([c['play_act'] for c in chunks], axis=0)
    play_lp = np.concatenate([c['play_lp'] for c in chunks], axis=0)
    play_rew = np.concatenate([c['play_rew'] for c in chunks], axis=0)
    play_seats = np.concatenate([c['play_seats'] for c in chunks], axis=0)

    n_play_total = len(play_obs)
    max_k = max(c['play_af'].shape[1] for c in chunks)
    play_af = np.zeros((n_play_total, max_k, PLAY_ACT_DIM), dtype=np.float32)
    play_mask = np.zeros((n_play_total, max_k), dtype=np.bool_)

    trajs: list[tuple[list[int], list[int]]] = []
    pass_off = 0
    play_off = 0
    score_sum_by_seats: dict[int, float] = {}
    entries_by_seats: dict[int, int] = {}

    for c in chunks:
        np_c = len(c['play_obs'])
        k_c = c['play_af'].shape[1]
        if np_c > 0:
            play_af[play_off:play_off + np_c, :k_c] = c['play_af']
            play_mask[play_off:play_off + np_c, :k_c] = c['play_mask']
        for p_idxs, g_idxs in c['trajs']:
            trajs.append((
                [i + pass_off for i in p_idxs],
                [i + play_off for i in g_idxs],
            ))
        pass_off += len(c['pass_obs'])
        play_off += np_c
        for sc, val in c['score_sum_by_seats'].items():
            score_sum_by_seats[sc] = score_sum_by_seats.get(sc, 0.0) + val
        for sc, cnt in c['entries_by_seats'].items():
            entries_by_seats[sc] = entries_by_seats.get(sc, 0) + cnt

    return {
        'pass_obs': pass_obs,
        'pass_crit': pass_crit,
        'pass_mask': pass_mask,
        'pass_act': pass_act,
        'pass_lp': pass_lp,
        'pass_rew': pass_rew,
        'pass_seats': pass_seats,
        'play_obs': play_obs,
        'play_crit': play_crit,
        'play_af': play_af,
        'play_mask': play_mask,
        'play_act': play_act,
        'play_lp': play_lp,
        'play_rew': play_rew,
        'play_seats': play_seats,
        'trajs': trajs,
        'games': sum(c['games'] for c in chunks),
        'shoots': sum(c['shoots'] for c in chunks),
        'throws_att': sum(c['throws_att'] for c in chunks),
        'throws_ok': sum(c['throws_ok'] for c in chunks),
        'score_sum_by_seats': score_sum_by_seats,
        'entries_by_seats': entries_by_seats,
    }


@torch.no_grad()
def compute_critic_and_gae(
    agent: TwoHeartAgent,
    batch: dict,
    device: torch.device,
    *,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute centralized full-info critic values on GPU, then unified GAE per trajectory."""
    agent.eval()

    def eval_critic(net: nn.Module, arr: np.ndarray, bs: int = 4096) -> np.ndarray:
        n = len(arr)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, bs):
            t = torch.from_numpy(arr[start:start + bs]).to(device)
            out[start:start + bs] = net(t).cpu().numpy()
        return out

    pass_vals = eval_critic(agent.pass_critic, batch['pass_crit'])
    play_vals = eval_critic(agent.play_critic, batch['play_crit'])
    agent.train()

    pass_rew = batch['pass_rew']
    play_rew = batch['play_rew']

    pass_adv = np.zeros(len(pass_vals), dtype=np.float32)
    pass_ret = np.zeros(len(pass_vals), dtype=np.float32)
    play_adv = np.zeros(len(play_vals), dtype=np.float32)
    play_ret = np.zeros(len(play_vals), dtype=np.float32)

    for p_idxs, g_idxs in batch['trajs']:
        # Unified sequence: pass steps followed by play steps
        n_p = len(p_idxs)
        n_g = len(g_idxs)
        T = n_p + n_g
        if T == 0:
            continue
        vals = [pass_vals[i] for i in p_idxs] + [play_vals[i] for i in g_idxs]
        rews = [pass_rew[i] for i in p_idxs] + [play_rew[i] for i in g_idxs]

        last_gae = 0.0
        for t in range(T - 1, -1, -1):
            next_v = 0.0 if t == T - 1 else vals[t + 1]
            delta = rews[t] + gamma * next_v - vals[t]
            last_gae = delta + gamma * gae_lambda * last_gae
            ret = last_gae + vals[t]
            if t < n_p:
                idx = p_idxs[t]
                pass_adv[idx] = last_gae
                pass_ret[idx] = ret
            else:
                idx = g_idxs[t - n_p]
                play_adv[idx] = last_gae
                play_ret[idx] = ret

    return pass_adv, pass_ret, play_adv, play_ret


def _normalize_adv_by_seat(advs: np.ndarray, seats: np.ndarray) -> np.ndarray:
    """Normalize advantages independently per table size so 3P-7P get balanced gradient magnitude."""
    out = np.empty_like(advs, dtype=np.float32)
    for sc in np.unique(seats):
        m = seats == sc
        a = advs[m]
        out[m] = (a - a.mean()) / (a.std() + 1e-8)
    return out


def ppo_update_pass(
    agent: TwoHeartAgent,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    advs_np: np.ndarray,
    rets_np: np.ndarray,
    device: torch.device,
    *,
    epochs: int = 4,
    minibatch_size: int = 512,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.015,
    max_grad_norm: float = 0.5,
    target_kl: float = 0.03,
) -> dict[str, float]:
    N = len(batch['pass_obs'])
    if N == 0:
        return {'pass_pg': 0.0, 'pass_vf': 0.0, 'pass_ent': 0.0}

    obs = torch.from_numpy(batch['pass_obs']).to(device)
    critic = torch.from_numpy(batch['pass_crit']).to(device)
    mask = torch.from_numpy(batch['pass_mask']).to(device)
    actions = torch.from_numpy(batch['pass_act']).to(device)
    old_lp = torch.from_numpy(batch['pass_lp']).to(device)
    advs = torch.from_numpy(_normalize_adv_by_seat(advs_np, batch['pass_seats'])).to(device)
    rets = torch.from_numpy(rets_np).to(device)

    pg_sum = vf_sum = ent_sum = kl_sum = 0.0
    steps = 0

    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for start in range(0, N, minibatch_size):
            idx = perm[start:start + minibatch_size]
            logits = agent.pass_actor(obs[idx]).masked_fill(~mask[idx], -1e9)
            dist = Categorical(logits=logits)
            new_lp = dist.log_prob(actions[idx])
            ent = dist.entropy().mean()

            log_ratio = new_lp - old_lp[idx]
            ratio = torch.exp(log_ratio)
            a_mb = advs[idx]
            surr1 = ratio * a_mb
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * a_mb
            pg_loss = -torch.min(surr1, surr2).mean()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()

            vals = agent.pass_critic(critic[idx])
            vf_loss = F.mse_loss(vals, rets[idx])

            loss = pg_loss + vf_coef * vf_loss - ent_coef * ent
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(agent.pass_actor.parameters()) + list(agent.pass_critic.parameters()),
                max_grad_norm,
            )
            optimizer.step()

            pg_sum += pg_loss.item()
            vf_sum += vf_loss.item()
            ent_sum += ent.item()
            kl_sum += approx_kl.item()
            steps += 1
        if steps > 0 and (kl_sum / steps) > target_kl:
            break

    return {
        'pass_pg': pg_sum / max(1, steps),
        'pass_vf': vf_sum / max(1, steps),
        'pass_ent': ent_sum / max(1, steps),
    }


def ppo_update_play(
    agent: TwoHeartAgent,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    advs_np: np.ndarray,
    rets_np: np.ndarray,
    device: torch.device,
    *,
    epochs: int = 4,
    minibatch_size: int = 1024,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.015,
    max_grad_norm: float = 0.5,
    target_kl: float = 0.03,
) -> dict[str, float]:
    N = len(batch['play_obs'])
    if N == 0:
        return {'play_pg': 0.0, 'play_vf': 0.0, 'play_ent': 0.0, 'play_kl': 0.0}

    obs = torch.from_numpy(batch['play_obs']).to(device)
    critic = torch.from_numpy(batch['play_crit']).to(device)
    act_feats = torch.from_numpy(batch['play_af']).to(device)
    act_mask = torch.from_numpy(batch['play_mask']).to(device)
    multi_mask = (act_mask.sum(dim=1) > 1).float()
    actions = torch.from_numpy(batch['play_act']).to(device)
    old_lp = torch.from_numpy(batch['play_lp']).to(device)
    advs = torch.from_numpy(_normalize_adv_by_seat(advs_np, batch['play_seats'])).to(device)
    rets = torch.from_numpy(rets_np).to(device)

    pg_sum = vf_sum = ent_sum = kl_sum = 0.0
    steps = 0

    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for start in range(0, N, minibatch_size):
            idx = perm[start:start + minibatch_size]
            m_mb = act_mask[idx]
            b_max_k = int(m_mb.sum(dim=1).max().item())
            m_mb = m_mb[:, :b_max_k]
            af_mb = act_feats[idx, :b_max_k]

            logits = agent.play_actor(obs[idx], af_mb).masked_fill(~m_mb, -1e9)
            dist = Categorical(logits=logits)
            new_lp = dist.log_prob(actions[idx])
            ent_vec = dist.entropy()

            mm = multi_mask[idx]
            denom = mm.sum().clamp_min(1.0)

            log_ratio = new_lp - old_lp[idx]
            ratio = torch.exp(log_ratio)
            a_mb = advs[idx]
            surr1 = ratio * a_mb
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * a_mb
            pg_loss = -(torch.min(surr1, surr2) * mm).sum() / denom
            ent = (ent_vec * mm).sum() / denom

            with torch.no_grad():
                approx_kl = (((ratio - 1.0) - log_ratio) * mm).sum() / denom

            vals = agent.play_critic(critic[idx])
            vf_loss = F.mse_loss(vals, rets[idx])
            obs_v = agent.play_actor.obs_value(obs[idx], detach_state=True)
            obs_vf_loss = F.mse_loss(obs_v, rets[idx])

            loss = pg_loss + vf_coef * vf_loss + 0.5 * obs_vf_loss - ent_coef * ent
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(agent.play_actor.parameters()) + list(agent.play_critic.parameters()),
                max_grad_norm,
            )
            optimizer.step()

            pg_sum += pg_loss.item()
            vf_sum += vf_loss.item()
            ent_sum += ent.item()
            kl_sum += approx_kl.item()
            steps += 1
        if steps > 0 and (kl_sum / steps) > target_kl:
            break

    return {
        'play_pg': pg_sum / max(1, steps),
        'play_vf': vf_sum / max(1, steps),
        'play_ent': ent_sum / max(1, steps),
        'play_kl': kl_sum / max(1, steps),
    }


def _save_checkpoint(data: dict, path: Path) -> None:
    temp_path = path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        torch.save(data, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def train(args: argparse.Namespace) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    seat_choices = tuple(int(s) for s in args.seats.split(','))
    eval_seats = tuple(sorted(set(seat_choices)))
    num_workers = max(1, min(args.workers, os.cpu_count() or 4))

    print(
        f'Training Unified Two Heart RL (seats={seat_choices}) on {device} '
        f'with {num_workers} rollout workers',
        flush=True,
    )
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = py_random.Random(args.seed)

    agent = TwoHeartAgent().to(device)
    pass_opt = torch.optim.Adam(
        list(agent.pass_actor.parameters()) + list(agent.pass_critic.parameters()),
        lr=args.pass_lr, eps=1e-5,
    )
    play_opt = torch.optim.Adam(
        list(agent.play_actor.parameters()) + list(agent.play_critic.parameters()),
        lr=args.play_lr, eps=1e-5,
    )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_path = Path(args.export_path)

    pool = NumpyOpponentPool(max_size=16)
    start_iter = 1
    total_games = 0
    best_elo = -float('inf')
    best_actor_w: dict[str, np.ndarray] | None = None

    if args.resume:
        resume_path = Path(args.resume)
        ckpt = torch.load(resume_path, map_location='cpu', weights_only=False)
        agent.load_state_dict(ckpt['agent'])
        pass_opt.load_state_dict(ckpt['pass_opt'])
        play_opt.load_state_dict(ckpt['play_opt'])
        start_iter = int(ckpt.get('iter', 0)) + 1
        total_games = int(ckpt.get('total_games', 0))
        if 'pool' in ckpt:
            pool.load_state_dict(ckpt['pool'])
        if not args.reset_best:
            best_elo = float(ckpt.get('best_elo', -float('inf')))
            best_actor_w = ckpt.get('best_actor_w')
            if best_actor_w is None and np.isfinite(best_elo):
                # Older latest.pt files stored the champion only in a sibling best.pt.
                best_path = resume_path.with_name('best.pt')
                if best_path.is_file():
                    best = ckpt if best_path == resume_path else torch.load(
                        best_path, map_location='cpu', weights_only=False,
                    )
                    if best['iter'] < start_iter and best.get('best_elo') == best_elo:
                        best_actor_w = {
                            f'{prefix}.{name}': tensor.numpy().copy()
                            for prefix in ('pass', 'play')
                            for key, tensor in best['agent'].items()
                            if key.startswith(f'{prefix}_actor.')
                            for name in (key.split('.', 1)[1],)
                        }
                if best_actor_w is None:
                    raise ValueError(
                        f'Champion weights missing for {resume_path}. Restore its best.pt '
                        'or use --reset-best to start a new league champion.'
                    )
        print(
            f'Resumed from {args.resume} at iter {start_iter} '
            f'(games={total_games}, pool={len(pool.snapshots)}, best_elo={best_elo:.1f})',
            flush=True,
        )

    if not pool.snapshots:
        pool.add(agent.actor_numpy_weights())

    t0 = time.monotonic()
    last_sent_pool_version = -1

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for it in range(start_iter, start_iter + args.iters):
            it_start = time.monotonic()

            progress = min(1.0, (it - start_iter) / max(1, args.iters - 1))
            cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
            cur_play_lr = args.min_lr + (args.play_lr - args.min_lr) * cosine
            cur_pass_lr = args.min_lr + (args.pass_lr - args.min_lr) * cosine
            for pg in play_opt.param_groups:
                pg['lr'] = float(cur_play_lr)
            for pg in pass_opt.param_groups:
                pg['lr'] = float(cur_pass_lr)
            ent_coef = args.ent_start + (args.ent_end - args.ent_start) * progress

            actor_w = agent.actor_numpy_weights()
            send_pool = pool.snapshots if pool.version != last_sent_pool_version else None
            pool_ver = pool.version
            last_sent_pool_version = pool.version

            # Distribute games evenly across workers and across all requested seat counts
            all_seats = [seat_choices[(it * args.games_per_iter + i) % len(seat_choices)]
                         for i in range(args.games_per_iter)]
            rng.shuffle(all_seats)
            worker_args = []
            for w_idx in range(num_workers):
                slice_seats = all_seats[w_idx::num_workers]
                if slice_seats:
                    worker_args.append((
                        actor_w,
                        send_pool,
                        pool_ver,
                        slice_seats,
                        rng.randint(0, 2**31 - 1),
                        args.past_prob,
                        args.heuristic_prob,
                    ))

            chunks = list(executor.map(rollout_worker_task, worker_args))
            batch = _merge_worker_chunks(chunks)
            total_games += batch['games']

            pass_adv, pass_ret, play_adv, play_ret = compute_critic_and_gae(
                agent, batch, device, gamma=args.gamma, gae_lambda=args.gae_lambda,
            )
            p_metrics = ppo_update_pass(
                agent, pass_opt, batch, pass_adv, pass_ret, device,
                epochs=args.ppo_epochs, minibatch_size=512, ent_coef=ent_coef,
            )
            g_metrics = ppo_update_play(
                agent, play_opt, batch, play_adv, play_ret, device,
                epochs=args.ppo_epochs, minibatch_size=1024, ent_coef=ent_coef,
            )

            if it % args.pool_interval == 0:
                pool.add(agent.actor_numpy_weights())

            if args.snapshot_dir and args.snapshot_interval > 0 and it % args.snapshot_interval == 0:
                snap_dir = Path(args.snapshot_dir)
                snap_dir.mkdir(parents=True, exist_ok=True)
                agent.export_lightweight(
                    snap_dir / f'rl_iter{it:04d}.thw',
                    meta={'iter': it, 'total_games': total_games, 'seats': list(eval_seats)},
                )

            dt = time.monotonic() - it_start
            if it == start_iter or it % args.log_interval == 0:
                gps = batch['games'] / max(1e-3, dt)
                tot_entries = sum(batch['entries_by_seats'].values())
                throw_rate = batch['throws_att'] / max(1, tot_entries)
                throw_ok = batch['throws_ok'] / max(1, batch['throws_att'])
                print(
                    f'[Iter {it:4d}] games={total_games:7d} ({dt:4.1f}s, {gps:5.1f} g/s) | '
                    f'shoots={batch["shoots"]:2d} throws={throw_rate:.2f}({throw_ok*100:4.0f}%) | '
                    f'play_vf={g_metrics["play_vf"]:.4f} ent={g_metrics["play_ent"]:.3f} '
                    f'kl={g_metrics["play_kl"]:.4f} | pass_ent={p_metrics["pass_ent"]:.3f}',
                    flush=True,
                )

            if it % args.eval_interval == 0 or it == start_iter + args.iters - 1:
                eval_w = agent.actor_numpy_weights()
                # Evaluate in a true RL-League Elo tournament (current vs champion + diverse pool snapshots;
                # heuristic is included ONLY as the 1000-Elo ruler, never as the sole target).
                league: list[AgentSpec] = [
                    AgentSpec(name='heuristic', kind='heuristic'),
                    AgentSpec(name='candidate', kind='rl', weights=eval_w),
                ]
                if best_actor_w is not None:
                    league.append(AgentSpec(name='champion', kind='rl', weights=best_actor_w))
                if pool.snapshots:
                    n_p = len(pool.snapshots)
                    pick_idxs = sorted({0, n_p // 2, n_p - 1})
                    for idx_p in pick_idxs:
                        league.append(AgentSpec(name=f'pool_{idx_p}', kind='rl', weights=pool.snapshots[idx_p]))

                eval_deals = {3: 30, 4: 24, 5: 20, 6: 18, 7: 16}
                report = run_elo_tournament(
                    league,
                    seat_counts=eval_seats,
                    deals_per_seat={sc: eval_deals.get(sc, 18) for sc in eval_seats},
                    seed=2026,
                    workers=num_workers,
                    executor=executor,
                )
                rows_by_name = {row['name']: row for row in report['leaderboard']}
                cand_row = rows_by_name['candidate']
                champ_elo = rows_by_name['champion']['elo'] if 'champion' in rows_by_name else None
                cand_elo = float(cand_row['elo'])
                elapsed = (time.monotonic() - t0) / 60.0
                seat_str = ' | '.join(
                    f"{sc}p:{cand_row['elo_by_seats'][str(sc)]:.0f}" for sc in eval_seats
                )
                champ_str = f' vs champ={champ_elo:.1f}' if champ_elo is not None else ''
                print(
                    f"  >> LEAGUE ELO ({elapsed:.1f}m, {report['total_games']}g): "
                    f"cand={cand_elo:.1f}±{cand_row['ci95']:.1f}{champ_str} "
                    f"(throws={cand_row['throws_per_game']:.2f}@{cand_row['throw_success']*100:.0f}%) | {seat_str}",
                    flush=True,
                )

                promoted = (best_actor_w is None) or (champ_elo is not None and cand_elo > champ_elo)
                if promoted:
                    best_elo = cand_elo
                    best_actor_w = eval_w
                ckpt_data = {
                    'iter': it,
                    'total_games': total_games,
                    'agent': agent.state_dict(),
                    'pass_opt': pass_opt.state_dict(),
                    'play_opt': play_opt.state_dict(),
                    'pool': pool.state_dict(),
                    'best_elo': best_elo,
                    'best_actor_w': best_actor_w,
                }
                _save_checkpoint(ckpt_data, ckpt_dir / 'latest.pt')

                if promoted:
                    _save_checkpoint(ckpt_data, ckpt_dir / 'best.pt')
                    agent.export_lightweight(
                        export_path,
                        meta={
                            'iter': it,
                            'total_games': total_games,
                            'seats': list(eval_seats),
                            'elo': round(cand_elo, 1),
                            'elo_by_seats': cand_row['elo_by_seats'],
                        },
                    )
                    print(
                        f'  ** New CHAMPION exported -> {export_path} (Elo={best_elo:.1f}) **',
                        flush=True,
                    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Train unified 3-7 player Two Heart RL agent.')
    p.add_argument('--seats', type=str, default='3,4,5,6,7')
    p.add_argument('--iters', type=int, default=400)
    p.add_argument('--games-per-iter', type=int, default=320)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--ppo-epochs', type=int, default=4)
    p.add_argument('--play-lr', type=float, default=6e-4)
    p.add_argument('--pass-lr', type=float, default=6e-4)
    p.add_argument('--min-lr', type=float, default=8e-5)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--ent-start', type=float, default=0.020)
    p.add_argument('--ent-end', type=float, default=0.002)
    p.add_argument('--past-prob', type=float, default=0.30)
    p.add_argument('--heuristic-prob', type=float, default=0.0)
    p.add_argument('--pool-interval', type=int, default=15)
    p.add_argument('--log-interval', type=int, default=5)
    p.add_argument('--eval-interval', type=int, default=20)
    p.add_argument('--checkpoint-dir', type=str, default='checkpoints/rl_unified')
    p.add_argument('--export-path', type=str, default=str(DEFAULT_WEIGHTS_PATH))
    p.add_argument('--resume', type=str, default='')
    p.add_argument('--reset-best', action='store_true')
    p.add_argument('--snapshot-dir', type=str, default='')
    p.add_argument('--snapshot-interval', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cpu', action='store_true')
    return p.parse_args()


if __name__ == '__main__':
    train(parse_args())
