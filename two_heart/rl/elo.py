from __future__ import annotations

import argparse
import json
import math
import os
import random as py_random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path

import numpy as np

from ..logic.computer import (
    easy_pass_cards as easy_pass, easy_play_cards as easy_play,
    heuristic_pass_cards as heuristic_pass, heuristic_play_cards as heuristic_play,
)
from ..logic.features import encode_play_obs
from ..logic.game import DECK, card_suit, components, strength
from ..logic.rl_policy import (
    DEFAULT_WEIGHTS_PATH, LightweightRLPolicy, _avoid_last_seat_self_feed,
    load_weights_file, select_play_with_pimc,
)
from .env import TwoHeartEnv
from .eval import make_fixed_deals
from .worker import _sample_pass_np, _sample_play_np


ANCHOR_NAME = 'heuristic'
ANCHOR_ELO = 1000.0
ELO_SCALE = 400.0 / math.log(10.0)
AUDIT_METRICS = (
    'self_feed_tricks', 'self_feed_points', 'last_seat_avoidable_takes', 'last_seat_avoidable_points',
    'last_seat_optional_self_feed_points', 'void_throw_penalty_points', 'queen_pair_lead_self_feed_points',
)


@dataclass
class AgentSpec:
    name: str
    kind: str  # 'easy' | 'heuristic' | 'random' | 'rl' | 'rl_pimc' | 'rl_policy'
    weights: dict[str, np.ndarray] | None = None
    path: str | None = None


def load_agent_spec(spec_str: str) -> AgentSpec:
    """Parse named or unnamed weights with optional :pimc or :policy mode."""
    if spec_str == 'easy':
        return AgentSpec(name='easy', kind='easy')
    if spec_str == 'heuristic':
        return AgentSpec(name='heuristic', kind='heuristic')
    if spec_str == 'random':
        return AgentSpec(name='random', kind='random')
    label_and_path = spec_str
    kind = 'rl'
    mode = ''
    for suffix in ('pimc', 'policy'):
        if spec_str.endswith(f':{suffix}'):
            mode = f'_{suffix}'
            kind += mode
            label_and_path = spec_str.removesuffix(f':{suffix}')
            break
    if '=' in label_and_path:
        name, path_str = label_and_path.split('=', 1)
    else:
        path_str = label_and_path
        name = Path(path_str).stem + mode
    w, _ = load_weights_file(path_str)
    if kind == 'rl_pimc' and 'play.v_head.weight' not in w:
        raise ValueError(f'PIMC needs a value head, which is missing from {path_str}')
    return AgentSpec(name=name, kind=kind, weights=w, path=str(Path(path_str)))


def _play_elo_batch(args: tuple, audit: bool = False) -> list[dict]:
    """Worker: play a list of (deal_id, seat_count, hands, pass_offset, seat_agent_names) games."""
    agent_map, tasks, seed = args
    py_rng = py_random.Random(seed)
    np_rng = np.random.default_rng(seed)
    policies = {name: LightweightRLPolicy(spec['path']) for name, spec in agent_map.items() if spec['kind'] == 'rl_policy'}

    outcomes: list[dict] = []
    for deal_id, seat_count, hands, pass_offset, seat_names in tasks:
        env = TwoHeartEnv(seat_count=seat_count, rng=py_rng)
        env.reset(seat_count=seat_count, hands=hands, pass_offset=pass_offset)
        if audit:
            audited_seat = next(i for i, name in enumerate(seat_names) if name != ANCHOR_NAME)
            mistakes = dict.fromkeys(AUDIT_METRICS, 0)
            audited_void_throw = False
            audited_queen_pair = False

        for seat in range(seat_count):
            spec = agent_map[seat_names[seat]]
            if spec['kind'] == 'easy':
                for c in easy_pass(env.hands[seat]):
                    env.step_pass_card(seat, c)
            elif spec['kind'] == 'heuristic':
                for c in heuristic_pass(env.hands[seat]):
                    env.step_pass_card(seat, c)
            elif spec['kind'] == 'random':
                for c in py_rng.sample(env.hands[seat], 3):
                    env.step_pass_card(seat, c)
            else:
                for _ in range(3):
                    obs, _, mask, t2c = env.get_pass_state(seat)
                    chosen_t, _ = _sample_pass_np(spec['weights'], obs, mask, np_rng, greedy=True)
                    env.step_pass_card(seat, t2c[chosen_t])
        env.finish_pass_phase()

        while env.phase == 'play':
            seat = env.turn
            spec = agent_map[seat_names[seat]]
            if spec['kind'] == 'easy':
                cards = easy_play(
                    env.hands[seat],
                    env.plays,
                    first=(env.trick_number == 1),
                    hearts_broken=env.hearts_broken,
                    last=(len(env.plays) + 1 == seat_count),
                )
            elif spec['kind'] == 'heuristic':
                recipient = (seat + env.pass_offset) % seat_count
                cards = heuristic_play(
                    env.hands[seat],
                    env.plays,
                    first=(env.trick_number == 1),
                    hearts_broken=env.hearts_broken,
                    last=(len(env.plays) + 1 == seat_count),
                    seat_count=seat_count,
                    tricks=env.tricks,
                    seat=seat,
                    passed=(recipient, env.pass_selected[seat]),
                )
            elif spec['kind'] == 'random':
                _, _, _, cands, _ = env.get_play_state()
                cards = py_rng.choice(cands)
            elif spec['kind'] == 'rl_policy':
                cards = policies[seat_names[seat]].select_play(
                    hand=env.hands[seat], plays=env.plays,
                    first=env.trick_number == 1, hearts_broken=env.hearts_broken,
                    seat=seat, seat_count=seat_count, tricks=env.tricks, round_scores=env.scores,
                    pass_offset=env.pass_offset, passed_cards=env.pass_selected[seat], received_cards=env.received[seat],
                )
                if audit and len(env.plays) == seat_count - 1:
                    _, _, _, cands, _ = env.get_play_state()
            elif spec['kind'] == 'rl_pimc':
                _, obs, _, cands, act_feats = env.get_play_state()
                if len(cands) == 1:
                    cards = cands[0]
                else:
                    _, unseen_by_suit, _ = encode_play_obs(
                        seat=seat, hand=env.hands[seat], plays=env.plays,
                        played_by_seat=env.played_by_seat, void_by_seat=env.void_by_seat,
                        round_scores=env.scores, hearts_broken=env.hearts_broken,
                        pass_offset=env.pass_offset, passed_cards=env.pass_selected[seat],
                        received_cards=env.received[seat], seat_count=seat_count,
                    )
                    cards = select_play_with_pimc(
                        w=spec['weights'], obs=obs, act_feats=act_feats, cands=cands,
                        hand=env.hands[seat], plays=env.plays,
                        played_by_seat=env.played_by_seat, void_by_seat=env.void_by_seat,
                        scores=env.scores, hearts_broken=env.hearts_broken,
                        seat=seat, seat_count=seat_count, pass_offset=env.pass_offset,
                        passed_cards=env.pass_selected[seat], received_cards=env.received[seat],
                        unseen_by_suit=unseen_by_suit, use_np=True,
                    )
            else:
                _, obs, _, cands, act_feats = env.get_play_state()
                idx, _ = _sample_play_np(spec['weights'], obs, act_feats, np_rng, greedy=True)
                cards = cands[idx]
            last = audit and len(env.plays) == seat_count - 1
            if audit and not env.plays:
                suit = card_suit(cards[0])
                audited_void_throw = seat == audited_seat and len(components(cards)) > 1 and not any(
                    card_suit(c) == suit for other, hand in enumerate(env.hands) if other != seat for c in hand
                )
                audited_queen_pair = seat == audited_seat and len(cards) == 2 and all(DECK[c].score == 13 for c in cards)
            if last and seat == audited_seat:
                lower_cost = _avoid_last_seat_self_feed(cards, cands, env.plays, env.scores, seat)
                mistakes['last_seat_optional_self_feed_points'] += (
                    sum(DECK[c].score for c in cards) - sum(DECK[c].score for c in lower_cost)
                )
            env.step_play(cards)
            if last and env.turn == audited_seat:
                finished = env.tricks[-1]
                own_cards = next(play['cards'] for play in finished if play['seat'] == audited_seat)
                own_points = sum(DECK[c].score for c in own_cards)
                points = sum(DECK[c].score for play in finished for c in play['cards'])
                if audited_void_throw:
                    mistakes['void_throw_penalty_points'] += points
                if audited_queen_pair:
                    mistakes['queen_pair_lead_self_feed_points'] += own_points
                if own_points:
                    mistakes['self_feed_tricks'] += 1
                    mistakes['self_feed_points'] += own_points
                if seat == audited_seat and len(cands) > 1:
                    lead = finished[0]['cards']
                    suit = card_suit(lead[0])
                    current_high = max(strength(play['cards'], suit, lead) for play in finished[:-1])
                    if points and any(strength(cand, suit, lead) < current_high for cand in cands):
                        mistakes['last_seat_avoidable_takes'] += 1
                        mistakes['last_seat_avoidable_points'] += points

        outcomes.append({
            'deal_id': deal_id,
            'seat_count': seat_count,
            'names': seat_names,
            'added': list(env.added),
            'throws_att': list(env.throws_attempted),
            'throws_ok': list(env.throws_succeeded),
        })
        if audit:
            outcomes[-1]['mistakes'] = dict.fromkeys(AUDIT_METRICS, 0) if env.shooter == audited_seat else mistakes
            outcomes[-1]['audited_score'] = env.added[audited_seat]
            outcomes[-1]['audited_moon'] = env.shooter == audited_seat
    return outcomes


def run_mistake_audit(
    agents: list[AgentSpec], *, seat_counts: tuple[int, ...], deals_per_size: int, seed: int, workers: int,
) -> dict:
    """Audit each RL agent against heuristic opponents on the same deals and seats."""
    if not agents or any(agent.kind not in ('rl', 'rl_pimc', 'rl_policy') or agent.name == ANCHOR_NAME for agent in agents):
        raise ValueError('The audit requires RL agents with names other than heuristic.')
    held_out = {sc: make_fixed_deals(sc, deals_per_size, seed=seed) for sc in seat_counts}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for agent in agents:
            tasks = []
            for sc, deals in held_out.items():
                for deal_id, (hands, offset) in enumerate(deals):
                    for seat in range(sc):
                        names = tuple(agent.name if i == seat else ANCHOR_NAME for i in range(sc))
                        tasks.append((deal_id, sc, hands, offset, names))
            agent_map = {
                ANCHOR_NAME: {'kind': 'heuristic', 'weights': None},
                agent.name: {'kind': agent.kind, 'weights': agent.weights, 'path': agent.path},
            }
            batches = [(agent_map, tasks[i::workers], seed + i) for i in range(min(workers, len(tasks)))]
            results = [out for batch in executor.map(_play_elo_batch, batches, repeat(True)) for out in batch]
            rows.append({
                'name': agent.name,
                'games': len(results),
                'moons': sum(out['audited_moon'] for out in results),
                'avg_added_score': round(sum(out['audited_score'] for out in results) / len(results), 3),
                **{key: sum(out['mistakes'][key] for out in results) for key in AUDIT_METRICS},
            })
    return {'seed': seed, 'seat_counts': seat_counts, 'deals_per_size': deals_per_size, 'agents': rows}


def fit_bradley_terry_elo(
    names: list[str],
    pair_wins: np.ndarray,
    *,
    anchor_name: str = ANCHOR_NAME,
    anchor_elo: float = ANCHOR_ELO,
    prior_draws: float = 0.25,
    max_iters: int = 500,
    tol: float = 1e-8,
) -> dict[str, float]:
    """Compute order-invariant Bradley-Terry MLE Elo ratings using Hunter's MM algorithm.

    pair_wins[i, j] = number of pairwise wins (draws count as 0.5 each) of player i over player j.
    A tiny symmetric prior_draws regularizer keeps ratings finite even for undefeated players.
    """
    n = len(names)
    if n == 0:
        return {}
    if n == 1:
        return {names[0]: anchor_elo}

    W = pair_wins.astype(np.float64).copy()
    # Add tiny symmetric prior only on pairs that exist to guarantee a connected graph
    for i in range(n):
        for j in range(n):
            if i != j:
                W[i, j] += prior_draws
    N = W + W.T
    wins_i = W.sum(axis=1)

    p = np.ones(n, dtype=np.float64)
    for _ in range(max_iters):
        denom = np.zeros(n, dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i != j and N[i, j] > 0.0:
                    denom[i] += N[i, j] / (p[i] + p[j])
        p_new = np.where(denom > 0.0, wins_i / np.maximum(denom, 1e-12), p)
        # Normalize geometric mean to 1 for numerical stability
        p_new /= math.exp(float(np.mean(np.log(np.maximum(p_new, 1e-15)))))
        if np.max(np.abs(np.log(p_new) - np.log(p))) < tol:
            p = p_new
            break
        p = p_new

    ratings = np.log(np.maximum(p, 1e-15)) * ELO_SCALE
    anchor_idx = names.index(anchor_name) if anchor_name in names else 0
    ratings = ratings - ratings[anchor_idx] + anchor_elo
    return {name: float(ratings[i]) for i, name in enumerate(names)}


def _outcomes_to_pair_matrix(outcomes: list[dict], name_to_idx: dict[str, int]) -> np.ndarray:
    """Convert multi-player game outcomes into pairwise win/draw counts (lower added score wins)."""
    n = len(name_to_idx)
    W = np.zeros((n, n), dtype=np.float64)
    for out in outcomes:
        s_names = out['names']
        added = out['added']
        m = len(s_names)
        # Weight each unordered pair by 1/(m-1) so every game contributes equal total weight per seat
        # regardless of whether it's a 3-player or 7-player table!
        weight = 1.0 / float(m - 1)
        for i in range(m):
            ai = name_to_idx[s_names[i]]
            for j in range(i + 1, m):
                aj = name_to_idx[s_names[j]]
                if ai == aj:
                    continue
                if added[i] < added[j]:
                    W[ai, aj] += weight
                elif added[j] < added[i]:
                    W[aj, ai] += weight
                else:
                    W[ai, aj] += 0.5 * weight
                    W[aj, ai] += 0.5 * weight
    return W


def compute_elo_with_ci(
    names: list[str],
    outcomes: list[dict],
    *,
    anchor_name: str = ANCHOR_NAME,
    anchor_elo: float = ANCHOR_ELO,
    bootstrap_samples: int = 200,
    seed: int = 12345,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute Bradley-Terry MLE Elo + 95% confidence interval by deal-level bootstrap."""
    name_to_idx = {name: i for i, name in enumerate(names)}
    W = _outcomes_to_pair_matrix(outcomes, name_to_idx)
    point_elo = fit_bradley_terry_elo(names, W, anchor_name=anchor_name, anchor_elo=anchor_elo)

    # Group outcomes by (seat_count, deal_id) so bootstrap resamples independent deals
    by_deal: dict[tuple[int, int], list[dict]] = {}
    for out in outcomes:
        by_deal.setdefault((out['seat_count'], out['deal_id']), []).append(out)
    deal_keys = list(by_deal.keys())
    if bootstrap_samples <= 0 or len(deal_keys) < 4:
        return point_elo, {name: 0.0 for name in names}

    deal_matrices = [_outcomes_to_pair_matrix(by_deal[k], name_to_idx) for k in deal_keys]
    rng = np.random.default_rng(seed)
    boot_vals: dict[str, list[float]] = {name: [] for name in names}
    num_deals = len(deal_matrices)
    stacked = np.stack(deal_matrices, axis=0)

    for _ in range(bootstrap_samples):
        idxs = rng.integers(0, num_deals, size=num_deals)
        W_b = stacked[idxs].sum(axis=0)
        elo_b = fit_bradley_terry_elo(names, W_b, anchor_name=anchor_name, anchor_elo=anchor_elo)
        for name in names:
            boot_vals[name].append(elo_b[name])

    ci95 = {}
    for name in names:
        arr = np.asarray(boot_vals[name], dtype=np.float64)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        ci95[name] = float((hi - lo) / 2.0)
    return point_elo, ci95


def _build_tournament_schedule(
    names: list[str],
    seat_counts: tuple[int, ...],
    deals_per_seat: dict[int, int],
    seed: int,
) -> list[tuple[int, int, list[list[int]], int, tuple[str, ...]]]:
    """Create balanced duplicate-deal multi-player tables across all agents and table sizes."""
    rng = py_random.Random(seed)
    tasks: list[tuple[int, int, list[list[int]], int, tuple[str, ...]]] = []

    for sc in seat_counts:
        deals = make_fixed_deals(sc, deals_per_seat[sc], seed=seed)
        for deal_id, (hands, pass_offset) in enumerate(deals):
            # Sample a diverse table lineup of `sc` seats containing at least 2 distinct agents
            if len(names) >= sc:
                lineup = rng.sample(names, k=sc)
            else:
                # Include every agent at least once, then fill remaining seats randomly
                lineup = list(names) + [rng.choice(names) for _ in range(sc - len(names))]
                rng.shuffle(lineup)
            # Duplicate-rotate lineup across ALL `sc` seat positions so deal luck cancels out!
            for rot in range(sc):
                rotated = tuple(lineup[(i + rot) % sc] for i in range(sc))
                tasks.append((deal_id, sc, hands, pass_offset, rotated))
    return tasks


def run_elo_tournament(
    agents: list[AgentSpec],
    *,
    seat_counts: tuple[int, ...] = (3, 4, 5, 6, 7),
    deals_per_seat: dict[int, int] | None = None,
    seed: int = 7777,
    workers: int = 10,
    executor: ProcessPoolExecutor | None = None,
    anchor_name: str = ANCHOR_NAME,
    anchor_elo: float = ANCHOR_ELO,
) -> dict:
    """Run a parallel multi-player duplicate-deal tournament and compute Elo ratings."""
    default_deals = {3: 45, 4: 36, 5: 30, 6: 26, 7: 22}
    counts = deals_per_seat or {sc: default_deals.get(sc, 24) for sc in seat_counts}
    names = [a.name for a in agents]
    agent_map = {a.name: {'kind': a.kind, 'weights': a.weights, 'path': a.path} for a in agents}
    tasks = _build_tournament_schedule(names, seat_counts, counts, seed=seed)

    own_exec = executor is None
    if own_exec:
        executor = ProcessPoolExecutor(max_workers=workers)
    try:
        chunks = [tasks[i::workers] for i in range(workers)]
        worker_args = [
            (agent_map, ch, seed + 1009 * idx)
            for idx, ch in enumerate(chunks) if ch
        ]
        all_outcomes: list[dict] = []
        for res in executor.map(_play_elo_batch, worker_args):
            all_outcomes.extend(res)
    finally:
        if own_exec:
            executor.shutdown(wait=True)

    overall_elo, overall_ci = compute_elo_with_ci(
        names, all_outcomes, anchor_name=anchor_name, anchor_elo=anchor_elo, seed=seed + 1,
    )

    by_seat_elo: dict[int, dict[str, float]] = {}
    for sc in seat_counts:
        sc_outcomes = [o for o in all_outcomes if o['seat_count'] == sc]
        elo_sc, _ = compute_elo_with_ci(
            names, sc_outcomes, anchor_name=anchor_name, anchor_elo=anchor_elo, bootstrap_samples=0,
        )
        by_seat_elo[sc] = elo_sc

    # Per-agent summary stats
    games_played = {name: 0 for name in names}
    score_ratio_sum = {name: 0.0 for name in names}
    win_sum = {name: 0.0 for name in names}
    throw_att = {name: 0 for name in names}
    throw_ok = {name: 0 for name in names}

    for out in all_outcomes:
        sc = out['seat_count']
        eq_score = 52.0 / sc
        min_a = min(out['added'])
        winners = [i for i, a in enumerate(out['added']) if a == min_a]
        for i, name in enumerate(out['names']):
            games_played[name] += 1
            score_ratio_sum[name] += out['added'][i] / eq_score
            if i in winners:
                win_sum[name] += 1.0 / len(winners)
            throw_att[name] += out['throws_att'][i]
            throw_ok[name] += out['throws_ok'][i]

    leaderboard = []
    for name in sorted(names, key=lambda n: overall_elo[n], reverse=True):
        gp = max(1, games_played[name])
        leaderboard.append({
            'name': name,
            'elo': round(overall_elo[name], 1),
            'ci95': round(overall_ci[name], 1),
            'games': games_played[name],
            'score_ratio': round(score_ratio_sum[name] / gp, 4),
            'win_rate': round(win_sum[name] / gp, 4),
            'throws_per_game': round(throw_att[name] / gp, 3),
            'throw_success': round(throw_ok[name] / max(1, throw_att[name]), 4),
            'elo_by_seats': {str(sc): round(by_seat_elo[sc][name], 1) for sc in seat_counts},
        })

    return {
        'anchor': {'name': anchor_name, 'elo': anchor_elo},
        'total_games': len(all_outcomes),
        'seat_counts': list(seat_counts),
        'leaderboard': leaderboard,
    }


def format_leaderboard(report: dict) -> str:
    seats = report['seat_counts']
    seat_hdr = '  '.join(f'{sc}P'.rjust(6) for sc in seats)
    lines = [
        f"=== Two Heart Elo Leaderboard ({report['total_games']} duplicate games, anchor: {report['anchor']['name']}={report['anchor']['elo']:.0f}) ===",
        f"{'Agent':<22} {'Elo':>7} {'±95%':>6} {'Games':>6} {'Ratio':>6} {'Win%':>6} {'Throw':>11} | {seat_hdr}",
        '-' * (74 + 8 * len(seats)),
    ]
    for row in report['leaderboard']:
        seat_cols = '  '.join(f"{row['elo_by_seats'][str(sc)]:6.0f}" for sc in seats)
        t_str = f"{row['throws_per_game']:.2f}({row['throw_success']*100:3.0f}%)"
        lines.append(
            f"{row['name']:<22} {row['elo']:7.1f} {row['ci95']:6.1f} {row['games']:6d} "
            f"{row['score_ratio']:6.3f} {row['win_rate']*100:5.1f}% {t_str:>11} | {seat_cols}"
        )
    return '\n'.join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description='Run multi-player Bradley-Terry Elo tournament for Two Heart agents.')
    p.add_argument(
        '--agents',
        nargs='+',
        default=['heuristic', 'random', f'current={DEFAULT_WEIGHTS_PATH}'],
        help="Agent specs: 'heuristic', 'random', 'name=path.thw' with optional ':pimc' or ':policy'.",
    )
    p.add_argument('--seats', type=str, default='3,4,5,6,7')
    p.add_argument('--scale', type=float, default=1.0, help='Deal count multiplier.')
    p.add_argument('--seed', type=int, default=7777)
    p.add_argument('--workers', type=int, default=min(10, os.cpu_count() or 4))
    p.add_argument('--audit-deals', type=int, default=0, help='Run a mistake audit with this many deals per table size.')
    p.add_argument('--anchor-name', type=str, default=ANCHOR_NAME)
    p.add_argument('--anchor-elo', type=float, default=ANCHOR_ELO)
    p.add_argument('--out', type=str, default='checkpoints/elo_leaderboard.json')
    args = p.parse_args()

    seat_counts = tuple(int(s) for s in args.seats.split(','))
    base_deals = {3: 45, 4: 36, 5: 30, 6: 26, 7: 22}
    deals = {sc: max(2, int(round(base_deals[sc] * args.scale))) for sc in seat_counts}
    agents = [load_agent_spec(spec) for spec in args.agents]
    if len({agent.name for agent in agents}) != len(agents):
        p.error('Agent names must be unique.')
    if args.audit_deals < 0:
        p.error('--audit-deals cannot be negative.')

    t0 = time.monotonic()
    if args.audit_deals:
        report = run_mistake_audit(
            agents, seat_counts=seat_counts, deals_per_size=args.audit_deals, seed=args.seed, workers=args.workers,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
        return
    report = run_elo_tournament(
        agents, seat_counts=seat_counts, deals_per_seat=deals,
        seed=args.seed, workers=args.workers,
        anchor_name=args.anchor_name, anchor_elo=args.anchor_elo,
    )
    dt = time.monotonic() - t0
    print(format_leaderboard(report))
    print(f'\nFinished in {dt:.1f}s.')

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'Saved leaderboard JSON -> {out_path}')


if __name__ == '__main__':
    main()
