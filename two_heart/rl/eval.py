from __future__ import annotations

import random as py_random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..logic.features import DECK_BY_SEATS
from ..logic.game import sorted_hand
from .worker import eval_worker_task


@dataclass
class EvalStats:
    seat_count: int
    games: int
    rl_avg_score: float
    base_avg_score: float
    score_ratio: float  # rl_avg_score / (52 / seat_count); < 1.0 means better than equal
    rl_win_rate: float
    rl_shoot_rate: float
    base_shoot_rate: float
    rl_throws_per_game: float
    rl_throw_success: float


def make_fixed_deals(seat_count: int, num_deals: int, seed: int = 2026) -> list[tuple[list[list[int]], int]]:
    rng = py_random.Random(seed + seat_count * 10007)
    deck = DECK_BY_SEATS[seat_count]
    deals = []
    for idx in range(num_deals):
        cards = list(deck)
        rng.shuffle(cards)
        hands = [sorted_hand(cards[seat::seat_count]) for seat in range(seat_count)]
        pass_offset = (idx % (seat_count - 1)) + 1
        deals.append((hands, pass_offset))
    return deals


def evaluate_seat_count_parallel(
    actor_w: dict[str, np.ndarray],
    *,
    seat_count: int,
    num_deals: int = 24,
    seed: int = 2026,
    rl_seats_count: int = 1,
    rl_pass: bool = True,
    executor: ProcessPoolExecutor | None = None,
    num_workers: int = 8,
) -> EvalStats:
    """Duplicate-deal parallel evaluation across all `seat_count` rotations."""
    deals = make_fixed_deals(seat_count, num_deals, seed=seed)
    tasks = []
    for hands, pass_offset in deals:
        for rot in range(seat_count):
            rl_seats = tuple((rot + k) % seat_count for k in range(rl_seats_count))
            tasks.append((seat_count, hands, pass_offset, rl_seats))

    if executor is not None and len(tasks) >= num_workers:
        chunks = [tasks[i::num_workers] for i in range(num_workers)]
        results = list(executor.map(eval_worker_task, [(actor_w, ch, rl_pass) for ch in chunks if ch]))
    else:
        results = [eval_worker_task((actor_w, tasks, rl_pass))]

    tot_games = sum(r['games'] for r in results)
    rl_sc = sum(r['rl_score_sum'] for r in results)
    base_sc = sum(r['base_score_sum'] for r in results)
    rl_n = max(1, sum(r['rl_entries'] for r in results))
    base_n = max(1, sum(r['base_entries'] for r in results))
    rl_wins = sum(r['rl_wins'] for r in results)
    rl_shoots = sum(r['rl_shoots'] for r in results)
    base_shoots = sum(r['base_shoots'] for r in results)
    throws_att = sum(r['rl_throws_att'] for r in results)
    throws_ok = sum(r['rl_throws_ok'] for r in results)

    rl_avg = rl_sc / rl_n
    base_avg = base_sc / base_n
    equal_avg = 52.0 / seat_count
    return EvalStats(
        seat_count=seat_count,
        games=tot_games,
        rl_avg_score=rl_avg,
        base_avg_score=base_avg,
        score_ratio=rl_avg / equal_avg,
        rl_win_rate=rl_wins / max(1, tot_games),
        rl_shoot_rate=rl_shoots / rl_n,
        base_shoot_rate=base_shoots / base_n,
        rl_throws_per_game=throws_att / rl_n,
        rl_throw_success=throws_ok / max(1, throws_att),
    )


def evaluate_all_seats(
    actor_w: dict[str, np.ndarray],
    *,
    seat_counts: tuple[int, ...] = (3, 4, 5, 6, 7),
    deals_per_seat: dict[int, int] | None = None,
    seed: int = 2026,
    rl_seats_count: int = 1,
    rl_pass: bool = True,
    executor: ProcessPoolExecutor | None = None,
    num_workers: int = 8,
) -> dict[int, EvalStats]:
    # Choose deal counts so each table size gets ~100-120 duplicate games
    default_deals = {3: 40, 4: 30, 5: 24, 6: 20, 7: 18}
    counts = deals_per_seat or default_deals
    out: dict[int, EvalStats] = {}
    for sc in seat_counts:
        out[sc] = evaluate_seat_count_parallel(
            actor_w,
            seat_count=sc,
            num_deals=counts.get(sc, 20),
            seed=seed,
            rl_seats_count=rl_seats_count,
            rl_pass=rl_pass,
            executor=executor,
            num_workers=num_workers,
        )
    return out
