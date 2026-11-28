from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

from ..logic.rl_policy import DEFAULT_WEIGHTS_PATH, get_rl_policy
from .eval import evaluate_all_seats


def main() -> None:
    parser = argparse.ArgumentParser(description='Benchmark unified 3-7P lightweight RL weights vs heuristic AI.')
    parser.add_argument('--seats', type=str, default='3,4,5,6,7')
    parser.add_argument('--seed', type=int, default=9999)
    parser.add_argument('--workers', type=int, default=min(10, os.cpu_count() or 4))
    parser.add_argument('--weights', type=str, default=str(DEFAULT_WEIGHTS_PATH))
    parser.add_argument('--scale', type=float, default=1.0, help='Multiplier for deal counts per table size.')
    args = parser.parse_args()

    pol = get_rl_policy(args.weights)
    if pol is None:
        raise SystemExit(f'Weights file not found: {args.weights}')

    seat_counts = tuple(int(s) for s in args.seats.split(','))
    base_deals = {3: 80, 4: 60, 5: 48, 6: 40, 7: 36}  # ~240-252 duplicate games per table size!
    deals = {sc: max(1, int(round(base_deals[sc] * args.scale))) for sc in seat_counts}

    print(f'Weights: {pol.weights_path} ({pol.weights_path.stat().st_size / 1024:.1f} KB)')
    print(f'Meta: {pol.meta}', flush=True)

    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        print('\n--- 1 RL vs (N-1) Base (Held-Out Duplicate Deals) ---', flush=True)
        ev1 = evaluate_all_seats(
            pol.w, seat_counts=seat_counts, deals_per_seat=deals,
            seed=args.seed, rl_seats_count=1, rl_pass=True,
            executor=executor, num_workers=args.workers,
        )
        for sc in seat_counts:
            ev = ev1[sc]
            eq_sc = 52.0 / sc
            eq_wr = 100.0 / sc
            print(
                f'  {sc}P ({ev.games:3d}g): RL={ev.rl_avg_score:5.2f} vs Base={ev.base_avg_score:5.2f} '
                f'(eq={eq_sc:4.1f}, ratio={ev.score_ratio:.3f}) | '
                f'WinRate={ev.rl_win_rate*100:4.1f}% (eq={eq_wr:4.1f}%) | '
                f'Shoots={ev.rl_shoot_rate*100:.1f}%/{ev.base_shoot_rate*100:.1f}% | '
                f'Throws={ev.rl_throws_per_game:.2f}({ev.rl_throw_success*100:3.0f}%)',
                flush=True,
            )

        print('\n--- (N-1) RL vs 1 Base (Held-Out Duplicate Deals) ---', flush=True)
        for sc in seat_counts:
            ev_n = evaluate_all_seats(
                pol.w, seat_counts=(sc,), deals_per_seat={sc: deals[sc]},
                seed=args.seed, rl_seats_count=sc - 1, rl_pass=True,
                executor=executor, num_workers=args.workers,
            )[sc]
            eq_wr = 100.0 / sc
            print(
                f'  {sc}P ({ev_n.games:3d}g): RL={ev_n.rl_avg_score:5.2f} vs Base={ev_n.base_avg_score:5.2f} | '
                f'Base WinRate={(1.0 - ev_n.rl_win_rate)*100:4.1f}% (eq={eq_wr:4.1f}%)',
                flush=True,
            )

    print(f'\nBenchmark completed in {time.monotonic() - t0:.1f}s.', flush=True)


if __name__ == '__main__':
    main()
