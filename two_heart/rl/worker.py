from __future__ import annotations

import os
import random as py_random

# Prevent BLAS thread oversubscription inside multiprocessing workers.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import numpy as np

from ..logic.candidates import CARD_TYPE_COUNT
from ..logic.computer import (
    heuristic_pass_cards as heuristic_pass, heuristic_play_cards as heuristic_play,
)
from ..logic.features import (
    PASS_CRITIC_DIM, PASS_OBS_DIM, PLAY_ACT_DIM, PLAY_CRITIC_DIM, PLAY_OBS_DIM,
)
from ..logic.rl_policy import pass_logits_np, play_scores_np
from .env import TwoHeartEnv


# Per-worker cached weights so we don't re-pickle opponent pool every single call unless changed
_WORKER_POOL: list[dict[str, np.ndarray]] = []
_WORKER_POOL_VERSION: int = -1


def _sample_categorical(logits: np.ndarray, rng: np.random.Generator) -> tuple[int, float]:
    shifted = logits - float(np.max(logits))
    exp = np.exp(shifted)
    probs = exp / float(np.sum(exp))
    idx = int(rng.choice(len(probs), p=probs))
    lp = float(shifted[idx] - np.log(float(np.sum(exp))))
    return idx, lp


def _sample_pass_np(
    w: dict[str, np.ndarray],
    obs: list[float],
    mask: list[bool],
    rng: np.random.Generator,
    *,
    greedy: bool = False,
) -> tuple[int, float]:
    logits = pass_logits_np(w, np.asarray(obs, dtype=np.float32))
    mask_arr = np.asarray(mask, dtype=np.bool_)
    logits = np.where(mask_arr, logits, -1e9)
    if greedy:
        return int(np.argmax(logits)), 0.0
    return _sample_categorical(logits, rng)


def _sample_play_np(
    w: dict[str, np.ndarray],
    obs: list[float],
    act_feats: list[list[float]],
    rng: np.random.Generator,
    *,
    greedy: bool = False,
) -> tuple[int, float]:
    if len(act_feats) == 1:
        return 0, 0.0
    logits = play_scores_np(
        w,
        np.asarray(obs, dtype=np.float32),
        np.asarray(act_feats, dtype=np.float32),
    )
    if greedy:
        return int(np.argmax(logits)), 0.0
    return _sample_categorical(logits, rng)


def rollout_worker_task(args: tuple) -> dict:
    """Run a batch of 3-7 player games in a NumPy-only worker and return packed arrays."""
    global _WORKER_POOL, _WORKER_POOL_VERSION
    (
        actor_w,
        pool_update,
        pool_version,
        seat_counts,
        seed,
        past_prob,
        heuristic_prob,
    ) = args

    if pool_update is not None and pool_version != _WORKER_POOL_VERSION:
        _WORKER_POOL = pool_update
        _WORKER_POOL_VERSION = pool_version

    py_rng = py_random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Flat packed lists for fast conversion to contiguous numpy arrays
    pass_obs_list: list[list[float]] = []
    pass_crit_list: list[list[float]] = []
    pass_mask_list: list[list[bool]] = []
    pass_act_list: list[int] = []
    pass_lp_list: list[float] = []
    pass_rew_list: list[float] = []
    pass_seat_list: list[int] = []

    play_obs_list: list[list[float]] = []
    play_crit_list: list[list[float]] = []
    play_af_list: list[list[list[float]]] = []
    play_act_list: list[int] = []
    play_lp_list: list[float] = []
    play_rew_list: list[float] = []
    play_seat_list: list[int] = []

    # Each trajectory entry is (pass_indices, play_indices)
    traj_index_pairs: list[tuple[list[int], list[int]]] = []

    shoots = 0
    throws_att = 0
    throws_ok = 0
    score_sum_by_seats: dict[int, float] = {}
    entries_by_seats: dict[int, int] = {}

    for seat_count in seat_counts:
        env = TwoHeartEnv(seat_count=seat_count, rng=py_rng)
        env.reset(seat_count=seat_count)

        # Assign roles per seat
        u = py_rng.random()
        roles: list[object] = ['learner'] * seat_count
        if u < heuristic_prob:
            k_h = py_rng.randint(1, seat_count - 1)
            for hs in py_rng.sample(range(seat_count), k=k_h):
                roles[hs] = 'heuristic'
        elif u < heuristic_prob + past_prob and _WORKER_POOL:
            k_p = py_rng.randint(1, seat_count - 1)
            snap_idx = py_rng.randrange(len(_WORKER_POOL))
            for ps in py_rng.sample(range(seat_count), k=k_p):
                roles[ps] = ('past', snap_idx)

        seat_pass_idx: list[list[int]] = [[] for _ in range(seat_count)]
        seat_play_idx: list[list[int]] = [[] for _ in range(seat_count)]

        # ---- Pass Phase ----
        for seat in range(seat_count):
            role = roles[seat]
            if role == 'heuristic':
                for c in heuristic_pass(env.hands[seat]):
                    env.step_pass_card(seat, c)
            else:
                w = actor_w if role == 'learner' else _WORKER_POOL[role[1]]
                for _ in range(3):
                    obs, crit, mask, t2c = env.get_pass_state(seat)
                    chosen_t, lp = _sample_pass_np(w, obs, mask, np_rng)
                    env.step_pass_card(seat, t2c[chosen_t])
                    if role == 'learner':
                        idx = len(pass_obs_list)
                        pass_obs_list.append(obs)
                        pass_crit_list.append(crit)
                        pass_mask_list.append(mask)
                        pass_act_list.append(chosen_t)
                        pass_lp_list.append(lp)
                        pass_rew_list.append(0.0)
                        pass_seat_list.append(seat_count)
                        seat_pass_idx[seat].append(idx)

        env.finish_pass_phase()

        # ---- Play Phase ----
        while env.phase == 'play':
            seat = env.turn
            role = roles[seat]
            if role == 'heuristic':
                recipient = (seat + env.pass_offset) % seat_count
                cards = heuristic_play(
                    env.hands[seat],
                    env.plays,
                    first=(env.trick_number == 1 and not env.plays),
                    hearts_broken=env.hearts_broken,
                    last=(len(env.plays) + 1 == seat_count),
                    seat_count=seat_count,
                    tricks=env.tricks,
                    seat=seat,
                    passed=(recipient, env.pass_selected[seat]),
                )
            else:
                _, obs, crit, cands, act_feats = env.get_play_state()
                w = actor_w if role == 'learner' else _WORKER_POOL[role[1]]
                act_idx, lp = _sample_play_np(w, obs, act_feats, np_rng)
                cards = cands[act_idx]
                if role == 'learner':
                    idx = len(play_obs_list)
                    play_obs_list.append(obs)
                    play_crit_list.append(crit)
                    play_af_list.append(act_feats)
                    play_act_list.append(act_idx)
                    play_lp_list.append(lp)
                    play_rew_list.append(0.0)
                    play_seat_list.append(seat_count)
                    seat_play_idx[seat].append(idx)

            rewards = env.step_play(cards)
            for s in range(seat_count):
                r = rewards[s]
                if r != 0.0 and roles[s] == 'learner':
                    if seat_play_idx[s]:
                        play_rew_list[seat_play_idx[s][-1]] += r
                    elif seat_pass_idx[s]:
                        pass_rew_list[seat_pass_idx[s][-1]] += r

        if env.shooter is not None:
            shoots += 1
        for s in range(seat_count):
            if roles[s] == 'learner' and (seat_pass_idx[s] or seat_play_idx[s]):
                traj_index_pairs.append((seat_pass_idx[s], seat_play_idx[s]))
                score_sum_by_seats[seat_count] = score_sum_by_seats.get(seat_count, 0.0) + env.added[s]
                entries_by_seats[seat_count] = entries_by_seats.get(seat_count, 0) + 1
                throws_att += env.throws_attempted[s]
                throws_ok += env.throws_succeeded[s]

    # Pack play candidate features into a single contiguous fp32 array
    n_play = len(play_obs_list)
    max_k = max((len(af) for af in play_af_list), default=1)
    play_af_arr = np.zeros((n_play, max_k, PLAY_ACT_DIM), dtype=np.float32)
    play_mask_arr = np.zeros((n_play, max_k), dtype=np.bool_)
    for i, af in enumerate(play_af_list):
        k = len(af)
        play_af_arr[i, :k] = af
        play_mask_arr[i, :k] = True

    n_pass = len(pass_obs_list)
    return {
        'pass_obs': np.asarray(pass_obs_list, dtype=np.float32).reshape(n_pass, PASS_OBS_DIM),
        'pass_crit': np.asarray(pass_crit_list, dtype=np.float32).reshape(n_pass, PASS_CRITIC_DIM),
        'pass_mask': np.asarray(pass_mask_list, dtype=np.bool_).reshape(n_pass, CARD_TYPE_COUNT),
        'pass_act': np.asarray(pass_act_list, dtype=np.int64),
        'pass_lp': np.asarray(pass_lp_list, dtype=np.float32),
        'pass_rew': np.asarray(pass_rew_list, dtype=np.float32),
        'pass_seats': np.asarray(pass_seat_list, dtype=np.int32),
        'play_obs': np.asarray(play_obs_list, dtype=np.float32).reshape(n_play, PLAY_OBS_DIM),
        'play_crit': np.asarray(play_crit_list, dtype=np.float32).reshape(n_play, PLAY_CRITIC_DIM),
        'play_af': play_af_arr,
        'play_mask': play_mask_arr,
        'play_act': np.asarray(play_act_list, dtype=np.int64),
        'play_lp': np.asarray(play_lp_list, dtype=np.float32),
        'play_rew': np.asarray(play_rew_list, dtype=np.float32),
        'play_seats': np.asarray(play_seat_list, dtype=np.int32),
        'trajs': traj_index_pairs,
        'games': len(seat_counts),
        'shoots': shoots,
        'throws_att': throws_att,
        'throws_ok': throws_ok,
        'score_sum_by_seats': score_sum_by_seats,
        'entries_by_seats': entries_by_seats,
    }


def eval_worker_task(args: tuple) -> dict:
    """Evaluate greedy NumPy actor weights vs heuristic across a list of (seat_count, hands, pass_offset, rl_seats)."""
    actor_w, tasks, rl_pass = args
    dummy_rng = np.random.default_rng(0)

    rl_score_sum = 0.0
    base_score_sum = 0.0
    rl_entries = 0
    base_entries = 0
    rl_wins = 0.0
    rl_shoots = 0
    base_shoots = 0
    rl_throws_att = 0
    rl_throws_ok = 0

    for seat_count, hands, pass_offset, rl_seats_tuple in tasks:
        rl_seats = set(rl_seats_tuple)
        env = TwoHeartEnv(seat_count=seat_count)
        env.reset(seat_count=seat_count, hands=hands, pass_offset=pass_offset)

        for seat in range(seat_count):
            if seat in rl_seats and rl_pass:
                for _ in range(3):
                    obs, _, mask, t2c = env.get_pass_state(seat)
                    chosen_t, _ = _sample_pass_np(actor_w, obs, mask, dummy_rng, greedy=True)
                    env.step_pass_card(seat, t2c[chosen_t])
            else:
                for c in heuristic_pass(env.hands[seat]):
                    env.step_pass_card(seat, c)
        env.finish_pass_phase()

        while env.phase == 'play':
            seat = env.turn
            if seat in rl_seats:
                _, obs, _, cands, act_feats = env.get_play_state()
                idx, _ = _sample_play_np(actor_w, obs, act_feats, dummy_rng, greedy=True)
                cards = cands[idx]
            else:
                recipient = (seat + env.pass_offset) % seat_count
                cards = heuristic_play(
                    env.hands[seat],
                    env.plays,
                    first=(env.trick_number == 1 and not env.plays),
                    hearts_broken=env.hearts_broken,
                    last=(len(env.plays) + 1 == seat_count),
                    seat_count=seat_count,
                    tricks=env.tricks,
                    seat=seat,
                    passed=(recipient, env.pass_selected[seat]),
                )
            env.step_play(cards)

        min_added = min(env.added)
        winners = [s for s in range(seat_count) if env.added[s] == min_added]
        rl_wins += sum(1.0 for s in winners if s in rl_seats) / len(winners)
        for s in range(seat_count):
            if s in rl_seats:
                rl_score_sum += env.added[s]
                rl_entries += 1
                rl_throws_att += env.throws_attempted[s]
                rl_throws_ok += env.throws_succeeded[s]
                if env.shooter == s:
                    rl_shoots += 1
            else:
                base_score_sum += env.added[s]
                base_entries += 1
                if env.shooter == s:
                    base_shoots += 1

    return {
        'games': len(tasks),
        'rl_score_sum': rl_score_sum,
        'base_score_sum': base_score_sum,
        'rl_entries': rl_entries,
        'base_entries': base_entries,
        'rl_wins': rl_wins,
        'rl_shoots': rl_shoots,
        'base_shoots': base_shoots,
        'rl_throws_att': rl_throws_att,
        'rl_throws_ok': rl_throws_ok,
    }
