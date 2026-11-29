from __future__ import annotations

import json
import math
import random as py_random
import struct
import time
import zlib
from pathlib import Path
from typing import Iterator, Sequence

from .candidates import CARD_JOKER_ARR, CARD_RANK_ARR, CARD_SCORE_ARR, CARD_TO_TYPE, play_candidates
from .features import encode_action_features, encode_pass_obs, encode_play_obs
from .game import (
    CLUB_TWO, DECK, SUITS, card_rank, card_suit, components, follow_hint,
    smaller_component, sorted_hand, strength, trick_result,
)

try:
    import numpy as np
except ImportError:
    np = None  # Pure-Python fallback when NumPy is not installed.


SUPPORTED_MAGICS = (b'THW2', b'THW3')
WEIGHTS_MAGIC = b'THW3'
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name('weights.thw')
V2_WEIGHTS_PATH = Path(__file__).with_name('weights_v2.thw')


def save_weights_file(path: str | Path, tensors: dict[str, tuple[tuple[int, ...], bytes]], meta: dict) -> None:
    """Save fp16 tensor dictionary + JSON metadata in a compact zlib-compressed binary file."""
    manifest = {
        'meta': meta,
        'tensors': [
            {'name': name, 'shape': list(shape), 'nbytes': len(raw)}
            for name, (shape, raw) in tensors.items()
        ],
    }
    header_bytes = json.dumps(manifest, separators=(',', ':')).encode('utf-8')
    payload = bytearray()
    payload.extend(struct.pack('<I', len(header_bytes)))
    payload.extend(header_bytes)
    for _, (_, raw) in tensors.items():
        payload.extend(raw)
    compressed = zlib.compress(bytes(payload), level=6)
    Path(path).write_bytes(WEIGHTS_MAGIC + compressed)


def _unpack_f16_pure(raw: bytes, shape: tuple[int, ...]):
    count = len(raw) // 2
    vals = struct.unpack(f'<{count}e', raw)
    if len(shape) == 1:
        return list(vals)
    if len(shape) == 2:
        rows, cols = shape
        return [list(vals[r * cols:(r + 1) * cols]) for r in range(rows)]
    raise ValueError(f'Unsupported tensor rank: {shape}')


def load_weights_file(path: str | Path) -> tuple[dict, dict]:
    data = Path(path).read_bytes()
    magic = data[:4]
    if magic not in SUPPORTED_MAGICS:
        raise ValueError(f'Invalid weights file magic: {magic!r}')
    raw = zlib.decompress(data[4:])
    header_len = struct.unpack('<I', raw[:4])[0]
    manifest = json.loads(raw[4:4 + header_len].decode('utf-8'))
    offset = 4 + header_len
    weights = {}
    for entry in manifest['tensors']:
        name = entry['name']
        shape = tuple(entry['shape'])
        nbytes = entry['nbytes']
        chunk = raw[offset:offset + nbytes]
        offset += nbytes
        if np is not None:
            weights[name] = np.frombuffer(chunk, dtype=np.float16).astype(np.float32).reshape(shape)
        else:
            weights[name] = _unpack_f16_pure(chunk, shape)
    meta = dict(manifest.get('meta', {}))
    meta['_format'] = magic.decode('ascii')
    return weights, meta


def _layer_norm_np(x, w, b, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _layer_norm_py(x: list[float], w: list[float], b: list[float], eps: float = 1e-5) -> list[float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mean) * inv * wi + bi for v, wi, bi in zip(x, w, b)]


def _linear_py(x: list[float], w: list[list[float]], b: list[float]) -> list[float]:
    return [sum(xi * wi for xi, wi in zip(x, row)) + bi for row, bi in zip(w, b)]


def _relu_py(x: list[float]) -> list[float]:
    return [v if v > 0.0 else 0.0 for v in x]


def pass_logits_np(w: dict, obs_batch):
    x = obs_batch @ w['pass.fc1.weight'].T + w['pass.fc1.bias']
    x = np.maximum(_layer_norm_np(x, w['pass.ln1.weight'], w['pass.ln1.bias']), 0.0)
    x = x @ w['pass.fc2.weight'].T + w['pass.fc2.bias']
    x = np.maximum(_layer_norm_np(x, w['pass.ln2.weight'], w['pass.ln2.bias']), 0.0)
    return x @ w['pass.head.weight'].T + w['pass.head.bias']


def _encode_play_state_np(w: dict, obs):
    s = obs @ w['play.s_fc1.weight'].T + w['play.s_fc1.bias']
    s = np.maximum(_layer_norm_np(s, w['play.s_ln1.weight'], w['play.s_ln1.bias']), 0.0)
    s = s @ w['play.s_fc2.weight'].T + w['play.s_fc2.bias']
    return np.maximum(_layer_norm_np(s, w['play.s_ln2.weight'], w['play.s_ln2.bias']), 0.0)


def play_scores_np(w: dict, obs, act_feats):
    """Single-decision NumPy forward for PlayActor (supports both THW2 84-dim and THW3 90-dim)."""
    s = _encode_play_state_np(w, obs)
    in_dim = w['play.a_fc1.weight'].shape[1]
    if act_feats.shape[-1] > in_dim:
        act_feats = act_feats[..., :in_dim]
    a = act_feats @ w['play.a_fc1.weight'].T + w['play.a_fc1.bias']
    a = np.maximum(_layer_norm_np(a, w['play.a_ln1.weight'], w['play.a_ln1.bias']), 0.0)

    s_broad = np.broadcast_to(s, (a.shape[0], s.shape[0]))
    sa = np.concatenate([s_broad, a], axis=-1)
    h = sa @ w['play.q_fc1.weight'].T + w['play.q_fc1.bias']
    if 'play.q_ln1.weight' in w:
        h = _layer_norm_np(h, w['play.q_ln1.weight'], w['play.q_ln1.bias'])
    h = np.maximum(h, 0.0)
    if 'play.q_fc2.weight' in w:
        h = np.maximum(h @ w['play.q_fc2.weight'].T + w['play.q_fc2.bias'], 0.0)
    return (h @ w['play.q_head.weight'].T + w['play.q_head.bias']).reshape(-1)


def play_obs_values_np(w: dict, obs):
    """Evaluate the partial-observation value head for a batch of play states."""
    s = _encode_play_state_np(w, obs)
    h = np.maximum(s @ w['play.v_fc1.weight'].T + w['play.v_fc1.bias'], 0.0)
    return (h @ w['play.v_head.weight'].T + w['play.v_head.bias']).reshape(-1)


def _round_target_reward(added: Sequence[int], seat: int) -> float:
    n = len(added)
    me = added[seat]
    mean_others = (sum(added) - me) / float(n - 1)
    return (-me + 0.5 * (mean_others - me)) / 52.0


def _fast_opp_follow(
    hand: list[int], plays: list[dict], lead: list[int], suit: str, *, first: bool = False,
) -> list[int]:
    """Fast realistic opponent follow heuristic for 1-trick PIMC rollouts."""
    count = len(lead)
    suited = [c for c in hand if card_suit(c) == suit]
    cur_hi = max(strength(p['cards'], suit, lead) for p in plays)

    if count == 1:
        if suited:
            losing = [c for c in suited if (1, (0,), -1, CARD_RANK_ARR[c]) < cur_hi]
            if losing:
                return [max(losing, key=lambda c: (CARD_SCORE_ARR[c], CARD_RANK_ARR[c]))]
            return [min(suited, key=lambda c: (CARD_SCORE_ARR[c], CARD_RANK_ARR[c]))]
        # Void: shed highest point / rank non-joker card (no points on trick 1 unless forced)
        pool = hand
        if first:
            non_scoring = [c for c in hand if CARD_SCORE_ARR[c] == 0]
            if non_scoring:
                pool = non_scoring
        non_heart = suit != 'h'
        return [min(pool, key=lambda c: (1 if (non_heart and CARD_JOKER_ARR[c]) else 0, -CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))]

    if len(suited) >= count:
        best = None
        for prio in (
            lambda c: CARD_RANK_ARR[c],
            lambda c: (-CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]),
            lambda c: (CARD_SCORE_ARR[c], CARD_RANK_ARR[c]),
        ):
            cand = follow_hint(sorted(suited, key=prio), lead)
            st = strength(cand, suit, lead)
            pts = sum(CARD_SCORE_ARR[c] for c in cand)
            key = (0 if st < cur_hi else 1, -pts if st < cur_hi else pts, st)
            if best is None or key < best[0]:
                best = (key, cand)
        return best[1]

    # Short in suit: play all suited + discard best off-suit
    need = count - len(suited)
    off = [c for c in hand if card_suit(c) != suit]
    non_heart = suit != 'h'
    winning_with_suited = bool(suited) and strength(suited, suit, lead) >= cur_hi
    if winning_with_suited:
        # Don't self-feed points!
        picked = sorted(off, key=lambda c: (1 if (non_heart and CARD_JOKER_ARR[c]) else 0, CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))[:need]
    else:
        picked = sorted(off, key=lambda c: (1 if (non_heart and CARD_JOKER_ARR[c]) else 0, -CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))[:need]
    return suited + picked


def _sample_opponent_hands(
    *,
    seat: int,
    seat_count: int,
    hand_len: int,
    plays: Sequence[dict],
    unseen_by_suit: dict[str, list[int]],
    void_by_seat: Sequence[set[str]],
    passed_cards: Sequence[int] | None,
    pass_offset: int,
    num_samples: int,
) -> list[dict[int, list[int]]]:
    """Sample complete opponent hands consistent with the public cards and pass."""
    played_seats = {p['seat'] for p in plays}
    lead_len = len(plays[0]['cards']) if plays else 0
    opps = [s for s in range(seat_count) if s != seat]
    need_sizes = {
        s: max(0, hand_len - lead_len) if s in played_seats else hand_len
        for s in opps
    }
    recipient = (seat + pass_offset) % seat_count
    unseen_set = {card for suit in SUITS for card in unseen_by_suit[suit]}
    fixed_set = unseen_set.intersection(passed_cards or ()) if recipient in need_sizes else set()
    if len(unseen_set) != sum(need_sizes.values()):
        return []
    if fixed_set:
        if len(fixed_set) > need_sizes[recipient] or any(
            card_suit(card) in void_by_seat[recipient] for card in fixed_set
        ):
            return []
        need_sizes[recipient] -= len(fixed_set)

    eligible = {
        suit: [other for other in opps if need_sizes[other] and suit not in void_by_seat[other]]
        for suit in SUITS
    }
    suit_order = sorted(SUITS, key=lambda suit: len(eligible[suit]))
    cards_by_suit = {
        suit: [card for card in unseen_by_suit[suit] if card not in fixed_set]
        for suit in SUITS
    }
    rng = py_random.Random(hash((tuple(sorted(unseen_set)), seat, len(plays))))
    worlds: list[dict[int, list[int]]] = []

    for _ in range(num_samples):
        hands = {other: [] for other in opps}
        remaining = dict(need_sizes)

        def place(card: int, options: list[int], visited: set[int]) -> bool:
            open_seats = [other for other in options if remaining[other] and other not in visited]
            if open_seats:
                pick = rng.randrange(sum(remaining[other] for other in open_seats))
                for other in open_seats:
                    pick -= remaining[other]
                    if pick < 0:
                        hands[other].append(card)
                        remaining[other] -= 1
                        return True

            # Move a previously assigned card along an alternating path to free a seat.
            for other in options:
                if other in visited:
                    continue
                visited.add(other)
                for index, held in enumerate(hands[other]):
                    if place(held, eligible[card_suit(held)], visited):
                        hands[other][index] = card
                        return True
            return False

        for suit in suit_order:
            rng.shuffle(cards_by_suit[suit])
            for card in cards_by_suit[suit]:
                if not place(card, eligible[suit], set()):
                    return []
        if fixed_set:
            hands[recipient].extend(sorted(fixed_set))
        worlds.append(hands)
    return worlds


def select_play_with_pimc(
    *,
    w: dict,
    obs: Sequence[float],
    act_feats: list[list[float]],
    cands: list[list[int]],
    hand: list[int],
    plays: list[dict],
    played_by_seat: list[list[int]],
    void_by_seat: list[set[str]],
    scores: list[int],
    hearts_broken: bool,
    seat: int,
    seat_count: int,
    pass_offset: int,
    passed_cards: Sequence[int] | None,
    received_cards: Sequence[int] | None,
    unseen_by_suit: dict[str, list[int]],
    use_np: bool = True,
    num_samples: int = 6,
    top_k: int = 6,
    prior_weight: float = 0.03,
    return_logits: bool = False,
    throw_penalty: int = 0,
    first: bool = False,
) -> list[int] | tuple[list[int], Sequence[float] | None]:
    """Combine RL policy prior with exact last-trick / 1-trick PIMC lookahead using V_obs."""
    if use_np and np is not None:
        logits = play_scores_np(w, np.asarray(obs, dtype=np.float32), np.asarray(act_feats, dtype=np.float32))
        max_l = float(np.max(logits))
        shifted = logits - max_l
        log_probs = shifted - math.log(float(np.sum(np.exp(shifted))))
    else:
        return (cands[0], None) if return_logits else cands[0]

    # Build shortlist: top policy candidates + guaranteed safe tactical anchors
    ranked_idxs = sorted(range(len(cands)), key=lambda i: float(logits[i]), reverse=True)
    if 'play.v_head.weight' not in w or num_samples <= 0 or top_k <= 1:
        best_cand = cands[ranked_idxs[0]]
        return (best_cand, logits) if return_logits else best_cand
    shortlist = ranked_idxs[:1]

    if plays:
        lead = plays[0]['cards']
        suit = card_suit(lead[0])
        cur_hi = max(strength(p['cards'], suit, lead) for p in plays)
        strengths = [strength(cand, suit, lead) for cand in cands]
        ducks = [i for i, st in enumerate(strengths) if st < cur_hi]
        if ducks:
            # Always include best-policy duck + max-point-dump duck
            best_pol_duck = max(ducks, key=lambda i: float(logits[i]))
            max_pts_duck = max(ducks, key=lambda i: (sum(CARD_SCORE_ARR[c] for c in cands[i]), float(logits[i])))
            for d in (best_pol_duck, max_pts_duck):
                if d not in shortlist:
                    shortlist.append(d)
        # Always include minimum-self-points non-joker candidate so we never prune out 0-pt saves
        non_heart = suit != 'h'
        min_pts_idx = min(
            range(len(cands)),
            key=lambda i: (
                1 if (non_heart and strengths[i][0] == 2) else 0,
                sum(CARD_SCORE_ARR[c] for c in cands[i]),
                -float(logits[i]),
            ),
        )
        if min_pts_idx not in shortlist:
            shortlist.append(min_pts_idx)

    shortlist = list(dict.fromkeys(shortlist + ranked_idxs))[:top_k]
    is_last = (len(plays) == seat_count - 1)
    is_lead = (len(plays) == 0)
    other_coef = 0.5 / float(seat_count - 1)
    gamma = 0.995

    # Precompute cumulative reward so terminal Shoot-the-Moon delta is exact
    cur_total_scored = sum(scores)
    cur_cum_r = (-1.5 * scores[seat] + other_coef * (cur_total_scored - scores[seat])) / 52.0

    def eval_finished_trick(
        trick_plays: list[dict],
        my_actual_cards: list[int],
        world: dict[int, list[int]],
    ) -> tuple[float, list[float] | None]:
        winner, pts = trick_result(trick_plays)
        next_scores = list(scores)
        next_scores[winner] += pts
        r_trick = ((-1.5 * pts if winner == seat else other_coef * pts) / 52.0) if pts > 0 else 0.0

        my_set = set(my_actual_cards)
        next_hand = [c for c in hand if c not in my_set]
        if not next_hand or sum(next_scores) >= 52:
            shooter = next((s for s in range(seat_count) if next_scores[s] >= 50), None)
            if shooter is None:
                added = next_scores
            else:
                added = [0 if s == shooter else 52 for s in range(seat_count)]
            target = _round_target_reward(added, seat)
            return target - cur_cum_r, None

        next_played = [list(p) for p in played_by_seat]
        next_voids = [set(v) for v in void_by_seat]
        l_suit = card_suit(trick_plays[0]['cards'][0])
        next_hb = hearts_broken
        for p in trick_plays:
            p_s = p['seat']
            p_c = p['cards']
            next_played[p_s].extend(p_c)
            if any(card_suit(c) != l_suit for c in p_c):
                next_voids[p_s].add(l_suit)
            if not next_hb and any(DECK[c].suit == 'h' and not DECK[c].is_joker for c in p_c):
                next_hb = True

        # V_obs was trained at this player's decision points. If another seat takes
        # the trick, simulate up to our next turn before evaluating the position.
        next_plays: list[dict] = []
        recent = {p['seat']: set(p['cards']) for p in trick_plays[len(plays) + 1:]}
        other = winner
        while other != seat:
            removed = recent.get(other, ())
            other_hand = [c for c in world[other] if c not in removed]
            if not next_plays:
                legal = other_hand if next_hb else [c for c in other_hand if card_suit(c) != 'h']
                reply = [min(legal or other_hand, key=card_rank)]
            else:
                lead = next_plays[0]['cards']
                lead_suit = card_suit(lead[0])
                reply = _fast_opp_follow(other_hand, next_plays, lead, lead_suit)
                if card_suit(reply[0]) != lead_suit:
                    next_voids[other].add(lead_suit)
            next_plays.append({'seat': other, 'cards': reply})
            if not next_hb and any(DECK[c].suit == 'h' and not DECK[c].is_joker for c in reply):
                next_hb = True
            other = (other + 1) % seat_count

        next_obs, _, _ = encode_play_obs(
            seat=seat,
            hand=next_hand,
            plays=next_plays,
            played_by_seat=next_played,
            void_by_seat=next_voids,
            round_scores=next_scores,
            hearts_broken=next_hb,
            pass_offset=pass_offset,
            passed_cards=passed_cards,
            received_cards=received_cards,
            seat_count=seat_count,
        )
        return r_trick, next_obs

    # Non-last: sample M consistent worlds for opponents behind `seat`
    worlds = _sample_opponent_hands(
        seat=seat,
        seat_count=seat_count,
        hand_len=len(hand),
        plays=plays,
        unseen_by_suit=unseen_by_suit,
        void_by_seat=void_by_seat,
        passed_cards=passed_cards,
        pass_offset=pass_offset,
        num_samples=num_samples,
    )
    if not worlds:
        best_cand = cands[ranked_idxs[0]]
        return (best_cand, logits) if return_logits else best_cand
    behind_seats = [
        (seat + step) % seat_count
        for step in range(1, seat_count - len(plays))
    ]

    estimates: list[float] = []
    next_observations: list[list[float]] = []
    value_weights: list[tuple[int, float]] = []
    for slot, idx in enumerate(shortlist):
        cand = cands[idx]
        cand_parts = components(cand) if (is_lead and len(cand) > 1) else ()
        estimates.append(prior_weight * float(log_probs[idx]))
        if is_last:
            trick_plays = list(plays) + [{'seat': seat, 'cards': cand}]
            winner, pts = trick_result(trick_plays)
            if winner == seat or len(cand) == len(hand) or cur_total_scored + pts >= 52:
                reward, next_obs = eval_finished_trick(trick_plays, cand, worlds[0])
                estimates[slot] += reward
                if next_obs is not None:
                    next_observations.append(next_obs)
                    value_weights.append((slot, gamma))
                continue

        for world in worlds:
            actual_cand = cand
            challenged = False
            if is_lead and len(cand_parts) > 1:
                c_suit = card_suit(cand[0])
                for other in behind_seats:
                    opp_h = world[other]
                    for part in cand_parts:
                        if smaller_component(opp_h, c_suit, part):
                            challenged = True
                            break
                    if challenged:
                        break
                if challenged:
                    actual_cand = [max(cand, key=card_rank)]

            trick_plays = list(plays) + [{'seat': seat, 'cards': actual_cand}]
            lead_cards = trick_plays[0]['cards']
            l_suit = card_suit(lead_cards[0])
            for other in behind_seats:
                reply = _fast_opp_follow(world[other], trick_plays, lead_cards, l_suit, first=first)
                trick_plays.append({'seat': other, 'cards': reply})
            reward, next_obs = eval_finished_trick(trick_plays, actual_cand, world)
            if challenged and throw_penalty > 0:
                reward -= (1.5 * throw_penalty) / 52.0
            estimates[slot] += reward / len(worlds)
            if next_obs is not None:
                next_observations.append(next_obs)
                value_weights.append((slot, gamma / len(worlds)))

    if next_observations:
        values = play_obs_values_np(w, np.asarray(next_observations, dtype=np.float32))
        for (slot, weight), value in zip(value_weights, values):
            estimates[slot] += weight * float(value)
    best_cand = cands[shortlist[max(range(len(shortlist)), key=estimates.__getitem__)]]
    return (best_cand, logits) if return_logits else best_cand


def _estimate_follow_win_prob(
    chosen: list[int],
    plays: list[dict],
    seat: int,
    seat_count: int,
    worlds: list[dict[int, list[int]]],
    unseen_by_suit: dict[str, list[int]] | None = None,
) -> float:
    """Estimate probability that `chosen` ends up winning the current trick."""
    behind_seats = [(seat + step) % seat_count for step in range(1, seat_count - len(plays))]
    if not behind_seats:
        return 1.0
    lead = plays[0]['cards']
    suit = card_suit(lead[0])
    if worlds:
        wins = 0
        for world in worlds:
            trick = list(plays) + [{'seat': seat, 'cards': chosen}]
            for other in behind_seats:
                reply = _fast_opp_follow(world[other], trick, lead, suit)
                trick.append({'seat': other, 'cards': reply})
            winner, _ = trick_result(trick)
            if winner == seat:
                wins += 1
        return wins / float(len(worlds))
    st = strength(chosen, suit, lead)
    if st[0] == 2:
        return 0.95
    unseen_s = unseen_by_suit.get(suit, []) if unseen_by_suit is not None else []
    if not unseen_s:
        return 1.0
    if st[2] == -1:
        higher_cnt = sum(1 for c in unseen_s if CARD_RANK_ARR[c] >= st[3])
        frac_hi = higher_cnt / float(len(unseen_s))
        base = (1.0 - frac_hi) ** len(behind_seats)
        if len(lead) > 1 and st[1] == (0,) and any(x != 0 for x in strength(lead, suit, lead)[1]):
            return 0.5 + 0.5 * base
        return base
    return 0.15


def _avoid_self_feed_discard(
    chosen: list[int],
    cands: list[list[int]],
    plays: list[dict],
    scores: Sequence[int],
    seat: int,
    *,
    hand: Sequence[int] | None = None,
    logits: Sequence[float] | None = None,
    win_prob: float = 1.0,
) -> list[int]:
    """Keep the winning cards and replace optional off-suit scoring discards when win risk is high."""
    lead = plays[0]['cards']
    suit = card_suit(lead[0])
    off_points = sum(CARD_SCORE_ARR[c] for c in chosen if card_suit(c) != suit)
    if off_points <= 0:
        return chosen
    if strength(chosen, suit, lead) < max(strength(p['cards'], suit, lead) for p in plays):
        return chosen
    if win_prob < 0.45 and not (off_points >= 13 and win_prob >= 0.15):
        return chosen

    def winning_cards(cards: list[int]) -> set[int]:
        return {c for c in cards if card_suit(c) == suit or CARD_JOKER_ARR[c]}

    def points(cards: list[int]) -> int:
        return sum(CARD_SCORE_ARR[c] for c in cards)

    table_points = sum(points(p['cards']) for p in plays)
    chosen_points = points(chosen)
    already_scored = sum(scores)
    if already_scored - scores[seat] <= 2 and (scores[seat] > 0 or table_points + chosen_points >= 50):
        return chosen

    strongest_opponent_score = max(score for i, score in enumerate(scores) if i != seat)
    points_outside_opponent = already_scored - strongest_opponent_score + table_points
    core = winning_cards(chosen)

    best: list[int] | None = None
    best_key: tuple[int, float] | None = None
    for i, cand in enumerate(cands):
        cand_points = points(cand)
        if cand_points >= chosen_points or winning_cards(cand) != core:
            continue
        if points_outside_opponent + cand_points <= 2 < points_outside_opponent + chosen_points:
            continue
        tie = -float(logits[i]) if logits is not None else 0.0
        key = (cand_points, tie)
        if best_key is None or key < best_key:
            best, best_key = cand, key
    if best is not None:
        return best

    if hand is not None:
        chosen_set = set(chosen)
        off_chosen = [c for c in chosen if c not in core]
        unused_off = [
            c for c in hand
            if c not in chosen_set and card_suit(c) != suit and not CARD_JOKER_ARR[c]
        ]
        if off_chosen and unused_off:
            pool = sorted(
                off_chosen + unused_off,
                key=lambda c: (CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]),
            )
            alt = sorted_hand(list(core) + pool[:len(off_chosen)])
            alt_points = points(alt)
            if alt_points < chosen_points and not (
                points_outside_opponent + alt_points <= 2 < points_outside_opponent + chosen_points
            ):
                return alt
    return chosen


def _avoid_last_seat_self_feed(
    chosen: list[int], cands: list[list[int]], plays: list[dict], scores: Sequence[int], seat: int,
) -> list[int]:
    """Backward-compatible wrapper for last-seat self-feed prevention."""
    return _avoid_self_feed_discard(chosen, cands, plays, scores, seat, win_prob=1.0)


def _avoid_avoidable_big_take(
    chosen: list[int],
    cands: list[list[int]],
    plays: list[dict],
    scores: Sequence[int],
    seat: int,
    seat_count: int,
    *,
    logits: Sequence[float] | None = None,
) -> list[int]:
    """Avoid trumping multi-point tricks with a Joker or eating big points as last seat when a duck exists."""
    lead = plays[0]['cards']
    suit = card_suit(lead[0])
    cur_hi = max(strength(p['cards'], suit, lead) for p in plays)
    chosen_st = strength(chosen, suit, lead)
    if chosen_st < cur_hi:
        return chosen

    is_last = (len(plays) == seat_count - 1)
    is_joker_trump = (suit != 'h' and chosen_st[0] == 2)
    table_points = sum(CARD_SCORE_ARR[c] for p in plays for c in p['cards'])
    chosen_points = sum(CARD_SCORE_ARR[c] for c in chosen)
    total_trick_points = table_points + chosen_points

    if not ((is_joker_trump and total_trick_points >= 3) or (is_last and total_trick_points >= 4)):
        return chosen

    already_scored = sum(scores)
    if already_scored - scores[seat] <= 2 and (scores[seat] > 0 or total_trick_points >= 50):
        return chosen
    strongest_opponent_score = max(score for i, score in enumerate(scores) if i != seat)
    if strongest_opponent_score >= 13 and already_scored - strongest_opponent_score <= 2:
        return chosen

    ducks = [i for i, cand in enumerate(cands) if strength(cand, suit, lead) < cur_hi]
    if not ducks:
        return chosen
    if logits is not None:
        best_i = max(ducks, key=lambda i: float(logits[i]))
    else:
        best_i = max(
            ducks,
            key=lambda i: (
                sum(CARD_SCORE_ARR[c] for c in cands[i]),
                -sum(CARD_RANK_ARR[c] for c in cands[i]),
            ),
        )
    return cands[best_i]


def _prefer_lower_exposure_lead(
    chosen: list[int], alternatives: Sequence[list[int]], worlds: list[dict[int, list[int]]],
    seat: int, seat_count: int, *, protect_queen_pair: bool = False, protect_single_queen: bool = False,
) -> list[int]:
    """Compare a risky lead with single leads using the same sampled hands."""
    def costs(cards: list[int]) -> Iterator[int]:
        suit = card_suit(cards[0])
        for world in worlds:
            trick = [{'seat': seat, 'cards': cards}]
            for relative in range(1, seat_count):
                other = (seat + relative) % seat_count
                reply = _fast_opp_follow(world[other], trick, cards, suit)
                trick.append({'seat': other, 'cards': reply})
            winner, points = trick_result(trick)
            yield points if winner == seat else 0

    if not worlds:
        return chosen
    before = list(costs(chosen))
    if protect_queen_pair:
        # Even a rare capture costs at least 26. Require a zero-cost alternative in every sample.
        if max(before) >= 26:
            return next((cand for cand in alternatives if not any(costs(cand))), chosen)
        return chosen
    if protect_single_queen:
        if sum(before) >= 13 * max(1, len(worlds) // 2):
            zero_alt = next((cand for cand in alternatives if not any(costs(cand))), None)
            if zero_alt is not None:
                return zero_alt
            best_alt = chosen
            best_sum = sum(before)
            for cand in alternatives:
                c_sum = sum(costs(cand))
                if c_sum + 6 * len(worlds) <= best_sum:
                    best_alt, best_sum = cand, c_sum
            return best_alt
        return chosen
    if sum(before) < len(worlds):
        return chosen
    for cand in alternatives:
        saved = [old - new for old, new in zip(before, costs(cand))]
        if min(saved) >= 0 and sum(saved) >= len(worlds):
            return cand
    return chosen


class LightweightRLPolicy:
    """Zero-PyTorch runtime inference policy for 3-7 player Two Heart (supports optional 1-trick PIMC)."""

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
        *,
        use_search: bool = True,
        use_guardrails: bool = True,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.w, self.meta = load_weights_file(self.weights_path)
        self.use_np = np is not None
        self.has_v_head = 'play.v_head.weight' in self.w
        self.use_search = use_search and self.has_v_head and self.use_np
        self.use_guardrails = use_guardrails

    def _pass_logits(self, obs: Sequence[float]) -> Sequence[float]:
        w = self.w
        if self.use_np:
            x = np.asarray(obs, dtype=np.float32)
            return pass_logits_np(w, x)
        x = _linear_py(list(obs), w['pass.fc1.weight'], w['pass.fc1.bias'])
        x = _relu_py(_layer_norm_py(x, w['pass.ln1.weight'], w['pass.ln1.bias']))
        x = _linear_py(x, w['pass.fc2.weight'], w['pass.fc2.bias'])
        x = _relu_py(_layer_norm_py(x, w['pass.ln2.weight'], w['pass.ln2.bias']))
        return _linear_py(x, w['pass.head.weight'], w['pass.head.bias'])

    def select_pass(self, hand: list[int], *, seat_count: int = 3, pass_offset: int = 1) -> list[int]:
        selected: list[int] = []
        remaining = list(hand)
        for _ in range(min(3, len(hand))):
            obs = encode_pass_obs(hand, selected, pass_offset, seat_count=seat_count)
            logits = self._pass_logits(obs)
            type_to_card: dict[int, int] = {}
            for c in remaining:
                t = CARD_TO_TYPE[c]
                if t not in type_to_card:
                    type_to_card[t] = c
            best_t = max(type_to_card, key=lambda t: float(logits[t]))
            chosen = type_to_card[best_t]
            selected.append(chosen)
            remaining.remove(chosen)
        return selected

    def _play_scores(self, obs: Sequence[float], act_feats: list[list[float]]) -> Sequence[float]:
        w = self.w
        if self.use_np:
            return play_scores_np(
                w,
                np.asarray(obs, dtype=np.float32),
                np.asarray(act_feats, dtype=np.float32),
            )
        s = _linear_py(list(obs), w['play.s_fc1.weight'], w['play.s_fc1.bias'])
        s = _relu_py(_layer_norm_py(s, w['play.s_ln1.weight'], w['play.s_ln1.bias']))
        s = _linear_py(s, w['play.s_fc2.weight'], w['play.s_fc2.bias'])
        s = _relu_py(_layer_norm_py(s, w['play.s_ln2.weight'], w['play.s_ln2.bias']))

        in_dim = len(w['play.a_fc1.weight'][0])
        has_q_ln1 = 'play.q_ln1.weight' in w
        has_q_fc2 = 'play.q_fc2.weight' in w
        scores = []
        for af in act_feats:
            af_use = af[:in_dim] if len(af) > in_dim else af
            a = _linear_py(af_use, w['play.a_fc1.weight'], w['play.a_fc1.bias'])
            a = _relu_py(_layer_norm_py(a, w['play.a_ln1.weight'], w['play.a_ln1.bias']))
            h = _linear_py(s + a, w['play.q_fc1.weight'], w['play.q_fc1.bias'])
            if has_q_ln1:
                h = _layer_norm_py(h, w['play.q_ln1.weight'], w['play.q_ln1.bias'])
            h = _relu_py(h)
            if has_q_fc2:
                h = _relu_py(_linear_py(h, w['play.q_fc2.weight'], w['play.q_fc2.bias']))
            logit = _linear_py(h, w['play.q_head.weight'], w['play.q_head.bias'])[0]
            scores.append(logit)
        return scores

    def select_play(
        self,
        *,
        hand: list[int],
        plays: list[dict],
        first: bool,
        hearts_broken: bool,
        seat: int,
        seat_count: int = 3,
        tricks: Sequence[list[dict]],
        round_scores: Sequence[int] | None = None,
        pass_offset: int = 1,
        passed_cards: Sequence[int] | None = None,
        received_cards: Sequence[int] | None = None,
        throw_penalty: int = 0,
    ) -> list[int]:
        if not plays and first:
            return [CLUB_TWO]

        played_by_seat: list[list[int]] = [[] for _ in range(seat_count)]
        void_by_seat: list[set[str]] = [set() for _ in range(seat_count)]
        computed_scores = [0] * seat_count

        for trick in tricks:
            if not trick:
                continue
            l_suit = card_suit(trick[0]['cards'][0])
            for play in trick:
                p_seat = play['seat']
                p_cards = play['cards']
                played_by_seat[p_seat].extend(p_cards)
                if any(card_suit(c) != l_suit for c in p_cards):
                    void_by_seat[p_seat].add(l_suit)

        if plays:
            l_suit = card_suit(plays[0]['cards'][0])
            for play in plays:
                if any(card_suit(c) != l_suit for c in play['cards']):
                    void_by_seat[play['seat']].add(l_suit)

        if round_scores is None:
            for trick in tricks:
                if len(trick) == seat_count:
                    w_seat, pts = trick_result(trick)
                    computed_scores[w_seat] += pts
            scores = computed_scores
        else:
            scores = list(round_scores)

        obs, unseen_by_suit, opp_void_count = encode_play_obs(
            seat=seat,
            hand=hand,
            plays=plays,
            played_by_seat=played_by_seat,
            void_by_seat=void_by_seat,
            round_scores=scores,
            hearts_broken=hearts_broken,
            pass_offset=pass_offset,
            passed_cards=passed_cards,
            received_cards=received_cards,
            seat_count=seat_count,
        )
        cands = play_candidates(
            hand,
            plays,
            first=first,
            hearts_broken=hearts_broken,
            unseen_by_suit=unseen_by_suit,
            void_count_by_suit=opp_void_count,
            seat_count=seat_count,
        )
        if len(cands) == 1:
            return cands[0]

        act_feats = encode_action_features(
            hand, cands, plays, unseen_by_suit, opp_void_count, seat_count=seat_count,
        )
        if self.use_search:
            chosen, logits = select_play_with_pimc(
                w=self.w,
                obs=obs,
                act_feats=act_feats,
                cands=cands,
                hand=hand,
                plays=plays,
                played_by_seat=played_by_seat,
                void_by_seat=void_by_seat,
                scores=scores,
                hearts_broken=hearts_broken,
                seat=seat,
                seat_count=seat_count,
                pass_offset=pass_offset,
                passed_cards=passed_cards,
                received_cards=received_cards,
                unseen_by_suit=unseen_by_suit,
                use_np=self.use_np,
                return_logits=True,
                throw_penalty=throw_penalty,
                first=first,
            )
        else:
            logits = self._play_scores(obs, act_feats)
            chosen = cands[max(range(len(cands)), key=lambda i: float(logits[i]))]

        if not self.use_guardrails:
            return chosen

        if plays:
            lead = plays[0]['cards']
            lead_suit = card_suit(lead[0])
            cur_hi = max(strength(p['cards'], lead_suit, lead) for p in plays)
            chosen_st = strength(chosen, lead_suit, lead)
            if chosen_st >= cur_hi:
                is_last = (len(plays) == seat_count - 1)
                is_joker_trump = (lead_suit != 'h' and chosen_st[0] == 2)
                tot_pts = (
                    sum(CARD_SCORE_ARR[c] for p in plays for c in p['cards'])
                    + sum(CARD_SCORE_ARR[c] for c in chosen)
                )
                if (is_joker_trump and tot_pts >= 3) or (is_last and tot_pts >= 4):
                    if logits is None:
                        logits = self._play_scores(obs, act_feats)
                    chosen = _avoid_avoidable_big_take(
                        chosen, cands, plays, scores, seat, seat_count, logits=logits,
                    )
                if any(CARD_SCORE_ARR[c] and card_suit(c) != lead_suit for c in chosen):
                    if strength(chosen, lead_suit, lead) >= cur_hi:
                        if is_last:
                            win_prob = 1.0
                        else:
                            worlds = _sample_opponent_hands(
                                seat=seat, seat_count=seat_count, hand_len=len(hand), plays=plays,
                                unseen_by_suit=unseen_by_suit, void_by_seat=void_by_seat,
                                passed_cards=passed_cards, pass_offset=pass_offset, num_samples=16,
                            )
                            win_prob = _estimate_follow_win_prob(
                                chosen, plays, seat, seat_count, worlds, unseen_by_suit=unseen_by_suit,
                            )
                        if win_prob >= 0.45 or (
                            win_prob >= 0.15
                            and sum(CARD_SCORE_ARR[c] for c in chosen if card_suit(c) != lead_suit) >= 13
                        ):
                            if logits is None:
                                logits = self._play_scores(obs, act_feats)
                            chosen = _avoid_self_feed_discard(
                                chosen, cands, plays, scores, seat,
                                hand=hand, logits=logits, win_prob=win_prob,
                            )
            return chosen

        if not plays:
            is_throw = len(chosen) > 1 and len(components(chosen)) > 1
            total_scored = sum(scores)
            highest_score = max(scores)
            void_throw = is_throw and not unseen_by_suit[card_suit(chosen[0])]
            queen_pair = self.use_search and len(chosen) == 2 and all(CARD_SCORE_ARR[c] == 13 for c in chosen)
            single_queen = (
                len(chosen) == 1
                and CARD_SCORE_ARR[chosen[0]] == 13
                and not any(CARD_RANK_ARR[c] > 12 for c in unseen_by_suit['s'])
            )
            moon_in_progress = highest_score >= 13 and total_scored - highest_score <= 2
            if (
                (void_throw and total_scored - highest_score > 2)
                or ((queen_pair or single_queen) and not moon_in_progress)
            ):
                worlds = _sample_opponent_hands(
                    seat=seat, seat_count=seat_count, hand_len=len(hand), plays=plays,
                    unseen_by_suit=unseen_by_suit, void_by_seat=void_by_seat,
                    passed_cards=passed_cards, pass_offset=pass_offset,
                    num_samples=96 if queen_pair else (12 if single_queen else 6),
                )
                if logits is None:
                    logits = self._play_scores(obs, act_feats)
                singles = sorted(
                    (i for i, cand in enumerate(cands) if len(cand) == 1 and cand != chosen),
                    key=lambda i: float(logits[i]), reverse=True,
                )
                return _prefer_lower_exposure_lead(
                    chosen, [cands[i] for i in singles], worlds, seat, seat_count,
                    protect_queen_pair=queen_pair, protect_single_queen=single_queen,
                )
        return chosen


_POLICY_CACHE: dict[tuple[Path, bool, bool], tuple[float, float, LightweightRLPolicy]] = {}
_POLICY_STAT_INTERVAL = 2.0


def get_rl_policy(
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
    *,
    use_search: bool = True,
    use_guardrails: bool = True,
) -> LightweightRLPolicy | None:
    """Lazy-load (and hot-reload if updated) unified 3-7 player RL weights if present."""
    path = Path(weights_path)
    key = (path, use_search, use_guardrails)
    now = time.monotonic()
    cached = _POLICY_CACHE.get(key)
    if cached is not None and now - cached[0] < _POLICY_STAT_INTERVAL:
        return cached[2]
    if not path.is_file():
        return None
    mtime = path.stat().st_mtime
    if cached is None or cached[1] != mtime:
        policy = LightweightRLPolicy(path, use_search=use_search, use_guardrails=use_guardrails)
        _POLICY_CACHE[key] = (now, mtime, policy)
        return policy
    _POLICY_CACHE[key] = (now, mtime, cached[2])
    return cached[2]
