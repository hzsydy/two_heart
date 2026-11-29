from __future__ import annotations

from itertools import combinations
from math import comb

from .game import (
    CLUB_TWO, DECK, SUITS, Component, card_rank, card_suit, components, follow_hint,
    follow_pattern, pair_runs, rank_groups, sorted_hand, strength,
)


CARD_TYPE_COUNT = 54
SUIT_TO_INDEX = {suit: idx for idx, suit in enumerate(SUITS)}

# Canonical 54-type mapping:
#   0..12  : spades 2..A (10 = spade Q)
#   13..27 : hearts 2..A (13..25), small joker (26), big joker (27)
#   28..40 : clubs 2..A  (28 = club 2)
#   41..53 : diamonds 2..A
SUIT_OFFSET = {'s': 0, 'h': 13, 'c': 28, 'd': 41}

CARD_TO_TYPE: tuple[int, ...] = tuple(
    SUIT_OFFSET[card.game_suit] + (card.rank - 2) for card in DECK
)
CARD_SUIT_IDX: tuple[int, ...] = tuple(SUIT_TO_INDEX[card.game_suit] for card in DECK)
CARD_RANK_ARR: tuple[int, ...] = tuple(card.rank for card in DECK)
CARD_SCORE_ARR: tuple[int, ...] = tuple(card.score for card in DECK)
CARD_JOKER_ARR: tuple[int, ...] = tuple(card.is_joker for card in DECK)

TYPE_SUIT_IDX: tuple[int, ...] = tuple(
    0 if t < 13 else 1 if t < 28 else 2 if t < 41 else 3
    for t in range(CARD_TYPE_COUNT)
)
TYPE_RANK: tuple[int, ...] = tuple(
    (t + 2) if t < 13 else (t - 13 + 2) if t < 28 else (t - 28 + 2) if t < 41 else (t - 41 + 2)
    for t in range(CARD_TYPE_COUNT)
)
TYPE_SCORE: tuple[int, ...] = tuple(
    13 if t == 10 else (1 if 13 <= t <= 25 else 0)
    for t in range(CARD_TYPE_COUNT)
)
TYPE_IS_JOKER: tuple[int, ...] = tuple(
    1 if t == 26 else (2 if t == 27 else 0)
    for t in range(CARD_TYPE_COUNT)
)


def canonical_key(cards: list[int]) -> tuple[int, ...]:
    return tuple(sorted(CARD_TO_TYPE[c] for c in cards))


def component_challenge_risk(
    part: Component, unseen_suit: list[int], opp_can_have_suit: int,
) -> float:
    """Estimate probability [0, 1] that an opponent can challenge this throw component."""
    if not unseen_suit or opp_can_have_suit <= 0:
        return 0.0
    smaller = [c for c in unseen_suit if CARD_RANK_ARR[c] < part.high]
    if not smaller:
        return 0.0
    if part.kind == 'single':
        # Any opponent holding any smaller single card challenges this component.
        # Since at least one smaller card is in unseen_suit, some opponent definitely holds it.
        return 1.0
    # Pair or tractor: need both copies of consecutive ranks in the SAME opponent's hand.
    groups = rank_groups(smaller)
    size = len(part.cards) // 2
    valid_runs = [run for run in pair_runs(groups) if len(run) >= size]
    if not valid_runs:
        return 0.0
    if opp_can_have_suit == 1:
        return 1.0
    # With k non-void opponents, 2*size specific cards land in the same opponent with ~(1/k)^(2*size - 1).
    total_windows = sum(len(run) - size + 1 for run in valid_runs)
    p_single_window = (1.0 / opp_can_have_suit) ** (2 * size - 1)
    return min(1.0, 1.0 - (1.0 - p_single_window) ** total_windows)


def throw_fail_probability(
    cards: list[int], unseen_suit: list[int], opp_can_have_suit: int,
) -> float:
    parts = components(cards)
    if len(parts) <= 1:
        return 0.0
    survive = 1.0
    for part in parts:
        risk = component_challenge_risk(part, unseen_suit, opp_can_have_suit)
        if risk >= 1.0:
            return 1.0
        survive *= (1.0 - risk)
    return 1.0 - survive


def _dedup_candidates(candidates: list[list[int]], limit: int) -> list[list[int]]:
    seen: set[tuple[int, ...]] = set()
    out: list[list[int]] = []
    for cand in candidates:
        if not cand:
            continue
        key = canonical_key(cand)
        if key not in seen:
            seen.add(key)
            out.append(sorted_hand(cand))
            if len(out) >= limit:
                break
    return out


def lead_candidates(
    hand: list[int],
    *,
    first: bool,
    hearts_broken: bool,
    unseen_by_suit: dict[str, list[int]] | None = None,
    void_count_by_suit: dict[str, int] | None = None,
    seat_count: int = 3,
    max_candidates: int = 44,
) -> list[list[int]]:
    if first:
        return [[CLUB_TWO]]

    by_suit: dict[str, list[int]] = {s: [] for s in SUITS}
    for c in hand:
        by_suit[card_suit(c)].append(c)

    has_non_heart = any(by_suit[s] for s in ('s', 'c', 'd'))
    allowed_suits = ('s', 'c', 'd') if (not hearts_broken and has_non_heart) else SUITS

    singles_and_pairs: list[list[int]] = []
    tractors: list[list[int]] = []
    throws: list[tuple[float, int, list[int]]] = []

    for suit in allowed_suits:
        suited = by_suit[suit]
        if not suited:
            continue
        groups = rank_groups(suited)
        sorted_ranks = sorted(groups)

        # 1. Every distinct single
        for r in sorted_ranks:
            singles_and_pairs.append([groups[r][0]])

        # 2. Every distinct pair
        for r in sorted_ranks:
            if len(groups[r]) == 2:
                singles_and_pairs.append(list(groups[r]))

        # 3. Keep the full tractor and the highest two-pair subrun.
        for run in pair_runs(groups):
            if len(run) < 2:
                continue
            run_cards = [c for r in run for c in groups[r]]
            tractors.append(run_cards)
            if len(run) > 2:
                tractors.append(run_cards[-4:])

        # 4. Throws (甩牌) - strictly filter out guaranteed-fail throws (risk >= 1.0)!
        parts = components(suited)
        if len(parts) >= 2:
            unseen_suit = unseen_by_suit[suit] if unseen_by_suit is not None else []
            void_cnt = void_count_by_suit.get(suit, 0) if void_count_by_suit is not None else 0
            opp_can = max(0, (seat_count - 1) - void_cnt)

            viable_parts = []
            for part in parts:
                r_part = component_challenge_risk(part, unseen_suit, opp_can)
                if r_part < 0.999:
                    viable_parts.append((r_part, part.high, part))
            viable_parts.sort(key=lambda item: (item[0], item[1]))

            # All guaranteed-safe components together (100% unchallengeable!)
            safe_parts = [part for risk, _, part in viable_parts if risk == 0.0]
            if len(safe_parts) >= 2:
                safe_cards = [c for p in safe_parts for c in p.cards]
                throws.append((0.0, -len(safe_cards), safe_cards))

            # Prefix throws of viable low-risk components (e.g. pairs/tractors that are likely safe)
            if len(viable_parts) >= 2:
                r2 = 1.0 - (1.0 - viable_parts[0][0]) * (1.0 - viable_parts[1][0])
                if r2 < 0.75:
                    p2 = [c for _, _, p in viable_parts[:2] for c in p.cards]
                    throws.append((r2, -len(p2), p2))
            if len(viable_parts) >= 3:
                r3 = 1.0 - (
                    (1.0 - viable_parts[0][0])
                    * (1.0 - viable_parts[1][0])
                    * (1.0 - viable_parts[2][0])
                )
                if r3 < 0.75:
                    p3 = [c for _, _, p in viable_parts[:3] for c in p.cards]
                    throws.append((r3, -len(p3), p3))

            # Full suit throw ONLY if no component is guaranteed to fail
            if len(viable_parts) == len(parts):
                full_risk = throw_fail_probability(suited, unseen_suit, opp_can)
                if full_risk < 0.80:
                    throws.append((full_risk, -len(suited), list(suited)))

    throws.sort(key=lambda item: (item[0], item[1]))
    safe_throws = _dedup_candidates([cards for risk, _, cards in throws if risk == 0.0], 6)
    selected_throws = _dedup_candidates([cards for _, _, cards in throws], 10)
    ordered = singles_and_pairs + safe_throws + tractors + selected_throws
    return _dedup_candidates(ordered, max_candidates)


def _follow_suited_candidates(
    suited: list[int],
    lead: list[int],
    suit: str,
    current_high: tuple[int, tuple[int, ...], int, int],
    max_candidates: int,
) -> list[list[int]]:
    count = len(lead)
    if len(suited) == count:
        return [sorted_hand(suited)]

    parts = components(lead)
    required, _ = follow_pattern(suited, parts, count)
    groups = rank_groups(suited)
    pair_ranks = sorted(rank for rank, g in groups.items() if len(g) == 2)
    min_pairs = max(sum(required), count - len(groups))
    max_pairs = min(len(pair_ranks), count // 2)

    est_combos = 0
    for pc in range(min_pairs, max_pairs + 1):
        rem_ranks = len(groups) - pc
        need_s = count - 2 * pc
        if 0 <= need_s <= rem_ranks:
            est_combos += comb(len(pair_ranks), pc) * comb(rem_ranks, need_s)
        if est_combos > 400:
            break

    options: list[list[int]] = []
    if est_combos <= 400:
        for pc in range(min_pairs, max_pairs + 1):
            need_s = count - 2 * pc
            for paired in combinations(pair_ranks, pc):
                pair_cards = [c for r in paired for c in groups[r]]
                if len(required) > 1 and follow_pattern(pair_cards, parts, count)[0] != required:
                    continue
                other_ranks = [r for r in sorted(groups) if r not in paired]
                if need_s > len(other_ranks):
                    continue
                for singles in combinations(other_ranks, need_s):
                    options.append(pair_cards + [groups[r][0] for r in singles])
    else:
        priorities = (
            lambda c: CARD_RANK_ARR[c],
            lambda c: -CARD_RANK_ARR[c],
            lambda c: (-CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]),
            lambda c: (CARD_SCORE_ARR[c], CARD_RANK_ARR[c]),
            lambda c: (-CARD_SCORE_ARR[c], CARD_RANK_ARR[c]),
            lambda c: (CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]),
            lambda c: (len(groups[CARD_RANK_ARR[c]]), CARD_RANK_ARR[c]),
            lambda c: (len(groups[CARD_RANK_ARR[c]]), -CARD_RANK_ARR[c]),
        )
        for prio in priorities:
            options.append(follow_hint(sorted(suited, key=prio), lead))

        req_pairs = sum(required)
        other_all = sorted(groups)
        checked = 0
        for paired in combinations(pair_ranks, req_pairs):
            checked += 1
            if checked > 80:
                break
            pair_cards = [c for r in paired for c in groups[r]]
            if len(required) > 1 and follow_pattern(pair_cards, parts, count)[0] != required:
                continue
            rem = [r for r in other_all if r not in paired]
            need_s = count - 2 * req_pairs
            if need_s == 0:
                options.append(pair_cards)
                continue
            if len(rem) < need_s:
                continue
            options.append(pair_cards + [groups[r][0] for r in rem[:need_s]])
            options.append(pair_cards + [groups[r][0] for r in rem[-need_s:]])
            rem_pts = sorted(rem, key=lambda r: (-CARD_SCORE_ARR[groups[r][0]], -r))
            options.append(pair_cards + [groups[r][0] for r in rem_pts[:need_s]])
            rem_low_pts = sorted(rem, key=lambda r: (CARD_SCORE_ARR[groups[r][0]], r))
            options.append(pair_cards + [groups[r][0] for r in rem_low_pts[:need_s]])
            if current_high[0] == 1 and current_high[2] == -1:
                under = [r for r in rem if r < current_high[3]]
                if len(under) >= need_s:
                    options.append(pair_cards + [groups[r][0] for r in under[-need_s:]])

    options = _dedup_candidates(options, 500)
    if len(options) <= max_candidates:
        return options

    scored = []
    for opt in options:
        st = strength(opt, suit, lead)
        pts = sum(CARD_SCORE_ARR[c] for c in opt)
        ranks_sum = sum(CARD_RANK_ARR[c] for c in opt)
        breaks = sum(1 for r, g in rank_groups(opt).items() if len(g) == 1 and len(groups[r]) == 2)
        scored.append((st, pts, ranks_sum, breaks, opt))

    losing = [x for x in scored if x[0] < current_high]
    winning = [x for x in scored if x[0] >= current_high]

    selected: list[list[int]] = []
    if losing:
        losing_by_pts = sorted(losing, key=lambda x: (-x[1], -x[2], x[3]))
        selected.extend(x[4] for x in losing_by_pts[:8])
        losing_by_str = sorted(losing, key=lambda x: (x[0], x[1], x[2]), reverse=True)
        selected.extend(x[4] for x in losing_by_str[:6])
        losing_by_low = sorted(losing, key=lambda x: (x[3], x[0], x[2]))
        selected.extend(x[4] for x in losing_by_low[:6])

    if winning:
        win_min_pts = sorted(winning, key=lambda x: (x[1], -x[2], x[3]))
        selected.extend(x[4] for x in win_min_pts[:6])
        win_max_str = sorted(winning, key=lambda x: (x[0], -x[1], x[2]), reverse=True)
        selected.extend(x[4] for x in win_max_str[:6])
        win_min_str = sorted(winning, key=lambda x: (x[0], x[1], x[3]))
        selected.extend(x[4] for x in win_min_str[:6])

    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    step = max(1, len(scored) // max_candidates)
    selected.extend(x[4] for x in scored[::step])
    return _dedup_candidates(selected, max_candidates)


def _follow_short_candidates(
    suited: list[int],
    off: list[int],
    suit: str,
    discard_n: int,
    max_candidates: int,
    plays: list[dict],
) -> list[list[int]]:
    if discard_n <= 0:
        return [sorted_hand(suited)]
    if len(off) <= discard_n:
        return [sorted_hand(suited + off)]

    if discard_n == 1:
        seen_t: set[int] = set()
        out = []
        for c in off:
            t = CARD_TO_TYPE[c]
            if t not in seen_t:
                seen_t.add(t)
                out.append(sorted_hand(suited + [c]))
        return out[:max_candidates]

    if comb(len(off), discard_n) <= max_candidates:
        return _dedup_candidates([suited + list(picked) for picked in combinations(off, discard_n)], max_candidates)

    type_counts: dict[int, int] = {}
    suit_counts: dict[str, int] = {s: 0 for s in SUITS}
    for c in off:
        t = CARD_TO_TYPE[c]
        type_counts[t] = type_counts.get(t, 0) + 1
        suit_counts[card_suit(c)] += 1

    non_heart_lead = (suit != 'h')

    def joker_guard(c: int) -> int:
        return 1 if (non_heart_lead and CARD_JOKER_ARR[c]) else 0

    candidates: list[list[int]] = []

    def add_by_key(key_fn) -> None:
        picked = sorted(off, key=key_fn)[:discard_n]
        candidates.append(suited + picked)

    add_by_key(lambda c: (joker_guard(c), -CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))
    add_by_key(lambda c: (joker_guard(c), -CARD_SCORE_ARR[c], type_counts[CARD_TO_TYPE[c]], -CARD_RANK_ARR[c]))
    # Zero-point high-rank discards (shed dangerous Aces/Kings without feeding points onto self!)
    add_by_key(lambda c: (joker_guard(c), CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))
    add_by_key(lambda c: (joker_guard(c), 1 if CARD_SCORE_ARR[c] > 0 else 0, type_counts[CARD_TO_TYPE[c]], -CARD_RANK_ARR[c]))
    add_by_key(lambda c: (joker_guard(c), -CARD_RANK_ARR[c], -CARD_SCORE_ARR[c]))
    add_by_key(lambda c: (joker_guard(c), type_counts[CARD_TO_TYPE[c]], -CARD_RANK_ARR[c], -CARD_SCORE_ARR[c]))
    add_by_key(lambda c: (joker_guard(c), 0 if (card_suit(c) == 'h' and not CARD_JOKER_ARR[c]) else 1, -CARD_RANK_ARR[c]))
    add_by_key(lambda c: (joker_guard(c), 0 if card_suit(c) == 's' else 1, -CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))
    add_by_key(lambda c: (joker_guard(c), CARD_SCORE_ARR[c], CARD_RANK_ARR[c]))
    add_by_key(lambda c: (joker_guard(c), CARD_RANK_ARR[c], CARD_SCORE_ARR[c]))
    add_by_key(lambda c: (joker_guard(c), -type_counts[CARD_TO_TYPE[c]], -CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))

    for target in SUITS:
        if target == suit or suit_counts[target] == 0:
            continue
        add_by_key(lambda c, t=target: (
            joker_guard(c),
            0 if card_suit(c) == t else 1,
            -CARD_SCORE_ARR[c],
            -CARD_RANK_ARR[c],
        ))
        # Zero-point void creation (void target suit without feeding points onto self)
        add_by_key(lambda c, t=target: (
            joker_guard(c),
            1 if CARD_SCORE_ARR[c] > 0 else 0,
            0 if card_suit(c) == t else 1,
            -CARD_RANK_ARR[c],
        ))
        add_by_key(lambda c, t=target: (
            joker_guard(c),
            0 if (card_suit(c) == t or CARD_SCORE_ARR[c] == 13) else 1,
            -CARD_SCORE_ARR[c],
            -CARD_RANK_ARR[c],
        ))

    jokers = [c for c in off if joker_guard(c)]
    if jokers:
        # Prefer 0-point companions when taking with a joker so we don't self-feed hearts
        add_by_key(lambda c: (0 if CARD_JOKER_ARR[c] else 1, CARD_SCORE_ARR[c], CARD_RANK_ARR[c]))
        add_by_key(lambda c: (0 if CARD_JOKER_ARR[c] else 1, CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))
        add_by_key(lambda c: (0 if CARD_JOKER_ARR[c] == 1 else (1 if CARD_JOKER_ARR[c] == 2 else 2), CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))

        non_jokers = [c for c in off if not CARD_JOKER_ARR[c]]
        companions = discard_n - 1
        if len(non_jokers) >= companions:
            low_points = sorted(non_jokers, key=lambda c: (CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))[:companions]
            lead = plays[0]['cards']
            current_high = max(strength(play['cards'], suit, lead) for play in plays)
            for kind in (1, 2):
                joker = next((c for c in jokers if CARD_JOKER_ARR[c] == kind), None)
                if joker is None:
                    continue
                candidates.append(suited + [joker] + low_points)
                if current_high[0] == 2 and CARD_RANK_ARR[joker] < current_high[3]:
                    high_points = sorted(non_jokers, key=lambda c: (-CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))[:companions]
                    candidates.append(suited + [joker] + high_points)

    add_by_key(lambda c: (joker_guard(c), suit_counts[card_suit(c)], -CARD_SCORE_ARR[c], -CARD_RANK_ARR[c]))

    return _dedup_candidates(candidates, max_candidates)


def follow_candidates(
    hand: list[int],
    plays: list[dict],
    *,
    first: bool = False,
    max_candidates: int = 36,
) -> list[list[int]]:
    lead = plays[0]['cards']
    suit = card_suit(lead[0])
    count = len(lead)
    suited = [c for c in hand if card_suit(c) == suit]

    if count == 1:
        pool = suited if suited else hand
        if first and not suited:
            non_scoring = [c for c in pool if CARD_SCORE_ARR[c] == 0]
            if non_scoring:
                pool = non_scoring
        seen_t: set[int] = set()
        out = []
        for c in pool:
            t = CARD_TO_TYPE[c]
            if t not in seen_t:
                seen_t.add(t)
                out.append([c])
        return out

    if len(suited) >= count:
        current_high = max(strength(play['cards'], suit, lead) for play in plays)
        return _follow_suited_candidates(suited, lead, suit, current_high, max_candidates)

    off = [c for c in hand if card_suit(c) != suit]
    if first:
        non_scoring = [c for c in off if CARD_SCORE_ARR[c] == 0]
        if len(non_scoring) >= count - len(suited):
            off = non_scoring
    return _follow_short_candidates(suited, off, suit, count - len(suited), max_candidates, plays)


def play_candidates(
    hand: list[int],
    plays: list[dict],
    *,
    first: bool,
    hearts_broken: bool,
    unseen_by_suit: dict[str, list[int]] | None = None,
    void_count_by_suit: dict[str, int] | None = None,
    seat_count: int = 3,
    max_candidates: int = 44,
) -> list[list[int]]:
    if not plays:
        return lead_candidates(
            hand,
            first=first,
            hearts_broken=hearts_broken,
            unseen_by_suit=unseen_by_suit,
            void_count_by_suit=void_count_by_suit,
            seat_count=seat_count,
            max_candidates=max_candidates,
        )
    return follow_candidates(hand, plays, first=first, max_candidates=max_candidates)
