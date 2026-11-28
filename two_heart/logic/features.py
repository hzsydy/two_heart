from __future__ import annotations

from typing import Sequence

from .candidates import (
    CARD_JOKER_ARR, CARD_RANK_ARR, CARD_SCORE_ARR, CARD_SUIT_IDX, CARD_TO_TYPE,
    CARD_TYPE_COUNT, SUIT_TO_INDEX, throw_fail_probability,
)
from .game import SUITS, card_suit, components, deck_for_seats, pair_runs, rank_groups, strength


MAX_SEATS = 7
MAX_OPPS = MAX_SEATS - 1  # 6 relative opponent slots

DECK_BY_SEATS: dict[int, tuple[int, ...]] = {
    seats: tuple(deck_for_seats(seats)) for seats in range(3, MAX_SEATS + 1)
}
DECK_SIZE_BY_SEATS: dict[int, int] = {
    seats: len(cards) for seats, cards in DECK_BY_SEATS.items()
}
HAND_SIZE_BY_SEATS: dict[int, int] = {
    seats: len(cards) // seats for seats, cards in DECK_BY_SEATS.items()
}
DECK_COUNTS_BY_SEATS: dict[int, tuple[int, ...]] = {
    seats: tuple(
        sum(1 for c in cards if CARD_TO_TYPE[c] == t)
        for t in range(CARD_TYPE_COUNT)
    )
    for seats, cards in DECK_BY_SEATS.items()
}

# Unified 3-7 player network input dimensions
PASS_OBS_DIM = CARD_TYPE_COUNT * 3 + 19                              # 181
PASS_CRITIC_DIM = PASS_OBS_DIM + MAX_OPPS * CARD_TYPE_COUNT + CARD_TYPE_COUNT  # 559

PLAY_OBS_DIM = CARD_TYPE_COUNT * 8 + MAX_OPPS * 10 + 42              # 534
PLAY_ACT_DIM_V2 = CARD_TYPE_COUNT + 30                               # 84 (legacy THW2)
PLAY_ACT_DIM = CARD_TYPE_COUNT + 36                                  # 90 (v3 tactical interactions)
PLAY_CRITIC_DIM = PLAY_OBS_DIM + MAX_OPPS * (CARD_TYPE_COUNT + 4)    # 882


def _count_vec(cards: Sequence[int]) -> list[int]:
    counts = [0] * CARD_TYPE_COUNT
    for c in cards:
        counts[CARD_TO_TYPE[c]] += 1
    return counts


def _norm_counts(counts: Sequence[int]) -> list[float]:
    return [c * 0.5 for c in counts]


def _pair_flags(counts: Sequence[int]) -> list[float]:
    return [1.0 if c >= 2 else 0.0 for c in counts]


def encode_pass_obs(
    hand: Sequence[int],
    selected: Sequence[int],
    pass_offset: int,
    seat_count: int = 3,
) -> list[float]:
    """Encode unified 3-7 player observation for sequential 1-of-3 pass selection."""
    selected_set = set(selected)
    remaining = [c for c in hand if c not in selected_set]
    rem_counts = _count_vec(remaining)
    sel_counts = _count_vec(selected)
    rem_pairs = _pair_flags(rem_counts)

    init_hand = float(HAND_SIZE_BY_SEATS.get(seat_count, max(1, len(hand))))
    suit_cnt = [0.0, 0.0, 0.0, 0.0]
    suit_pairs = [0.0, 0.0, 0.0, 0.0]
    for c in remaining:
        suit_cnt[CARD_SUIT_IDX[c]] += 1.0 / init_hand
    for t in range(CARD_TYPE_COUNT):
        if rem_counts[t] == 2:
            s_idx = 0 if t < 13 else 1 if t < 28 else 2 if t < 41 else 3
            suit_pairs[s_idx] += 0.2

    step = len(selected)
    step_oh = [1.0 if step == i else 0.0 for i in range(3)]
    seats_oh = [1.0 if seat_count == s else 0.0 for s in range(3, MAX_SEATS + 1)]
    max_off = max(1, seat_count - 1)
    dir_feats = [
        1.0 if pass_offset == 1 else 0.0,
        1.0 if pass_offset == max_off else 0.0,
        pass_offset / max_off,
    ]

    return (
        _norm_counts(rem_counts)
        + rem_pairs
        + _norm_counts(sel_counts)
        + suit_cnt
        + suit_pairs
        + step_oh
        + seats_oh
        + dir_feats
    )


def encode_pass_critic(
    pass_obs: Sequence[float],
    seat: int,
    all_hands: Sequence[Sequence[int]],
    pass_offset: int,
    seat_count: int,
) -> list[float]:
    extra: list[float] = []
    for rel in range(1, MAX_OPPS + 1):
        if rel < seat_count:
            other = (seat + rel) % seat_count
            extra.extend(_norm_counts(_count_vec(all_hands[other])))
        else:
            extra.extend([0.0] * CARD_TYPE_COUNT)
    recipient = (seat + pass_offset) % seat_count
    extra.extend(_norm_counts(_count_vec(all_hands[recipient])))
    return list(pass_obs) + extra


def encode_play_obs(
    *,
    seat: int,
    hand: Sequence[int],
    plays: Sequence[dict],
    played_by_seat: Sequence[Sequence[int]],
    void_by_seat: Sequence[set[str]],
    round_scores: Sequence[int],
    hearts_broken: bool,
    pass_offset: int,
    passed_cards: Sequence[int] | None = None,
    received_cards: Sequence[int] | None = None,
    seat_count: int = 3,
) -> tuple[list[float], dict[str, list[int]], dict[str, int]]:
    """Encode unified 3-7 player partial observation (534 dims)."""
    hand_counts = _count_vec(hand)
    hand_pairs = _pair_flags(hand_counts)

    played_all = [0] * CARD_TYPE_COUNT
    seen_ids = set(hand)
    for s_cards in played_by_seat:
        for c in s_cards:
            seen_ids.add(c)
            played_all[CARD_TO_TYPE[c]] += 1

    trick_all = [0] * CARD_TYPE_COUNT
    trick_win_cards = [0] * CARD_TYPE_COUNT
    played_in_trick: set[int] = set()

    pos = len(plays)
    is_lead = 1.0 if pos == 0 else 0.0
    is_last = 1.0 if pos == seat_count - 1 else 0.0
    pos_frac = pos / max(1, seat_count - 1)
    rem_after_me = max(0, seat_count - 1 - pos) / float(MAX_OPPS)

    led_suit: str | None = None
    led_suit_oh = [0.0] * 5  # 0=none, 1=s, 2=h, 3=c, 4=d
    lead_count = 0.0
    lead_has_pair = 0.0
    lead_has_tractor = 0.0
    lead_is_throw = 0.0
    win_cat_oh = [1.0, 0.0, 0.0, 0.0]
    win_is_joker = 0.0
    win_high = 0.0
    best_seat: int | None = None
    trick_pts = 0

    if plays:
        lead_cards = plays[0]['cards']
        led_suit = card_suit(lead_cards[0])
        led_suit_oh[1 + SUIT_TO_INDEX[led_suit]] = 1.0
        lead_count = len(lead_cards) / 10.0
        l_parts = components(lead_cards)
        lead_has_pair = 1.0 if any(p.kind == 'pair' for p in l_parts) else 0.0
        lead_has_tractor = 1.0 if any(p.kind == 'tractor' for p in l_parts) else 0.0
        lead_is_throw = 1.0 if len(l_parts) > 1 else 0.0

        best_key: tuple[int, tuple[int, ...], int, int, int] = (-1, (), 0, 0, -1)
        best_play_cards: Sequence[int] = ()
        for idx, play in enumerate(plays):
            p_seat = play['seat']
            p_cards = play['cards']
            played_in_trick.add(p_seat)
            for c in p_cards:
                seen_ids.add(c)
                trick_all[CARD_TO_TYPE[c]] += 1
                trick_pts += CARD_SCORE_ARR[c]
            st = strength(p_cards, led_suit, lead_cards)
            key = (*st, idx)
            if key > best_key:
                best_key = key
                best_seat = p_seat
                best_play_cards = p_cards

        for c in best_play_cards:
            trick_win_cards[CARD_TO_TYPE[c]] += 1

        win_cat_oh = [0.0, 0.0, 0.0, 0.0]
        if best_key[0] == 2:
            win_cat_oh[3] = 1.0
            win_is_joker = 1.0
        elif best_key[0] == 1:
            kind_idx = 2 if best_key[2] == -1 else (1 if best_key[2] == -2 else 0)
            win_cat_oh[1 + kind_idx] = 1.0
        else:
            win_cat_oh[0] = 1.0
        win_high = best_key[3] / 16.0
    else:
        led_suit_oh[0] = 1.0

    deck_counts = DECK_COUNTS_BY_SEATS[seat_count]
    unseen_counts = [
        max(0, deck_counts[i] - hand_counts[i] - played_all[i] - trick_all[i])
        for i in range(CARD_TYPE_COUNT)
    ]

    passed_unseen = [0] * CARD_TYPE_COUNT
    if passed_cards:
        for c in passed_cards:
            if c not in seen_ids:
                passed_unseen[CARD_TO_TYPE[c]] += 1

    received_in_hand = [0] * CARD_TYPE_COUNT
    if received_cards:
        hand_set = set(hand)
        for c in received_cards:
            if c in hand_set:
                received_in_hand[CARD_TO_TYPE[c]] += 1

    # Per-opponent summary features (6 * 10 = 60 dims)
    total_scored = sum(round_scores)
    self_score = round_scores[seat]
    opp_feats: list[float] = []
    max_opp_score = 0
    any_opp_shoot = 0.0
    non_void_behind = 0

    for rel in range(1, MAX_OPPS + 1):
        if rel < seat_count:
            other = (seat + rel) % seat_count
            o_score = round_scores[other]
            if o_score > max_opp_score:
                max_opp_score = o_score
            o_shoot = 1.0 if (o_score > 0 and (total_scored - o_score) <= 2) else 0.0
            if o_shoot > 0.0:
                any_opp_shoot = 1.0
            has_played = 1.0 if other in played_in_trick else 0.0
            if led_suit is not None and not has_played and led_suit not in void_by_seat[other]:
                non_void_behind += 1
            opp_feats.extend([
                1.0,
                has_played,
                1.0 if other == best_seat else 0.0,
                1.0 if rel == pass_offset else 0.0,
                1.0 if 's' in void_by_seat[other] else 0.0,
                1.0 if 'h' in void_by_seat[other] else 0.0,
                1.0 if 'c' in void_by_seat[other] else 0.0,
                1.0 if 'd' in void_by_seat[other] else 0.0,
                o_score / 52.0,
                o_shoot,
            ])
        else:
            opp_feats.extend([0.0] * 10)

    self_shoot = 1.0 if (self_score > 0 and (total_scored - self_score) <= 2) else 0.0
    pts_rem = max(0, 52 - total_scored) / 52.0

    own_suit_cnt = [0.0, 0.0, 0.0, 0.0]
    for c in hand:
        own_suit_cnt[CARD_SUIT_IDX[c]] += 1.0 / 15.0

    unseen_by_suit: dict[str, list[int]] = {s: [] for s in SUITS}
    for c in DECK_BY_SEATS[seat_count]:
        if c not in seen_ids:
            unseen_by_suit[card_suit(c)].append(c)

    unseen_suit_cnt = [len(unseen_by_suit[s]) / 26.0 for s in SUITS]
    opp_void_count = {
        s: sum(1 for other in range(seat_count) if other != seat and s in void_by_seat[other])
        for s in SUITS
    }

    seats_oh = [1.0 if seat_count == s else 0.0 for s in range(3, MAX_SEATS + 1)]
    init_hand = float(HAND_SIZE_BY_SEATS[seat_count])

    scalars = (
        seats_oh                                                          # 5
        + [is_lead, is_last, pos_frac, rem_after_me]                      # 4 -> 9
        + led_suit_oh                                                     # 5 -> 14
        + [lead_count, lead_has_pair, lead_has_tractor, lead_is_throw]    # 4 -> 18
        + win_cat_oh                                                      # 4 -> 22
        + [win_is_joker, win_high]                                        # 2 -> 24
        + [
            trick_pts / 52.0,
            1.0 if hearts_broken else 0.0,
            len(hand) / init_hand,
            len(hand) / 35.0,
            self_score / 52.0,
            max_opp_score / 52.0,
            pts_rem,
            self_shoot,
            any_opp_shoot,
        ]                                                                 # 9 -> 33
        + own_suit_cnt                                                    # 4 -> 37
        + unseen_suit_cnt                                                 # 4 -> 41
        + [non_void_behind / float(MAX_OPPS)]                             # 1 -> 42
    )

    obs = (
        _norm_counts(hand_counts)
        + hand_pairs
        + _norm_counts(played_all)
        + _norm_counts(unseen_counts)
        + _norm_counts(trick_all)
        + _norm_counts(trick_win_cards)
        + _norm_counts(passed_unseen)
        + _norm_counts(received_in_hand)
        + opp_feats
        + scalars
    )
    return obs, unseen_by_suit, opp_void_count


def encode_play_critic(
    play_obs: Sequence[float],
    seat: int,
    all_hands: Sequence[Sequence[int]],
    seat_count: int,
) -> list[float]:
    extra: list[float] = []
    for rel in range(1, MAX_OPPS + 1):
        if rel < seat_count:
            other = (seat + rel) % seat_count
            oh = all_hands[other]
            extra.extend(_norm_counts(_count_vec(oh)))
            sc = [0.0, 0.0, 0.0, 0.0]
            for c in oh:
                sc[CARD_SUIT_IDX[c]] += 1.0 / 15.0
            extra.extend(sc)
        else:
            extra.extend([0.0] * (CARD_TYPE_COUNT + 4))
    return list(play_obs) + extra


def encode_action_features(
    hand: Sequence[int],
    candidates: Sequence[Sequence[int]],
    plays: Sequence[dict],
    unseen_by_suit: dict[str, list[int]],
    opp_void_count: dict[str, int],
    seat_count: int = 3,
) -> list[list[float]]:
    """Encode every candidate play into a 90-dim tactical + card feature vector."""
    is_lead = not plays
    hand_suit_counts = [0, 0, 0, 0]
    hand_type_counts = [0] * CARD_TYPE_COUNT
    for c in hand:
        hand_suit_counts[CARD_SUIT_IDX[c]] += 1
        hand_type_counts[CARD_TO_TYPE[c]] += 1

    tractor_types: set[int] = set()
    for s in SUITS:
        s_cards = [c for c in hand if card_suit(c) == s]
        if len(s_cards) >= 4:
            groups = rank_groups(s_cards)
            for run in pair_runs(groups):
                if len(run) >= 2:
                    for r in run:
                        tractor_types.add(CARD_TO_TYPE[groups[r][0]])

    remaining_behind = max(0, seat_count - 1 - len(plays))
    if is_lead:
        led_suit = None
        lead_cards = None
        current_high: tuple[int, tuple[int, ...], int, int] = (0, (), 0, 0)
        trick_pts = 0
    else:
        lead_cards = plays[0]['cards']
        led_suit = card_suit(lead_cards[0])
        current_high = max(strength(play['cards'], led_suit, lead_cards) for play in plays)
        trick_pts = sum(CARD_SCORE_ARR[c] for play in plays for c in play['cards'])

    # Precompute strengths so we know if a legal ducking option exists among candidates
    cand_strengths: list[tuple[int, tuple[int, ...], int, int]] = []
    any_duck = False
    for cand in candidates:
        n_c = len(cand)
        a_suit = card_suit(cand[0]) if is_lead else led_suit
        a_suit_idx = SUIT_TO_INDEX[a_suit]
        if n_c == 1:
            c0 = cand[0]
            if a_suit_idx != 1 and CARD_JOKER_ARR[c0]:
                st_c = (2, (), 0, CARD_RANK_ARR[c0])
            elif CARD_SUIT_IDX[c0] == a_suit_idx:
                st_c = (1, (0,), -1, CARD_RANK_ARR[c0])
            else:
                st_c = (0, (), 0, 0)
        else:
            st_c = strength(list(cand), a_suit, None if is_lead else lead_cards)
        cand_strengths.append(st_c)
        if not is_lead and st_c < current_high:
            any_duck = True

    unseen_hearts = unseen_by_suit.get('h', [])
    unseen_big_jokers = sum(1 for c in unseen_hearts if CARD_JOKER_ARR[c] == 2)
    unseen_any_jokers = sum(1 for c in unseen_hearts if CARD_JOKER_ARR[c])

    encoded: list[list[float]] = []
    for cand, st in zip(candidates, cand_strengths):
        c_counts = _count_vec(cand)
        n = len(cand)
        pts = 0
        off_pts = 0
        has_sq = 0.0
        hearts_n = 0
        has_sj = 0.0
        has_bj = 0.0
        min_r = 99
        max_r = 0
        sum_r = 0
        cand_suit_counts = [0, 0, 0, 0]

        act_suit = card_suit(cand[0]) if is_lead else led_suit
        act_suit_idx = SUIT_TO_INDEX[act_suit]

        for c in cand:
            sc = CARD_SCORE_ARR[c]
            pts += sc
            if CARD_SUIT_IDX[c] != act_suit_idx:
                off_pts += sc
            if sc == 13:
                has_sq = 1.0
            elif sc == 1:
                hearts_n += 1
            jk = CARD_JOKER_ARR[c]
            if jk == 1:
                has_sj = 1.0
            elif jk == 2:
                has_bj = 1.0
            r = CARD_RANK_ARR[c]
            if r < min_r:
                min_r = r
            if r > max_r:
                max_r = r
            sum_r += r
            cand_suit_counts[CARD_SUIT_IDX[c]] += 1

        match_cnt = cand_suit_counts[act_suit_idx]
        match_frac = match_cnt / n
        has_discard = 1.0 if match_cnt < n else 0.0

        st_cat_oh = [0.0, 0.0, 0.0, 0.0]
        st_is_joker = 0.0
        if st[0] == 2:
            st_cat_oh[3] = 1.0
            st_is_joker = 1.0
        elif st[0] == 1:
            kind_idx = 2 if st[2] == -1 else (1 if st[2] == -2 else 0)
            st_cat_oh[1 + kind_idx] = 1.0
        else:
            st_cat_oh[0] = 1.0
        st_high = st[3] / 16.0

        safe_throw = 0.0
        forced_rank_on_fail = 0.0
        unseen_s = unseen_by_suit.get(act_suit, [])
        opp_can = max(0, (seat_count - 1) - opp_void_count.get(act_suit, 0))
        eff_behind = min(remaining_behind, opp_can)

        if is_lead:
            beats = 0.0
            if n == 1 or (n == 2 and min_r == max_r):
                is_throw = 0.0
                fail_prob = 0.0
            else:
                parts = components(list(cand))
                is_throw = 1.0 if len(parts) > 1 else 0.0
                fail_prob = throw_fail_probability(list(cand), unseen_s, opp_can) if is_throw else 0.0
                if is_throw:
                    if fail_prob == 0.0:
                        safe_throw = 1.0
                    else:
                        forced_rank_on_fail = max_r / 16.0
            if not unseen_s or opp_can == 0:
                safe_lead = 0.0
            else:
                has_higher_unseen = any(CARD_RANK_ARR[c] >= max_r for c in unseen_s)
                safe_lead = 1.0 if (has_higher_unseen and fail_prob == 0.0) else 0.0
        else:
            beats = 1.0 if st >= current_high else 0.0
            is_throw = 0.0
            fail_prob = 0.0
            safe_lead = 0.0

        # Analytical trick-win probability estimate for this candidate
        if not is_lead and beats == 0.0:
            win_prob = 0.0
        elif remaining_behind == 0:
            win_prob = 1.0
        elif st[0] == 2:
            # Discarded Joker on non-heart lead wins unless a later opponent discards >= joker
            if st[3] == 16:
                win_prob = 1.0 if unseen_big_jokers == 0 else 0.90
            else:
                win_prob = 1.0 if unseen_any_jokers == 0 else 0.85
        elif not unseen_s or eff_behind == 0:
            win_prob = 1.0
        else:
            if st[2] == -1:
                higher_cnt = sum(1 for c in unseen_s if CARD_RANK_ARR[c] >= st[3])
                frac_hi = higher_cnt / float(len(unseen_s))
                base_win = (1.0 - frac_hi) ** max(1, eff_behind)
                # On multi-card pair/tractor leads, an unmatched single beats matched pairs
                if not is_lead and len(lead_cards) > 1 and st[1] == (0,) and any(x != 0 for x in strength(lead_cards, act_suit, lead_cards)[1]):
                    win_prob = 0.5 + 0.5 * base_win
                else:
                    win_prob = base_win
            else:
                # Matched pair/tractor: any opponent with singles beats it
                win_prob = 0.10 if len(unseen_s) >= n else 0.60

        exp_eat_total = win_prob * (trick_pts + pts) / 52.0
        exp_self_feed = win_prob * pts / 52.0
        exp_safe_dump = (1.0 - win_prob) * pts / 52.0
        guaranteed_eat = (1.0 if (not is_lead and remaining_behind == 0 and beats > 0.0) else 0.0) * (trick_pts + pts) / 52.0
        wins_when_duck = 1.0 if (not is_lead and any_duck and beats > 0.0) else 0.0
        off_pts_on_win = win_prob * off_pts / 52.0

        creates_void = 0.0
        for s_i in range(4):
            if cand_suit_counts[s_i] > 0 and cand_suit_counts[s_i] == hand_suit_counts[s_i]:
                creates_void = 1.0 - fail_prob
                break

        breaks_pair = 0.0
        breaks_tractor = 0.0
        for c in cand:
            t = CARD_TO_TYPE[c]
            if hand_type_counts[t] == 2 and c_counts[t] == 1:
                breaks_pair = 1.0
                if t in tractor_types:
                    breaks_tractor = 1.0

        primary_suit_idx = max(range(4), key=lambda i: cand_suit_counts[i])
        suit_oh = [1.0 if primary_suit_idx == i else 0.0 for i in range(4)]

        extra = [
            n / 10.0,
            pts / 52.0,
            has_sq,
            hearts_n / 10.0,
            has_sj,
            has_bj,
            match_frac,
            has_discard,
            *st_cat_oh,
            st_is_joker,
            st_high,
            beats,
            safe_lead,
            is_throw,
            safe_throw,
            fail_prob,
            forced_rank_on_fail,
            creates_void,
            breaks_pair,
            breaks_tractor,
            min_r / 16.0,
            max_r / 16.0,
            (sum_r / n) / 16.0,
            *suit_oh,
            # v3 explicit tactical interaction features (dims 84..89)
            win_prob,
            exp_eat_total,
            exp_self_feed,
            exp_safe_dump,
            guaranteed_eat,
            wins_when_duck if off_pts == 0 else max(wins_when_duck, off_pts_on_win),
        ]
        # 54 + 36 = 90 = PLAY_ACT_DIM
        encoded.append(_norm_counts(c_counts) + extra)

    return encoded
