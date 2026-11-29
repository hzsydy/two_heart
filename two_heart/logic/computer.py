from __future__ import annotations

from collections.abc import Iterable
from itertools import chain, combinations_with_replacement, repeat
from random import Random

from .features import DECK_SIZE_BY_SEATS, HAND_SIZE_BY_SEATS
from .game import (
    CLUB_TWO, DECK, SUITS, card_rank, card_suit, components, deck_for_seats, follow_hint,
    rank_groups, strength,
)
from .rl_policy import DEFAULT_WEIGHTS_PATH, LightweightRLPolicy, get_rl_policy


BOT_LEVELS = ('easy', 'medium', 'hard')
# Calibrated via 3-7P duplicate-deal Bradley-Terry Elo tournament (1,478 games, anchor: easy=1200).
BOT_ELOS = {'easy': 1200, 'medium': 1265, 'hard': 1337}
DEFAULT_BOT_LEVEL = 'hard'
SUIT_SAMPLES = 16
KnownPass = tuple[int, list[int]]


def _policy_for_level(level: str) -> LightweightRLPolicy | None:
    if level != 'hard':
        return None
    return get_rl_policy(DEFAULT_WEIGHTS_PATH, use_search=True, use_guardrails=True)


def easy_pass_cards(hand: list[int]) -> list[int]:
    """Simple rule-based pass: dump ♠Q and highest-rank cards without cutting short suits."""
    ordered = sorted(
        hand,
        key=lambda card: (1 if DECK[card].score == 13 else 0, card_rank(card), DECK[card].score),
        reverse=True,
    )
    return ordered[:min(3, len(hand))]


def easy_play_cards(
    hand: list[int], plays: list[dict], *, first: bool, hearts_broken: bool, last: bool,
) -> list[int]:
    """Simple rule-based play: never throws, no card counting or sampling."""
    if not plays:
        if first:
            return [CLUB_TWO]
        non_hearts = [card for card in hand if card_suit(card) != 'h']
        pool = hand if (hearts_broken or not non_hearts) else non_hearts
        # Strictly lead a single low card (never leads pairs/tractors or throws).
        return [min(pool, key=lambda card: (card_rank(card), DECK[card].score))]

    lead = plays[0]['cards']
    suit = card_suit(lead[0])
    non_heart = suit != 'h'
    if len(lead) == 1:
        suited = [card for card in hand if card_suit(card) == suit]
        if suited:
            winning = max(strength(play['cards'], suit, lead) for play in plays)
            losing = [card for card in suited if strength([card], suit, lead) < winning]
            if losing:
                # Dump ♠Q when it can duck; otherwise duck with the lowest card (naive beginner habit).
                return [min(losing, key=lambda card: (-1 if DECK[card].score == 13 else 0, card_rank(card)))]
            return [min(suited, key=lambda card: (card_rank(card), DECK[card].score))]

        pool = hand
        if first:
            non_scoring = [card for card in hand if DECK[card].score == 0]
            if non_scoring:
                pool = non_scoring
        # Avoid discarding a Joker on a non-heart trick unless forced; otherwise dump points / high rank.
        return [min(
            pool,
            key=lambda card: (
                1 if (non_heart and DECK[card].is_joker) else 0,
                -DECK[card].score,
                -card_rank(card),
            ),
        )]

    # Multi-card follow: single-pass legal follow without searching ducking/risk combinations.
    ordered = sorted(
        hand,
        key=lambda card: (
            card_rank(card) if card_suit(card) == suit else 0,
            1 if (card_suit(card) != suit and non_heart and DECK[card].is_joker) else 0,
            -card_rank(card) if card_suit(card) != suit else 0,
        ),
    )
    return follow_hint(ordered, lead, first=first)


def heuristic_pass_cards(hand: list[int]) -> list[int]:
    def danger(card: int) -> int:
        value = DECK[card]
        penalty = 9 if value.score == 13 else value.score
        return value.rank - 8 + penalty + (3 if value.is_joker else 0)

    by_suit = {
        suit: sorted((card for card in hand if card_suit(card) == suit), key=danger, reverse=True)
        for suit in SUITS
    }
    best_score = -float('inf')
    best_cards = []
    for suits in combinations_with_replacement(SUITS, min(3, len(hand))):
        counts = {suit: suits.count(suit) for suit in SUITS}
        remaining = [len(by_suit[suit]) - counts[suit] for suit in SUITS]
        if min(remaining) < 0:
            continue
        outgoing = [card for suit in SUITS for card in by_suit[suit][:counts[suit]]]
        # Cutting a suit from one card to zero is more useful than thinning a long suit.
        short_suits = 3 * sum(max(0, 4 - count) ** 2 for count in remaining)
        score = short_suits + sum(map(danger, outgoing))
        if score > best_score:
            best_score = score
            best_cards = outgoing
    return best_cards


def pass_cards(
    hand: list[int],
    *,
    seat_count: int = 3,
    pass_offset: int = 1,
    use_rl: bool = True,
    level: str = DEFAULT_BOT_LEVEL,
) -> list[int]:
    if level == 'easy':
        return easy_pass_cards(hand)
    if use_rl and level == 'hard' and seat_count in HAND_SIZE_BY_SEATS and len(hand) == HAND_SIZE_BY_SEATS[seat_count]:
        policy = _policy_for_level(level)
        if policy is not None:
            return policy.select_pass(hand, seat_count=seat_count, pass_offset=pass_offset)
    return heuristic_pass_cards(hand)


def table_cards(
    hand: list[int], tricks: Iterable[list[dict]], seat_count: int, passed: KnownPass | None,
) -> tuple[dict[str, list[int]], dict[str, set[int]], KnownPass | None]:
    seen = set(hand)
    void_seats = {suit: set() for suit in SUITS}
    for trick in tricks:
        suit = card_suit(trick[0]['cards'][0])
        for play in trick:
            seen.update(play['cards'])
            if any(card_suit(card) != suit for card in play['cards']):
                # Following short also exhausts this suit, even if some cards matched.
                void_seats[suit].add(play['seat'])

    unseen = {suit: [] for suit in SUITS}
    for card in deck_for_seats(seat_count):
        if card not in seen:
            unseen[card_suit(card)].append(card)
    if passed is not None:
        recipient, outgoing = passed
        passed = (recipient, [card for card in outgoing if card not in seen])
    return unseen, void_seats, passed


def sample_suit_hands(
    cards: list[int], slots: dict[int, int], *, already_played: int = 0,
    passed: KnownPass | None = None,
) -> list[list[list[int]]]:
    recipient, outgoing = passed if passed is not None else (-1, [])
    if recipient not in slots:
        outgoing = []
    fixed = [card for card in cards if card in outgoing]
    cards = sorted((card for card in cards if card not in fixed), key=card_rank)
    if outgoing:
        slots = {**slots, recipient: max(0, slots[recipient] - len(outgoing))}
    eligible = [seat for seat, size in slots.items() if size]

    def deal(destinations: Iterable[int]) -> list[list[int]]:
        hands = {seat: [] for seat in slots}
        for card, seat in zip(cards, destinations):
            hands[seat].append(card)
        if fixed:
            hands[recipient] = sorted(hands[recipient] + fixed, key=card_rank)
        return list(hands.values())[already_played:]

    if not cards or len(eligible) <= 1:
        return [deal(repeat(eligible[0]) if eligible else ())]

    # Calls with partial history can have more unseen cards than available slots.
    if len(cards) > sum(slots.values()):
        size = (len(cards) + len(eligible) - 1) // len(eligible)
        slots = {seat: max(count, size) if count else 0 for seat, count in slots.items()}
    destinations = [seat for seat, size in slots.items() for _ in range(size)]
    random = Random(0)
    return [deal(random.sample(destinations, len(cards))) for _ in range(SUIT_SAMPLES)]


def discard_points(unseen: dict[str, list[int]], suit: str) -> list[int]:
    return sorted((
        DECK[card].score for other in SUITS if other != suit
        for card in unseen[other] if DECK[card].score
    ), reverse=True)


def taking_risk(
    cards: list[int], lead: list[int], deals: list[list[list[int]]], off_suit_points: list[int],
    *, table_points: int = 0,
) -> tuple[float, float]:
    suit = card_suit(lead[0])
    count = len(lead)
    value = strength(cards, suit, lead)
    own_points = sum(DECK[card].score for card in cards)
    takes = total_cost = 0
    for hands in deals:
        points = table_points + own_points
        discard_slots = 0
        for suited in hands:
            if len(suited) < count:
                discard_slots += count - len(suited)
            if count == 1 and suited:
                # Opponents can duck under this card, or shed a point card when it fits.
                if (1, (0,), -1, card_rank(suited[0])) >= value:
                    break
                points += max(DECK[card].score for card in suited if (1, (0,), -1, card_rank(card)) < value)
            else:
                reply = suited if len(suited) <= count else follow_hint(suited, lead)
                if strength(reply, suit, lead) >= value:
                    break
                points += sum(DECK[card].score for card in reply)
        else:
            takes += 1
            # Keeping the lead has a cost even in a trick with no points.
            total_cost += 1 + points + sum(off_suit_points[:discard_slots])
    return total_cost / len(deals), takes / len(deals)


def lead_cards(
    hand: list[int], hearts_broken: bool, *, seat_count: int = 3,
    tricks: Iterable[list[dict]] = (), seat: int = 0, passed: KnownPass | None = None,
) -> list[int]:
    unseen, void_seats, passed = table_cards(hand, tricks, seat_count, passed)
    opponents = [other for other in range(seat_count) if other != seat]
    by_suit = {suit: [card for card in hand if card_suit(card) == suit] for suit in SUITS}
    if not hearts_broken and any(by_suit[suit] for suit in SUITS if suit != 'h'):
        del by_suit['h']

    ranked = []
    for suit, suited in by_suit.items():
        if not suited:
            continue
        slots = {other: 0 if other in void_seats[suit] else len(hand) for other in opponents}
        deals = sample_suit_hands(unseen[suit], slots, passed=passed)
        off_suit = discard_points(unseen, suit)
        candidates = [group[:1] for group in rank_groups(suited).values()]
        candidates.extend(list(part.cards) for part in components(suited) if part.kind != 'single')
        for cards in candidates:
            risk = taking_risk(cards, cards, deals, off_suit)
            points = sum(DECK[card].score for card in cards)
            ranked.append((risk, -points, -len(cards), strength(cards, suit, cards), cards))
    return min(ranked)[-1]


def heuristic_play_cards(
    hand: list[int], plays: list[dict], *, first: bool, hearts_broken: bool, last: bool,
    seat_count: int = 3, tricks: Iterable[list[dict]] = (), seat: int = 0,
    passed: KnownPass | None = None,
) -> list[int]:
    if not plays:
        if first:
            return [CLUB_TWO]
        return lead_cards(hand, hearts_broken, seat_count=seat_count, tricks=tricks, seat=seat, passed=passed)

    lead = plays[0]['cards']
    suit = card_suit(lead[0])
    if len(lead) == 1:
        suited = [card for card in hand if card_suit(card) == suit]
        pool = suited or hand
        if first and not suited:
            non_scoring = [card for card in pool if DECK[card].score == 0]
            if non_scoring:
                pool = non_scoring
        candidates = [[card] for card in pool]
    else:
        # Use the same follow planner as human hints, varying which loose cards fill the hand.
        priorities = (
            card_rank,
            lambda card: -card_rank(card),
            lambda card: (-DECK[card].score, -card_rank(card)),
            lambda card: (DECK[card].score, card_rank(card)),
        )
        candidates = [follow_hint(sorted(hand, key=priority), lead, first=first) for priority in priorities]

    winning = max(strength(play['cards'], suit, lead) for play in plays)
    losing = [cards for cards in candidates if strength(cards, suit, lead) < winning]
    if losing:
        return min(losing, key=lambda cards: (
            -sum(DECK[card].score for card in cards), -sum(map(card_rank, cards)), strength(cards, suit, lead),
        ))
    if len(candidates) == 1:
        return candidates[0]

    if last:
        def invert(st: tuple[int, tuple[int, ...], int, int]) -> tuple[int, tuple[int, ...], int, int]:
            return (-st[0], tuple(-part for part in st[1]), -st[2], -st[3])

        return min(candidates, key=lambda cards: (
            sum(DECK[card].score for card in cards), invert(strength(cards, suit, lead)),
        ))

    unseen, void_seats, passed = table_cards(hand, chain(tricks, (plays,)), seat_count, passed)
    played_seats = [play['seat'] for play in plays]
    seat = (played_seats[-1] + 1) % seat_count
    next_seats = [(seat + step) % seat_count for step in range(1, seat_count - len(plays))]
    slots = {other: len(hand) - len(lead) for other in played_seats}
    slots.update((other, len(hand)) for other in next_seats)
    for other in void_seats[suit]:
        if other in slots:
            slots[other] = 0
    deals = sample_suit_hands(unseen[suit], slots, already_played=len(plays), passed=passed)
    off_suit = discard_points(unseen, suit)
    table_points = sum(DECK[card].score for play in plays for card in play['cards'])

    return min(candidates, key=lambda cards: taking_risk(cards, lead, deals, off_suit, table_points=table_points))


def play_cards(
    hand: list[int], plays: list[dict], *, first: bool, hearts_broken: bool, last: bool,
    seat_count: int = 3, tricks: Iterable[list[dict]] = (), seat: int = 0,
    passed: KnownPass | None = None,
    round_scores: list[int] | None = None,
    pass_offset: int = 1,
    received: list[int] | None = None,
    use_rl: bool = True,
    level: str = DEFAULT_BOT_LEVEL,
    throw_penalty: int = 0,
) -> list[int]:
    if level == 'easy':
        return easy_play_cards(hand, plays, first=first, hearts_broken=hearts_broken, last=last)
    tricks_list = list(tricks)
    if use_rl and level == 'hard' and seat_count in DECK_SIZE_BY_SEATS:
        played_count = sum(len(play['cards']) for trick in tricks_list for play in trick)
        if played_count + seat_count * len(hand) == DECK_SIZE_BY_SEATS[seat_count]:
            policy = _policy_for_level(level)
            if policy is not None:
                return policy.select_play(
                    hand=hand,
                    plays=plays,
                    first=first,
                    hearts_broken=hearts_broken,
                    seat=seat,
                    seat_count=seat_count,
                    tricks=tricks_list,
                    round_scores=round_scores,
                    pass_offset=pass_offset,
                    passed_cards=passed[1] if passed is not None else None,
                    received_cards=received,
                    throw_penalty=throw_penalty,
                )
    return heuristic_play_cards(
        hand, plays, first=first, hearts_broken=hearts_broken, last=last,
        seat_count=seat_count, tricks=tricks_list, seat=seat, passed=passed,
    )
