from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from random import SystemRandom

from .card import Card


SUITS = 'shcd'
DECK = tuple(
    card
    for _ in range(2)
    for card in [
        *(Card(suit, point) for suit in SUITS for point in range(13)),
        Card(is_joker=1), Card(is_joker=2),
    ]
)
RANDOM = SystemRandom()
CLUB_TWO = next(i for i, card in enumerate(DECK) if card.suit == 'c' and card.rank == 2)


class GameError(ValueError):
    def __init__(self, code: str, message: str, **values: object):
        super().__init__(message)
        self.code = code
        self.values = values


class RuleError(GameError):
    pass


@dataclass(frozen=True)
class Component:
    kind: str
    high: int
    cards: tuple[int, ...]


def card_suit(card_id: int) -> str:
    return DECK[card_id].game_suit


def card_rank(card_id: int) -> int:
    return DECK[card_id].rank


def sorted_hand(cards: list[int]) -> list[int]:
    return sorted(cards, key=lambda card: (SUITS.index(card_suit(card)), card_rank(card), card))


def card_view(card_id: int) -> dict:
    card = DECK[card_id]
    return {'id': card_id, 'suit': card.game_suit, 'rank': card.rank, 'points': card.score}


def deck_for_seats(seats: int) -> list[int]:
    removed = [('c', 2), ('d', 2), ('d', 2)]
    if seats in (4, 6):
        removed.append(('s', 2))
    if seats == 6:
        removed.extend([('c', 3), ('c', 3)])
    cards = list(range(len(DECK)))
    for suit, rank in removed:
        card = next(
            card for card in cards
            if card != CLUB_TWO and (card_suit(card), card_rank(card)) == (suit, rank)
        )
        cards.remove(card)
    return cards


def deal_hands(seats: int) -> list[list[int]]:
    cards = deck_for_seats(seats)
    RANDOM.shuffle(cards)
    return [sorted_hand(cards[seat::seats]) for seat in range(seats)]


def rank_groups(cards: list[int]) -> dict[int, list[int]]:
    groups = {}
    for card in cards:
        groups.setdefault(card_rank(card), []).append(card)
    return groups


def pair_runs(groups: dict[int, list[int]]) -> list[list[int]]:
    runs = []
    for rank in sorted(rank for rank, cards in groups.items() if len(cards) == 2):
        if runs and rank == runs[-1][-1] + 1:
            runs[-1].append(rank)
        else:
            runs.append([rank])
    return runs


def components(cards: list[int]) -> list[Component]:
    groups = rank_groups(cards)
    singles = [
        Component('single', rank, tuple(group))
        for rank, group in sorted(groups.items()) if len(group) == 1
    ]
    pairs = [
        Component(
            'pair' if len(run) == 1 else 'tractor',
            run[-1],
            tuple(card for rank in run for card in groups[rank]),
        )
        for run in pair_runs(groups)
    ]
    return singles + pairs


def smaller_component(hand: list[int], suit: str, component: Component) -> list[int]:
    groups = rank_groups([
        card for card in hand
        if card_suit(card) == suit and card_rank(card) < component.high
    ])
    if component.kind == 'single':
        return groups[min(groups)][:1] if groups else []
    size = len(component.cards) // 2
    for run in pair_runs(groups):
        if len(run) >= size:
            return [card for rank in run[:size] for card in groups[rank]]
    return []


def follow_pattern(
    suited: list[int], lead: list[Component], slots: int,
) -> tuple[tuple[int, ...], list[int]]:
    tractors = tuple(sorted(
        (len(part.cards) // 2 for part in lead if part.kind == 'tractor'), reverse=True,
    ))
    pairs = sum(tractors) + sum(part.kind == 'pair' for part in lead)
    groups = rank_groups(suited)
    runs = pair_runs(groups)

    @lru_cache(maxsize=None)
    def plan(
        index: int, remaining: tuple[int, ...], budget: int,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if index == len(tractors):
            # Fill any remaining pair slots with available pairs.
            return (min(budget, sum(remaining)),), ()
        length = min(tractors[index], max(remaining, default=0), budget)
        if length < 2:
            shape, choices = plan(index + 1, remaining, budget)
            return (0, *shape), (0, *choices)
        candidates = []
        for run in sorted(set(remaining)):
            if run >= length:
                after = list(remaining)
                after.remove(run)
                if run > length:
                    after.append(run - length)
                shape, choices = plan(index + 1, tuple(sorted(after)), budget - length)
                candidates.append(((length, *shape), (run, *choices)))
        return max(candidates, key=lambda candidate: candidate[0])

    shape, choices = plan(0, tuple(sorted(map(len, runs))), min(pairs, slots // 2))
    picked_ranks = []
    for length, run_size in zip(shape, choices):
        if length:
            index = next(i for i, run in enumerate(runs) if len(run) == run_size)
            picked_ranks.extend(runs[index][:length])
            runs[index] = runs[index][length:]
    picked_ranks.extend([rank for run in runs for rank in run][:shape[-1]])
    return shape, [card for rank in picked_ranks for card in groups[rank]]


def follow_hint(hand: list[int], lead_cards: list[int], *, first: bool = False) -> list[int]:
    suit = card_suit(lead_cards[0])
    count = len(lead_cards)
    suited = [card for card in hand if card_suit(card) == suit]
    _, required = follow_pattern(suited, components(lead_cards), count)
    ordered = required + [card for card in suited if card not in required]
    off = [card for card in hand if card_suit(card) != suit]
    if first and len(ordered) < count:
        safe = [card for card in off if DECK[card].score == 0]
        if len(ordered) + len(safe) >= count:
            off = safe
    ordered.extend(off)
    return ordered[:count]


def validate_follow(
    hand: list[int], cards: list[int], lead_cards: list[int], *, first: bool = False,
) -> None:
    count = len(lead_cards)
    if len(cards) != count:
        raise RuleError('trickCount', f'这一墩需要出 {count} 张牌。', count=count)
    suit = card_suit(lead_cards[0])
    suited = [card for card in hand if card_suit(card) == suit]
    selected = [card for card in cards if card_suit(card) == suit]
    if len(selected) != min(count, len(suited)):
        raise RuleError('followSuit', '请优先跟出首家的花色。')
    lead = components(lead_cards)
    if follow_pattern(selected, lead, count)[0] != follow_pattern(suited, lead, count)[0]:
        raise RuleError('followPattern', '请优先跟出同花色的拖拉机和对子。')
    if first and any(DECK[card].score > 0 for card in cards):
        non_scoring = [card for card in hand if DECK[card].score == 0]
        if len(non_scoring) >= count:
            raise RuleError('firstTrickPoints', '首墩不能出分牌（红心或黑桃 Q）。')


def validate_lead(
    hand: list[int], cards: list[int], first: bool, hearts_broken: bool,
) -> None:
    if first and cards != [CLUB_TWO]:
        raise RuleError('openingClub', '首墩须单出梅花 2。')
    suit = card_suit(cards[0])
    if any(card_suit(card) != suit for card in cards):
        raise RuleError('mixedLead', '领出多张牌时，必须使用同一花色。')
    if suit == 'h' and not hearts_broken and any(card_suit(card) != 'h' for card in hand):
        raise RuleError('unbrokenHearts', '红心未破，手里还有其他花色时不能领出红心。')


def _matched_component(
    groups: dict[int, list[int]], shape: tuple[int, ...],
) -> tuple[int, int]:
    """Return the minimum possible biggest-component (kind_order, high) for a matched shape.

    kind_order uses negative card count so single (-1) > pair (-2) > 2-tractor (-4) > ...
    """
    tractor_lengths = tuple(length for length in shape[:-1] if length >= 2)
    pair_slots = shape[-1]
    singletons = [rank for rank, group in groups.items() if len(group) == 1]
    runs = tuple(tuple(run) for run in pair_runs(groups))

    if not tractor_lengths:
        pair_ranks = sorted(rank for run in runs for rank in run)
        unmatched = pair_ranks[:len(pair_ranks) - pair_slots]
        leftover = singletons + unmatched
        if leftover:
            return (-1, max(leftover))
        return (-2, pair_ranks[-1])

    bottom = (-10**9, 0)

    @lru_cache(maxsize=None)
    def place(
        index: int, remaining: tuple[tuple[int, ...], ...],
    ) -> tuple[int, int] | None:
        if index == len(tractor_lengths):
            rem_ranks = sorted(rank for run in remaining for rank in run)
            unmatched = rem_ranks[:len(rem_ranks) - pair_slots]
            leftover = singletons + unmatched
            if leftover:
                return (-1, max(leftover))
            if pair_slots:
                return (-2, rem_ranks[-1])
            return bottom

        length = tractor_lengths[index]
        best: tuple[int, int] | None = None
        for i, run in enumerate(remaining):
            if len(run) < length:
                continue
            high = run[-1]
            left = run[:-length]
            next_runs = remaining[:i] + ((left,) if left else ()) + remaining[i + 1:]
            sub = place(index + 1, next_runs)
            if sub is None:
                continue
            candidate = max((-2 * length, high), sub)
            if best is None or candidate < best:
                best = candidate
        return best

    result = place(0, runs)
    assert result is not None
    return result


def strength(
    cards: list[int], suit: str, lead: list[int] | None = None,
) -> tuple[int, tuple[int, ...], int, int]:
    if len(cards) == 1 and (lead is None or len(lead) == 1):
        card = cards[0]
        if suit != 'h' and DECK[card].is_joker:
            return (2, (), 0, card_rank(card))
        if card_suit(card) != suit:
            return (0, (), 0, 0)
        return (1, (0,), -1, card_rank(card))
    if suit != 'h':
        joker_cards = [card for card in cards if DECK[card].is_joker]
        if joker_cards:
            lead_cards = joker_cards if lead is None else lead
            shape, _ = follow_pattern(joker_cards, components(lead_cards), len(lead_cards))
            kind_order, high = _matched_component(rank_groups(joker_cards), shape)
            return (2, tuple(-x for x in shape), kind_order, high)
    suited = [card for card in cards if card_suit(card) == suit]
    if not suited:
        return (0, (), 0, 0)
    lead_cards = suited if lead is None else lead
    shape, _ = follow_pattern(suited, components(lead_cards), len(lead_cards))
    kind_order, high = _matched_component(rank_groups(suited), shape)
    return (1, tuple(-x for x in shape), kind_order, high)


def follow_suggestions(hand: list[int], plays: list[dict]) -> list[list[int]]:
    lead = plays[0]['cards']
    suit = card_suit(lead[0])
    count = len(lead)
    suited = sorted_hand([card for card in hand if card_suit(card) == suit])
    if len(suited) < count:
        return []

    parts = components(lead)
    required, _ = follow_pattern(suited, parts, count)
    lead_shape, _ = follow_pattern(lead, parts, count)
    order_by_singles = required != lead_shape and count > 2 * sum(required)
    groups = rank_groups(suited)
    pair_ranks = [rank for rank, group in groups.items() if len(group) == 2]
    min_pairs = max(sum(required), count - len(groups))
    max_pairs = min(len(pair_ranks), count // 2)

    # Equal-rank copies make the same play, so enumerate by rank and multiplicity.
    options = []
    for pair_count in range(min_pairs, max_pairs + 1):
        for paired in combinations(pair_ranks, pair_count):
            pair_cards = [card for rank in paired for card in groups[rank]]
            if len(required) > 1 and follow_pattern(pair_cards, parts, count)[0] != required:
                continue
            other_ranks = [rank for rank in groups if rank not in paired]
            for singles in combinations(other_ranks, count - 2 * pair_count):
                cards = pair_cards + [groups[rank][0] for rank in singles]
                single_order = singles[::-1] if order_by_singles else ()
                options.append((single_order, strength(cards, suit, lead), cards))

    options.sort()
    highest = options[-1]
    if len(options) == 1:
        return [highest[2]]
    current_high = max(strength(play['cards'], suit, lead) for play in plays)
    first = options[0] if order_by_singles else next(
        (option for option in reversed(options) if option[1] < current_high), options[0],
    )
    return [first[2], highest[2], *(option[2] for option in options if option not in (first, highest))]


def trick_result(plays: list[dict]) -> tuple[int, int]:
    lead = plays[0]['cards']
    suit = card_suit(lead[0])
    winner = max(
        enumerate(plays), key=lambda item: (strength(item[1]['cards'], suit, lead), item[0]),
    )[1]['seat']
    return winner, sum(DECK[card].score for play in plays for card in play['cards'])
