from __future__ import annotations

from collections.abc import Iterable

from .game import (
    CLUB_TWO, DECK, SUITS, card_rank, card_suit, components, deck_for_seats, follow_hint,
    rank_groups, strength,
)


def pass_cards(hand: list[int]) -> list[int]:
    return sorted(hand, key=lambda card: (DECK[card].score == 13, card_rank(card)), reverse=True)[:3]


def lead_cards(
    hand: list[int], hearts_broken: bool, *, seat_count: int = 3,
    tricks: Iterable[list[dict]] = (),
) -> list[int]:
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
    unseen_points = {
        suit: sorted((DECK[card].score for card in cards if DECK[card].score), reverse=True)
        for suit, cards in unseen.items()
    }
    points_outside_hand = any(unseen_points.values())
    opponents = seat_count - 1
    by_suit = {suit: [card for card in hand if card_suit(card) == suit] for suit in SUITS}
    if not hearts_broken and any(by_suit[suit] for suit in SUITS if suit != 'h'):
        del by_suit['h']

    candidates = []
    for suited in by_suit.values():
        candidates.extend(group[:1] for group in rank_groups(suited).values())
        candidates.extend(list(part.cards) for part in components(suited) if part.kind != 'single')

    def preference(cards: list[int]) -> tuple:
        suit = card_suit(cards[0])
        count = len(cards)
        remaining = unseen[suit]
        followers = opponents - len(void_seats[suit])
        value = strength(cards, suit)
        if followers == 1 and len(remaining) <= count:
            can_be_beaten = strength(remaining, suit) >= value
        elif count == 1:
            can_be_beaten = followers > 0 and any(card_rank(card) >= value[-1] for card in remaining)
        else:
            can_be_beaten = followers > 0 and bool(remaining)

        # A joker discard can win, but the other player can usually choose to duck.
        follow_slots = min(len(remaining), followers * count)
        discard_slots = opponents * count - follow_slots
        off_suit_points = sorted((
            points for other in SUITS if other != suit for points in unseen_points[other]
        ), reverse=True)
        dump_points = sum(off_suit_points[:discard_slots])
        points = sum(DECK[card].score for card in cards)
        stuck_with_lead = not can_be_beaten and (points > 0 or points_outside_hand)
        risk = points
        if stuck_with_lead:
            risk += sum(unseen_points[suit][:follow_slots]) + dump_points
        return (stuck_with_lead, risk, dump_points, value, len(by_suit[suit]))

    return min(candidates, key=preference)


def play_cards(
    hand: list[int], plays: list[dict], *, first: bool, hearts_broken: bool, last: bool,
    seat_count: int = 3, tricks: Iterable[list[dict]] = (),
) -> list[int]:
    if not plays:
        if first:
            return [CLUB_TWO]
        return lead_cards(hand, hearts_broken, seat_count=seat_count, tricks=tricks)

    lead = plays[0]['cards']
    suit = card_suit(lead[0])
    if len(lead) == 1:
        suited = [card for card in hand if card_suit(card) == suit]
        candidates = [[card] for card in (suited or hand)]
    else:
        # Use the same follow planner as human hints, varying which loose cards fill the hand.
        priorities = (
            card_rank,
            lambda card: -card_rank(card),
            lambda card: (-DECK[card].score, -card_rank(card)),
            lambda card: (DECK[card].score, card_rank(card)),
        )
        candidates = [follow_hint(sorted(hand, key=priority), lead) for priority in priorities]

    winning = max(strength(play['cards'], suit) for play in plays)

    def preference(cards: list[int]) -> tuple:
        value = strength(cards, suit)
        points = sum(DECK[card].score for card in cards)
        if value < winning:
            return (0, -points, -sum(map(card_rank, cards)), value)
        return (1, points, tuple(-part for part in value) if last else value)

    return min(candidates, key=preference)
