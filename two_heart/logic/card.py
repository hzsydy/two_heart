from dataclasses import dataclass
from typing import List, Tuple, Union


@dataclass
class Card:
    # suit is ['h', 'hearts', 'd', 'diamonds', 's', 'spades', 'c', 'clubs']
    suit: str = 'h'
    # point here is 0 to 12: '23456789TJQKA'
    point: int = 0
    # joker: 0 - 2: "no", "small", "big"
    is_joker: int = 0

    @property
    def rank(self) -> int:
        return 14 + self.is_joker if self.is_joker else self.point + 2

    @property
    def game_suit(self) -> str:
        return 'h' if self.is_joker else self.suit

    @property
    def score(self) -> int:
        if self.is_joker:
            return 0
        if self.suit == 's' and self.rank == 12:
            return 13
        return int(self.suit == 'h')


def checkCardValid(card: Card) -> bool:
    return (
        card.suit in 'hdsc'
        and card.point >= 0
        and card.point <= 12
        and card.is_joker <= 2
        and card.is_joker >= 0
    )


# https://github.com/Tairraos/Poker.JS
# suit - ['h', 'hearts', 'd', 'diamonds', 's', 'spades', 'c', 'clubs']
#        'h', 'd', 's', 'c' are abbreviation
#        For joker, 'h' & 'd' means big joker, 's' & 'c' means little joker.
#        Default value is 'h'.
# point - Card point. Value is case insensitive and should be one of below:
#        ['A', 2, 3, 4, 5, 6, 7, 8, 9, 10, 'J', 'Q', 'K', 'O', 'JOKER']
#        'O'(letter O) is abbreviation of 'JOKER'
#        Default value is 'O'.
POKER_JS_LIST: List[Union[str, int]] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 'J', 'Q', 'K', 'A'
]


def toPokerJS(card: Card) -> Tuple[str, Union[str, int]]:
    assert checkCardValid(card)
    if card.is_joker == 0:
        return (card.suit, POKER_JS_LIST[card.point])
    elif card.is_joker == 1:
        return ('s', 'JOKER')
    elif card.is_joker == 2:
        return ('h', 'JOKER')
    else:
        raise
