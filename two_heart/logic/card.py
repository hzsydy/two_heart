from dataclasses import dataclass


@dataclass(frozen=True)
class Card:
    suit: str = 'h'
    point: int = 0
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

