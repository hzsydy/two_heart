import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from two_heart.logic.candidates import canonical_key, play_candidates
from two_heart.logic.computer import (
    BOT_ELOS, _policy_for_level, heuristic_pass_cards, heuristic_play_cards,
    pass_cards as computer_pass, play_cards as computer_play, sample_suit_hands, table_cards,
)
from two_heart.logic.game import (
    CLUB_TWO, DECK, SUITS, RuleError, card_rank, card_suit, components, deal_hands, deck_for_seats,
    follow_hint, follow_suggestions, trick_result, validate_follow, validate_lead,
)
from two_heart.logic.rl_policy import (
    LightweightRLPolicy, _avoid_avoidable_big_take, _avoid_last_seat_self_feed,
    _avoid_self_feed_discard, _prefer_lower_exposure_lead, _sample_opponent_hands,
)
from two_heart.rooms import Player, Room, Rooms
from two_heart.server import GameServer


def cards(suit, *ranks):
    picked = []
    for rank in ranks:
        picked.append(next(
            card for card in range(len(DECK))
            if (card_suit(card), card_rank(card)) == (suit, rank) and card not in picked
        ))
    return picked


class CandidateTests(unittest.TestCase):
    def test_tractor_leads_keep_full_run_and_highest_two_pairs(self):
        hand = cards('c', 3, 3, 4, 4, 5, 5, 6, 6)
        candidates = play_candidates(hand, [], first=False, hearts_broken=True)
        tractors = {canonical_key(action) for action in candidates if len(action) >= 4}
        self.assertEqual(tractors, {canonical_key(hand), canonical_key(cards('c', 5, 5, 6, 6))})

    def test_lead_budget_keeps_singles_and_pairs_across_suits(self):
        paired_ranks = (3, 4, 5, 7, 8, 9)
        hand = [
            *cards('s', *(rank for rank in paired_ranks for _ in range(2))),
            *cards('c', *(rank for rank in paired_ranks for _ in range(2))),
            *cards('d', *range(3, 14)),
        ]
        candidates = play_candidates(hand, [], first=False, hearts_broken=True)
        keys = {canonical_key(action) for action in candidates}
        self.assertEqual(len(candidates), 44)
        for card in hand:
            self.assertIn(canonical_key([card]), keys)
        for suit in ('s', 'c'):
            for rank in paired_ranks:
                self.assertIn(canonical_key(cards(suit, rank, rank)), keys)

    def test_short_follow_enumerates_small_discard_sets(self):
        lead = cards('c', 7, 7, 8, 8)
        suited, off = cards('c', 10, 11), cards('h', 15, 16) + cards('d', 14, 2, 3)
        candidates = play_candidates(suited + off, [{'seat': 0, 'cards': lead}], first=False, hearts_broken=True)
        keys = {canonical_key(action) for action in candidates}
        self.assertEqual(keys, {canonical_key(suited + list(picked)) for picked in combinations(off, 2)})

    def test_large_discard_set_can_use_either_joker_on_its_own(self):
        lead = cards('c', 7, 7)
        small, big = cards('h', 15, 16)
        hand = [small, big] + cards('h', 2, 3, 4) + cards('s', 3, 4, 5, 12) + cards('d', 6, 14)
        plays = [{'seat': 0, 'cards': lead}, {'seat': 1, 'cards': cards('h', 16, 16)[1:] + cards('d', 7)}]
        candidates = play_candidates(hand, plays, first=False, hearts_broken=True)
        keys = {canonical_key(action) for action in candidates}
        self.assertIn(canonical_key([big] + cards('d', 14)), keys)
        self.assertIn(canonical_key([small] + cards('s', 12)), keys)
        for action in candidates:
            self.assertLessEqual(set(action), set(hand))
            validate_follow(hand, action, lead)


class SearchTests(unittest.TestCase):
    def test_policy_replaces_a_last_seat_scoring_discard_while_keeping_the_winner(self):
        policy = LightweightRLPolicy(use_search=False)
        ace = cards('s', 14)
        heart = cards('h', 13)
        diamond = cards('d', 14)
        plays = [{'seat': 0, 'cards': cards('s', 2, 5)}, {'seat': 1, 'cards': cards('s', 7, 8)}]
        with patch.object(policy, '_play_scores', return_value=[10, 0]):
            action = policy.select_play(
                hand=ace + heart + diamond, plays=plays, first=False, hearts_broken=True,
                seat=2, tricks=[], round_scores=[12, 9, 4],
            )
        self.assertEqual(set(action), set(ace + diamond))

    def test_last_seat_keeps_points_that_block_an_opponents_moon(self):
        plays = [{'seat': 0, 'cards': cards('c', 2, 3)}, {'seat': 1, 'cards': cards('h', 4, 5)}]
        chosen = cards('c', 14) + cards('h', 13)
        alternative = cards('c', 14) + cards('d', 14)
        actual = _avoid_last_seat_self_feed(chosen, [chosen, alternative], plays, [47, 0, 0], 2)
        self.assertEqual(actual, chosen)

    def test_void_throw_is_compared_to_a_single_with_less_opponent_discard_capacity(self):
        chosen = cards('c', 5, 6, 9, 13)
        single = cards('c', 9)
        left = cards('h', 7, 10) + cards('d', 12, 14)
        right = cards('s', 3, 4) + cards('d', 4, 10)
        worlds = [{1: left, 2: right}, {1: right, 2: left}]
        self.assertEqual(_prefer_lower_exposure_lead(chosen, [single], worlds, 0, 3), single)
        no_points = [{1: cards('s', 2, 5, 6, 7), 2: right}]
        self.assertEqual(_prefer_lower_exposure_lead(chosen, [single], no_points, 0, 3), chosen)

    def test_queen_pair_lead_compares_risk_even_if_most_samples_dump_it(self):
        queens = cards('s', 12, 12)
        single = cards('c', 3)
        paired = {1: cards('s', 4, 4) + cards('c', 5), 2: cards('s', 6, 6) + cards('c', 7)}
        unpaired = {1: cards('s', 4, 6) + cards('c', 5), 2: paired[2]}
        compare = dict(seat=0, seat_count=3, protect_queen_pair=True)
        self.assertEqual(_prefer_lower_exposure_lead(queens, [single], [paired, unpaired, unpaired], **compare), single)
        self.assertEqual(_prefer_lower_exposure_lead(queens, [single], [unpaired], **compare), queens)

    def test_sampled_hands_respect_voids_even_when_greedy_assignment_can_fail(self):
        unseen = {suit: cards(suit, 4) for suit in SUITS}
        voids = [set(), {'h', 'd'}, {'s', 'd'}, {'h', 'c'}, {'s', 'c'}]
        worlds = _sample_opponent_hands(
            seat=0, seat_count=5, hand_len=1, plays=[], unseen_by_suit=unseen,
            void_by_seat=voids, passed_cards=None, pass_offset=1, num_samples=30,
        )
        self.assertEqual(len(worlds), 30)
        for hands in worlds:
            self.assertCountEqual([c for hand in hands.values() for c in hand], sum(unseen.values(), []))
            for seat, hand in hands.items():
                self.assertEqual(len(hand), 1)
                self.assertNotIn(card_suit(hand[0]), voids[seat])

    def test_sampled_hands_keep_known_pass_and_current_trick_hand_sizes(self):
        unseen = {suit: cards(suit, 4) for suit in SUITS}
        passed = unseen['s'] + cards('c', 2)
        worlds = _sample_opponent_hands(
            seat=0, seat_count=4, hand_len=2,
            plays=[{'seat': 2, 'cards': cards('c', 2)}, {'seat': 3, 'cards': cards('c', 3)}],
            unseen_by_suit=unseen, void_by_seat=[set(), set(), {'s'}, {'s'}],
            passed_cards=passed, pass_offset=1, num_samples=10,
        )
        self.assertEqual(len(worlds), 10)
        for hands in worlds:
            self.assertEqual([len(hands[seat]) for seat in (1, 2, 3)], [2, 1, 1])
            self.assertIn(passed[0], hands[1])
            self.assertNotIn(passed[1], hands[1])

    def test_non_last_self_feed_replaces_points_on_high_win_prob_and_uses_hand_fallback(self):
        plays = [{'seat': 0, 'cards': cards('c', 7, 7)}]
        chosen = cards('c', 14) + cards('h', 12)
        alt_high = cards('c', 14) + cards('d', 14)
        alt_low = cards('c', 14) + cards('d', 3)
        # Picks lower-point option with higher policy logit when win_prob is high
        actual = _avoid_self_feed_discard(
            chosen, [chosen, alt_low, alt_high], plays, [10, 5, 3, 2], 1,
            logits=[10.0, 1.0, 5.0], win_prob=0.75,
        )
        self.assertEqual(actual, alt_high)
        # Keeps heart dump when win_prob is very low
        kept = _avoid_self_feed_discard(
            chosen, [chosen, alt_high], plays, [10, 5, 3, 2], 1,
            logits=[10.0, 5.0], win_prob=0.10,
        )
        self.assertEqual(kept, chosen)
        # Protects against gambling ♠Q onto own winning play even at 20% win prob
        sq_chosen = cards('c', 14) + cards('s', 12)
        sq_fixed = _avoid_self_feed_discard(
            sq_chosen, [sq_chosen, alt_high], plays, [10, 5, 3, 2], 1,
            logits=[10.0, 5.0], win_prob=0.20,
        )
        self.assertEqual(sq_fixed, alt_high)
        # Hand fallback works even if candidate truncation excluded the 0-pt discard
        hand = cards('c', 14) + cards('h', 12) + cards('d', 14) + cards('d', 3)
        fallback = _avoid_self_feed_discard(
            chosen, [chosen], plays, [10, 5, 3, 2], 1, hand=hand, win_prob=0.80,
        )
        self.assertEqual(set(fallback), set(cards('c', 14) + cards('d', 14)))
        validate_follow(hand, fallback, plays[0]['cards'])

    def test_avoid_big_take_stops_duckable_joker_trump_but_allows_forced_win_joker_shed(self):
        # Void on ♠Q trick: trumping with BJ when a duck exists must switch to duck
        plays = [{'seat': 0, 'cards': cards('s', 12)}]
        bj = cards('h', 16)
        duck = cards('d', 14)
        fixed = _avoid_avoidable_big_take(
            bj, [bj, duck], plays, [5, 4, 3], 1, 3, logits=[10.0, 2.0],
        )
        self.assertEqual(fixed, duck)
        # Forced-win short follow against tractor (♠3♠5♠6 already beats ♠J♠J♠Q♠Q♠K♠K):
        # no legal duck exists, so shedding BJ + ♣A♣A instead of ♥Q♥Q♥K is kept!
        tractor_plays = [{'seat': 0, 'cards': cards('s', 11, 11, 12, 12, 13, 13)}]
        smart_bj = cards('s', 3, 5, 6) + cards('h', 16) + cards('c', 14, 14)
        heart_alt = cards('s', 3, 5, 6) + cards('h', 12, 12, 13)
        kept = _avoid_avoidable_big_take(
            smart_bj, [smart_bj, heart_alt], tractor_plays, [5, 4, 3], 2, 3, logits=[10.0, 2.0],
        )
        self.assertEqual(kept, smart_bj)

    def test_single_queen_lead_switches_away_when_no_higher_spade_can_beat_it(self):
        sq = cards('s', 12)
        safe = cards('c', 4)
        worlds = [
            {1: cards('s', 3, 5) + cards('c', 9), 2: cards('s', 6, 7) + cards('c', 10)},
            {1: cards('s', 4, 8) + cards('c', 11), 2: cards('s', 9, 10) + cards('c', 8)},
        ]
        chosen = _prefer_lower_exposure_lead(
            sq, [safe], worlds, seat=0, seat_count=3, protect_single_queen=True,
        )
        self.assertEqual(chosen, safe)


class RulesTests(unittest.TestCase):
    def test_deals_keep_one_club_two_and_all_score_cards(self):
        for seats, count in enumerate((35, 26, 21, 17, 15), start=3):
            with self.subTest(seats=seats):
                hands = deal_hands(seats)
                dealt = [card for hand in hands for card in hand]
                self.assertEqual([len(hand) for hand in hands], [count] * seats)
                self.assertEqual(len(set(dealt)), len(dealt))
                self.assertEqual([card for card in dealt if card in cards('c', 2, 2)], [CLUB_TWO])
                self.assertEqual(sum(DECK[card].score for card in dealt), 52)

    def test_same_rank_goes_to_later_player_and_discarded_joker_wins(self):
        queen, other_queen = cards('s', 12, 12)
        plays = [
            {'seat': 0, 'cards': cards('s', 11)},
            {'seat': 1, 'cards': [queen]},
            {'seat': 2, 'cards': [other_queen]},
            {'seat': 3, 'cards': cards('h', 14)},
        ]
        self.assertEqual(trick_result(plays), (2, 27))
        plays[-1]['cards'] = cards('h', 15)
        self.assertEqual(trick_result(plays), (3, 26))

    def test_joker_pair_is_smaller_than_single_joker_on_pair_and_tractor_leads(self):
        # Following a pair: joker pair still beats suited plays, but pair < loose single joker.
        plays = [
            {'seat': 0, 'cards': cards('s', 3, 3)},
            {'seat': 1, 'cards': cards('s', 4, 5)},
            {'seat': 2, 'cards': cards('h', 16, 16)},
        ]
        self.assertEqual(trick_result(plays), (2, 0))

        # Big joker pair < single small joker even when big joker pair plays later.
        plays = [
            {'seat': 0, 'cards': cards('s', 3, 3)},
            {'seat': 1, 'cards': cards('s', 5) + cards('h', 15)},
            {'seat': 2, 'cards': cards('h', 16, 16)},
        ]
        self.assertEqual(trick_result(plays), (1, 0))

        # Small joker pair < big joker pair.
        plays = [
            {'seat': 0, 'cards': cards('s', 3, 3)},
            {'seat': 1, 'cards': cards('h', 16, 16)},
            {'seat': 2, 'cards': cards('h', 15, 15)},
        ]
        self.assertEqual(trick_result(plays), (1, 0))

        # On a singles throw (no pairs in lead), joker pair does NOT get pair reduction.
        plays = [
            {'seat': 0, 'cards': cards('s', 2, 3)},
            {'seat': 1, 'cards': cards('d', 4) + cards('h', 15)},
            {'seat': 2, 'cards': cards('h', 16, 16)},
        ]
        self.assertEqual(trick_result(plays), (2, 0))

        # On a tractor lead, joker tractor < joker pair < single joker.
        plays = [
            {'seat': 0, 'cards': cards('s', 3, 3, 4, 4)},
            {'seat': 1, 'cards': cards('h', 16, 16) + cards('d', 5, 6)},
            {'seat': 2, 'cards': cards('h', 15, 15, 16, 16)},
        ]
        self.assertEqual(trick_result(plays), (1, 0))

        # Heart joker tractors: ♥AA+小王小王 and 小王小王+大王大王 are single tractor components.
        self.assertEqual([part.kind for part in components(cards('h', 15, 15, 16, 16))], ['tractor'])
        self.assertEqual([part.kind for part in components(cards('h', 14, 14, 15, 15))], ['tractor'])

    def test_single_beats_pair_and_tractor_even_with_a_discard(self):
        plays = [
            {'seat': 0, 'cards': cards('s', 14, 14)},
            {'seat': 1, 'cards': cards('s', 12, 12)},
            {'seat': 2, 'cards': cards('s', 3, 4)},
            {'seat': 3, 'cards': cards('s', 5) + cards('h', 2)},
            {'seat': 4, 'cards': cards('h', 14, 13)},
        ]
        self.assertEqual(trick_result(plays), (3, 29))

    def test_matching_a_lead_pair_is_smaller_than_having_no_pair(self):
        # Lead has a pair/tractor: 4599s (1 pair) < 34s56d (0 pairs).
        for lead in (cards('s', 2, 2, 3, 3), cards('s', 2, 2, 6, 6), cards('s', 2, 2, 7, 8)):
            with self.subTest(lead=lead):
                plays = [
                    {'seat': 0, 'cards': lead},
                    {'seat': 1, 'cards': cards('s', 4, 5, 9, 9)},
                    {'seat': 2, 'cards': cards('s', 3, 4) + cards('d', 5, 6)},
                ]
                self.assertEqual(trick_result(plays), (2, 0))

        # 3-card lead with a pair: both 499s and 599s are smaller than 4s/5s without a pair.
        for pair_play in (cards('s', 4, 9, 9), cards('s', 5, 9, 9)):
            for single_rank in (4, 5):
                with self.subTest(pair_play=pair_play, single_rank=single_rank):
                    plays = [
                        {'seat': 0, 'cards': cards('s', 2, 3, 3)},
                        {'seat': 1, 'cards': pair_play},
                        {'seat': 2, 'cards': cards('s', single_rank) + cards('d', 6, 7)},
                    ]
                    self.assertEqual(trick_result(plays), (2, 0))

    def test_singles_throw_forces_paired_follows_to_compare_as_singles(self):
        # 2-single throw: club 4,5 vs discard SQ SQ vs club K,K -> club K,K wins (+26).
        plays = [
            {'seat': 0, 'cards': cards('c', 4, 5)},
            {'seat': 1, 'cards': cards('s', 12, 12)},
            {'seat': 2, 'cards': cards('c', 13, 13)},
        ]
        self.assertEqual(trick_result(plays), (2, 26))

        # 3-single throw: 234s vs 566s vs 7s+discards -> 7s wins; 588s beats 7s.
        plays = [
            {'seat': 0, 'cards': cards('s', 2, 3, 4)},
            {'seat': 1, 'cards': cards('s', 5, 6, 6)},
            {'seat': 2, 'cards': cards('s', 7) + cards('d', 5, 6)},
        ]
        self.assertEqual(trick_result(plays), (2, 0))
        plays[1]['cards'] = cards('s', 5, 8, 8)
        self.assertEqual(trick_result(plays), (1, 0))

    def test_same_matched_shape_compares_singles_then_matched_components(self):
        # Same matched shape (1 pair): loose K beats loose 5 even though 88 < 99.
        plays = [
            {'seat': 0, 'cards': cards('s', 2, 2, 3, 3)},
            {'seat': 1, 'cards': cards('s', 4, 13, 8, 8)},
            {'seat': 2, 'cards': cards('s', 4, 5, 9, 9)},
        ]
        self.assertEqual(trick_result(plays), (1, 0))

        # Same matched shape (1 pair): pair + singles (2799s) beats pair alone (QQs),
        # and no-pair single (7s) beats both.
        lead = cards('s', 3, 3, 4, 4, 6, 6)
        bob = cards('s', 12, 12) + cards('h', 9, 8, 7, 6)
        david = cards('s', 2, 7, 9, 9) + cards('d', 14, 13)
        emilia = cards('s', 10, 10, 11, 11) + cards('h', 9, 8)
        caterina = cards('s', 7) + cards('d', 14, 13, 12, 11, 9)
        self.assertEqual(trick_result([
            {'seat': 0, 'cards': lead},
            {'seat': 1, 'cards': bob},
            {'seat': 2, 'cards': david},
            {'seat': 3, 'cards': emilia},
        ]), (2, 32))
        self.assertEqual(trick_result([
            {'seat': 0, 'cards': lead},
            {'seat': 1, 'cards': bob},
            {'seat': 2, 'cards': caterina},
            {'seat': 3, 'cards': david},
            {'seat': 4, 'cards': emilia},
        ]), (2, 32))

        # 3-tractor following a (2-tractor + pair) throw is evaluated as (2-tractor + pair).
        self.assertEqual(trick_result([
            {'seat': 0, 'cards': lead},
            {'seat': 1, 'cards': cards('s', 7, 7, 8, 8, 9, 9)},
        ]), (1, 0))

        # On a 2-tractor lead: 2 pairs (6688) < 1 pair + singles (4599).
        self.assertEqual(trick_result([
            {'seat': 0, 'cards': cards('s', 2, 2, 3, 3)},
            {'seat': 1, 'cards': cards('s', 6, 6, 8, 8)},
            {'seat': 2, 'cards': cards('s', 4, 5, 9, 9)},
        ]), (2, 0))

        # On a (1 pair + 2 singles) lead: extra pair in 6688 leaves 6 as single (> 5 in 4599).
        self.assertEqual(trick_result([
            {'seat': 0, 'cards': cards('s', 2, 2, 3, 4)},
            {'seat': 1, 'cards': cards('s', 6, 6, 8, 8)},
            {'seat': 2, 'cards': cards('s', 4, 5, 9, 9)},
        ]), (1, 0))

    def test_follow_requires_suit_and_available_shape(self):
        lead = cards('s', 3, 3, 4, 4, 6, 6)
        tractor = cards('s', 9, 9, 10, 10)
        pair = cards('s', 12, 12)
        others = cards('s', 5, 14) + cards('h', 2)
        hand = tractor + pair + others
        self.assertEqual(set(follow_hint(hand, lead)), set(tractor + pair))
        validate_follow(hand, tractor + pair, lead)
        with self.assertRaisesRegex(RuleError, '优先跟出首家'):
            validate_follow(hand, tractor + [pair[0], others[-1]], lead)
        with self.assertRaisesRegex(RuleError, '拖拉机和对子'):
            validate_follow(hand, tractor + others[:2], lead)

    def test_follower_can_split_a_long_tractor_to_fill_other_components(self):
        lead = cards('s', 3, 3, 4, 4, 6, 6)
        tractor = cards('s', 8, 8, 9, 9, 10, 10)
        self.assertEqual(set(follow_hint(tractor + cards('s', 14), lead)), set(tractor))
        validate_follow(tractor + cards('s', 14), tractor, lead)

    def test_two_pair_tractor_requires_two_separate_pairs_when_no_tractor_is_available(self):
        lead = cards('s', 3, 3, 4, 4)
        pairs = cards('s', 8, 8, 10, 10)
        singles = cards('s', 5, 6)
        room = Room('AAAAAA', [
            Player('甲', hand=lead), Player('乙', hand=singles + pairs), Player('丙'),
        ], 200, phase='play', turn=0, trick_number=2)
        room.play(0, lead, room.revision)

        hint = room.view(1)['hint']
        self.assertCountEqual(hint, pairs)
        with self.assertRaisesRegex(RuleError, '拖拉机和对子'):
            room.play(1, singles + pairs[:2], room.revision)
        room.play(1, hint, room.revision)

    def test_follow_incomplete_tractor_uses_a_shorter_tractor_and_a_pair(self):
        lead = cards('s', 3, 3, 4, 4, 5, 5)
        tractor = cards('s', 10, 10, 11, 11)
        pair = cards('s', 7, 7)
        singles = cards('s', 6, 8, 12, 14)
        hand = singles + pair + tractor

        self.assertCountEqual(follow_hint(hand, lead), tractor + pair)
        validate_follow(hand, tractor + pair, lead)
        with self.assertRaisesRegex(RuleError, '拖拉机和对子'):
            validate_follow(hand, tractor + singles[:2], lead)

    def test_single_suggestions_use_the_current_high_card_and_skip_equal_ranks(self):
        hand = cards('s', 3, 9, 9, 14) + cards('s', 11, 11)[1:]
        plays = [{'cards': cards('s', rank)} for rank in (5, 11)]

        options = follow_suggestions(hand, plays)

        self.assertEqual([card_rank(option[0]) for option in options], [9, 14, 3, 11])

    def test_pair_suggestions_cycle_through_all_legal_pairs(self):
        lead = cards('s', 9, 9)
        hand = cards('s', 4, 4, 7, 7, 10, 10, 12, 12, 14)

        options = follow_suggestions(hand, [{'cards': lead}])

        self.assertEqual([list(map(card_rank, option)) for option in options],
                         [[7, 7], [12, 12], [4, 4], [10, 10]])

    def test_incomplete_pattern_suggestions_choose_lowest_then_highest_singles(self):
        pair = cards('s', 9, 9)
        tractor = cards('s', 8, 8, 9, 9)
        singles = cards('s', 3, 5, 6, 7, 10, 12, 14)
        fallback_pair = cards('s', 11, 11)
        cases = (
            (pair, singles, singles[:2], singles[-2:]),
            (tractor, singles, singles[:4], singles[-4:]),
            (tractor, singles + fallback_pair, fallback_pair + singles[:2], fallback_pair + singles[-2:]),
        )
        for lead, hand, low, high in cases:
            with self.subTest(lead=lead, hand=hand):
                options = follow_suggestions(hand, [{'cards': lead}])
                self.assertEqual(options[:2], [low, high])
                self.assertEqual(len(options), len({frozenset(option) for option in options}))
                for option in options:
                    validate_follow(hand, option, lead)

    def test_opening_card_and_hearts(self):
        hearts = cards('h', 2, 15)
        with self.assertRaisesRegex(RuleError, '红心未破'):
            validate_lead(hearts + [CLUB_TWO], hearts, False, False)
        with self.assertRaisesRegex(RuleError, '首墩'):
            validate_lead(hearts + [CLUB_TWO], hearts, True, True)
        validate_lead(hearts, hearts, False, False)

    def test_first_trick_forbids_scoring_discards_unless_all_cards_score(self):
        lead = [CLUB_TWO]
        sq = cards('s', 12)
        heart = cards('h', 14)
        diamond = cards('d', 5)
        joker = cards('h', 15)
        mixed_hand = sq + heart + diamond + joker

        with self.assertRaises(RuleError) as ctx:
            validate_follow(mixed_hand, sq, lead, first=True)
        self.assertEqual(ctx.exception.code, 'firstTrickPoints')
        with self.assertRaises(RuleError) as ctx:
            validate_follow(mixed_hand, heart, lead, first=True)
        self.assertEqual(ctx.exception.code, 'firstTrickPoints')

        # 0-point discards (including Jokers) are legal on trick 1.
        validate_follow(mixed_hand, diamond, lead, first=True)
        validate_follow(mixed_hand, joker, lead, first=True)
        # Same discard is legal on trick 2+.
        validate_follow(mixed_hand, sq, lead, first=False)

        # Fallback: hand containing only point cards may still play them on trick 1.
        all_points = sq + heart
        validate_follow(all_points, sq, lead, first=True)

        # Hints, candidates, and heuristic AI all respect trick-1 point restriction.
        self.assertEqual(DECK[follow_hint(mixed_hand, lead, first=True)[0]].score, 0)
        plays = [{'seat': 0, 'cards': lead}]
        cands = play_candidates(mixed_hand, plays, first=True, hearts_broken=False)
        self.assertTrue(all(DECK[c[0]].score == 0 for c in cands))
        self.assertEqual(len(cands), 2)
        bot_move = computer_play(
            mixed_hand, plays, first=True, hearts_broken=False, last=False, level='easy',
        )
        self.assertEqual(DECK[bot_move[0]].score, 0)

        # Room.play enforces firstTrickPoints on trick_number == 1.
        room = Room(
            'AAAAAA',
            [
                Player('甲', hand=[CLUB_TWO] + cards('c', 5)),
                Player('乙', hand=mixed_hand),
                Player('丙', hand=cards('c', 6, 7)),
            ],
            200,
            phase='play',
            round=1,
            trick_number=1,
            turn=0,
        )
        room.play(0, [CLUB_TWO], room.revision)
        with self.assertRaises(RuleError) as ctx:
            room.play(1, sq, room.revision)
        self.assertEqual(ctx.exception.code, 'firstTrickPoints')
        room.play(1, diamond, room.revision)
        room.play(2, cards('c', 6), room.revision)
        self.assertEqual(room.trick_number, 2)

    def test_failed_throw_hides_challenger_and_retains_other_cards(self):
        throw = cards('s', 3, 3, 4, 4, 6, 6)
        smaller = cards('s', 5, 5)
        room = Room(
            'AAAAAA', [Player('甲', hand=throw), Player('乙', hand=smaller), Player('丙')],
            200, phase='play', turn=0, trick_number=2,
        )
        room.play(0, throw, room.revision)
        forced = room.plays[0]['cards']
        self.assertEqual(list(map(card_rank, forced)), [6])
        self.assertEqual(set(room.players[0].hand) | set(forced), set(throw))
        self.assertEqual(set(room.challenge), {'seat', 'forced', 'penalty'})
        view_challenge = room.view(0)['challenge']
        self.assertEqual(set(view_challenge), {'seat', 'forced', 'penalty'})
        self.assertEqual(view_challenge['seat'], 0)
        self.assertEqual(view_challenge['forced']['rank'], 6)
        self.assertEqual(room.players[0].penalty, 0)
        self.assertEqual(view_challenge['penalty'], 0)

    def test_failed_throw_penalty_does_not_trigger_early_end_or_moon(self):
        throw = cards('s', 3, 3, 6, 6)
        smaller = cards('s', 5, 5)
        room = Room(
            'AAAAAA',
            [
                Player('甲', hand=throw + cards('c', 3), score=47),
                Player('乙', hand=smaller + cards('d', 4, 5, 6), score=2),
                Player('丙', hand=cards('h', 2, 3, 4) + cards('c', 7, 8), score=0),
            ],
            200,
            throw_penalty=3,
            phase='play',
            round=1,
            turn=0,
            trick_number=10,
        )
        room.play(0, throw, room.revision)
        self.assertEqual(room.players[0].penalty, 3)
        self.assertEqual(room.view(0)['players'][0]['score'], 50)
        self.assertEqual(room.view(0)['challenge']['penalty'], 3)
        # Complete this 0-point trick: card points are 49 (not 52), so round must NOT end early.
        room.play(1, cards('s', 5), room.revision)
        room.play(2, cards('c', 7), room.revision)
        self.assertEqual(room.phase, 'play')
        # Even though score + penalty == 50, card points == 47, so finishing must NOT shoot the moon.
        room.finish_round()
        self.assertIsNone(room.shooter)
        self.assertEqual([player.added for player in room.players], [50, 2, 0])
        self.assertEqual([player.total for player in room.players], [50, 2, 0])
        # Starting the next deal clears round penalty.
        room.start(0, 200)
        self.assertEqual([player.penalty for player in room.players], [0, 0, 0])

    def test_shooting_and_reaching_the_limit(self):
        room = Room(
            'AAAAAA', [Player('甲', score=50), Player('乙', score=2, total=148), Player('丙')],
            200,
        )
        room.finish_round()
        self.assertEqual(room.shooter, 0)
        self.assertEqual([player.total for player in room.players], [0, 200, 52])
        self.assertEqual(room.phase, 'match_end')

    def test_round_finishes_early_when_all_52_points_are_scored(self):
        room = Room('AAAAAA', [
            Player('甲', hand=cards('s', 14, 3), score=37),
            Player('乙', hand=cards('s', 12, 4), score=1),
            Player('丙', hand=cards('h', 2) + cards('c', 5), score=0),
        ], 200, phase='play', round=1, trick_number=10, turn=0)
        room.play(0, cards('s', 14), room.revision)
        room.play(1, cards('s', 12), room.revision)
        room.play(2, cards('h', 2), room.revision)
        self.assertEqual(room.phase, 'round_end')
        self.assertTrue(room.early_end)
        self.assertEqual(room.shooter, 0)
        self.assertEqual([player.added for player in room.players], [0, 52, 52])
        self.assertTrue(all(not player.hand for player in room.players))
        self.assertTrue(room.view(0)['earlyEnd'])

    def test_autoplay_is_cleared_at_settlement(self):
        for limit, phase in ((9999, 'round_end'), (1, 'match_end')):
            with self.subTest(phase=phase):
                room = Room('AAAAAA', [
                    Player('甲', hand=cards('c', 3), autoplay=True),
                    Player('乙', hand=cards('c', 4), autoplay=True),
                    Player('电脑 1', hand=cards('h', 2), computer_number=1),
                ], limit, phase='play', round=1, trick_number=2, turn=0)
                for _ in room.players:
                    room.advance_computer()

                view = room.view(0)
                self.assertEqual(view['phase'], phase)
                self.assertEqual([player['autoplay'] for player in view['players']], [False] * 3)
                room.start(0, 9999)
                room.advance_computer()
                self.assertEqual([player['passed'] for player in room.view(0)['players']], [False, False, True])

    def test_rotation_and_full_deals_for_every_table_size(self):
        for seats in range(3, 8):
            room = Room('AAAAAA', [Player(str(seat)) for seat in range(seats)], 9999, capacity=seats)
            offsets = list(range(1, seats))
            for number, offset in enumerate(offsets * 2, start=1):
                with self.subTest(seats=seats, number=number):
                    room.start(0, 9999)
                    self.assertEqual((room.round, room.pass_offset), (number, offset))
                    self.assertEqual(room.view(0)['passOffset'], offset)
                    self.assertEqual(room.phase, 'pass')
                    outgoing = [player.hand[:3] for player in room.players]
                    holder = next(seat for seat, player in enumerate(room.players) if CLUB_TWO in player.hand)
                    if CLUB_TWO not in outgoing[holder]:
                        outgoing[holder] = [CLUB_TWO, *outgoing[holder][:2]]
                    for seat, hand in enumerate(outgoing):
                        room.submit_pass(seat, hand)
                    self.assertEqual(room.phase, 'play')
                    opening, = room.plays
                    self.assertEqual(opening['seat'], (holder + offset) % seats)
                    self.assertEqual(opening['cards'], [CLUB_TWO])
                    self.assertEqual(room.turn, (opening['seat'] + 1) % seats)
                    self.assertTrue(all(CLUB_TWO not in player.hand for player in room.players))
                    for seat, player in enumerate(room.players):
                        source = (seat - offset) % seats
                        self.assertEqual(room.receive_from(seat), source)
                        self.assertTrue((set(outgoing[source]) - {CLUB_TWO}).issubset(player.hand))
                    while room.phase == 'play':
                        room.play(room.turn, room.hint(room.turn), room.revision)
                    self.assertEqual(room.phase, 'round_end')
                    self.assertTrue(all(not player.hand for player in room.players))
                    self.assertEqual(sum(player.score for player in room.players), 52)

    def test_computer_passes_two_low_clubs_to_create_a_void(self):
        clubs = cards('c', 3, 4)
        spades = cards('s', 4, 8, 12, 13, 14)
        hand = clubs + spades + cards('h', 3, 5, 7, 11, 16) + cards('d', 3, 5, 7, 12, 14)
        self.assertCountEqual(computer_pass(hand), clubs + [spades[2]])

    def test_computer_shortens_a_suit_and_keeps_its_lowest_card(self):
        low_club, *high_clubs = cards('c', 3, 5, 8, 13)
        hand = [low_club, *high_clubs] + cards('s', 4, 8, 9, 11, 13, 14)
        hand += cards('h', 3, 5, 7, 11, 16) + cards('d', 3, 5, 7, 9, 12, 14)
        self.assertCountEqual(computer_pass(hand), high_clubs)

    def test_computer_places_unplayed_passed_cards_with_the_recipient(self):
        played = cards('c', 7)[0]
        low_diamond, high_diamond = cards('d', 3, 13)
        heart = cards('h', 5)
        trick = [
            {'seat': 0, 'cards': cards('c', 5)},
            {'seat': 1, 'cards': cards('c', 6)},
            {'seat': 2, 'cards': [played]},
        ]
        _, _, passed = table_cards([], [trick], 3, (2, [played, high_diamond, *heart]))
        self.assertEqual(passed, (2, [high_diamond, *heart]))
        self.assertEqual(sample_suit_hands(
            [low_diamond, high_diamond], {1: 1, 2: 2}, passed=passed,
        ), [[[low_diamond], [high_diamond]]])

    def test_computer_discards_a_queen_under_the_king(self):
        queen, ace = cards('s', 12, 14)
        self.assertEqual(computer_play(
            [ace, queen, *cards('h', 2)], [{'seat': 0, 'cards': cards('s', 13)}],
            first=False, hearts_broken=False, last=True,
        ), [queen])

    def test_computer_leads_low_heart_instead_of_a_big_joker(self):
        low_heart, joker = cards('h', 2, 16)
        self.assertEqual(computer_play(
            [low_heart, joker], [], first=False, hearts_broken=True, last=False,
        ), [low_heart])

    def test_computer_leads_low_single_instead_of_a_high_pair(self):
        diamond = cards('d', 3)
        self.assertEqual(computer_play(
            cards('c', 14, 14) + diamond, [], first=False, hearts_broken=True, last=False,
        ), diamond)

    def test_computer_follows_low_to_leave_room_for_a_later_heart(self):
        low_heart, joker = cards('h', 5, 16)
        lead = cards('h', 2)
        still_unseen = cards('h', 11, 13, 14)
        played_hearts = [
            card for card in range(len(DECK))
            if card_suit(card) == 'h' and card not in [low_heart, joker, *lead, *still_unseen]
        ]
        tricks = [
            [{'seat': seat, 'cards': [card]} for seat, card in enumerate(played_hearts[i:i + 3])]
            for i in range(0, len(played_hearts), 3)
        ]
        self.assertEqual(computer_play(
            [low_heart, joker], [{'seat': 0, 'cards': lead}],
            first=False, hearts_broken=True, last=False, tricks=tricks,
        ), [low_heart])

    def test_computer_leads_another_suit_after_both_opponents_discard(self):
        ace, low_club = cards('c', 14, 3)
        diamond = cards('d', 7)
        spade, queen = cards('s', 2, 12)
        low_heart, high_heart = cards('h', 2, 14)
        room = Room('AAAAAA', [
            Player('电脑', hand=[ace, low_club, *diamond], computer_number=1),
            Player('甲', hand=[spade, queen, *cards('d', 9)]),
            Player('乙', hand=[low_heart, high_heart, *cards('d', 10)]),
        ], 200, phase='play', turn=0, round=1, trick_number=2)
        room.play(0, [ace], room.revision)
        room.play(1, [spade], room.revision)
        room.play(2, [low_heart], room.revision)

        room.advance_computer()

        self.assertEqual(room.plays, [{'seat': 0, 'cards': diamond}])

    def test_computer_counts_suit_exhaustion_even_when_everyone_followed(self):
        low_club = cards('c', 3)
        diamond = cards('d', 7)
        removed = cards('c', 2, 2)[1]
        played_clubs = [
            card for card in range(len(DECK))
            if card_suit(card) == 'c' and card not in low_club and card != removed
        ]
        tricks = [
            [{'seat': seat, 'cards': [card]} for seat, card in enumerate(played_clubs[i:i + 3])]
            for i in range(0, len(played_clubs), 3)
        ]
        self.assertEqual(computer_play(
            low_club + diamond, [], first=False, hearts_broken=False, last=False, tricks=tricks,
        ), diamond)

    def test_easy_and_medium_bot_tier_behavior_and_no_throws(self):
        # Medium uses the classic heuristic (no RL policy); only Hard loads RL weights.
        self.assertIsNone(_policy_for_level('easy'))
        self.assertIsNone(_policy_for_level('medium'))
        self.assertEqual(BOT_ELOS['easy'], 1200)
        self.assertLess(BOT_ELOS['easy'], BOT_ELOS['medium'])
        self.assertLess(BOT_ELOS['medium'], BOT_ELOS['hard'])

        # Passing: Medium cuts short low clubs to create a void; Easy simply dumps ♠Q and highest ranks.
        clubs = cards('c', 3, 4)
        spades = cards('s', 4, 8, 12, 13, 14)
        hearts = cards('h', 3, 5, 7, 11, 16)
        diamonds = cards('d', 3, 5, 7, 12, 14)
        hand = clubs + spades + hearts + diamonds
        self.assertCountEqual(computer_pass(hand, level='medium'), heuristic_pass_cards(hand))
        self.assertCountEqual(computer_pass(hand, level='medium'), clubs + [spades[2]])
        easy_out = computer_pass(hand, level='easy')
        self.assertEqual(len(easy_out), 3)
        self.assertIn(spades[2], easy_out)   # ♠Q
        self.assertIn(hearts[-1], easy_out)  # Red Joker
        self.assertFalse(set(clubs).issubset(set(easy_out)))

        # Medium stays on heuristic even for full 3-player 35-card hands (never calls RL).
        full_hand = deal_hands(3)[0]
        self.assertEqual(
            computer_pass(full_hand, seat_count=3, level='medium'),
            heuristic_pass_cards(full_hand),
        )
        self.assertEqual(
            computer_play(full_hand, [], first=False, hearts_broken=True, last=False, seat_count=3, level='medium'),
            heuristic_play_cards(full_hand, [], first=False, hearts_broken=True, last=False, seat_count=3),
        )

        # Easy never throws: leads a single low card even with pairs/tractors, and respects unbroken hearts.
        tractor_hand = cards('s', 3, 3, 4, 4, 6, 6) + cards('h', 2, 2)
        lead_unbroken = computer_play(
            tractor_hand, [], first=False, hearts_broken=False, last=False, level='easy',
        )
        self.assertEqual(len(lead_unbroken), 1)
        self.assertEqual((card_suit(lead_unbroken[0]), card_rank(lead_unbroken[0])), ('s', 3))
        validate_lead(tractor_hand, lead_unbroken, False, False)

        lead_broken = computer_play(
            tractor_hand, [], first=False, hearts_broken=True, last=False, level='easy',
        )
        self.assertEqual(len(lead_broken), 1)
        self.assertEqual((card_suit(lead_broken[0]), card_rank(lead_broken[0])), ('h', 2))
        validate_lead(tractor_hand, lead_broken, False, True)

        # Easy avoids discarding Jokers on non-heart tricks when other cards exist.
        void_hand = cards('h', 16, 10) + cards('d', 14)
        discard = computer_play(
            void_hand, [{'seat': 0, 'cards': cards('c', 5)}],
            first=False, hearts_broken=True, last=False, level='easy',
        )
        self.assertEqual(discard, cards('h', 10))

        # Full deals across 3-7 players with easy & medium bots complete legally with 52 total points.
        for seats in range(3, 8):
            with self.subTest(seats=seats):
                players = [
                    Player(f'电脑 {i}', computer_number=i, bot_level='easy' if i % 2 else 'medium')
                    for i in range(1, seats + 1)
                ]
                room = Room('AAAAAA', players, 9999, capacity=seats)
                room.start(0, 9999)
                room.advance_computer()
                for _ in range(110):
                    if room.phase != 'play':
                        break
                    seat = room.turn
                    is_easy_lead = (not room.plays and room.players[seat].bot_level == 'easy')
                    room.advance_computer()
                    if is_easy_lead and room.plays:
                        self.assertEqual(len(room.plays[0]['cards']), 1)
                        self.assertIsNone(room.challenge)
                self.assertEqual(room.phase, 'round_end')
                self.assertEqual(sum(player.score for player in room.players), 52)

    def test_computers_can_finish_mixed_tables(self):
        for seats in range(3, 8):
            with self.subTest(seats=seats):
                room = Room(
                    'AAAAAA', [Player('甲')] + [Player(str(seat), computer_number=seat)
                                              for seat in range(1, seats)], 1,
                    capacity=seats,
                )
                room.start(0, 1)
                room.submit_pass(0, room.players[0].hand[:3])
                room.advance_computer()
                for _ in range(106):
                    if room.phase != 'play':
                        break
                    if room.turn == 0:
                        room.play(0, room.hint(0), room.revision)
                    else:
                        room.advance_computer()
                self.assertEqual(room.phase, 'match_end')
                self.assertEqual(sum(player.score for player in room.players), 52)

    def test_lobby_host_transfers_to_a_human(self):
        rooms = Rooms()
        room, _ = rooms.create({'name': '甲', 'capacity': 4})
        room.change_computers(0, add=True)
        other = rooms.join(room, {'name': '乙'})
        rooms.leave(room, 0)
        self.assertEqual(room.seat_for(other.token), 0)
        rooms.leave(room, 0)
        self.assertNotIn(room.code, rooms.rooms)

    def test_history_survives_the_next_deal_and_resets_for_a_new_match(self):
        room = Room('AAAAAA', [Player(str(seat)) for seat in range(3)], 9999)
        room.start(0, 9999)
        for seat, player in enumerate(room.players):
            room.submit_pass(seat, player.hand[:3])
        while room.phase == 'play':
            room.play(room.turn, room.hint(room.turn), room.revision)
        previous = room.history_view()
        self.assertTrue(1 <= len(previous['entries']) <= 35)
        self.assertEqual(sum(trick['points'] for trick in previous['entries']), 52)
        self.assertEqual(previous['entries'][0]['number'], len(previous['entries']))
        room.start(0, 9999)
        self.assertEqual(room.history_view(), previous)
        room.phase = 'match_end'
        room.start(0, 9999)
        self.assertEqual(room.history_view()['entries'], [])
        self.assertGreater(room.history_version, previous['version'])
        self.assertEqual((room.round, room.pass_offset), (1, 1))

    def test_rooms_persist_and_restore_across_restarts(self):
        rooms = Rooms()
        room, host = rooms.create({'name': '甲', 'limit': 150, 'capacity': 3})
        room.change_computers(0, add=True)
        room.start(0, 150)
        room.submit_pass(0, room.players[0].hand[:3])
        room.advance_computer()
        room.set_autoplay(0, True)
        expected_view = room.view(0)
        expected_history = room.history_view()

        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / 'rooms.json'
            rooms.save(state_file)

            reloaded = Rooms()
            self.assertEqual(reloaded.load(state_file), 1)
            restored = reloaded.get(room.code)
            self.assertEqual(restored.seat_for(host.token), 0)
            self.assertEqual(restored.view(0), expected_view)
            self.assertEqual(restored.history_view(), expected_history)
            self.assertEqual(restored.turn_revision, room.turn_revision)
            self.assertTrue(restored.players[0].autoplay)

            # Corrupt file should not crash server startup.
            state_file.write_text('{bad json', encoding='utf-8')
            broken = Rooms()
            self.assertEqual(broken.load(state_file), 0)

    def test_per_room_directory_persistence_migration_and_30min_ttl(self):
        from two_heart.rooms import ROOM_TTL

        self.assertEqual(ROOM_TTL, 30 * 60)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rooms_dir = root / 'rooms'
            rooms = Rooms(ttl=30 * 60)
            r1, _ = rooms.create({'name': '房1'})
            r2, _ = rooms.create({'name': '房2'})
            rooms.save(rooms_dir)

            self.assertTrue((rooms_dir / f'{r1.code}.json').is_file())
            self.assertTrue((rooms_dir / f'{r2.code}.json').is_file())

            # Corrupt one room file; the other room still loads cleanly.
            (rooms_dir / f'{r2.code}.json').write_text('{broken', encoding='utf-8')
            reloaded = Rooms(ttl=30 * 60)
            self.assertEqual(reloaded.load(rooms_dir), 1)
            self.assertIn(r1.code, reloaded.rooms)
            self.assertNotIn(r2.code, reloaded.rooms)

            # Expired room (>30min idle) is pruned and its file is deleted on load.
            stale_path = rooms_dir / f'{r1.code}.json'
            data = json.loads(stale_path.read_text(encoding='utf-8'))
            data['last_seen_wall'] = time.time() - 31 * 60
            stale_path.write_text(json.dumps(data), encoding='utf-8')
            pruned = Rooms(ttl=30 * 60)
            self.assertEqual(pruned.load(rooms_dir), 0)
            self.assertFalse(stale_path.exists())

            # Legacy single rooms.json next to rooms/ auto-migrates active rooms and removes legacy file.
            legacy = root / 'rooms.json'
            legacy_rooms = Rooms(ttl=30 * 60)
            active, _ = legacy_rooms.create({'name': '活跃'})
            expired, _ = legacy_rooms.create({'name': '过期'})
            expired.last_seen = time.monotonic() - 31 * 60
            payload = {
                'version': 1,
                'rooms': [
                    active.to_dict(now_mono=time.monotonic(), now_wall=time.time()),
                    expired.to_dict(now_mono=time.monotonic(), now_wall=time.time()),
                ],
            }
            legacy.write_text(json.dumps(payload), encoding='utf-8')
            migrated = Rooms(ttl=30 * 60)
            self.assertEqual(migrated.load(rooms_dir), 1)
            self.assertIn(active.code, migrated.rooms)
            self.assertTrue((rooms_dir / f'{active.code}.json').is_file())
            self.assertFalse((rooms_dir / f'{expired.code}.json').exists())
            self.assertFalse(legacy.exists())

    def test_remaining_cards_list_all_unplayed_cards_by_suit(self):
        room = Room('AAAAAA', [Player(str(seat)) for seat in range(4)], 9999, capacity=4)
        self.assertEqual(room.view(0)['remaining'], {suit: [] for suit in SUITS})

        room.start(0, 9999)
        expected_deck = {
            suit: sorted(card_rank(card) for card in deck_for_seats(4) if card_suit(card) == suit)
            for suit in SUITS
        }
        for seat in range(4):
            self.assertEqual(room.view(seat)['remaining'], expected_deck)

        for seat, player in enumerate(room.players):
            room.submit_pass(seat, player.hand[:3])
        played_ranks = {suit: [] for suit in SUITS}
        played_ranks['c'].append(2)

        for _ in range(8):
            seat = room.turn
            move = room.hint(seat)
            for card in move:
                played_ranks[card_suit(card)].append(card_rank(card))
            room.play(seat, move, room.revision)
            for viewer in range(4):
                view = room.view(viewer)
                combined = {
                    suit: sorted(view['remaining'][suit] + played_ranks[suit])
                    for suit in SUITS
                }
                self.assertEqual(combined, expected_deck)

        while room.phase == 'play':
            room.play(room.turn, room.hint(room.turn), room.revision)
        self.assertEqual(room.view(0)['remaining'], {suit: [] for suit in SUITS})

    def test_tracker_modes_and_void_tracking_with_persistence(self):
        room = Room(
            'AAAAAA',
            [
                Player('甲', hand=cards('s', 5, 6, 7)),
                Player('乙', hand=cards('s', 4) + cards('d', 8, 9)),
                Player('丙', hand=cards('d', 10, 11, 12)),
            ],
            200,
            throw_penalty=3,
            tracker_mode='off',
            phase='play',
            round=1,
            turn=0,
            trick_number=2,
        )
        view_off = room.view(0)
        self.assertIsNone(view_off['remaining'])
        self.assertIsNone(view_off['voids'])

        room.tracker_mode = 'cards'
        view_cards = room.view(0)
        self.assertIsNotNone(view_cards['remaining'])
        self.assertIsNone(view_cards['voids'])

        room.tracker_mode = 'voids'
        # Lead spade pair; seat 1 has 1 spade + 1 diamond discard (now void in spades);
        # seat 2 discards 2 diamonds (also void in spades).
        room.play(0, cards('s', 5, 5) if False else cards('s', 5), room.revision)
        room.play(1, cards('s', 4), room.revision)
        self.assertEqual(room.view(0)['voids']['s'], [])
        room.play(2, cards('d', 10), room.revision)
        self.assertEqual(room.view(0)['voids']['s'], [2])

        # Next trick: seat 0 leads spades, seat 1 discards diamond -> seat 1 also void in spades immediately.
        room.play(0, cards('s', 6), room.revision)
        room.play(1, cards('d', 8), room.revision)
        self.assertEqual(room.view(0)['voids']['s'], [1, 2])

        # Persistence round-trip keeps throw_penalty, tracker_mode, and player.penalty.
        room.players[0].penalty = 3
        restored = Room.from_dict(room.to_dict(now_mono=10.0, now_wall=100.0), now_mono=10.0, now_wall=100.0)
        self.assertEqual(restored.throw_penalty, 3)
        self.assertEqual(restored.tracker_mode, 'voids')
        self.assertEqual(restored.players[0].penalty, 3)
        self.assertEqual(restored.view(0)['voids']['s'], [1, 2])


class OnlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = os.environ.get('TWO_HEART_TEST_URL', '').rstrip('/')
        if cls.base:
            return
        server = GameServer(('127.0.0.1', 0), computer_delay=0)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True,
        )
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)
        cls.base = f'http://127.0.0.1:{server.server_port}'

    def call(self, path, data=None, token=None):
        headers = {}
        if token:
            headers['Authorization'] = f'Bearer {token}'
        body = None
        if data is not None:
            headers['Content-Type'] = 'application/json'
            body = json.dumps(data).encode()
        request = Request(self.base + path, headers=headers, data=body)
        try:
            response = urlopen(request, timeout=8)
        except HTTPError as error:
            response = error
        with response:
            result = response.read()
            if result and response.headers.get_content_type() == 'application/json':
                result = json.loads(result)
            return response.status, result

    def test_three_clients_resume_exchange_and_play(self):
        self.assertEqual(self.call('/healthz'), (200, {'status': 'ok'}))
        info_status, info_data = self.call('/api/info')
        self.assertEqual(info_status, 200)
        self.assertEqual(info_data['ai']['mode'], 'rl')
        self.assertEqual(info_data['ai']['elo'], BOT_ELOS['hard'])
        self.assertEqual(info_data['ai']['botElos'], BOT_ELOS)
        self.assertIn(b'app.js', self.call('/')[1])
        status, host = self.call('/api/rooms', {'name': '房主', 'limit': 1})
        self.assertEqual(status, 200)
        path = '/api/rooms/' + host['state']['code']
        self.assertEqual(self.call(path)[0], 401)
        clients = [host['token']]
        for name in ('玩家乙', '玩家丙'):
            status, joined = self.call(path + '/join', {'name': name})
            self.assertEqual(status, 200)
            clients.append(joined['token'])
        self.assertEqual(self.call(path + '/start', {}, clients[1])[0], 403)
        status, started = self.call(path + '/start', {}, clients[0])
        self.assertEqual((status, started['phase']), (200, 'pass'))
        self.assertEqual(self.call(path + f"?after={started['revision']}", token=clients[0])[0], 204)
        views = [self.call(path, token=token)[1] for token in clients]
        hands = [{card['id'] for card in view['hand']} for view in views]
        self.assertEqual(len(set.union(*hands)), 105)
        self.assertTrue(all(set(player) == {'name', 'count', 'passed', 'score', 'total', 'added',
                                           'computer', 'computerNumber', 'botLevel', 'autoplay'}
                            for player in views[0]['players']))
        self.assertEqual(self.call(path + '/pass', {'cards': list(hands[1])[:3]}, clients[0])[0], 422)
        with ThreadPoolExecutor() as pool:
            pending = [
                pool.submit(self.call, path + '/pass', {'cards': sorted(hand)[:3]}, token)
                for token, hand in zip(clients, hands)
            ]
            self.assertTrue(all(request.result()[0] == 200 for request in pending))
        for seat, token in enumerate(clients):
            resumed = self.call(path, token=token)[1]
            self.assertEqual(resumed['you'], seat)
            self.assertEqual(resumed['phase'], 'play')
            self.assertEqual({card['id'] for card in resumed['received']}, set(sorted(hands[seat - 1])[:3]))
        view = resumed
        self.assertEqual([card['id'] for card in view['plays'][0]['cards']], [CLUB_TWO])
        for _ in range(104):
            if view['phase'] != 'play':
                break
            seat = view['turn']
            view = self.call(path, token=clients[seat])[1]
            move = {'cards': view['hint'], 'revision': view['revision']}
            if view['trickNumber'] == 1 and len(view['plays']) == 1:
                other = clients[(seat + 1) % 3]
                self.assertEqual(self.call(path + '/play', move, other)[0], 409)
                self.assertEqual(self.call(path + '/suggest', token=other)[0], 409)
                status, suggestion = self.call(path + '/suggest', token=clients[seat])
                self.assertEqual((status, suggestion['turnRevision']), (200, view['turnRevision']))
                clubs = {card['rank'] for card in view['hand'] if card['suit'] == 'c'}
                self.assertEqual({card_rank(option[0]) for option in suggestion['options']}, clubs)
            status, view = self.call(path + '/play', move, clients[seat])
            self.assertEqual(status, 200, view)
        self.assertEqual(view['phase'], 'match_end')
        self.assertEqual(sum(player['score'] for player in view['players']), 52)

    def test_autoplay_passes_and_plays_before_returning_control(self):
        _, host = self.call('/api/rooms', {'name': '房主'})
        path = '/api/rooms/' + host['state']['code']
        tokens = [host['token']]
        for name in ('玩家乙', '玩家丙'):
            _, joined = self.call(path + '/join', {'name': name})
            tokens.append(joined['token'])
        self.assertEqual(self.call(path + '/start', {}, tokens[0])[0], 200)
        hands = [[card['id'] for card in self.call(path, token=token)[1]['hand']]
                 for token in tokens]
        opening = next(seat for seat, hand in enumerate(hands) if CLUB_TWO in hand)
        automated = (opening + 1) % len(tokens)
        token = tokens[automated]
        for seat, other in enumerate(tokens):
            if seat != automated:
                passing = [card for card in hands[seat] if card != CLUB_TWO][:3]
                self.assertEqual(self.call(path + '/pass', {'cards': passing}, other)[0], 200)

        self.assertEqual(self.call(path + '/autoplay', {'enabled': True})[0], 401)
        self.assertEqual(self.call(path + '/autoplay', {'enabled': 1}, token)[0], 400)
        status, view = self.call(path + '/autoplay', {'enabled': True}, token)
        self.assertEqual(status, 200)
        self.assertEqual([player['autoplay'] for player in view['players']],
                         [seat == automated for seat in range(3)])
        self.assertFalse(view['players'][automated]['computer'])
        for action in ('pass', 'play'):
            status, result = self.call(path + '/' + action, {'cards': [CLUB_TWO]}, token)
            self.assertEqual((status, result['code']), (409, 'autoplayActive'))

        deadline = time.monotonic() + 10
        while len(view['plays']) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
            status, view = self.call(path, token=token)
            self.assertEqual(status, 200)
        self.assertEqual(view['passed'], computer_pass(hands[automated]))
        self.assertEqual([play['seat'] for play in view['plays']], [opening, automated])
        self.assertEqual([card['id'] for card in view['plays'][0]['cards']], [CLUB_TWO])

        pending = view['revision']
        status, view = self.call(path + '/autoplay', {'enabled': False}, token)
        self.assertEqual(status, 200)
        self.assertFalse(view['players'][automated]['autoplay'])
        for _ in range(5):
            seat = view['turn']
            _, view = self.call(path, token=tokens[seat])
            status, view = self.call(path + '/play', {
                'cards': view['hint'], 'revision': pending,
            }, tokens[seat])
            self.assertEqual(status, 200, view)
            if seat == automated:
                break
            pending = view['revision']
        else:
            self.fail('The player did not get a manual turn after stopping auto-play.')

    def test_solo_game_with_two_computers(self):
        status, host = self.call('/api/rooms', {'name': '单人测试'})
        self.assertEqual(status, 200)
        path = '/api/rooms/' + host['state']['code']
        token = host['token']
        self.assertEqual(self.call(path + '/addbot', {})[0], 401)
        status, room = self.call(path + '/addbot', {}, token)
        self.assertEqual(status, 200)
        self.assertEqual([player['computer'] for player in room['players']], [False, True, True])
        status, room = self.call(path + '/removebot', {}, token)
        self.assertEqual((status, len(room['players'])), (200, 2))
        status, room = self.call(path + '/addbot', {}, token)
        self.assertEqual((status, len(room['players'])), (200, 3))
        status, room = self.call(path + '/start', {}, token)
        self.assertEqual((status, room['phase'], room['passOffset']), (200, 'pass', 1))
        status, room = self.call(path + '/pass', {'cards': [card['id'] for card in room['hand'][:3]]}, token)
        self.assertEqual(status, 200)
        deadline = time.monotonic() + 110
        interval = 0.2 if os.environ.get('TWO_HEART_TEST_URL') else 0.02
        while room['phase'] in ('pass', 'play') and time.monotonic() < deadline:
            if room['turn'] == 0:
                status, room = self.call(path + '/play', {
                    'cards': room['hint'], 'revision': room['revision'],
                }, token)
            else:
                time.sleep(interval)
                status, room = self.call(path, token=token)
            self.assertEqual(status, 200)
        self.assertEqual(room['phase'], 'round_end')
        self.assertEqual(sum(player['score'] for player in room['players']), 52)
        self.assertTrue(all(not player['count'] for player in room['players']))
        status, room = self.call(path + '/start', {}, token)
        self.assertEqual((status, room['phase'], room['round'], room['passOffset']), (200, 'pass', 2, 2))
        status, room = self.call(path + '/pass', {'cards': [card['id'] for card in room['hand'][:3]]}, token)
        self.assertEqual((status, room['receiveFrom']), (200, 1))

    def test_add_bots_with_easy_medium_hard_levels_and_persist(self):
        status, host = self.call('/api/rooms', {'name': '难度测试'})
        self.assertEqual(status, 200)
        path = '/api/rooms/' + host['state']['code']
        token = host['token']
        self.assertEqual(self.call(path + '/capacity', {'capacity': 4}, token)[0], 200)
        status, bad = self.call(path + '/addbot', {'level': 'expert'}, token)
        self.assertEqual((status, bad['code']), (400, 'invalidBotLevel'))

        for level, expected_len in (('easy', 2), ('medium', 3), ('hard', 4)):
            status, room = self.call(path + '/addbot', {'level': level}, token)
            self.assertEqual((status, len(room['players'])), (200, expected_len))
        self.assertEqual(
            [p['botLevel'] for p in room['players']],
            [None, 'easy', 'medium', 'hard'],
        )
        local_room = Room('TEST01', [
            Player('房主'),
            Player('电脑 1', computer_number=1, bot_level='easy'),
            Player('电脑 2', computer_number=2, bot_level='medium'),
            Player('电脑 3', computer_number=3, bot_level='hard'),
        ], limit=200, capacity=4)
        saved = local_room.to_dict(now_mono=10.0, now_wall=100.0)
        restored = Room.from_dict(saved, now_mono=11.0, now_wall=101.0)
        self.assertEqual([p.bot_level for p in restored.players], [None, 'easy', 'medium', 'hard'])
        status, started = self.call(path + '/start', {}, token)
        self.assertEqual((status, started['phase']), (200, 'pass'))
        self.assertEqual(self.call(path + '/pass', {'cards': [c['id'] for c in started['hand'][:3]]}, token)[0], 200)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            status, view = self.call(path, token=token)
            self.assertEqual(status, 200)
            if view['phase'] == 'play' and (view['turn'] == 0 or view['trickNumber'] > 1):
                break
            time.sleep(0.02)
        else:
            self.fail('Mixed-difficulty bots did not finish pass phase and advance play.')

    def test_capacity_and_public_trick_history(self):
        status, host = self.call('/api/rooms', {'name': '人数测试'})
        self.assertEqual(status, 200)
        token = host['token']
        room = host['state']
        path = '/api/rooms/' + room['code']
        self.assertEqual(room['capacity'], 3)
        for capacity in range(4, 8):
            status, room = self.call(path + '/capacity', {'capacity': capacity}, token)
            self.assertEqual((status, room['capacity']), (200, capacity))
        guests = []
        for seat in range(1, 4):
            status, joined = self.call(path + '/join', {'name': f'访客 {seat}'})
            self.assertEqual(status, 200)
            guests.append(joined['token'])
        self.assertEqual(self.call(path + '/capacity', {'capacity': 5}, guests[0])[0], 403)
        self.assertEqual(self.call(path + '/capacity', {'capacity': 3}, token)[0], 409)
        for guest in guests:
            self.assertEqual(self.call(path + '/leave', {}, guest)[0], 204)
        self.assertEqual(self.call(path + '/start', {'limit': 0, 'fill': True}, token)[0], 400)
        self.assertEqual(len(self.call(path, token=token)[1]['players']), 1)
        self.assertEqual(self.call(path + '/start', {}, token)[0], 400)
        status, room = self.call(path + '/start', {'fill': True}, token)
        self.assertEqual(status, 200)
        self.assertEqual((room['capacity'], len(room['players'])), (7, 7))
        self.assertEqual([player['count'] for player in room['players']], [15] * 7)
        self.assertEqual((room['phase'], room['passOffset']), ('pass', 1))
        status, room = self.call(path + '/pass', {'cards': [card['id'] for card in room['hand'][:3]]}, token)
        self.assertEqual(status, 200)
        self.assertEqual(self.call(path + '/history')[0], 401)
        deadline = time.monotonic() + 20
        while room['lastTrick'] is None and time.monotonic() < deadline:
            if room['turn'] == 0:
                status, room = self.call(path + '/play', {
                    'cards': room['hint'], 'revision': room['revision'],
                }, token)
            else:
                time.sleep(0.02)
                status, room = self.call(path, token=token)
            self.assertEqual(status, 200)
        self.assertIsNotNone(room['lastTrick'])
        status, history = self.call(path + '/history', token=token)
        self.assertEqual(status, 200)
        first = history['entries'][-1]
        self.assertEqual((first['round'], first['number'], len(first['plays'])), (1, 1, 7))
        self.assertTrue(all(len(play['cards']) == 1 for play in first['plays']))
        self.assertGreaterEqual(history['version'], room['historyVersion'])

    def test_localized_error_data_and_bot_names(self):
        status, host = self.call('/api/rooms', {'name': 'Bot 1', 'capacity': 4})
        self.assertEqual(status, 200)
        path = '/api/rooms/' + host['state']['code']
        token = host['token']
        status, room = self.call(path + '/addbot', {}, token)
        self.assertEqual(status, 200)
        self.assertEqual([player['computerNumber'] for player in room['players']], [None, 2, 3])
        status, issue = self.call(path + '/join', {'name': 'bOt 2'})
        self.assertEqual((status, issue['code']), (409, 'nameTaken'))
        status, issue = self.call(path + '/start', {}, token)
        self.assertEqual((status, issue['code'], issue['values']), (400, 'morePlayers', {'count': 1}))
        self.assertTrue(issue['error'])

    def test_server_restart_preserves_active_room_and_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / 'rooms.json'

            def start_server():
                srv = GameServer(('127.0.0.1', 0), computer_delay=0, state_path=state_file)
                th = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
                th.start()
                return srv, th, f'http://127.0.0.1:{srv.server_port}'

            def call_url(base_url, path, data=None, token=None):
                headers = {}
                if token:
                    headers['Authorization'] = f'Bearer {token}'
                body = None
                if data is not None:
                    headers['Content-Type'] = 'application/json'
                    body = json.dumps(data).encode()
                req = Request(base_url + path, headers=headers, data=body)
                with urlopen(req, timeout=8) as resp:
                    raw = resp.read()
                    return resp.status, json.loads(raw) if raw else None

            srv1, th1, url1 = start_server()
            try:
                status, created = call_url(url1, '/api/rooms', {'name': '重启测试'})
                self.assertEqual(status, 200)
                code = created['state']['code']
                token = created['token']
                call_url(url1, f'/api/rooms/{code}/addbot', {}, token)
                status, started = call_url(url1, f'/api/rooms/{code}/start', {}, token)
                self.assertEqual(started['phase'], 'pass')
                call_url(
                    url1, f'/api/rooms/{code}/pass',
                    {'cards': [c['id'] for c in started['hand'][:3]]}, token,
                )
                # Wait for bots to pass and advance until it is the human's turn so state is quiescent.
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    _, st = call_url(url1, f'/api/rooms/{code}', token=token)
                    if st['phase'] == 'play' and st['turn'] == 0:
                        break
                    time.sleep(0.02)
                self.assertEqual((st['phase'], st['turn']), ('play', 0))
            finally:
                srv1.shutdown()
                srv1.server_close()
                th1.join(timeout=5)

            # Start a brand new server instance pointing to the same state_file.
            srv2, th2, url2 = start_server()
            try:
                status, resumed = call_url(url2, f'/api/rooms/{code}', token=token)
                self.assertEqual(status, 200)
                self.assertEqual(resumed['code'], code)
                self.assertEqual(resumed['phase'], 'play')
                self.assertEqual(resumed['revision'], st['revision'])
                self.assertEqual(resumed['hand'], st['hand'])
            finally:
                srv2.shutdown()
                srv2.server_close()
                th2.join(timeout=5)

    def test_spectate_and_room_listing_hide_private_hands(self):
        status, host = self.call('/api/rooms', {'name': '观战房主'})
        self.assertEqual(status, 200)
        code = host['state']['code']
        token = host['token']
        path = '/api/rooms/' + code

        status, listing = self.call('/api/rooms')
        self.assertEqual(status, 200)
        entry = next((r for r in listing['rooms'] if r['code'] == code), None)
        self.assertIsNotNone(entry)
        self.assertEqual(entry['phase'], 'lobby')
        self.assertEqual(entry['playerCount'], 1)
        self.assertEqual(entry['capacity'], 3)
        self.assertNotIn('token', json.dumps(entry))

        self.assertEqual(self.call('/api/rooms/ZZZZZZ/spectate')[0], 404)
        status, spec = self.call(path + '/spectate')
        self.assertEqual(status, 200)
        self.assertTrue(spec['spectator'])
        self.assertIsNone(spec['you'])
        self.assertEqual(spec['hand'], [])
        self.assertEqual(spec['hint'], [])
        self.assertIsNone(spec['passed'])
        self.assertEqual(self.call(path + f"/spectate?after={spec['revision']}")[0], 204)

        self.assertEqual(self.call(path + '/start', {'fill': True}, token)[0], 200)
        status, host_view = self.call(path, token=token)
        self.assertEqual(status, 200)
        self.assertEqual(len(host_view['hand']), 35)

        status, spec_pass = self.call(path + '/spectate')
        self.assertEqual(status, 200)
        self.assertTrue(spec_pass['spectator'])
        self.assertIsNone(spec_pass['you'])
        self.assertEqual(spec_pass['phase'], 'pass')
        self.assertEqual(spec_pass['hand'], [])
        self.assertEqual(spec_pass['hint'], [])
        self.assertEqual(spec_pass['received'], [])
        self.assertIsNone(spec_pass['receiveFrom'])
        self.assertEqual([p['count'] for p in spec_pass['players']], [35, 35, 35])
        self.assertEqual(sum(len(ranks) for ranks in spec_pass['remaining'].values()), 105)

        self.assertEqual(
            self.call(path + '/pass', {'cards': [c['id'] for c in host_view['hand'][:3]]}, token)[0],
            200,
        )
        deadline = time.monotonic() + 10
        room = host_view
        while room['lastTrick'] is None and time.monotonic() < deadline:
            status, room = self.call(path, token=token)
            self.assertEqual(status, 200)
            if room['lastTrick'] is not None:
                break
            if room['phase'] == 'play' and room['turn'] == 0:
                status, room = self.call(path + '/play', {
                    'cards': room['hint'], 'revision': room['revision'],
                }, token)
                self.assertEqual(status, 200)
            else:
                time.sleep(0.02)
        self.assertIsNotNone(room['lastTrick'])

        status, spec_play = self.call(path + '/spectate')
        self.assertEqual(status, 200)
        self.assertEqual(spec_play['hand'], [])
        self.assertEqual(spec_play['lastTrick'], room['lastTrick'])

        status, spec_history = self.call(path + '/spectate/history')
        self.assertEqual(status, 200)
        self.assertGreaterEqual(len(spec_history['entries']), 1)
        # Authenticated endpoints still reject unauthenticated requests.
        self.assertEqual(self.call(path)[0], 401)
        self.assertEqual(self.call(path + '/history')[0], 401)

    def test_long_poll_wakes_immediately_on_room_update_and_times_out_cleanly(self):
        status, host = self.call('/api/rooms', {'name': '长轮询房主'})
        self.assertEqual(status, 200)
        code = host['state']['code']
        token = host['token']
        rev = host['state']['revision']
        path = '/api/rooms/' + code

        # Short timeout returns 204 when no change happens.
        t0 = time.monotonic()
        status, body = self.call(f'{path}?after={rev}&wait=0.15', token=token)
        elapsed = time.monotonic() - t0
        self.assertEqual((status, body), (204, b''))
        self.assertGreaterEqual(elapsed, 0.1)

        # Long poll wakes promptly when another client updates the room.
        with ThreadPoolExecutor(max_workers=2) as pool:
            waiter = pool.submit(self.call, f'{path}?after={rev}&wait=5', None, token)
            spec_waiter = pool.submit(self.call, f'{path}/spectate?after={rev}&wait=5')
            time.sleep(0.08)
            t_join = time.monotonic()
            join_status, _ = self.call(f'{path}/join', {'name': '访客'})
            self.assertEqual(join_status, 200)
            p_status, p_view = waiter.result(timeout=4)
            s_status, s_view = spec_waiter.result(timeout=4)
            wake_delay = time.monotonic() - t_join
        self.assertEqual(p_status, 200)
        self.assertEqual(s_status, 200)
        self.assertGreater(p_view['revision'], rev)
        self.assertGreater(s_view['revision'], rev)
        self.assertLess(wake_delay, 1.0)

    def test_two_rooms_run_concurrently_without_blocking_each_other(self):
        rooms = []
        for idx in range(2):
            status, host = self.call('/api/rooms', {'name': f'并发房{idx}', 'capacity': 3})
            self.assertEqual(status, 200)
            code = host['state']['code']
            token = host['token']
            path = '/api/rooms/' + code
            status, started = self.call(path + '/start', {'fill': True}, token)
            self.assertEqual(status, 200)
            status, passed = self.call(
                path + '/pass', {'cards': [c['id'] for c in started['hand'][:3]]}, token,
            )
            self.assertEqual(status, 200)
            rooms.append((path, token))

        def finish_one_trick(path: str, token: str):
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                status, view = self.call(path, token=token)
                self.assertEqual(status, 200)
                if view['lastTrick'] is not None:
                    return view
                if view['phase'] == 'play' and view['turn'] == 0:
                    status, view = self.call(
                        path + '/play', {'cards': view['hint'], 'revision': view['revision']}, token,
                    )
                    self.assertEqual(status, 200)
                    if view['lastTrick'] is not None:
                        return view
                else:
                    time.sleep(0.02)
            self.fail(f'Room {path} did not complete first trick in time')

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(finish_one_trick, path, token) for path, token in rooms]
            results = [f.result(timeout=20) for f in futures]
        for view in results:
            self.assertIsNotNone(view['lastTrick'])

    def test_idle_room_ttl_keeps_visited_room_alive_and_deletes_abandoned_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / 'rooms'
            srv = GameServer(
                ('127.0.0.1', 0),
                computer_delay=0.5,
                state_path=state_dir,
                save_debounce=0.05,
                save_max_delay=0.1,
                room_ttl=0.35,
            )
            th = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
            th.start()
            base_url = f'http://127.0.0.1:{srv.server_port}'

            def call_url(path, data=None, token=None):
                headers = {}
                if token:
                    headers['Authorization'] = f'Bearer {token}'
                body = None
                if data is not None:
                    headers['Content-Type'] = 'application/json'
                    body = json.dumps(data).encode()
                req = Request(base_url + path, headers=headers, data=body)
                try:
                    resp = urlopen(req, timeout=5)
                except HTTPError as err:
                    resp = err
                with resp:
                    raw = resp.read()
                    return resp.status, json.loads(raw) if raw else None

            try:
                _, active = call_url('/api/rooms', {'name': '有人看'})
                _, idle = call_url('/api/rooms', {'name': '没人看'})
                active_code, active_tok = active['state']['code'], active['token']
                idle_code = idle['state']['code']

                # Wait for initial per-room files to be persisted.
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    if (state_dir / f'{active_code}.json').is_file() and (state_dir / f'{idle_code}.json').is_file():
                        break
                    time.sleep(0.02)
                self.assertTrue((state_dir / f'{active_code}.json').is_file())
                self.assertTrue((state_dir / f'{idle_code}.json').is_file())

                # Keep visiting `active_code` while leaving `idle_code` untouched past TTL.
                for _ in range(4):
                    time.sleep(0.12)
                    status, _ = call_url(f'/api/rooms/{active_code}', token=active_tok)
                    self.assertEqual(status, 200)

                # Force an expiry check and verify abandoned room is removed from memory and disk.
                with srv.lock:
                    srv._expire_rooms_locked(force=True)
                self.assertEqual(call_url(f'/api/rooms/{active_code}', token=active_tok)[0], 200)
                self.assertEqual(call_url(f'/api/rooms/{idle_code}/spectate')[0], 404)

                deadline = time.monotonic() + 2
                while time.monotonic() < deadline and (state_dir / f'{idle_code}.json').exists():
                    time.sleep(0.02)
                self.assertTrue((state_dir / f'{active_code}.json').is_file())
                self.assertFalse((state_dir / f'{idle_code}.json').exists())
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=5)

    def test_room_settings_endpoint_and_validation(self):
        status, created = self.call('/api/rooms', {'name': '房主'})
        self.assertEqual(status, 200)
        code = created['state']['code']
        host_token = created['token']
        self.assertEqual(created['state']['throwPenalty'], 0)
        self.assertEqual(created['state']['trackerMode'], 'cards')

        status, joined = self.call(f'/api/rooms/{code}/join', {'name': '客位'})
        self.assertEqual(status, 200)
        guest_token = joined['token']

        # Non-host cannot modify room settings.
        status, err = self.call(f'/api/rooms/{code}/settings', {'throwPenalty': 3}, token=guest_token)
        self.assertEqual(status, 403)
        self.assertEqual(err['code'], 'hostSettings')

        # Invalid values are rejected cleanly.
        status, err = self.call(f'/api/rooms/{code}/settings', {'throwPenalty': 5}, token=host_token)
        self.assertEqual(status, 400)
        self.assertEqual(err['code'], 'invalidThrowPenalty')
        status, err = self.call(f'/api/rooms/{code}/settings', {'trackerMode': 'invalid'}, token=host_token)
        self.assertEqual(status, 400)
        self.assertEqual(err['code'], 'invalidTrackerMode')

        # Host updates settings live in lobby.
        status, updated = self.call(
            f'/api/rooms/{code}/settings',
            {'throwPenalty': 3, 'trackerMode': 'voids'},
            token=host_token,
        )
        self.assertEqual(status, 200)
        self.assertEqual(updated['throwPenalty'], 3)
        self.assertEqual(updated['trackerMode'], 'voids')

        # Starting match can also apply settings and locks them during play.
        status, started = self.call(
            f'/api/rooms/{code}/start',
            {'limit': 200, 'fill': True, 'throwPenalty': 3, 'trackerMode': 'off'},
            token=host_token,
        )
        self.assertEqual(status, 200)
        self.assertEqual(started['throwPenalty'], 3)
        self.assertEqual(started['trackerMode'], 'off')
        self.assertIsNone(started['remaining'])
        self.assertIsNone(started['voids'])

        status, err = self.call(
            f'/api/rooms/{code}/settings', {'trackerMode': 'cards'}, token=host_token,
        )
        self.assertEqual(status, 409)
        self.assertEqual(err['code'], 'lobbySettings')

    def test_room_privacy_listing_and_spectator_hands_options(self):
        # Default creation: listed=True, spectateHands=True.
        status, pub = self.call('/api/rooms', {'name': '公开房主'})
        self.assertEqual(status, 200)
        pub_code = pub['state']['code']
        pub_token = pub['token']
        self.assertTrue(pub['state']['listed'])
        self.assertTrue(pub['state']['spectateHands'])
        self.assertIsNone(pub['state']['spectatorHands'])

        # Private room with OB hand viewing disabled.
        status, priv = self.call('/api/rooms', {'name': '私密房主', 'listed': False, 'spectateHands': False})
        self.assertEqual(status, 200)
        priv_code = priv['state']['code']
        priv_token = priv['token']
        self.assertFalse(priv['state']['listed'])
        self.assertFalse(priv['state']['spectateHands'])

        # Validation rejects non-bool values.
        status, err = self.call(f'/api/rooms/{pub_code}/settings', {'listed': 'yes'}, token=pub_token)
        self.assertEqual((status, err['code']), (400, 'invalidListed'))
        status, err = self.call(f'/api/rooms/{pub_code}/settings', {'spectateHands': 1}, token=pub_token)
        self.assertEqual((status, err['code']), (400, 'invalidSpectateHands'))

        # Public lobby listing includes pub_code but hides priv_code.
        status, listing = self.call('/api/rooms')
        self.assertEqual(status, 200)
        listed_codes = {r['code'] for r in listing['rooms']}
        self.assertIn(pub_code, listed_codes)
        self.assertNotIn(priv_code, listed_codes)

        # Start both rooms and verify spectator hand visibility.
        status, pub_started = self.call(f'/api/rooms/{pub_code}/start', {'fill': True}, token=pub_token)
        self.assertEqual(status, 200)
        self.assertIsNone(pub_started['spectatorHands'])
        status, pub_spec = self.call(f'/api/rooms/{pub_code}/spectate')
        self.assertEqual(status, 200)
        self.assertIsNotNone(pub_spec['spectatorHands'])
        self.assertEqual([len(h) for h in pub_spec['spectatorHands']], [35, 35, 35])
        self.assertEqual(pub_spec['spectatorHands'][0], pub_started['hand'])

        status, _ = self.call(f'/api/rooms/{priv_code}/start', {'fill': True}, token=priv_token)
        self.assertEqual(status, 200)
        status, priv_spec = self.call(f'/api/rooms/{priv_code}/spectate')
        self.assertEqual(status, 200)
        self.assertFalse(priv_spec['spectateHands'])
        self.assertIsNone(priv_spec['spectatorHands'])

        # Persistence preserves listed and spectate_hands flags.
        room_obj = Room('PRIV01', [Player('甲')], 200, listed=False, spectate_hands=False)
        restored = Room.from_dict(
            room_obj.to_dict(now_mono=10.0, now_wall=100.0), now_mono=10.0, now_wall=100.0,
        )
        self.assertFalse(restored.listed)
        self.assertFalse(restored.spectate_hands)


if __name__ == '__main__':
    unittest.main()
