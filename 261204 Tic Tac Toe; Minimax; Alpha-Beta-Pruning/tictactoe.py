#!/usr/bin/env -S uv run --script --no-project

"""
Player is o and starts
Algorithm is x
"""

from __future__ import annotations

from collections.abc import Iterator
import math
import operator
from typing import Callable, Final, Literal, assert_never


def main():
    gamestate = " " * 9
    players_turn = True
    while True:
        if has_winner(gamestate):
            print_winner(gamestate)
            break
        if players_turn:
            print_state(gamestate)
            while True:
                players_move = input("Your move: ")
                if len(players_move) != 2:
                    print("Invalid input (wrong length)")
                    continue
                row, col = (
                    {"A": 0, "B": 1, "C": 2}.get(players_move[0].upper(), None),
                    {"1": 0, "2": 1, "3": 2}.get(players_move[1], None),
                )
                if row is None:
                    print("Invalid row-value, expected A, B, C")
                    continue
                if col is None:
                    print("Invalid col-value, expected 1, 2, 3")
                    continue
                gamestate = set_state(gamestate, row, col, "o")
                print_state(gamestate, highlights={(row, col)})
                players_turn = False
                break
        else:
            row, col = minimax_get_move(gamestate, "x")
            gamestate = set_state(gamestate, row, col, "o")
            print_state(gamestate, highlights={(row, col)})
            players_turn = True


def has_winner(gamestate: str) -> bool:
    return winning_triplet(gamestate) is not None


def print_winner(gamestate: str) -> None:
    triplet: Triplet | None = winning_triplet(gamestate)
    assert triplet is not None
    symbol = get_state(gamestate, triplet[0][0], triplet[0][1])
    print_state(gamestate, highlights=set(triplet))
    if symbol == "x":
        print("Opponent has won.")
    elif symbol == "o":
        print("Player has won.")
    else:
        assert False, f"Invalid state symbol: {symbol}"


type Triplet = tuple[Coordinates, Coordinates, Coordinates]
type Coordinates = tuple[Coordinate, Coordinate]
type Coordinate = Literal[0, 1, 2]
COORDINATE_VALUES: Final[list[Coordinate]] = [0, 1, 2]


def winning_triplet(gamestate: str) -> Triplet | None:
    for triplet in possible_triplets():
        if any(
            all(get_state(gamestate, row, col) == symbol for row, col in triplet)
            for symbol in "xo"
        ):
            return triplet
    return None


def possible_triplets() -> Iterator[Triplet]:
    # Note: can't use `range` to generate 
    row: Coordinate
    for row in COORDINATE_VALUES:
        # Can't use iterator expression for column, would violate triplet type
        yield ((row, 0), (row, 1), (row, 2))
    col: Coordinate
    for col in COORDINATE_VALUES:
        yield ((0, col), (1, col), (2, col))
    yield ((0, 0), (1, 1), (2, 2))
    yield ((0, 2), (1, 1), (2, 0))


def print_state(gamestate: str, *, highlights: set[Coordinates] | None = None) -> None:
    if highlights is None:
        highlights = set()
    parts: list[str] = []
    for row in COORDINATE_VALUES:
        if row == 0:
            parts.append("  .-----------.\n")
        else:
            parts.append("  |---|---|---|\n")
        parts.append("  ")
        for col in COORDINATE_VALUES:
            parts.append("|")
            symbol = get_state(gamestate, row, col)
            if (row, col) in highlights:
                parts.append("[" + symbol + "]")
            else:
                parts.append(" " + symbol + " ")
        parts.append("|\n")
        if row == 2:
            parts.append("  '-----------'")
    print("".join(parts))


def get_state(gamestate: str, row: Coordinate, col: Coordinate) -> str:
    return gamestate[row * 3 + col]


def set_state(gamestate: str, row: Coordinate, col: Coordinate, symbol: str) -> str:
    index = row * 3 + col
    return gamestate[:index] + symbol + gamestate[index + 1 :]


def minimax_get_move(
    gamestate: str,
    o_best=-999,
    x_best=+999,
) -> Coordinates:
    """
    Calculate the next move of the AI player 'x' using the minimax
    algorithm with alpha-beta pruning.

    Utility function of terminal states is:
    - +1 if player o ("max") has won
    - -1 if player x ("min") has won

    Arguments:
        gamestate
            The gamestate represented as 9-char string of " ", "o", "x"
            Assumes that o moves first.
        o_best ("alpha")
            The highest value found so far for player o's steps
        x_best ("beta")
            The lowest value found so far for player x's steps
    """

    next_player = get_next_player(gamestate)
    match next_player:
        case "o":
            max_or_min = max
            lt_or_gt = operator.lt
            best_value = -math.inf
        case "x":
            max_or_min = min
            lt_or_gt = operator.gt
            best_value = +math.inf
        case _:
            assert_never(next_player)

    best_moves: list[Coordinates] | None = None
    for row, col in possible_moves(gamestate):
        new_state = set_state(gamestate, row, col, next_player)
        value = minimax_value(new_state)
        if value == best_value:
            best_moves.append((row, col))



    for row, col in possible_moves(gamestate):
        new_state = set_state(gamestate, row, col, next_player)
        best_value = max_or_min(
            best_value,
            mini
        )

    
    
    if next_player == "o":
        best_value = -999
        for row, col in possible_moves(gamestate):
            new_state = set_state(gamestate, row, col, next_player)

            best_value = max(
                minimax_value(gamestate, "o")
            )
            value = minimax_get_move(
                set_state(gamestate, row, col, "o")


def get_next_player(gamestate:str) -> Literal["o", "x"]:
    n_o = gamestate.count("o")
    n_x = gamestate.count("x")
    if n_o > n_x:
        return "x"
    elif n_o == n_x:
        return "o"
    else:
        assert False, f"n(o) < n(x) not allowed: {gamestate=}, {n_o=}, {n_x=}"


if __name__ == "__main__":
    main()
