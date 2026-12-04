#!/usr/bin/env -S uv run --script --no-project

"""
Player is o and starts
Algorithm is x
"""

from __future__ import annotations

import collections
import functools
import operator
import random
import sys
import textwrap
from collections.abc import Callable, Iterator
from typing import Final, Literal, assert_never, cast

type Triplet = tuple[Coordinates, Coordinates, Coordinates]
type Coordinates = tuple[Coordinate, Coordinate]
type Coordinate = Literal[0, 1, 2]
type Player = Literal["x", "o"]
type TileState = Player | Literal[" "]
type MinmaxResult = tuple[Utility, tuple[Coordinates, ...]]
type Utility = int

COORDINATE_VALUES: Final = tuple(Coordinate.__value__.__args__)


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

                # note: can't use inline dictionaries here, because the inferred type
                # would be dict[str, int] instead of dict[str, Coordinate].
                rows: dict[str, Coordinate] = {"A": 0, "B": 1, "C": 2}
                row: Coordinate | None = rows.get(players_move[0].upper(), None)
                cols: dict[str, Coordinate] = {"1": 0, "2": 1, "3": 2}
                col: Coordinate | None = cols.get(players_move[1], None)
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
            _utility, moves = minimax_get_move(gamestate)
            assert moves, "Empty move sequence"
            row, col = random.choice(moves)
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
            parts.append("    1  2  3\n")
        parts.append(" " + {0: "A", 1: "B", 2: "C"}[row] + " ")
        for col in COORDINATE_VALUES:
            symbol = get_state(gamestate, row, col)
            if symbol == " ":
                symbol = "."
            if (row, col) in highlights:
                parts.append("[" + symbol + "]")
            else:
                parts.append(" " + symbol + " ")
        parts.append("\n")
    print("".join(parts))


def get_state(gamestate: str, row: Coordinate, col: Coordinate) -> TileState:
    tile_state = gamestate[row * 3 + col]
    assert tile_state in " xo"
    return cast(TileState, tile_state)


def set_state(gamestate: str, row: Coordinate, col: Coordinate, symbol: str) -> str:
    index = row * 3 + col
    return gamestate[:index] + symbol + gamestate[index + 1 :]


def add_traceback_to_exceptions[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            assert e.args and isinstance(e.args[0], str), f".args[0] not a string: {e}"
            e.args = (
                e.args[0]
                + "\nArgTrace: {name}({argstring})".format(
                    name=getattr(
                        func, "__qualname__", getattr(func, "__name__", repr(func))
                    ),
                    argstring=",".join(
                        (
                            *(repr(it) for it in args),
                            *(f"{k}={v!r}" for k, v in kwargs.items()),
                        )
                    ),
                ),
                *e.args[1:],
            )
            raise

    return wrapper


@add_traceback_to_exceptions
def minimax_get_move(
    gamestate: str,
    o_best: Utility = -999,
    x_best: Utility = +999,
) -> MinmaxResult:
    """
    Calculate the next move of the AI player 'x' using the minimax
    algorithm with alpha-beta pruning.

    Arguments:
        gamestate
            The gamestate represented as 9-char string of " ", "o", "x"
            Assumes that o moves first.
        o_best ("alpha")
            The highest value found so far for player o's steps
        x_best ("beta")
            The lowest value found so far for player x's steps

    Returns:
        When the game is not finished:
            1. The optimal utility value
            2. All moves giving that value as a tuple
        For a terminal state the tuple of moves is empty, and the
        utility is -1 if x has won, +1 is y has won, and 0 for a draw.
    """
    terminal_utility: Utility | None = get_terminal_state_utility(gamestate)
    if terminal_utility is not None:
        return terminal_utility, ()

    current_player = get_next_player(gamestate)
    gt_or_lt: Callable[[Utility, Utility], bool]
    parent_best: Utility
    match current_player:
        case "o":
            gt_or_lt = operator.gt
            parent_best = x_best
        case "x":
            gt_or_lt = operator.lt
            parent_best = o_best
        case _:
            assert_never(current_player)

    utility: Utility = parent_best
    best_moves: list[Coordinates] = []
    for row, col in possible_moves(gamestate):
        new_state = set_state(gamestate, row, col, current_player)
        new_utility, _ = minimax_get_move(new_state, o_best, x_best)

        # case o -> max/gt/x_best
        #    Assuming optimal play:
        #    In the caller, x chooses a move that minimizes utility.
        #    Here, o chooses a move that maximizes utility.
        #    x_best is the best utility, x has already found in the caller.
        #    Hence if any utility here is higher than x_best, o will choose AT LEAST
        #    that utility here, and in the caller x will not choose this branch.
        #    We can therefore stop checking further subtrees (alpha/beta-pruning).
        # case x -> min/lt/o_best:
        #    Same with reverse roles and operators.
        if gt_or_lt(new_utility, parent_best):
            return parent_best, ()
        elif gt_or_lt(new_utility, utility):
            utility = new_utility
            match current_player:
                case "o":
                    o_best = new_utility
                case "x":
                    x_best = new_utility
                case _:
                    assert_never(current_player)
            best_moves.clear()
            best_moves.append((row, col))
        elif new_utility == utility:
            best_moves.append((row, col))

    assert best_moves, textwrap.dedent(f"""
        Expected at least one move, got empty list:
        {gamestate=}
        {o_best=}
        {x_best=}
    """)

    return utility, tuple(best_moves)


def get_next_player(gamestate: str) -> Player:
    n_o = gamestate.count("o")
    n_x = gamestate.count("x")
    if n_o > n_x:
        return "x"
    elif n_o == n_x:
        return "o"
    else:
        assert False, f"n(o) < n(x) not allowed: {gamestate=}, {n_o=}, {n_x=}"


def possible_moves(gamestate: str) -> Iterator[Coordinates]:
    for row in COORDINATE_VALUES:
        for col in COORDINATE_VALUES:
            if get_state(gamestate, row, col) == " ":
                yield (row, col)


def get_terminal_state_utility(gamestate: str) -> Utility | None:
    """
    Returns:
        0 for a draw (all tiles filled, no winner)
        +1 if o has won
        -1 if x has won
        None if the game state is not a terminal state.
    """
    triplet: Triplet | None = winning_triplet(gamestate)
    if triplet is not None:
        row, col = triplet[0]
        player = get_state(gamestate, row, col)
        match player:
            case "o":
                return +1
            case "x":
                return -1
            case " ":
                assert False, "Winning triplets cannot contain empty tiles"
            case _:
                assert_never(player)
    elif all(char in "xo" for char in gamestate):
        return 0  # a draw
    else:
        # Not a terminal state
        return None


def test_play():
    moves = collections.deque(["B2"])
    global input

    def input(prompt: str) -> str:
        print(prompt, end="")
        if moves:
            move = moves.popleft()
            print(move)
            return move
        else:
            print("Exit: End of test play reached before game was finished.")
            sys.exit(1)

    main()

    if moves:
        print("Exit: Game has finished, but moves are pending:", *moves)
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        test_play()
