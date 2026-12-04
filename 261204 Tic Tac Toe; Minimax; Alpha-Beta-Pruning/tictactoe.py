#!/usr/bin/env -S uv run --script --no-project

"""
Player is o and starts
Algorithm is x
"""

from __future__ import annotations

import collections
import functools
import random
import sys
import textwrap
from collections.abc import Callable, Iterator
from typing import Final, Literal, assert_never, cast

type Triplet = tuple[Coordinates, Coordinates, Coordinates]
type Coordinates = tuple[Coordinate, Coordinate]
type Coordinate = Literal[0, 1, 2]
type Player = Literal["x", "o"]
type TileState = Player | Literal["."]
type MinmaxResult = tuple[Utility, tuple[Coordinates, ...]]
type Utility = int

COORDINATE_VALUES: Final = tuple(Coordinate.__value__.__args__)


def main():
    gamestate = "." * 9
    print_state(gamestate)
    players_turn = True
    while True:
        if has_winner(gamestate):
            print_winner(gamestate)
            break
        if all(char != "." for char in gamestate):
            print("It's a draw.")
            break
        if players_turn:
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
                if get_state(gamestate, row, col) != ".":
                    print(f"Field {players_move} already occupied.")
                    continue
                gamestate = set_state(gamestate, row, col, "o")
                print_state(gamestate, highlights={(row, col)})
                players_turn = False
                break
        else:
            gamestate_counter = [0, 0]
            _utility, moves = minimax_get_move(
                gamestate, gamestate_counter=gamestate_counter
            )
            assert moves, f"Empty move sequence for state: {gamestate}"
            row, col = random.choice(moves)
            gamestate = set_state(gamestate, row, col, "x")
            print(
                "Your opponents move: {movename} (considered {nstates} gamestates, pruned {npruned} subtrees)".format(
                    movename=chr(ord("A") + row) + str(col + 1),
                    nstates=gamestate_counter[0],
                    npruned=gamestate_counter[1],
                )
            )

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
            if (row, col) in highlights:
                parts.append("[" + symbol + "]")
            else:
                parts.append(" " + symbol + " ")
        parts.append("\n")
    print("".join(parts))


def get_state(gamestate: str, row: Coordinate, col: Coordinate) -> TileState:
    tile_state = gamestate[row * 3 + col]
    assert tile_state in ".xo"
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
            e.add_note(
                "ArgTrace: {name}({argstring})".format(
                    name=getattr(
                        func, "__qualname__", getattr(func, "__name__", repr(func))
                    ),
                    argstring=",".join(
                        (
                            *(repr(it) for it in args),
                            *(f"{k}={v!r}" for k, v in kwargs.items()),
                        )
                    ),
                )
            )
            raise

    return wrapper


@add_traceback_to_exceptions
def minimax_get_move(
    gamestate: str,
    o_best: Utility = -999,
    x_best: Utility = +999,
    gamestate_counter: list[int] | None = None,
) -> MinmaxResult:
    """
    Calculate the next move of the AI player 'x' using the minimax
    algorithm with alpha-beta pruning.

    Arguments:
        gamestate
            The gamestate represented as 9-char string of ".", "o", "x"
            Assumes that o moves first.
        o_best ("alpha")
            The highest value found so far for player o's steps
        x_best ("beta")
            The lowest value found so far for player x's steps
        gamestate_counter:
            A list recording the number of game states and the number of pruned subtrees
            considered during the recursive computation. Should be set to [0, 0]
            from the top-most caller.

    Returns:
        When the game is not finished:
            1. The optimal utility value
            2. All moves giving that value as a tuple
        For a terminal state the tuple of moves is empty, and the
        utility is -1 if x has won, +1 is y has won, and 0 for a draw.
    """
    if gamestate_counter is not None:
        gamestate_counter[0] += 1
    terminal_utility: Utility | None = get_terminal_state_utility(gamestate)
    if terminal_utility is not None:
        return terminal_utility, ()

    current_player = get_next_player(gamestate)

    utility: Utility = {"o": -999, "x": +999}[current_player]
    best_moves: list[Coordinates] = []
    for row, col in get_possible_moves(gamestate):
        new_state = set_state(gamestate, row, col, current_player)
        new_utility, _ = minimax_get_move(new_state, o_best, x_best, gamestate_counter)

        # case o -> max/gt/x_best
        #    Assuming optimal play:
        #    In the caller, x chooses a move that minimizes utility.
        #    Here, o chooses a move that maximizes utility.
        #    x_best is the lowest utility, x has already found in the caller.
        #    Hence if any utility here is higher than x_best, o will choose AT LEAST
        #    that utility here, and in the caller x will not choose this branch.
        #    We can therefore stop checking further subtrees (alpha/beta-pruning).
        # case x -> min/lt/o_best:
        #    Same with reverse roles and operators.
        match current_player:
            case "o":
                if new_utility > x_best:
                    if gamestate_counter is not None:
                        gamestate_counter[1] += 1
                    return new_utility, ()
                if new_utility > utility:
                    utility = new_utility
                    o_best = new_utility
                    best_moves.clear()
            case "x":
                if new_utility < o_best:
                    if gamestate_counter is not None:
                        gamestate_counter[1] += 1
                    return new_utility, ()
                if new_utility < utility:
                    utility = new_utility
                    x_best = new_utility
                    best_moves.clear()
            case _:
                assert_never(current_player)

        if new_utility == utility:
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


def get_possible_moves(gamestate: str) -> Iterator[Coordinates]:
    for row in COORDINATE_VALUES:
        for col in COORDINATE_VALUES:
            if get_state(gamestate, row, col) == ".":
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
            case ".":
                assert False, "Winning triplets cannot contain empty tiles"
            case _:
                assert_never(player)
    elif all(char in "xo" for char in gamestate):
        return 0  # a draw
    else:
        # Not a terminal state
        return None


def test_play(seed: int, *moves: str):
    random.seed(seed)
    queue = collections.deque(moves)
    global input

    def input(prompt: str) -> str:
        print(prompt, end="")
        if queue:
            move = queue.popleft()
            print(move)
            return move
        else:
            sys.exit("End of test play reached before game was finished.")

    print("\n" + "_" * 70)
    main()

    if queue:
        sys.exit(f"Exit: Game has finished, but moves are pending: {moves}")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main()
    elif len(sys.argv) > 2:
        random.seed(int(sys.argv[1]))
        test_play(int(sys.argv[1]), *sys.argv[2:])
    else:
        script = sys.argv[0]
        print(
            "Performing automated testplay.",
            f"  - Run as `{script} ANYTHING` to play interactively.",
            f"  - Run as `{script} SEED [MOVE ...]` to run non-interactively with",
            "    SEED (an integer) determining the sequence of random choices among",
            "    equivalent options by the opponent.",
            sep="\n",
        )
        # normal play
        test_play(0, "A3", "B3", "A1", "C2", "B1")

        # Test with some invalid inputs
        test_play(
            1,
            "B2",
            "B2",  # attempt to reuse field
            "",  # empty input
            "hello world",  # invalid input
            "X0",  # invalid input
            "A2",
            "B3",
            "C3",
            "C1",
        )

        # Intentionally lose
        test_play(2, "B1", "A2", "C3", "B3")

        # Aborted game
        test_play(3, "B2")
