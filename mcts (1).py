"""
Black Hole MCTS Engine  —  v2.1
================================
A Monte Carlo Tree Search AI for the Black Hole combinatorial game
played on a 21-cell triangular lattice.

Game Rules:
  - 2 players each place tiles numbered 1-10 (20 total tiles)
  - One cell remains empty  —  the Black Hole
  - Player whose tiles sum LESS adjacent to the Black Hole wins
  - Tiebreaker: Ring-2 sum, then global total sum (lexicographic)

Authors: KGTS Research Intras · Group 6
  Sumit Kundu · Sai Amrit · Laxmi Maurya · Prathmesh Ipper · Deep Mitra
"""

import math
import random

# ---------------------------------------------------------------------------
# Board layout  —  21-cell triangular lattice
#
#   Row 0:        0
#   Row 1:      1   2
#   Row 2:    3   4   5
#   Row 3:  6   7   8   9
#   Row 4: 10  11  12  13  14
#   Row 5: 15  16  17  18  19  20
# ---------------------------------------------------------------------------

NCELLS = 21
EMPTY  = 0      # sentinel: cell is unoccupied
P1     = 1      # Player 1
P2     = 2      # Player 2

# ---------------------------------------------------------------------------
# 1. ADJACENCY  —  precompute the hex-neighbour map
# ---------------------------------------------------------------------------

def _rowcol(idx: int):
    """Return (row, col) for cell index using triangular-row layout."""
    row = 0
    while idx >= row + 1:
        idx -= (row + 1)
        row += 1
    return row, idx


def setupadj() -> dict[int, list[int]]:
    """
    Precompute adjacency map for all 21 cells.
    Each cell has up to 6 hexagonal neighbours.
    Returns adjmap: {cell_index: [neighbour_indices]}
    """
    # Build index  →  (row, col) and reverse lookup
    pos = {}
    rev = {}
    for i in range(NCELLS):
        r, c = _rowcol(i)
        pos[i] = (r, c)
        rev[(r, c)] = i

    adjmap: dict[int, list[int]] = {}
    for i in range(NCELLS):
        r, c = pos[i]
        # Six hex-grid directions on a triangular lattice:
        candidates = [
            (r - 1, c - 1), (r - 1, c),      # upper-left, upper-right
            (r,     c - 1), (r,     c + 1),   # left, right
            (r + 1, c),     (r + 1, c + 1),   # lower-left, lower-right
        ]
        adjmap[i] = [rev[nb] for nb in candidates if nb in rev]

    return adjmap


ADJMAP = setupadj()


# ---------------------------------------------------------------------------
# 2. MOVE GENERATION
# ---------------------------------------------------------------------------

def getms(board: list[int]) -> list[int]:
    """
    Return list of empty cell indices (legal placement positions).
    A legal move is any cell that is currently EMPTY (value == 0).
    """
    return [i for i in range(NCELLS) if board[i] == EMPTY]


# ---------------------------------------------------------------------------
# 3. IMMUTABLE STATE TRANSITION
# ---------------------------------------------------------------------------

def perfmove(board: list[int],
             p1_tile: int,
             p2_tile: int,
             active: int,
             moves_made: int,
             cell: int):
    """
    Apply a placement to *cell* for the active player.
    Returns (new_board, new_p1_tile, new_p2_tile, new_active, new_moves_made).

    Never mutates board in-place  —  always creates a shallow list copy,
    enabling safe tree branching without side effects.
    """
    nb = list(board)                       # O(n) shallow copy

    if active == P1:
        nb[cell] = p1_tile
        nt1 = p1_tile + 1
        nt2 = p2_tile
    else:
        nb[cell] = -p2_tile                # P2 tiles stored negative for separation
        nt1 = p1_tile
        nt2 = p2_tile + 1

    na     = P2 if active == P1 else P1
    nmade  = moves_made + 1
    return nb, nt1, nt2, na, nmade


# ---------------------------------------------------------------------------
# 4. SCORING
# ---------------------------------------------------------------------------

def getringscore(board: list[int], ring_cells: list[int]) -> tuple[int, int]:
    """
    Sum P1 and P2 tile values separately for a given ring of cells.
    P1 tiles are stored positive; P2 tiles are stored negative.
    Returns (p1_sum, p2_sum).
    """
    p1_sum = sum(v      for i in ring_cells if (v := board[i]) > 0)
    p2_sum = sum(abs(v) for i in ring_cells if board[i] < 0)
    return p1_sum, p2_sum


def getwinner(board: list[int]) -> int:
    """
    Determine winner using lexicographic priority vector V = [S1, S2, Stotal].

    1. Find the Black Hole (the single empty cell).
    2. Score Ring-1  =  immediate neighbours of the Black Hole.
    3. If tied, score Ring-2  =  neighbours-of-neighbours (excluding Ring-1 & BH).
    4. If still tied, score all tiles globally.

    Lower sum wins.  Returns P1 (1) or P2 (2), or 0 for a true draw.
    """
    # Step 1  —  locate the Black Hole
    bh = next((i for i in range(NCELLS) if board[i] == EMPTY), None)
    if bh is None:
        # No empty cell found; fall back to global sum
        bh = -1

    # Step 2  —  Ring 1
    ring1 = ADJMAP.get(bh, []) if bh != -1 else []
    s1_p1, s1_p2 = getringscore(board, ring1)
    if s1_p1 != s1_p2:
        return P1 if s1_p1 < s1_p2 else P2

    # Step 3  —  Ring 2 (neighbours of ring-1, excluding ring-1 and BH)
    ring1_set = set(ring1) | {bh}
    ring2 = list({nb for c in ring1 for nb in ADJMAP[c]} - ring1_set)
    s2_p1, s2_p2 = getringscore(board, ring2)
    if s2_p1 != s2_p2:
        return P1 if s2_p1 < s2_p2 else P2

    # Step 4  —  global tile sum
    all_cells = list(range(NCELLS))
    sg_p1, sg_p2 = getringscore(board, all_cells)
    if sg_p1 != sg_p2:
        return P1 if sg_p1 < sg_p2 else P2

    return 0   # true draw


# ---------------------------------------------------------------------------
# 5. UCB1 COMPUTATION
# ---------------------------------------------------------------------------

def ucbval(wins: int, visits: int, parent_visits: int,
           c: float = math.sqrt(2)) -> float:
    """
    UCB1 formula:
        UCT(s, a)  =  Wa/Na  +  c * sqrt( ln(Np) / Na )

    Unvisited nodes (visits == 0) return infinity, guaranteeing
    they are explored before any already-visited node.
    """
    if visits == 0:
        return float('inf')
    exploitation = wins / visits
    exploration  = c * math.sqrt(math.log(parent_visits) / visits)
    return exploitation + exploration


# ---------------------------------------------------------------------------
# 6. CORE MCTS LOOP
# ---------------------------------------------------------------------------

def runmcts(board: list[int],
            p1_tile: int,
            p2_tile: int,
            active: int,
            moves_made: int,
            iterations: int = 10_000) -> int:
    """
    Run N iterations of Select → Expand → Simulate → Backpropagate.

    Tree is stored as a flat dict  —  keys are state tuples, values are:
        [wins, visits, untried_moves, children_map]

    Returns the best move (cell index) for the active player.
    """
    # -----------------------------------------------------------------------
    # Build the root state key
    # -----------------------------------------------------------------------
    rootkey = (tuple(board), p1_tile, p2_tile, active, moves_made)

    tree: dict = {}

    if rootkey not in tree:
        tree[rootkey] = [0, 0, getms(board), {}]

    # -----------------------------------------------------------------------
    # Main MCTS loop
    # -----------------------------------------------------------------------
    for _ in range(iterations):
        currkey = rootkey
        path: list[tuple] = []          # (state_key, move) pairs traversed

        # -------------------------------------------------------------------
        # PHASE 1 — SELECTION
        # Traverse while fully expanded (no untried moves) AND non-terminal
        # -------------------------------------------------------------------
        while not tree[currkey][2] and tree[currkey][3]:
            bestm, bestv = -1, -1.0
            for m, childkey in tree[currkey][3].items():
                v = ucbval(
                    tree[childkey][0],   # wins
                    tree[childkey][1],   # visits
                    tree[currkey][1]     # parent visits
                )
                if v > bestv:
                    bestv, bestm = v, m

            path.append((currkey, bestm))
            currkey = tree[currkey][3][bestm]

        # -------------------------------------------------------------------
        # PHASE 2 — EXPANSION
        # If the current node has untried moves, pop one and expand it
        # -------------------------------------------------------------------
        if tree[currkey][2]:
            m = tree[currkey][2].pop()      # remove one untried move
            path.append((currkey, m))

            # Generate new state via immutable transition
            nb, nt1, nt2, na, nmade = perfmove(
                list(currkey[0]), currkey[1], currkey[2], currkey[3], currkey[4], m
            )
            nextkey = (tuple(nb), nt1, nt2, na, nmade)

            # Link child into parent's children map
            tree[currkey][3][m] = nextkey

            # Initialize new node: 0 wins, 0 visits, legal moves, empty children
            tree[nextkey] = [0, 0, getms(nb), {}]
            currkey = nextkey              # move focus to newly expanded node

        # -------------------------------------------------------------------
        # PHASE 3 — SIMULATION (Rollout)
        # Play random moves from the expanded node until terminal state
        # -------------------------------------------------------------------
        sb    = list(currkey[0])
        st1   = currkey[1]
        st2   = currkey[2]
        sa    = currkey[3]
        smade = currkey[4]

        while True:
            moves = getms(sb)
            if not moves:
                break                      # terminal state reached
            m = random.choice(moves)       # uniform random rollout policy
            sb, st1, st2, sa, smade = perfmove(sb, st1, st2, sa, smade, m)

        win = getwinner(sb)               # evaluate the terminal board

        # -------------------------------------------------------------------
        # PHASE 4 — BACKPROPAGATION
        # Walk back up path, updating wins and visits for every ancestor
        # -------------------------------------------------------------------
        # 4a. Update the leaf node itself
        tree[currkey][1] += 1             # increment visits
        prevp = P1 if currkey[3] == P2 else P2   # player who just played
        if win == prevp:
            tree[currkey][0] += 1         # increment wins

        # 4b. Walk backward up the stored path to the root
        for pk, pm in reversed(path):
            tree[pk][1] += 1              # increment parent visits
            prevp = P1 if pk[3] == P2 else P2
            if win == prevp:
                tree[pk][0] += 1          # increment parent wins

    # -----------------------------------------------------------------------
    # TERMINATION — choose the child of the root with highest visit count
    # (robust estimator; not highest win rate)
    # -----------------------------------------------------------------------
    return best_child(tree, rootkey)


def best_child(tree: dict, rootkey) -> int:
    """Return the move (cell) with the most visits among root's children."""
    children = tree[rootkey][3]
    if not children:
        # Fallback: pick any legal move
        return random.choice(getms(list(rootkey[0])))
    return max(children, key=lambda c: tree[children[c]][1])


# ---------------------------------------------------------------------------
# 7. GAME LOOP HELPERS
# ---------------------------------------------------------------------------

def print_board(board: list[int]) -> None:
    """Pretty-print the 21-cell triangular board."""
    idx = 0
    for row in range(6):
        indent = "  " * (5 - row)
        cells  = []
        for _ in range(row + 1):
            v = board[idx]
            if v == EMPTY:
                cells.append("  .")
            elif v > 0:
                cells.append(f" P1{v:2d}" if False else f"  {v:2d}")
            else:
                cells.append(f"({abs(v):2d})")
            idx += 1
        print(indent + "  ".join(cells))
    print()


def human_move(board: list[int], player: int, tile: int) -> int:
    """Prompt a human player to choose a cell."""
    legal = getms(board)
    print(f"Player {player} — place tile [{tile}]. Legal cells: {legal}")
    while True:
        try:
            cell = int(input("  Enter cell number: "))
            if cell in legal:
                return cell
            print("  Invalid cell. Try again.")
        except ValueError:
            print("  Please enter an integer.")


def play_game(mode: str = "human_vs_ai",
              ai_player: int = P2,
              iterations: int = 10_000) -> None:
    """
    Full game loop.

    mode:
        'human_vs_ai'  —  human is P1, AI is P2  (or vice-versa)
        'ai_vs_ai'     —  both players are AI
    """
    board      = [EMPTY] * NCELLS
    p1_tile    = 1
    p2_tile    = 1
    active     = P1
    moves_made = 0

    print("=" * 50)
    print("  BLACK HOLE — MCTS Engine v2.1")
    print("=" * 50)
    print_board(board)

    while True:
        legal = getms(board)
        if not legal:
            break

        tile = p1_tile if active == P1 else p2_tile

        if mode == "ai_vs_ai" or active == ai_player:
            print(f"  AI (Player {active}) thinking … ({iterations} iterations)")
            cell = runmcts(board, p1_tile, p2_tile, active, moves_made, iterations)
            print(f"  AI places tile [{tile}] on cell {cell}")
        else:
            cell = human_move(board, active, tile)

        board, p1_tile, p2_tile, active, moves_made = perfmove(
            board, p1_tile, p2_tile, active, moves_made, cell
        )
        print_board(board)

    # -----------------------------------------------------------------------
    # End of game — determine winner
    # -----------------------------------------------------------------------
    winner = getwinner(board)
    bh     = next((i for i in range(NCELLS) if board[i] == EMPTY), -1)
    ring1  = ADJMAP.get(bh, [])
    s1_p1, s1_p2 = getringscore(board, ring1)

    print("=" * 50)
    print(f"  BLACK HOLE is at cell {bh}")
    print(f"  Ring-1 sum  →  P1: {s1_p1}   P2: {s1_p2}")
    if winner == 0:
        print("  RESULT: Draw!")
    else:
        print(f"  WINNER: Player {winner}  🎉")
    print("=" * 50)


# ---------------------------------------------------------------------------
# 8. ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Default: Human (P1) vs AI (P2) — 10,000 iterations
    mode       = "human_vs_ai"
    ai_player  = P2
    iterations = 10_000

    if len(sys.argv) > 1:
        if sys.argv[1] == "ai":
            mode = "ai_vs_ai"
        elif sys.argv[1] == "human_p2":
            ai_player = P1
    if len(sys.argv) > 2:
        try:
            iterations = int(sys.argv[2])
        except ValueError:
            pass

    print(f"Mode: {mode}   |   AI player: {ai_player}   |   Iterations: {iterations}")
    play_game(mode=mode, ai_player=ai_player, iterations=iterations)
