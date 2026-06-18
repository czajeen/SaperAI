"""
minesweeper.py
Logika gry Saper.

Rozmiary plansz i liczba bomb (prawdopodobienstwo trafienia ~15%):
  5x5 -> 25 pol  * 0.15 = 3.75  -> 4 bomby  (16.0%)
  7x7 -> 49 pol  * 0.15 = 7.35  -> 7 bomb   (14.3%)
  9x9 -> 81 pol  * 0.15 = 12.15 -> 12 bomb  (14.8%)
"""

import random

BOARD_CONFIGS = {5: 4, 7: 7, 9: 12}

COVERED = -1   
FLAGGED = -2   
MINE = 9       


class Minesweeper:
    """Stan jednej rozgrywki w Sapera."""

    def __init__(self, size=5, n_mines=None, seed=None):
        self.size = size
        self.n_mines = n_mines if n_mines is not None else BOARD_CONFIGS[size]
        self.rng = random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        """Rozpoczyna nowa gre (miny losowane przy pierwszym kliknieciu)."""
        n = self.size
        self.mines = [[False] * n for _ in range(n)]      # ukryte polozenie min
        self.numbers = [[0] * n for _ in range(n)]        # liczby sasiadujacych min
        self.revealed = [[False] * n for _ in range(n)]   # pola odkryte
        self.flagged = [[False] * n for _ in range(n)]    # pola oflagowane
        self.first_click = True   # pierwsze klikniecie nigdy nie trafia w mine
        self.game_over = False
        self.won = False
        self.revealed_count = 0

    # ------------------------------------------------------------------
    def _place_mines(self, safe_r, safe_c):
        cells = [(r, c) for r in range(self.size) for c in range(self.size)
                 if (r, c) != (safe_r, safe_c)]
        for (r, c) in self.rng.sample(cells, self.n_mines):
            self.mines[r][c] = True
        # policz liczby sasiadow
        for r in range(self.size):
            for c in range(self.size):
                self.numbers[r][c] = sum(
                    self.mines[rr][cc] for rr, cc in self.neighbors(r, c))

    def neighbors(self, r, c):
        out = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.size and 0 <= cc < self.size:
                    out.append((rr, cc))
        return out

    # ------------------------------------------------------------------
    def reveal(self, r, c):
        if self.game_over or self.revealed[r][c] or self.flagged[r][c]:
            return 'ignored'

        if self.first_click:
            self._place_mines(r, c)
            self.first_click = False

        if self.mines[r][c]:
            self.revealed[r][c] = True
            self.game_over = True
            return 'mine'

        self._flood_fill(r, c)

        total_safe = self.size * self.size - self.n_mines
        if self.revealed_count == total_safe:
            self.game_over = True
            self.won = True
            return 'win'
        return 'ok'

    def _flood_fill(self, r, c):
        stack = [(r, c)]
        while stack:
            rr, cc = stack.pop()
            if self.revealed[rr][cc] or self.flagged[rr][cc]:
                continue
            self.revealed[rr][cc] = True
            self.revealed_count += 1
            if self.numbers[rr][cc] == 0:
                for nb in self.neighbors(rr, cc):
                    if not self.revealed[nb[0]][nb[1]]:
                        stack.append(nb)

    def toggle_flag(self, r, c):
        if self.game_over or self.revealed[r][c]:
            return
        self.flagged[r][c] = not self.flagged[r][c]

    def flags_count(self):
        return sum(sum(row) for row in self.flagged)

    # ------------------------------------------------------------------
    def visible_state(self):
        """Widoczny stan planszy jako lista 2D:
        COVERED (-1) zakryte, FLAGGED (-2) flaga, 0-8 liczba, MINE (9) odkryta mina."""
        out = []
        for r in range(self.size):
            row = []
            for c in range(self.size):
                if self.revealed[r][c]:
                    row.append(MINE if self.mines[r][c] else self.numbers[r][c])
                elif self.flagged[r][c]:
                    row.append(FLAGGED)
                else:
                    row.append(COVERED)
            out.append(row)
        return out
