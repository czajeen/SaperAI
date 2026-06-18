"""
environment.py
Srodowisko treningowe

Stan: wektor size*size, gdzie:
    pole zakryte  -> -1.0
    pole odkryte  ->  liczba_sasiadow / 8  (wartosci 0.0 ... 1.0)

Akcja: indeks pola do odkrycia (0 ... size*size-1).

Nagrody:
    +10.0  wygrana (odkryto wszystkie bezpieczne pola)
    -1.0  trafienie w mine
    +0.3  odkrycie bezpiecznego pola
    -0.3  klikniecie pola juz odkrytego (akcja nielegalna)
"""

import numpy as np
from minesweeper import Minesweeper, BOARD_CONFIGS

# stale nagrod
R_WIN = 10.0
R_LOSE = -1.0
R_SAFE = 0.15        # mala nagroda za kazde bezpieczne pole (zachecanie do gry)
R_PROGRESS = 0.05    # dodatkowa premia proporcjonalna do nowo odkrytych pol
R_ILLEGAL = -1.0     # silna kara za ruch nielegalny (pole juz odkryte)


class MinesweeperEnv:
    def __init__(self, size=5, seed=None):
        self.size = size
        self.n_actions = size * size
        self.game = Minesweeper(size=size, seed=seed)

    def reset(self):
        self.game.reset()
        first = np.random.randint(self.n_actions)
        self.game.reveal(first // self.size, first % self.size)
        return self.get_state()

    def get_state(self):
        vis = self.game.visible_state()
        s = np.empty(self.n_actions, dtype=np.float64)
        i = 0
        for r in range(self.size):
            for c in range(self.size):
                v = vis[r][c]
                s[i] = -1.0 if v < 0 else v / 8.0
                i += 1
        return s

    def legal_mask(self):
        m = np.zeros(self.n_actions)
        for r in range(self.size):
            for c in range(self.size):
                if not self.game.revealed[r][c]:
                    m[r * self.size + c] = 1.0
        return m

    def frontier_mask(self):
        m = np.zeros(self.n_actions)
        for r in range(self.size):
            for c in range(self.size):
                if self.game.revealed[r][c] or self.game.flagged[r][c]:
                    continue
                if any(self.game.revealed[rr][cc]
                       for rr, cc in self.game.neighbors(r, c)):
                    m[r * self.size + c] = 1.0
        return m

    def mine_labels(self):
        lab = np.empty(self.n_actions)
        for r in range(self.size):
            for c in range(self.size):
                lab[r * self.size + c] = 0.0 if self.game.mines[r][c] else 1.0
        return lab

    def step(self, action):
        r, c = action // self.size, action % self.size
        if self.game.revealed[r][c]:
            return self.get_state(), R_ILLEGAL, False
        before = self.game.revealed_count
        result = self.game.reveal(r, c)
        if result == 'mine':
            return self.get_state(), R_LOSE, True
        if result == 'win':
            return self.get_state(), R_WIN, True
        newly = self.game.revealed_count - before
        reward = R_SAFE + R_PROGRESS * newly
        return self.get_state(), reward, False
