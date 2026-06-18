"""
agent.py
Hybrydowy agent grajacy w Sapera = SOLVER LOGICZNY + DEEP Q-NETWORK.

Idea (bonus do projektu):
  - W kazdej turze najpierw uruchamiany jest solver logiczny. Jesli rozpoznaje
    typowa sytuacje i potrafi wskazac pole NA PEWNO bezpieczne lub NA PEWNO
    z mina, agent wykonuje ten pewny ruch (zero ryzyka).
  - Dopiero gdy logika nie wystarcza (sytuacja niejednoznaczna, konieczne
    zgadywanie), decyzje przejmuje siec DEEP Q-NETWORK: wybiera pole o
    najwyzszej wartosci Q sposrod pol legalnych.
"""

import numpy as np

from solver import find_certain_move


class HybridAgent:
    def __init__(self, dqn, size):
        self.dqn = dqn          
        self.size = size

    def _state_vector(self, game):
        vis = game.visible_state()
        s = np.empty(self.size * self.size)
        i = 0
        for r in range(self.size):
            for c in range(self.size):
                v = vis[r][c]
                s[i] = -1.0 if v < 0 else v / 8.0
                i += 1
        return s

    def _dqn_guess(self, game):
        """Zgadywanie: pole o najwyzszej wartosci Q sposrod pol zakrytych."""
        n = self.size * self.size
        legal = np.array([0.0 if game.revealed[i // self.size][i % self.size]
                          or game.flagged[i // self.size][i % self.size]
                          else 1.0 for i in range(n)])
        if legal.sum() == 0:
            return None
        q = self.dqn.predict(self._state_vector(game)[None, :])[0]
        a = int(np.argmax(np.where(legal > 0, q, -1e9)))
        return (a // self.size, a % self.size)

    def next_move(self, game):
        if game.first_click:
            return {'action': 'reveal', 'cell': (self.size // 2, self.size // 2),
                    'source': 'solver'}

        move = find_certain_move(game)
        if move is not None:
            if move['type'] == 'safe':
                return {'action': 'reveal', 'cell': move['cells'][0],
                        'source': 'solver'}
            else:   
                return {'action': 'flag', 'cell': move['cells'][0],
                        'source': 'solver'}

       
        cell = self._dqn_guess(game)
        if cell is None:
            return None
        return {'action': 'reveal', 'cell': cell, 'source': 'dqn'}

    def play_game(self, game):
        stats = {'won': False, 'solver_moves': 0, 'dqn_moves': 0, 'steps': 0}
        guard = 0
        while not game.game_over and guard < self.size * self.size * 4:
            guard += 1
            move = self.next_move(game)
            if move is None:
                break
            r, c = move['cell']
            if move['action'] == 'flag':
                game.toggle_flag(r, c)
                stats['solver_moves'] += 1
                continue
            if move['source'] == 'solver':
                stats['solver_moves'] += 1
            else:
                stats['dqn_moves'] += 1
            stats['steps'] += 1
            game.reveal(r, c)
        stats['won'] = game.won
        return stats
