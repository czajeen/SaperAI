"""
gui.py
Graficzny interfejs Sapera w stylu Windows XP (pygame).
Sterowanie:
    Lewy przycisk myszy   - odkrycie pola
    Prawy przycisk myszy  - flaga (zaznaczenie bomby)
    Buzka                 - reset gry
    Klawisze 1 / 2 / 3    - rozmiar planszy 5x5 / 7x7 / 9x9
    Klawisz A             - tryb AI: wytrenowany agent gra sam
                            (wymaga pliku model_<size>x<size>.npz)

Uruchomienie:  python gui.py
"""

import os
import sys
import time

import numpy as np
import pygame

from minesweeper import Minesweeper, BOARD_CONFIGS
from network import TwoLayerNet, ClassifierNet
from solver import find_certain_move

CELL = 32                      # rozmiar pola w pikselach
TOP_PANEL = 52                 # wysokosc gornego panelu (liczniki + buzka)
MARGIN = 10                    # margines ramki okna
GRAY = (192, 192, 192)         # klasyczna szarosc tla
DARK = (128, 128, 128)         # cien ramki 3D
LIGHT = (255, 255, 255)        # swiatlo ramki 3D
LCD_BG = (0, 0, 0)             # tlo licznikow LCD
LCD_FG = (255, 0, 0)           # czerwone cyfry LCD
MINE_BG_HIT = (255, 0, 0)      # tlo trafionej miny

NUM_COLORS = {1: (0, 0, 255), 2: (0, 128, 0), 3: (255, 0, 0),
              4: (0, 0, 128), 5: (128, 0, 0), 6: (0, 128, 128),
              7: (0, 0, 0), 8: (128, 128, 128)}

AI_MOVE_DELAY = 0.45           


def bevel(surf, rect, raised=True, w=2):
    x, y, ww, hh = rect
    c1, c2 = (LIGHT, DARK) if raised else (DARK, LIGHT)
    for i in range(w):
        pygame.draw.line(surf, c1, (x + i, y + i), (x + ww - 1 - i, y + i))
        pygame.draw.line(surf, c1, (x + i, y + i), (x + i, y + hh - 1 - i))
        pygame.draw.line(surf, c2, (x + i, y + hh - 1 - i),
                         (x + ww - 1 - i, y + hh - 1 - i))
        pygame.draw.line(surf, c2, (x + ww - 1 - i, y + i),
                         (x + ww - 1 - i, y + hh - 1 - i))


class SaperGUI:
    def __init__(self, size=9):
        pygame.init()
        self.font_num = pygame.font.SysFont('arial', 20, bold=True)
        self.font_lcd = pygame.font.SysFont('couriernew', 30, bold=True)
        self.font_small = pygame.font.SysFont('arial', 12)
        self.ai_mode = False        
        self.ai_kind = 'hybrid'     
        self.net = None             
        self.clf = None             
        self.hyb = None             
        self.last_source = None     
        self.last_cell = None       
        self.last_ai_move = 0.0
        self.set_size(size)

    def set_size(self, size):
        self.size = size
        self.game = Minesweeper(size=size)
        self.start_time = None
        self.elapsed = 0
        w = size * CELL + 2 * MARGIN
        h = size * CELL + TOP_PANEL + 3 * MARGIN
        self.screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption(
            f'Saper AI  {size}x{size}  ({self.game.n_mines} min)')
        self.try_load_model()

    def try_load_model(self):
        n = self.size * self.size
        sz = f'{self.size}x{self.size}'
        if os.path.exists(f'model_{sz}.npz'):
            self.net = TwoLayerNet(n, 128, n); self.net.load(f'model_{sz}.npz')
        else:
            self.net = None
        if os.path.exists(f'classifier_{sz}.npz'):
            self.clf = ClassifierNet(n, 128); self.clf.load(f'classifier_{sz}.npz')
        else:
            self.clf = None
        if os.path.exists(f'hybrid_{sz}.npz'):
            self.hyb = TwoLayerNet(n, 128, n); self.hyb.load(f'hybrid_{sz}.npz')
        else:
            self.hyb = None
        if self.net is None and self.clf is None and self.hyb is None:
            self.ai_mode = False
        avail = {'hybrid': self.hyb, 'dqn': self.net, 'clf': self.clf}
        if avail.get(self.ai_kind) is None:
            for k in ('hybrid', 'dqn', 'clf'):
                if avail[k] is not None:
                    self.ai_kind = k; break

    def reset(self):
        self.game.reset()
        self.start_time = None
        self.elapsed = 0
        self.last_cell = None
        self.last_source = None

    def state_vector(self):
        vis = self.game.visible_state()
        s = np.empty(self.size * self.size)
        i = 0
        for r in range(self.size):
            for c in range(self.size):
                v = vis[r][c]
                s[i] = -1.0 if v < 0 else v / 8.0
                i += 1
        return s

    def ai_step(self):
        n = self.size * self.size
        if self.game.game_over:
            return
        if self.game.first_click:           
            r, c = self.size // 2, self.size // 2
            if self.start_time is None:
                self.start_time = time.time()
            self.last_source = 'solver'; self.last_cell = (r, c)
            self.game.reveal(r, c)
            return

        legal = np.array([0.0 if self.game.revealed[i // self.size][i % self.size]
                          or self.game.flagged[i // self.size][i % self.size]
                          else 1.0 for i in range(n)])
        if legal.sum() == 0:
            return
        if self.start_time is None:
            self.start_time = time.time()

        if self.ai_kind == 'hybrid':
            mv = find_certain_move(self.game)
            if mv is not None:
                r, c = mv['cells'][0]
                self.last_source = 'solver'; self.last_cell = (r, c)
                if mv['type'] == 'mine':
                    self.game.toggle_flag(r, c)      
                else:
                    self.game.reveal(r, c)          
                return
            net = self.hyb if self.hyb is not None else self.net
            q = net.predict(self.state_vector()[None, :])[0]
            a = int(np.argmax(np.where(legal > 0, q, -1e9)))
            self.last_source = 'dqn'; self.last_cell = (a // self.size, a % self.size)
            self.game.reveal(a // self.size, a % self.size)
            return

        if self.ai_kind == 'dqn':
            q = self.net.predict(self.state_vector()[None, :])[0]
            a = int(np.argmax(np.where(legal > 0, q, -1e9)))
        else: 
            p = self.clf.predict(self.state_vector()[None, :])[0]
            front = self._frontier_mask()
            if front.sum() > 0:
                a = int(np.argmin(np.where(front > 0, p, 2.0)))
            else:
                a = int(np.argmin(np.where(legal > 0, p, 2.0)))
        self.last_source = 'dqn' if self.ai_kind == 'dqn' else 'clf'
        self.last_cell = (a // self.size, a % self.size)
        r, c = a // self.size, a % self.size
        self.game.flagged[r][c] = False
        self.game.reveal(r, c)

    def _frontier_mask(self):
        n = self.size * self.size
        m = np.zeros(n)
        for r in range(self.size):
            for c in range(self.size):
                if self.game.revealed[r][c]:
                    continue
                if any(self.game.revealed[rr][cc]
                       for rr, cc in self.game.neighbors(r, c)):
                    m[r * self.size + c] = 1.0
        return m

    def cell_rect(self, r, c):
        return (MARGIN + c * CELL, TOP_PANEL + 2 * MARGIN + r * CELL,
                CELL, CELL)

    def draw_lcd(self, value, x, y):
        txt = f'{max(-99, min(999, value)):03d}'
        surf = self.font_lcd.render(txt, True, LCD_FG)
        rect = pygame.Rect(x, y, surf.get_width() + 8, 36)
        pygame.draw.rect(self.screen, LCD_BG, rect)
        bevel(self.screen, rect, raised=False, w=1)
        self.screen.blit(surf, (x + 4, y + 2))
        return rect.width

    def draw_smiley(self, rect):
        bevel(self.screen, rect, raised=True, w=2)
        cx, cy = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
        pygame.draw.circle(self.screen, (255, 220, 0), (cx, cy), 13)
        pygame.draw.circle(self.screen, (0, 0, 0), (cx, cy), 13, 1)
        if self.game.won:        
            pygame.draw.circle(self.screen, (0, 0, 0), (cx - 5, cy - 3), 4)
            pygame.draw.circle(self.screen, (0, 0, 0), (cx + 5, cy - 3), 4)
            pygame.draw.line(self.screen, (0, 0, 0), (cx - 9, cy - 4), (cx + 9, cy - 4), 2)
            pygame.draw.arc(self.screen, (0, 0, 0), (cx - 6, cy, 12, 8), 3.34, 6.08, 2)
        elif self.game.game_over:  
            for dx in (-5, 5):
                pygame.draw.line(self.screen, (0, 0, 0), (cx + dx - 2, cy - 6), (cx + dx + 2, cy - 2), 2)
                pygame.draw.line(self.screen, (0, 0, 0), (cx + dx + 2, cy - 6), (cx + dx - 2, cy - 2), 2)
            pygame.draw.arc(self.screen, (0, 0, 0), (cx - 6, cy + 3, 12, 8), 0.2, 2.94, 2)
        else:                    
            pygame.draw.circle(self.screen, (0, 0, 0), (cx - 4, cy - 4), 2)
            pygame.draw.circle(self.screen, (0, 0, 0), (cx + 4, cy - 4), 2)
            pygame.draw.arc(self.screen, (0, 0, 0), (cx - 7, cy - 4, 14, 11), 3.34, 6.08, 2)

    def draw_mine(self, rect):
        cx, cy = rect[0] + CELL // 2, rect[1] + CELL // 2
        pygame.draw.circle(self.screen, (0, 0, 0), (cx, cy), 7)
        for dx, dy in ((0, 11), (11, 0), (8, 8), (8, -8)):
            pygame.draw.line(self.screen, (0, 0, 0),
                             (cx - dx, cy - dy), (cx + dx, cy + dy), 2)
        pygame.draw.circle(self.screen, (255, 255, 255), (cx - 2, cy - 2), 2)

    def draw_flag(self, rect):
        cx, cy = rect[0] + CELL // 2, rect[1] + CELL // 2
        pygame.draw.line(self.screen, (0, 0, 0), (cx, cy - 8), (cx, cy + 8), 2)
        pygame.draw.line(self.screen, (0, 0, 0), (cx - 6, cy + 8), (cx + 6, cy + 8), 3)
        pygame.draw.polygon(self.screen, (255, 0, 0),
                            [(cx, cy - 8), (cx - 9, cy - 4), (cx, cy)])

    def draw(self):
        self.screen.fill(GRAY)
        w = self.screen.get_width()
        bevel(self.screen, (0, 0, w, self.screen.get_height()), raised=True, w=3)

        panel = (MARGIN, MARGIN, w - 2 * MARGIN, TOP_PANEL)
        bevel(self.screen, panel, raised=False, w=2)

        self.draw_lcd(self.game.n_mines - self.game.flags_count(),
                      MARGIN + 8, MARGIN + 8)
        if self.start_time and not self.game.game_over:
            self.elapsed = int(time.time() - self.start_time)
        t_txt = f'{max(0, min(999, self.elapsed)):03d}'
        t_surf = self.font_lcd.render(t_txt, True, LCD_FG)
        tx = w - MARGIN - 8 - t_surf.get_width() - 8
        self.draw_lcd(self.elapsed, tx, MARGIN + 8)

        
        self.smiley_rect = pygame.Rect(w // 2 - 17, MARGIN + 9, 34, 34)
        self.draw_smiley(self.smiley_rect)

        
        vis = self.game.visible_state()
        for r in range(self.size):
            for c in range(self.size):
                rect = self.cell_rect(r, c)
                v = vis[r][c]
                if v == -1 or v == -2:          
                    pygame.draw.rect(self.screen, GRAY, rect)
                    bevel(self.screen, rect, raised=True, w=3)
                    if v == -2:
                        self.draw_flag(rect)
                    elif self.game.game_over and self.game.mines[r][c]:
                        pygame.draw.rect(self.screen, GRAY, rect)
                        bevel(self.screen, rect, raised=False, w=1)
                        self.draw_mine(rect)
                else:                            
                    bg = MINE_BG_HIT if v == 9 else GRAY
                    pygame.draw.rect(self.screen, bg, rect)
                    pygame.draw.rect(self.screen, DARK, rect, 1)
                    if v == 9:
                        self.draw_mine(rect)
                    elif v > 0:
                        s = self.font_num.render(str(v), True, NUM_COLORS[v])
                        self.screen.blit(s, (rect[0] + (CELL - s.get_width()) // 2,
                                             rect[1] + (CELL - s.get_height()) // 2))
                if self.ai_mode and self.last_cell == (r, c) and self.last_source:
                    col = (0, 170, 0) if self.last_source == 'solver' else (255, 140, 0)
                    pygame.draw.rect(self.screen, col, rect, 3)

        if self.ai_mode:
            names = {'hybrid': 'solver + DQN', 'dqn': 'Deep Q-Network',
                     'clf': 'klasyfikator min'}
            info = f"AI: {names[self.ai_kind]}"
            if self.ai_kind == 'hybrid':
                info += '   [zielony=solver  pomaranczowy=DQN]'
            info += '   A:wyl  D:zmien'
        elif self.net is None and self.clf is None and self.hyb is None:
            info = f'1/2/3: rozmiar   (brak modelu dla {self.size}x{self.size})'
        else:
            info = '1/2/3: rozmiar   A: tryb AI   D: zmien siec'
        s = self.font_small.render(info, True, (60, 60, 60))
        self.screen.blit(s, (MARGIN, self.screen.get_height() - MARGIN - 14))
        pygame.display.flip()

    def handle_click(self, pos, button):
        if self.smiley_rect.collidepoint(pos) and button == 1:
            self.reset()
            return
        if self.game.game_over or self.ai_mode:
            return
        x, y = pos
        c = (x - MARGIN) // CELL
        r = (y - TOP_PANEL - 2 * MARGIN) // CELL
        if not (0 <= r < self.size and 0 <= c < self.size):
            return
        if self.start_time is None:
            self.start_time = time.time()
        if button == 1:
            self.game.reveal(r, c)      
        elif button == 3:
            self.game.toggle_flag(r, c)   

    def run(self):
        clock = pygame.time.Clock()
        while True:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    pygame.quit(); sys.exit()
                elif e.type == pygame.MOUSEBUTTONDOWN:
                    self.handle_click(e.pos, e.button)
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_1:
                        self.set_size(5)
                    elif e.key == pygame.K_2:
                        self.set_size(7)
                    elif e.key == pygame.K_3:
                        self.set_size(9)
                    elif e.key == pygame.K_a:
                        if any(m is not None for m in (self.net, self.clf, self.hyb)):
                            self.ai_mode = not self.ai_mode
                            if self.ai_mode:
                                self.reset()
                    elif e.key == pygame.K_d:
                        
                        avail = [k for k, m in (('hybrid', self.hyb),
                                 ('dqn', self.net), ('clf', self.clf)) if m is not None]
                        if len(avail) > 1:
                            i = avail.index(self.ai_kind) if self.ai_kind in avail else 0
                            self.ai_kind = avail[(i + 1) % len(avail)]
                            if self.ai_mode:
                                self.reset()

            if self.ai_mode and not self.game.game_over:
                if time.time() - self.last_ai_move > AI_MOVE_DELAY:
                    self.ai_step()
                    self.last_ai_move = time.time()

            self.draw()
            clock.tick(30)


if __name__ == '__main__':
    SaperGUI(size=9).run()
