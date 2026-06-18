"""
train_hybrid.py
Trening sieci Deep Q-Network do ZGADYWANIA, wspomaganej solverem logicznym.

Nagroda dla zgadywania:
    +1.0  trafienie bezpiecznego pola (dobre zgadniecie)
    -1.0  trafienie miny (zle zgadniecie)
Uczymy klasycznym celem DQN (jeden krok), bo po zgadnieciu znow przejmuje
solver, wiec wartosc pola = oczekiwane prawdopodobienstwo, ze jest bezpieczne.

Uruchomienie:
    python train_hybrid.py --size 5 --episodes 8000
"""

import argparse
import os
from collections import deque

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from minesweeper import Minesweeper
from network import TwoLayerNet
from solver import find_certain_move

LR = 0.002
N_HIDDEN = 128
BATCH_SIZE = 64
BUFFER_SIZE = 50_000
MIN_BUFFER = 1_000
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.7
FULLSET_EVERY = 250
FULLSET_MAX = 4_000
N_TRACKED_W = 10
WINRATE_EVERY = 400
WINRATE_GAMES = 300


def state_vector(game, size):
    vis = game.visible_state()
    s = np.empty(size * size)
    i = 0
    for r in range(size):
        for c in range(size):
            v = vis[r][c]
            s[i] = -1.0 if v < 0 else v / 8.0
            i += 1
    return s


def guess_mask(game, size):
    n = size * size
    return np.array([0.0 if game.revealed[i // size][i % size]
                     or game.flagged[i // size][i % size] else 1.0
                     for i in range(n)])


def auto_solve(game, size):
    did = False
    guard = 0
    while not game.game_over and guard < size * size:
        guard += 1
        mv = find_certain_move(game)
        if mv is None:
            break
        r, c = mv['cells'][0]
        if mv['type'] == 'safe':
            game.reveal(r, c)
        else:
            game.toggle_flag(r, c)
        did = True
    return did


def mine_labels(game, size):
    n = size * size
    return np.array([0.0 if game.mines[i // size][i % size] else 1.0
                     for i in range(n)])


def smooth(x, k=51):
    if len(x) < k:
        return np.asarray(x)
    return np.convolve(x, np.ones(k) / k, mode='valid')


# ----------------------------------------------------------------------
def winrate_hybrid(net, size, n_games, seed0=900000):
    wins = 0
    for i in range(n_games):
        g = Minesweeper(size, seed=seed0 + i)
        guard = 0
        while not g.game_over and guard < size * size * 4:
            guard += 1
            if g.first_click:
                g.reveal(size // 2, size // 2); continue
            if auto_solve(g, size):
                continue
            if g.game_over:
                break
            m = guess_mask(g, size)
            if m.sum() == 0:
                break
            q = net.predict(state_vector(g, size)[None, :])[0]
            a = int(np.argmax(np.where(m > 0, q, -1e9)))
            g.reveal(a // size, a % size)
        wins += int(g.won)
    return wins / n_games


# ----------------------------------------------------------------------
def train(size=5, episodes=8000, seed=0, out_dir='.'):
    np.random.seed(seed)
    n = size * size
    net = TwoLayerNet(n, N_HIDDEN, n, lr=LR, seed=seed)
    target = TwoLayerNet(n, N_HIDDEN, n, lr=LR, seed=seed)
    target.copy_weights_from(net)
    buffer = deque(maxlen=BUFFER_SIZE)  # (s, a, r, done, mask, labels)

    rng = np.random.default_rng(seed)
    idx_w1 = [tuple(i) for i in np.stack([rng.integers(0, n, N_TRACKED_W),
              rng.integers(0, N_HIDDEN, N_TRACKED_W)], axis=1)]
    idx_w2 = [tuple(i) for i in np.stack([rng.integers(0, N_HIDDEN, N_TRACKED_W),
              rng.integers(0, n, N_TRACKED_W)], axis=1)]

    H = {'b_out': [], 'b_hid': [], 'b_cls': [],
         'fs': [], 'f_out': [], 'f_hid': [], 'f_cls': [], 'f_acc': [],
         'w1': [[] for _ in range(N_TRACKED_W)], 'w2': [[] for _ in range(N_TRACKED_W)],
         'ws': [], 'wr_ep': [], 'wr': []}
    step = 0
    decay = max(int(episodes * EPS_DECAY), 1)
    print(f"Trening HYBRYDOWY (solver + DQN): {size}x{size}, "
          f"{Minesweeper(size).n_mines} min, {episodes} epizodow")

    for ep in range(1, episodes + 1):
        eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * ep / decay)
        g = Minesweeper(size, seed=seed * 1000003 + ep)
        g.reveal(size // 2, size // 2)        # pierwszy ruch (bezpieczny srodek)

        while not g.game_over:
            auto_solve(g, size)               # solver wykonuje pewne ruchy
            if g.game_over:
                break
            m = guess_mask(g, size)
            if m.sum() == 0:
                break
            # to jest pozycja DO ZGADNIECIA - uczymy na niej DQN
            s = state_vector(g, size)
            if np.random.rand() < eps:
                a = int(np.random.choice(np.flatnonzero(m)))
            else:
                q = net.predict(s[None, :])[0]
                a = int(np.argmax(np.where(m > 0, q, -1e9)))

            r, c = a // size, a % size
            hit_mine = g.mines[r][c]
            g.reveal(r, c)
            reward = -1.0 if hit_mine else 1.0
            done = g.game_over
            buffer.append((s, a, reward, done, m.copy(), mine_labels(g, size)))

            if len(buffer) >= MIN_BUFFER:
                step += 1
                idx = np.random.randint(0, len(buffer), BATCH_SIZE)
                bt = [buffer[k] for k in idx]
                S = np.array([b[0] for b in bt]); A = np.array([b[1] for b in bt])
                R = np.array([b[2] for b in bt]); MK = np.array([b[4] for b in bt])
                LB = np.array([b[5] for b in bt])
                # cel: bezposrednio nagroda (po zgadnieciu przejmuje solver,
                # wiec traktujemy to jako jednokrokowa ocene wyboru pola)
                tgt = net.predict(S)
                am = np.zeros_like(tgt); am[np.arange(BATCH_SIZE), A] = 1.0
                tgt[np.arange(BATCH_SIZE), A] = R
                mo, mh = net.train_step(S, tgt, am)
                H['b_out'].append(mo); H['b_hid'].append(mh)
                # blad klasyfikacji: czy pole o najwyzszym Q jest bezpieczne
                pred = np.zeros_like(MK)
                qpred = net.predict(S)
                best = np.argmax(np.where(MK > 0, qpred, -1e9), axis=1)
                pred[np.arange(BATCH_SIZE), best] = 1.0
                # etykieta: 1=bezpieczne; blad gdy wskazane pole nie jest bezpieczne
                safe_pick = LB[np.arange(BATCH_SIZE), best]   # 1 jesli bezpieczne
                H['b_cls'].append(float(1.0 - safe_pick.mean()))

                if step % 500 == 0:
                    target.copy_weights_from(net)
                if step % FULLSET_EVERY == 0:
                    mm = min(len(buffer), FULLSET_MAX)
                    sel = np.random.choice(len(buffer), mm, replace=False)
                    FS = np.array([buffer[k][0] for k in sel])
                    FA = np.array([buffer[k][1] for k in sel])
                    FR = np.array([buffer[k][2] for k in sel])
                    FMK = np.array([buffer[k][4] for k in sel])
                    FLB = np.array([buffer[k][5] for k in sel])
                    ftgt = net.predict(FS)
                    fam = np.zeros_like(ftgt); fam[np.arange(mm), FA] = 1.0
                    ftgt[np.arange(mm), FA] = FR
                    fo, fh = net.evaluate_mse(FS, ftgt, fam)
                    qp = net.predict(FS)
                    fb = np.argmax(np.where(FMK > 0, qp, -1e9), axis=1)
                    fsafe = FLB[np.arange(mm), fb]
                    fce = float(1.0 - fsafe.mean())
                    H['fs'].append(step); H['f_out'].append(fo); H['f_hid'].append(fh)
                    H['f_cls'].append(fce); H['f_acc'].append(1 - fce)
                if step % 100 == 0:
                    H['ws'].append(step)
                    for k, ij in enumerate(idx_w1): H['w1'][k].append(net.W1[ij])
                    for k, ij in enumerate(idx_w2): H['w2'][k].append(net.W2[ij])

        if ep % WINRATE_EVERY == 0:
            wr = winrate_hybrid(net, size, WINRATE_GAMES)
            H['wr_ep'].append(ep); H['wr'].append(wr)
            lo = np.mean(H['b_out'][-200:]) if H['b_out'] else float('nan')
            print(f"  epizod {ep:5d} | eps={eps:.2f} | win rate={wr:5.1%} | "
                  f"MSE(out)={lo:.4f}")

    path = os.path.join(out_dir, f"hybrid_{size}x{size}.npz")
    net.save(path)
    print(f"Zapisano siec-zgadywacz: {path}")
    make_plots(H, size, os.path.join(out_dir, 'plots'))
    return net, H

def make_plots(H, size, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    pref = 'hybrid_'

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    sm = smooth(H['b_out'])
    ax[0].plot(H['b_out'], alpha=0.25, color='tab:blue', label='przyklady uczace (batch)')
    ax[0].plot(np.linspace(0, len(H['b_out']), len(sm)), sm, color='tab:blue', lw=1.5, label='batch (wygladzony)')
    ax[0].plot(H['fs'], H['f_out'], 'o-', color='tab:red', ms=3, label='caly zbior uczacy')
    ax[0].set_title('MSE – warstwa wyjsciowa')
    sm = smooth(H['b_hid'])
    ax[1].plot(H['b_hid'], alpha=0.25, color='tab:green', label='przyklady uczace (batch)')
    ax[1].plot(np.linspace(0, len(H['b_hid']), len(sm)), sm, color='tab:green', lw=1.5, label='batch (wygladzony)')
    ax[1].plot(H['fs'], H['f_hid'], 'o-', color='tab:red', ms=3, label='caly zbior uczacy')
    ax[1].set_title('MSE – warstwa ukryta')
    for a in ax:
        a.set_xlabel('krok uczenia'); a.set_ylabel('MSE'); a.set_yscale('log'); a.legend(); a.grid(alpha=0.3)
    fig.suptitle(f'MSE – siec hybrydowa (solver+DQN) {size}x{size}')
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, pref + 'mse_warstwy.png'), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sm = smooth(H['b_cls'])
    ax.plot(H['b_cls'], alpha=0.2, color='tab:orange', label='przyklady uczace (batch)')
    ax.plot(np.linspace(0, len(H['b_cls']), len(sm)), sm, color='tab:orange', lw=1.5, label='batch (wygladzony)')
    ax.plot(H['fs'], H['f_cls'], 'o-', color='tab:red', ms=3, label='caly zbior uczacy')
    ax.set_xlabel('krok uczenia'); ax.set_ylabel('blad klasyfikacji')
    ax.set_title('Blad klasyfikacji 0-1 (prog 0.5): czy zgadywane pole jest bezpieczne')
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, pref + 'blad_klasyfikacji.png'), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for k in range(N_TRACKED_W): ax[0].plot(H['ws'], H['w1'][k], lw=1)
    ax[0].set_title('Wagi – warstwa ukryta (W1, 10 wag)')
    for k in range(N_TRACKED_W): ax[1].plot(H['ws'], H['w2'][k], lw=1)
    ax[1].set_title('Wagi – warstwa wyjsciowa (W2, 10 wag)')
    for a in ax: a.set_xlabel('krok uczenia'); a.set_ylabel('wartosc wagi'); a.grid(alpha=0.3)
    fig.suptitle('Ewolucja wag – siec-zgadywacz')
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, pref + 'wagi_warstwy.png'), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(H['fs'], H['f_acc'], 'o-', color='tab:blue', ms=3, label='dokladnosc trafien (caly zbior)')
    ax.set_xlabel('krok uczenia'); ax.set_ylabel('dokladnosc'); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
    ax2 = ax.twiny(); ax2.plot(H['wr_ep'], H['wr'], 's-', color='tab:green', ms=4, label='win rate (cala gra)')
    ax2.set_xlabel('epizod')
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc='lower right')
    ax.set_title('Dokladnosc uczenia – siec-hybrydowa')
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, pref + 'dokladnosc.png'), dpi=150); plt.close(fig)
    print(f"Wykresy zapisane w: {plot_dir}/ (prefiks hybrid_)")


# ----------------------------------------------------------------------
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--size', type=int, default=5, choices=[5, 7, 9])
    p.add_argument('--episodes', type=int, default=8000)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    train(size=args.size, episodes=args.episodes, seed=args.seed)
