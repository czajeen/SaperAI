# Saper AI — Deep Q-Learning + klasyfikator min + solver (bonus)

Saper w stylu Windows XP z agentami sieci neuronowych:
- **Hybryda solver + DQN (bonus)** — solver logiczny rozpoznaje typowe sytuacje
  sapera i gra pewne ruchy, a DQN zgaduje tam, gdzie logika nie wystarcza.

## Plansze i liczba bomb (prawdopodobieństwo ~15%)

| Rozmiar | Pola | Bomby | Gęstość |
|---------|------|-------|---------|
| 5×5     | 25   | 4     | 16.0%   |
| 7×7     | 49   | 7     | 14.3%   |
| 9×9     | 81   | 12    | 14.8%   |

## Wymagania

```bash
pip install numpy matplotlib pygame
```

## Pliki

| Plik | Opis |
|------|------|
| `minesweeper.py`       | logika gry (plansza, odkrywanie, flagi) |
| `environment.py`       | środowisko RL opakowujące grę |
| `network.py`           | sieci neuronowe: `TwoLayerNet` (DQN), `ClassifierNet` |
| `solver.py`            | **(bonus)** solver logiczny rozpoznający typowe sytuacje |
| `agent.py`             | **(bonus)** hybrydowy agent solver + DQN |
| `train_hybrid.py`      | **(bonus)** trening DQN-zgadywacza wspomaganego solverem |
| `gui.py`               | interfejs graficzny w stylu Windows XP |

## Uruchomienie

### 1. Trening

```bash
python train_hybrid.py     --size 5 --episodes 6000   # bonus: solver + DQN
```
Powtórz dla `--size 7` i `--size 9`. Modele zapisują się jako
`model_NxN.npz` (DQN), `classifier_NxN.npz` (klasyfikator) i
`hybrid_NxN.npz` (sieć-zgadywacz). Wykresy trafiają do katalogu `plots/`.

### 2. Gra / podgląd modelu

```bash
python gui.py
```

Sterowanie:
- **Lewy przycisk myszy** — odkrycie pola
- **Prawy przycisk myszy** — flaga (zaznaczenie bomby)
- **Buźka** — reset gry
- **1 / 2 / 3** — rozmiar planszy 5×5 / 7×7 / 9×9
- **A** — włącz/wyłącz tryb AI (model gra sam)

W trybie hybrydowym ostatni ruch jest podświetlany: **zielony** = pewny ruch
solvera, **pomarańczowy** = zgadywanie sieci DQN.
