"""
solver.py
Logiczny solver Sapera - rozpoznaje TYPOWE WZORCE (patterns), w ktorych ruch
mozna wydedukowac ze 100% pewnoscia (bez zgadywania).

Kazde odkryte pole z liczba n tworzy OGRANICZENIE: dokladnie (n - flagi)
sposrod jego zakrytych, nieoflagowanych sasiadow to miny. Na zbiorze
ograniczen solver stosuje nastepujace reguly:

  1. REGULA NASYCENIA   - jesli pozostala liczba min ograniczenia = 0,
     wszystkie jego pola sa BEZPIECZNE.
  2. REGULA PELNA       - jesli pozostala liczba min = liczbie pol,
     wszystkie pola to MINY.
  3. REGULA NAKLADANIA (uogolniony podzbior) - dla pary ograniczen A, B
     analizuje czesc wspolna i roznicowe. Obejmuje WSZYSTKIE typowe wzorce
     z minesweeper.online jako przypadki szczegolne:
        * wzorzec 1-1        (na krawedzi: dalsze pole bezpieczne),
        * wzorzec 1-2        (dalsze pole to mina),
        * wzorzec 1-2-1      (srodkowe miny, boczne bezpieczne),
        * wzorzec 1-2-2-1    (skrajne miny, srodkowe bezpieczne),
        * wzorce 1-3-1, 1-2-2-2-1 itp.
  4. REGULA LICZNIKA MIN - wykorzystuje znana laczna liczbe min na planszy:
     gdy liczba pozostalych min = 0 -> wszystkie zakryte pola bezpieczne;
     gdy = liczbie zakrytych pol -> wszystkie to miny; obejmuje tez
     wnioskowanie dla pol "poza frontem" (nie sasiadujacych z liczbami).

Funkcja solve() zwraca dwa zbiory wspolrzednych (r, c):
    safe_cells  - pola na pewno bezpieczne (mozna odkryc),
    mine_cells  - pola na pewno z mina (mozna oflagowac).
"""


def _covered_cells(game):
    out = set()
    for r in range(game.size):
        for c in range(game.size):
            if not game.revealed[r][c] and not game.flagged[r][c]:
                out.add((r, c))
    return out


def _flags_count(game):
    return sum(1 for r in range(game.size) for c in range(game.size)
               if game.flagged[r][c])


def _constraints(game):
    cons = []
    for r in range(game.size):
        for c in range(game.size):
            if not game.revealed[r][c] or game.mines[r][c]:
                continue
            num = game.numbers[r][c]
            if num == 0:
                continue
            covered = set()
            flags = 0
            for rr, cc in game.neighbors(r, c):
                if game.flagged[rr][cc]:
                    flags += 1
                elif not game.revealed[rr][cc]:
                    covered.add((rr, cc))
            if covered:
                cons.append([frozenset(covered), num - flags])
    return cons


def solve(game):
    safe = set()
    mines = set()

    total_mines = game.n_mines
    flags = _flags_count(game)

    changed = True
    while changed:
        changed = False

        reduced = []
        for cells, k in _constraints(game):
            free = cells - safe - mines
            k2 = k - len(cells & mines)
            if not free:
                continue
            if k2 <= 0:
                new = free - safe
                if new:
                    safe |= new; changed = True
                continue
            if k2 >= len(free):
                new = free - mines
                if new:
                    mines |= new; changed = True
                continue
            reduced.append((free, k2))

        if changed:
            continue 

        for i in range(len(reduced)):
            a_cells, a_k = reduced[i]
            for j in range(len(reduced)):
                if i == j:
                    continue
                b_cells, b_k = reduced[j]
                inter = a_cells & b_cells
                if not inter:
                    continue
                only_a = a_cells - b_cells
                only_b = b_cells - a_cells

                max_inter = min(a_k, len(inter))
                min_inter = max(0, a_k - len(only_a))

               
                ob_lo = b_k - max_inter      # dolna granica min w only_b
                ob_hi = b_k - min_inter      # gorna granica min w only_b

                if ob_hi <= 0 and only_b:    # w only_b nie ma min -> bezpieczne
                    new = only_b - safe
                    if new:
                        safe |= new; changed = True
                if ob_lo >= len(only_b) and only_b:  # only_b to same miny
                    new = only_b - mines
                    if new:
                        mines |= new; changed = True

        if changed:
            continue

        covered = _covered_cells(game) - safe - mines
        remaining = total_mines - flags - len(mines)
        if covered:
            if remaining <= 0:
                safe |= covered; changed = True
            elif remaining == len(covered):
                mines |= covered; changed = True
            else:
                front = set()
                for cells, k in reduced:
                    front |= cells
                outside = covered - front
                if outside and reduced:
                    max_front = len(front)         
                    if remaining <= max_front and remaining == max_front:
                        safe |= outside; changed = True

    return safe, mines


def find_certain_move(game):
    """Zwraca pewny ruch lub None, jesli logika nie wystarcza.

    Wynik:
        {'type': 'safe',  'cells': [...]}  - pola na pewno bezpieczne (odkryj)
        {'type': 'mine',  'cells': [...]}  - pola na pewno z mina (oflaguj)
        None                               - brak pewnego ruchu (trzeba zgadywac)
    """
    safe, mines = solve(game)
    safe = [(r, c) for (r, c) in safe
            if not game.revealed[r][c] and not game.flagged[r][c]]
    mines = [(r, c) for (r, c) in mines
             if not game.revealed[r][c] and not game.flagged[r][c]]
    if safe:
        return {'type': 'safe', 'cells': safe}
    if mines:
        return {'type': 'mine', 'cells': mines}
    return None
