"""
metaheuristica.py  –  CINF105 Solemne IA 2026
Simulated Annealing para el VRP con:
  - Dos camiones, dos compartimentos cada uno
  - Ventanas de tiempo
  - Estabilidad de carga (delta=0.30)
  - Penalización por shortage
  - Asignación compartimento→producto
Cubre Preguntas 1, 3 y 4.
"""

import math, random, copy, itertools
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

# ─────────────────────────────────────────────
#  DATOS DEL PROBLEMA
# ─────────────────────────────────────────────
DIST = {
    (0,1):20,(0,2):35,(0,3):15,(0,4):40,
    (1,0):20,(1,2):10,(1,3):25,(1,4):30,
    (2,0):35,(2,1):10,(2,3):20,(2,4):15,
    (3,0):15,(3,1):25,(3,2):20,(3,4):30,
    (4,0):40,(4,1):30,(4,2):15,(4,3):30,
    (0,0):0,(1,1):0,(2,2):0,(3,3):0,(4,4):0
}

def d(i,j): return DIST.get((i,j), DIST.get((j,i), 9999))

STATIONS = [1,2,3,4]
PRODUCTS = ['R','D']

# Demanda por escenario {estacion: {R:x, D:y}}
SCENARIOS = {
    1: {1:{'R':3000,'D':2000}, 2:{'R':4000,'D':1500},
        3:{'R':2500,'D':3000}, 4:{'R':1000,'D':2500}},
    2: {1:{'R':4500,'D':2800}, 2:{'R':5500,'D':2000},
        3:{'R':3500,'D':3000}, 4:{'R':1000,'D':2500}},
    3: {1:{'R':2000,'D':1200}, 2:{'R':3000,'D':1000},
        3:{'R':1800,'D':3000}, 4:{'R':1000,'D':2500}},
}
PROB = {1:0.5, 2:0.3, 3:0.2}

# Camiones: {id: {cap:{0:L,1:L}, fixed:$, speed:km/h, depart:h}}
TRUCKS = {
    1: {'cap':{0:8000,1:7000}, 'fixed':500, 'speed':60, 'depart':5.00},
    2: {'cap':{0:6000,1:9000}, 'fixed':400, 'speed':60, 'depart':5.50},
}

TW = {1:(6,10), 2:(7,12), 3:(8,14), 4:(6,11)}
SERVICE = 0.5   # h
COST_KM  = 2
PENALTY  = 10
DELTA    = 0.30

# ─────────────────────────────────────────────
#  REPRESENTACIÓN DE SOLUCIÓN
# ─────────────────────────────────────────────
@dataclass
class Solution:
    """
    routes[k] = lista ordenada de estaciones que visita camión k
    assign[k][c] = producto ('R' o 'D') en compartimento c del camión k
    delivery[k][j][p] = litros entregados de p en j por camión k
    """
    routes:  Dict[int, List[int]]          = field(default_factory=dict)
    assign:  Dict[int, Dict[int,str]]      = field(default_factory=dict)
    delivery:Dict[int,Dict[int,Dict[str,float]]] = field(default_factory=dict)

def copy_sol(sol: Solution) -> Solution:
    return Solution(
        routes   = {k: list(v) for k,v in sol.routes.items()},
        assign   = {k: dict(v) for k,v in sol.assign.items()},
        delivery = {k: {j: dict(dp) for j,dp in jd.items()}
                    for k,jd in sol.delivery.items()}
    )

# ─────────────────────────────────────────────
#  EVALUACIÓN DE FACTIBILIDAD Y COSTO
# ─────────────────────────────────────────────
def route_distance(route: List[int]) -> float:
    if not route: return 0.0
    total = d(0, route[0])
    for i in range(len(route)-1):
        total += d(route[i], route[i+1])
    total += d(route[-1], 0)
    return total

def check_time_windows(k:int, route:List[int]) -> Tuple[bool, List[float]]:
    """Retorna (factible, lista de horas de llegada)"""
    truck = TRUCKS[k]
    t = truck['depart']
    arrivals = []
    prev = 0
    for j in route:
        t += d(prev, j) / truck['speed']
        arrivals.append(t)
        lo, hi = TW[j]
        if t > hi:
            return False, arrivals
        if t < lo:
            t = lo   # espera en la estación
        t += SERVICE
        prev = j
    return True, arrivals

def fill_ratios_route(k:int, route:List[int],
                      assign:Dict[int,str],
                      delivery:Dict[int,Dict[str,float]]) -> Tuple[bool, List]:
    """
    Calcula fill ratios en cada instante (salida + post-entrega en cada estación).
    Retorna (estabilidad_ok, detalle).
    """
    cap = TRUCKS[k]['cap']
    # Carga inicial
    load = {c: sum(delivery.get(j,{}).get(assign[c],0)
                   for j in route)
            for c in [0,1]}
    ok = True
    detail = []
    # Salida depósito
    fr = {c: load[c]/cap[c] for c in [0,1]}
    if abs(fr[0]-fr[1]) > DELTA + 1e-6:
        ok = False
    detail.append(('depot', fr[0], fr[1]))

    for j in route:
        for c in [0,1]:
            p = assign[c]
            load[c] -= delivery.get(j,{}).get(p,0)
        fr = {c: load[c]/cap[c] for c in [0,1]}
        if abs(fr[0]-fr[1]) > DELTA + 1e-6:
            ok = False
        detail.append((f'after_{j}', fr[0], fr[1]))
    return ok, detail

def evaluate(sol: Solution, scenario:int=1) -> Tuple[float, bool, Dict]:
    """
    Retorna (costo_total, factible, info_dict)
    """
    demand = SCENARIOS[scenario]
    delivered = {j: {p:0.0 for p in PRODUCTS} for j in STATIONS}
    cost_dist = 0.0
    cost_fixed = 0.0
    feasible = True
    info = {'tw_violations':[], 'stability_violations':[], 'cap_violations':[]}

    for k, route in sol.routes.items():
        if not route:
            continue
        cost_fixed += TRUCKS[k]['fixed']
        cost_dist  += COST_KM * route_distance(route)

        # Tiempo
        tw_ok, arrivals = check_time_windows(k, route)
        if not tw_ok:
            feasible = False
            info['tw_violations'].append(k)

        assign = sol.assign.get(k, {0:'R',1:'D'})
        delivery_k = sol.delivery.get(k, {})

        # Capacidad
        for c in [0,1]:
            p = assign[c]
            total = sum(delivery_k.get(j,{}).get(p,0) for j in route)
            if total > TRUCKS[k]['cap'][c] + 1e-6:
                feasible = False
                info['cap_violations'].append((k,c))

        # Estabilidad
        stab_ok, _ = fill_ratios_route(k, route, assign, delivery_k)
        if not stab_ok:
            feasible = False
            info['stability_violations'].append(k)

        # Acumular entregas
        for j in route:
            for p in PRODUCTS:
                delivered[j][p] += delivery_k.get(j,{}).get(p,0)

    # Shortage
    shortage = {j:{p: max(0, demand[j][p]-delivered[j][p])
                   for p in PRODUCTS} for j in STATIONS}
    cost_shortage = sum(shortage[j][p]*PENALTY
                        for j in STATIONS for p in PRODUCTS)

    total = cost_dist + cost_fixed + cost_shortage
    info['shortage'] = shortage
    info['cost_dist'] = cost_dist
    info['cost_fixed'] = cost_fixed
    info['cost_shortage'] = cost_shortage
    return total, feasible, info

# ─────────────────────────────────────────────
#  SOLUCIÓN INICIAL GREEDY
# ─────────────────────────────────────────────
def greedy_assign_delivery(k:int, route:List[int],
                            assign:Dict[int,str],
                            demand:Dict) -> Dict:
    """Asigna el máximo posible a cada estación respetando capacidad."""
    cap = TRUCKS[k]['cap']
    remaining = {c: cap[c] for c in [0,1]}
    delivery = {}
    for j in route:
        delivery[j] = {}
        for c in [0,1]:
            p = assign[c]
            vol = min(demand[j].get(p,0), remaining[c])
            delivery[j][p] = vol
            remaining[c] -= vol
    return delivery

def initial_solution(scenario:int=1) -> Solution:
    demand = SCENARIOS[scenario]
    # Asignación fija: T1-C0=R, T1-C1=D; T2-C0=D, T2-C1=R
    assign = {1:{0:'R',1:'D'}, 2:{0:'D',1:'R'}}
    # Ruta inicial: T1→{1,3}, T2→{2,4}
    routes = {1:[1,3], 2:[2,4]}
    sol = Solution(routes=routes, assign=assign, delivery={})
    for k in [1,2]:
        sol.delivery[k] = greedy_assign_delivery(
            k, routes[k], assign[k], demand)
    return sol

# ─────────────────────────────────────────────
#  OPERADORES DE VECINDAD
# ─────────────────────────────────────────────
def neighbor_swap_stations(sol:Solution, scenario:int) -> Solution:
    """Intercambia una estación entre los dos camiones."""
    demand = SCENARIOS[scenario]
    new = copy_sol(sol)
    r1, r2 = new.routes[1], new.routes[2]
    if not r1 or not r2:
        return new
    i = random.randrange(len(r1))
    j = random.randrange(len(r2))
    r1[i], r2[j] = r2[j], r1[i]
    # Recalcular entregas
    for k in [1,2]:
        new.delivery[k] = greedy_assign_delivery(
            k, new.routes[k], new.assign[k], demand)
    return new

def neighbor_relocate(sol:Solution, scenario:int) -> Solution:
    """Mueve una estación de un camión al otro."""
    demand = SCENARIOS[scenario]
    new = copy_sol(sol)
    k_from, k_to = random.choice([(1,2),(2,1)])
    if not new.routes[k_from]:
        return new
    idx = random.randrange(len(new.routes[k_from]))
    st  = new.routes[k_from].pop(idx)
    ins = random.randint(0, len(new.routes[k_to]))
    new.routes[k_to].insert(ins, st)
    for k in [1,2]:
        new.delivery[k] = greedy_assign_delivery(
            k, new.routes[k], new.assign[k], demand)
    return new

def neighbor_2opt(sol:Solution, scenario:int) -> Solution:
    """2-opt dentro de la ruta de un camión."""
    demand = SCENARIOS[scenario]
    new = copy_sol(sol)
    k = random.choice([1,2])
    route = new.routes[k]
    if len(route) < 3:
        return new
    i = random.randrange(len(route)-1)
    j = random.randint(i+1, len(route)-1)
    route[i:j+1] = reversed(route[i:j+1])
    new.delivery[k] = greedy_assign_delivery(
        k, route, new.assign[k], demand)
    return new

def neighbor_flip_assign(sol:Solution, scenario:int) -> Solution:
    """Cambia la asignación producto↔compartimento de un camión."""
    demand = SCENARIOS[scenario]
    new = copy_sol(sol)
    k = random.choice([1,2])
    new.assign[k][0], new.assign[k][1] = new.assign[k][1], new.assign[k][0]
    new.delivery[k] = greedy_assign_delivery(
        k, new.routes[k], new.assign[k], demand)
    return new

NEIGHBORS = [neighbor_swap_stations,
             neighbor_relocate,
             neighbor_2opt,
             neighbor_flip_assign]

# ─────────────────────────────────────────────
#  PENALIZACIÓN DE INFACTIBILIDAD
# ─────────────────────────────────────────────
def penalized_cost(sol:Solution, scenario:int, penalty_inf:float=5000) -> float:
    cost, feasible, info = evaluate(sol, scenario)
    if not feasible:
        penalty_add = penalty_inf * (
            len(info['tw_violations']) +
            len(info['stability_violations']) +
            len(info['cap_violations']))
        cost += penalty_add
    return cost

# ─────────────────────────────────────────────
#  SIMULATED ANNEALING
# ─────────────────────────────────────────────
def simulated_annealing(scenario:int=1,
                        T0:float=5000, Tf:float=1,
                        alpha:float=0.995,
                        max_iter:int=20000,
                        seed:int=42) -> Tuple[Solution, float, List[float]]:
    random.seed(seed)
    current = initial_solution(scenario)
    best    = copy_sol(current)
    c_cur   = penalized_cost(current, scenario)
    c_best  = c_cur
    T = T0
    history = [c_cur]

    for it in range(max_iter):
        # Seleccionar vecino
        op = random.choice(NEIGHBORS)
        neighbor = op(current, scenario)
        c_new = penalized_cost(neighbor, scenario)

        delta_c = c_new - c_cur
        if delta_c < 0 or random.random() < math.exp(-delta_c / max(T, 1e-9)):
            current = neighbor
            c_cur   = c_new
            if c_cur < c_best:
                best   = copy_sol(current)
                c_best = c_cur

        T *= alpha
        if it % 1000 == 0:
            history.append(c_best)

    return best, c_best, history

# ─────────────────────────────────────────────
#  SCHEDULING DE CARGA  (Pregunta 2)
# ─────────────────────────────────────────────
def solve_scheduling():
    """
    Scheduling exacto por enumeración (solo 4 operaciones → tratable).
    T1-C0: Regular 5000L → 5000/500+5 = 15 min  (bahía R)
    T1-C1: Diésel  5000L → 5000/400+5 = 17.5 min (bahía D)
    T2-C0: Diésel  4000L → 4000/400+5 = 15 min   (bahía D)
    T2-C1: Regular 3500L → 3500/500+5 = 12 min   (bahía R)
    """
    ops = {
        'T1C0': {'truck':1,'comp':0,'bay':'R','proc':15.0},
        'T1C1': {'truck':1,'comp':1,'bay':'D','proc':17.5},
        'T2C0': {'truck':2,'comp':0,'bay':'D','proc':15.0},
        'T2C1': {'truck':2,'comp':1,'bay':'R','proc':12.0},
    }
    bay_R = ['T1C0','T2C1']   # operaciones en bahía Regular
    bay_D = ['T1C1','T2C0']   # operaciones en bahía Diésel

    best_makespan = float('inf')
    best_schedule = None

    # Enumerar secuencias de cada bahía
    for seq_R in itertools.permutations(bay_R):
        for seq_D in itertools.permutations(bay_D):
            # Calcular tiempos de inicio
            start = {}
            # Restricción: dentro del mismo camión, C0 antes de C1
            # Iterar hasta punto fijo (máx 20 iteraciones)
            for op in ops: start[op] = 0.0

            for _ in range(30):
                changed = False
                # Precedencia intra-camión
                for k in [1,2]:
                    c0_op = f'T{k}C0'; c1_op = f'T{k}C1'
                    new_s = start[c0_op] + ops[c0_op]['proc']
                    if start[c1_op] < new_s - 1e-9:
                        start[c1_op] = new_s
                        changed = True
                # No-solapamiento bahía R
                t = 0.0
                for op in seq_R:
                    if start[op] < t - 1e-9:
                        start[op] = t
                        changed = True
                    t = start[op] + ops[op]['proc']
                # No-solapamiento bahía D
                t = 0.0
                for op in seq_D:
                    if start[op] < t - 1e-9:
                        start[op] = t
                        changed = True
                    t = start[op] + ops[op]['proc']
                if not changed:
                    break

            makespan = max(start[op] + ops[op]['proc'] for op in ops)
            if makespan < best_makespan:
                best_makespan = makespan
                best_schedule = {op: start[op] for op in ops}
                best_seq_R = seq_R
                best_seq_D = seq_D

    return best_makespan, best_schedule, ops, best_seq_R, best_seq_D

# ─────────────────────────────────────────────
#  VERIFICACIÓN PREGUNTA 3
# ─────────────────────────────────────────────
def verify_proposed_solution():
    """Verifica la solución propuesta por el operador."""
    print("="*60)
    print("PREGUNTA 3: VERIFICACIÓN SOLUCIÓN PROPUESTA")
    print("="*60)

    # Solución propuesta
    # T1: D→1→3→D, C0=Regular(FR=62.5%), C1=Diésel(FR=71.4%)
    # T2: D→2→4→D, C0=Diésel(FR=66.7%), C1=Regular(FR=38.9%)

    # Fill ratios implican cargas:
    # T1-C0: 0.625*8000=5000L Regular, T1-C1: 0.714*7000≈5000L Diésel
    # T2-C0: 0.667*6000=4000L Diésel,  T2-C1: 0.389*9000=3500L Regular

    demand = SCENARIOS[1]

    print("\n--- (a) CAPACIDAD DE COMPARTIMENTOS ---")
    # T1 entrega Regular a Est1(3000L) y Est3(2500L) → total=5500L > cap C0=8000 ✓ pero
    # necesita 3000+2500=5500 L Regular, cargó 5000 → SHORTAGE de 500L
    t1_R_needed = demand[1]['R'] + demand[3]['R']
    t1_D_needed = demand[1]['D'] + demand[3]['D']
    t2_D_needed = demand[2]['D'] + demand[4]['D']
    t2_R_needed = demand[2]['R'] + demand[4]['R']

    t1_R_loaded = 5000
    t1_D_loaded = round(0.714*7000)
    t2_D_loaded = round(0.667*6000)
    t2_R_loaded = round(0.389*9000)

    print(f"  T1-C0 (Regular): necesita {t1_R_needed}L, cargó {t1_R_loaded}L → "
          f"{'OK' if t1_R_loaded>=t1_R_needed else f'DEFICIT {t1_R_needed-t1_R_loaded}L'}")
    print(f"  T1-C1 (Diésel):  necesita {t1_D_needed}L, cargó {t1_D_loaded}L → "
          f"{'OK' if t1_D_loaded>=t1_D_needed else f'DEFICIT {t1_D_needed-t1_D_loaded}L'}")
    print(f"  T2-C0 (Diésel):  necesita {t2_D_needed}L, cargó {t2_D_loaded}L → "
          f"{'OK' if t2_D_loaded>=t2_D_needed else f'DEFICIT {t2_D_needed-t2_D_loaded}L'}")
    print(f"  T2-C1 (Regular): necesita {t2_R_needed}L, cargó {t2_R_loaded}L → "
          f"{'OK' if t2_R_loaded>=t2_R_needed else f'DEFICIT {t2_R_needed-t2_R_loaded}L'}")

    print("\n--- (a) ESTABILIDAD DE CARGA (Δ=0.30) ---")
    cap_t1 = {0:8000, 1:7000}
    cap_t2 = {0:6000, 1:9000}

    def check_stability(name, route, loads_c0, loads_c1, cap_c0, cap_c1,
                        deliveries_c0, deliveries_c1):
        print(f"\n  Camión {name}:")
        rem0, rem1 = loads_c0, loads_c1
        instants = [('Salida depósito', rem0, rem1)]
        for j, del0, del1 in zip(route, deliveries_c0, deliveries_c1):
            rem0 -= del0; rem1 -= del1
            instants.append((f'Después Est.{j}', rem0, rem1))
        for label, r0, r1 in instants:
            fr0 = r0/cap_c0; fr1 = r1/cap_c1
            diff = abs(fr0-fr1)
            ok = "✓" if diff <= 0.30+1e-6 else "✗ VIOLA"
            print(f"    {label:25s}: FR_C0={fr0:.3f}  FR_C1={fr1:.3f}  "
                  f"|Δ|={diff:.3f} {ok}")

    # T1: C0=Regular entrega 3000@Est1, 2000@Est3 (si shortage ajusta)
    # con 5000L cargados: entrega 3000+2000=5000 exacto si no hay shortage
    # Pero demanda Regular: Est1=3000, Est3=2500 → total=5500 > 5000
    # → shortage 500L (asumimos entrega proporcional: 3000 a Est1, 2000 a Est3)
    check_stability("T1", [1,3],
                    5000, round(0.714*7000),
                    8000, 7000,
                    [3000, 2000],        # C0 entregas Regular
                    [2000, 3000])        # C1 entregas Diésel

    check_stability("T2", [2,4],
                    round(0.667*6000), round(0.389*9000),
                    6000, 9000,
                    [1500, 2500],        # C0 entregas Diésel
                    [4000, 1000])        # C1 entregas Regular

    print("\n--- (a) VENTANAS DE TIEMPO ---")
    speed = 60
    routes_tw = {
        1: {'route':[1,3], 'depart':5.0,
            'dists':[d(0,1), d(1,3), d(3,0)]},
        2: {'route':[2,4], 'depart':5.5,
            'dists':[d(0,2), d(2,4), d(4,0)]},
    }
    for k, info in routes_tw.items():
        print(f"\n  T{k}: salida {info['depart']:.2f}h")
        t = info['depart']
        prev = 0
        for j in info['route']:
            travel = d(prev,j)/speed
            t += travel
            lo, hi = TW[j]
            status = "✓" if lo <= t <= hi else "✗ FUERA VENTANA"
            print(f"    → Est.{j}: +{travel*60:.0f}min → llegada {t:.3f}h "
                  f"({t*60:.0f}min) | ventana [{lo:.0f},{hi:.0f}]h  {status}")
            if t < lo: t = lo
            t += SERVICE
            prev = j

    print("\n--- (b) COSTO DECLARADO vs REAL ---")
    # Distancias
    dist_t1 = d(0,1)+d(1,3)+d(3,0)
    dist_t2 = d(0,2)+d(2,4)+d(4,0)
    cost_dist_real = COST_KM*(dist_t1+dist_t2)
    # Shortage
    shortage_R_t1 = max(0, t1_R_needed - t1_R_loaded)
    shortage_D_t1 = max(0, t1_D_needed - t1_D_loaded)
    shortage_R_t2 = max(0, t2_R_needed - t2_R_loaded)
    shortage_D_t2 = max(0, t2_D_needed - t2_D_loaded)
    total_shortage = shortage_R_t1+shortage_D_t1+shortage_R_t2+shortage_D_t2
    cost_shortage = PENALTY * total_shortage
    cost_fixed_used = TRUCKS[1]['fixed'] + TRUCKS[2]['fixed']
    total_real = cost_dist_real + cost_fixed_used + cost_shortage

    print(f"  Distancia T1 ({d(0,1)}+{d(1,3)}+{d(3,0)}km): {dist_t1}km")
    print(f"  Distancia T2 ({d(0,2)}+{d(2,4)}+{d(4,0)}km): {dist_t2}km")
    print(f"  Costo distancia: ${cost_dist_real}")
    print(f"  Costo fijo (T1+T2): ${cost_fixed_used}")
    print(f"  Shortage total: {total_shortage}L → penalización ${cost_shortage}")
    print(f"  COSTO REAL TOTAL: ${total_real}")
    print(f"  Costo declarado: $260 → {'CORRECTO' if cost_dist_real==260 else f'ERROR (real dist=${cost_dist_real})'}")
    print(f"  Shortage declarado: 0 → {'CORRECTO' if total_shortage==0 else f'ERROR (hay {total_shortage}L shortage)'}")

    print("\n--- (c) PROPUESTA DE MEJORA ---")
    print("  Mejora: redistribuir cargas para eliminar shortage.")
    print("  T1-C0 cargue 5500L Regular (≤8000 cap ✓)")
    print("  T1-C1 cargue 5000L Diésel  (≤7000 cap ✓)")
    print("  Verificar estabilidad con nueva carga:")
    check_stability("T1-mejorado", [1,3],
                    5500, 5000, 8000, 7000,
                    [3000, 2500], [2000, 3000])

# ─────────────────────────────────────────────
#  EXTENSIÓN ESTOCÁSTICA  (Pregunta 4)
# ─────────────────────────────────────────────
def solve_stochastic(n_iter_per_scenario:int=15000):
    """
    Modelo de dos etapas:
    - 1ª etapa: rutas y asignación compartimento→producto (aquí vs wait-and-see)
    - 2ª etapa: volúmenes a entregar (recourse) dado el escenario realizado
    Minimiza: costo_fijo + costo_distancia + E[penalización shortage]
    """
    print("="*60)
    print("PREGUNTA 4: EXTENSIÓN ESTOCÁSTICA (2 ETAPAS)")
    print("="*60)

    # Optimizar cada escenario de forma independiente
    scenario_results = {}
    for s in [1,2,3]:
        sol, cost, _ = simulated_annealing(scenario=s,
                                            max_iter=n_iter_per_scenario,
                                            seed=s*10)
        _, _, info = evaluate(sol, scenario=s)
        scenario_results[s] = {'sol':sol, 'cost':cost, 'info':info}
        print(f"\n  Escenario s={s} (prob={PROB[s]}):")
        print(f"    Ruta T1: {sol.routes[1]}  Ruta T2: {sol.routes[2]}")
        print(f"    Asign T1: {sol.assign[1]}  Asign T2: {sol.assign[2]}")
        print(f"    Costo: ${cost:.2f} | Dist: ${info['cost_dist']:.0f} | "
              f"Fixed: ${info['cost_fixed']} | Shortage: ${info['cost_shortage']:.0f}")

    # Solución estocástica: usar rutas del s=1 y calcular costo esperado
    base_sol = scenario_results[1]['sol']
    expected_cost = 0.0
    print("\n  --- Solución de primera etapa (rutas de s=1) aplicada a todos ---")
    for s in [1,2,3]:
        demand = SCENARIOS[s]
        # Recourse: recalcular entregas para el escenario s
        recourse_sol = copy_sol(base_sol)
        for k in [1,2]:
            recourse_sol.delivery[k] = greedy_assign_delivery(
                k, recourse_sol.routes[k],
                recourse_sol.assign[k], demand)
        cost_s, _, info_s = evaluate(recourse_sol, scenario=s)
        expected_cost += PROB[s] * cost_s
        print(f"  s={s}: costo=${cost_s:.2f} (shortage_pen=${info_s['cost_shortage']:.0f})")

    print(f"\n  COSTO ESPERADO (2 etapas): ${expected_cost:.2f}")

    # VSS: comparar con solución wait-and-see
    wts_cost = sum(PROB[s]*scenario_results[s]['cost'] for s in [1,2,3])
    print(f"  COSTO WAIT-AND-SEE (EEV benchmark): ${wts_cost:.2f}")
    print(f"  VSS ≈ ${expected_cost - wts_cost:.2f}")

    return expected_cost, scenario_results

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  CINF105 SOLEMNE IA 2026 – Metaheurística (SA)          ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # ── PREGUNTA 2: SCHEDULING ──────────────────────────────────
    print("\n" + "="*60)
    print("PREGUNTA 2: SCHEDULING DE CARGA EN DEPÓSITO")
    print("="*60)
    print("\nTiempos de carga:")
    print("  T1-C0 Regular: 5000L / 500 L/min + 5min limpieza = 15 min")
    print("  T1-C1 Diésel:  5000L / 400 L/min + 5min limpieza = 17.5 min")
    print("  T2-C0 Diésel:  4000L / 400 L/min + 5min limpieza = 15 min")
    print("  T2-C1 Regular: 3500L / 500 L/min + 5min limpieza = 12 min")

    makespan, schedule, ops, seq_R, seq_D = solve_scheduling()
    print(f"\nSecuencia óptima bahía Regular: {seq_R}")
    print(f"Secuencia óptima bahía Diésel:  {seq_D}")
    print(f"\nTiempos de inicio (minutos desde 00:00):")
    for op, t in sorted(schedule.items(), key=lambda x: x[1]):
        end = t + ops[op]['proc']
        print(f"  {op}: inicio={t:.1f}min  fin={end:.1f}min  "
              f"(bahía {ops[op]['bay']})")
    print(f"\nMAKESPAN = {makespan:.1f} minutos")
    # Convertir a hora real (asumimos inicio carga lo antes posible)
    # T1 sale 05:00 = 300min, T2 sale 05:30 = 330min
    print(f"  T1 necesita estar lista a 300min → "
          f"{'OK' if schedule['T1C1']+ops['T1C1']['proc'] <= 300 else 'PROBLEMA'}")
    print(f"  T2 necesita estar lista a 330min → "
          f"{'OK' if schedule['T2C1']+ops['T2C1']['proc'] <= 330 else 'PROBLEMA'}")

    # ── PREGUNTA 3: VERIFICACIÓN ─────────────────────────────────
    print()
    verify_proposed_solution()

    # ── PREGUNTA 1+4: OPTIMIZACIÓN ──────────────────────────────
    print("\n" + "="*60)
    print("PREGUNTA 1: OPTIMIZACIÓN DETERMINISTA (s=1) vía SA")
    print("="*60)
    sol, cost, history = simulated_annealing(scenario=1, max_iter=20000, seed=42)
    _, feasible, info = evaluate(sol, scenario=1)
    print(f"\nMejor solución encontrada:")
    print(f"  T1 ruta: {sol.routes[1]}  asign: {sol.assign[1]}")
    print(f"  T2 ruta: {sol.routes[2]}  asign: {sol.assign[2]}")
    print(f"  Factible: {feasible}")
    print(f"  Costo total: ${cost:.2f}")
    print(f"    Distancia: ${info['cost_dist']:.0f}")
    print(f"    Fijo:      ${info['cost_fixed']:.0f}")
    print(f"    Shortage:  ${info['cost_shortage']:.0f}")
    if info['shortage']:
        for j in STATIONS:
            for p in PRODUCTS:
                s_val = info['shortage'][j][p]
                if s_val > 0:
                    print(f"    Shortage Est.{j} {p}: {s_val:.0f}L")

    print()
    solve_stochastic(n_iter_per_scenario=15000)

if __name__ == '__main__':
    main()
