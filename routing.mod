# ============================================================
#  routing.mod  –  CINF105 Solemne IA 2026  –  Pregunta 1
#  MILP: VRP con ventanas de tiempo, dos compartimentos,
#  estabilidad de carga y posibilidad de shortage.
# ============================================================

# ---------- CONJUNTOS ----------
set NODES;          # {0,1,2,3,4}  0=depósito
set STATIONS;       # {1,2,3,4}
set TRUCKS;         # {1,2}
set COMPS;          # {0,1}  compartimentos por camión
set PRODUCTS;       # {R,D}  Regular, Diésel

# ---------- PARÁMETROS ----------
param dist {NODES, NODES} >= 0;        # distancia km
param cost_km      := 2;               # $/km
param cost_fixed   {TRUCKS};           # costo fijo $/camión
param penalty      := 10;             # $/L no entregado
param speed        := 60;             # km/h
param service_time := 0.5;            # h (30 min)

param demand {STATIONS, PRODUCTS} >= 0;  # L demandados
param cap    {TRUCKS, COMPS}       >= 0; # capacidad compartimento L

param tw_open  {STATIONS};  # hora apertura ventana (h desde medianoche)
param tw_close {STATIONS};  # hora cierre ventana
param depart   {TRUCKS};    # hora de salida del depósito

param delta := 0.30;        # máx diferencia fill ratios

# ---------- VARIABLES DE DECISIÓN ----------
# Routing: x[i,j,k]=1 si camión k viaja arco (i->j)
var x {NODES, NODES, TRUCKS} binary;

# Volumen entregado de producto p en estación j por camión k, compartimento c
var q {STATIONS, PRODUCTS, TRUCKS, COMPS} >= 0;

# Shortage: litros no entregados de producto p en estación j
var shortage {STATIONS, PRODUCTS} >= 0;

# Carga total en compartimento c de camión k al salir del depósito
var load {TRUCKS, COMPS} >= 0;

# Asignación compartimento→producto: z[k,c,p]=1 si comp c de camión k lleva p
var z {TRUCKS, COMPS, PRODUCTS} binary;

# Tiempo de llegada de camión k a nodo i
var arrival {NODES, TRUCKS} >= 0;

# Fill ratio de compartimento c de camión k después de salir de nodo i
var fill {NODES, TRUCKS, COMPS} >= 0;

# Camión k es utilizado
var use_truck {TRUCKS} binary;

# ---------- FUNCIÓN OBJETIVO ----------
minimize TotalCost:
    # (1) Costos de distancia
    sum {i in NODES, j in NODES, k in TRUCKS} cost_km * dist[i,j] * x[i,j,k]
    # (2) Costos fijos
  + sum {k in TRUCKS} cost_fixed[k] * use_truck[k]
    # (3) Penalización por shortage
  + sum {j in STATIONS, p in PRODUCTS} penalty * shortage[j,p];

# ---------- RESTRICCIONES ----------

# (R1) Conservación de flujo: cada estación visitada exactamente una vez
subject to FlowIn {j in STATIONS}:
    sum {i in NODES, k in TRUCKS: i != j} x[i,j,k] = 1;

subject to FlowOut {j in STATIONS}:
    sum {i in NODES, k in TRUCKS: i != j} x[j,i,k] = 1;

# (R2) Camión sale y regresa al depósito
subject to DepotOut {k in TRUCKS}:
    sum {j in STATIONS} x[0,j,k] = use_truck[k];

subject to DepotIn {k in TRUCKS}:
    sum {j in STATIONS} x[j,0,k] = use_truck[k];

# (R3) Continuidad de ruta por camión
subject to FlowContinuity {k in TRUCKS, h in STATIONS}:
    sum {i in NODES: i != h} x[i,h,k] = sum {j in NODES: j != h} x[h,j,k];

# (R4) Sin auto-arcos
subject to NoSelfLoop {i in NODES, k in TRUCKS}:
    x[i,i,k] = 0;

# (R5) Satisfacción de demanda con shortage
subject to DemandMet {j in STATIONS, p in PRODUCTS}:
    sum {k in TRUCKS, c in COMPS} q[j,p,k,c] + shortage[j,p] = demand[j,p];

# (R6) Solo se entrega si el camión visita la estación
subject to DeliveryIfVisit {j in STATIONS, p in PRODUCTS, k in TRUCKS, c in COMPS}:
    q[j,p,k,c] <= demand[j,p] * sum {i in NODES: i != j} x[i,j,k];

# (R7) Compatibilidad compartimento→producto (un producto por compartimento)
subject to OneProductPerComp {k in TRUCKS, c in COMPS}:
    sum {p in PRODUCTS} z[k,c,p] = 1;

# (R8) Solo se entrega el producto asignado al compartimento
subject to CompProduct {j in STATIONS, p in PRODUCTS, k in TRUCKS, c in COMPS}:
    q[j,p,k,c] <= cap[k,c] * z[k,c,p];

# (R9) Capacidad de compartimento
subject to CompCapacity {k in TRUCKS, c in COMPS}:
    load[k,c] = sum {j in STATIONS, p in PRODUCTS} q[j,p,k,c];

subject to CompCapLimit {k in TRUCKS, c in COMPS}:
    load[k,c] <= cap[k,c];

# (R10) Fill ratio inicial (salida depósito)
subject to FillInit {k in TRUCKS, c in COMPS}:
    fill[0,k,c] = load[k,c] / cap[k,c];

# (R11) Estabilidad de carga: |fill[i,k,0] - fill[i,k,1]| <= delta
subject to StabilityPos {i in NODES, k in TRUCKS}:
    fill[i,k,0] - fill[i,k,1] <= delta;

subject to StabilityNeg {i in NODES, k in TRUCKS}:
    fill[i,k,1] - fill[i,k,0] <= delta;

# (R12) Ventanas de tiempo (formulación con BigM)
param BigM := 24;
subject to TimeWindow_Open {j in STATIONS, k in TRUCKS}:
    arrival[j,k] >= tw_open[j] - BigM * (1 - sum {i in NODES: i!=j} x[i,j,k]);

subject to TimeWindow_Close {j in STATIONS, k in TRUCKS}:
    arrival[j,k] <= tw_close[j] + BigM * (1 - sum {i in NODES: i!=j} x[i,j,k]);

# (R13) Propagación de tiempos de llegada (BigM formulation)
subject to TimePropagate {i in STATIONS, j in NODES, k in TRUCKS: i != j}:
    arrival[j,k] >= arrival[i,k] + service_time + dist[i,j]/speed
                    - BigM * (1 - x[i,j,k]);

subject to TimeDepartDepot {j in STATIONS, k in TRUCKS}:
    arrival[j,k] >= depart[k] + dist[0,j]/speed
                    - BigM * (1 - x[0,j,k]);
