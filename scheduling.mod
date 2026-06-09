# ============================================================
#  scheduling.mod  –  Pregunta 2: Scheduling de Carga
#  Minimizar makespan con restricciones de precedencia y
#  no-solapamiento en bahías.
# ============================================================

set TRUCKS  := {1, 2};
set COMPS   := {0, 1};
set OPS;        # operaciones: (truck,comp) pares

# Tiempo de procesamiento de cada operación [min]
param proc {OPS} >= 0;

# Bahía que usa cada operación (R=bahía Regular, D=bahía Diésel)
param bay {OPS} symbolic;

# Tiempo de inicio de operación o
var s {OPS} >= 0;

# Makespan
var C >= 0;

# Variable binaria: yij=1 si operación i precede a j en la misma bahía
set PAIRS := {i in OPS, j in OPS: i < j and bay[i] = bay[j]};
var y {PAIRS} binary;

param BigM := 1000;

# ---------- FUNCIÓN OBJETIVO ----------
minimize Makespan: C;

# ---------- RESTRICCIONES ----------

# Makespan >= fin de cada operación
subject to MakespanDef {o in OPS}:
    C >= s[o] + proc[o];

# Precedencia intra-camión: C0 termina antes de que C1 empiece
subject to IntraTruck {k in TRUCKS}:
    s[k*10+1] >= s[k*10+0] + proc[k*10+0];

# No-solapamiento en bahía (disyuntivo)
subject to NoOverlapAB {(i,j) in PAIRS}:
    s[j] >= s[i] + proc[i] - BigM * (1 - y[i,j]);

subject to NoOverlapBA {(i,j) in PAIRS}:
    s[i] >= s[j] + proc[j] - BigM * y[i,j];
