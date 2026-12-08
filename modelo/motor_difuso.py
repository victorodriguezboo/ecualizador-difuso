"""Motor difuso del ecualizador adaptativo (diseño de la sesión 6)."""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

from modelo.audio import NIVEL_AL_100_DB, RANGO_DB

# ---------- Universos de discurso ----------
U_RUIDO = np.linspace(25, 95, 701)      # dB SPL
U_LRA = np.linspace(0, 25, 501)        # LU
U_VOL = np.linspace(0, 100, 1001)        # %
U_GRAVES = np.linspace(-3, 12, 751)    # dB

# ---------- Funciones de pertenencia ----------
MF = {
    'ruido': {
        'silencioso':  ('trap', [25, 25, 38, 48]),
        'moderado':    ('trap', [40, 50, 58, 66]),
        'ruidoso':     ('trap', [58, 66, 74, 82]),
        'muy ruidoso': ('trap', [74, 82, 95, 95]),
    },
    'dinamica': {
        'baja':  ('trap', [0, 0, 6, 9]),
        'media': ('tri',  [6, 10, 14]),
        'alta':  ('trap', [11, 15, 25, 25]),
    },
    'volumen': {
        'muy bajo': ('tri', [0, 0, 25]),
        'bajo':     ('tri', [0, 25, 50]),
        'medio':    ('tri', [25, 50, 75]),
        'alto':     ('tri', [50, 75, 100]),
        'muy alto': ('tri', [75, 100, 100]),
    },
    'graves': {
        'neutro':        ('tri',  [-3, 0, 3]),
        'realce suave':  ('tri',  [1, 4, 7]),
        'realce fuerte': ('trap', [5, 8, 12, 12]),
    },
}
UNIV = {'ruido': U_RUIDO, 'dinamica': U_LRA, 'volumen': U_VOL, 'graves': U_GRAVES}

def curva(var, etiqueta, u=None):
    u = UNIV[var] if u is None else u
    tipo, p = MF[var][etiqueta]
    if tipo == 'trap':
        return fuzz.trapmf(u, p)
    return fuzz.trimf(u, p)

def grado(var, etiqueta, x):
    return float(fuzz.interp_membership(UNIV[var], curva(var, etiqueta), x))

# ---------- Base de reglas ----------
R, D = ['silencioso', 'moderado', 'ruidoso', 'muy ruidoso'], ['baja', 'media', 'alta']
FAM_VOLUMEN = [['bajo', 'bajo', 'medio'],          # fila: ruido · columnas: dinámica (baja, media, alta)
               ['medio', 'medio', 'alto'],
               ['alto', 'alto', 'muy alto'],
               ['muy alto', 'muy alto', 'muy alto']]
FAM_GRAVES = {'silencioso': 'neutro', 'moderado': 'realce suave', 'ruidoso': 'realce fuerte',
              'muy ruidoso': 'realce fuerte'}


def _vars(final=True):
    v = {}
    v['ruido'] = ctrl.Antecedent(U_RUIDO, 'ruido')
    v['dinamica'] = ctrl.Antecedent(U_LRA, 'dinamica')
    v['volumen'] = ctrl.Consequent(U_VOL, 'volumen')
    if final:
        v['graves'] = ctrl.Consequent(U_GRAVES, 'graves')
    for name, var in v.items():
        for et in MF[name]:
            var[et] = curva(name, et)
        if isinstance(var, ctrl.Consequent):
            var.defuzzify_method = 'centroid'
    return v


def sistema(final=True):
    """Controlador de objetivo. Versión final: 12 reglas de volumen (ruido y dinámica) y 4 de graves
    (ruido) = 16 reglas. final=False es el prototipo: solo las 12 de volumen."""
    v = _vars(final)
    reglas = [ctrl.Rule(v['ruido'][r] & v['dinamica'][d], v['volumen'][FAM_VOLUMEN[i][j]])
              for i, r in enumerate(R) for j, d in enumerate(D)]
    if final:
        reglas += [ctrl.Rule(v['ruido'][r], v['graves'][FAM_GRAVES[r]]) for r in R]
    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(reglas)), len(reglas)

def inferir(sim, ruido, dinamica):
    sim.input['ruido'] = ruido
    sim.input['dinamica'] = min(dinamica, 25)
    sim.compute()
    return dict(sim.output)


# ---------- Mínimo audible (versión final) ----------
# Con el centroide el volumen nunca llega al 100 % (como mucho, 91,7 %): en sitios muy ruidosos (un metro,
# 90 dB) las reglas dejarían la música casi a la altura del ruido. La música suena a
# NIVEL_AL_100_DB al 100 % y el volumen la baja RANGO_DB dB de 100 % a 0 % (modelo/audio.py). El volumen
# objetivo nunca baja del que deja la música MARGEN_AUDIBLE_DB por encima del ruido.
MARGEN_AUDIBLE_DB = 3.0

def volumen_minimo(ruido, margen=MARGEN_AUDIBLE_DB):
    """Volumen (%) con el que la música suena `margen` dB por encima del ruido (entre 0 y 100)."""
    return float(np.clip(100 * (1 + (ruido + margen - NIVEL_AL_100_DB) / RANGO_DB), 0, 100))


# =====================================================================
# Controlador de seguimiento: lleva el volumen hacia el objetivo poco a poco
# =====================================================================
U_ERROR = np.linspace(-60, 60, 1201)     # % (objetivo - volumen actual)
U_DERIV = np.linspace(-20, 20, 401)      # %/s (derivada del error)
U_CAMBIO = np.linspace(-10, 15, 1251)    # % por paso (sube más deprisa de lo que baja)

MF['error'] = {
    'negativo grande': ('trap', [-60, -60, -25, -12]),
    'negativo':        ('tri',  [-25, -10, 0]),
    'cero':            ('tri',  [-4, 0, 4]),
    'positivo':        ('tri',  [0, 10, 25]),
    'positivo grande': ('trap', [12, 25, 60, 60]),
}
MF['derivada'] = {
    'disminuye': ('trap', [-20, -20, -6, 0]),
    'estable':   ('tri',  [-4, 0, 4]),
    'aumenta':   ('trap', [0, 6, 20, 20]),
}
MF['cambio'] = {
    'baja rápido':     ('trap', [-10, -10, -7, -4]),
    'baja':            ('tri',  [-4, -2, 0]),
    'mantiene':        ('tri',  [-1, 0, 1]),
    'sube':            ('tri',  [0, 2, 4]),
    'sube rápido':     ('tri',  [3, 7, 11]),
    'sube muy rápido': ('trap', [10, 13, 15, 15]),
}
UNIV.update({'error': U_ERROR, 'derivada': U_DERIV, 'cambio': U_CAMBIO})

E = ['negativo grande', 'negativo', 'cero', 'positivo', 'positivo grande']
DE = ['disminuye', 'estable', 'aumenta']
FAM_SEGUIMIENTO = {   # fila: error · columnas: derivada (disminuye, estable, aumenta)
    'negativo grande': ['baja rápido', 'baja rápido', 'baja rápido'],
    'negativo':        ['baja rápido', 'baja', 'baja'],
    'cero':            ['mantiene', 'mantiene', 'mantiene'],
    'positivo':        ['sube', 'sube', 'sube'],
    # Si falta mucho y la distancia no se cierra (el ruido sigue subiendo), sube muy rápido:
    # así el volumen alcanza al ruido en unos 2,5 s y la música no se pierde.
    'positivo grande': ['sube rápido', 'sube muy rápido', 'sube muy rápido'],
}

def seguimiento():
    """Controlador de seguimiento: (error, derivada) -> cambio de volumen. 15 reglas."""
    v = {'error': ctrl.Antecedent(U_ERROR, 'error'), 'derivada': ctrl.Antecedent(U_DERIV, 'derivada'),
         'cambio': ctrl.Consequent(U_CAMBIO, 'cambio')}
    for name, var in v.items():
        for et in MF[name]:
            var[et] = curva(name, et)
    v['cambio'].defuzzify_method = 'centroid'
    reglas = [ctrl.Rule(v['error'][e] & v['derivada'][d], v['cambio'][FAM_SEGUIMIENTO[e][j]])
              for e in E for j, d in enumerate(DE)]
    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(reglas)), len(reglas)


class BucleControl:
    """Bucle de control: se llama a paso() cada `periodo` segundos.

    1. Suaviza el ruido medido (media exponencial) para no reaccionar a picos sueltos.
       Si el ruido sube se sigue más deprisa (alfa_sube) que si baja (alfa_baja): cuando
       entras en un sitio ruidoso hay que reaccionar ya, o la música deja de oírse.
    2. El controlador de objetivo calcula a qué volumen (y graves) hay que llegar. En la versión final
       el objetivo nunca baja del mínimo audible: que el ruido no tape la música.
    3. Calcula el error (objetivo - volumen actual) y su derivada.
    4. El controlador de seguimiento decide cuánto cambiar el volumen en este paso.
    5. Aplica el cambio (sin salir de 0-100 %).
    """
    def __init__(self, final=True, periodo=0.5, alfa_sube=0.5, alfa_baja=0.3, volumen_inicial=25.0):
        self.objetivo_sim, _ = sistema(final)
        self.seg_sim, _ = seguimiento()
        self.final, self.periodo = final, periodo
        self.alfa_sube, self.alfa_baja = alfa_sube, alfa_baja
        self.volumen = volumen_inicial
        self.ruido_suave = None
        self.error_anterior = None

    def paso(self, ruido_medido, dinamica):
        # 1. suavizado del ruido
        if self.ruido_suave is None:
            self.ruido_suave = ruido_medido
        alfa = self.alfa_sube if ruido_medido > self.ruido_suave else self.alfa_baja
        self.ruido_suave = alfa * ruido_medido + (1 - alfa) * self.ruido_suave
        r = float(np.clip(self.ruido_suave, 25, 95))
        # 2. objetivo
        obj = inferir(self.objetivo_sim, r, dinamica)
        minimo = volumen_minimo(r) if self.final else 0.0
        objetivo = max(obj['volumen'], minimo)
        # 3. error y derivada
        error = objetivo - self.volumen
        if self.error_anterior is None:
            self.error_anterior = error
        derivada = (error - self.error_anterior) / self.periodo
        self.error_anterior = error
        # 4. seguimiento
        self.seg_sim.input['error'] = float(np.clip(error, -60, 60))
        self.seg_sim.input['derivada'] = float(np.clip(derivada, -20, 20))
        self.seg_sim.compute()
        cambio = float(self.seg_sim.output['cambio'])
        # 5. aplicar
        self.volumen = float(np.clip(self.volumen + cambio, 0, 100))
        return {'ruido_suave': r, 'objetivo_difuso': obj['volumen'], 'minimo': minimo, 'objetivo': objetivo,
                'graves': obj.get('graves'),
                'error': error, 'derivada': derivada, 'cambio': cambio, 'volumen': self.volumen}


def simular(ruidos, dinamica, periodo=0.5, final=True, volumen_inicial=25.0):
    """Ejecuta el bucle sobre una lista de medidas de ruido (una por periodo)."""
    bucle = BucleControl(final=final, periodo=periodo, volumen_inicial=volumen_inicial)
    return [dict(t=k * periodo, ruido=x, **bucle.paso(x, dinamica)) for k, x in enumerate(ruidos)]


def escenario_calle(periodo=0.5, semilla=1, duracion=60.0):
    """Casa (40 dB) -> calle (70 dB) con un claxon (90 dB, 1,5 s) -> casa.

    Con la duración por defecto (60 s): calle de 10 a 40 s y claxon a los 25 s.
    Con otra duración se estiran los tramos en la misma proporción.
    """
    rng = np.random.default_rng(semilla)
    t = np.arange(0, duracion, periodo)
    k = duracion / 60.0
    ruido = np.where((t >= 10 * k) & (t < 40 * k), 70.0, 40.0) + rng.normal(0, 1.5, len(t))
    ruido[(t >= 25 * k) & (t < 25 * k + 1.5)] = 90.0
    return t, ruido


# =====================================================================
# Explicación de un instante (lo que hace skfuzzy por dentro, paso a paso)
# =====================================================================
def explicar_objetivo(ruido, dinamica, final=True):
    """Cálculo de un instante del controlador de objetivo, paso a paso.

    Devuelve los grados de cada entrada, las reglas de volumen que se activan con su fuerza, la figura
    agregada y el centroide. En la versión final (final=True) también las reglas de graves, su centroide y
    el mínimo audible, y el objetivo es el mayor de centroide y mínimo. Coincide con lo que calcula skfuzzy.
    """
    dinamica = min(dinamica, 25)
    g_r = {et: grado('ruido', et, ruido) for et in R}
    g_d = {et: grado('dinamica', et, dinamica) for et in D}
    reglas = []
    for i, r in enumerate(R):
        for j, d in enumerate(D):
            fuerza = min(g_r[r], g_d[d])                    # Y = mínimo
            if fuerza > 0:
                reglas.append({'ruido': r, 'dinamica': d, 'volumen': FAM_VOLUMEN[i][j], 'fuerza': fuerza})
    agregada = np.zeros_like(U_VOL)
    for regla in reglas:                                   # implicación = mínimo, agregación = máximo
        agregada = np.fmax(agregada, np.fmin(regla['fuerza'], curva('volumen', regla['volumen'])))
    centroide = float(fuzz.defuzz(U_VOL, agregada, 'centroid')) if agregada.any() else float('nan')
    res = {'grados_ruido': g_r, 'grados_dinamica': g_d, 'reglas': reglas,
           'agregada': agregada, 'centroide': centroide}
    if final:
        reglas_g = [{'ruido': r, 'graves': FAM_GRAVES[r], 'fuerza': g_r[r]} for r in R if g_r[r] > 0]
        agr_g = np.zeros_like(U_GRAVES)
        for regla in reglas_g:
            agr_g = np.fmax(agr_g, np.fmin(regla['fuerza'], curva('graves', regla['graves'])))
        res.update(reglas_graves=reglas_g, agregada_graves=agr_g,
                   centroide_graves=float(fuzz.defuzz(U_GRAVES, agr_g, 'centroid')) if agr_g.any() else 0.0,
                   minimo=volumen_minimo(ruido), objetivo=max(centroide, volumen_minimo(ruido)))
    return res


def explicar_seguimiento(error, derivada):
    """Lo mismo para el controlador de seguimiento: (error, derivada) -> cambio."""
    error, derivada = float(np.clip(error, -60, 60)), float(np.clip(derivada, -20, 20))
    g_e = {et: grado('error', et, error) for et in E}
    g_d = {et: grado('derivada', et, derivada) for et in DE}
    reglas = [{'error': e, 'derivada': d, 'cambio': FAM_SEGUIMIENTO[e][j], 'fuerza': min(g_e[e], g_d[d])}
              for e in E for j, d in enumerate(DE) if min(g_e[e], g_d[d]) > 0]
    agregada = np.zeros_like(U_CAMBIO)
    for regla in reglas:
        agregada = np.fmax(agregada, np.fmin(regla['fuerza'], curva('cambio', regla['cambio'])))
    centroide = float(fuzz.defuzz(U_CAMBIO, agregada, 'centroid')) if agregada.any() else 0.0
    return {'grados_error': g_e, 'grados_derivada': g_d, 'reglas': reglas,
            'agregada': agregada, 'centroide': centroide}
