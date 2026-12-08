"""Controlador (MVC): coordina el audio y el motor difuso. No razona: solo ejecuta el bucle.

Recorre el audio en pasos de 0,5 s, como si sonara en tiempo real. En cada paso:
  1. toma el ruido de ese medio segundo (de una grabación, de un escenario o fijo),
  2. se lo pasa al motor difuso junto con el LRA del audio,
  3. guarda lo que devuelve (objetivo, error, derivada, cambio, volumen) en el registro.
Al final aplica al audio el volumen de cada paso.
"""
from dataclasses import dataclass, field

import numpy as np

from modelo import audio
from modelo.motor_difuso import BucleControl, escenario_calle

PERIODO = 0.5          # s entre dos pasos del bucle


@dataclass
class Resultado:
    fs: int
    lra: float
    registro: list                                   # una fila (dict) por paso del bucle
    original: np.ndarray
    ajustado: np.ndarray                             # audio con el volumen del sistema
    mezcla_sin: np.ndarray = field(default=None)     # audio a volumen fijo + ruido
    mezcla_con: np.ndarray = field(default=None)     # audio ajustado + ruido
    volumen_fijo: float = 25.0
    final: bool = True                               # False = prototipo (solo volumen, sin graves ni mínimo)

    @property
    def duracion(self):
        return len(self.original) / self.fs


def serie_de_ruido(modo, n_pasos, grabacion=None, desfase_db=audio.DESFASE_DB, nivel_fijo_db=60.0):
    """Ruido en dB para cada paso del bucle.

    modo = 'grabacion': se mide la grabación cada 0,5 s y se pasa a dB con el desfase de calibración.
           'escenario': casa -> calle con claxon -> casa, estirado a la duración del audio.
           'fijo':      el mismo nivel todo el rato.
    `grabacion` es (señal, fs). Si la grabación es más corta que el audio, se repite.
    """
    if modo == 'grabacion':
        señal, fs = grabacion
        niveles = audio.ruido_en_db(audio.nivel_por_paso(señal, fs, PERIODO), desfase_db)
        return np.resize(niveles, n_pasos)            # np.resize repite si hace falta
    if modo == 'escenario':
        return escenario_calle(PERIODO, duracion=n_pasos * PERIODO)[1][:n_pasos]
    return np.full(n_pasos, float(nivel_fijo_db))


def ejecutar_bucle(ruidos, lra, volumen_inicial=25.0, final=True):
    """El bucle de control: un paso del motor difuso por cada medida de ruido.

    Versión final: 16 reglas (12 de volumen y 4 de graves) y mínimo audible. Con final=False,
    el prototipo: 12 reglas y solo volumen.
    """
    bucle = BucleControl(final=final, periodo=PERIODO, volumen_inicial=volumen_inicial)
    registro = []
    for k, ruido in enumerate(ruidos):
        paso = bucle.paso(float(ruido), lra)
        if paso['graves'] is None:
            paso['graves'] = 0.0                      # el prototipo no toca los graves
        registro.append({'t': k * PERIODO, 'ruido': float(ruido), **paso})
    return registro


def procesar(musica, modo='escenario', grabacion=None, desfase_db=audio.DESFASE_DB,
             nivel_fijo_db=60.0, volumen_inicial=25.0, mezclas=True, final=True):
    """Procesa un audio completo. `musica` y `grabacion` son (señal, fs) de audio.cargar().

    final=False usa el prototipo (solo volumen) en lugar de la versión final (volumen, graves y mínimo audible).
    """
    señal, fs = musica
    lra = audio.calcular_lra(señal, fs)
    n_pasos = max(1, int(np.ceil(len(señal) / fs / PERIODO)))

    ruidos = serie_de_ruido(modo, n_pasos, grabacion, desfase_db, nivel_fijo_db)
    registro = ejecutar_bucle(ruidos, lra, volumen_inicial, final)
    volumenes = [fila['volumen'] for fila in registro]
    graves = [fila['graves'] for fila in registro]
    ajustado = audio.aplicar_evolucion(audio.aplicar_graves(señal, fs, graves, PERIODO), fs, volumenes, PERIODO)
    res = Resultado(fs, lra, registro, señal, ajustado, volumen_fijo=volumen_inicial, final=final)

    if mezclas:   # para escuchar cómo sonaría en ese ambiente, sin y con el sistema
        canales = señal.shape[1]
        if modo == 'grabacion':
            ruido = audio.preparar_ruido_mezcla(*grabacion, desfase_db, fs, canales, len(señal))
        else:
            ruido = audio.ruido_sintetico(ruidos, fs, PERIODO, canales)[:len(señal)]
        # La música suena a 95 dB al 100 % (normalizada, como en una app de streaming) y encima va el volumen.
        k = audio.factor_normalizacion(señal, fs)
        sin = audio.mezclar(audio.aplicar(señal * k, volumen_inicial), ruido)
        con = audio.mezclar(ajustado * k, ruido)
        res.mezcla_sin, res.mezcla_con = audio.evitar_saturacion(sin, con)
    return res


def registro_csv(registro):
    """El registro de la evolución en CSV (lo que pide Erik), con coma decimal para Excel."""
    columnas = ['t', 'ruido', 'ruido_suave', 'objetivo_difuso', 'minimo', 'objetivo', 'error', 'derivada', 'cambio', 'volumen', 'graves']
    filas = [';'.join(columnas)]
    for f in registro:
        filas.append(';'.join(f'{f[c]:.2f}'.replace('.', ',') for c in columnas))
    return '\n'.join(filas) + '\n'
