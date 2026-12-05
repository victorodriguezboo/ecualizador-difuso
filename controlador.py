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
from modelo.motor_difuso import BucleControl, escenario_calle, volumenes_rapidos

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
    hora: float = None                               # None = prototipo (sin hora ni graves)
    volumen_mediodia: list = None                    # el mismo caso a las 12:00, para ver el efecto de la hora
    horas: list = None                               # (hora, texto, volumen medio) a las 12:00, 23:00 y 03:00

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


def ejecutar_bucle(ruidos, lra, volumen_inicial=25.0, hora=None):
    """El bucle de control: un paso del motor difuso por cada medida de ruido.

    Con `hora` (en horas, 0-24) se usa la versión final: 48 reglas, volumen y graves. Sin hora,
    el prototipo: 12 reglas (tabla de día) y solo volumen.
    """
    bucle = BucleControl(con_hora=hora is not None, periodo=PERIODO, volumen_inicial=volumen_inicial)
    registro = []
    for k, ruido in enumerate(ruidos):
        paso = bucle.paso(float(ruido), lra, hora)
        if paso['graves'] is None:
            paso['graves'] = 0.0                      # sin hora no se tocan los graves
        registro.append({'t': k * PERIODO, 'ruido': float(ruido), **paso})
    return registro


def procesar(musica, modo='escenario', grabacion=None, desfase_db=audio.DESFASE_DB,
             nivel_fijo_db=60.0, volumen_inicial=25.0, mezclas=True, hora=None):
    """Procesa un audio completo. `musica` y `grabacion` son (señal, fs) de audio.cargar().

    `hora` (0-24, admite decimales: 18.5 = 18:30) activa la versión final con graves.
    """
    señal, fs = musica
    lra = audio.calcular_lra(señal, fs)
    n_pasos = max(1, int(np.ceil(len(señal) / fs / PERIODO)))

    ruidos = serie_de_ruido(modo, n_pasos, grabacion, desfase_db, nivel_fijo_db)
    registro = ejecutar_bucle(ruidos, lra, volumen_inicial, hora)
    volumenes = [fila['volumen'] for fila in registro]
    graves = [fila['graves'] for fila in registro]
    ajustado = audio.aplicar_evolucion(audio.aplicar_graves(señal, fs, graves, PERIODO), fs, volumenes, PERIODO)
    res = Resultado(fs, lra, registro, señal, ajustado, volumen_fijo=volumen_inicial, hora=hora)
    if hora is not None:   # el mismo ruido a otras horas: así se ve cuánto cambia el volumen por la hora
        otras = {h: volumenes_rapidos(ruidos, lra, h, PERIODO, volumen_inicial=volumen_inicial) for h in (12.0, 23.0, 3.0)}
        res.volumen_mediodia = otras[12.0]
        res.horas = [(h, t, float(np.mean(otras[h]))) for h, t in ((12.0, '12:00'), (23.0, '23:00'), (3.0, '03:00'))]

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
