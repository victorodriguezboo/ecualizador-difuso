"""Los 15 escenarios de validación de la versión final (tarea T8 de la planificación).

Cada escenario pone el sistema completo (audio + ruido -> bucle -> volumen y graves) en una
situación concreta, dice antes qué esperamos y comprueba lo que sale. Se ejecutan con pytest
(pruebas/test_escenarios.py) y con  python -m pruebas.escenarios  se imprime la tabla de la memoria.
"""
import io
from functools import lru_cache
from pathlib import Path

import numpy as np

import controlador
from modelo import audio
from modelo.motor_difuso import volumen_minimo

EJEMPLOS = Path(__file__).parents[1] / 'ejemplos'


@lru_cache(maxsize=None)
def ejemplo(nombre):
    return audio.cargar(EJEMPLOS / nombre)


POP, PODCAST, PELICULA, BRAHMS = ('musica_pop_VibeAce.ogg', 'podcast_voz.ogg', 'pelicula_simulada.ogg',
                                  'musica_clasica_Brahms.ogg')


def estable(res, desde=20.0):
    """Volumen y graves medios una vez estabilizado el bucle (a partir de `desde` segundos)."""
    t = np.array([f['t'] for f in res.registro])
    v = np.array([f['volumen'] for f in res.registro])[t >= desde]
    g = np.array([f['graves'] for f in res.registro])[t >= desde]
    return float(v.mean()), float(g.mean())


def fijo(musica, db):
    return controlador.procesar(ejemplo(musica), 'fijo', nivel_fijo_db=db, mezclas=False)


def lineal(ruido):
    """Control lineal de referencia: 25 % a 40 dB y 92 % a 90 dB, sin mirar el audio."""
    return float(np.clip(25 + (ruido - 40) * (91.7 - 25) / 50, 0, 100))


def musica_db(v):
    """Nivel de la música en la mezcla con un volumen v (%): 95 dB al 100 % y 40 dB de rango."""
    return audio.NIVEL_AL_100_DB + audio.RANGO_DB * (v / 100 - 1)


def num(x, d=1):
    return f'{x:.{d}f}'.replace('.', ',')


def v_g(v, g):
    if abs(g) < 0.05:
        return f'{num(v)} % · 0,0 dB'
    return f'{num(v)} % · {"+" if g > 0 else "−"}{num(abs(g))} dB'


# ---------------------------------------------------------------- escenarios estáticos
def e1():
    v, g = estable(fijo(PODCAST, 40))
    return 'Pódcast en casa tranquila (40 dB)', 'bajo, graves sin tocar', v_g(v, g), 20 <= v <= 30 and abs(g) < 1.5


def e2():
    v, g = estable(fijo(POP, 70))
    return 'Pop en una calle concurrida (70 dB)', 'alto y realce fuerte', v_g(v, g), 70 <= v <= 80 and g >= 8


def e3():
    v, g = estable(fijo(POP, 60))
    return 'Pop con una conversación cerca (60 dB)', 'medio y realce suave', v_g(v, g), 50 <= v <= 65 and 3 <= g <= 7


def e4():
    v_tranquila, _ = estable(fijo(POP, 50))
    v_concurrida, _ = estable(fijo(POP, 70))
    return ('Una calle tranquila (50 dB) frente a una calle concurrida (70 dB)',
            'con menos ruido, el volumen baja solo', f'{num(v_tranquila)} % frente a {num(v_concurrida)} %',
            v_tranquila <= v_concurrida - 15)


def e5():
    v, g = estable(fijo(PODCAST, 90))
    return ('Pódcast en el metro (90 dB)', 'el mínimo audible sube el volumen: la voz se oye por encima del ruido',
            f'{v_g(v, g)} (música a {num(musica_db(v), 0)} dB)', musica_db(v) >= 90 + 3 - 0.5)


def e6():
    v, g = estable(fijo(PODCAST, 30))
    return 'Pódcast en silencio total (30 dB)', 'bajo y sin realce de graves', v_g(v, g), v <= 30 and abs(g) < 1


def e7():
    v_pel, _ = estable(fijo(PELICULA, 40))
    v_pod, _ = estable(fijo(PODCAST, 40))
    return ('Película (21 LU) frente a pódcast (5 LU) en casa (40 dB)', 'la película, más alta por su dinámica',
            f'{num(v_pel)} % frente a {num(v_pod)} %', v_pel >= v_pod + 15)


def e8():
    res = controlador.procesar(ejemplo(PELICULA), 'grabacion', ejemplo('ruido_cafeteria.ogg'), mezclas=False)
    v, g = estable(res)
    return 'Película en una cafetería llena (grabación, ~72 dB)', 'muy alto y realce fuerte', v_g(v, g), v >= 85 and g >= 8


def e9():
    cafe = estable(controlador.procesar(ejemplo(BRAHMS), 'grabacion', ejemplo('ruido_cafeteria.ogg'), mezclas=False))
    casa = estable(fijo(BRAHMS, 40))
    return ('Música clásica en casa (40 dB) frente a en la cafetería', 'en la cafetería, más alta y con más graves',
            f'{v_g(*casa)} → {v_g(*cafe)}', cafe[0] > casa[0] + 20 and cafe[1] > casa[1] + 5)


# ---------------------------------------------------------------- escenarios del bucle (casa -> calle con claxon -> casa)
@lru_cache(maxsize=None)
def paseo():
    res = controlador.procesar(ejemplo(POP), 'escenario', mezclas=False)
    k = res.duracion / 60                                   # el escenario se estira a lo que dure el audio
    reg = res.registro
    t = np.array([f['t'] for f in reg])
    return k, t, np.array([f['volumen'] for f in reg]), np.array([f['objetivo'] for f in reg])


def e10():
    k, t, v, _ = paseo()
    s = float(t[np.where((t >= 10 * k) & (v >= 70))[0][0]] - 10 * k)
    return 'Salir de casa (40 dB) a la calle (70 dB)', 'pasa del 70 % en 4 s como mucho', f'{num(s)} s', s <= 4


def e11():
    k, t, v, o = paseo()
    zona = (t >= 25 * k - 1) & (t < 25 * k + 6)
    return ('Claxon de 1,5 s a 90 dB en la calle', 'el volumen no salta al objetivo (92 %)',
            f'máximo {num(v[zona].max())} %', v[zona].max() < o[zona].max() - 3)


def e12():
    k, t, v, _ = paseo()
    s = float(t[np.where((t >= 40 * k) & (v <= 30))[0][0]] - 40 * k)
    return 'Volver de la calle a casa', 'baja al 30 % en 8 s como mucho', f'{num(s)} s', s <= 8


def e13():
    k, t, v, _ = paseo()
    zona = (t >= 16 * k) & (t < 24 * k)
    rango = float(v[zona].max() - v[zona].min())
    return ('Ruido de la calle con oscilaciones de ±1,5 dB', 'el volumen no tiembla (±1 punto)',
            f'varía {num(rango)} puntos', rango <= 2)


# ---------------------------------------------------------------- otros
def e14():
    import av
    x, fs = ejemplo(PODCAST)
    buf = io.BytesIO()
    with av.open(buf, 'w', format='mp4') as cont:                 # se fabrica un M4A como el del móvil
        flujo = cont.add_stream('aac', rate=fs)
        flujo.layout = 'mono'
        trama = av.AudioFrame.from_ndarray(x[:, 0].astype(np.float32)[None, :], format='fltp', layout='mono')
        trama.sample_rate = fs
        for paquete in list(flujo.encode(trama)) + list(flujo.encode(None)):
            cont.mux(paquete)
    y, fs2 = audio.cargar(io.BytesIO(buf.getvalue()))
    a, b = audio.calcular_lra(x, fs), audio.calcular_lra(y, fs2)
    return ('Audio grabado con el móvil (M4A)', 'se carga y mide lo mismo que el original',
            f'LRA {num(b)} frente a {num(a)} LU', abs(a - b) < 0.3)


def e15():
    v_pel, _ = estable(fijo(PELICULA, 40))
    v_metro, _ = estable(fijo(PODCAST, 90))
    return ('Comparación con un control lineal (solo ruido)', 'el difuso tiene en cuenta la dinámica y que el ruido no tape la música',
            f'película en casa: {num(v_pel)} % frente a {num(lineal(40))} %; metro: música a {num(musica_db(v_metro), 0)} dB '
            f'frente a {num(musica_db(lineal(90)), 0)} dB (ruido a 90 dB)',
            v_pel > lineal(40) + 15 and musica_db(v_metro) >= 93 - 0.5 > musica_db(lineal(90)))


ESCENARIOS = [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15]

if __name__ == '__main__':
    for n, e in enumerate(ESCENARIOS, 1):
        nombre, esperado, obtenido, ok = e()
        print(f'{n:>2} | {nombre} | {esperado} | {obtenido} | {"OK" if ok else "FALLA"}')
