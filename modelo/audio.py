"""Módulo de audio: carga ficheros, mide la dinámica (LRA) y el ruido, y aplica el volumen.

Este módulo ejecuta el ajuste pero no decide cuánto ajustar: eso es del motor difuso.
"""
import io

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

# ---------- Parámetros del LRA (EBU Tech 3342) ----------
VENTANA_S = 3.0          # duración de cada ventana de sonoridad (s)
SALTO_S = 0.1            # cada cuánto empieza una ventana nueva (s)
PUERTA_ABSOLUTA = -70.0  # LUFS: por debajo se considera silencio
PUERTA_RELATIVA = -20.0  # LU respecto a la media: por debajo se considera demasiado flojo
PERCENTIL_BAJO, PERCENTIL_ALTO = 10, 95

# ---------- Mapa de volumen a ganancia ----------
RANGO_DB = 40.0          # 100 % -> 0 dB, 50 % -> -20 dB, 0 % -> -40 dB

# ---------- Mezcla para escuchar el resultado ----------
# Para oír la música «dentro» del ruido hay que poner los dos en la misma escala.
# Convenio para el ruido: 0 LUFS = 100 dB SPL. Así una calle de 70 dB queda a -30 LUFS.
DESFASE_DB = 100.0
DB_SPL_A_LUFS = -DESFASE_DB
# Nivel de la música al 100 % de volumen: 95 dB. En la UE los reproductores portátiles se limitan
# a unos 100 dB. Antes de mezclar, la música se normaliza (como hacen Spotify o YouTube) para que
# una canción grabada floja y una fuerte suenen igual, y se pone a ese nivel en la escala del ruido.
NIVEL_AL_100_DB = 95.0
SONORIDAD_REPRODUCCION = NIVEL_AL_100_DB - DESFASE_DB     # -5 LUFS en la escala de la mezcla


# =====================================================================
# Cargar y guardar
# =====================================================================
def cargar(fichero):
    """Lee un fichero de audio: una ruta o el fichero subido desde Streamlit.

    Devuelve (señal, fs). `señal` es una matriz (muestras, canales) con valores
    entre -1 y 1, y `fs` son las muestras por segundo.
    WAV, FLAC, OGG y MP3 los lee `soundfile`. Si falla (por ejemplo, un M4A grabado
    con el móvil), se prueba con PyAV, que trae su propio decodificador.
    """
    datos = fichero.read() if hasattr(fichero, 'read') else open(fichero, 'rb').read()
    try:
        señal, fs = sf.read(io.BytesIO(datos), always_2d=True)
    except Exception:
        señal, fs = _cargar_con_av(datos)
    return señal.astype(np.float64), fs


def _cargar_con_av(datos):
    import av  # solo hace falta para formatos que soundfile no lee
    with av.open(io.BytesIO(datos)) as contenedor:
        flujo = contenedor.streams.audio[0]
        fs = flujo.codec_context.sample_rate
        bloques = []
        for trama in contenedor.decode(flujo):
            x = trama.to_ndarray()
            if x.dtype.kind == 'i':
                x = x / np.iinfo(x.dtype).max
            if trama.format.is_planar:
                bloques.append(x.T)                                # (muestras, canales)
            else:
                bloques.append(x.reshape(-1, len(trama.layout.channels)))
    return np.concatenate(bloques).astype(np.float64), fs


def guardar(señal, fs, destino):
    """Guarda en WAV. `destino` puede ser una ruta o un BytesIO (para descargarlo en Streamlit)."""
    sf.write(destino, np.clip(señal, -1, 1), fs, format='WAV', subtype='PCM_16')


def a_wav(señal, fs):
    """Devuelve el audio como bytes WAV, para st.audio y los botones de descarga."""
    buf = io.BytesIO()
    guardar(señal, fs, buf)
    return buf.getvalue()


def igualar(señal, fs, fs_destino, canales_destino):
    """Cambia la frecuencia de muestreo y el número de canales para poder mezclar."""
    if fs != fs_destino:
        señal = resample_poly(señal, fs_destino, fs, axis=0)
    if señal.shape[1] != canales_destino:
        señal = np.repeat(señal.mean(axis=1, keepdims=True), canales_destino, axis=1)
    return señal


# =====================================================================
# Medir
# =====================================================================
def _energia_k(señal, fs):
    """Energía de cada muestra con la ponderación K (filtra como el oído), sumando canales.

    Pensado para mono y estéreo, donde todos los canales pesan lo mismo.
    """
    señal = np.asarray(señal).reshape(len(señal), -1)  # una columna por canal, también en mono
    energia = np.zeros(len(señal))
    for canal in señal.T:
        for filtro in pyln.Meter(fs)._filters.values():
            canal = filtro.apply_filter(canal)
        energia += canal ** 2
    return energia


def _a_lufs(energia_media):
    with np.errstate(divide='ignore'):  # el silencio total da -inf, y la puerta absoluta lo descarta
        return -0.691 + 10 * np.log10(energia_media)


def _sonoridad_corto_plazo(señal, fs):
    """Sonoridad en LUFS de cada ventana de 3 s, con una ventana nueva cada 0,1 s."""
    energia = _energia_k(señal, fs)
    # Energía media de cada ventana. Con la suma acumulada basta restar dos valores,
    # sin volver a sumar la ventana entera cada vez.
    ventana, salto = round(VENTANA_S * fs), round(SALTO_S * fs)
    acumulada = np.concatenate(([0.0], np.cumsum(energia)))
    inicios = np.arange(0, len(energia) - ventana + 1, salto)
    energia_media = (acumulada[inicios + ventana] - acumulada[inicios]) / ventana
    return _a_lufs(energia_media)


def calcular_lra(señal, fs):
    """Rango de sonoridad (LRA) en LU: cuánto varía el volumen dentro del audio (EBU Tech 3342).

    Devuelve 0.0 si no hay nada que medir: audio de menos de 3 s o en silencio.
    """
    sonoridad = _sonoridad_corto_plazo(señal, fs)

    # 1. Puerta absoluta: fuera el silencio.
    sonoridad = sonoridad[sonoridad >= PUERTA_ABSOLUTA]
    if sonoridad.size == 0:
        return 0.0

    # 2. Puerta relativa: fuera lo que quede 20 LU por debajo de la media.
    #    La media se hace en energía, no en dB, y luego se vuelve a pasar a dB.
    media = 10 * np.log10(np.mean(10 ** (sonoridad / 10)))
    sonoridad = sonoridad[sonoridad >= media + PUERTA_RELATIVA]

    # 3. Distancia entre el percentil 10 y el 95, para que los extremos sueltos no cuenten.
    bajo, alto = np.percentile(sonoridad, [PERCENTIL_BAJO, PERCENTIL_ALTO])
    return float(alto - bajo)


def sonoridad_integrada(señal, fs):
    """Sonoridad media del fichero en LUFS (para la mezcla)."""
    return float(pyln.Meter(fs).integrated_loudness(np.asarray(señal)))


def nivel_por_paso(señal, fs, periodo=0.5):
    """Nivel (en LUFS, es decir, relativo al fichero) de cada trozo de `periodo` segundos.

    Es lo que «oye» el micrófono en cada paso del bucle.
    """
    energia = _energia_k(señal, fs)
    n = round(periodo * fs)
    pasos = len(energia) // n
    return _a_lufs(energia[:pasos * n].reshape(pasos, n).mean(axis=1) + 1e-12)


def ruido_en_db(niveles, desfase_db=DESFASE_DB):
    """Pasa los niveles de la grabación (LUFS, relativos al fichero) a dB SPL (calibración).

    Un micrófono no sabe cuántos dB reales hay: solo mide «más fuerte» o «más flojo».
    Para pasar a dB reales se suma un desfase fijo, que se mide una vez con un sonómetro
    (o una app de sonómetro del móvil) grabando a la vez en el mismo sitio.
    Por defecto: 0 LUFS = 100 dB SPL, que es el convenio de los ficheros de ejemplo.
    """
    return np.asarray(niveles, dtype=float) + desfase_db


# =====================================================================
# Aplicar el ajuste
# =====================================================================
def ganancia(volumen):
    """Convierte el volumen (%) en el número por el que se multiplica la señal."""
    db = RANGO_DB * (np.asarray(volumen) / 100 - 1)
    return 10 ** (db / 20)


def aplicar(señal, volumen):
    """Devuelve la señal con el volumen aplicado. Nunca amplifica: 100 % deja el audio igual."""
    return señal * ganancia(volumen)


def aplicar_evolucion(señal, fs, volumenes, periodo=0.5):
    """Aplica un volumen distinto en cada paso del bucle.

    Entre un paso y el siguiente la ganancia cambia poco a poco (interpolación en dB),
    para que no se oigan saltos ni chasquidos.
    """
    volumenes = np.asarray(volumenes, dtype=float)
    t_pasos = (np.arange(len(volumenes)) + 0.5) * periodo      # centro de cada paso
    t = np.arange(len(señal)) / fs
    db = RANGO_DB * (np.interp(t, t_pasos, volumenes) / 100 - 1)
    return señal * (10 ** (db / 20))[:, None]


FRECUENCIA_GRAVES = 150.0   # Hz: por debajo de aquí está lo que llamamos «graves»


def aplicar_graves(señal, fs, graves_db, periodo=0.5):
    """Realza o recorta los graves con un valor en dB distinto en cada paso del bucle.

    Se separa la parte grave del audio (filtro paso bajo a 150 Hz, sin desfase) y se le aplica su
    ganancia: salida = audio + (ganancia - 1) · graves. Con 0 dB el audio queda igual. La ganancia
    cambia poco a poco entre pasos, igual que el volumen, para que no se oigan saltos.
    """
    graves_db = np.asarray(graves_db, dtype=float)
    if not np.any(np.abs(graves_db) > 0.05):
        return señal
    sos = butter(2, FRECUENCIA_GRAVES, 'lowpass', fs=fs, output='sos')
    graves = sosfiltfilt(sos, señal, axis=0)
    t_pasos = (np.arange(len(graves_db)) + 0.5) * periodo
    db = np.interp(np.arange(len(señal)) / fs, t_pasos, graves_db)
    return señal + ((10 ** (db / 20)) - 1)[:, None] * graves


# =====================================================================
# Ruido para la mezcla
# =====================================================================
def ruido_sintetico(niveles_db, fs, periodo=0.5, canales=2, semilla=0):
    """Fabrica un ruido de fondo que sigue una lista de niveles en dB SPL (uno por paso).

    Se usa para poder escuchar el escenario simulado. Es ruido rosado (más parecido al
    ruido de la calle que el blanco), ya en la escala de la mezcla (dB SPL - 100 LUFS).
    """
    rng = np.random.default_rng(semilla)
    n = round(len(niveles_db) * periodo * fs)
    blanco = rng.standard_normal(n)
    espectro = np.fft.rfft(blanco)
    f = np.fft.rfftfreq(n, 1 / fs)
    espectro[1:] /= np.sqrt(f[1:])                 # rosado: misma energía por octava
    espectro[f < 20] = 0
    rosado = np.fft.irfft(espectro, n)
    rosado *= np.sqrt(10 ** 0.0691 / _energia_k(rosado, fs).mean())     # a 0 LUFS
    t_pasos = (np.arange(len(niveles_db)) + 0.5) * periodo
    db = np.interp(np.arange(n) / fs, t_pasos, np.asarray(niveles_db) + DB_SPL_A_LUFS)
    return np.repeat((rosado * 10 ** (db / 20))[:, None], canales, axis=1)


def preparar_ruido_mezcla(ruido, fs_ruido, desfase_db, fs, canales, n_muestras):
    """Pone una grabación de ruido en la escala de la mezcla y con la longitud de la música.

    Si la grabación se ha calibrado con otro desfase, se corrige para que en la mezcla
    suene al nivel en dB que se ha medido.
    """
    ruido = igualar(ruido, fs_ruido, fs, canales)
    if len(ruido) < n_muestras:                               # si es más corta, se repite
        ruido = np.tile(ruido, (int(np.ceil(n_muestras / len(ruido))), 1))
    return ruido[:n_muestras] * 10 ** ((desfase_db - DESFASE_DB) / 20)


def factor_normalizacion(señal, fs, objetivo=SONORIDAD_REPRODUCCION):
    """Por cuánto hay que multiplicar el audio para que su sonoridad media sea `objetivo` (LUFS)."""
    actual = sonoridad_integrada(señal, fs)
    return 1.0 if not np.isfinite(actual) else 10 ** ((objetivo - actual) / 20)   # silencio: se deja igual


def mezclar(musica, ruido):
    """Suma música y ruido (para escuchar cómo sonaría en ese ambiente)."""
    return musica + ruido[:len(musica)]


def evitar_saturacion(*señales):
    """Si alguna se pasa de 1 (saturaría), baja todas en la misma proporción.

    Se bajan todas juntas para que las mezclas «sin ajuste» y «con ajuste» se puedan comparar.
    """
    pico = max(float(np.max(np.abs(x))) for x in señales)
    factor = 0.98 / pico if pico > 0.98 else 1.0
    return [x * factor for x in señales]
