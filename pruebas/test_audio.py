"""Pruebas del módulo de audio y del controlador.  Ejecutar desde la carpeta codigo:  python -m pytest"""
from pathlib import Path

import numpy as np
import pytest

import controlador
from modelo import audio

FS = 16000
EJEMPLOS = Path(__file__).parents[1] / 'ejemplos'


def tono(segundos, db=-20.0, f=1000.0):
    t = np.arange(int(segundos * FS)) / FS
    return (10 ** (db / 20) * np.sin(2 * np.pi * f * t))[:, None]


def test_lra_de_un_tono_constante_es_cero():
    assert audio.calcular_lra(tono(20), FS) == pytest.approx(0.0, abs=0.1)


def test_lra_de_dos_niveles():
    """15 s a -30 dB y 15 s a -20 dB: el LRA tiene que salir cerca de 10 LU."""
    x = np.concatenate([tono(15, -30), tono(15, -20)])
    assert audio.calcular_lra(x, FS) == pytest.approx(10.0, abs=0.5)


def test_lra_audio_corto_o_silencio():
    assert audio.calcular_lra(tono(2), FS) == 0.0
    assert audio.calcular_lra(np.zeros((FS * 10, 1)), FS) == 0.0


def test_lra_de_los_ejemplos_coincide_con_ffmpeg():
    """Valores de referencia medidos con: ffmpeg -i fichero -af ebur128 -f null -"""
    for nombre, ffmpeg_lra in [('musica_pop_VibeAce.ogg', 4.2), ('musica_clasica_Brahms.ogg', 8.7)]:
        s, fs = audio.cargar(EJEMPLOS / nombre)
        assert audio.calcular_lra(s, fs) == pytest.approx(ffmpeg_lra, abs=0.2)


def test_ganancia():
    assert audio.ganancia(100) == pytest.approx(1.0)
    assert 20 * np.log10(audio.ganancia(50)) == pytest.approx(-20.0)
    assert 20 * np.log10(audio.ganancia(0)) == pytest.approx(-40.0)


def test_nivel_por_paso_detecta_subidas():
    x = np.concatenate([tono(2, -40), tono(2, -20)])
    niveles = audio.nivel_por_paso(x, FS, 0.5)
    assert len(niveles) == 8
    assert niveles[-1] - niveles[0] == pytest.approx(20.0, abs=0.5)


def test_aplicar_evolucion_sin_saltos():
    x = np.ones((FS * 2, 1))
    y = audio.aplicar_evolucion(x, FS, [0, 100, 100, 100], 0.5)
    assert np.max(np.abs(np.diff(y[:, 0]))) < 0.001        # sube de forma continua, sin chasquido


def test_controlador_con_grabacion_de_ruido():
    musica = (tono(12, -18), FS)
    ruido = (np.concatenate([tono(6, -60, 300), tono(6, -25, 300)]), FS)   # 40 dB y luego 75 dB
    res = controlador.procesar(musica, 'grabacion', ruido)
    assert len(res.registro) == 24
    vol = [f['volumen'] for f in res.registro]
    assert vol[-1] > vol[10] + 20                                       # con ruido sube
    assert res.ajustado.shape == res.original.shape == res.mezcla_con.shape


def test_graves_realzan_solo_lo_grave():
    """+9 dB de graves suben un tono de 60 Hz unos 9 dB y casi no tocan uno de 2 kHz."""
    fs = 16000
    t = np.arange(fs * 4) / fs
    for f, esperado, tol in [(60, 9.0, 1.0), (2000, 0.0, 0.5)]:
        x = (0.1 * np.sin(2 * np.pi * f * t))[:, None]
        y = audio.aplicar_graves(x, fs, [9.0] * 8, 0.5)
        medio = slice(fs, 3 * fs)
        ganancia = 20 * np.log10(np.std(y[medio]) / np.std(x[medio]))
        assert ganancia == pytest.approx(esperado, abs=tol)


def test_graves_a_cero_no_cambian_nada():
    x = tono(5)
    assert np.array_equal(audio.aplicar_graves(x, FS, [0.0] * 10, 0.5), x)


def test_controlador_con_hora_usa_la_version_final():
    musica = (tono(12, -18), FS)
    dia = controlador.procesar(musica, 'fijo', nivel_fijo_db=70, hora=18, mezclas=False)
    madrugada = controlador.procesar(musica, 'fijo', nivel_fijo_db=70, hora=3, mezclas=False)
    sin_hora = controlador.procesar(musica, 'fijo', nivel_fijo_db=70, mezclas=False)
    assert dia.registro[-1]['volumen'] > madrugada.registro[-1]['volumen'] + 20   # 75 % frente al mínimo audible (45 %)
    assert dia.registro[-1]['graves'] > 8                       # calle de día: realce fuerte
    assert sin_hora.registro[-1]['graves'] == 0.0               # el prototipo no toca los graves
