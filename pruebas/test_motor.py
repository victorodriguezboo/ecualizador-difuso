"""Pruebas del motor difuso.  Ejecutar desde la carpeta codigo:  python -m pytest"""
import numpy as np
import pytest

from modelo.motor_difuso import (BucleControl, explicar_objetivo, explicar_seguimiento, inferir,
                                 seguimiento, sistema)

PROTO, N_REGLAS = sistema(con_hora=False)

# Los 8 casos del prototipo (apartado 5 de la memoria): (ruido dB, LRA LU, volumen esperado %)
CASOS = [
    (40, 5, 25.0),    # biblioteca, pódcast
    (38, 18, 50.0),   # casa tranquila, película
    (60, 6, 57.2),    # conversación cerca, pop
    (70, 5, 75.0),    # calle concurrida, pódcast
    (70, 10, 75.0),   # calle concurrida, balada
    (80, 18, 91.3),   # restaurante ruidoso, película
    (90, 5, 91.7),    # metro, pódcast
    (62, 9, 62.5),    # transición moderado-ruidoso
]


def test_numero_de_reglas():
    assert N_REGLAS == 12
    assert seguimiento()[1] == 15
    assert sistema(con_hora=True)[1] == 48


@pytest.mark.parametrize('ruido, lra, esperado', CASOS)
def test_casos_del_prototipo(ruido, lra, esperado):
    assert inferir(PROTO, ruido, lra)['volumen'] == pytest.approx(esperado, abs=1.0)


def test_caso_a_mano():
    """Apartado 5.7: 76 dB y 8 LU -> 4 reglas y centroide 75,9 %."""
    ex = explicar_objetivo(76, 8)
    assert len(ex['reglas']) == 4
    assert ex['centroide'] == pytest.approx(75.9, abs=0.1)
    assert ex['grados_ruido']['ruidoso'] == pytest.approx(0.75)
    assert ex['grados_dinamica']['media'] == pytest.approx(0.5)


def test_explicacion_coincide_con_skfuzzy():
    """El cálculo paso a paso de la interfaz da lo mismo que skfuzzy."""
    for ruido in np.linspace(30, 92, 12):
        for lra in (2, 8, 12, 20):
            assert explicar_objetivo(ruido, lra)['centroide'] == pytest.approx(
                inferir(PROTO, ruido, lra)['volumen'], abs=0.01)


def test_mas_ruido_mas_volumen():
    vols = [inferir(PROTO, r, 6)['volumen'] for r in range(30, 95, 5)]
    assert all(b >= a - 1e-6 for a, b in zip(vols, vols[1:]))


def test_paso_de_seguimiento():
    """Error 15 y derivada -8 %/s -> unos +4,4 puntos (apartado 5.7)."""
    assert explicar_seguimiento(15, -8)['centroide'] == pytest.approx(4.4, abs=0.1)


def test_sube_mas_deprisa_de_lo_que_baja():
    """Lejos del objetivo, subir es más rápido que bajar: al entrar en la calle la música no se pierde."""
    sube = explicar_seguimiento(40, 0)['centroide']
    baja = explicar_seguimiento(-40, 0)['centroide']
    assert sube > 10 and sube > abs(baja)


def test_error_cero_mantiene():
    for d in (-10, 0, 10):
        assert abs(explicar_seguimiento(0, d)['centroide']) < 0.05


def test_al_entrar_en_la_calle_sube_en_pocos_segundos():
    """De casa (40 dB) a la calle (70 dB): en 1 s ya va por la mitad y en 4 s pasa del 70 %."""
    bucle = BucleControl(con_hora=False, volumen_inicial=25)
    for _ in range(20):
        bucle.paso(40, 5)
    vol = [bucle.paso(70, 5)['volumen'] for _ in range(12)]
    assert vol[1] > 50                       # en 1 s ya ha subido más de la mitad
    assert max(vol[:8]) >= 70                # en 4 s pasa del 70 % (antes tardaba 7)


def test_bucle_llega_al_objetivo_sin_saltos():
    bucle = BucleControl(con_hora=False, volumen_inicial=25)
    pasos = [bucle.paso(90, 5) for _ in range(60)]                 # metro durante 30 s
    assert pasos[-1]['volumen'] == pytest.approx(pasos[-1]['objetivo'], abs=1.0)
    assert max(abs(p['cambio']) for p in pasos) <= 15.0            # nunca salta más de 15 puntos
    assert all(0 <= p['volumen'] <= 100 for p in pasos)


def test_un_pico_suelto_no_dispara_el_volumen():
    """Un claxon de 1 s en una calle de 70 dB sube el volumen bastante menos que 90 dB fijos."""
    bucle = BucleControl(con_hora=False, volumen_inicial=75)
    ruidos = [70] * 20 + [90] * 2 + [70] * 20
    maximo = max(bucle.paso(r, 5)['volumen'] for r in ruidos)
    assert maximo < inferir(PROTO, 90, 5)['volumen'] - 5


def test_explicacion_con_hora_coincide_con_skfuzzy():
    final, _ = sistema(con_hora=True)
    for ruido in (35, 58, 71, 88):
        for lra in (4, 12, 20):
            for hora in (3, 7, 12, 19, 21.5, 23.5):
                ex = explicar_objetivo(ruido, lra, hora)
                o = inferir(final, ruido, lra, hora)
                assert ex['centroide'] == pytest.approx(o['volumen'], abs=0.01)
                assert ex['centroide_graves'] == pytest.approx(o['graves'], abs=0.01)


def test_minimo_audible_el_ruido_no_tapa_la_musica():
    """Versión final: a cualquier hora y con cualquier ruido, la música queda 3 dB por encima del ruido
    (o el volumen al 100 % si ni así se puede)."""
    from modelo.audio import NIVEL_AL_100_DB, RANGO_DB
    from modelo.motor_difuso import MARGEN_AUDIBLE_DB, volumen_minimo
    for hora in (12, 23, 3):
        for ruido in range(30, 96, 5):
            bucle = BucleControl(con_hora=True)
            for _ in range(60):
                p = bucle.paso(ruido, 5, hora)
            musica = NIVEL_AL_100_DB + RANGO_DB * (p['objetivo'] / 100 - 1)
            assert p['objetivo'] >= p['objetivo_difuso']
            assert musica >= ruido + MARGEN_AUDIBLE_DB - 1e-6 or p['objetivo'] == 100
            assert abs(p['volumen'] - p['objetivo']) < 3
    assert volumen_minimo(70) == pytest.approx(45.0) and volumen_minimo(40) == 0.0


def test_bucle_rapido_coincide_con_skfuzzy():
    """La comparación entre horas usa el cálculo en NumPy: tiene que dar lo mismo que el bucle con skfuzzy."""
    from modelo.motor_difuso import escenario_calle, simular, volumenes_rapidos
    _, ruido = escenario_calle()
    for hora in (12, 23, 3):
        con_skfuzzy = [f['volumen'] for f in simular(ruido, 8, hora)]
        assert np.allclose(volumenes_rapidos(ruido, 8, hora), con_skfuzzy, atol=0.01)
