"""Los 15 escenarios de validación (ver pruebas/escenarios.py)."""
import pytest

from pruebas.escenarios import ESCENARIOS


@pytest.mark.parametrize('escenario', ESCENARIOS, ids=[f'escenario_{n}' for n in range(1, len(ESCENARIOS) + 1)])
def test_escenario(escenario):
    nombre, esperado, obtenido, ok = escenario()
    assert ok, f'{nombre}: se esperaba «{esperado}» y salió {obtenido}'
