"""Prueba del motor difuso: ejecuta los casos de prueba y la simulación del bucle (capítulo 5).
Uso:  python probar_motor.py   (desde la carpeta codigo)
Genera además simulacion.png con la evolución del volumen en el tiempo.
"""
from modelo.motor_difuso import sistema, inferir, grado, MF, seguimiento, simular, escenario_calle, volumen_minimo

# 1) Controlador de objetivo del prototipo: ruido + dinámica -> volumen objetivo (12 reglas)
proto, n = sistema(final=False)
print(f"CONTROLADOR DE OBJETIVO, PROTOTIPO ({n} reglas)")
casos = [
    ("Biblioteca, pódcast", 40, 5), ("Casa tranquila, película", 38, 18),
    ("Conversación cerca, pop", 60, 6), ("Calle concurrida, pódcast", 70, 5),
    ("Calle concurrida, balada", 70, 10), ("Restaurante ruidoso, película", 80, 18),
    ("Metro, pódcast", 90, 5), ("Transición moderado-ruidoso", 62, 9),
]
for nombre, ruido, lra in casos:
    vol = inferir(proto, ruido, lra)["volumen"]
    print(f"  {nombre:32s} ruido={ruido:>3} dB  LRA={lra:>2} LU  ->  objetivo {vol:5.1f} %")

# 2) Caso calculado a mano (apartado 5.7)
print("\nCASO A MANO: 76 dB, 8 LU")
for var, x in [("ruido", 76), ("dinamica", 8)]:
    grados = {et: round(grado(var, et, x), 2) for et in MF[var] if grado(var, et, x) > 0}
    print(f"  grados de {var}: {grados}")
print(f"  volumen objetivo = {inferir(proto, 76, 8)['volumen']:.1f} %")
seg, n = seguimiento()
seg.input['error'] = 15; seg.input['derivada'] = -8; seg.compute()
print(f"  paso de seguimiento (error 15, derivada -8 %/s) -> cambio {seg.output['cambio']:+.1f} puntos ({n} reglas)")

# 3) Controlador de objetivo de la versión final: + graves (16 reglas) y mínimo audible
final, n = sistema()
print(f"\nCONTROLADOR DE OBJETIVO, VERSIÓN FINAL ({n} reglas)")
for nombre, ruido, lra in [
    ("Biblioteca, película", 40, 18), ("Conversación cerca, pop", 60, 6),
    ("Calle, pódcast", 70, 5), ("Caso a mano", 76, 8), ("Metro, pódcast", 90, 5),
]:
    o = inferir(final, ruido, lra)
    obj = max(o['volumen'], volumen_minimo(ruido))
    print(f"  {nombre:26s} ->  motor {o['volumen']:5.1f} %   mínimo audible {volumen_minimo(ruido):5.1f} %   "
          f"objetivo {obj:5.1f} %   graves {o['graves']:+5.1f} dB")

# 4) Bucle de control: casa -> calle con claxon -> casa (60 s, un paso cada 0,5 s)
t, ruido = escenario_calle()
res = simular(ruido, dinamica=6)
print("\nBUCLE DE CONTROL (cada 2 s)")
print("   t (s)  ruido  suavizado  objetivo  volumen  cambio")
for r in res[::4]:
    print(f"  {r['t']:5.1f}  {r['ruido']:5.1f}    {r['ruido_suave']:5.1f}     {r['objetivo']:5.1f}    {r['volumen']:5.1f}   {r['cambio']:+5.2f}")

try:
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    a1.plot(t, ruido, color='0.7', label='ruido medido'); a1.plot(t, [r['ruido_suave'] for r in res], label='ruido suavizado')
    a1.set_ylabel('Ruido (dB)'); a1.legend()
    a2.plot(t, [r['objetivo'] for r in res], ':', label='volumen objetivo'); a2.plot(t, [r['volumen'] for r in res], lw=2, label='volumen aplicado')
    a2.set_ylabel('Volumen (%)'); a2.set_xlabel('Tiempo (s)'); a2.set_ylim(0, 100); a2.legend()
    fig.tight_layout(); fig.savefig('simulacion.png', dpi=150)
    print("\nGráfica guardada en simulacion.png")
except ImportError:
    print("\n(matplotlib no está instalado: no se genera la gráfica)")
