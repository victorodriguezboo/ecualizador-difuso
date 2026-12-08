"""Procesa un audio desde la terminal, sin interfaz (por si falla Streamlit en clase).

Uso:
  python procesar_audio.py ejemplos/musica_pop_VibeAce.ogg --ruido ejemplos/ruido_paseo_calle.ogg
  python procesar_audio.py mi_cancion.mp3 --escenario
  python procesar_audio.py mi_cancion.mp3 --fijo 80

Guarda en la carpeta salida/: el audio ajustado, las dos mezclas (sin y con sistema),
el registro de la evolución (CSV) y la gráfica.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import controlador
from modelo import audio

p = argparse.ArgumentParser(description='Ecualizador difuso: procesa un audio con el bucle de control.')
p.add_argument('audio', help='fichero que se escucha (wav, mp3, ogg, flac, m4a)')
g = p.add_mutually_exclusive_group()
g.add_argument('--ruido', help='grabación del ruido del ambiente')
g.add_argument('--escenario', action='store_true', help='casa -> calle con claxon -> casa (por defecto)')
g.add_argument('--fijo', type=float, metavar='DB', help='ruido fijo en dB')
p.add_argument('--desfase', type=float, default=audio.DESFASE_DB, help='calibración: dB SPL = nivel + desfase')
p.add_argument('--volumen-inicial', type=float, default=25.0)
p.add_argument('--prototipo', action='store_true',
               help='usa el prototipo (12 reglas, solo volumen) en lugar de la versión final')
p.add_argument('--salida', default='salida')
a = p.parse_args()

musica = audio.cargar(a.audio)
if a.ruido:
    res = controlador.procesar(musica, 'grabacion', audio.cargar(a.ruido), a.desfase, volumen_inicial=a.volumen_inicial, final=not a.prototipo)
elif a.fijo is not None:
    res = controlador.procesar(musica, 'fijo', nivel_fijo_db=a.fijo, volumen_inicial=a.volumen_inicial, final=not a.prototipo)
else:
    res = controlador.procesar(musica, 'escenario', volumen_inicial=a.volumen_inicial, final=not a.prototipo)

print(f'Audio: {a.audio}  ({res.duracion:.1f} s)   LRA = {res.lra:.1f} LU   {len(res.registro)} pasos de 0,5 s')
print('\n   t (s)  ruido  suavizado  objetivo  error  derivada  cambio  volumen  graves')
for f in res.registro[::4]:                                             # una fila cada 2 s
    print(f"  {f['t']:6.1f}  {f['ruido']:5.1f}    {f['ruido_suave']:5.1f}     {f['objetivo']:5.1f}  "
          f"{f['error']:+6.1f}  {f['derivada']:+7.1f}  {f['cambio']:+6.2f}   {f['volumen']:5.1f}  {f['graves']:+5.1f}")

out = Path(a.salida); out.mkdir(exist_ok=True)
audio.guardar(res.ajustado, res.fs, out / 'audio_ajustado.wav')
audio.guardar(res.mezcla_sin, res.fs, out / 'mezcla_sin_sistema.wav')
audio.guardar(res.mezcla_con, res.fs, out / 'mezcla_con_sistema.wav')
(out / 'registro.csv').write_text(controlador.registro_csv(res.registro), encoding='utf-8')

t = [f['t'] for f in res.registro]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
a1.plot(t, [f['ruido'] for f in res.registro], color='0.65', label='ruido medido')
a1.plot(t, [f['ruido_suave'] for f in res.registro], color='#144632', lw=2, label='ruido suavizado')
a1.set_ylabel('Ruido (dB)'); a1.legend(frameon=False)
a2.plot(t, [f['objetivo'] for f in res.registro], ':', color='#144632', label='volumen objetivo')
a2.plot(t, [f['volumen'] for f in res.registro], color='#C8762B', lw=2, label='volumen aplicado')
a2.set_ylim(0, 100); a2.set_ylabel('Volumen (%)'); a2.set_xlabel('Tiempo (s)'); a2.legend(frameon=False)
fig.tight_layout(); fig.savefig(out / 'evolucion.png', dpi=150)
print(f'\nGuardado en {out}/: audio_ajustado.wav, mezcla_sin_sistema.wav, mezcla_con_sistema.wav, '
      'registro.csv y evolucion.png')
