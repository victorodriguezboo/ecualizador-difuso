# Ecualizador difuso adaptativo · versión final

RAIN · Víctor Rodríguez Boo y Gabriel Vázquez Hermida · curso 2026/27

El sistema ajusta el volumen y los graves de lo que escuchas según el ruido del ambiente, la dinámica del propio audio y la hora del día. Usa lógica difusa (Mamdani) dentro de un bucle de control que se repite cada 0,5 s.

## Pruébala online

- **App:** https://ecualizador-difuso.streamlit.app
- **Web del proyecto:** https://ecualizador-difuso.pages.dev

## Instalar y ejecutar

Desde esta carpeta (`codigo`), con Python 3.10 o superior:

```bash
pip install -r requirements.txt

streamlit run app.py          # la interfaz: se abre en el navegador
python -m pytest              # las pruebas (45, entre ellas los 15 escenarios de validación)
python -m pruebas.escenarios  # la tabla de los 15 escenarios
python probar_motor.py        # los números de la memoria y la simulación de 60 s
python procesar_audio.py ejemplos/musica_pop_VibeAce.ogg --ruido ejemplos/ruido_paseo_calle.ogg --hora 18
```

En el Mac también se puede abrir con doble clic en `Abrir_app.command`. La primera vez instala las librerías y tarda unos minutos.

`procesar_audio.py` hace lo mismo que la interfaz desde la terminal y guarda los resultados en `salida/`. Sin `--hora` funciona como el prototipo: 12 reglas y solo volumen.

## Cómo se usa la interfaz

1. **Qué suena:** elige un audio de ejemplo o sube el tuyo (WAV, MP3, OGG, FLAC o M4A). Se le mide la dinámica (LRA).
2. **Qué ruido hay alrededor:**
   - **Grabación:** un fichero de ruido, de ejemplo o tuyo. Se mide cada 0,5 s.
   - **Micrófono:** grabas 10–20 s del ruido de donde estés con el micrófono del ordenador.
   - **Escenario:** casa (40 dB) → calle (70 dB) con un claxon (90 dB) → casa.
   - **Nivel fijo:** el mismo ruido todo el rato.
3. **Hora:** la del reloj del ordenador o una elegida a mano. De noche el volumen sube un nivel menos y de madrugada dos, pero nunca por debajo del mínimo audible: la música siempre queda al menos 3 dB por encima del ruido.
4. **Volumen inicial:** el volumen al empezar, que también es el de «sin sistema».

Al pulsar **Procesar** salen cuatro pestañas:

- **Escuchar:** un móvil con el audio mezclado con el ruido. Mientras suena se puede cambiar entre «Sin sistema» y «Con el sistema», y se ven el volumen, los graves y el ruido de cada momento.
- **Evolución:** el ruido medido y suavizado, el volumen objetivo frente al aplicado y los graves.
- **Por dentro:** el cálculo completo de un paso del bucle. Incluye la fuzzificación del ruido, la dinámica y la hora, las reglas activas con su fuerza, la agregación, el centroide del volumen y de los graves, y el paso de seguimiento con el error y la derivada.
- **Registro:** una fila por paso del bucle, descargable en CSV, y el audio ajustado.

### Calibración

Un micrófono no sabe cuántos dB reales hay. En «Calibración», mueve el desfase hasta que el ruido salga a un nivel razonable: una calle concurrida a unos 70 dB y una cafetería llena a unos 75. Lo correcto es medir el desfase una vez con un sonómetro (o una app de sonómetro), grabando a la vez en el mismo sitio.

## Estructura (MVC)

```
app.py                  Vista: interfaz en Streamlit. Solo recoge entradas y enseña resultados.
vista/                  Estilo de la vista: CSS, el reproductor del móvil (HTML) y las gráficas (Plotly).
controlador.py          Controlador: recorre el audio en pasos de 0,5 s, llama al motor y guarda el registro.
modelo/motor_difuso.py  Modelo, motor difuso: controlador de objetivo (48 reglas: volumen y graves),
                        controlador de seguimiento (15 reglas), el bucle y la explicación de un instante.
modelo/audio.py         Modelo, audio: cargar, LRA (EBU Tech 3342), nivel de ruido por paso, calibración,
                        volumen y graves (filtro a 150 Hz) aplicados poco a poco, y mezcla para escuchar.
procesar_audio.py       Lo mismo que la interfaz, desde la terminal.
probar_motor.py         Casos de la memoria y simulación de 60 s.
pruebas/                Pruebas con pytest y los 15 escenarios de validación.
ejemplos/               Audios y ruidos de ejemplo (créditos en ejemplos/CREDITOS.txt).
```

## Qué hace en cada paso del bucle (cada 0,5 s)

1. Mide el ruido de ese medio segundo y lo suaviza con una media exponencial: α = 0,5 si el ruido sube y 0,3 si baja.
2. **Controlador de objetivo:** ruido suavizado + LRA + hora → volumen objetivo y realce de graves. Con hora, el objetivo no baja del **mínimo audible**: el volumen con el que la música suena 3 dB por encima del ruido (con 95 dB al 100 % y 40 dB de rango, en una calle de 70 dB es un 45 %).
3. Error = objetivo − volumen actual. Derivada = (error − error anterior) / 0,5 s.
4. **Controlador de seguimiento:** error + derivada → cuánto cambiar el volumen. Sube más deprisa de lo que baja: si falta mucho y la distancia no se cierra, hasta unos 13 puntos por paso; cerca del objetivo, de 2 en 2.
5. Aplica el cambio. Ese volumen es el volumen actual del paso siguiente (realimentación). Los graves se aplican directamente.

El volumen se pasa a ganancia con dB = 40 · (volumen/100 − 1): 100 % deja el audio igual, 50 % lo baja 20 dB y 0 % lo baja 40 dB. Los graves se separan con un filtro paso bajo a 150 Hz y se suben o bajan los dB que diga el motor. Volumen y graves cambian de forma continua entre pasos, sin chasquidos.

## Límites conocidos

- **El micrófono no es en directo.** Se graba un trozo de ruido y se procesa el audio entero simulando el paso del tiempo. Un bucle en directo con el micrófono queda como trabajo futuro.
- **Calibración:** sin sonómetro, los dB de una grabación propia son aproximados.
- **Un LRA para todo el audio:** se mide una vez para todo el fichero.
- **El objetivo no cubre todo el rango:** con el centroide, el motor difuso da de un 8 % a un 92 %. Solo el mínimo audible lo lleva más arriba, con ruido muy alto.
- **El mínimo audible depende del convenio de la mezcla** (95 dB al 100 %). Con otros auriculares el nivel real cambia.
- **La mezcla para escuchar es orientativa:** el ruido se pone a los dB medidos (convenio 0 LUFS = 100 dB) y la música, normalizada, suena a 95 dB al 100 % de volumen.
- **Los ruidos de ejemplo son sintéticos.** Los audios de música y voz son reales y de licencia libre.
