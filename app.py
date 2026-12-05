"""Vista (MVC): interfaz del ecualizador difuso adaptativo (versión final: volumen, graves y hora).

Ejecutar:   streamlit run app.py      (o doble clic en Abrir_app.command)
Solo recoge entradas y enseña resultados. El bucle lo ejecuta el controlador y las decisiones
las toma el motor difuso. El estilo está en vista/ (CSS, reproductor y gráficas).
"""
import base64
import io
import json
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

import controlador
from modelo import audio
from modelo.motor_difuso import MARGEN_AUDIBLE_DB, MF, UNIV, curva, explicar_objetivo, explicar_seguimiento
from vista import graficos

RAIZ = Path(__file__).parent
EJEMPLOS = RAIZ / 'ejemplos'
AUDIOS = {
    'Canción pop · Vibe Ace': 'musica_pop_VibeAce.ogg',
    'Música clásica · Brahms': 'musica_clasica_Brahms.ogg',
    'Pódcast · solo voz': 'podcast_voz.ogg',
    'Película · diálogo flojo y música fuerte': 'pelicula_simulada.ogg',
}
RUIDOS = {
    'Paseo: casa → calle con claxon → casa': 'ruido_paseo_calle.ogg',
    'Cafetería llena': 'ruido_cafeteria.ogg',
}
MODOS = {'Grabación': 'grabacion', 'Micrófono': 'grabacion', 'Escenario': 'escenario', 'Nivel fijo': 'fijo'}
FRANJA = {'dia': 'día', 'noche': 'noche', 'madrugada': 'madrugada'}
FORMATOS = ['wav', 'mp3', 'ogg', 'flac', 'm4a', 'aac']
SIN_BARRA = {'displayModeBar': False}

st.set_page_config(page_title='Ecualizador difuso', page_icon=str(RAIZ / 'vista' / 'icono.png'), layout='wide',
                   initial_sidebar_state='collapsed')
st.markdown(f'<style>{(RAIZ / "vista" / "estilo.css").read_text(encoding="utf-8")}</style>', unsafe_allow_html=True)


# ---------------------------------------------------------------------
# Utilidades de la vista
# ---------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cargar_bytes(datos: bytes):
    return audio.cargar(io.BytesIO(datos))


def leer(subido, ejemplo):
    datos = subido.getvalue() if subido is not None else (EJEMPLOS / ejemplo).read_bytes()
    return cargar_bytes(datos)


def etiqueta(var, x):
    """La etiqueta con más grado: el valor dicho con palabras."""
    x = float(np.clip(x, UNIV[var][0], UNIV[var][-1]))
    grados = {et: float(np.interp(x, UNIV[var], curva(var, et))) for et in MF[var]}
    return max(grados, key=grados.get)


def html(texto):
    st.markdown(texto, unsafe_allow_html=True)


def num(x, d=1):
    return f'{x:.{d}f}'.replace('.', ',')


def hora_local():
    """La hora de quien usa la app: la zona del navegador (publicada en internet, el servidor va en UTC)."""
    try:
        return datetime.now(ZoneInfo(st.context.timezone or 'Europe/Madrid'))
    except Exception:
        return datetime.now(ZoneInfo('Europe/Madrid'))


def hora_texto(h):
    minutos = int(round((h % 24) * 60)) % (24 * 60)     # 18,9999 h -> 19:00, nunca «18:60»
    return f'{minutos // 60}:{minutos % 60:02d}'


def franja(h):
    g = {et: float(np.interp(h % 24, UNIV['hora'], curva('hora', et))) for et in MF['hora']}
    return FRANJA[max(g, key=g.get)]


def db(x):
    return ('+' if x >= 0 else '−') + num(abs(x)) + ' dB'


def audio_para_movil(señal, fs):
    """El audio en WAV ligero (mono, 22 kHz) y en base64, para meterlo en el reproductor."""
    ligero = audio.igualar(señal, fs, 22050, 1)
    return 'data:audio/wav;base64,' + base64.b64encode(audio.a_wav(ligero, 22050)).decode()


def reproductor(res, nombre, ambiente):
    reg = res.registro
    datos = {
        'nombre': nombre, 'ambiente': ambiente, 'duracion': res.duracion, 'periodo': controlador.PERIODO,
        'fijo': res.volumen_fijo,
        'vol': [round(f['volumen'], 2) for f in reg], 'obj': [round(f['objetivo'], 2) for f in reg],
        'ruido': [round(f['ruido_suave'], 2) for f in reg],
        'et_vol': [etiqueta('volumen', f['volumen']) for f in reg],
        'et_ruido': [etiqueta('ruido', f['ruido_suave']) for f in reg],
        'graves': [round(f['graves'], 2) for f in reg],
        'et_graves': [etiqueta('graves', f['graves']) for f in reg],
        'hora_txt': hora_texto(res.hora) if res.hora is not None else None,
    }
    plantilla = (RAIZ / 'vista' / 'reproductor.html').read_text(encoding='utf-8')
    return (plantilla.replace('__DATOS__', json.dumps(datos, ensure_ascii=False))
            .replace('__AUDIO_SIN__', audio_para_movil(res.mezcla_sin, res.fs))
            .replace('__AUDIO_CON__', audio_para_movil(res.mezcla_con, res.fs)))


def tabla_reglas(reglas, condiciones, salida, nombre_s):
    """condiciones: lista de (clave en la regla, nombre que se muestra)."""
    def valor(r, k):
        return FRANJA.get(r[k], r[k]) if k == 'hora' else r[k]
    filas = ''.join(
        '<tr><td>Si ' + ' y '.join(f'{n} es <em>{escape(valor(r, k))}</em>' for k, n in condiciones) + '</td>'
        f'<td>→ {nombre_s} <em>{escape(r[salida])}</em></td>'
        f'<td><span class="barra-fuerza"><i style="width:{r["fuerza"] * 100:.0f}%"></i></span>{num(r["fuerza"], 2)}</td></tr>'
        for r in sorted(reglas, key=lambda r: -r['fuerza']))
    return f'<table class="reglas">{filas}</table>'


# ---------------------------------------------------------------------
# Cabecera
# ---------------------------------------------------------------------
LOGO = '<svg viewBox="0 0 200 200" aria-hidden="true"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FF9F0A"/><stop offset=".35" stop-color="#FF375F"/><stop offset=".68" stop-color="#BF5AF2"/><stop offset="1" stop-color="#0A84FF"/></linearGradient></defs><rect width="200" height="200" rx="46" fill="url(#lg)"/><rect x="43" y="82.0" width="11" height="36" rx="5.5" fill="#fff"/><rect x="61" y="65.0" width="11" height="70" rx="5.5" fill="#fff"/><rect x="79" y="46.0" width="11" height="108" rx="5.5" fill="#fff"/><rect x="97" y="36.0" width="11" height="128" rx="5.5" fill="#fff"/><rect x="115" y="54.0" width="11" height="92" rx="5.5" fill="#fff"/><rect x="133" y="70.0" width="11" height="60" rx="5.5" fill="#fff"/><rect x="151" y="85.0" width="11" height="30" rx="5.5" fill="#fff"/></svg>'
html(f'<div class="barra"><div class="marca">{LOGO}Ecualizador difuso</div>'
     '<span class="etiqueta">Versión final · RAIN</span></div>')
html('<h1 class="titular"><span>El volumen, <span class="degradado" style="display:inline">solo.</span></span>'
     '<span class="gris">Se adapta al ruido y a lo que escuchas.</span></h1>'
     '<p class="entradilla">Lógica difusa dentro de un bucle de control: cada medio segundo mide el ruido, '
     'decide con la dinámica del audio y la hora a qué volumen y graves hay que llegar, y se acerca poco a poco.</p>')
st.write('')

# ---------------------------------------------------------------------
# Configuración de la prueba
# ---------------------------------------------------------------------
grabacion, ruido_subido, ruido_ejemplo, grabado = None, None, None, None
desfase, nivel_fijo = audio.DESFASE_DB, 70.0
AYUDA_CAL = ('El micrófono no sabe cuántos dB reales hay. Los ejemplos usan 100. Con una grabación tuya, '
             'muévelo hasta que el sitio salga a los dB que tendría (una calle, unos 70 dB). Lo correcto es '
             'medirlo una vez con un sonómetro o una app de sonómetro.')
# Valores por defecto de los controles (con clave, para que la prueba rápida los pueda cambiar)
for clave, valor in {'audio': list(AUDIOS)[0], 'modo': 'Grabación', 'ruido_ej': list(RUIDOS)[0], 'nivel': 70.0,
                     'modo_hora': 'Ahora', 'h_elegida': time(23, 0)}.items():
    st.session_state.setdefault(clave, valor)

RAPIDAS = {   # nombre: (audio, fuente del ruido, ruido de ejemplo o nivel fijo, hora)
    'Calle, de día': ('Canción pop · Vibe Ace', 'Grabación', 'Paseo: casa → calle con claxon → casa', time(13, 0)),
    'Calle, de noche': ('Canción pop · Vibe Ace', 'Grabación', 'Paseo: casa → calle con claxon → casa', time(23, 0)),
    'Película en casa': ('Película · diálogo flojo y música fuerte', 'Nivel fijo', 40.0, time(17, 0)),
    'Cafetería llena': ('Música clásica · Brahms', 'Grabación', 'Cafetería llena', time(18, 0)),
    'Metro, de madrugada': ('Pódcast · solo voz', 'Nivel fijo', 90.0, time(3, 0)),
}


def prueba_rapida(nombre):
    audio_, modo_, ruido_, hora_ = RAPIDAS[nombre]
    st.session_state.update(audio=audio_, modo=modo_, modo_hora='Elegir', h_elegida=hora_, auto=True)
    st.session_state['ruido_ej' if modo_ == 'Grabación' else 'nivel'] = ruido_


html('<div class="rapida"><div class="mini">Prueba rápida</div><span class="nota">Un toque: elige el caso y lo procesa.</span></div>')
with st.container(key='rapida'):
    for col, nombre in zip(st.columns(len(RAPIDAS)), RAPIDAS):
        col.button(nombre, on_click=prueba_rapida, args=(nombre,), use_container_width=True)

with st.container(key='tarjeta_controles'):
    c1, c2, c3, c4 = st.columns([1, 1.45, 0.85, 0.85], gap='large')
    with c1:
        html('<div class="mini">1 · Qué suena</div>')
        ejemplo = st.selectbox('Audio de ejemplo', list(AUDIOS), key='audio', label_visibility='collapsed')
        with st.popover('Subir mi audio', use_container_width=True):
            subido = st.file_uploader('Canción, pódcast… (WAV, MP3, M4A, OGG, FLAC)', type=FORMATOS)
        if subido is not None:
            html(f'<span class="chip">Usando: {escape(subido.name)}</span>')
    with c2:
        html('<div class="mini">2 · Qué ruido hay alrededor</div>')
        modo = st.segmented_control('Fuente del ruido', list(MODOS), key='modo', label_visibility='collapsed') or 'Grabación'
        if modo == 'Grabación':
            r1, r2 = st.columns([1.6, 1])
            ruido_ejemplo = r1.selectbox('Ruido de ejemplo', list(RUIDOS), key='ruido_ej', label_visibility='collapsed')
            with r2.popover('Otro…', use_container_width=True):
                ruido_subido = st.file_uploader('Grabación de ruido (la del móvil vale)', type=FORMATOS, key='ruido')
                desfase = st.slider('Calibración: dB reales = nivel de la grabación + desfase', 60.0, 140.0,
                                    audio.DESFASE_DB, 1.0, format='%d dB', help=AYUDA_CAL)
            if ruido_subido is not None:
                html(f'<span class="chip">Usando: {escape(ruido_subido.name)}</span>')
        elif modo == 'Micrófono':
            grabado = st.audio_input('Graba 10–20 s del ruido de donde estés', sample_rate=48000,
                                     label_visibility='collapsed')
            with st.popover('Calibración', use_container_width=True):
                desfase = st.slider('dB reales = nivel de la grabación + desfase', 60.0, 140.0,
                                    audio.DESFASE_DB, 1.0, format='%d dB', key='desfase_mic', help=AYUDA_CAL)
        elif modo == 'Escenario':
            html('<p class="nota">Casa (40 dB) → calle (70 dB) con un claxon (90 dB) → casa, '
                 'estirado a lo que dure el audio.</p>')
        else:
            nivel_fijo = st.slider('Ruido', 25.0, 95.0, step=1.0, key='nivel', format='%d dB',
                                   help='Biblioteca 40 · conversación 60 · calle 70 · restaurante 80 · metro 90')
    with c3:
        html('<div class="mini">3 · Hora</div>')
        modo_hora = st.segmented_control('Hora', ['Ahora', 'Elegir'], key='modo_hora', label_visibility='collapsed') or 'Ahora'
        if modo_hora == 'Elegir':
            h_elegida = st.slider('Hora del día', min_value=time(0, 0), max_value=time(23, 30), key='h_elegida',
                                  step=timedelta(minutes=30), format='HH:mm', label_visibility='collapsed')
            hora = h_elegida.hour + h_elegida.minute / 60
        else:
            ahora = hora_local()
            hora = ahora.hour + ahora.minute / 60
            html(f'<p class="nota">Reloj del ordenador: <b>{hora_texto(hora)}</b> ({franja(hora)})</p>')
    with c4:
        html('<div class="mini">4 · Volumen inicial</div>')
        vol_inicial = st.slider('Volumen inicial (%)', 0.0, 100.0, 25.0, 1.0, format='%d %%', label_visibility='collapsed',
                                help='También es el volumen «sin sistema» con el que se compara.')
        procesar = st.button('Procesar', type='primary', use_container_width=True)

# Al abrir la app se procesa el ejemplo directamente, para que no salga vacía.
if procesar or st.session_state.pop('auto', False) or 'res' not in st.session_state:
    with st.spinner('Midiendo el audio y ejecutando el bucle de control…'):
        try:
            musica = leer(subido, AUDIOS[ejemplo])
            if modo == 'Grabación':
                grabacion = leer(ruido_subido, RUIDOS[ruido_ejemplo])
            elif modo == 'Micrófono':
                if grabado is None:
                    st.warning('Primero graba el ruido con el micrófono (el botón rojo) y luego pulsa Procesar.')
                    st.stop()
                grabacion = cargar_bytes(grabado.getvalue())
            res = controlador.procesar(musica, MODOS[modo], grabacion, desfase, nivel_fijo, vol_inicial, hora=hora)
            nombre = subido.name if subido is not None else ejemplo
            ambiente = {'Grabación': ruido_subido.name if ruido_subido is not None else ruido_ejemplo,
                        'Micrófono': 'Ruido grabado con el micrófono',
                        'Escenario': 'Casa → calle → casa', 'Nivel fijo': f'Ruido fijo de {nivel_fijo:.0f} dB'}[modo]
            ambiente += f' · {hora_texto(hora)}'
            st.session_state.update(res=res, nombre=nombre, ambiente=ambiente,
                                    movil=reproductor(res, nombre, ambiente))
        except Exception as e:
            st.error(f'No se ha podido leer o procesar el audio: {e}')
            st.stop()

res = st.session_state.res
if not hasattr(res, 'horas'):        # resultado de una versión anterior del código (la app se actualizó abierta)
    del st.session_state['res']
    st.rerun()
reg = res.registro
t = np.array([f['t'] for f in reg])
col = lambda c: np.array([f[c] for f in reg])

st.write('')
html(f'<div class="titulo"><span>{escape(st.session_state.nombre)}</span>'
     f'<span class="gris">{escape(st.session_state.ambiente)}</span></div>')

tab_oir, tab_evo, tab_dentro, tab_reg = st.tabs(['Escuchar', 'Evolución', 'Por dentro', 'Registro'])

# ---------------------------------------------------------------------
# Escuchar: el móvil con el antes y el después
# ---------------------------------------------------------------------
with tab_oir:
    izq, der = st.columns([1.05, 1], gap='large')
    with izq:
        components.html(st.session_state.movil, height=700)
    with der:
        ruido_medio = 10 * np.log10(np.mean(10 ** (col('ruido') / 10)))
        html(f'''<div class="cifras">
          <div class="cifra"><small>Dinámica del audio</small><b>{num(res.lra)} LU</b>
            <span class="chip">{etiqueta('dinamica', min(res.lra, 25))}</span></div>
          <div class="cifra"><small>Ruido</small><b>{col('ruido').min():.0f}–{col('ruido').max():.0f} dB</b>
            <span class="chip gris">media {ruido_medio:.0f} dB</span></div>
          <div class="cifra"><small>Volumen aplicado</small><b>{col('volumen').min():.0f}–{col('volumen').max():.0f} %</b>
            <span class="chip gris">sin sistema: {res.volumen_fijo:.0f} %</span></div>
          <div class="cifra"><small>Realce de graves</small><b>{round(col('graves').min()) + 0:+d} a {round(col('graves').max()) + 0:+d} dB</b>
            <span class="chip gris">{hora_texto(res.hora)} · {franja(res.hora)}</span></div>
        </div>''')
        if res.volumen_mediodia is not None:
            v_ahora, v_12 = col('volumen').mean(), float(np.mean(res.volumen_mediodia))
            manda_minimo = np.mean(col('minimo') >= col('objetivo_difuso')) > 0.5
            if franja(res.hora) == "día" and abs(v_ahora - v_12) < 0.5:
                texto = f'Es de día: la hora no baja el volumen (media {v_ahora:.0f} %).'
            else:
                texto = (f'Efecto de la hora: con el mismo ruido, a mediodía el volumen medio sería '
                         f'<b>{v_12:.0f} %</b>; a las {hora_texto(res.hora)} es <b>{v_ahora:.0f} %</b>.')
                if manda_minimo:
                    texto += (' Con este ruido casi todo el rato manda el mínimo audible: más bajo, el ruido '
                              'taparía la música, así que de noche y de madrugada sale lo mismo.')
            html(f'<p class="nota">{texto}</p>')
        if res.horas:   # las mismas condiciones a tres horas, para ver de un vistazo lo que hace la hora
            html('<div class="horas">' + ''.join(
                f'<div class="hora{" actual" if abs(res.hora % 24 - h) < 1e-9 else ""}"><small>{t} · {franja(h)}</small>'
                f'<b>{v:.0f} %</b></div>' for h, t, v in res.horas) + '</div>')
        html('''<ol class="pasos">
          <li><b>Dale al play</b> y cambia entre «Sin sistema» y «Con el sistema» mientras suena: sigue por el mismo segundo.</li>
          <li>Sin sistema el volumen se queda fijo: en la calle la música se pierde entre el ruido.</li>
          <li>Con el sistema, cada medio segundo el motor difuso decide a qué volumen llegar (la rayita) y lo acerca poco a poco, y realza los graves si hay ruido.</li>
          <li>Prueba la misma canción a las 23:00 o a las 3:00 (3 · Hora → Elegir): de noche sube menos y de madrugada menos aún, pero nunca tanto como para que el ruido tape la música.</li>
        </ol>''')
        html('<p class="nota">Lo que oyes es el audio mezclado con el ruido. La música se normaliza (como en '
             'Spotify o YouTube) y al 100 % suena a 95 dB, cerca del límite de 100 dB de los reproductores en la UE; '
             'el ruido, a los dB medidos. Es una aproximación para oír el efecto.</p>')

# ---------------------------------------------------------------------
# Evolución en el tiempo
# ---------------------------------------------------------------------
with tab_evo:
    with st.container(key='tarjeta_evolucion'):
        html('<div class="mini">Lo que mide</div>')
        st.plotly_chart(graficos.evolucion_ruido(t, col('ruido'), col('ruido_suave')), config=SIN_BARRA)
        html('<div class="mini">Lo que decide</div>')
        st.plotly_chart(graficos.evolucion_volumen(t, col('objetivo'), col('volumen'), res.volumen_fijo,
                                                   col('minimo') if res.hora is not None else None,
                                                   res.volumen_mediodia), config=SIN_BARRA)
        st.plotly_chart(graficos.evolucion_graves(t, col('graves')), config=SIN_BARRA)
    html('<p class="nota">El ruido se suaviza para que un golpe suelto no dispare el volumen (cuando sube se sigue '
         'más deprisa que cuando baja). El objetivo (punteado) lo decide el primer controlador difuso, sin bajar nunca '
         'del mínimo para que el ruido no tape la música (línea naranja); el segundo '
         'lleva el volumen hasta él: si falta mucho y el ruido sigue subiendo, hasta 13 puntos cada medio segundo, '
         'para que la música no se pierda; cerca del objetivo, de 2 en 2 y sin pasarse. Los graves siguen directamente '
         'al primer controlador, según el ruido y la hora.</p>')

# ---------------------------------------------------------------------
# Por dentro: el cálculo de un instante
# ---------------------------------------------------------------------
with tab_dentro:
    # Por defecto, el primer instante con más reglas activas (el más interesante de explicar)
    activas = [len(explicar_objetivo(f['ruido_suave'], res.lra, res.hora)['reglas']) + abs(f['cambio']) / 10 for f in reg]
    k = st.slider('Instante', 0.0, float(t[-1]), float(t[int(np.argmax(activas))]), controlador.PERIODO, format='%.1f s',
                  help='Mueve el instante para ver cómo razona el motor en ese paso del bucle.')
    f = reg[int(round(k / controlador.PERIODO))]
    antes = f['volumen'] - f['cambio']
    html(f'<p class="nota">En <b>t = {num(f["t"])} s</b> entran un ruido de <b>{num(f["ruido_suave"])} dB</b> '
         f'(suavizado; medido {num(f["ruido"])}), una dinámica de <b>{num(res.lra)} LU</b> y la hora, '
         f'<b>{hora_texto(res.hora)}</b>. '
         f'El volumen venía en <b>{num(antes)} %</b>.</p>')

    ex = explicar_objetivo(f['ruido_suave'], res.lra, res.hora)
    with st.container(key='tarjeta_objetivo'):
        html('<div class="mini">Paso A · Controlador de objetivo (48 reglas)</div>'
             '<div class="titulo" style="font-size:1.5rem"><span>¿A qué volumen y graves hay que llegar?</span></div>')
        a, b, c = st.columns(3)
        a.caption('1 · Ruido en palabras')
        a.plotly_chart(graficos.pertenencia('ruido', f['ruido_suave'], ex['grados_ruido']), config=SIN_BARRA)
        b.caption('2 · Dinámica en palabras')
        b.plotly_chart(graficos.pertenencia('dinamica', min(res.lra, 25), ex['grados_dinamica']), config=SIN_BARRA)
        c.caption('3 · Hora en palabras')
        c.plotly_chart(graficos.pertenencia('hora', res.hora % 24, ex['grados_hora']), config=SIN_BARRA)
        st.caption('4 · Reglas de volumen que se cumplen (cada una tanto como su condición más floja: el mínimo)')
        html(tabla_reglas(ex['reglas'], [('ruido', 'ruido'), ('dinamica', 'dinámica'), ('hora', 'la hora')],
                          'volumen', 'volumen'))
        st.caption('4 · Reglas de graves que se cumplen')
        html(tabla_reglas(ex['reglas_graves'], [('ruido', 'ruido'), ('hora', 'la hora')], 'graves', 'graves'))
        d, e = st.columns(2)
        d.caption('5 · Volumen: se juntan las salidas y se saca el centroide')
        d.plotly_chart(graficos.salida('volumen', ex['agregada'], ex['centroide'], '%'), config=SIN_BARRA)
        e.caption('5 · Graves: lo mismo')
        e.plotly_chart(graficos.salida('graves', ex['agregada_graves'], ex['centroide_graves'], 'dB'), config=SIN_BARRA)
        html(f'<div class="resultado"><b>{num(ex["centroide"])} %</b>'
             f'<span class="nota">volumen del motor difuso («{etiqueta("volumen", ex["centroide"])}»)</span>'
             f'<b style="margin-left:18px">{db(ex["centroide_graves"])}</b>'
             f'<span class="nota">de graves («{etiqueta("graves", ex["centroide_graves"])}»), que se aplican '
             f'directamente</span></div>')
        st.caption('6 · Mínimo audible: que el ruido no tape la música')
        musica = audio.NIVEL_AL_100_DB + audio.RANGO_DB * (ex['objetivo'] / 100 - 1)
        if ex['minimo'] > ex['centroide']:
            texto = (f'El motor pide {num(ex["centroide"])} %, pero con eso la música sonaría a '
                     f'{num(audio.NIVEL_AL_100_DB + audio.RANGO_DB * (ex["centroide"] / 100 - 1))} dB, por debajo de los '
                     f'{num(f["ruido_suave"])} dB de ruido más {num(MARGEN_AUDIBLE_DB, 0)} dB de margen. El objetivo sube al mínimo audible: '
                     f'<b>{num(ex["objetivo"])} %</b> (música a {num(musica)} dB).')
        else:
            texto = (f'Con {num(ex["centroide"])} % la música suena a {num(musica)} dB, por encima de los '
                     f'{num(f["ruido_suave"])} dB de ruido (mínimo audible: {num(ex["minimo"])} %). El objetivo es lo que '
                     f'dice el motor: <b>{num(ex["objetivo"])} %</b>.')
        html(f'<p class="nota">{texto}</p>')

    ex2 = explicar_seguimiento(f['error'], f['derivada'])
    with st.container(key='tarjeta_seguimiento'):
        html('<div class="mini">Paso B · Controlador de seguimiento</div>'
             '<div class="titulo" style="font-size:1.5rem"><span>¿Cuánto me muevo en este paso?</span></div>')
        html(f'<p class="nota">Error = objetivo − volumen actual = {num(f["objetivo"])} − {num(antes)} = '
             f'<b>{f["error"]:+.1f}</b> · Derivada = cuánto cambió el error en medio segundo = '
             f'<b>{f["derivada"]:+.1f} %/s</b></p>'.replace('.', ','))
        a, b, c = st.columns(3)
        a.caption('Error en palabras')
        a.plotly_chart(graficos.pertenencia('error', float(np.clip(f['error'], -60, 60)), ex2['grados_error']), config=SIN_BARRA)
        b.caption('Derivada en palabras')
        b.plotly_chart(graficos.pertenencia('derivada', float(np.clip(f['derivada'], -20, 20)), ex2['grados_derivada']), config=SIN_BARRA)
        c.caption('Salidas juntas y centroide')
        c.plotly_chart(graficos.salida('cambio', ex2['agregada'], ex2['centroide'], 'puntos'), config=SIN_BARRA)
        html(tabla_reglas(ex2['reglas'], [('error', 'error'), ('derivada', 'derivada')], 'cambio', 'cambio'))
        html(f'<div class="resultado"><b>{ex2["centroide"]:+.2f}</b>'.replace('.', ',') +
             f'<span class="nota">puntos → nuevo volumen {num(antes)} ' + f'{ex2["centroide"]:+.2f}'.replace('.', ',') + ' = '
             f'<b>{num(f["volumen"])} %</b>. Ese es el «volumen actual» del paso siguiente (realimentación).</span></div>')

# ---------------------------------------------------------------------
# Registro
# ---------------------------------------------------------------------
with tab_reg:
    html('<p class="nota">Una fila por paso del bucle: el registro de la evolución del controlador.</p>')
    st.dataframe({'t (s)': t, 'ruido medido (dB)': col('ruido'), 'ruido suavizado (dB)': col('ruido_suave'),
                  'motor difuso (%)': col('objetivo_difuso'), 'mínimo audible (%)': col('minimo'),
                  'objetivo (%)': col('objetivo'), 'error': col('error'), 'derivada (%/s)': col('derivada'),
                  'cambio': col('cambio'), 'volumen (%)': col('volumen'), 'graves (dB)': col('graves')},
                 hide_index=True, height=420)
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button('Descargar registro (CSV)', controlador.registro_csv(reg), 'registro.csv', 'text/csv',
                       use_container_width=True)
    d2.download_button('Descargar audio ajustado', audio.a_wav(res.ajustado, res.fs), 'audio_ajustado.wav',
                       use_container_width=True)
